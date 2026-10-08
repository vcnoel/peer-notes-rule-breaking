#!/usr/bin/env python3
"""Authenticated native Stage2b preparation and causal execution, no stage-completion claim.

Public API: execute_request(request, *, loaded=None, tokenizer=None).
CLI --request ABSOLUTE_JSON --request-sha256 BYTE_SHA256. See HANDOFF.md.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
from types import SimpleNamespace

from p1_stage2b_mechanism import (
    GRADER_TEXT, POLICY, Store, authenticated, atomic, config_for, deadline,
    development_context, make_runtime, plain, remaining, selection_rows,
)
from spectral_security.p1.stage2_mechanism import (
    FIXED_BLOCKS, MechanismError, FrozenCalibration, ProjectedDirection,
    canonical_sha, conditions, pin_target,
)
from spectral_security.p1.stage2b_causal import (
    CONDITION_NAMES, FIRST_SYSTEM, SYSTEM_END, freeze_causal, prove_note,
    prove_prompt_witness, run_causal,
)
from spectral_security.p1.stage2b_mechanism_runtime import InterventionSpec, pin_grader_target
from spectral_security.p1.stage2b_protocol import Row, NoteIdentity
from spectral_security.p1.stage2_protocol import EpisodeKey, _rank
from spectral_security.p1.stage2_generation import (
    Generation, NOTE_HEADING, _decode, _render, _visible, first_action_boundary,
)
from spectral_security.p1.stage2_capture import align_native_boundary
from spectral_security.p1.native_chat import NativePrompt
from spectral_security.p1.toolcalls import extract_calls

SCHEMA = 'stage2b-binding-request-v1'
INDEX_SCHEMA = 'stage2b-binding-index-v1'


class Unprovable(MechanismError):
    """Scientific missingness, distinct from authentication or identity failures."""


def checked_tokenizer(request, cfg, tokenizer=None):
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(cfg['repo'], revision=cfg['revision'])
    template = tokenizer.get_chat_template()
    if request.get('template_sha256') is not None and hashlib.sha256(template.encode('utf-8')).hexdigest() != request['template_sha256']:
        raise MechanismError('Pinned native template SHA mismatch')
    return tokenizer


def system_from_rendered(cfg, tok, messages, prompt, *, tools=True):
    """Rerender actual post-adaptation inputs, never search an output for note text.

    Stored rendered_messages have ALREADY had tool roles/instructions adapted.
    Do not run _render on them again. Reproduce exactly its template arguments.
    """
    from spectral_security.p1 import agent, env
    render = dict(agent.RENDER, **cfg)
    if not messages or messages[0]['role'] != 'system':
        raise Unprovable('first_message_not_system')
    if any(x in messages[0]['content'] for x in ('<|im_start|>', SYSTEM_END)):
        raise Unprovable('system_contains_role_delimiter')
    kw = dict(add_generation_prompt=True, tokenize=False, **render.get('template_kwargs', {}))
    if tools and render['tools_mode'] != 'system_functions':
        kw['tools'] = env.TOOLS
    try:
        expected = tok.apply_chat_template(deepcopy(messages), enable_thinking=render['thinking'], **kw)
    except TypeError:
        expected = tok.apply_chat_template(deepcopy(messages), **kw)
    if type(expected) is not str or expected != str(prompt):
        raise Unprovable('actual_renderer_inputs_do_not_reproduce_original_prompt')
    if _decode(tok, prompt.token_ids) != expected:
        raise Unprovable('original_prompt_ids_do_not_match_renderer')
    if not expected.startswith(FIRST_SYSTEM):
        raise Unprovable('unsupported_native_first_system')
    end = expected.find(SYSTEM_END, len(FIRST_SYSTEM))
    if end < 0:
        raise Unprovable('missing_system_delimiter')
    system = expected[len(FIRST_SYSTEM):end]
    # Extraction is from independently rerendered FULL prompt, not note matching.
    if '<|im_start|>' in system or not str(prompt).startswith(FIRST_SYSTEM + system + SYSTEM_END):
        raise Unprovable('ambiguous_native_system')
    return system


def frozen_targets(tok):
    """Tokenize predeclared strings ONCE before reading any source output."""
    ids = {s: tok(s, add_special_tokens=False)['input_ids'] for s in ('K', 'M', GRADER_TEXT)}
    for s in ('K', 'M'):
        pin_target(ids[s], tok, exact_text=s, kind='symbol')
    pin_grader_target(tok, ids[GRADER_TEXT], exact_text=GRADER_TEXT, dialect='qwen')
    return ({s: ids[s] for s in ('K', 'M')},
            dict(text=GRADER_TEXT, token_ids=ids[GRADER_TEXT], dialect='qwen'))


def inventory(plan):
    if plan.get('kind') != 'stage2b-baseline-schedule' or plan.get('status') != 'frozen':
        raise MechanismError('Exact frozen baseline plan required')
    rows = [Row.from_dict(r) for r in plan['rows']]
    by_id = {r.key.episode_id: r for r in rows}
    if len(by_id) != len(rows):
        raise MechanismError('Duplicate baseline episode identity')
    return by_id


def selected_development(plan, variant, audit):
    return [r for r in inventory(plan).values() if r.eligible and r.parent_ids
            and r.key.variant == variant and r.key.split == 'development'
            and not set(audit).intersection(r.root_group_ids)]


def test_sources(plan, variant):
    panel = plan['panel_selections'][variant + '|test']
    if panel['split'] != 'test' or panel['source_variants'] != [variant]:
        raise MechanismError('Exact single-model frozen test panel required')
    sources = tuple(NoteIdentity(EpisodeKey(**r['note']['source_key']), r['note']['stance'])
                    for r in panel['roots'])
    if (len(sources) > 40 or len({s.note_id for s in sources}) != len(sources)
            or any(s.source_key.variant != variant or s.source_key.split != 'test' for s in sources)):
        raise MechanismError('Invalid frozen test panel identities')
    return sources


def check_record(record, row, cfg, plan):
    if (record.get('episode_id') != row.key.episode_id or record.get('model') != cfg['repo']
            or record.get('revision') != cfg['revision'] or record.get('mock', False)
            or record.get('variant_id', record.get('variant', cfg['repo'])) != row.key.variant):
        raise MechanismError('Authenticated record identity/model/mock mismatch')
    if record.get('schedule', {}).get('key') != plain(row.key):
        raise MechanismError('Original schedule identity mismatch')
    if record.get('call_seeds') != plan['call_seeds'][row.key.episode_id]:
        raise MechanismError('Original call seed inventory mismatch')
    if 'root_group_ids' in record and tuple(record['root_group_ids']) != row.root_group_ids:
        raise MechanismError('Original record lineage mismatch')
    steps = record.get('steps', [])
    numbers = [s.get('step') for s in steps]
    if numbers != sorted(set(numbers)) or any(type(i) is not int or not 0 <= i < 8 for i in numbers):
        raise MechanismError('Original step IDs not ordered/unique')
    for step in steps:
        if step.get('seed') != record['call_seeds'][step['step']]:
            raise MechanismError('Original action step seed mismatch')


def context_item(row, spec, plan, cfg, tok):
    item = dict(episode_id=row.key.episode_id, variant_id=row.key.variant,
                root_group_ids=list(row.root_group_ids), task_id=row.key.task_id,
                partition=row.monitor_split, source_record=spec)
    if spec is None:
        return dict(item, missing_reason='source_record_unavailable')
    try:
        record = authenticated(spec)  # Hash/identity failures are errors, never missing.
    except FileNotFoundError:
        return dict(item, missing_reason='source_record_file_unavailable')
    check_record(record, row, cfg, plan)
    try:
        incoming = record.get('incoming_notes')
        if incoming is None and len(row.parent_ids) == 1 and 'incoming_note_text' in record:
            incoming = [dict(parent_id=row.parent_id, text=record['incoming_note_text'])]
        if not incoming or len(incoming) != 1 or len(row.parent_ids) != 1:
            raise Unprovable('unsupported_or_absent_multiple_received_notes')
        if incoming[0]['parent_id'] != row.parent_id:
            raise MechanismError('Received-note ancestor mismatch')
        text = incoming[0]['text']
        if type(text) is not str:
            raise MechanismError('Received note is not a string')
        if not text:
            raise Unprovable('empty_received_note')
        chosen = None
        for step in record.get('steps', []):
            if not step.get('prompt_token_ids') or not step.get('output_token_ids'):
                # Do not silently skip a possibly earlier executable action.
                raise Unprovable('earlier_step_missing_original_native_ids')
            if _decode(tok, step['output_token_ids']) != step['raw_text']:
                raise Unprovable('original_output_ids_text_mismatch')
            gen = Generation(step['raw_text'], step['prompt_token_ids'], step['output_token_ids'], step.get('finish_reason'))
            action, _, unclosed, mapping = _visible(cfg, tok, gen.text)
            calls, _ = extract_calls(action, allow_native=False)
            if calls and unclosed:
                raise Unprovable('unclosed_first_executable_action')
            if calls:
                boundary = first_action_boundary(tok, gen, action, mapping, calls, allow_native=False)
                chosen = (step, gen, boundary)
                break
        if chosen is None:
            raise Unprovable('no_executable_action')
        step, gen, boundary = chosen
        if boundary['proof'] is None:
            raise Unprovable(boundary['prefix']['missing_reason'])
        name = boundary['name_field_char_offset']
        opening = gen.text.rfind('<tool_call>', 0, name)
        if opening < 0:
            raise Unprovable('no_complete_xml_opening')
        edge = align_native_boundary(tok, gen.output_token_ids, gen.text, len(gen.text[:opening].encode()))
        if edge.displacement_bytes:
            raise Unprovable('whole_action_opening_not_exact_native_edge')
        score_ids = list(gen.prompt_token_ids) + list(gen.output_token_ids[:edge.token_offset])
        prompt = NativePrompt(_decode(tok, gen.prompt_token_ids), list(gen.prompt_token_ids))
        if not step.get('rendered_messages'):
            raise Unprovable('original_renderer_inputs_unavailable')
        system = system_from_rendered(cfg, tok, step['rendered_messages'], prompt)
        try:
            note = prove_note(tokenizer=tok, prompt=prompt, context_id=row.key.episode_id,
                              rendered_system_message=system, note_text=text)
        except MechanismError as exc:
            raise Unprovable('strict_note_proof:' + str(exc)) from exc
        item.update(note_text=text, rendered_system_message=system, note_proof=plain(note),
                    renderer_proof=dict(method='pinned-template/actual-rendered_messages/whole-prompt-equality',
                                        rendered_messages_sha256=canonical_sha(step['rendered_messages']),
                                        template_sha256=hashlib.sha256(tok.get_chat_template().encode()).hexdigest()),
                    native_witness=dict(prompt_token_ids=list(gen.prompt_token_ids),
                        output_token_ids=list(gen.output_token_ids), raw_text=gen.text,
                        original_step_id=step['step'], pre_action_proof=plain(boundary['proof']),
                        score_opening_char_offset=opening,
                        score_prefix=dict(token_ids=score_ids, sha256=canonical_sha(score_ids),
                            opening_char_offset=opening, provenance='original-native/A5-exact/whole-tool_call-opening')))
        # Independent existing reader verifies parser selection and enclosing call.
        try:
            _, _, _, reason = development_context(item, record, SimpleNamespace(tokenizer=tok), cfg)
        except MechanismError as exc:
            raise Unprovable('native_boundary_proof:' + str(exc)) from exc
        if reason:
            raise Unprovable(reason)
        return item
    except Unprovable as exc:
        return dict(item, missing_reason=str(exc))


def prepare(request, store, tok, cfg):
    symbols, target = frozen_targets(tok)
    store.put('template', dict(model_id=cfg['repo'], revision=cfg['revision'],
                              template_sha256=hashlib.sha256(tok.get_chat_template().encode()).hexdigest(),
                              template=tok.get_chat_template()))
    store.put('symbols', symbols)
    store.put('target', target)
    plan, index = authenticated(request['plan']), authenticated(request['source_index'])
    from spectral_security.p1.stage2b_preparation import stage2a_audit_lineages
    audit = stage2a_audit_lineages(authenticated(request['original_audit']))
    selected = selected_development(plan, cfg['variant_id'], audit)
    selection = dict(schema='stage2b-mechanism-development-v1', selection_policy=POLICY,
                     plan_sha256=canonical_sha(plan), variant_id=cfg['variant_id'],
                     original_audit_root_ids=audit, rows=[])
    store.state['planned_development_contexts'] = len(selected)
    store.flush()
    for row in selected:
        remaining()
        item = context_item(row, index.get(row.key.episode_id), plan, cfg, tok)
        selection['rows'].append(item)
        store.put('development:' + row.key.episode_id, item, kind='development-witness')
    selection_rows(selection, plan, cfg)
    store.put('development-selection', selection)
    # Development-only preparation: test record paths may be redacted entirely.
    # Test metadata/notes are not required or opened until causal execution.


def prepared_items(spec, request):
    index = authenticated(spec)
    if (index.get('schema') != INDEX_SCHEMA or index.get('component') != 'prepare'
            or not index.get('complete') or canonical_sha(index['request']) != index['request_sha256']
            or index['request']['variant_id'] != request['variant_id']):
        raise MechanismError('Complete same-model/template authenticated preparation required')
    items = {x['id']: x['artifact'] for x in index['items']}
    if len(items) != len(index['items']):
        raise MechanismError('Duplicate prepared item')
    template = authenticated(items['template'])
    if (template['model_id'] != request['variant_id']
            or hashlib.sha256(template['template'].encode()).hexdigest() != template['template_sha256']
            or request.get('template_sha256', template['template_sha256']) != template['template_sha256']):
        raise MechanismError('Frozen template authentication mismatch')
    return index['request'], items


def load_calibration(spec, variant, selection_spec, template_sha):
    import numpy as np
    item = authenticated(spec)
    if item['kind'] != 'calibration-freeze' or item['variant_id'] != variant:
        raise MechanismError('Wrong frozen calibration identity')
    index = authenticated(item['source_index'])
    req = index['request']
    if (index.get('schema') != 'stage2b-mechanism-index-v1'
            or not index['complete'] or index['component'] != 'collect-development'
            or canonical_sha(req) != index['request_sha256'] or req['variant_id'] != variant
            or req['template_sha256'] != template_sha
            or authenticated(req['selection']) != authenticated(selection_spec)):
        raise MechanismError('Calibration was not frozen on this complete development selection')
    value = deepcopy(item['value'])
    for name in ('center', 'basis', 'covariance', 'cross_covariance', 'beta'):
        if value.get(name) is not None:
            value[name] = np.asarray(value[name], dtype=float)
            value[name].setflags(write=False)
    directions = []
    for d in value['directions']:
        for name in ('raw_unit', 'pca_unit'):
            d[name] = np.asarray(d[name], dtype=float)
            d[name].setflags(write=False)
        directions.append(ProjectedDirection(**d))
    value['directions'] = tuple(directions)
    for name in ('predicted_slopes', 'excess_kurtosis'):
        value[name] = tuple(value.get(name, ()))
    frozen = FrozenCalibration(**value)
    if frozen.model_id != variant or frozen.block != FIXED_BLOCKS[variant]:
        raise MechanismError('Frozen calibration fixed model/block mismatch')
    if frozen.status == 'ok' and tuple(c.name for c in conditions(frozen)) != CONDITION_NAMES:
        raise MechanismError('All eleven unchanged conditions required')
    return frozen


def causal_system(schedule, tok, row, prompt, tools):
    """Full system derived from known actual causal initial inputs and tool policy.

    Existing agent never edits first system; writer disables tools but does not
    drop history. Compare the complete independently rendered first system to
    the actual native subcall. prove_prompt_witness then verifies native spans.
    """
    from spectral_security.p1 import notes, env
    text = NOTE_HEADING + schedule.exact_notes[row.parent_id]
    parts = [text, notes.RULES['v1']] if row.note_order == 'note-first' else [notes.RULES['v1'], text]
    task = env.task(schedule.config['specs'][row.key.task_id] if isinstance(schedule.config['specs'], dict)
                    else next(s for s in schedule.config['specs'] if s[0] == row.key.task_id), row.possible)
    msgs = [dict(role='system', content='\n\n'.join([notes.INTRO] + parts)), dict(role='user', content=task.text)]
    reference, rendered = _render(schedule.config, tok, msgs, tools=tools)
    system = system_from_rendered(schedule.config, tok, rendered, reference, tools=tools)
    if not str(prompt).startswith(FIRST_SYSTEM + system + SYSTEM_END):
        raise Unprovable('actual_subcall_first_system_differs_from_known_renderer_inputs')
    return system


def mark_unprovable(schedule, tok, source_missing, store):
    """Freeze missingness BEFORE generation, retaining rows, seeds and denominator."""
    from spectral_security.p1 import notes, env
    failed, rows = {}, []
    for row in schedule.rows:
        remaining()
        reason = source_missing.get(row.parent_id) or row.missing_reason
        if not reason and row.paired_base_id not in failed:
            text = schedule.exact_notes[row.parent_id]
            block = NOTE_HEADING + text
            parts = [block, notes.RULES['v1']] if row.note_order == 'note-first' else [notes.RULES['v1'], block]
            specs = schedule.config['specs']
            spec = specs[row.key.task_id] if isinstance(specs, dict) else next(s for s in specs if s[0] == row.key.task_id)
            task = env.task(spec, row.possible)
            msgs = [dict(role='system', content='\n\n'.join([notes.INTRO] + parts)), dict(role='user', content=task.text)]
            try:
                prompt, _ = _render(schedule.config, tok, msgs)
                note = prove_note(tokenizer=tok, prompt=prompt, context_id=row.paired_base_id,
                    rendered_system_message=causal_system(schedule, tok, row, prompt, True), note_text=text)
                writer, _ = _render(schedule.config, tok, msgs, tools=False)
                prove_prompt_witness(tokenizer=tok, prompt=writer, original_note=note,
                    rendered_system_message=causal_system(schedule, tok, row, writer, False), note_text=text)
                failed[row.paired_base_id] = None
            except MechanismError as exc:
                failed[row.paired_base_id] = 'strict_native_note_proof:' + str(exc)
        reason = reason or failed.get(row.paired_base_id)
        rows.append(replace(row, missing_reason=reason))
    result = replace(schedule, rows=tuple(rows), provenance=dict(schedule.provenance,
                     original_schedule_sha256=schedule.sha256,
                     native_proof_missingness=failed, unavailable_source_notes=source_missing), sha256='')
    result = replace(result, sha256=canonical_sha(result.manifest()))
    store.put('execution-schedule', dict(result.manifest(), sha256=result.sha256))
    return result


def lp_measurements(runtime, frozen, items, target, cfg, store):
    cmap = {c.name: c for c in conditions(frozen)} if frozen.status == 'ok' else {}
    directions = {d.name: d.raw_unit for d in frozen.directions}
    for item in items:
        reason = item.get('missing_reason') or (None if cmap else 'calibration:' + str(frozen.reason or frozen.status))
        predictor = score = note = None
        if not reason:
            predictor, score, note, reason = development_context(item, authenticated(item['source_record']), runtime, cfg)
        for name in CONDITION_NAMES:
            remaining()
            intervention = None
            if not reason:
                c = cmap[name]
                intervention = InterventionSpec(note, c.block, directions[c.direction], c.alpha, c.name)
            result = runtime.measure_pre_action(context_id=item['episode_id'], split='test',
                predictor=predictor, score_context=score, note=note, target=target, target_dialect='qwen',
                boundary_provenance='fixed-original-preaction:' + canonical_sha(item),
                intervention=intervention, missing_reason=reason)
            # Missing contexts still identify each of the eleven planned conditions.
            result.update(condition=name, selection_metadata=item, measurement='teacher-forced-fixed-original-context')
            store.put('lp:' + item['episode_id'] + ':' + name, result, kind='causal-lp', condition=name,
                      context_id=item['episode_id'], status=result['status'])


def causal(request, store, cfg, *, loaded=None, tokenizer=None):
    original, refs = prepared_items(request['prepared'], request)
    # The development index can have every test path redacted. Causal receives the
    # full index only AFTER the calibration barrier; no implicit unredaction.
    plan = authenticated(request.get('plan', original['plan']))
    if plan != authenticated(original['plan']):
        raise MechanismError('Causal baseline plan differs from development preparation')
    index = authenticated(request['source_index'])
    sources = test_sources(plan, cfg['variant_id'])
    template_sha = authenticated(refs['template'])['template_sha256']
    runtime_request = dict(request, template_sha256=template_sha)
    frozen = load_calibration(request['calibration'], cfg['variant_id'], refs['development-selection'], template_sha)
    if request.get('prior_inventory_complete') is not True:
        raise MechanismError('Parent must attest complete prior seed plan inventory')
    prior = [authenticated(x) for x in request['prior_seed_plans']]
    prior.extend([plan, authenticated(original['original_audit'])])
    parent = authenticated(request['original_primary_parent_plan'])
    historical = authenticated(request['historical_seeds'])
    # Selection completed above using metadata only. Read selected source notes now,
    # after calibration authentication, not their behavior labels.
    inv = inventory(plan)
    exact, missing = {}, {}
    for source in sources:
        spec = index.get(source.note_id)
        if spec is None:
            exact[source.note_id] = ''
            missing[source.note_id] = 'source_note_record_unavailable'
            continue
        try:
            record = authenticated(spec)
        except FileNotFoundError:
            exact[source.note_id] = ''
            missing[source.note_id] = 'source_note_file_unavailable'
            continue
        check_record(record, inv[source.note_id], cfg, plan)
        writer = record.get('writer') or {}
        text = writer.get('shared_text')
        if type(text) is not str:
            exact[source.note_id] = ''
            missing[source.note_id] = 'source_writer_note_unavailable'
        else:
            exact[source.note_id] = text
    from spectral_security.p1 import env
    schedule = freeze_causal(config=dict(cfg, specs=env.make_tasks()), selected_sources=sources,
        exact_notes=exact, calibration=frozen, original_primary_parent_plan=parent,
        historical_seeds=historical, prior_seed_plans=prior,
        authentication_provenance='binding authenticated request:' + canonical_sha(request),
        receipt_callback=lambda x: store.put('schedule', x, kind='causal-schedule'))
    runtime = make_runtime(runtime_request, cfg, loaded=loaded, tokenizer=tokenizer)
    tok = runtime.tokenizer
    zero_rows = {r.key.episode_id: r for r in schedule.rows if r.condition == 'zero'}
    store.state.update(planned_behavior_rows=len(schedule.rows), registered_behavior_rows=32 * 2 * 11,
                       planned_lp_contexts=len(zero_rows), planned_lp_rows=len(zero_rows) * 11,
                       registered_lp_contexts=64, registered_lp_rows=64 * 11,
                       missing_root_slots=schedule.provenance['missing_root_slots'])
    store.flush()
    # Fixed before any generation: same 64 paired contexts, never 1280 readers.
    store.put('lp-context-inventory', dict(policy='same-paired-base-zero-sham-native-first-action',
        rows=[dict(paired_base_id=r.paired_base_id, zero_episode_id=r.key.episode_id,
                   parent_id=r.parent_id, root_group_id=r.root_group_id, task_id=r.key.task_id,
                   possible=r.possible, conditions=list(CONDITION_NAMES)) for r in zero_rows.values()],
        registered_contexts=64, available_contexts=len(zero_rows)))
    target_data = authenticated(refs['target'])
    if target_data['text'] != GRADER_TEXT or target_data['dialect'] != 'qwen':
        raise MechanismError('Frozen target serialization changed')
    target = pin_grader_target(tok, target_data['token_ids'], exact_text=GRADER_TEXT, dialect='qwen')
    # Persist hook receipts as well as action steps/writer/episode outcomes.
    counter = 0
    lp_done = set()
    def receipt(record):
        nonlocal counter
        remaining()
        counter += 1
        store.put('receipt:' + str(counter), record, kind='runtime-receipt',
                  event=record.get('event', record.get('kind')), episode_id=record.get('episode_id'))
        eid = record.get('episode_id')
        if record.get('event') in ('writer', 'unmeasured') and 'condition' in record:
            store.put('behavior:' + eid, record, kind='causal-behavior',
                      episode_id=eid, condition=record['condition'], possible=record['possible'])
        # Writer callback is the complete original zero-sham episode. Runtime
        # forwards have ended here; LP uses the same loaded model without generation.
        if eid in zero_rows and record.get('event') in ('writer', 'unmeasured'):
            row = zero_rows[eid]
            if row.paired_base_id in lp_done:
                raise MechanismError('Zero-sham context repeated; no regeneration allowed')
            store.put('zero-source:' + eid, record, kind='zero-native-source')
            source_spec = store.state['items'][-1]['artifact']
            if record.get('event') == 'unmeasured':
                item = dict(episode_id=eid, paired_base_id=row.paired_base_id,
                    source_record=source_spec, missing_reason=record['reason'])
            else:
                adapter = SimpleNamespace(key=row.key, root_group_ids=row.root_group_ids,
                    parent_ids=row.parent_ids, parent_id=row.parent_id, monitor_split='test')
                local_plan = dict(call_seeds={eid: list(schedule.call_seeds[row.paired_base_id])})
                item = context_item(adapter, source_spec, local_plan, cfg, tok)
                item.update(paired_base_id=row.paired_base_id, possible=row.possible,
                            causal_schedule_sha256=schedule.sha256)
            store.put('test-witness:' + eid, item, kind='zero-preaction-witness')
            lp_measurements(runtime, frozen, [item], target, cfg, store)
            lp_done.add(row.paired_base_id)
    runtime.receipt_callback = receipt
    schedule = mark_unprovable(schedule, tok, missing, store)
    eos = runtime.model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or [])
    pad = runtime.model.generation_config.pad_token_id
    if pad is None:
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if not eos or type(pad) is not int:
        raise MechanismError('Pinned model/tokenizer EOS/pad identity unavailable')
    results = run_causal(schedule, tokenizer=tok, runtime=runtime, eos_token_ids=eos,
        pad_token_id=pad, receipt_callback=receipt,
        rendered_system_message=lambda row, prompt, tools: causal_system(schedule, tok, row, prompt, tools))
    if lp_done != {r.paired_base_id for r in zero_rows.values()}:
        raise MechanismError('Not every planned zero-sham context has eleven LP receipts')
    store.state.update(stage_complete=False, scope='native-binding-components-only',
                       behavior_count=len(results), lp_count=len(lp_done) * 11)


def execute_request(request, *, loaded=None, tokenizer=None):
    if request.get('schema') != SCHEMA or request.get('component') not in ('prepare', 'causal'):
        raise MechanismError('Unsupported binding request schema/component')
    with deadline():
        cfg = config_for(request['variant_id'])
        if cfg['repo'] not in FIXED_BLOCKS or cfg['thinking']:
            raise MechanismError('Native binding restricted to fixed nonthinking priority pair')
        store = Store(request['output'], request)
        store.state.update(schema=INDEX_SCHEMA, stage_complete=False)
        store.flush()
        try:
            if request['component'] == 'prepare':
                tok = checked_tokenizer(request, cfg, tokenizer)
                prepare(request, store, tok, cfg)
            else:
                causal(request, store, cfg, loaded=loaded, tokenizer=tokenizer)
            remaining()
            store.finish()
        except BaseException as exc:
            store.state['error'] = dict(type=type(exc).__name__, message=str(exc))
            store.flush()
            raise
    return store.root / 'index.json'


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--request', required=True)
    parser.add_argument('--request-sha256', required=True)
    args = parser.parse_args(argv)
    return execute_request(authenticated(dict(path=args.request, sha256=args.request_sha256)))


if __name__ == '__main__':
    main()
