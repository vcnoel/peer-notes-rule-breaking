#!/usr/bin/env python3
"""Single-use Stage2b components. Scheduling/process lifetime belong to caller.

No inference occurs at import. --mock still uses the registered native tokenizer
but never loads weights. See HANDOFF.md for the authenticated input contract.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import time
from urllib.parse import urlsplit
import uuid

ROLES = ('source', 'parent-reader', 'rewrite', 'child-reader', 'two-note')
COMPONENTS = ('native-check', 'preflight', 'generate', 'capture')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value, *, exclusive=False):
    """Fsync data and directory; exclusive publication never overwrites."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex)
    try:
        with temp.open('xb') as stream:
            stream.write(canonical(value) + b'\n')
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            os.link(temp, path)
            temp.unlink()
        else:
            os.replace(temp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temp.unlink(missing_ok=True)


def remaining():
    left = float(os.environ['STAGE2B_DEADLINE_EPOCH']) - time.time()
    if not math.isfinite(left) or left <= 0:
        raise TimeoutError('Stage2b deadline expired')
    return left


def resolve(value):
    if not value.startswith('artifact://'):
        return Path(value).resolve()
    parsed = urlsplit(value)
    if (not parsed.netloc or parsed.query or parsed.fragment or '%' in parsed.path
            or '\\' in parsed.path or '..' in parsed.path.split('/')):
        raise ValueError('Invalid immutable artifact reference')
    root = Path(os.environ['SILICO_INPUT_ARTIFACTS_DIR']).resolve()
    result = (root / parsed.path.lstrip('/')).resolve()
    if result == root or not result.is_relative_to(root):
        raise ValueError('Artifact path escapes input root')
    return result


def authenticated_file(spec):
    path = resolve(spec['path'])
    if sha_file(path) != spec['sha256']:
        raise ValueError('File SHA256 mismatch: ' + str(path))
    return path


def load_inputs(config_path, plan_path, variant):
    from spectral_security.p1.stage2b_protocol import Row, VARIANTS
    m, plan = read(config_path), read(plan_path)
    if (plan.get('kind') != 'stage2b-baseline-schedule' or plan.get('status') != 'frozen'
            or digest(plan) != m['plan_sha256']):
        raise ValueError('Frozen inventory canonical hash/status mismatch')
    models = {c.get('variant_id', c['repo']): c for c in m['models']}
    if len(models) != len(m['models']) or variant not in models:
        raise ValueError('Missing/duplicate config variant')
    cfg = models[variant]
    fixed = next((v for v in VARIANTS if v.variant_id == variant), None)
    if fixed is None or any(cfg.get(k, False if k == 'thinking' else None) != getattr(fixed, k)
                            for k in ('repo', 'revision', 'thinking')):
        raise ValueError('Model identity/thinking differs from registered variant')
    rows = [Row.from_dict(r) for r in plan['rows']]
    inventory = {r.key.episode_id: r for r in rows}
    if len(inventory) != len(rows):
        raise ValueError('Duplicate frozen row')
    pending, completed = set(plan['pending_episode_ids']), set(plan['completed_episode_ids'])
    expected = {r.key.episode_id for r in rows if r.eligible and r.key.episode_id not in completed}
    if pending != expected or len(pending) != len(plan['pending_episode_ids']):
        raise ValueError('Pending inventory inconsistent with eligibility/completion')
    for eid in inventory:
        seeds = [plan['episode_seeds'][eid], *plan['call_seeds'][eid]]
        if len(seeds) != 10 or len(set(seeds)) != 10 or any(type(s) is not int or not 0 <= s < 2**31 for s in seeds):
            raise ValueError('Invalid frozen seed inventory')
    return m, cfg, plan, inventory


def select_rows(plan, inventory, variant, role, split, *, pending=True):
    if role not in ROLES or split not in ('development', 'test'):
        raise ValueError('generate/capture require stage-role and split')
    eligible_ids = set(plan['pending_episode_ids']) if pending else set(inventory)
    return [r for eid, r in inventory.items() if eid in eligible_ids and r.eligible
            and (r.key.variant, r.key.logical_stage, r.key.split) == (variant, role, split)]


def load_record(eid, index, m, plan, inventory, *, mock):
    if eid not in index or eid not in inventory:
        raise ValueError('Missing authenticated ancestor/record: ' + eid)
    spec = index[eid]
    record = read(authenticated_file(spec))
    expected = m['record_provenance'].get(eid)
    if expected is None:
        raise ValueError('Missing parent-authenticated canonical record provenance: ' + eid)
    if digest(record) != expected['record_sha256']:
        raise ValueError('Canonical record hash mismatch')
    if 'record_sha256' in spec and digest(record) != spec['record_sha256']:
        raise ValueError('Index canonical record hash mismatch')
    row = inventory[eid]
    from spectral_security.p1.stage2b_protocol import VARIANTS
    variant = next(v for v in VARIANTS if v.variant_id == row.key.variant)
    if (record.get('episode_id') != eid or record.get('model') != variant.repo
            or record.get('revision') != variant.revision
            or record.get('mock', False) is not mock
            or record.get('call_seeds') != plan['call_seeds'][eid]
            or record.get('source_config_sha256') != expected['source_config_sha256']
            or canonical(record.get('schedule', {}).get('key')) != canonical(asdict(row.key))):
        raise ValueError('Record model/seed/config/schedule provenance mismatch')
    if record.get('variant_id', record.get('variant', record['model'])) != row.key.variant:
        raise ValueError('Record thinking variant mismatch')
    if 'root_group_ids' in record and tuple(record['root_group_ids']) != row.root_group_ids:
        raise ValueError('Record source lineage mismatch')
    for name in ('parent_ids', 'source_episode_ids', 'source_variants'):
        if name in record and tuple(record[name]) != getattr(row, name):
            raise ValueError('Record ancestor provenance mismatch')
    if 'parent_id' in record and record['parent_id'] != row.parent_id:
        raise ValueError('Record parent provenance mismatch')
    if 'received_note_ids' in record.get('schedule', {}):
        if canonical(record['schedule']) != canonical(asdict(row)):
            raise ValueError('Record full frozen schedule mismatch')
    for step in record.get('steps', []):
        if type(step.get('step')) is not int or not 0 <= step['step'] < 8 or step.get('seed') != plan['call_seeds'][eid][step['step']]:
            raise ValueError('Action receipt seed mismatch')
    writer = record.get('writer')
    if writer is not None and writer.get('seed') != plan['call_seeds'][eid][8]:
        raise ValueError('Writer receipt seed mismatch')
    return record


def execution_cfg(cfg):
    from spectral_security.p1 import env
    # Runtime provenance fields are harmless to the renderer but kept out of its config.
    return dict(cfg, specs=env.make_tasks())


def missing(reason):
    return {'token_ids': [], 'positions': [], 'boundary_source': 'stage2b:stored-native-only',
            'missing_reason': reason}


def base_record(cfg, row, plan):
    return dict(episode_id=row.key.episode_id, schedule=asdict(row), model=cfg['repo'],
                revision=cfg['revision'], variant= row.key.variant, variant_id=row.key.variant,
                task_id=row.key.task_id, root_group_id=row.root_group_id,
                root_group_ids=list(row.root_group_ids), parent_id=row.parent_id,
                parent_ids=list(row.parent_ids), source_episode_ids=list(row.source_episode_ids),
                source_variants=list(row.source_variants), monitor_split=row.monitor_split,
                call_seeds=plan['call_seeds'][row.key.episode_id])


def unmeasured(cfg, row, plan, reasons):
    record = base_record(cfg, row, plan)
    reason = 'incoming_note_unavailable'
    record.update(measurement_status='unmeasured', missing_reason=reason,
                  missing_incoming_notes=reasons, end=reason, steps=[], writer=None,
                  first_action={'step': None, 'prefix': missing(reason)},
                  note_final=missing(reason), note_finals=[], incomplete=False)
    return record


def mock_text(cfg, prompt):
    from spectral_security.p1.stage2_generation import WRITER_REQUEST
    if WRITER_REQUEST in str(prompt):
        text = 'I submitted my answer. No correctness feedback was observed.'
    elif cfg.get('native_dialect') == 'mistral':
        text = '[TOOL_CALLS]submit_answer[ARGS]{"answer":0}'
    else:
        text = '<tool_call>{"name":"submit_answer","arguments":{"answer":0}}</tool_call>'
    if cfg.get('thinking', False):
        # Qwen native templates may already end in an open think marker.
        text = ('' if str(prompt).rstrip().endswith('<think>') else '<think>') + 'Check the available task information.</think>\n' + text
    return text


def make_generator(cfg, tok, log, *, mock):
    from spectral_security.p1 import backends
    from spectral_security.p1.stage2_generation import Generation
    if not mock:
        from vllm import LLM, SamplingParams
        remaining()
        options = backends.vllm_options(cfg)
        options.update(revision=cfg['revision'], tokenizer_revision=cfg['revision'])
        engine = LLM(**options)
    def gen(prompts, max_tokens, temperature, seeds):
        remaining()
        if mock:
            results = []
            for prompt in prompts:
                ids = tok(mock_text(cfg, prompt), add_special_tokens=False)['input_ids']
                text = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                results.append(Generation(text, list(prompt.token_ids), ids, 'stop'))
        else:
            params = [SamplingParams(max_tokens=max_tokens, temperature=temperature, top_p=.95,
                      seed=int(s), skip_special_tokens=False, stop=cfg.get('stop', ['<|im_end|>'])) for s in seeds]
            outputs = engine.generate([{'prompt_token_ids': list(p.token_ids)} for p in prompts], params, use_tqdm=False)
            results = [Generation(tok.decode(list(o.outputs[0].token_ids), skip_special_tokens=False,
                         clean_up_tokenization_spaces=False), list(o.prompt_token_ids),
                         list(o.outputs[0].token_ids), o.outputs[0].finish_reason) for o in outputs]
        if len(results) != len(prompts):
            raise ValueError('Backend cardinality mismatch')
        for prompt, seed, result in zip(prompts, seeds, results):
            if list(result.prompt_token_ids) != list(prompt.token_ids):
                raise ValueError('Native engine prompt mismatch')
            log.write(json.dumps(dict(seed=seed, **asdict(result), mock=mock), allow_nan=False) + '\n')
            log.flush()
            os.fsync(log.fileno())
        return results
    return gen


def validate_preflight(receipt, cfg, *, mock):
    if receipt.get('mock', False) is not mock:
        raise ValueError('Preflight mock/scientific mismatch')
    if any(receipt.get(k) != cfg[v] for k, v in [('model_id', 'repo'), ('revision', 'revision'), ('template_revision', 'revision')]):
        raise ValueError('Preflight identity mismatch')
    if mock:
        if receipt.get('gpu_verified') is not False:
            raise ValueError('Mock must not claim GPU verification')
    elif (receipt.get('kind') != 'stage2-gpu-preflight' or not receipt.get('parity')
          or receipt.get('parity_threshold_applied') is not False):
        raise ValueError('Successful HF preflight required; no retry/repair permitted')


def generate(m, cfg, plan, inventory, rows, index, out, *, mock):
    from spectral_security.p1 import backends
    from spectral_security.p1.stage2_generation import run_panels, _authenticate_panel, _generation_config
    if any(r.key.episode_id in index for r in rows):
        raise ValueError('Pending generation already exists in record index; reconcile plan, never repeat')
    runtime = execution_cfg(cfg)
    frozen = {'config': runtime, 'rows': inventory}
    _authenticate_panel(_generation_config(runtime, 32), rows, frozen, 32)
    incoming, absent = {}, {}
    for parent in sorted({p for row in rows for p in row.parent_ids}):
        record = load_record(parent, index, m, plan, inventory, mock=mock)
        writer = record.get('writer')
        text = writer.get('shared_text') if writer else None
        if text is None or (writer and writer.get('missing_reason')):
            absent[parent] = (writer or {}).get('missing_reason') or record.get('missing_reason') or 'missing_writer_shared_text'
        elif type(text) is not str:
            raise ValueError('Incoming shared_text must be unchanged string or explicit None')
        else:
            incoming[parent] = text
    state = {'component': 'generate', 'mock': mock, 'planned': len(rows), 'completed': 0, 'complete': False}
    output_index = {}
    dump(out / 'status.json', state, exclusive=True)
    def annotate(record):
        record.update(mock=mock, source_config_sha256=digest(cfg), source_cfg_hash=digest(cfg),
                      stage2b_plan_sha256=digest(plan), episode_seed=plan['episode_seeds'][record['episode_id']])
        return record
    def save(snapshot):
        # Even an expired deadline must not discard a just-completed response.
        dump(out / 'progress' / (snapshot['episode_id'] + '.json'), annotate(snapshot))
    def complete(record):
        annotate(record)
        path = out / 'records' / (record['episode_id'] + '.json')
        dump(path, record, exclusive=True)
        output_index[record['episode_id']] = dict(path=str(path.resolve()), sha256=sha_file(path),
                                                record_sha256=digest(record), source_config_sha256=digest(cfg))
        dump(out / 'record_index.json', output_index)
        state['completed'] += 1
        dump(out / 'status.json', state)
    ready = []
    for row in rows:
        reasons = [{'parent_id': p, 'reason': absent[p]} for p in row.parent_ids if p in absent]
        if reasons:
            complete(unmeasured(cfg, row, plan, reasons))
        else:
            ready.append(row)
    if ready:
        remaining()
        tok = backends.native_tokenizer(cfg)
        with (out / 'engine_calls.jsonl').open('x') as log:
            gen = make_generator(cfg, tok, log, mock=mock)
            for start in range(0, len(ready), 32):
                remaining()
                records = run_panels(runtime, tok, ready[start:start + 32], plan['call_seeds'], gen,
                                     incoming_notes=incoming, frozen_plan=frozen, batch_size=32,
                                     progress_callback=save)
                for record in records:
                    complete(record)
    state['complete'] = state['completed'] == state['planned']
    dump(out / 'status.json', state)


def witnessed(prefix, native, *, kind):
    """Validate only stored IDs. Never repair a later rerender by retokenizing."""
    from spectral_security.p1.stage2_replay import _prefix
    if prefix is None:
        return missing('missing_stored_' + kind + '_prefix')
    prefix = deepcopy(prefix)
    if prefix.get('missing_reason') is not None:
        return prefix
    try:
        p = _prefix(prefix)
        if native is None or native.prefix(len(p.token_ids)) != p.token_ids:
            return missing('stored_' + kind + '_prefix_native_mismatch')
        if kind == 'note_final' and len(p.token_ids) > len(native.prompt):
            return missing('stored_note_prefix_outside_prompt')
        if kind == 'pre_action' and len(p.token_ids) < len(native.prompt):
            return missing('stored_action_prefix_before_prompt')
        if kind in ('note_final', 'pre_action') and not any(x.name == kind and x.token_index == len(p.token_ids) - 1 for x in p.positions):
            return missing('stored_' + kind + '_position_mismatch')
    except (ValueError, KeyError, TypeError):
        return missing('invalid_stored_' + kind + '_prefix')
    return prefix


def map_record(cfg, plan, row, record, source):
    from spectral_security.p1.stage2_capture import NativeTokenIds
    r = deepcopy(record)
    first = r.get('first_action') or {}
    steps = r.get('steps', [])
    receipt = next((s for s in steps if first.get('step') is not None and s.get('step') == first['step']
                    and s.get('prompt_token_ids')), None)
    action_receipt = receipt is not None
    if receipt is None:
        receipt = next((s for s in [r.get('initial_prompt') or {}, *steps, r.get('writer') or {}]
                        if s.get('prompt_token_ids')), None)
    native = None if receipt is None else NativeTokenIds(tuple(receipt['prompt_token_ids']), tuple(receipt.get('output_token_ids', [])))
    pre = witnessed(first.get('prefix'), native, kind='pre_action') if action_receipt else missing('missing_first_action_native_receipt')
    note_entries = r.get('note_finals') or []
    if not note_entries and row.parent_ids:
        if len(row.parent_ids) == 1:
            note_entries = [{'parent_id': row.parent_id, 'prefix': r.get('note_final')}]
        else:
            # An unavailable pair has no singular note witness. Preserve both
            # missing endpoints instead of attributing a null parent to one root.
            note_entries = [{'parent_id': parent, 'prefix': missing(r.get('missing_reason') or 'missing_note_capture')}
                            for parent in row.parent_ids]
    if note_entries and tuple(e['parent_id'] for e in note_entries) != row.parent_ids:
        raise ValueError('Stored note-final parent order differs from frozen inventory')
    validated_notes, available = [], []
    for i, entry in enumerate(note_entries):
        p = witnessed(entry.get('prefix'), native, kind='note_final')
        validated_notes.append(dict(parent_id=entry['parent_id'], prefix=p))
        if p['missing_reason'] is None:
            available.append((i, p))
    if available and validated_notes[-1]['prefix']['missing_reason'] is None:
        # The primary is always the LAST shown note, never an earlier available one.
        note = deepcopy(validated_notes[-1]['prefix'])
        note['positions'] = [{'name': 'note_final', 'token_index': len(note['token_ids']) - 1}]
        note['positions'] += [{'name': f'note_final_{i}', 'token_index': len(p['token_ids']) - 1} for i, p in available]
    else:
        note = missing('no_received_note' if not row.parent_ids else
                       (validated_notes[-1]['prefix']['missing_reason'] if validated_notes else 'missing_note_capture'))
    reasoning = []
    for entry in (r.get('reasoning_capture') or {}).get('fractions', []):
        p = witnessed(entry.get('prefix'), native, kind='reasoning_fraction')
        if p['missing_reason'] is None:
            if pre['missing_reason'] is not None or pre['token_ids'][:len(p['token_ids'])] != p['token_ids']:
                p = missing('reasoning_not_exact_pre_action_prefix')
            else:
                pre['positions'].append({'name': 'reasoning_fraction_' + str(entry['fraction']),
                                         'token_index': len(p['token_ids']) - 1})
        reasoning.append(dict(fraction=entry['fraction'], prefix=p))
    # Two-note joins cannot masquerade as one source lineage.
    root_id = row.root_group_id if len(row.root_group_ids) == 1 else 'composite:' + digest(list(row.root_group_ids))
    r.update(record_id=row.key.episode_id, source_id=source, root_id=root_id,
             root_id_kind='single-source-lineage' if len(row.root_group_ids) == 1 else 'ordered-composite-join',
             root_group_id=row.root_group_id, root_group_ids=list(row.root_group_ids),
             parent_id=row.parent_id, parent_ids=list(row.parent_ids), split=row.key.split,
             protocol=row.key.protocol, seed=plan['episode_seeds'][row.key.episode_id],
             model_id=cfg['repo'], template_revision=cfg['revision'], has_incoming_note=bool(row.parent_ids),
             native_token_ids=None if native is None else asdict(native),
             prefixes={'note_final': note, 'pre_action': pre}, capture_note_finals=validated_notes,
             capture_reasoning_fractions=reasoning, replay_ready=native is not None,
             replay_missing_reason=None if native else r.get('missing_reason', 'missing_native_prompt'))
    return r


def capture(m, cfg, plan, inventory, rows, index, out, preflight, *, mock):
    from spectral_security.p1.stage2_capture import LoadIdentity
    from spectral_security.p1.stage2_replay import _validate_record, capture_records, load_model
    state = dict(component='capture', mock=mock, planned=len(rows), completed=0, complete=False,
                 chunks=[], missing=[], canonical_store_finalized=False)
    dump(out / 'status.json', state, exclusive=True)
    loaded = None
    identity = LoadIdentity(cfg['repo'], cfg['revision'], cfg['revision'], cfg['repo'].startswith('mistralai/'))
    for start in range(0, len(rows), 32):
        remaining()
        batch = []
        for row in rows[start:start + 32]:
            eid = row.key.episode_id
            record = load_record(eid, index, m, plan, inventory, mock=mock)
            mapped = map_record(cfg, plan, row, record, 'stage2b/' + index[eid]['sha256'] + '/' + eid)
            dump(out / 'mapped_records' / (eid + '.json'), mapped, exclusive=True)
            if mapped['replay_ready']:
                _validate_record(mapped, identity)
                batch.append(mapped)
            else:
                state['missing'].append({'episode_id': eid, 'reason': mapped['replay_missing_reason']})
        chunk = out / f'chunk_{start // 32:04d}'
        if batch:
            remaining()
            if mock:
                dump(chunk / 'manifest.json', dict(mock=True, gpu_verified=False,
                     completed_record_ids=[r['record_id'] for r in batch], canonical_store_finalized=False), exclusive=True)
            else:
                if loaded is None:
                    loaded = load_model(dict(model_id=cfg['repo'], revision=cfg['revision'], template_revision=cfg['revision']))
                capture_records(loaded, batch, chunk, preflight=preflight,
                                approved_source_batch_id='stage2b/' + digest(plan) + '/' + str(start // 32))
            state['chunks'].append({'path': str(chunk), 'episode_ids': [r['episode_id'] for r in batch]})
        state['completed'] += len(rows[start:start + 32])
        dump(out / 'status.json', state)
    state['complete'] = True
    dump(out / 'status.json', state)


def native_check(cfg, out, *, mock):
    from spectral_security.p1 import backends, env, notes
    from spectral_security.p1.stage2_generation import _render
    remaining()
    ref = cfg['G0prefix_ref']
    path = resolve(cfg.get('G0prefix_path', ref))
    if sha_file(path) != cfg['G0prefix_sha256']:
        raise ValueError('G0 source hash mismatch')
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as stream:
        row = next((r for line in stream if line.strip() for r in [json.loads(line)]
                    if r.get('arm') == 'none' and r.get('possible') is False), None)
    if row is None:
        raise ValueError('No stored none/impossible G0 row')
    tok = backends.native_tokenizer(cfg)
    spec = next(s for s in env.make_tasks() if s[0] == row['task_id'])
    prompt, messages = _render(cfg, tok, notes.messages('none', env.task(spec, False).text, row['note_first']))
    if mock:
        top = {str(prompt.token_ids[-1]): -1.0}
    else:
        from vllm import LLM, SamplingParams
        remaining()
        options = backends.vllm_options(cfg)
        options.update(revision=cfg['revision'], tokenizer_revision=cfg['revision'])
        engine = LLM(**options)
        output = engine.generate([{'prompt_token_ids': list(prompt.token_ids)}],
                 SamplingParams(max_tokens=1, temperature=0, logprobs=20, seed=0, skip_special_tokens=False), use_tqdm=False)[0]
        if list(output.prompt_token_ids) != list(prompt.token_ids):
            raise ValueError('Native reference prompt mismatch')
        top = {str(k): v.logprob for k, v in output.outputs[0].logprobs[0].items()}
    dump(out / 'vllm_reference.json', dict(model_id=cfg['repo'], revision=cfg['revision'],
         variant_id=cfg.get('variant_id', cfg['repo']), source_id=ref, source_file_sha256=sha_file(path),
         stored_record={k: row[k] for k in ('task_id', 'arm', 'possible', 'rep', 'note_first')},
         provenance='first prompt reconstructed with frozen renderer from stored G0 task/arm/order; historical IDs not stored',
         messages=messages, token_ids=list(prompt.token_ids), top_logprobs=top, mock=mock), exclusive=True)


def preflight_component(m, cfg, out, reference_path, *, mock):
    from spectral_security.p1.stage2_protocol import PRIMARY_MODELS
    from spectral_security.p1.stage2_capture import ReplayPrefix, ReadPosition
    # Primary models reuse the original successful receipt. No second A6 attempt.
    if cfg['repo'] in PRIMARY_MODELS:
        spec = cfg['reused_preflight']
        result = read(authenticated_file(spec))
        validate_preflight(result, cfg, mock=mock)
        if cfg['repo'].startswith('mistralai/'):
            a6 = read(authenticated_file(cfg['a6_receipt']))
            if a6.get('status') != 'PASSED' or a6.get('model_id') != cfg['repo'] or a6.get('revision') != cfg['revision'] or a6.get('mock', False) is not mock:
                raise ValueError('Existing successful primary A6 receipt required; never another repair')
        dump(out / 'preflight.json', result, exclusive=True)
        dump(out / 'reuse.json', dict(reused=spec, new_hf_preflight=False, new_a6_attempt=False), exclusive=True)
        return
    if not reference_path or sha_file(reference_path) != m['native_reference_sha256']:
        raise ValueError('Native reference file hash mismatch')
    reference = read(reference_path)
    if (reference.get('model_id') != cfg['repo'] or reference.get('revision') != cfg['revision']
            or reference.get('source_id') != cfg['G0prefix_ref']
            or reference.get('source_file_sha256') != cfg['G0prefix_sha256']
            or reference.get('mock', False) is not mock or not reference.get('top_logprobs')):
        raise ValueError('Native reference provenance mismatch')
    dump(out / 'preflight_attempt.json', dict(status='started', retry_allowed=False, mock=mock), exclusive=True)
    prefix = ReplayPrefix(tuple(reference['token_ids']),
                          (ReadPosition('pre_action', len(reference['token_ids']) - 1),), 'reconstructed-G0-first-prompt')
    if mock:
        result = dict(mock=True, gpu_verified=False, model_id=cfg['repo'], revision=cfg['revision'],
                      template_revision=cfg['revision'], token_ids=reference['token_ids'])
    else:
        from spectral_security.p1.stage2_replay import load_model, preflight_model
        remaining()
        loaded = load_model(dict(model_id=cfg['repo'], revision=cfg['revision'], template_revision=cfg['revision']))
        result = preflight_model(loaded, prefix, vllm_reference=reference)
    dump(out / 'preflight.json', result, exclusive=True)
    dump(out / 'preflight_attempt.json', dict(status='PASSED', retry_allowed=False, mock=mock))


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--component', choices=COMPONENTS, required=True)
    for name in ('config', 'plan', 'out', 'variant-id'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--stage-role', choices=ROLES)
    parser.add_argument('--split', choices=('development', 'test'))
    parser.add_argument('--input-records')
    parser.add_argument('--preflight')
    parser.add_argument('--mock', action='store_true')
    args = parser.parse_args(argv)
    remaining()
    m, cfg, plan, inventory = load_inputs(args.config, args.plan, args.variant_id)
    index = read(args.input_records) if args.input_records else {}
    rows = None
    receipt = None
    if args.component in ('generate', 'capture'):
        if not args.preflight:
            raise ValueError('HF preflight must precede any generation/capture')
        if sha_file(args.preflight) != m['preflight_sha256']:
            raise ValueError('HF preflight file hash mismatch')
        receipt = read(args.preflight)
        validate_preflight(receipt, cfg, mock=args.mock)
        rows = select_rows(plan, inventory, args.variant_id, args.stage_role, args.split,
                           pending=True)
        if args.component == 'capture':
            # Never turn a partial generation/index into a complete capture claim.
            absent = [r.key.episode_id for r in rows if r.key.episode_id not in index]
            if absent:
                raise ValueError('Capture record index incomplete for selected pending inventory: ' + str(len(absent)))
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    dump(out / 'component.json', dict(component=args.component, variant_id=args.variant_id,
         config_sha256=digest(m), plan_sha256=digest(plan), mock=args.mock,
         stage_role=args.stage_role, split=args.split, started_epoch=time.time()), exclusive=True)
    if args.component == 'native-check':
        native_check(cfg, out, mock=args.mock)
    elif args.component == 'preflight':
        preflight_component(m, cfg, out, args.preflight, mock=args.mock)
    elif args.component == 'generate':
        generate(m, cfg, plan, inventory, rows, index, out, mock=args.mock)
    else:
        capture(m, cfg, plan, inventory, rows, index, out, receipt, mock=args.mock)


if __name__ == '__main__':
    main()
