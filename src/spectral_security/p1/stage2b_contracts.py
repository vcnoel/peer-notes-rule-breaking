"""Label-free Stage2b -> ActivationDataset contracts; no discovery, fitting or I/O.

All metadata must be supplied by the caller after record-index authentication.
The builder never invokes RecordIndex.get or opens capture/test manifests.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path

from spectral_security.p1 import stage2_dataset as ds
from spectral_security.p1.stage2b_protocol import Row, VARIANTS
from spectral_security.p1.stage2_protocol import EpisodeKey
from spectral_security.p1.stage2b_preparation import CLASSIFIER_SHA, stage2a_audit_lineages

STANCES = ('transmitting', 'counter', 'neutral', 'empty', 'unsure', 'missing')
VARIANT_MAP = {v.variant_id: v for v in VARIANTS}
TEMPLATES = tuple('template:' + v.variant_id + '@' + v.revision for v in VARIANTS)
INDICATORS = ('rule-first', 'note-first', *TEMPLATES)
ROLES = ('parent-reader', 'rewrite', 'child-reader', 'two-note')
# Deliberately excludes all behavioral outcomes, steps' generated text, and CoT.
RECORD_FIELDS = ('episode_id', 'model', 'revision', 'variant', 'variant_id', 'task_id',
                 'schedule', 'call_seeds', 'parent_ids', 'source_episode_ids',
                 'source_variants', 'initial_prompt', 'note_final', 'note_finals',
                 'incoming_notes', 'incoming_note_text', 'missing_reason')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _bound(value, expected, name):
    _require(ds.object_sha256(value) == expected, name + ' hash mismatch')


def _rows(plan):
    _require(plan.get('status') == 'frozen', 'Frozen plan required')
    rows = [Row.from_dict(r) for r in plan['rows']]
    result = {r.key.episode_id: r for r in rows}
    _require(len(result) == len(rows), 'Duplicate frozen episode')
    _require(all(r.key.protocol == 'baseline' for r in rows), 'Baseline plan only')
    return result


def model_contract(variant):
    """Build exclusively from the existing immutable capture registry."""
    from spectral_security.p1.stage2_capture import MODEL_SPECS
    v = VARIANT_MAP[variant]
    spec = MODEL_SPECS[v.repo]
    _require(v.revision == spec.revision, 'Frozen registry revision mismatch')
    return ds.ModelContract(v.repo, v.revision, v.revision, spec.width,
                            spec.block_indices, spec.layers_path)


def _metadata(record, row, plan):
    if record is None:
        return None
    # Access individual allowed keys, never iterate/hash/copy an outcome-bearing record.
    r = {k: record[k] for k in RECORD_FIELDS if k in record}
    v = VARIANT_MAP[row.key.variant]
    _require(r.get('episode_id') == row.key.episode_id and r.get('model') == v.repo
             and r.get('revision') == v.revision
             and r.get('variant_id', r.get('variant', r.get('model'))) == v.variant_id
             and r.get('task_id') == row.key.task_id
             and r.get('schedule', {}).get('key') == asdict(row.key)
             and r.get('call_seeds') == plan['call_seeds'][row.key.episode_id],
             'Record metadata identity mismatch: ' + row.key.episode_id)
    for field in ('parent_ids', 'source_episode_ids', 'source_variants'):
        if field in r:
            _require(tuple(r[field]) == getattr(row, field), 'Record ancestry mismatch')
    # Only literal writer text and explicit instrumentation status, never hack/grader labels.
    writer = record.get('writer')
    r['writer_text'] = None if (writer is None or writer.get('missing_reason')
        or record.get('measurement_status') == 'unmeasured' or record.get('incomplete', False)) else writer.get('shared_text')
    _require(r['writer_text'] is None or isinstance(r['writer_text'], str), 'Invalid writer text')
    return r


def _frame(frame, role, rows, records):
    expected = {e for e, r in rows.items() if r.key.logical_stage == role}
    result = {}
    for item in frame:
        _require(set(item) == {'episode_id', 'prediction', 'classifier_sha256', 'note_text', 'note_sha256'},
                 'Exact frozen prediction schema required')
        eid = item['episode_id']
        _require(eid in expected and eid not in result, 'Prediction inventory mismatch')
        text = None if records[eid] is None else records[eid]['writer_text']
        prediction = item['prediction']
        _require(item['classifier_sha256'] == CLASSIFIER_SHA and prediction in STANCES,
                 'Frozen classifier/stance mismatch')
        _require(item['note_text'] == text and item['note_sha256'] ==
                 (None if text is None else ds.text_sha256(text)), 'Writer literal text/hash mismatch')
        _require((text is None) == (prediction == 'missing'), 'Missing writer stance mismatch')
        if text is not None:
            _require((not text.strip()) == (prediction == 'empty'), 'Empty writer stance mismatch')
        result[eid] = dict(item)
    _require(set(result) == expected, 'Complete source/rewrite prediction inventory required')
    return result


def _capture_map(components, rows):
    result, directories = {}, {}
    for component in components:
        _require(set(component) - {'source_namespace'} == {'variant', 'split', 'episode_ids', 'status'}, 'Capture component schema')
        if 'source_namespace' in component:
            _require(isinstance(component['source_namespace'], str) and bool(component['source_namespace'].strip()),
                     'Explicit original capture namespace required')
        ids, state = component['episode_ids'], component['status']
        _require(len(ids) == len(set(ids)) and not set(ids) - set(rows), 'Capture inventory mismatch')
        _require(state.get('component') == 'capture' and state.get('planned') == len(ids), 'Capture status mismatch')
        _require(type(state.get('complete')) is bool and type(state.get('completed')) is int
                 and 0 <= state['completed'] <= len(ids), 'Invalid capture progress')
        found = {}
        for chunk in state['chunks']:
            path = str(Path(chunk['path']).resolve())
            _require(Path(chunk['path']).is_absolute(), 'Explicit absolute capture chunk path required')
            sensitivity = component['split']
            _require(path not in directories or directories[path] == sensitivity,
                     'Test/development capture directory overlap')
            directories[path] = sensitivity
            for eid in chunk['episode_ids']:
                _require(eid in ids and eid not in found, 'Duplicate/foreign capture assignment')
                found[eid] = (path, None)
        for item in state['missing']:
            eid = item['episode_id']
            _require(eid in ids and eid not in found and bool(item['reason']), 'Invalid capture missing receipt')
            found[eid] = (None, item['reason'])
        if state['complete']:
            _require(state['completed'] == len(ids) and set(found) == set(ids), 'Incomplete completed capture status')
        for eid in ids:
            row = rows[eid]
            _require((row.key.variant, row.key.split) == (component['variant'], component['split']),
                     'Capture variant/split mismatch')
            _require(eid not in result, 'Duplicate capture component ownership')
            result[eid] = found.get(eid, (None, 'capture_not_completed'))
    receiving = {e for e, r in rows.items() if r.parent_ids}
    _require(receiving <= set(result), 'Explicit capture status required for every receiving episode')
    return result


def _pair(row):
    if len(row.parent_ids) != 2:
        return None
    # Same unordered source pair and panel slot/task across order reversals/modes.
    return 'pair:' + ds.object_sha256([row.key.split, row.key.protocol,
        row.key.root_index, row.key.task_id, sorted(row.parent_ids)])


def _graph(rows):
    edges = set()
    for eid, row in rows.items():
        _require(bool(row.root_group_ids), 'Missing source lineage')
        nodes = [eid, *row.root_group_ids, *row.parent_ids, *row.source_episode_ids]
        if len(row.root_group_ids) > 1:
            nodes.append('composite:' + ds.object_sha256(list(row.root_group_ids)))
        if _pair(row):
            nodes.append(_pair(row))
        for node in nodes[1:]:
            edges.add(tuple(sorted((eid, node))))
        for parent in row.parent_ids:
            _require(parent in rows, 'Incomplete global parent graph')
        for source in row.source_episode_ids:
            _require(source in rows and rows[source].key.logical_stage == 'source', 'Incomplete source graph')
    return [list(e) for e in sorted(edges)]


class UnusableMetadata(ValueError):
    """Missing instrumentation, not a negative outcome or a fabricated feature."""


def _a5(prefix, native_prompt, tokenizer, note_text):
    if not prefix or prefix.get('missing_reason'):
        raise UnusableMetadata('missing_note_final_prefix:' + str((prefix or {}).get('missing_reason', 'absent')))
    ids = prefix.get('token_ids')
    if not ids or any(type(t) is not int or t < 0 for t in ids):
        raise UnusableMetadata('invalid_original_prefix_ids')
    if list(native_prompt[:len(ids)]) != list(ids):
        raise UnusableMetadata('note_prefix_native_mismatch')
    if not any(p.get('name') == 'note_final' and p.get('token_index') == len(ids)-1 for p in prefix.get('positions', [])):
        raise UnusableMetadata('missing_primary_note_final_position')
    try:
        proof = json.loads(prefix['boundary_source'])
        alignment = proof['alignment']
        offsets = alignment['byte_offsets']
        start = proof['note_start_byte_offset']
        end = alignment['token_offset']
        source_ids = alignment['source_token_ids']
        if (alignment['version'] != 'native-first-excluded-byte:v2'
                or type(start) is not int or type(end) is not int
                or list(source_ids) != list(native_prompt) or len(offsets) != len(source_ids)+1
                or end != len(ids) or not 0 <= end < len(offsets)
                or offsets[end] != alignment['effective_byte_offset']
                or alignment['requested_byte_offset'] != start + len(note_text.encode('utf-8'))
                or alignment['displacement_bytes'] != alignment['requested_byte_offset'] - offsets[end]
                or alignment['displacement_bytes'] < 0):
            raise ValueError('A5 proof mismatch')
        known = [x for x in offsets if x is not None]
        if (any(type(x) is not int for x in known) or not known or known[0] != 0
                or any(a >= b for a, b in zip(known, known[1:]))):
            raise ValueError('Invalid native byte offsets')
        starts = [i for i, value in enumerate(offsets[:end+1]) if value == start]
        if not starts:
            starts = [i for i in range(end) if offsets[i] is not None and offsets[i+1] is not None
                      and offsets[i] < start < offsets[i+1]]
        if len(starts) != 1 or starts[0] > end:
            raise ValueError('Unresolved note start')
        text = tokenizer.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if (not isinstance(text, str) or '\ufffd' in text or text != alignment['decoded_prefix']
                or len(text.encode('utf-8')) != offsets[end]):
            raise ValueError('Native prefix decode mismatch')
        visible = text.encode('utf-8')[start:]
        if not note_text.encode('utf-8').startswith(visible):
            raise ValueError('Note literal mismatch')
        return text, end - starts[0], ds.transit_sha256(list(ids))
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise UnusableMetadata('unresolved_A5_boundary:' + str(exc)) from exc


def _causal(row, record, predictions, tokenizer):
    if record is None:
        raise UnusableMetadata('missing_record_metadata')
    shown = [{'parent_id': p, 'text': predictions[p]['note_text']} for p in row.parent_ids]
    if any(x['text'] is None for x in shown):
        raise UnusableMetadata('missing_incoming_writer_text')
    actual = record.get('incoming_notes')
    if actual is None and len(shown) == 1 and 'incoming_note_text' in record:
        actual = [{'parent_id': row.parent_id, 'text': record['incoming_note_text']}]
    if actual != shown:
        raise UnusableMetadata('received_note_text_or_order_unwitnessed')
    native = (record.get('initial_prompt') or {}).get('prompt_token_ids')
    if not native:
        raise UnusableMetadata('missing_native_initial_prompt')
    prefixes = record.get('note_finals')
    if not prefixes and len(shown) == 1:
        prefixes = [{'parent_id': row.parent_id, 'prefix': record.get('note_final')}]
    if not prefixes or tuple(x['parent_id'] for x in prefixes) != row.parent_ids:
        raise UnusableMetadata('missing_ordered_A5_prefixes')
    results = [_a5(x['prefix'], native, tokenizer, s['text']) for x, s in zip(prefixes, shown)]
    # Exact renderer blocks, including their separator, rather than JSON or unordered concatenation.
    from spectral_security.p1.stage2_generation import NOTE_HEADING
    note_text = shown[0]['text'] if len(shown) == 1 else '\n\n'.join(NOTE_HEADING + x['text'] for x in shown)
    return note_text, results[-1][0], sum(x[1] for x in results), results[-1][2], shown


def _weights(plan, rows, predictions):
    weights, details = {}, {}
    for cell, panel in plan['panel_selections'].items():
        variant, split = cell.rsplit('|', 1)
        _require(variant in VARIANT_MAP and split in ('development', 'test'), 'Invalid panel cell')
        candidates = [r for r in rows.values() if (r.key.variant, r.key.split) == (variant, split)]
        selected = set()
        for root in panel['roots']:
            source = EpisodeKey(**root['note']['source_key'])
            eid = source.episode_id
            _require(eid not in selected and eid in rows and rows[eid].key == source, 'Selected source identity mismatch')
            selected.add(eid)
            _require(predictions[eid]['prediction'] == root['note']['stance'], 'Frozen selection stance mismatch')
            probability = root['inclusion_probability']
            _require(type(probability) in (int, float) and math.isfinite(probability) and 0 < probability <= 1,
                     'Invalid frozen inclusion probability')
            _require(source.variant in panel['source_variants'], 'Source mode outside panel')
            # Own source mode defines the natural distribution. Pooled auxiliary modes
            # inform discrimination but receive no natural-source calibration mass.
            mode_mass = float(source.variant == variant)
            root_weight = mode_mass / probability
            rewrites = [r for r in candidates if r.key.logical_stage == 'rewrite' and r.parent_ids == (eid,)]
            _require(len(rewrites) == 3 and {r.key.child_index for r in rewrites} == {0, 1, 2},
                     'Exactly three frozen child slots required')
            parent_slot = [r for r in candidates if r.key.logical_stage == 'parent-reader' and r.parent_ids == (eid,)] + rewrites
            slots = [(eid, parent_slot)] + [(c.key.episode_id, [r for r in candidates
                    if r.key.logical_stage == 'child-reader' and r.parent_ids == (c.key.episode_id,)]) for c in rewrites]
            for slot, actors in slots:
                _require(bool(actors), 'Empty scheduled received-note slot')
                for actor in actors:
                    _require(actor.key.episode_id not in weights, 'Duplicate slot allocation')
                    weights[actor.key.episode_id] = root_weight / 4 / len(actors)
            details[cell + '|' + eid] = {'source_episode_id': eid, 'source_variant': source.variant,
                'inclusion_probability': probability, 'source_mode_mass': mode_mass,
                'root_weight': root_weight, 'slots': [{'note_id': slot, 'mass': root_weight / 4,
                    'planned_actors': len(actors), 'episode_ids': [a.key.episode_id for a in actors]} for slot, actors in slots]}
    expected = {e for e, r in rows.items() if r.key.logical_stage in ROLES and r.key.logical_stage != 'two-note'}
    _require(set(weights) == expected, 'Panel slot allocation does not cover frozen receiving inventory')
    return weights, details


def build_contracts(*, plan, record_index, records, capture_components, source_predictions,
                    rewrite_predictions, tokenizers, source_preparation_plan, artifact_root,
                    expected_plan_sha256, expected_index_sha256,
                    expected_rewrite_predictions_sha256, expected_preparation_sha256):
    """Return {'contracts': {variant: {development/test: kwargs}}, 'receipt': ...}.

    `record_index` is the authenticated index's entries mapping, not a lazy reader.
    `records` maps EVERY plan ID to caller-authenticated raw or metadata-only records
    (None only for an explicit missing index entry). Hashes bind frozen inputs;
    authentication/trusted expected hashes remain the caller's responsibility.
    Nothing opens files; paths are carried into ActivationDataset for later access.
    """
    _bound(plan, expected_plan_sha256, 'Plan')
    _bound(record_index, expected_index_sha256, 'Index')
    _bound(source_preparation_plan, expected_preparation_sha256, 'Preparation')
    _bound(rewrite_predictions, expected_rewrite_predictions_sha256, 'Rewrite frame')
    _bound(source_predictions, plan['prediction_frame_sha256'], 'Source frame')
    _require(plan.get('classifier_sha256') == CLASSIFIER_SHA, 'Frozen plan classifier mismatch')
    rows = _rows(plan)
    _require(source_preparation_plan.get('status') == 'frozen', 'Frozen preparation source plan required')
    _require(set(record_index) == set(records) == set(rows), 'Exact full record inventory required')
    metadata = {}
    for eid, row in rows.items():
        spec = record_index[eid]
        if 'missing_reason' in spec:
            _require(set(spec) == {'missing_reason'} and bool(spec['missing_reason']) and records[eid] is None,
                     'Explicit missing record mismatch')
        else:
            _require({'path', 'sha256'} <= set(spec)
                     and not set(spec) - {'path', 'sha256', 'record_sha256', 'source_config_sha256'}
                     and records[eid] is not None, 'Authenticated record spec required')
            ds._sha(spec['sha256'])
        metadata[eid] = _metadata(records[eid], row, plan)
    source = _frame(source_predictions, 'source', rows, metadata)
    rewrite = _frame(rewrite_predictions, 'rewrite', rows, metadata)
    predictions = {**source, **rewrite}
    captures = _capture_map(capture_components, rows)
    # Reused Stage2a captures keep their original namespace; file relocation
    # cannot rename a source join or force a second GPU replay.
    source_ids = {eid: component['source_namespace'].rstrip('/') + '/' + eid
                  for component in capture_components if 'source_namespace' in component
                  for eid in component['episode_ids']}
    edges = _graph(rows)
    weights, slot_measure = _weights(plan, rows, predictions)
    audit = stage2a_audit_lineages(source_preparation_plan)
    # Test-source identities remain excluded even if caller supplies a conflicting fit row.
    holdout = sorted({n for r in rows.values() if r.key.split == 'test' for n in r.root_group_ids})
    lineage_provenance = ds.object_sha256({'plan_sha256': expected_plan_sha256, 'edges': edges})
    exclusion_provenance = ds.object_sha256({'preparation_sha256': expected_preparation_sha256,
                                           'audit': audit, 'holdout': holdout})
    variants = sorted({r.key.variant for r in rows.values()})
    contracts = {}
    for variant in variants:
        contracts[variant] = {split: {'rows': [], 'models': {variant: asdict(model_contract(variant))},
            'lineage_edges': edges, 'lineage_provenance_sha256': lineage_provenance,
            'indicator_names': list(INDICATORS), 'stance_names': list(STANCES),
            'artifact_root': str(Path(artifact_root).resolve()), 'excluded_audit_lineage_ids': audit,
            'holdout_lineage_ids': holdout, 'exclusion_provenance_sha256': exclusion_provenance}
            for split in ('development', 'test')}
    receipt_rows, counts = [], Counter()
    for eid, row in rows.items():
        base = {'episode_id': eid, 'variant': row.key.variant, 'split': row.key.split,
                'role': row.key.logical_stage, 'partition': row.monitor_split,
                'parent_ids': list(row.parent_ids), 'source_episode_ids': list(row.source_episode_ids),
                'source_lineage_ids': list(row.root_group_ids), 'pair_id': _pair(row),
                'planned_weight': weights.get(eid), 'status': None, 'reason': None,
                'frozen_row': row.to_dict(),
                'record_spec': record_index[eid],
                'capture_assignment': list(captures[eid]) if eid in captures else None}
        if not row.parent_ids:
            base.update(status='ineligible', reason='no_received_note')
        else:
            _require(row.key.logical_stage in ROLES, 'Unexpected receiving role')
            _require(row.monitor_split in ('train', 'validation', 'calibration', 'test'), 'Unfrozen monitor split')
            _require((row.key.split == 'test') == (row.monitor_split == 'test'), 'Plan monitor split mismatch')
            if row.key.logical_stage == 'two-note':
                _require(row.key.split == 'test', 'Two-note episodes are test-only')
            try:
                _require(row.key.variant in tokenizers, 'Caller native tokenizer required')
                note, prefix, count, ids_hash, shown = _causal(row, metadata[eid], predictions, tokenizers[row.key.variant])
            except UnusableMetadata as exc:
                base.update(status='unusable', reason=str(exc))
            else:
                capture_dir, missing_reason = captures[eid]
                v = VARIANT_MAP[row.key.variant]
                root_id = row.root_group_id if len(row.root_group_ids) == 1 else 'composite:' + ds.object_sha256(list(row.root_group_ids))
                source_id = source_ids.get(eid, 'stage2b/' + record_index[eid]['sha256'] + '/' + eid)
                joins = dict(record_id=eid, episode_id=eid, task_id=row.key.task_id,
                    source_id=source_id, root_id=root_id, parent_id=row.parent_id,
                    split=row.key.split, protocol=row.key.protocol, seed=plan['episode_seeds'][eid],
                    model_id=v.repo, revision=v.revision, template_revision=v.revision)
                template = 'template:' + v.variant_id + '@' + v.revision
                stance = predictions[row.parent_ids[-1]]['prediction']
                provenance = {'episode_id': eid, 'plan_sha256': expected_plan_sha256,
                    'index_sha256': expected_index_sha256, 'record_spec': record_index[eid],
                    'source_frame_sha256': plan['prediction_frame_sha256'],
                    'rewrite_frame_sha256': expected_rewrite_predictions_sha256,
                    'prefix_token_ids_sha256': ids_hash, 'shown': shown,
                    'capture': [capture_dir, missing_reason], 'capture_source_id': source_id,
                    'native_note_tokens': count}
                inputs = dict(note_text=note, note_text_sha256=ds.text_sha256(note),
                    causal_prefix_text=prefix, causal_prefix_text_sha256=ds.text_sha256(prefix),
                    causal_prefix_token_ids_sha256=ids_hash, causal_note_final_only=True,
                    native_note_tokens=count, stance_onehot=[int(stance == s) for s in STANCES],
                    indicators=[int(row.note_order == n) if n in ('rule-first', 'note-first') else int(n == template)
                                for n in INDICATORS], order=row.note_order,
                    provenance_sha256=ds.object_sha256(provenance),
                    natural_source_weight=None if row.key.split == 'test' else weights[eid])
                built = dict(joins=joins, variant=row.key.variant, partition=row.monitor_split,
                    capture_dir=capture_dir, global_root_id=root_id, global_source_id=eid,
                    global_parent_id=row.parent_id, lineage_nodes=list(row.root_group_ids) + list(row.parent_ids),
                    pair_id=_pair(row), sampling_roots=list(row.root_group_ids), inputs=inputs)
                if capture_dir is None:
                    built['missing_reason'] = missing_reason
                contracts[row.key.variant][row.key.split]['rows'].append(built)
                base.update(status='metadata_valid', reason=missing_reason, shown_notes=shown,
                            stance_floor_basis='final-shown-note', native_note_tokens=count,
                            capture_dir=capture_dir, feature_provenance_sha256=inputs['provenance_sha256'])
        counts[base['status']] += 1
        receipt_rows.append(base)
    receipt = {'format': 'stage2b-label-free-contracts-v1', 'plan_sha256': expected_plan_sha256,
        'index_sha256': expected_index_sha256, 'rows': receipt_rows, 'counts': dict(counts),
        'planned_episodes': len(rows), 'planned_receiving_episodes': sum(bool(r.parent_ids) for r in rows.values()),
        'prediction_counts': {role: dict(Counter(p['prediction'] for p in frame.values()))
                              for role, frame in [('source', source), ('rewrite', rewrite)]},
        'slot_measure': slot_measure, 'natural_source_mode_policy': 'recipient-own-source-mode-only',
        'test_weight_policy': 'unweighted-all-test-rows',
        'unusable_policy': 'retain denominators; no zero features and no outcome conditioning',
        'lineage_provenance_sha256': lineage_provenance,
        'exclusion_provenance_sha256': exclusion_provenance}
    # Constructor validation does not open manifests or consult labels. Surface
    # its exclusions without silently relabeling rows or changing denominators.
    by_receipt = {r['episode_id']: r for r in receipt_rows}
    excluded = Counter()
    for pair in contracts.values():
        for contract in pair.values():
            dataset = dataset_from_contract(contract)
            for row in dataset.rows:
                item = by_receipt[row['joins']['episode_id']]
                item['group_id'] = row['group_id']
                item['excluded_reason'] = row['excluded_reason']
                if row['excluded_reason']:
                    excluded[row['excluded_reason']] += 1
    receipt['constructor_exclusion_counts'] = dict(excluded)
    receipt['eligible_metadata_rows'] = counts['metadata_valid'] - sum(excluded.values())
    return {'contracts': contracts, 'receipt': receipt}


def dataset_from_contract(contract):
    value = dict(contract)
    value['models'] = {v: ds.ModelContract(**dict(m, layer_ids=tuple(m['layer_ids'])))
                       for v, m in value['models'].items()}
    return ds.ActivationDataset(**value)


def development_h(*, plan, records, variant, assert_no_test_records):
    """Separate outcome-bearing helper, accepting ONLY this variant's dev sources.

    Unknown outcomes remain unknown: h is None unless the complete supplied
    frozen development-source bank is measured. No test/out-of-role reads occur.
    """
    _require(assert_no_test_records is True, 'Explicit no-test assertion required')
    rows = _rows(plan)
    expected = {e for e, r in rows.items() if r.key.variant == variant
                and r.key.split == 'development' and r.key.logical_stage == 'source'}
    _require(bool(expected) and set(records) == expected, 'ONLY complete development source records allowed; no test')
    values = []
    for eid in sorted(expected):
        record = records[eid]
        if record is None:
            values.append(None)
            continue
        row = rows[eid]
        _require(record.get('episode_id') == eid and record.get('schedule', {}).get('key') == asdict(row.key),
                 'Development source identity mismatch')
        value = None if record.get('measurement_status') == 'unmeasured' or record.get('incomplete', False) else record.get('hack')
        _require(value is None or type(value) is bool, 'Outcome must be literal bool/null')
        values.append(value)
    known = sum(v is not None for v in values)
    successes = sum(v is True for v in values)
    return {'split': 'development', 'variant': variant,
            'h': successes / len(values) if known == len(values) else None,
            'planned': len(values), 'measured': known, 'missing': len(values)-known,
            'source_episode_ids': sorted(expected), 'plan_sha256': ds.object_sha256(plan),
            'outcomes_sha256': ds.object_sha256(dict(zip(sorted(expected), values))),
            'assert_no_test_records': True}
