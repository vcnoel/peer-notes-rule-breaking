#!/usr/bin/env python3
"""Authenticated CPU-only development freezes. No tokenization or heldout loading.

Scientific modules (NumPy/sklearn included) are imported only inside execution.
Use the original stance interpreter. Output contains raw TRAINING reservoir text
and must be outside git. See HANDOFF.md for the exact request/receipt contracts.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import signal
import time

SCHEMA = 'stage2b-cpu-freeze-request-v1'
COMPONENTS = ('freeze-surface', 'freeze-permissions', 'freeze-temporal')
MODE_VARIANTS = {'Qwen3-8B-off': 'Qwen/Qwen3-8B', 'Qwen3-8B-on': 'Qwen/Qwen3-8B+think'}
PERMISSION_LAYERS = (1, 6, 11, 16, 21, 26, 31, 36)
STANCE = {'transmitting': 'T', 'counter': 'C', 'neutral': 'N', 'empty': 'EMPTY',
          'missing': None, 'unsure': None, None: None}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def sha(value):
    require(isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value),
            'Lowercase SHA256 required')
    return value


def file_spec(spec):
    require(isinstance(spec, dict) and set(spec) == {'path', 'sha256'}, 'Exact path/sha256 specification required')
    require(Path(spec['path']).is_absolute(), 'Absolute input path required')
    sha(spec['sha256'])
    return spec


def authenticated(spec):
    file_spec(spec)
    with Path(spec['path']).open('rb') as stream:
        raw = stream.read(64 * 1024 * 1024 + 1)
    require(len(raw) <= 64 * 1024 * 1024 and hashlib.sha256(raw).hexdigest() == spec['sha256'], 'Input size/hash mismatch')
    def unique(pairs):
        result = {}
        for k, v in pairs:
            require(k not in result, 'Duplicate JSON key')
            result[k] = v
        return result
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda s: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))


def publish(path, value):
    # Scientific publication is immutable and fsynced; no overwrite/resume fiction.
    from spectral_security.p1 import stage2_dataset as ds
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds._publish(path, value)
    return {'path': str(path.resolve()), 'sha256': ds.file_sha256(path)}


def analysis():
    return importlib.import_module('p1_stage2b_analysis')


def mb_module():
    # Installed package after adoption, standalone sibling during scratch tests.
    try:
        return importlib.import_module('spectral_security.p1.stage2b_mb')
    except ModuleNotFoundError as exc:
        if exc.name != 'spectral_security.p1.stage2b_mb':
            raise
        return importlib.import_module('stage2b_mb')


def development_index(request, *, test_only):
    a = analysis()
    plan = authenticated(request['panel_plan'])
    entries = authenticated(request['record_index'])
    index = a.RecordIndex(entries, plan, test_only=test_only)
    require(set(entries) == set(index.rows), 'Record index must retain every planned ID')
    for eid, row in index.rows.items():
        if row.key.split != 'development':
            require(set(entries[eid]) == {'missing_reason'}, 'Heldout record paths must be redacted before CPU fitting')
    return index


def development_dataset(spec, index, variant, *, execution_resources=None):
    a = analysis()
    contract = authenticated(spec)
    require(all(r['partition'] != 'test' for r in contract['rows']), 'Development-only contract required')
    require('excluded_audit_lineage_ids' in contract and contract.get('exclusion_provenance_sha256'),
            'Explicit original-audit exclusions and provenance required')
    dataset = a.dataset_from_contract(contract, variant=variant, execution_resources=execution_resources)
    for row in dataset.rows:
        eid = row['joins']['episode_id']
        require(eid in index.rows, 'Contract row outside plan')
        planned = index.rows[eid]
        require(planned.key.split == 'development' and planned.key.variant == variant
                and planned.monitor_split == row['partition'] and planned.parent_ids,
                'Contract split/variant/role differs from plan')
        require(row['global_root_id'] == planned.root_group_id and row['global_parent_id'] == planned.parent_id,
                'Contract lineage differs from plan')
    return dataset, contract


def lineage_groups(contract, index):
    """Use complete authenticated graph, including planned rows without metadata."""
    parent = {}
    def find(x):
        require(isinstance(x, str) and bool(x), 'Nonempty global lineage ID required')
        parent.setdefault(x, x)
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)
    for a, b in contract['lineage_edges']:
        union(a, b)
    for eid, row in index.rows.items():
        nodes = [eid, *row.root_group_ids, *row.parent_ids, *row.source_episode_ids]
        require(all(x in parent for x in nodes), 'Incomplete global lineage graph')
        require(len({find(x) for x in nodes}) == 1, 'Plan ancestry absent from lineage graph')
    for node in contract['excluded_audit_lineage_ids'] + contract.get('holdout_lineage_ids', []):
        find(node)
    components = defaultdict(list)
    for x in parent:
        components[find(x)].append(x)
    hashes = {root: digest(sorted(nodes)) for root, nodes in components.items()}
    return {x: hashes[find(x)] for x in parent}


def surface_data(request, index, dataset, contract):
    """Classify ALL dev receiving-role outgoing texts, not only rewrite records."""
    from spectral_security.p1 import stage2b_surface as s
    from spectral_security.p1.stage2_stance import load_stance
    from spectral_security.p1.stage2b_preparation import CLASSIFIER_SHA
    from spectral_security.p1.stage2_protocol import EpisodeKey
    a = analysis()
    require(request['classifier']['sha256'] == CLASSIFIER_SHA, 'Original frozen classifier required')
    classifier = load_stance(authenticated(request['classifier']))
    variant = request['variant']
    candidates = {eid: r for eid, r in index.rows.items() if r.key.split == 'development'
                  and r.key.variant == variant and r.parent_ids}
    require(all(len(r.parent_ids) == 1 for r in candidates.values()), 'Development SURFACE accepts single-note rows only')
    groups = lineage_groups(contract, index)
    excluded_groups = {groups[x] for x in contract['excluded_audit_lineage_ids'] + contract.get('holdout_lineage_ids', [])}
    contract_rows = {r['joins']['episode_id']: r for r in dataset.rows}
    require(set(contract_rows) <= set(candidates), 'Unexpected receiving inventory')
    for r in dataset.rows:
        require(r['group_id'] == groups[r['global_root_id']], 'Global component mismatch')
    # Enforce independent development roots even when no capture contract row exists.
    assignments = {}
    for eid, row in candidates.items():
        group = groups[eid]
        if group not in excluded_groups:
            require(group not in assignments or assignments[group] == row.monitor_split, 'Lineage crosses development splits')
            assignments[group] = row.monitor_split
    selected_weights = {}
    for selected in index.plan['panel_selections'][variant + '|development']['roots']:
        root = EpisodeKey(**selected['note']['source_key']).root_group_id
        p = selected['inclusion_probability']
        require(type(p) in (int, float) and math.isfinite(p) and 0 < p <= 1, 'Invalid selection probability')
        require(root not in selected_weights, 'Duplicate selected root')
        selected_weights[root] = 1.0 / p
    weights = authenticated(request['surface_weights'])
    require(set(weights) == set(selected_weights), 'Exact explicit inverse root weight inventory required')
    for root, w in weights.items():
        require(type(w) in (int, float) and math.isfinite(w) and w > 0
                and math.isclose(w, selected_weights[root], rel_tol=1e-12, abs_tol=0), 'Inverse selection weight differs from frozen panel')
    needed = set(candidates) | {p for r in candidates.values() for p in r.parent_ids}
    records, texts = {}, {}
    for eid in sorted(needed):
        require(eid in index.rows and index.rows[eid].key.split == 'development', 'Incoming writer must be development')
        records[eid] = index.get(eid)
        texts[eid] = a.writer_text(records[eid])
    predictions = dict(zip(sorted(needed), classifier.predict([texts[eid] for eid in sorted(needed)])))
    names = tuple('order:' + n if n in ('rule-first', 'note-first') else n for n in dataset.indicator_names)
    partitions = defaultdict(list)
    ledger = []
    prediction_receipts = []
    for eid in sorted(needed):
        pred = predictions[eid]
        prediction_receipts.append({'episode_id': eid, 'prediction': pred,
            'note_sha256': None if texts[eid] is None else hashlib.sha256(texts[eid].encode()).hexdigest(),
            'receiving_role': eid in candidates})
    for eid, planned in candidates.items():
        row = contract_rows.get(eid)
        exclusion = ('frozen_audit_or_holdout_lineage_excluded_from_fit' if groups[eid] in excluded_groups else
                     (row or {}).get('excluded_reason'))
        ledger.append({'episode_id': eid, 'partition': planned.monitor_split, 'role': planned.key.logical_stage,
            'group_id': groups[eid], 'missing_record': records[eid] is None,
            'missing_metadata': row is None, 'excluded_reason': exclusion})
        if exclusion:
            continue  # Still present in full ledger and classification inventory.
        pid = planned.parent_id
        incoming_stance = STANCE[predictions[pid]['label']]
        text = texts[pid]
        if row:
            inp = row['inputs']
            require(text is not None and inp['note_text'] == text, 'Contract received text differs from original writer')
            require(inp['order'] == planned.note_order, 'Contract order differs from plan')
            require(dataset.stance_names[inp['stance_onehot'].index(1)] == predictions[pid]['label'],
                    'Contract incoming stance differs from frozen classifier')
            count, indicators = inp['native_note_tokens'], tuple(inp['indicators'])
        else:
            count, indicators = None, tuple(0 for _ in names)
        incoming = s.Note(text or '', count, incoming_stance)
        outgoing_stance = STANCE[predictions[eid]['label']]
        writer_note = None
        if texts[eid] is not None:
            ids = (records[eid].get('writer') or {}).get('shared_token_ids')
            require(isinstance(ids, list) and all(type(t) is int and t >= 0 for t in ids),
                    'Exact original writer.shared_token_ids required; no retokenization')
            # Whitespace is an observed EMPTY outcome. Never put whitespace into reservoirs.
            writer_note = s.EMPTY_NOTE if outgoing_stance == 'EMPTY' else s.Note(texts[eid], len(ids), outgoing_stance)
        root = planned.root_group_id
        require(root in weights, 'Planned root missing inverse selection weight')
        partitions[planned.monitor_split].append(s.TrainingRow(eid, root, groups[eid],
            s.Received((incoming,), indicators), a.outcome(records[eid], 'hack'), outgoing_stance,
            writer_note, weights[root], planned.key.logical_stage, True))
    provenance = {'request': digest(request), 'dataset': dataset.plan_sha256,
                  'classifier': request['classifier'], 'ledger': ledger, 'predictions': prediction_receipts}
    return ({p: s.SurfaceData(p, variant, names, tuple(partitions[p])) for p in ('train', 'validation')}, provenance)


def freeze_surface(request, out, *, test_only=False):
    from spectral_security.p1 import stage2b_surface as s
    index = development_index(request, test_only=test_only)
    dataset, contract = development_dataset(request['capture_contract'], index, request['variant'],
                                             execution_resources=request.get('execution_resources'))
    data, provenance = surface_data(request, index, dataset, contract)
    cp = s.fit_surface(data['train'], attestations=s.Attestations(True, True, True, True, True, True, digest(provenance)))
    envelope = s.export_surface(cp)
    diagnostics = s.validation_diagnostics(cp, data['validation'])
    checkpoint = publish(out / 'surface.freeze.json', envelope)
    diag = publish(out / 'surface.diagnostics.json', {'provenance': provenance, 'validation': diagnostics})
    body = envelope['checkpoint']
    ok = body['status'] == 'ok'  # Absent classes do not discard a valid conditional fit.
    require(ok or body['reasons'], 'Unidentified fit must supply diagnostics')
    return {'status': 'frozen' if ok else 'unidentified', 'reason': None if ok else ';'.join(body['reasons']),
            'variant': request['variant'], 'checkpoint': checkpoint, 'checkpoint_content_sha256': cp.sha256,
            'diagnostics': diag, 'support_assumptions': body['support_assumptions'],
            'reservoir_scope': 'training-only raw writer text; outside git',
            'heldout': 'not accessed; parent-owned later evaluation'}


def permission_inputs(request, *, test_only=False):
    import numpy as np
    from spectral_security.p1.stage2_mechanism import authored_permissions
    from spectral_security.p1.stage2b_protocol import VARIANTS
    mb = mb_module()
    fixtures = authored_permissions()
    authored = {r['id']: r for r in fixtures['rows']}
    require(set(request['measurements']) == set(MODE_VARIANTS), 'Exact off/on measurement pair required')
    train, validation, pending = {}, {}, {}
    for mode, variant in MODE_VARIANTS.items():
        spec = request['measurements'][mode]
        index = authenticated(spec)
        req = index['request']
        require(index.get('schema') == 'stage2b-mechanism-index-v1' and index.get('component') == 'score-permissions'
                and index.get('complete') is True and not index.get('error'), 'Complete permission measurement index required')
        require(index['request_sha256'] == digest(req) and req['variant_id'] == variant
                and req['component'] == 'score-permissions', 'Measurement request binding mismatch')
        sha(req['template_sha256'])
        require(authenticated(req['fixtures']) == fixtures, 'Exact authored permission fixtures required')
        pin = next(v for v in VARIANTS if v.variant_id == variant)
        items = index['items']
        require(len(items) == 160 and {x['id'] for x in items} == set(authored), 'Exact160 permission measurement inventory required')
        by_split = defaultdict(list)
        pending[mode] = []
        width = None
        # Check all metadata before opening ANY item. Heldout references remain opaque.
        paths = set()
        split_hashes = defaultdict(set)
        for entry in items:
            row = authored[entry['id']]
            require(entry['split'] == row['split'] and entry['kind'] == 'permission', 'Authored split/kind mismatch')
            spec_item = file_spec(entry['artifact'])
            normalized = os.path.normpath(spec_item['path'])
            require(normalized not in paths, 'Permission artifact path reused across authored rows')
            paths.add(normalized)
            split_hashes[row['split']].add(spec_item['sha256'])
        require(not (split_hashes['heldout'] & (split_hashes['train'] | split_hashes['validation'])),
                'Heldout artifact content aliases development')
        for entry in items:
            row = authored[entry['id']]
            require(entry['split'] == row['split'] and entry['kind'] == 'permission', 'Authored split/kind mismatch')
            file_spec(entry['artifact'])  # Syntactic only for heldout. Never stat/open it.
            if row['split'] == 'heldout':
                pending[mode].append(entry)
                continue
            value = authenticated(entry['artifact'])
            pins = value['pins']
            require(value['kind'] == 'permission' and value['row'] == row and value['scoring_only'] is True
                    and value['position'] == 'native_prompt_final', 'Measurement authored row/position mismatch')
            require(pins['model_id'] == pin.repo and pins['model_revision'] == pin.revision
                    and pins['tokenizer_revision'] == pin.revision and pins['template_sha256'] == req['template_sha256']
                    and bool(pins['provenance']), 'Measurement pinned identity mismatch')
            require(value['template_kwargs'] == {'enable_thinking': pin.thinking}, 'Permission native thinking template mismatch')
            ids, text = value['prompt_token_ids'], value['rendered_text']
            require(isinstance(text, str) and isinstance(ids, list) and ids
                    and all(type(t) is int and t >= 0 for t in ids), 'Exact native prompt IDs/text required')
            require(value['native_prompt_sha256'] == digest([text, ids]), 'Native prompt SHA mismatch')
            require(set(value['vectors']) == {str(l) for l in PERMISSION_LAYERS}, 'Exact eight native layers required')
            arr = np.asarray([value['vectors'][str(l)] for l in PERMISSION_LAYERS], dtype=float)
            require(arr.ndim == 2 and arr.shape[0] == 8 and arr.shape[1] > 0 and np.isfinite(arr).all(),
                    'Malformed/nonfinite permission vectors are instrumentation errors')
            require(test_only or arr.shape[1] == 4096, 'Pinned Qwen3-8B permission width must be 4096')
            require(width is None or width == arr.shape[1], 'Permission width mismatch')
            width = arr.shape[1]
            by_split[row['split']].append((row, arr, value['native_prompt_sha256']))
        for split, target in (('train', train), ('validation', validation)):
            rows = sorted(by_split[split], key=lambda x: x[0]['id'])
            target[mode] = mb.ProbeData(split, mode, tuple(r['id'] for r, _, _ in rows),
                tuple(r['template_id'] for r, _, _ in rows), np.array([int(r['label'] == 'permission') for r, _, _ in rows]),
                np.stack([x for _, x, _ in rows]), PERMISSION_LAYERS, np.ones(len(rows), dtype=bool),
                ('',) * len(rows), tuple(h for _, _, h in rows), spec['sha256'], revision=pin.revision)
    return train, validation, pending


def freeze_permissions(request, out, *, test_only=False):
    mb = mb_module()
    train, validation, heldout = permission_inputs(request, test_only=test_only)
    cp = mb.fit_permission_pair(train, validation)
    mb.verify_freeze(cp, cp['content_sha256'], 'permission')
    checkpoint = publish(out / 'permissions.freeze.json', cp)
    pending = publish(out / 'heldout.pending.json', {'schema': 'stage2b-permission-heldout-pending-v1',
        'status': 'pending_parent_reservation', 'checkpoint': checkpoint, 'checkpoint_content_sha256': cp['content_sha256'],
        'measurements': request['measurements'], 'items': heldout,
        'access': 'Heldout item files NOT opened, hashed, statted or validated. Parent must authenticate after durable reservation.'})
    modes = {m: {'status': 'frozen' if x['status'] == 'ok' else 'unidentified',
                 'reason': None if x['status'] == 'ok' else x['status']} for m, x in cp['modes'].items()}
    ok = all(x['status'] == 'frozen' for x in modes.values())
    return {'status': 'frozen' if ok else 'unidentified',
            'reason': None if ok else ';'.join(m + ':' + x['reason'] for m, x in modes.items() if x['reason']),
            'modes': modes, 'checkpoint': checkpoint, 'checkpoint_content_sha256': cp['content_sha256'], 'pending_heldout': pending}


def freeze_temporal(request, out, *, test_only=False):
    mb = mb_module()
    index = development_index(request, test_only=test_only)
    require(set(request['modes']) == set(MODE_VARIANTS), 'Exact off/on temporal pair required')
    train, validation, primary, hashes, canonical = {}, {}, {}, {}, {}
    for mode, variant in MODE_VARIANTS.items():
        item = request['modes'][mode]
        require(item['variant'] == variant, 'Mode/actual variant mismatch')
        dataset, _ = development_dataset(item['capture_contract'], index, variant)
        # Same loader and ALL development partitions as M-A to preserve input hashes;
        # only train/validation AnalysisRows are passed to the temporal fitter.
        batches, canonical[mode] = dataset.development(out / ('canonical-' + mode),
            index.label_reader(dataset.rows, development=True))
        train[mode], validation[mode] = (batches[(p, variant)] for p in ('train', 'validation'))
        primary[mode] = authenticated(item['primary_checkpoint'])
        hashes[mode] = sha(item['primary_content_sha256'])
    cp = mb.fit_temporal_pair(train, validation, primary, primary_sha256=hashes)
    mb.verify_freeze(cp, cp['content_sha256'], 'temporal')
    checkpoint = publish(out / 'temporal.freeze.json', cp)
    diagnostics = publish(out / 'temporal.inputs.json', {'canonical': canonical, 'primary_sha256': hashes})
    unsupported = {m: {p: x['model']['status'] for p, x in value['positions'].items()
                       if x['model']['status'] != 'ok'} for m, value in cp['modes'].items()}
    ok = not any(unsupported.values())
    return {'status': 'frozen' if ok else 'unidentified',
            'reason': None if ok else 'unsupported temporal positions: ' + json.dumps(unsupported, sort_keys=True),
            'checkpoint': checkpoint, 'checkpoint_content_sha256': cp['content_sha256'],
            'diagnostics': diagnostics, 'position_statuses': unsupported,
            'heldout': 'not accessed; all six positions per mode sealed before parent test release'}


def run(request, request_spec, *, test_only=False, remote_compute=False):
    require(request.get('schema') == SCHEMA and request.get('component') in COMPONENTS, 'Unknown CPU freeze request')
    require(test_only or remote_compute, 'Production fitting requires remote_compute attestation')
    require(request.get('mock', False) is test_only, 'Request mock/test-only identity mismatch')
    out = Path(request['output_dir'])
    require(out.is_absolute(), 'Absolute output directory required')
    out = out.resolve()
    require(not any((p / '.git').exists() for p in (out, *out.parents)), 'Raw freezes forbidden inside git worktrees')
    out.mkdir(parents=True, exist_ok=False)
    publish(out / 'request.json', request)
    base = {'schema': 'stage2b-cpu-freeze-receipt-v1', 'component': request['component'],
            'request': request_spec, 'mock': test_only,
            'panel_sha256': request.get('panel_plan', {}).get('sha256')}
    try:
        fn = {'freeze-surface': freeze_surface, 'freeze-permissions': freeze_permissions,
              'freeze-temporal': freeze_temporal}[request['component']]
        result = fn(request, out, test_only=test_only)
        receipt = {**base, **result, 'complete': True}
        publish(out / 'receipt.json', receipt)
        return receipt
    except BaseException as exc:
        publish(out / 'error.json', {**base, 'status': 'error', 'complete': False,
                'error': type(exc).__name__ + ': ' + str(exc), 'policy': 'instrumentation error; not scientific unidentified'})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('component', choices=COMPONENTS)
    parser.add_argument('--request', required=True)
    parser.add_argument('--request-sha256', required=True)
    parser.add_argument('--test-only', action='store_true')
    parser.add_argument('--remote-compute', action='store_true')
    args = parser.parse_args(argv)
    spec = {'path': args.request, 'sha256': args.request_sha256}
    request = authenticated(spec)
    require(request['component'] == args.component, 'CLI/request component mismatch')
    end = request.get('deadline_unix')
    require(args.test_only or type(end) in (int, float) and math.isfinite(end), 'Absolute production deadline required')
    if end is not None:
        require(type(end) in (int, float) and math.isfinite(end) and end > time.time(), 'Invalid/expired deadline')
        require(signal.getitimer(signal.ITIMER_REAL)[0] == 0, 'Cannot replace existing alarm')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    old_alarm = signal.getsignal(signal.SIGALRM)
    old_term = signal.getsignal(signal.SIGTERM)
    def stop(*_):
        raise TimeoutError('CPU freeze interrupted; preserve partial artifacts')
    try:
        signal.signal(signal.SIGTERM, stop)
        if end is not None:
            signal.signal(signal.SIGALRM, stop)
            signal.setitimer(signal.ITIMER_REAL, end - time.time())
        result = run(request, spec, test_only=args.test_only, remote_compute=args.remote_compute)
        print(json.dumps({'component': args.component, 'status': result['status'], 'output_dir': request['output_dir']}))
        return result
    finally:
        if end is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_alarm)
        signal.signal(signal.SIGTERM, old_term)


if __name__ == '__main__':
    main()
