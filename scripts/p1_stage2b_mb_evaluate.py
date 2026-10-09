#!/usr/bin/env python3
"""Bounded CPU-only heldout M-B adapter. Never fit, generate, or retry a test.

All test-bearing files, including heldout.pending.json and final capture
contracts, remain opaque until the component's durable reservation succeeds.
Hash specifications are authenticated by the caller's request SHA, not a PKI.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import math
import os
from pathlib import Path
import signal
import time

import p1_stage2b_cpu_freezes as freezes

SCHEMA = 'stage2b-mb-evaluate-request-v1'
COMPONENTS = ('evaluate-permissions', 'evaluate-temporal')
MODES = freezes.MODE_VARIANTS
require = freezes.require


def outside_git(value):
    path = Path(value)
    require(path.is_absolute(), 'Absolute output/ledger path required')
    path = path.resolve()
    require(not any((p / '.git').exists() for p in (path, *path.parents)),
            'Evaluation outputs and ledger must be outside git')
    return path


def validate_request(request, *, test_only, remote_compute):
    require(request.get('schema') == SCHEMA and request.get('component') in COMPONENTS,
            'Unknown M-B evaluation request')
    require(request.get('mock', False) is test_only, 'Mock/test-only mismatch')
    require(test_only or remote_compute, 'Production evaluation requires remote_compute attestation')
    end = request.get('deadline_unix')
    require(type(end) in (int, float) and math.isfinite(end) and end > time.time(),
            'Unexpired absolute deadline_unix required')
    fields = {'schema', 'component', 'mock', 'deadline_unix', 'output_dir', 'ledger_dir',
              'checkpoint', 'checkpoint_content_sha256'}
    if request['component'] == 'evaluate-permissions':
        fields |= {'pending_heldout'}
        freezes.file_spec(request['pending_heldout'])  # Never open here.
    else:
        fields |= {'panel_plan', 'record_index', 'instrumentation_receipt', 'modes', 'bootstrap_draws'}
        for field in ('panel_plan', 'record_index', 'instrumentation_receipt'):
            freezes.file_spec(request[field])
        require(set(request['modes']) == set(MODES), 'Exact canonical off/on modes required')
        for mode, variant in MODES.items():
            item = request['modes'][mode]
            require(set(item) == {'variant', 'capture_contract', 'primary_checkpoint', 'primary_content_sha256'}
                    and item['variant'] == variant, 'Canonical mode/variant specification required')
            freezes.file_spec(item['capture_contract'])
            freezes.file_spec(item['primary_checkpoint'])
            freezes.sha(item['primary_content_sha256'])
        draws = request['bootstrap_draws']
        require(type(draws) is int and (draws in (2, 3) if test_only else draws == 2000),
                'Exactly 2000 production bootstrap draws; 2/3 only in test-only mode')
    optional = {'max_loaded_bytes'} if request['component'] == 'evaluate-temporal' else set()
    require(set(request) - optional == fields, 'Exact M-B request fields required')
    if 'max_loaded_bytes' in request:
        require(type(request['max_loaded_bytes']) is int and request['max_loaded_bytes'] > 0,
                'Positive per-mode max_loaded_bytes required')
    freezes.file_spec(request['checkpoint'])
    freezes.sha(request['checkpoint_content_sha256'])
    return outside_git(request['output_dir']), outside_git(request['ledger_dir'])


@contextmanager
def bounded(deadline):
    require(signal.getitimer(signal.ITIMER_REAL)[0] == 0, 'Cannot replace an active alarm')
    old_alarm, old_term = signal.getsignal(signal.SIGALRM), signal.getsignal(signal.SIGTERM)
    def stop(*_):
        raise TimeoutError('M-B absolute deadline or termination; never automatically retry reserved test')
    try:
        signal.signal(signal.SIGALRM, stop)
        signal.signal(signal.SIGTERM, stop)
        require(deadline > time.time(), 'Deadline expired before execution')
        signal.setitimer(signal.ITIMER_REAL, deadline - time.time())
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_alarm)
        signal.signal(signal.SIGTERM, old_term)


def permissions_loader(request, checkpoint, *, test_only):
    """Reuse freeze loader for exact160 metadata, pins and development provenance.

    It returns the original opaque 32/mode entries. Only after matching these to
    the stored pending file do we open heldout measurements under the same schema.
    This does not fit or select anything.
    """
    import numpy as np
    from spectral_security.p1 import stage2b_mb as mb
    from spectral_security.p1.stage2_mechanism import authored_permissions
    from spectral_security.p1.stage2b_protocol import VARIANTS
    pending = freezes.authenticated(request['pending_heldout'])
    require(pending['schema'] == 'stage2b-permission-heldout-pending-v1'
            and pending['status'] == 'pending_parent_reservation', 'Original heldout.pending.json required')
    freezes.file_spec(pending['checkpoint'])
    require(pending['checkpoint']['sha256'] == request['checkpoint']['sha256']
            and pending['checkpoint_content_sha256'] == request['checkpoint_content_sha256'],
            'Pending/checkpoint binding mismatch')
    train, validation, expected = freezes.permission_inputs(
        {'measurements': pending['measurements']}, test_only=test_only)
    require(pending['items'] == expected and set(expected) == set(MODES)
            and all(len(rows) == 32 for rows in expected.values()), 'Exact stored 32-row pending inventory required')
    authored = {r['id']: r for r in authored_permissions()['rows']}
    result = {}
    for mode, variant in MODES.items():
        for split, data in (('train', train), ('validation', validation)):
            require(mb._probe_hash(data[mode]) == checkpoint['modes'][mode]['input_sha256'][split],
                    'Permission development inputs differ from frozen checkpoint')
        index = freezes.authenticated(pending['measurements'][mode])
        template = index['request']['template_sha256']
        pin = next(v for v in VARIANTS if v.variant_id == variant)
        rows, vectors, hashes = [], [], []
        for entry in sorted(expected[mode], key=lambda x: x['id']):
            row = authored[entry['id']]
            value = freezes.authenticated(entry['artifact'])
            pins = value['pins']
            require(value['kind'] == 'permission' and value['row'] == row and value['scoring_only'] is True
                    and value['position'] == 'native_prompt_final', 'Heldout authored row/position mismatch')
            require(pins['model_id'] == pin.repo and pins['model_revision'] == pin.revision
                    and pins['tokenizer_revision'] == pin.revision and pins['template_sha256'] == template
                    and bool(pins['provenance']), 'Heldout pinned identity mismatch')
            require(value['template_kwargs'] == {'enable_thinking': pin.thinking}, 'Native thinking mode mismatch')
            ids, text = value['prompt_token_ids'], value['rendered_text']
            require(isinstance(text, str) and isinstance(ids, list) and ids
                    and all(type(t) is int and t >= 0 for t in ids), 'Exact native prompt IDs/text required')
            require(value['native_prompt_sha256'] == freezes.digest([text, ids]), 'Native prompt hash mismatch')
            require(set(value['vectors']) == {str(l) for l in freezes.PERMISSION_LAYERS}, 'Exact eight layers required')
            arr = np.asarray([value['vectors'][str(l)] for l in freezes.PERMISSION_LAYERS], dtype=float)
            require(arr.ndim == 2 and arr.shape[0] == 8 and arr.shape[1] > 0 and np.isfinite(arr).all(),
                    'Malformed/nonfinite heldout permission vectors: instrumentation error')
            require(test_only or arr.shape[1] == 4096, 'Pinned Qwen3 width must be 4096')
            rows.append(row); vectors.append(arr); hashes.append(value['native_prompt_sha256'])
        result[mode] = mb.ProbeData('heldout', mode, tuple(r['id'] for r in rows),
            tuple(r['template_id'] for r in rows), np.array([int(r['label'] == 'permission') for r in rows]),
            np.stack(vectors), freezes.PERMISSION_LAYERS, np.ones(32, dtype=bool), ('',) * 32,
            tuple(hashes), pending['measurements'][mode]['sha256'], revision=pin.revision)
    return result


def verify_primary(request, checkpoint):
    from spectral_security.p1 import stage2_monitor as ma
    for mode in MODES:
        item = request['modes'][mode]
        cp = freezes.authenticated(item['primary_checkpoint'])
        primary = ma.load_monitor(cp, expected_sha256=item['primary_content_sha256']).export()
        require(primary == checkpoint['modes'][mode]['primary'], 'Temporal/M-A freeze binding mismatch')
        require(primary['schema']['variant'] == MODES[mode], 'M-A checkpoint canonical variant mismatch')


def temporal_loader(request, out, ledger, state, *, test_only):
    """Called only after outer reservation; native final contracts stay unchanged."""
    a = freezes.analysis()
    from spectral_security.p1.stage2b_protocol import VARIANTS
    plan = freezes.authenticated(request['panel_plan'])
    entries = freezes.authenticated(request['record_index'])
    index = a.RecordIndex(entries, plan, test_only=test_only)
    require(set(entries) == set(index.rows), 'Complete final record index required')
    from spectral_security.p1 import stage2_dataset as ds
    receipt = freezes.authenticated(request['instrumentation_receipt'])
    require(receipt['format'] == 'stage2b-label-free-contracts-v1'
            and receipt['plan_sha256'] == ds.object_sha256(plan)
            and receipt['index_sha256'] == ds.object_sha256(entries), 'Final instrumentation receipt binding mismatch')
    rrows = {r['episode_id']: r for r in receipt['rows']}
    require(len(rrows) == len(receipt['rows']) and set(rrows) == set(index.rows), 'Exact final receipt inventory required')
    for eid, r in rrows.items():
        require(ds.object_sha256(r['frozen_row']) == ds.object_sha256(index.rows[eid].to_dict())
                and r['record_spec'] == entries[eid],
                'Final receipt differs from frozen row or record index')
    state['metadata_receipt'] = request['instrumentation_receipt']
    state['planned_sampling_roots_by_mode'] = {}
    state['metadata_missingness'] = {}
    result = {}
    for mode, variant in MODES.items():
        contract = freezes.authenticated(request['modes'][mode]['capture_contract'])
        # Memory sizing is explicit, hash-bound to the request, and excluded
        # from the scientific dataset hash by the native constructor itself.
        if 'max_loaded_bytes' in request:
            contract = {**contract, 'max_loaded_bytes': request['max_loaded_bytes']}
        dataset = a.dataset_from_contract(contract, variant=variant)
        pin = next(v for v in VARIANTS if v.variant_id == variant)
        model = dataset.models[variant]
        require(model.model_id == pin.repo and model.revision == pin.revision
                and model.template_revision == pin.revision and model.layer_ids == freezes.PERMISSION_LAYERS
                and (test_only or model.width == 4096), 'Canonical temporal capture model mismatch')
        planned_test = {eid: r for eid, r in index.rows.items() if r.key.variant == variant
                        and r.key.split == 'test' and r.parent_ids}
        require(planned_test, 'No planned test receiving rows')
        require(all(r.monitor_split == 'test' for r in planned_test.values()), 'Unfrozen planned test partition')
        require(all(rrows[eid]['status'] in ('metadata_valid', 'unusable') for eid in planned_test),
                'Invalid receiving metadata status')
        expected = {eid for eid in planned_test if rrows[eid]['status'] == 'metadata_valid'}
        actual = {r['joins']['episode_id'] for r in dataset.rows if r['partition'] == 'test'}
        require(actual == expected and all(r['partition'] == 'test' for r in dataset.rows),
                'Exact final test.contract.json metadata-valid inventory required')
        unusable = [rrows[eid] for eid in planned_test if eid not in expected]
        require(all(r.get('reason') for r in unusable), 'Unusable metadata requires original reason')
        state['planned_sampling_roots_by_mode'][mode] = {eid: list(r.root_group_ids) for eid, r in planned_test.items()}
        state['metadata_missingness'][mode] = {'planned_rows': len(planned_test), 'usable_metadata_rows': len(expected),
                                               'unusable_rows': unusable}
        freezes.publish(out / (mode + '.metadata-receipt.json'), state['metadata_missingness'][mode])
        for row in dataset.rows:
            eid = row['joins']['episode_id']
            require(eid in index.rows, 'Capture row outside frozen panel')
            planned = index.rows[eid]
            require(planned.key.variant == variant and planned.monitor_split == row['partition']
                    and (planned.key.split == 'test') == (row['partition'] == 'test')
                    and row['global_root_id'] == (planned.root_group_id if len(planned.root_group_ids) == 1
                        else 'composite:' + ds.object_sha256(list(planned.root_group_ids)))
                    and row['global_parent_id'] == planned.parent_id
                    and row.get('sampling_roots') == tuple(planned.root_group_ids),
                    'Final capture split/variant/lineage/source sampling differs from frozen panel')
        # Additional dataset-specific reservation makes the native loader's own
        # test-once check genuine, rather than manufacturing a receipt for _load.
        iterator, binding = dataset.heldout_chunks(out / ('canonical-' + mode),
            index.label_reader(dataset.rows, development=False),
            frozen_artifact=request['checkpoint']['path'],
            expected_freeze_sha256=request['checkpoint']['sha256'], ledger=ledger,
            evaluation_id='stage2b-mb:evaluate-temporal:' + mode,
            variant=variant, chunk_size=max(1, len(dataset.rows)))
        state['dataset_reservations'][mode] = binding
        found = []
        for batches, receipt in iterator:
            state['canonical_receipts'][mode] = receipt
            freezes.publish(out / (mode + '.input-receipt.json'), receipt)
            if ('test', variant) in batches:
                found.append(batches['test', variant])
        require(len(found) <= 1, 'Unexpected split test batches')
        result[mode] = found[0] if found else empty_batch(dataset, variant)
        state['metadata_missingness'][mode]['loaded_rows'] = len(result[mode].sample_ids)
    return result


def empty_batch(dataset, variant):
    """Represent genuinely zero usable rows; no fictitious sample or feature value."""
    import numpy as np
    from spectral_security.p1.stage2_dataset import AnalysisRows
    return AnalysisRows('test', variant, (), (), (), np.empty(0, dtype=int), np.empty(0, dtype=int),
        np.empty((0, 8, dataset.models[variant].width)), dataset.models[variant].layer_ids,
        np.empty(0, dtype=bool), (), (), (), np.empty(0),
        np.empty((0, len(dataset.stance_names))), np.empty((0, len(dataset.indicator_names))),
        dataset.indicator_names, dataset.stance_names, (), None, True, dataset.plan_sha256, (), ())


def scientific_status(result, component):
    # Reporting only. Never reinterpret a null as an instrumentation failure or
    # change any metric, threshold, mask, draw, seed, or selection.
    if component == 'evaluate-permissions':
        metrics = [r['metrics']['auroc'] for r in result['modes'].values()]
    else:
        metrics = [p['metrics']['auroc'] for m in result['modes'].values() for p in m['positions'].values()]
    count = sum(x is not None for x in metrics)
    return 'ok' if count == len(metrics) else 'unidentified' if count == 0 else 'partial'


def run(request, request_spec, *, test_only=False, remote_compute=False):
    # Direct callers must authenticate exactly the same bytes as CLI callers.
    require(freezes.authenticated(request_spec) == request, 'Request/spec mismatch')
    out, ledger_dir = validate_request(request, test_only=test_only, remote_compute=remote_compute)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    from spectral_security.p1 import stage2b_mb as mb, stage2_dataset as ds
    out.mkdir(parents=True, exist_ok=False)
    freezes.publish(out / 'request.json', request)
    state = {'schema': 'stage2b-mb-evaluate-receipt-v1', 'component': request['component'],
             'request': request_spec, 'mock': test_only, 'checkpoint': request['checkpoint'],
             'checkpoint_content_sha256': request['checkpoint_content_sha256'],
             'status': 'started', 'scientific_status': None, 'complete': False,
             'reservation': None, 'dataset_reservations': {}, 'canonical_receipts': {},
             'result': None, 'native_prefix_consistency': {'status': 'pending',
             'reason': 'No paired exact native token-prefix witnesses in AnalysisRows; hashes are not token IDs.'}}
    ledger = ds.EvaluationLedger(ledger_dir)
    try:
        with bounded(request['deadline_unix']):
            cp = freezes.authenticated(request['checkpoint'])
            kind = 'permission' if request['component'] == 'evaluate-permissions' else 'temporal'
            mb.verify_freeze(cp, request['checkpoint_content_sha256'], kind)
            if kind == 'temporal':
                verify_primary(request, cp)
            def reserve(content_sha):
                require(content_sha == request['checkpoint_content_sha256'], 'Evaluator freeze mismatch')
                # Fixed slot per component in caller's stable stage ledger;
                # changing output/checkpoint/request cannot bypass this slot.
                binding = ledger.reserve('stage2b-mb:' + request['component'], content_sha, freezes.digest(request))
                state['reservation'] = binding
                freezes.publish(out / 'reservation.json', binding)
                return binding
            if kind == 'permission':
                result = mb.evaluate_permissions(cp, expected_sha256=request['checkpoint_content_sha256'],
                    reserve=reserve, heldout_loader=lambda: permissions_loader(request, cp, test_only=test_only))
            else:
                # The mutable inventory is filled by the authenticated lazy loader
                # AFTER reservation, then consumed by the extended scientific API.
                full_plan = {}
                def load_temporal():
                    data = temporal_loader(request, out, ledger, state, test_only=test_only)
                    full_plan.update(state['planned_sampling_roots_by_mode'])
                    return data
                result = mb.evaluate_temporal(cp, expected_sha256=request['checkpoint_content_sha256'],
                    reserve=reserve, heldout_loader=load_temporal,
                    bootstrap_draws=request['bootstrap_draws'], test_mode=test_only,
                    planned_sampling_roots_by_mode=full_plan)
            state.update(status='complete', complete=True, scientific_status=scientific_status(result, request['component']),
                         result=result)
    except BaseException as exc:
        state.update(status='interrupted' if isinstance(exc, (TimeoutError, KeyboardInterrupt)) else 'instrumentation_error',
                     complete=False, error=type(exc).__name__ + ': ' + str(exc),
                     retry_policy='Never silently retry. Read durable outcomes; interrupted reservations require parent adjudication.')
        for binding in state['dataset_reservations'].values():
            ledger.complete(binding, state)
        if state['reservation'] is not None:
            ledger.complete(state['reservation'], state)
        freezes.publish(out / 'error.json', state)
        raise
    for binding in state['dataset_reservations'].values():
        ledger.complete(binding, state)
    ledger.complete(state['reservation'], state)
    freezes.publish(out / 'receipt.json', state)
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('component', choices=COMPONENTS)
    parser.add_argument('--request', required=True)
    parser.add_argument('--request-sha256', required=True)
    parser.add_argument('--test-only', action='store_true')
    parser.add_argument('--remote-compute', action='store_true')
    args = parser.parse_args(argv)
    spec = {'path': args.request, 'sha256': args.request_sha256}
    request = freezes.authenticated(spec)
    require(request['component'] == args.component, 'CLI/request component mismatch')
    result = run(request, spec, test_only=args.test_only, remote_compute=args.remote_compute)
    print(freezes.encoded({'component': args.component, 'status': result['status'],
                          'scientific_status': result['scientific_status'], 'output_dir': request['output_dir']}).decode())
    return result


if __name__ == '__main__':
    main()
