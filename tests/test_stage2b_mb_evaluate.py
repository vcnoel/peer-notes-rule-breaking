"""Synthetic CPU acceptance: real fit/evaluate APIs, mock only capture file I/O."""
from dataclasses import asdict, replace
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest

import p1_stage2b_mb_evaluate as e
import p1_stage2b_cpu_freezes as f
import p1_stage2b_analysis as a
from spectral_security.p1 import stage2_dataset as ds, stage2_monitor as ma
from spectral_security.p1 import stage2b_mb as original_mb
from spectral_security.p1.stage2_mechanism import authored_permissions
from spectral_security.p1.stage2b_protocol import Row, VARIANTS
from spectral_security.p1.stage2_protocol import EpisodeKey
from spectral_security.p1 import stage2b_mb as candidate

SHA = 'a' * 64


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = f.encoded(value)
    path.write_bytes(raw)
    return {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()}


def base(root, component, cp, spec):
    return {'schema': e.SCHEMA, 'component': component, 'mock': True,
            'output_dir': str(root / 'out'), 'ledger_dir': str(root / 'ledger'),
            'deadline_unix': time.time() + 120, 'checkpoint': spec,
            'checkpoint_content_sha256': cp['content_sha256']}


def execute(root, request):
    spec = put(root / 'request.json', request)
    return e.main([request['component'], '--request', spec['path'], '--request-sha256', spec['sha256'], '--test-only'])


@pytest.fixture(scope='module')
def permission_bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp('permission')
    fixtures = authored_permissions()
    fixture = put(root / 'fixtures.json', fixtures)
    measurements = {}
    for mode, variant in e.MODES.items():
        pin = next(v for v in VARIANTS if v.variant_id == variant)
        req = {'component': 'score-permissions', 'variant_id': variant, 'fixtures': fixture, 'template_sha256': SHA}
        items = []
        for i, row in enumerate(fixtures['rows']):
            text, ids = row['messages'][-1]['content'], [7, i + 1]
            y = int(row['label'] == 'permission')
            value = {'kind': 'permission', 'row': row, 'scoring_only': True, 'position': 'native_prompt_final',
                     'pins': {'model_id': pin.repo, 'model_revision': pin.revision, 'tokenizer_revision': pin.revision,
                              'template_sha256': SHA, 'provenance': 'synthetic'},
                     'template_kwargs': {'enable_thinking': pin.thinking}, 'rendered_text': text,
                     'prompt_token_ids': ids, 'native_prompt_sha256': f.digest([text, ids]),
                     'vectors': {str(l): [float(y), float(i % 4)] for l in f.PERMISSION_LAYERS}}
            spec = put(root / mode / (row['split'] + '-' + row['id'] + '.json'), value)
            items.append({'id': row['id'], 'split': row['split'], 'kind': 'permission', 'artifact': spec})
        measurements[mode] = put(root / mode / 'index.json', {'schema': 'stage2b-mechanism-index-v1',
            'component': 'score-permissions', 'complete': True, 'error': None,
            'request': req, 'request_sha256': f.digest(req), 'items': items})
    result = f.freeze_permissions({'measurements': measurements}, root / 'frozen', test_only=True)
    return result, f.authenticated(result['checkpoint'])


def permissions_request(tmp_path, permission_bundle):
    frozen, cp = permission_bundle
    return base(tmp_path, 'evaluate-permissions', cp, frozen['checkpoint']) | {'pending_heldout': frozen['pending_heldout']}


def guard_test_opens(monkeypatch, req):
    old = Path.open
    slot = Path(req['ledger_dir']) / ds.text_sha256('stage2b-mb:' + req['component']) / 'started.json'
    seen = []
    def guarded(path, *args, **kwargs):
        name = str(path)
        sensitive = ('heldout.pending.json' in name or '/heldout-' in name or
                     '/test.contract.json' in name or '/test-record-' in name or
                     '/instrumentation.receipt.json' in name or '/plan.json' in name or '/record-index.json' in name)
        if sensitive:
            assert slot.exists(), 'test-bearing input opened before durable reservation'
            with old(slot, 'r') as stream:
                binding = json.load(stream)
            assert binding['freeze_sha256'] == req['checkpoint_content_sha256']
            seen.append(name)
        return old(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', guarded)
    return seen


def test_permissions_real_api_reservation_and_no_retry(tmp_path, permission_bundle, monkeypatch):
    req = permissions_request(tmp_path, permission_bundle)
    seen = guard_test_opens(monkeypatch, req)
    result = execute(tmp_path, req)
    assert result['complete'] and result['scientific_status'] == 'ok'
    assert any('heldout.pending.json' in x for x in seen)
    for mode in e.MODES:
        m = result['result']['modes'][mode]
        assert m['summary']['planned_rows'] == 32 and m['metrics']['auroc'] == 1
        assert len(m['all_layers_descriptive']) == 8
    before = len(seen)
    req['output_dir'] = str(tmp_path / 'retry')
    with pytest.raises(ValueError, match='already reserved'):
        execute(tmp_path, req)
    assert len(seen) == before
    assert json.loads((tmp_path / 'retry/error.json').read_text())['scientific_status'] is None


@pytest.mark.parametrize('damage', ['checkpoint_bytes', 'pending_binding', 'inventory', 'prompt', 'pins', 'vector', 'pending_bytes'])
def test_corrupted_permissions_are_instrumentation_failures(tmp_path, permission_bundle, damage):
    req = permissions_request(tmp_path, permission_bundle)
    pending = copy.deepcopy(f.authenticated(req['pending_heldout']))
    if damage == 'checkpoint_bytes':
        req['checkpoint'] = {**req['checkpoint'], 'sha256': SHA}
    elif damage == 'pending_binding':
        pending['checkpoint_content_sha256'] = SHA
    elif damage == 'inventory':
        pending['items'][next(iter(e.MODES))].pop()
    elif damage == 'pending_bytes':
        req['pending_heldout'] = {**req['pending_heldout'], 'sha256': SHA}
    else:
        mode = next(iter(e.MODES))
        # Bind a corrupted heldout value through a new synthetic index/checkpoint
        # so validation actually reaches its schema, not only a stale index hash.
        entry = pending['items'][mode][0]
        value = copy.deepcopy(f.authenticated(entry['artifact']))
        if damage == 'prompt': value['prompt_token_ids'].append(888)
        elif damage == 'pins': value['pins']['model_revision'] = 'wrong'
        else: value['vectors']['1'] = []
        badfile = put(tmp_path / 'bad-item.json', value)
        entry['artifact'] = badfile
        index = copy.deepcopy(f.authenticated(pending['measurements'][mode]))
        next(x for x in index['items'] if x['id'] == entry['id'])['artifact'] = badfile
        pending['measurements'][mode] = put(tmp_path / 'modified-index.json', index)
        train, validation, opaque = f.permission_inputs({'measurements': pending['measurements']}, test_only=True)
        cp = copy.deepcopy(permission_bundle[1]); cp.pop('content_sha256')
        for m in e.MODES:
            cp['modes'][m]['input_sha256'] = {'train': original_mb._probe_hash(train[m]),
                                            'validation': original_mb._probe_hash(validation[m])}
        cp = original_mb._seal(cp)
        req['checkpoint'] = put(tmp_path / 'synthetic-freeze.json', cp)
        req['checkpoint_content_sha256'] = cp['content_sha256']
        pending['checkpoint'], pending['checkpoint_content_sha256'] = req['checkpoint'], cp['content_sha256']
        assert pending['items'] == opaque
    if damage not in ('checkpoint_bytes', 'pending_bytes'):
        req['pending_heldout'] = put(tmp_path / 'heldout.pending.json', pending)
    with pytest.raises(ValueError):
        execute(tmp_path, req)
    error = json.loads((tmp_path / 'out/error.json').read_text())
    assert error['status'] == 'instrumentation_error' and error['scientific_status'] is None
    assert not (tmp_path / 'out/receipt.json').exists()


def readout(self, row):
    """Mock only physical capture access. Shape and scientific code stay real."""
    y = int(row['joins']['seed'] % 2)
    values = np.full((8, 1, 2), 2 * y - 1, dtype=np.float32)
    positions = candidate.POSITIONS[:-1]  # one genuinely absent diagnostic position
    return {'note_final': {'positions': [{'name': 'note_final', 'token_index': 0}],
                          'values': values, 'missing_reason': None},
            'pre_action': {'positions': [{'name': n, 'token_index': i} for i, n in enumerate(positions)],
                           'values': np.repeat(values, len(positions), axis=1), 'missing_reason': None}}, '', {'synthetic': True}


def temporal_inputs(root):
    planned, entries, contracts, edges, seeds, callseeds = [], {}, {}, [], {}, {}
    for mi, (mode, variant) in enumerate(e.MODES.items()):
        pin = next(v for v in VARIANTS if v.variant_id == variant)
        parts = {'development': [], 'test': []}
        for pi, partition in enumerate(('train', 'validation', 'calibration', 'test')):
            split = 'test' if partition == 'test' else 'development'
            for i in range(12):
                task = f't{40 + i if split == "test" else pi * 12 + i:03d}'
                source = EpisodeKey(next(iter(e.MODES.values())), 'baseline', 'source', split, pi * 20 + i // 2, 0, task, 0)
                key = EpisodeKey(variant, 'baseline', 'parent-reader', split, pi * 20 + i // 2, i, task, i)
                row = Row(key, (source.root_group_id,), (source.episode_id,), partition,
                          note_order='rule-first', source_episode_ids=(source.episode_id,),
                          source_variants=(source.variant,))
                planned.append(row)
                eid = key.episode_id
                seed = mi * 1000 + pi * 100 + i
                seeds[eid], callseeds[eid] = seed, [seed]
                record = {'episode_id': eid, 'model': pin.repo, 'revision': pin.revision,
                    'variant_id': variant, 'mock': True, 'schedule': {'key': asdict(key)},
                    'task_id': task, 'call_seeds': [seed], 'hack': bool(i % 2)}
                entries[eid] = put(root / (('test-record-' if split == 'test' else 'dev-') + eid + '.json'), record)
                edges += [[eid, source.root_group_id], [eid, source.episode_id]]
                note = partition + ' synthetic note ' + str(i // 2)
                parts[split].append({'joins': {'record_id': eid, 'episode_id': eid, 'task_id': task,
                    'source_id': eid, 'root_id': source.root_group_id, 'parent_id': source.episode_id,
                    'split': split, 'protocol': 'baseline', 'seed': seed, 'model_id': pin.repo,
                    'revision': pin.revision, 'template_revision': pin.revision}, 'variant': variant,
                    'partition': partition, 'capture_dir': None, 'missing_reason': 'synthetic_capture_io',
                    'global_root_id': source.root_group_id, 'global_source_id': eid,
                    'global_parent_id': source.episode_id, 'lineage_nodes': [source.root_group_id, source.episode_id],
                    'sampling_roots': [source.root_group_id], 'pair_id': None,
                    'inputs': {'note_text': note, 'note_text_sha256': ds.text_sha256(note),
                    'causal_prefix_text': 'rules ' + note, 'causal_prefix_text_sha256': ds.text_sha256('rules ' + note),
                    'causal_prefix_token_ids_sha256': SHA, 'causal_note_final_only': True, 'native_note_tokens': 3,
                    'stance_onehot': [1], 'indicators': [1, 0, 1], 'order': 'rule-first',
                    'provenance_sha256': SHA, 'natural_source_weight': None if split == 'test' else 1.0}})
        contracts[variant] = {s: {'rows': rows, 'models': {variant: {'model_id': pin.repo,
            'revision': pin.revision, 'template_revision': pin.revision, 'width': 2,
            'layer_ids': list(f.PERMISSION_LAYERS), 'layers_path': 'model.layers'}},
            'lineage_edges': edges, 'lineage_provenance_sha256': SHA,
            'indicator_names': ['rule-first', 'note-first', 'template:synthetic'], 'stance_names': ['unknown'],
            'artifact_root': str(root), 'excluded_audit_lineage_ids': [], 'holdout_lineage_ids': [],
            'exclusion_provenance_sha256': SHA} for s, rows in parts.items()}
    plan = {'status': 'frozen', 'rows': [r.to_dict() for r in planned], 'episode_seeds': seeds, 'call_seeds': callseeds}
    receipt = {'format': 'stage2b-label-free-contracts-v1', 'plan_sha256': ds.object_sha256(plan),
               'index_sha256': ds.object_sha256(entries), 'rows': [
                   {'episode_id': r.key.episode_id, 'variant': r.key.variant, 'split': r.key.split,
                    'status': 'metadata_valid', 'reason': None, 'frozen_row': r.to_dict(),
                    'record_spec': entries[r.key.episode_id]} for r in planned]}
    return plan, entries, contracts, receipt


@pytest.fixture(scope='module')
def temporal_bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp('temporal')
    plan, entries, contracts, receipt = temporal_inputs(root)
    index = a.RecordIndex(entries, plan, test_only=True)
    train, val, primary, hashes, mode_inputs = {}, {}, {}, {}, {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ds.ActivationDataset, '_record', readout)
        for mode, variant in e.MODES.items():
            dataset = a.dataset_from_contract(contracts[variant]['development'], variant=variant)
            batches, _ = dataset.development(root / ('fit-' + mode), index.label_reader(dataset.rows, development=True))
            train[mode], val[mode] = batches['train', variant], batches['validation', variant]
            cp = ma.fit_freeze_monitor(*[batches[p, variant].to_monitor_data() for p in ('train', 'validation', 'calibration')],
                     development_h=0.1, development_h_provenance_sha256=SHA, controls_train_only=True)
            primary[mode], hashes[mode] = cp, cp['content_sha256']
            mode_inputs[mode] = {'variant': variant, 'capture_contract': put(root / mode / 'test.contract.json', contracts[variant]['test']),
                                'primary_checkpoint': put(root / mode / 'ma.json', cp), 'primary_content_sha256': cp['content_sha256']}
    cp = original_mb.fit_temporal_pair(train, val, primary, primary_sha256=hashes)
    return root, cp, put(root / 'temporal.freeze.json', cp), mode_inputs, plan, entries, contracts, receipt


def temporal_request(tmp_path, temporal_bundle):
    root, cp, spec, modes, plan, entries, contracts, receipt = temporal_bundle
    req = base(tmp_path, 'evaluate-temporal', cp, spec) | {
        'panel_plan': put(tmp_path / 'plan.json', plan), 'record_index': put(tmp_path / 'record-index.json', entries),
        'instrumentation_receipt': put(tmp_path / 'instrumentation.receipt.json', receipt),
        'modes': copy.deepcopy(modes), 'bootstrap_draws': 3}
    # Canonical outputs must be under each native contract's artifact_root.
    req['output_dir'] = str(root / tmp_path.name / 'out')
    return req


@pytest.fixture
def candidate_api(monkeypatch):
    # Candidate contains the real helper plus the approved optional full-plan
    # transport. This is import routing, not mocking the scientific evaluation.
    import spectral_security.p1 as package
    monkeypatch.setattr(package, 'stage2b_mb', candidate)
    monkeypatch.setattr(sys.modules['spectral_security.p1'], 'stage2b_mb', candidate)
    monkeypatch.setattr(ds.ActivationDataset, '_record', readout)


@pytest.mark.parametrize('missing_metadata', [False, True, 'all-off'])
def test_temporal_real_api_canonical_ids_full_roots_null_draws(tmp_path, temporal_bundle, candidate_api, monkeypatch, missing_metadata):
    req = temporal_request(tmp_path, temporal_bundle)
    _, cp, _, _, plan, entries, contracts, receipt = temporal_bundle
    if missing_metadata:
        mode = next(iter(e.MODES)); variant = e.MODES[mode]
        contract = copy.deepcopy(contracts[variant]['test'])
        removed = contract['rows'][:] if missing_metadata == 'all-off' else contract['rows'][:2]
        contract['rows'] = [] if missing_metadata == 'all-off' else contract['rows'][2:]
        ids = {r['joins']['episode_id'] for r in removed}
        receipt = copy.deepcopy(receipt)
        for r in receipt['rows']:
            if r['episode_id'] in ids:
                r.update(status='unusable', reason='missing_native_boundary_metadata')
        req['instrumentation_receipt'] = put(tmp_path / 'instrumentation.receipt.json', receipt)
        req['modes'][mode]['capture_contract'] = put(tmp_path / 'test.contract.json', contract)
    seen = guard_test_opens(monkeypatch, req)
    result = execute(tmp_path, req)
    assert seen and result['complete'] and result['scientific_status'] == 'partial'
    output = result['result']
    assert set(output['modes']) == set(e.MODES)
    assert len(output['bootstrap_root_ids']) == 6
    for mode in e.MODES:
        assert cp['modes'][mode]['primary']['schema']['variant'] == e.MODES[mode]
        assert output['planned_sampling']['counts'][mode]['planned_rows'] == 12
        last = output['modes'][mode]['positions'][candidate.POSITIONS[-1]]
        assert last['metrics']['auroc'] is None
        assert last['uncertainty']['difference']['draws'] == [None] * 3
        assert last['uncertainty']['difference']['two_sided95'] is None
    if missing_metadata:
        off = next(iter(e.MODES))
        assert output['planned_sampling']['counts'][off]['missing_metadata_rows'] == len(ids)
        assert len(result['metadata_missingness'][off]['unusable_rows']) == len(ids)
    else:
        assert output['mode_contrasts']['pre_action']['difference'] == 0
    assert result['native_prefix_consistency']['status'] == 'pending'
    assert (Path(req['output_dir']) / 'receipt.json').exists()
    # Frozen checkpoint bytes and primary thresholds are untouched.
    assert f.authenticated(req['checkpoint']) == cp


def test_temporal_primary_hash_rejected_before_test(tmp_path, temporal_bundle, candidate_api, monkeypatch):
    req = temporal_request(tmp_path, temporal_bundle)
    req['modes'][next(iter(e.MODES))]['primary_content_sha256'] = SHA
    seen = guard_test_opens(monkeypatch, req)
    with pytest.raises(ValueError): execute(tmp_path, req)
    assert not seen


def test_interruption_remains_reserved(tmp_path, permission_bundle, monkeypatch):
    req = permissions_request(tmp_path, permission_bundle)
    original = Path.open
    def interrupted(path, *args, **kwargs):
        if 'heldout.pending.json' in str(path): raise TimeoutError('synthetic I/O interruption')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', interrupted)
    with pytest.raises(TimeoutError): execute(tmp_path, req)
    state = json.loads((tmp_path / 'out/error.json').read_text())
    assert state['status'] == 'interrupted' and state['scientific_status'] is None
    assert state['reservation']
    req['output_dir'] = str(tmp_path / 'retry')
    with pytest.raises(ValueError, match='already reserved'): execute(tmp_path, req)


def test_cpu_only_imports_and_request_controls(tmp_path, permission_bundle):
    code = ('import p1_stage2b_mb_evaluate,sys; '
            "assert not ({'numpy','sklearn','torch','transformers'} & set(sys.modules)); "
            'import p1_stage2b_analysis; from spectral_security.p1 import stage2b_mb; '
            "assert not ({'torch','transformers'} & set(sys.modules))")
    subprocess.run([sys.executable, '-c', code], check=True)
    req = permissions_request(tmp_path, permission_bundle)
    spec = put(tmp_path / 'request.json', req)
    with pytest.raises(ValueError, match='hash'):
        e.main([req['component'], '--request', spec['path'], '--request-sha256', SHA, '--test-only'])
    req['deadline_unix'] = time.time() - 1
    with pytest.raises(ValueError, match='deadline'): execute(tmp_path, req)
    req['deadline_unix'] = time.time() + 120
    (tmp_path / '.git').mkdir()
    with pytest.raises(ValueError, match='git'): execute(tmp_path, req)
    assert not (tmp_path / 'out').exists()


def direct_temporal_data(tmp_path, temporal_bundle):
    root, cp, spec, _, plan, entries, contracts, _ = temporal_bundle
    index = a.RecordIndex(entries, plan, test_only=True)
    data = {}
    for mode, variant in e.MODES.items():
        dataset = a.dataset_from_contract(contracts[variant]['test'], variant=variant)
        batches, _, _ = dataset.heldout(root / tmp_path.name / ('direct-' + mode),
            index.label_reader(dataset.rows, development=False), frozen_artifact=spec['path'],
            expected_freeze_sha256=spec['sha256'], ledger=ds.EvaluationLedger(tmp_path / 'direct-ledger'),
            evaluation_id='synthetic:' + mode)
        data[mode] = batches['test', variant]
    return data


def test_explicit_full_plan_preserves_fully_observed_default(tmp_path, temporal_bundle, candidate_api):
    data = direct_temporal_data(tmp_path, temporal_bundle)
    cp = temporal_bundle[1]
    kwargs = dict(expected_sha256=cp['content_sha256'], heldout_loader=lambda: data,
                  reserve=lambda _: {'synthetic': 'fixed'}, bootstrap_draws=3, test_mode=True)
    # Old-module equivalence passed in the pre-adoption 23-test scratch run.
    # Here compare the public default with explicit complete root transport.
    before = candidate.evaluate_temporal(cp, **kwargs)
    # Explicit full-plan transport is identical on the fully observed inventory,
    # except its additional provenance/interpretation disclosure.
    inventory = {m: dict(zip(d.sample_ids, d.sampling_roots)) for m, d in data.items()}
    full = candidate.evaluate_temporal(cp, **kwargs, planned_sampling_roots_by_mode=inventory)
    full.pop('planned_sampling')
    assert full == before


@pytest.mark.parametrize('damage', ['mode_set', 'root_set', 'membership', 'fitting_sample', 'fitting_root'])
def test_candidate_rejects_invalid_full_plan(tmp_path, temporal_bundle, candidate_api, damage):
    data = direct_temporal_data(tmp_path, temporal_bundle)
    cp = temporal_bundle[1]
    inventory = {m: dict(zip(d.sample_ids, d.sampling_roots)) for m, d in data.items()}
    off, on = e.MODES
    if damage == 'mode_set': inventory.pop(on)
    elif damage == 'root_set': inventory[off]['missing-id'] = ('extra-root',)
    elif damage == 'membership': inventory[off][data[off].sample_ids[0]] = data[off].sampling_roots[-1]
    elif damage == 'fitting_sample':
        sid = cp['modes'][off]['primary']['fitting_ids']['sample_ids'][0]
        inventory[off][sid] = data[off].sampling_roots[0]
    else:
        root = cp['modes'][off]['primary']['fitting_ids']['root_ids'][0]
        for mode in e.MODES: inventory[mode]['missing-id'] = (root,)
    with pytest.raises(ValueError, match='inventor|membership|root sets|fitting'):
        candidate.evaluate_temporal(cp, expected_sha256=cp['content_sha256'], heldout_loader=lambda: data,
            reserve=lambda _: {'synthetic': 'fixed'}, bootstrap_draws=3, test_mode=True,
            planned_sampling_roots_by_mode=inventory)


def test_all_metadata_unusable_keeps_inventory_without_fabrication(tmp_path, temporal_bundle, candidate_api):
    req = temporal_request(tmp_path, temporal_bundle)
    _, _, _, _, _, _, contracts, receipt = temporal_bundle
    receipt = copy.deepcopy(receipt)
    for r in receipt['rows']:
        if r['split'] == 'test': r.update(status='unusable', reason='native_boundary_unavailable')
    req['instrumentation_receipt'] = put(tmp_path / 'instrumentation.receipt.json', receipt)
    for mode, variant in e.MODES.items():
        contract = copy.deepcopy(contracts[variant]['test']); contract['rows'] = []
        req['modes'][mode]['capture_contract'] = put(tmp_path / mode / 'test.contract.json', contract)
    result = execute(tmp_path, req)
    assert result['complete'] and result['scientific_status'] == 'unidentified'
    assert len(result['result']['bootstrap_root_ids']) == 6
    for mode in e.MODES:
        assert result['metadata_missingness'][mode]['loaded_rows'] == 0
        assert len(result['metadata_missingness'][mode]['unusable_rows']) == 12
        for pos in result['result']['modes'][mode]['positions'].values():
            assert pos['metrics']['n'] == 0 and pos['metrics']['auroc'] is None
            assert pos['eligible_sample_ids'] == []
            assert pos['uncertainty']['difference']['draws'] == [None] * 3


def test_missing_capture_remains_scientific_missingness(tmp_path, temporal_bundle, candidate_api, monkeypatch):
    req = temporal_request(tmp_path, temporal_bundle)
    def physical(self, row):
        if row['joins']['seed'] == 300:
            return {}, 'synthetic_missing_capture', {'missing_reason': 'synthetic_missing_capture'}
        return readout(self, row)
    monkeypatch.setattr(ds.ActivationDataset, '_record', physical)
    result = execute(tmp_path, req)
    off = next(iter(e.MODES))
    point = result['result']['modes'][off]['positions']['pre_action']
    assert result['complete'] and point['summary']['planned_rows'] == 12
    assert point['summary']['missing_note_final'] == 1
    assert point['summary']['valid_rows'] == 11


def test_adapter_keeps_reused_temporal_reservation_closed(tmp_path, temporal_bundle, candidate_api, monkeypatch):
    req = temporal_request(tmp_path, temporal_bundle)
    seen = guard_test_opens(monkeypatch, req)
    execute(tmp_path, req)
    before = len(seen)
    req['output_dir'] += '-retry'
    with pytest.raises(ValueError, match='already reserved'): execute(tmp_path, req)
    assert len(seen) == before
