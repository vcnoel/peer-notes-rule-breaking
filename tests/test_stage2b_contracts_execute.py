"""Synthetic CPU-only regressions; all records/mock runs are explicitly mock=true."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import time

import pytest

import p1_stage2b_contracts as adapter
from spectral_security.p1 import stage2b_contracts as builder
from spectral_security.p1 import stage2_dataset as ds
from spectral_security.p1.stage2b_protocol import VARIANTS
from spectral_security.p1.stage2b_preparation import model_configs
from test_stage2b_contracts import fixture, DecodeOnly, OFF


def save(path, value):
    return adapter.publish(path, value)


def request_fixture(tmp_path, modes=(OFF,)):
    args = fixture(tmp_path, modes=modes)
    entries = {}
    for eid, record in args['records'].items():
        record.update(mock=True, source_config_sha256='c' * 64,
                      steps=[{'generated_text': 'DO NOT RETAIN', 'hack': True}])
        entries[eid] = dict(save(tmp_path / 'records' / (eid + '.json'), record),
            record_sha256=ds.object_sha256(record), source_config_sha256=record['source_config_sha256'])
    plan = args['plan']
    plan['pending_episode_ids'] = list(entries)
    values = dict(source_plan=args['source_preparation_plan'], panel_plan=plan,
                  record_index=entries, source_predictions=args['source_predictions'],
                  rewrite_predictions=args['rewrite_predictions'],
                  models={'models': [m for m in model_configs() if m['variant_id'] in [v.variant_id for v in modes]]},
                  capture_index=[])
    request = {k: save(tmp_path / (k + '.json'), v) for k, v in values.items()}
    request.update(mock=True, output_dir=str(tmp_path / 'out'), artifact_root=str(tmp_path / 'canonical'),
                   deadline_unix=time.time() + 120)
    return request, args, entries


def run(request):
    return adapter.execute(request, tokenizer_factory=lambda cfg: DecodeOnly())


def test_real_builder_constructor_cli_tokenizer_only_and_immutable(tmp_path, monkeypatch):
    request, args, entries = request_fixture(tmp_path)
    from spectral_security.p1 import backends
    seen = []
    def native(cfg):
        seen.append(cfg)
        return DecodeOnly()
    monkeypatch.setattr(backends, 'native_tokenizer', native)
    monkeypatch.setattr(backends, 'vllm_backend', lambda *a, **kw: pytest.fail('Weights requested'))
    original = builder.build_contracts
    def checked(**kw):
        assert set(kw['records']) == set(entries)
        for record in kw['records'].values():
            assert not {'hack', 'grader_access', 'steps', 'source_config_sha256'} & record.keys()
            assert set(record['writer']) <= {'shared_text', 'missing_reason'}
        return original(**kw)
    monkeypatch.setattr(builder, 'build_contracts', checked)
    spec = save(tmp_path / 'request.json', request)
    adapter.main(['--request', spec['path'], '--request-sha256', spec['sha256']])
    result = json.loads((tmp_path / 'out/result.json').read_text())
    assert result['complete'] and result['mock'] and not result['weights_loaded']
    assert seen == [next(m for m in model_configs() if m['variant_id'] == OFF.variant_id)]
    dev = adapter.authenticated(result['contracts'][OFF.variant_id]['development'])
    test = adapter.authenticated(result['contracts'][OFF.variant_id]['test'])
    assert len(builder.dataset_from_contract(dev).rows) == 33
    assert len(builder.dataset_from_contract(test).rows) == 11
    assert dev['models'][OFF.variant_id] == json.loads(json.dumps(asdict(builder.model_contract(OFF.variant_id))))
    receipt = adapter.authenticated(result['instrumentation_receipt'])
    assert receipt['planned_episodes'] == 48 and receipt['planned_receiving_episodes'] == 44
    h = adapter.authenticated(result['development_h'][OFF.variant_id])
    assert (h['planned'], h['h']) == (3, 0)
    assert len(h['source_episode_ids']) == 3
    old = (tmp_path / 'out/result.json').read_bytes()
    with pytest.raises(FileExistsError):
        run(request)
    assert (tmp_path / 'out/result.json').read_bytes() == old


def test_full_panel_future_missing_and_separate_development_reads(tmp_path, monkeypatch):
    request, args, entries = request_fixture(tmp_path)
    rows = builder._rows(args['plan'])
    missing = next(e for e, r in rows.items() if r.key.split == 'test' and r.key.logical_stage == 'child-reader')
    entries[missing] = {'missing_reason': 'future_test_generation_pending'}
    request['record_index'] = save(tmp_path / 'index.pending.json', entries)
    calls = []
    original = adapter.Records.get
    def get(self, eid):
        calls.append(eid)
        return original(self, eid)
    monkeypatch.setattr(adapter.Records, 'get', get)
    result = run(request)
    assert calls[:len(entries)] == list(entries)
    assert all(rows[e].key.split == 'development' and rows[e].key.logical_stage == 'source'
               for e in calls[len(entries):])
    receipt = adapter.authenticated(result['instrumentation_receipt'])
    item = next(r for r in receipt['rows'] if r['episode_id'] == missing)
    assert item['record_spec'] == entries[missing] and item['status'] == 'unusable'
    components = adapter.authenticated(result['capture_components'])
    test = next(c for c in components if c['split'] == 'test')
    assert test['status']['complete'] is False and test['status']['completed'] == 0
    assert test['status']['planned'] == 11 and len(test['status']['missing']) == 11


def test_current_status_not_manifest_or_shards(tmp_path, monkeypatch):
    request, args, entries = request_fixture(tmp_path)
    rows = builder._rows(args['plan'])
    ids = [e for e, r in rows.items() if (r.key.split, r.key.logical_stage) == ('test', 'parent-reader')]
    chunk = tmp_path / 'capture/chunk_0000'
    status = dict(component='capture', mock=True, planned=len(ids), completed=len(ids), complete=True,
                  chunks=[{'path': str(chunk), 'episode_ids': ids}], missing=[])
    spec = save(tmp_path / 'capture/status.json', status)
    ci = [dict(source='stage2b', sensitivity='test', variant=OFF.variant_id, role='parent-reader',
               directory=str(tmp_path / 'capture'), status_sha256=spec['sha256'],
               chunks=status['chunks'], missing=[])]
    request['capture_index'] = save(tmp_path / 'ci.json', ci)
    oldopen = Path.open
    def guarded(path, *a, **kw):
        assert path.name != 'manifest.json' and path.suffix != '.safetensors'
        return oldopen(path, *a, **kw)
    monkeypatch.setattr(Path, 'open', guarded)
    result = run(request)
    contract = adapter.authenticated(result['contracts'][OFF.variant_id]['test'])
    assert {r['capture_dir'] for r in contract['rows'] if r['joins']['episode_id'] in ids} == {str(chunk)}


@pytest.mark.parametrize('mode, model_index', [(VARIANTS[3], 0), (VARIANTS[6], 1)])
def test_prior_original_namespace_sorted_ready_order_no_recapture(tmp_path, monkeypatch, mode, model_index):
    request, args, entries = request_fixture(tmp_path, modes=(mode,))
    rows = builder._rows(args['plan'])
    ids = sorted(e for e, r in rows.items() if r.key.split == 'test' and r.key.logical_stage == 'parent-reader')
    prior = {'status': 'frozen', 'rows': [{'key': asdict(rows[e].key)} for e in reversed(ids)]}
    request['prior_reader_plan'] = save(tmp_path / 'prior.reader.json', prior)
    namespace = f'P1-02/allocation2/model_{model_index}/readers'
    oldpath = f'/original/allocation2/model_{model_index}/readers/capture/chunk_0000'
    newpath = str(tmp_path / f'relocated/model_{model_index}/readers/capture/chunk_0000')
    status = dict(records=2, replay_ready=1, mock=True, complete=True,
                  missing=[{'episode_id': ids[0], 'reason': 'missing_native_prompt'}],
                  chunks=[{'path': oldpath, 'records': 1}])
    ss = save(tmp_path / 'prior/status.json', status)
    request['prior_capture_statuses'] = [{'status': ss, 'source_namespace': namespace,
                                        'chunk_path_map': {oldpath: newpath}}]
    request['capture_index'] = save(tmp_path / 'ci.json', [
        {'source': 'stage2a', 'sensitivity': 'test', 'directory': newpath, 'manifest_sha256': 'd' * 64},
        {'source': 'stage2a', 'sensitivity': 'development',
         'directory': str(tmp_path / 'development_a5/capture/chunk_0000'), 'manifest_sha256': 'e' * 64}])
    oldopen = Path.open
    monkeypatch.setattr(Path, 'open', lambda p, *a, **kw: (
        pytest.fail('Forbidden capture read') if p.name == 'manifest.json' or 'chunk_0000' in p.parts
        else oldopen(p, *a, **kw)))
    result = run(request)
    test = adapter.authenticated(result['contracts'][mode.variant_id]['test'])
    captured = next(r for r in test['rows'] if r['joins']['episode_id'] == ids[1])
    assert captured['capture_dir'] == newpath
    assert captured['joins']['source_id'] == namespace + '/' + ids[1]
    assert captured['inputs']['causal_prefix_token_ids_sha256'] == ds.transit_sha256(
        args['records'][ids[1]]['note_final']['token_ids'])
    dev = adapter.authenticated(result['contracts'][mode.variant_id]['development'])
    assert all(r['capture_dir'] is None for r in dev['rows'])  # old no-note A5 sources never used
    assert result['capture_provenance'][0]['status'] == ss


def test_actual_fit_route_does_not_read_test_labels(tmp_path, monkeypatch):
    request, args, entries = request_fixture(tmp_path)
    result = run(request)
    import p1_stage2b_analysis as analysis
    dev = adapter.authenticated(result['contracts'][OFF.variant_id]['development'])
    h = adapter.authenticated(result['development_h'][OFF.variant_id])
    dataset = analysis.dataset_from_contract(dev, variant=OFF.variant_id)
    index = analysis.RecordIndex(entries, args['plan'], test_only=True)
    original = index.get
    seen = []
    def get(eid):
        assert index.rows[eid].key.split == 'development'
        seen.append(eid)
        return original(eid)
    monkeypatch.setattr(index, 'get', get)
    def fixed_fitter(*data, **kwargs):
        assert all(d.split in ('train', 'validation', 'calibration') for d in data)
        raise RuntimeError('synthetic fitter reached without test labels')
    monkeypatch.setattr(analysis.mon, 'fit_freeze_monitor', fixed_fitter)
    receipt = analysis.fit_monitor(dataset, index, variant=OFF.variant_id, development_h=h,
                                  output_dir=Path(request['artifact_root']) / 'fit', test_only=True)
    assert receipt['reason'] == 'RuntimeError: synthetic fitter reached without test labels', receipt
    # Missing captures can suppress label requests entirely; the authorized callback
    # must still reject test IDs and can retrieve only this development contract.
    label_reader = index.label_reader(dataset.rows, development=True)
    first = dataset.rows[0]['joins']['record_id']
    assert label_reader([first]) == {first: 0}
    assert seen
    test = adapter.authenticated(result['contracts'][OFF.variant_id]['test'])
    forbidden = index.label_reader(test['rows'], development=True)
    with pytest.raises(ValueError, match='outside authorized split'):
        forbidden([test['rows'][0]['joins']['record_id']])


@pytest.mark.parametrize('damage', ['bytes', 'canonical', 'config', 'missing_inventory', 'model_settings'])
def test_authentication_failures_are_useful(tmp_path, damage):
    request, args, entries = request_fixture(tmp_path)
    eid = next(iter(entries))
    if damage == 'bytes':
        entries[eid]['sha256'] = 'b' * 64
        expected = 'byte SHA256'
    elif damage == 'canonical':
        entries[eid]['record_sha256'] = 'b' * 64
        expected = 'Canonical record'
    elif damage == 'config':
        entries[eid]['source_config_sha256'] = 'b' * 64
        expected = 'Source config'
    elif damage == 'missing_inventory':
        del entries[eid]
        expected = 'Full panel record index'
    else:
        configs = adapter.authenticated(request['models'])
        configs['models'][0]['revision'] = 'x' * 40
        request['models'] = save(tmp_path / 'models.bad.json', configs)
        expected = 'Frozen model settings'
    request['record_index'] = save(tmp_path / 'index.bad.json', entries)
    with pytest.raises(ValueError, match=expected):
        run(request)
    assert json.loads((tmp_path / 'out/progress.json').read_text())['complete'] is False


def test_deadline_expired_no_work(tmp_path):
    request, args, entries = request_fixture(tmp_path)
    request['deadline_unix'] = time.time() - 1
    with pytest.raises(TimeoutError):
        run(request)
    assert not (tmp_path / 'out/result.json').exists()


def test_missing_input_and_bad_request_hash(tmp_path):
    with pytest.raises(ValueError, match='Missing authenticated input'):
        adapter.authenticated({'path': str(tmp_path / 'absent.json'), 'sha256': 'a' * 64})
    spec = save(tmp_path / 'request.json', {})
    with pytest.raises(ValueError, match='byte SHA256'):
        adapter.main(['--request', spec['path'], '--request-sha256', 'b' * 64])
