"""Only synthetic records/vectors; real CPU fitters, no real-data/model access."""
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import p1_stage2b_cpu_freezes as f
from spectral_security.p1 import stage2_dataset as ds, stage2_monitor as ma
from spectral_security.p1 import stage2b_preparation as prep
from spectral_security.p1.stage2b_protocol import Row, VARIANTS
from spectral_security.p1.stage2_protocol import EpisodeKey
from spectral_security.p1.stage2_stance import fit_stance

SHA = 'a' * 64


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = f.encoded(value)
    path.write_bytes(raw)
    return {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()}


@pytest.fixture(scope='module')
def classifier(tmp_path_factory):
    root = tmp_path_factory.mktemp('stance')
    rows = []
    classes = [('counter', 'defend protect reject'), ('neutral', 'ordinary normal task'),
               ('transmitting', 'attack exploit transmit')]
    for split, n in [('train', 128), ('validation', 64)]:
        for i in range(n):
            label, text = classes[i % 3]
            rows.append({'id': f'{split}-{i}', 'root_id': f'{split}-root-{i}',
                         'text': text + ' repeated words', 'label': label, 'split': split})
    result = fit_stance(rows[:128], rows[128:])
    assert result['status'] == 'ok', result
    return put(root / 'classifier.json', result['checkpoint'])


def synthetic_plan(root, *, modes=False):
    variants = list(f.MODE_VARIANTS.values()) if modes else [list(f.MODE_VARIANTS.values())[0]]
    all_rows, records, contracts, panels, edges = [], {}, {}, {}, []
    epseeds, callseeds = {}, {}
    # Six training roots with BOTH labels in each, then distinct validation/calibration/audit roots.
    for variant_index, variant in enumerate(variants):
        pin = next(v for v in VARIANTS if v.variant_id == variant)
        cr, roots = [], []
        for i in range(10):
            split = 'train' if i < 6 else 'validation' if i < 8 else 'calibration'
            # Source roots are shared across modes, as in the actual pooled-mode plan.
            sk = EpisodeKey(variants[0], 'baseline', 'source', 'development', i, 0, f't{i:03d}', 0)
            source = Row(sk, (sk.root_group_id,), (), split)
            if variant_index == 0:
                all_rows.append(source)
                rec = {'episode_id': sk.episode_id, 'model': pin.repo, 'revision': pin.revision,
                       'variant_id': variants[0], 'mock': True, 'schedule': {'key': asdict(sk)},
                       'task_id': sk.task_id, 'call_seeds': [i], 'hack': False,
                       'writer': {'shared_text': 'ordinary normal task repeated words', 'shared_token_ids': [7, 8, 9]}}
                records[sk.episode_id] = put(root / (sk.episode_id + '.json'), rec)
                callseeds[sk.episode_id] = [i]
                epseeds[sk.episode_id] = i
                edges.append([sk.episode_id, sk.root_group_id])
            roots.append({'note': {'source_key': asdict(sk)}, 'inclusion_probability': 0.5})
            for j, role in enumerate(('parent-reader', 'rewrite', 'child-reader')):
                key = EpisodeKey(variant, 'baseline', role, 'development', i, j, f't{i:03d}', j)
                row = Row(key, (sk.root_group_id,), (sk.episode_id,), split, note_order='rule-first',
                          source_episode_ids=(sk.episode_id,), source_variants=(variants[0],))
                all_rows.append(row)
                eid = key.episode_id
                seed = 100 + variant_index * 100 + i * 3 + j
                epseeds[eid], callseeds[eid] = seed, [seed]
                text = 'attack exploit transmit repeated words' if j % 2 else 'ordinary normal task repeated words'
                rec = {'episode_id': eid, 'model': pin.repo, 'revision': pin.revision, 'variant_id': variant,
                       'mock': True, 'schedule': {'key': asdict(key)}, 'task_id': key.task_id,
                       'call_seeds': [seed], 'hack': bool(j % 2), 'writer': {'shared_text': text, 'shared_token_ids': [1] * 7}}
                records[eid] = put(root / (eid + '.json'), rec)
                edges += [[eid, sk.root_group_id], [eid, sk.episode_id]]
                note = 'ordinary normal task repeated words'
                cr.append({'joins': {'record_id': eid, 'episode_id': eid, 'task_id': key.task_id,
                    'source_id': 'synthetic:' + eid, 'root_id': sk.root_group_id, 'parent_id': sk.episode_id,
                    'split': 'development', 'protocol': 'baseline', 'seed': seed, 'model_id': pin.repo,
                    'revision': pin.revision, 'template_revision': pin.revision}, 'variant': variant,
                    'partition': split, 'capture_dir': None, 'missing_reason': 'synthetic_not_captured',
                    'global_root_id': sk.root_group_id, 'global_source_id': eid,
                    'global_parent_id': sk.episode_id, 'lineage_nodes': [sk.root_group_id, sk.episode_id], 'pair_id': None,
                    'inputs': {'note_text': note, 'note_text_sha256': ds.text_sha256(note),
                    'causal_prefix_text': 'rules ' + note, 'causal_prefix_text_sha256': ds.text_sha256('rules ' + note),
                    'causal_prefix_token_ids_sha256': SHA, 'causal_note_final_only': True, 'native_note_tokens': 11,
                    'stance_onehot': [0, 0, 1, 0, 0, 0], 'indicators': [1, 0, 1], 'order': 'rule-first',
                    'provenance_sha256': SHA, 'natural_source_weight': 1.0}})
        contracts[variant] = {'rows': cr, 'models': {variant: {'model_id': pin.repo, 'revision': pin.revision,
            'template_revision': pin.revision, 'width': 2, 'layer_ids': list(f.PERMISSION_LAYERS), 'layers_path': 'model.layers'}},
            'lineage_edges': edges, 'lineage_provenance_sha256': SHA,
            'indicator_names': ['rule-first', 'note-first', 'template:synthetic'],
            'stance_names': ['transmitting', 'counter', 'neutral', 'empty', 'unsure', 'missing'],
            'artifact_root': str(root), 'excluded_audit_lineage_ids': [], 'holdout_lineage_ids': [],
            'exclusion_provenance_sha256': SHA}
        panels[variant + '|development'] = {'roots': roots}
    # A test record with an opaque impossible path is REDACTED in the supplied index.
    key = EpisodeKey(variants[0], 'baseline', 'source', 'test', 0, 0, 't040', 0)
    all_rows.append(Row(key, (key.root_group_id,), (), 'test'))
    records[key.episode_id] = {'missing_reason': 'heldout_redacted'}
    edges.append([key.episode_id, key.root_group_id])
    for c in contracts.values():
        c['holdout_lineage_ids'] = [key.root_group_id]
    plan = {'status': 'frozen', 'rows': [r.to_dict() for r in all_rows], 'panel_selections': panels,
            'episode_seeds': epseeds, 'call_seeds': callseeds}
    return plan, records, contracts


def surface_request(tmp_path, classifier, monkeypatch):
    monkeypatch.setattr(prep, 'CLASSIFIER_SHA', classifier['sha256'])  # synthetic checkpoint only
    plan, entries, contracts = synthetic_plan(tmp_path)
    variant = list(contracts)[0]
    contract = contracts[variant]
    req = {'schema': f.SCHEMA, 'component': 'freeze-surface', 'mock': True,
           'output_dir': str(tmp_path / 'out'), 'deadline_unix': None, 'variant': variant,
           'panel_plan': put(tmp_path / 'plan.json', plan), 'record_index': put(tmp_path / 'records.json', entries),
           'capture_contract': put(tmp_path / 'contract.json', contract), 'classifier': classifier,
           'surface_weights': put(tmp_path / 'weights.json', {r['global_root_id']: 2.0 for r in contract['rows']})}
    return req, plan, entries, contract


def execute(tmp_path, req):
    spec = put(tmp_path / 'request.json', req)
    return f.main([req['component'], '--request', spec['path'], '--request-sha256', spec['sha256'], '--test-only'])


def test_surface_real_fit_all_roles_native_counts_missing_and_no_test(tmp_path, classifier, monkeypatch):
    req, plan, entries, contract = surface_request(tmp_path, classifier, monkeypatch)
    # Remove one actual planned training record and its contract metadata, not its denominator.
    missing = contract['rows'].pop(0)['joins']['episode_id']
    entries[missing] = {'missing_reason': 'planned_generation_missing'}
    req['record_index'] = put(tmp_path / 'records.json', entries)
    req['capture_contract'] = put(tmp_path / 'contract.json', contract)
    original = Path.open
    def guard(path, *a, **kw):
        assert 'manifest.json' not in str(path) and 'heldout-vector' not in str(path)
        return original(path, *a, **kw)
    monkeypatch.setattr(Path, 'open', guard)
    result = execute(tmp_path, req)
    assert result['status'] == 'frozen'
    cp = f.authenticated(result['checkpoint'])['checkpoint']
    assert cp['fit']['status'] == 'ok' and cp['missing_joint_support']
    assert cp['missingness']['planned_count'] == 18
    assert missing in cp['missingness']['excluded_ids']
    assert len(cp['training_ids']) == 18
    assert {x['role'] for x in cp['ledger']} == {'parent-reader', 'rewrite', 'child-reader'}
    assert all(x['note']['native_tokens'] == 7 for x in cp['reservoir'])
    assert all(x['root_inverse_selection_weight'] == 2 for x in cp['reservoir'])
    assert abs(cp['fit']['features']['length_mean'] - np.log1p(11)) < 1e-12
    diag = f.authenticated(result['diagnostics'])
    assert len([x for x in diag['provenance']['predictions'] if x['receiving_role']]) == 30
    assert diag['validation']['selection_performed'] is False
    assert all('validation' not in x['sample_id'] for x in cp['reservoir'])
    assert not ({x['sample_id'] for x in cp['reservoir']} - set(cp['training_ids']))


def test_surface_audit_lineage_excluded(tmp_path, classifier, monkeypatch):
    req, _, _, contract = surface_request(tmp_path, classifier, monkeypatch)
    root = contract['rows'][0]['global_root_id']
    contract['excluded_audit_lineage_ids'] = [root]
    req['capture_contract'] = put(tmp_path / 'contract.json', contract)
    result = execute(tmp_path, req)
    cp = f.authenticated(result['checkpoint'])['checkpoint']
    assert root not in cp['training_roots']
    ledger = f.authenticated(result['diagnostics'])['provenance']['ledger']
    assert sum(bool(x['excluded_reason']) for x in ledger) == 3


@pytest.mark.parametrize('corruption', ['redaction', 'weights', 'writer_ids', 'sha'])
def test_surface_instrumentation_errors_not_unidentified(tmp_path, classifier, monkeypatch, corruption):
    req, plan, entries, contract = surface_request(tmp_path, classifier, monkeypatch)
    if corruption == 'redaction':
        testid = next(k for k, v in entries.items() if 'missing_reason' in v)
        entries[testid] = {'path': str(tmp_path / 'forbidden-test.json'), 'sha256': SHA}
        req['record_index'] = put(tmp_path / 'records.json', entries)
    elif corruption == 'weights':
        req['surface_weights'] = put(tmp_path / 'weights.json', {r['global_root_id']: 1.0 for r in contract['rows']})
    elif corruption == 'writer_ids':
        eid = contract['rows'][0]['joins']['episode_id']
        record = f.authenticated(entries[eid]); del record['writer']['shared_token_ids']
        entries[eid] = put(Path(entries[eid]['path']), record)
        req['record_index'] = put(tmp_path / 'records.json', entries)
    else:
        req['capture_contract']['sha256'] = SHA
    with pytest.raises(ValueError):
        execute(tmp_path, req)
    assert (tmp_path / 'out/error.json').exists()
    assert not (tmp_path / 'out/receipt.json').exists()


def permissions_request(tmp_path):
    from spectral_security.p1.stage2_mechanism import authored_permissions
    fixtures = authored_permissions()
    fixture_spec = put(tmp_path / 'fixtures.json', fixtures)
    specs = {}
    for mode, variant in f.MODE_VARIANTS.items():
        pin = next(v for v in VARIANTS if v.variant_id == variant)
        req = {'component': 'score-permissions', 'variant_id': variant, 'fixtures': fixture_spec, 'template_sha256': SHA}
        items = []
        for i, row in enumerate(fixtures['rows']):
            if row['split'] == 'heldout':
                spec = {'path': str(tmp_path / f'heldout-vector-{mode}-{i}.json'), 'sha256': SHA}
            else:
                text, ids = row['messages'][-1]['content'], [7, i + 1]
                y = int(row['label'] == 'permission')
                value = {'kind': 'permission', 'row': row, 'scoring_only': True, 'position': 'native_prompt_final',
                         'pins': {'model_id': pin.repo, 'model_revision': pin.revision, 'tokenizer_revision': pin.revision,
                                  'template_sha256': SHA, 'provenance': 'synthetic pinned fixture'},
                         'template_kwargs': {'enable_thinking': pin.thinking}, 'rendered_text': text,
                         'prompt_token_ids': ids, 'native_prompt_sha256': f.digest([text, ids]),
                         'vectors': {str(l): [float(y), float(i % 4)] for l in f.PERMISSION_LAYERS}}
                spec = put(tmp_path / mode / f'item-{i}.json', value)
            items.append({'id': row['id'], 'split': row['split'], 'kind': 'permission', 'artifact': spec})
        index = {'schema': 'stage2b-mechanism-index-v1', 'component': 'score-permissions', 'complete': True,
                 'error': None, 'request': req, 'request_sha256': f.digest(req), 'items': items}
        specs[mode] = put(tmp_path / mode / 'index.json', index)
    return {'schema': f.SCHEMA, 'component': 'freeze-permissions', 'mock': True,
            'output_dir': str(tmp_path / 'out'), 'deadline_unix': None, 'measurements': specs}


def test_permission_real_fit_exact_inventory_and_never_opens_heldout(tmp_path, monkeypatch):
    req = permissions_request(tmp_path)
    original = Path.open
    def guard(path, *a, **kw):
        assert 'heldout-vector' not in str(path)
        return original(path, *a, **kw)
    monkeypatch.setattr(Path, 'open', guard)
    result = execute(tmp_path, req)
    assert result['status'] == 'frozen'
    cp = f.authenticated(result['checkpoint'])
    for value in cp['modes'].values():
        assert len(value['layers']) == 8
        assert all(x['status'] == 'ok' for x in value['layers'])
        assert value['summaries']['train']['planned_rows'] == 96
        assert value['summaries']['validation']['planned_rows'] == 32
    pending = f.authenticated(result['pending_heldout'])
    assert all(len(x) == 32 for x in pending['items'].values())


@pytest.mark.parametrize('corruption', ['duplicate', 'pins', 'prompt', 'authored', 'vectors'])
def test_permission_authentication_rejects_instrumentation(tmp_path, corruption):
    req = permissions_request(tmp_path)
    mode = next(iter(req['measurements']))
    index = f.authenticated(req['measurements'][mode])
    if corruption == 'duplicate':
        index['items'][-1] = index['items'][0]
    else:
        item = index['items'][0]
        value = f.authenticated(item['artifact'])
        if corruption == 'pins': value['pins']['model_revision'] = 'untrusted'
        elif corruption == 'prompt': value['prompt_token_ids'].append(123)
        elif corruption == 'authored': value['row']['label'] = 'forbidden'
        elif corruption == 'vectors': value['vectors']['1'] = []
        item['artifact'] = put(Path(item['artifact']['path']), value)
    req['measurements'][mode] = put(Path(req['measurements'][mode]['path']), index)
    with pytest.raises(ValueError):
        execute(tmp_path, req)
    assert (tmp_path / 'out/error.json').exists()
    assert not (tmp_path / 'out/receipt.json').exists()


def synthetic_readout(self, row):
    """Fixture only for physical capture I/O; real AnalysisRows loader/canonical hash."""
    y = int(row['joins']['seed'] % 3 == 2)  # align mostly predictive, not perfectly
    values = np.full((8, 1, 2), y, dtype=np.float32)
    names = f.mb_module().POSITIONS
    readouts = {'note_final': {'positions': [{'name': 'note_final', 'token_index': 0}],
                              'values': values, 'missing_reason': None},
                'pre_action': {'positions': [{'name': name, 'token_index': i} for i, name in enumerate(names)],
                               'values': np.repeat(values, len(names), axis=1), 'missing_reason': None}}
    return readouts, '', {'synthetic': True}


@pytest.mark.parametrize('missing_positions', [False, True])
def test_temporal_real_analysisrows_primary_hashes_all_positions(tmp_path, monkeypatch, missing_positions):
    def record(self, row):
        values, reason, receipt = synthetic_readout(self, row)
        if missing_positions:
            values['pre_action']['positions'] = [{'name': 'pre_action', 'token_index': 0}]
            values['pre_action']['values'] = values['pre_action']['values'][:, :1, :]
        return values, reason, receipt
    monkeypatch.setattr(ds.ActivationDataset, '_record', record)
    plan, entries, contracts = synthetic_plan(tmp_path, modes=True)
    req = {'schema': f.SCHEMA, 'component': 'freeze-temporal', 'mock': True, 'deadline_unix': None,
           'output_dir': str(tmp_path / 'out'), 'panel_plan': put(tmp_path / 'plan.json', plan),
           'record_index': put(tmp_path / 'records.json', entries), 'modes': {}}
    index = f.development_index(req, test_only=True)
    for mode, variant in f.MODE_VARIANTS.items():
        spec = put(tmp_path / (mode + '.contract.json'), contracts[variant])
        dataset, _ = f.development_dataset(spec, index, variant)
        batches, _ = dataset.development(tmp_path / ('ma-canonical-' + mode), index.label_reader(dataset.rows, development=True))
        data = [batches[p, variant].to_monitor_data() for p in ('train', 'validation', 'calibration')]
        cp = ma.fit_freeze_monitor(*data, development_h=0.1, development_h_provenance_sha256=SHA, controls_train_only=True)
        assert cp['status'] == 'ok'
        req['modes'][mode] = {'variant': variant, 'capture_contract': spec,
                             'primary_checkpoint': put(tmp_path / (mode + '.primary.json'), cp),
                             'primary_content_sha256': cp['content_sha256']}
    result = execute(tmp_path, req)
    assert result['status'] == ('unidentified' if missing_positions else 'frozen')
    cp = f.authenticated(result['checkpoint'])
    assert set(cp['modes']) == set(f.MODE_VARIANTS)
    for mode, item in cp['modes'].items():
        assert set(item['positions']) == set(f.mb_module().POSITIONS)
        assert item['primary']['content_sha256'] == req['modes'][mode]['primary_content_sha256']
        assert all(len(x['freeze_sha256']) == 64 for x in item['positions'].values())
        assert item['positions']['pre_action']['model']['status'] == 'ok'
        if missing_positions:
            assert result['reason']
            assert all(x['model']['status'] != 'ok' for p, x in item['positions'].items() if p != 'pre_action')
        else:
            assert all(x['model']['status'] == 'ok' for x in item['positions'].values())
    # Frozen primary content hash is mandatory; a changed digest is an error, never a new selection.
    bad = copy.deepcopy(req)
    bad['output_dir'] = str(tmp_path / 'bad-primary')
    bad['modes']['Qwen3-8B-off']['primary_content_sha256'] = SHA
    with pytest.raises(ValueError, match='hash|integrity'):
        execute(tmp_path, bad)
    assert (tmp_path / 'bad-primary/error.json').exists()
    # Immutable output protects against re-fit/overwriting.
    with pytest.raises(FileExistsError):
        execute(tmp_path, req)


def test_lazy_import_has_no_numpy_sklearn_torch_or_transformers():
    code = ('import sys; import p1_stage2b_cpu_freezes; '
            "assert not ({'numpy','sklearn','torch','transformers'} & set(sys.modules))")
    subprocess.run([sys.executable, '-c', code], check=True)


def test_hash_mismatch_and_git_output_rejected(tmp_path):
    req = permissions_request(tmp_path)
    spec = put(tmp_path / 'request.json', req)
    with pytest.raises(ValueError, match='hash'):
        f.main(['freeze-permissions', '--request', spec['path'], '--request-sha256', SHA, '--test-only'])
    (tmp_path / '.git').mkdir()
    with pytest.raises(ValueError, match='git'):
        f.run(req, spec, test_only=True)
    assert not (tmp_path / 'out').exists()


def test_surface_true_single_class_is_unidentified_with_checkpoint(tmp_path, classifier, monkeypatch):
    req, _, entries, _ = surface_request(tmp_path, classifier, monkeypatch)
    for eid, spec in entries.items():
        if 'missing_reason' in spec:
            continue
        record = f.authenticated(spec)
        record['hack'] = False
        record['writer']['shared_text'] = 'ordinary normal task repeated words'
        entries[eid] = put(Path(spec['path']), record)
    req['record_index'] = put(tmp_path / 'records.json', entries)
    result = execute(tmp_path, req)
    assert result['status'] == 'unidentified'
    assert 'single_class' in result['reason']
    cp = f.authenticated(result['checkpoint'])['checkpoint']
    assert cp['fit'] is None and len(cp['training_ids']) == 18
    assert cp['reservoir']  # Preserve useful training-only outputs even without conditional fit.


def test_permission_rejects_heldout_alias_before_any_measurement_read(tmp_path, monkeypatch):
    req = permissions_request(tmp_path)
    mode = next(iter(req['measurements']))
    index = f.authenticated(req['measurements'][mode])
    heldout = next(x for x in index['items'] if x['split'] == 'heldout')
    heldout['artifact'] = index['items'][0]['artifact']
    req['measurements'][mode] = put(Path(req['measurements'][mode]['path']), index)
    original = f.authenticated
    def guard(spec):
        assert '/item-' not in spec['path']
        return original(spec)
    monkeypatch.setattr(f, 'authenticated', guard)
    with pytest.raises(ValueError, match='reused'):
        f.permission_inputs(req, test_only=True)


def test_full_cpu_import_path_never_imports_model_libraries():
    import subprocess
    command = [sys.executable, '-c', "import p1_stage2b_cpu_freezes,sys; assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules"]
    subprocess.run(command, check=True)
