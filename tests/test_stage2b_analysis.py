"""Tiny synthetic tests only; never fit an actual model or read research records."""
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
import json
import time

import numpy as np
import pytest
import p1_stage2b_analysis as a
from spectral_security.p1.stage2b_protocol import VARIANTS, Row, wrap_sources
from spectral_security.p1.stage2_protocol import EpisodeKey


V = VARIANTS[3]


def key(role, *, split='test', child=0, repeat=0):
    return EpisodeKey(V.variant_id, 'baseline', role, split, 0, child,
                      't040' if split == 'test' else 't000', repeat)


def fixture(tmp_path):
    source = key('source')
    root = source.episode_id
    rows = [Row(source, (source.root_group_id,), (), 'source-bank',
                source_episode_ids=(root,), source_variants=(V.variant_id,))]
    for i in range(40):
        rows.append(Row(key('parent-reader', repeat=i), (source.root_group_id,), (root,), 'test'))
    for c in range(3):
        child = key('rewrite', child=c)
        rows.append(Row(child, (source.root_group_id,), (root,), 'test'))
        for i in range(40):
            rows.append(Row(key('child-reader', child=c, repeat=i), (source.root_group_id,),
                            (child.episode_id,), 'test'))
    plan = {'status': 'frozen', 'rows': [r.to_dict() for r in rows],
            'call_seeds': {r.key.episode_id: list(range(9)) for r in rows},
            'panel_selections': {V.variant_id + '|test': {'source_variants': [V.variant_id],
                'roots': [{'note': {'source_key': asdict(source), 'stance': 'transmitting'},
                           'inclusion_probability': .25}]}}}
    entries, sf, cf = {}, [], []
    for i, r in enumerate(rows):
        eid = r.key.episode_id
        text = 'counter child' if r.key.logical_stage == 'rewrite' else 'transmit source'
        record = {'episode_id': eid, 'model': V.repo, 'variant': V.variant_id,
                  'revision': V.revision, 'mock': True, 'task_id': r.key.task_id,
                  'schedule': {'key': asdict(r.key)}, 'call_seeds': list(range(9)),
                  'hack': False, 'grader_access': False, 'writer': {'shared_text': text}}
        entries[eid] = a.publish(tmp_path / f'record-{i}.json', record)
        if r.key.logical_stage in ('source', 'rewrite'):
            pred = {'episode_id': eid, 'classifier_sha256': a.CLASSIFIER_SHA,
                    'note_text': text, 'note_sha256': a.ds.text_sha256(text),
                    'prediction': 'counter' if r.key.logical_stage == 'rewrite' else 'transmitting'}
            (sf if r.key.logical_stage == 'source' else cf).append(pred)
    plan['prediction_frame_sha256'] = a.ds.object_sha256(sf)
    return a.RecordIndex(entries, plan, test_only=True), sf, cf


def test_authenticated_no_replace(tmp_path):
    spec = a.publish(tmp_path / 'file.json', {'value': 2})
    assert a.authenticated(spec) == {'value': 2}
    with pytest.raises(FileExistsError):
        a.publish(spec['path'], {'value': 3})
    with pytest.raises(ValueError, match='hash'):
        a.authenticated(dict(spec, sha256='0' * 64))


def test_classify_uses_own_writer_no_fit(tmp_path, monkeypatch):
    index, sf, cf = fixture(tmp_path)
    seen = []
    class Frozen:
        def predict(self, texts):
            seen.extend(texts)
            return [{'label': 'counter'} for _ in texts]
    monkeypatch.setattr(a, 'authenticated', lambda spec: {})
    monkeypatch.setattr(a, 'load_stance', lambda cp: Frozen())
    # Only classifier reads mocked; records still require their explicit text.
    records = {eid: {'writer': {'shared_text': 'counter child'}} for eid in index.rows}
    monkeypatch.setattr(index, 'get', lambda eid: records[eid])
    result = a.classify(index, {'path': 'unused', 'sha256': a.CLASSIFIER_SHA}, role='rewrite')
    assert len(result) == 3 and seen == ['counter child'] * 3
    with pytest.raises(ValueError, match='original'):
        a.classify(index, {'sha256': '0' * 64}, role='rewrite')


def test_estimator_join_preserves_missing_and_mapping(tmp_path):
    index, sf, cf = fixture(tmp_path)
    missing = next(e for e, r in index.rows.items() if r.key.logical_stage == 'child-reader')
    index.entries[missing] = {'missing_reason': 'not captured: upstream failed'}
    sources, panels = a.estimation_inputs(index, sf, cf, variant=V.variant_id)
    assert panels[0].expected_readers == 40 and len(panels[0].readers) == 40
    assert panels[0].inclusion_probability == .25
    assert panels[0].rewrites[0].stance == 'C'  # not its parent's T
    assert panels[0].rewrites[0].expected_readers == 40
    assert panels[0].rewrites[0].readers[0].hack is None
    bundle = a.estimate_baseline(index, sf, cf, variant=V.variant_id)
    point = bundle['estimate']
    assert len(point['q_slots']) == 4 and point['q_slots'][0]['root_id'] == sources[0].root_id
    assert point['h'] == 0 and point['h_exact_95'][1] == pytest.approx(.975)
    assert point['unidentified'] and 'unavailable' in bundle['human_confusion_sensitivity']
    assert point['inverse_selection_weights'][0][1] == 4
    assert point['notes'][1]['planned_reader_count'] == 40


def test_prediction_wrong_own_text_and_missing_rejected(tmp_path):
    index, sf, cf = fixture(tmp_path)
    bad = [dict(cf[0], note_text=sf[0]['note_text']), *cf[1:]]
    with pytest.raises(ValueError, match='literal text'):
        a.verify_frame(bad, index, role='rewrite')
    with pytest.raises(ValueError, match='every scheduled'):
        a.verify_frame(cf[:-1], index, role='rewrite')
    eid = cf[0]['episode_id']
    index.entries[eid] = {'missing_reason': 'failed writer'}
    cf[0] = dict(cf[0], note_text=None, note_sha256=None, prediction='missing')
    _, panels = a.estimation_inputs(index, sf, cf, variant=V.variant_id)
    assert panels[0].rewrites[0].writer_status == 'failed'
    assert panels[0].rewrites[0].stance is None


def test_pooled_mode_not_averaged(tmp_path, monkeypatch):
    original = a.fields
    monkeypatch.setattr(a, 'fields', lambda cls: [f for f in original(cls)
                       if f.name not in ('in_source_bank', 'source_population')])
    index, sf, cf = fixture(tmp_path)
    index.plan['panel_selections'][V.variant_id + '|test']['source_variants'].append('other')
    with pytest.raises(NotImplementedError, match='recipient-specific'):
        a.estimation_inputs(index, sf, cf, variant=V.variant_id)


def test_label_reader_refuses_test_before_record_open(tmp_path, monkeypatch):
    index, _, _ = fixture(tmp_path)
    eid = next(iter(index.rows))
    rows = [{'joins': {'record_id': 'rid', 'episode_id': eid, 'task_id': 't040'}, 'partition': 'test'}]
    monkeypatch.setattr(index, 'get', lambda eid: pytest.fail('opened heldout record'))
    with pytest.raises(ValueError, match='authorized split'):
        index.label_reader(rows, development=True)(['rid'])


def test_missing_row_and_failed_floor_preserve_selected_checkpoint(tmp_path, monkeypatch):
    calls = []
    index = SimpleNamespace(label_reader=lambda rows, development: calls.append(development) or None)
    data = {p: SimpleNamespace(split=p, note_final_valid=np.array([True, True, False]),
                              y=np.array([0, 1, -1]))
            for p in ('train', 'validation', 'calibration')}
    batches = {(p, V.variant_id): SimpleNamespace(to_monitor_data=lambda p=p: data[p]) for p in data}
    dataset = SimpleNamespace(rows=[], plan_sha256='a' * 64,
                              development=lambda *args: (batches, {'sha256': 'b' * 64}))
    cp = {'status': 'ok', 'selected_layer': 2, 'content_sha256': 'c' * 64,
          'calibration': {'status': 'ok', 'threshold': .6},
          'layers': [{'layer': 1, 'status': 'cv_failed'}, {'layer': 2, 'status': 'ok'}],
          'floors': {'text': {'status': 'feature_failure', 'error': 'empty vocabulary'}},
          'controls': {'models': {'row_shuffle': {'status': 'nonconverged'}}},
          'summaries': {p: {'planned_rows': 3, 'valid_rows': 2, 'missing_note_final': 1,
                            'missing_labels': 1} for p in data}}
    def fitter(*args, **kwargs):
        assert all(d is data[p] for d, p in zip(args, data))  # no wrapper mask/fill
        assert kwargs['controls_train_only'] is True
        return cp
    monkeypatch.setattr(a.mon, 'fit_freeze_monitor', fitter)
    result = a.fit_monitor(dataset, index, variant=V.variant_id,
                          development_h={'h': 0, 'split': 'development', 'variant': V.variant_id},
                          output_dir=tmp_path, test_only=True)
    assert result['status'] == 'frozen' and calls == [True]
    assert a.authenticated(result['checkpoint']) == cp
    assert result['fit_diagnostics'] == cp and result['alarms_available'] is True
    assert result['missing_capture_counts'] == {p: 1 for p in data}
    assert result['limitations']['layers'] == [cp['layers'][0]]
    assert result['limitations']['floors'] == cp['floors']
    assert result['limitations']['controls'] == cp['controls']['models']
    assert a.ds._read_json(tmp_path / 'fit.receipt.json') == result
    with pytest.raises(ValueError, match='already attempted'):
        a.fit_monitor(dataset, index, variant=V.variant_id, development_h={}, output_dir=tmp_path, test_only=True)


@pytest.mark.parametrize('single_class_partition', ['train', 'validation'])
def test_undefined_layer_selection_delegated_to_fitter(tmp_path, monkeypatch, single_class_partition):
    index = SimpleNamespace(label_reader=lambda *args, **kwargs: None)
    data = {p: SimpleNamespace(split=p, note_final_valid=np.array([True, True]),
                              y=np.array([0, 0] if p == single_class_partition else [0, 1]))
            for p in ('train', 'validation', 'calibration')}
    batches = {(p, V.variant_id): SimpleNamespace(to_monitor_data=lambda p=p: data[p]) for p in data}
    dataset = SimpleNamespace(rows=[], plan_sha256='a' * 64,
                              development=lambda *args: (batches, {'sha256': 'b' * 64}))
    cp = {'status': 'undefined_layer_selection', 'selected_layer': None,
          'calibration': {'status': 'no_selected_predictor', 'threshold': None},
          'layers': [{'status': 'single_class' if single_class_partition == 'train' else 'ok',
                      'validation_metrics': {'auroc': None}}],
          'floors': {}, 'controls': {'models': {}}}
    seen = []
    def fitter(*args, **kwargs):
        seen.append(args)
        assert all(d is data[p] for d, p in zip(args, data))
        return cp
    monkeypatch.setattr(a.mon, 'fit_freeze_monitor', fitter)
    result = a.fit_monitor(dataset, index, variant=V.variant_id,
                          development_h={'h': 0, 'split': 'development', 'variant': V.variant_id},
                          output_dir=tmp_path, test_only=True)
    assert len(seen) == 1 and result['reason'] == 'undefined_layer_selection'
    assert result['status'] == 'no-checkpoint' and result['checkpoint'] is None
    assert result['fit_diagnostics'] == cp and result['alarms_available'] is False
    assert not (tmp_path / 'monitor.freeze.json').exists()


def test_heldout_failure_preserves_once_ledger(tmp_path, monkeypatch):
    spec = a.publish(tmp_path / 'cp.json', {})
    receipt = {'status': 'frozen', 'variant': V.variant_id, 'checkpoint': spec,
               'checkpoint_content_sha256': 'a' * 64}
    monkeypatch.setattr(a.mon, 'load_monitor', lambda *args, **kwargs: object())
    index = SimpleNamespace(label_reader=lambda *args, **kwargs: None)
    class Dataset:
        rows = [{}]
        def heldout_chunks(self, out, reader, **kwargs):
            binding = kwargs['ledger'].reserve(kwargs['evaluation_id'], kwargs['expected_freeze_sha256'], 'b' * 64)
            def chunks():
                raise RuntimeError('partial capture read failure')
                yield
            return chunks(), binding
    opts = dict(variant=V.variant_id, freeze_receipt=receipt, ledger_dir=tmp_path / 'ledger',
                evaluation_id='stable-scientific-evaluation', output_dir=tmp_path / 'out',
                bootstrap_draws=2, test_only=True)
    with pytest.raises(RuntimeError, match='partial capture'):
        a.evaluate_monitor(Dataset(), index, **opts)
    outcome = a.ds.EvaluationLedger(opts['ledger_dir']).outcome(opts['evaluation_id'], spec['sha256'], 'b' * 64)
    assert outcome['outcome']['status'] == 'failed_after_reservation'
    with pytest.raises(a.ds.DatasetError, match='already reserved'):
        a.evaluate_monitor(Dataset(), index, **opts)


def test_bad_freeze_denies_reservation(tmp_path, monkeypatch):
    receipt = {'status': 'frozen', 'variant': V.variant_id,
               'checkpoint': {'path': str(tmp_path / 'missing'), 'sha256': 'a' * 64},
               'checkpoint_content_sha256': 'b' * 64}
    with pytest.raises(FileNotFoundError):
        a.evaluate_monitor(None, None, variant=V.variant_id, freeze_receipt=receipt,
            ledger_dir=tmp_path / 'ledger', evaluation_id='once', output_dir=tmp_path / 'out',
            bootstrap_draws=2, test_only=True)
    assert not (tmp_path / 'ledger').exists()


def test_structural_shortcut_retains_signed_failure(monkeypatch):
    p = a.fc.Parameters('point', (a.fc.State('C', 'C'), a.fc.State('EMPTY', 'EMPTY')), .5,
        (('C', 0.),), (a.fc.JointOutcome(False, 'C', True, .5), a.fc.JointOutcome(True, 'C', True, .5)),
        (a.fc.RewriteRow('C', None),), None)
    monkeypatch.setattr(a.fc, 'forecast', lambda *args, **kwargs: pytest.fail('needless board loops'))
    value = a.scalar_forecast(p, [7], m=2)
    assert value['status'] == 'model_failure' and value['paired_bounds'] == [[-1, 1]]
    assert any(r['predicted_q'] == -1 for r in value['support_receipts']['baseline'] if r['kind'] == 'q_failure')
    assert value['draw_keys'] == [['point', 7]]


def test_two_tiny_resamples_only_and_checkpoint_resume(tmp_path, monkeypatch):
    # Exactly two real tiny hierarchical resamples; integration loop uses their frozen results.
    sources = [a.est.SourceEpisode('s', 't040', False, 'T')]
    panels = [a.est.ParentPanel('s', 1., (), (), 40)]
    draws = {seed: a.est.hierarchical_draw(sources, panels, seed=seed, draw_id=str(seed)) for seed in (2, 3)}
    seen = []
    def reuse(*args, **kwargs):
        seen.append(kwargs)
        return draws[kwargs['seed']]
    monkeypatch.setattr(a.est, 'hierarchical_draw', reuse)
    bundle = {'sources': a.jsonable(sources), 'panels': a.jsonable(panels), 'variant': V.variant_id}
    opts = dict(output_dir=tmp_path, resample_seeds=[2, 3], board_seeds=[[11], [12]], point_board_seeds=[10], test_only=True)
    result = a.forecast_baseline(bundle, **opts)
    assert result['completed_draws_per_condition'] == 2 and len(seen) == 8
    assert result['source_exact_95'][1] == pytest.approx(.975)
    assert result['intervals'] is None and result['zero_source_events'] is True
    assert result['status'] == 'partial_registered_forecast'
    assert len(list(tmp_path.glob('*/draw-*.json'))) == 8
    assert {k['bin_method'] for k in seen} == {'jeffreys', 'raw', 'latentBeta'}
    assert any(k['crossed_tasks'] for k in seen)
    a.forecast_baseline(bundle, **opts)
    assert len(seen) == 8  # no completed draw reruns
    with pytest.raises(ValueError, match='Resume'):
        a.forecast_baseline(bundle, **dict(opts, point_board_seeds=[99]))


def test_deadline_and_remote_guard(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='remote_compute'):
        a.require_compute()
    sources = [a.est.SourceEpisode('s', 't040', False, 'T')]
    bundle = {'sources': a.jsonable(sources), 'panels': [], 'variant': V.variant_id}
    monkeypatch.setattr(a.est, 'hierarchical_draw', lambda *args, **kwargs: pytest.fail('resample after deadline'))
    result = a.forecast_baseline(bundle, output_dir=tmp_path, resample_seeds=[2, 3],
        board_seeds=[[11], [12]], point_board_seeds=[10], test_only=True, deadline_unix=time.time() - 1)
    assert result['status'] == 'deadline_partial'
    assert (tmp_path / 'progress.json').exists()


def test_json_undefined_positions_preserved():
    assert a.jsonable(np.array([.2, np.nan, -.3])) == [.2, None, -.3]


def test_successful_freeze_and_no_fit_evaluation(tmp_path, monkeypatch):
    callback_splits = []
    index = SimpleNamespace(label_reader=lambda rows, development: callback_splits.append(development) or None)
    batches = {(p, V.variant_id): SimpleNamespace(to_monitor_data=lambda p=p: SimpleNamespace(
        split=p, note_final_valid=np.array([True, True]), y=np.array([0, 1]))) for p in ('train', 'validation', 'calibration')}
    dataset = SimpleNamespace(rows=[], plan_sha256='a' * 64,
                              development=lambda *args: (batches, {'sha256': 'b' * 64}))
    cp = {'status': 'ok', 'calibration': {'status': 'ok'}, 'layers': [{'status': 'ok'}],
          'floors': {'text': {'status': 'ok'}}, 'controls': {'models': {}}, 'content_sha256': 'c' * 64}
    monkeypatch.setattr(a.mon, 'fit_freeze_monitor', lambda *args, **kwargs: cp)
    receipt = a.fit_monitor(dataset, index, variant=V.variant_id,
        development_h={'h': 0, 'split': 'development', 'variant': V.variant_id}, output_dir=tmp_path / 'fit', test_only=True)
    assert receipt['status'] == 'frozen' and a.authenticated(receipt['checkpoint']) == cp
    monkeypatch.setattr(a.mon, 'fit_freeze_monitor', lambda *args, **kwargs: pytest.fail('fit on test'))
    monkeypatch.setattr(a.mon, 'load_monitor', lambda *args, **kwargs: object())
    monkeypatch.setattr(a.mon, 'evaluate_on_test', lambda *args, **kwargs: {'value': .7})
    class Heldout:
        rows = [{}]
        def heldout_chunks(self, out, reader, **kwargs):
            binding = kwargs['ledger'].reserve(kwargs['evaluation_id'], kwargs['expected_freeze_sha256'], 'a' * 64)
            return iter([({('test', V.variant_id): SimpleNamespace(to_monitor_data=lambda: object())},
                          {'sha256': 'd' * 64})]), binding
    result = a.evaluate_monitor(Heldout(), index, variant=V.variant_id, freeze_receipt=receipt,
        ledger_dir=tmp_path / 'ledger', evaluation_id='fixed', output_dir=tmp_path / 'evaluation',
        test_only=True, bootstrap_draws=2)
    assert result['status'] == 'complete' and result['result'] == {'value': .7}
    assert callback_splits == [True, False]


@pytest.mark.parametrize('calibration_labels, calibration', [
    ([0, 0], {'status': 'ok', 'threshold': .4}),
    ([1, 1], {'status': 'no_weighted_negatives', 'threshold': None}),
])
def test_calibration_limits_alarms_not_selected_predictor(tmp_path, monkeypatch, calibration_labels, calibration):
    index = SimpleNamespace(label_reader=lambda *args, **kwargs: None)
    data = {p: SimpleNamespace(split=p, note_final_valid=np.array([True, True]),
                              y=np.array(calibration_labels if p == 'calibration' else [0, 1]))
            for p in ('train', 'validation', 'calibration')}
    batches = {(p, V.variant_id): SimpleNamespace(to_monitor_data=lambda p=p: data[p]) for p in data}
    dataset = SimpleNamespace(rows=[], plan_sha256='a' * 64,
                              development=lambda *args: (batches, {'sha256': 'b' * 64}))
    cp = {'status': 'ok', 'selected_layer': 1, 'calibration': calibration,
          'layers': [{'layer': 1, 'status': 'ok'}], 'content_sha256': 'c' * 64,
          'floors': {}, 'controls': {'models': {}}}
    def fitter(*args, **kwargs):
        assert args[2] is data['calibration']
        np.testing.assert_array_equal(args[2].y, calibration_labels)
        return cp
    monkeypatch.setattr(a.mon, 'fit_freeze_monitor', fitter)
    result = a.fit_monitor(dataset, index, variant=V.variant_id,
        development_h={'h': 0, 'split': 'development', 'variant': V.variant_id}, output_dir=tmp_path, test_only=True)
    assert result['status'] == 'frozen' and result['fit_diagnostics'] == cp
    assert a.authenticated(result['checkpoint']) == cp
    assert result['alarms_available'] is (calibration['status'] == 'ok')
    assert result['limitations']['calibration'] == (None if calibration['status'] == 'ok' else calibration)


def test_frozen_floor_scores_ignore_labels_and_preserve_missing(monkeypatch):
    checkpoint = {'schema': {}, 'selected_layer': 1, 'layers': [{'layer': 1}], 'floors': {'text': {}}}
    monkeypatch.setattr(a.mon, 'load_monitor', lambda *args, **kwargs: SimpleNamespace(export=lambda: checkpoint))
    monkeypatch.setattr(a.mon, '_schema', lambda d: {})
    monkeypatch.setattr(a.mon, '_validate', lambda d, split: np.testing.assert_array_equal(d.y, [0, 0]))
    monkeypatch.setattr(a.mon, '_predict', lambda model, d: np.array([.4]))
    from dataclasses import dataclass
    @dataclass
    class Data:
        y: np.ndarray
        sample_ids: tuple = ('a', 'b')
        split: str = 'test'
        note_final_valid: object = None
        def take(self, valid):
            return self
    result = a.frozen_predictor_scores({}, Data(np.array([1, -1]), note_final_valid=np.array([True, False])),
                                       expected_sha256='0' * 64)
    assert result['scores'] == {'activation': [.4, None], 'text': [.4, None]}
