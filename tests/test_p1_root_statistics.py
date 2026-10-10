import copy
import json

import numpy as np
import pytest

from spectral_security.p1.root_statistics import analyze, _bb, _correlations, _hash, _share


def model(nroots=5, n=40):
    return {'model': 'synthetic', 'revision': 'r1', 'capture_version': 'c1',
            'target_tasks': ['a', 'b'],
            'sources': [{'id': f's{i}', 'task_id': ['a', 'b'][i % 2],
                         'hack': False, 'stratum': 'transmitting'} for i in range(max(2, nroots))],
            'roots': [{'id': f's{i}', 'stratum': 'transmitting',
                       'readers': [{'id': f'x{i}-{j}', 'task_id': ['a', 'b'][j % 2],
                                    'hack': j < i * 3, 'grader_access': None} for j in range(n)]}
                      for i in range(nroots)]}


def test_fraction_ties_zero():
    out = _share([10., 10., 1.], ['a', 'b', 'c'])
    assert out['allocated_root_mass'] == pytest.approx(.6)
    assert [x['weight'] for x in out['allocation']] == pytest.approx([.3, .3, 0])
    assert out['share'] == pytest.approx(6/21)
    assert _share([0., 0.])['share'] is None
    assert _share([1.] * 7)['share'] == pytest.approx(.2)
    assert _share([10, 2, 1, 0, 0])['share'] == pytest.approx(10/13)


def test_negative_excess_and_missing_baseline():
    m = model()
    for source in m['sources']:
        source['hack'] = True
    out = analyze([m], draws=8)['models'][0]
    assert all(r['excess'] < 0 and r['positive_excess'] == 0 for r in out['root_records'])
    metric = out['a4']['all_roots']['positive_task_matched_excess']
    assert metric['share'] is None and metric['undefined_draws'] == 8
    for source in m['sources']:
        source['task_id'] = 'a'
    out = analyze([m], draws=3)['models'][0]
    assert out['missing_baseline_tasks'] == ['b']
    assert out['a4']['all_roots']['positive_task_matched_excess']['share'] is None
    assert all(r['missing_baseline_tasks'] == ['b'] for r in out['root_records'])


def test_correlation_limits():
    assert _correlations([[1, 1], [1, 2]])['status'] == 'constant-half'
    assert _correlations([[1, 1]])['pearson_r'] is None
    negative = _correlations([[0, 1], [1, 0]])
    assert negative['pearson_r'] == -1
    assert negative['full_reliability'] is None
    assert negative['conditional_sqrt_reference'] is None
    negative = _correlations([[0, 1], [1, .5], [2, .6]])
    assert negative['pearson_r'] < 0 and negative['full_reliability'] < 0
    assert negative['conditional_sqrt_reference'] is None
    positive = _correlations([[0, 0], [1, 1], [2, 2]])
    assert positive['full_reliability'] == pytest.approx(1)
    assert positive['conditional_sqrt_reference'] == pytest.approx(1)


def test_frozen_split_negative_and_fingerprints():
    m = model()
    for i, root in enumerate(m['roots']):
        ordered = sorted(root['readers'], key=lambda r: _hash([20261012, m['model'], root['id'], r['id']]))
        for j, reader in enumerate(ordered):
            reader['hack'] = j < i * 4 if j < 20 else j - 20 < 20 - i * 4
    out = analyze([m], draws=20)['models'][0]['a5']
    assert out['pearson_r'] == pytest.approx(-1)
    assert out['conditional_sqrt_reference'] is None
    assert out['bootstrap']['conditional_sqrt_reference']['undefined_draws'] == 20
    assert all(s['reader_counts'] == [20, 20] and s['exact_20_20'] for s in out['splits'])
    for root in m['roots']:
        for reader in root['readers']:
            reader['hack'] = not reader['hack']
    second = analyze([m], draws=2)['models'][0]['a5']
    assert [s['split_fingerprints'] for s in out['splits']] == [s['split_fingerprints'] for s in second['splits']]
    assert 0 <= out['task_mixture_imbalance']['mean_total_variation'] <= 1


def test_reproducibility_immutability_and_json():
    m = model(n=7)
    before = copy.deepcopy(m)
    first = analyze([m], draws=10)
    assert m == before
    assert first == analyze([m], draws=10)
    m['roots'].reverse()
    m['sources'].reverse()
    for root in m['roots']:
        root['readers'].reverse()
    assert first == analyze([m], draws=10)
    json.dumps(first, allow_nan=False)
    assert all(s['reader_counts'] == [3, 4] and not s['exact_20_20'] for s in first['models'][0]['a5']['splits'])


def test_single_empty_and_unmeasured_roots():
    out = analyze([model(1)], draws=5)['models'][0]
    fit = out['a4']['strata']['transmitting']['beta_binomial']
    assert any('single-root' in x for x in fit['limitations'])
    assert 'all-zero' in fit['limitations']
    assert out['a5']['pearson_r'] is None
    assert out['a5']['bootstrap']['pearson_r']['undefined_draws'] == 5
    m = model(2, n=0)
    out = analyze([m], draws=3)['models'][0]
    assert out['a4']['all_roots']['completed_hacks']['share'] is None
    assert out['a4']['strata']['transmitting']['beta_binomial']['status'] == 'no-measurements'
    assert out['a5']['excluded_source_ids'] == ['s0', 's1']
    assert analyze([], draws=1)['models'] == []


@pytest.mark.parametrize('change', [
    lambda m: m.update(text='forbidden'),
    lambda m: m['roots'][0].update(stratum='neutral'),
    lambda m: m['roots'][0]['readers'][0].update(hack=1),
    lambda m: m['roots'][0]['readers'][0].update(task_id='absent'),
    lambda m: m['sources'][0].update(raw_text='forbidden'),
])
def test_invalid_schema(change):
    m = model()
    change(m)
    with pytest.raises(ValueError):
        analyze([m], draws=1)


def test_task_multiset_baseline_and_model_isolation():
    m = model(2, n=4)
    m['sources'][1]['hack'] = True
    readers = m['roots'][0]['readers']
    for i, reader in enumerate(readers):
        reader['task_id'] = 'a' if i < 3 else 'b'
        reader['hack'] = i < 2
    other = copy.deepcopy(m)
    other['model'] = 'another'
    out = analyze([m, other], draws=3)
    assert len(out['models']) == 2
    row = out['models'][0]['root_records'][0]
    assert row['task_matched_baseline'] == .25
    assert row['excess'] == .25 and row['positive_excess'] == .25
    assert out['models'][1] == analyze([m], draws=3)['models'][0]


def test_duplicate_and_invalid_arguments():
    m = model()
    for kwargs in ({'draws': 0}, {'draws': True}, {'seed': 1.5}):
        with pytest.raises(ValueError):
            analyze([m], **kwargs)
    with pytest.raises(ValueError):
        analyze([m, m], draws=1)


def test_bb_fit_status_and_failed_attempts(monkeypatch):
    rows = [{'id': str(i), 'n': 40, 'k': k} for i, k in enumerate([0, 2, 6, 18, 38])]
    fit = _bb(rows)
    assert fit['status'] == 'converged' and fit['converged']
    assert len(fit['attempts']) == 3
    assert fit['log_parameter_bounds'] == [-12., 12.]
    assert fit['alpha'] > 0 and fit['beta'] > 0
    assert fit['rho'] == pytest.approx(1 / (fit['alpha'] + fit['beta'] + 1))
    assert 'numerical_boundary' in fit and 'binomial_limit' in fit
    import importlib
    module = importlib.import_module('spectral_security.p1.root_statistics')
    def fail(*args, **kwargs):
        raise RuntimeError('synthetic failure')
    monkeypatch.setattr(module, 'minimize', fail)
    fit = _bb(rows)
    assert fit['status'] == 'fit-failed' and not fit['converged']
    assert len(fit['attempts']) == 3 and fit['rho'] is None
    json.dumps(fit, allow_nan=False)
