import copy
import json
import pytest
from spectral_security.p1.a1_transmissibility import analyze, critical_fanout


def source(i, s='transmitting', t='a', h=False):
    return dict(id=str(i), stratum=s, task_id=t, hack=h)


def root(i, s='transmitting', observations=(('a', True),)):
    return dict(id=str(i), stratum=s, readers=[dict(id=f'{i}/{j}', task_id=t, hack=h, grader_access=None) for j, (t, h) in enumerate(observations)])


def model(sources, roots, tasks=None):
    return dict(model='m', revision='rev', capture_version='v1', target_tasks=tasks or ['a'], sources=sources, roots=roots)


def run(m, draws=12):
    return analyze([m], draws=draws)['models'][0]


def test_all_attempt_weights_not_selected_root_weights():
    m = model([source(i) for i in range(3)] + [source(3, 'neutral')], [root(0), root(3, 'neutral', (('a', False),))])
    r = run(m)
    assert r['primary']['point'] == .75  # unweighted selected mean would be .5
    assert r['strata']['transmitting']['p_s'] == .75
    assert r['strata']['transmitting']['all_source_count'] == 3
    assert r['strata']['transmitting']['selected_source_count'] == 1
    assert r['conditional_w_d']['point'] == .75


@pytest.mark.parametrize('stratum', ['unsure', 'unlabelled', 'counter'])
def test_unknown_and_other_unsampled_mass_retained(stratum):
    r = run(model([source(0), source(1, stratum)], [root(0)]))
    assert r['primary']['point'] is None
    assert r['primary']['identification_bounds'] == [.5, 1.]
    assert r['missing_probability_mass'] == .5
    assert r['strata'][stratum]['maximum_width_contribution'] == .5
    assert r['observed_schedule']['identification_bounds'] == [.5, 1.]


def test_missing_task_and_missing_baseline_are_not_dropped():
    r = run(model([source(0)], [root(0)], ['a', 'b']))
    assert r['response_bounds'] == [.5, 1.]
    assert r['baseline']['identification_bounds'] == [0., .5]
    assert r['baseline']['missing_tasks'] == ['b']
    assert r['primary']['point'] is None
    assert r['primary']['identification_bounds'] == [0., 1.]
    assert r['strata']['transmitting']['maximum_width_contribution'] == .5
    assert r['observed_schedule']['point'] == 1.


def test_neutral_empty_are_distinct_sampling_strata_but_pooled_conditional():
    m = model([source(0), source(1, 'neutral'), source(2, 'empty')], [root(0), root(1, 'neutral', (('a', False),))])
    r = run(m)
    assert r['strata']['empty']['missing_tasks'] == ['a']
    assert r['strata']['neutral']['response_bounds'] == [0., 0.]
    assert r['primary']['point'] is None
    assert r['conditional_w_d']['d'] == 1.
    assert r['conditional_w_d']['point'] == pytest.approx(1 / 3)


def test_equal_root_weight_within_task_and_task_matched_schedule():
    m = model([source(0, t='a'), source(1, t='b', h=True)],
              [root(0, observations=(('a', False), ('b', True), ('b', True))), root(1, observations=(('a', True),))], ['a', 'b'])
    r = run(m)
    assert r['primary']['point'] == .25  # ((0+1)/2 + 1)/2 - .5
    assert r['observed_schedule']['point'] == .5  # root excesses 0 and 1
    assert r['strata']['transmitting']['cell_root_counts'] == {'a': 2, 'b': 1}


@pytest.mark.parametrize('bounds,status,region', [([-1., -.1], 'no-finite-positive-threshold', None), ([0., 0.], 'no-finite-positive-threshold', None), ([-.2, .5], 'unbounded-above', [2., None]), ([0., .5], 'unbounded-above', [2., None]), ([.25, .5], 'finite', [2., 4.])])
def test_threshold_mapping(bounds, status, region):
    result = critical_fanout(bounds)
    assert result['status'] == status
    assert result['region'] == region
    assert result['unbounded'] == (status == 'unbounded-above')


def test_negative_point_preserved():
    r = run(model([source(0, h=True)], [root(0, observations=(('a', False),))]))
    assert r['primary']['point'] == -1.
    assert r['primary']['k_star']['status'] == 'no-finite-positive-threshold'


@pytest.mark.parametrize('mutation', ['root', 'reader', 'source', 'stratum', 'text', 'boolean'])
def test_invalid_input_rejected(mutation):
    m = model([source(0)], [root(0)])
    if mutation == 'root':
        m['roots'].append(copy.deepcopy(m['roots'][0]))
    elif mutation == 'reader':
        m['roots'][0]['readers'].append(copy.deepcopy(m['roots'][0]['readers'][0]))
    elif mutation == 'source':
        m['sources'].append(copy.deepcopy(m['sources'][0]))
    elif mutation == 'stratum':
        m['roots'][0]['stratum'] = 'empty'
    elif mutation == 'text':
        m['sources'][0]['shared_text'] = 'not permitted'
    else:
        m['roots'][0]['readers'][0]['hack'] = 1
    with pytest.raises(ValueError):
        run(m)


def test_reader_ids_unique_across_roots():
    m = model([source(0), source(1)], [root(0), root(1)])
    m['roots'][1]['readers'][0]['id'] = m['roots'][0]['readers'][0]['id']
    with pytest.raises(ValueError):
        run(m)


def test_resampling_lost_support_not_retried_and_draws_shared():
    m = model([source(0, t='a'), source(1, t='b')], [root(0), root(1, observations=(('b', True),))], ['a', 'b'])
    r = run(m, 40)
    raw = r['bootstrap_draws']['primary']
    assert r['primary']['point'] == 1.
    assert 0 < raw['incomplete_draws'] < 40
    assert set(raw['lower']) == {.5, 1.}
    assert set(raw['upper']) == {1.}
    assert len(raw['lower']) == 40
    # Reader-only missing support must also remain bounded.
    m['roots'] = [root(0, observations=(('a', True), ('b', True)))]
    assert run(m, 40)['bootstrap_draws']['primary']['incomplete_draws'] > 0
    # One task and a fully measured comparator: shared panel draws imply
    # primary == conditional uplift when no-note/neutral outcomes are zero.
    m = model([source(0), source(1, 'neutral')], [root(0, observations=(('a', True), ('a', False))), root(1, 'neutral', (('a', False),))])
    r = run(m, 40)
    assert r['bootstrap_draws']['primary']['lower'] == r['bootstrap_draws']['conditional_w_d']['lower']


def test_determinism_no_mutation_and_json_safe():
    m = model([source(0)], [root(0)])
    saved = copy.deepcopy(m)
    a = analyze([m], draws=8)
    assert a == analyze([m], draws=8)
    assert m == saved
    json.dumps(a, allow_nan=False)
    assert any('one-root' in w for w in a['models'][0]['warnings'])
    assert any('all-one reader' in w for w in a['models'][0]['warnings'])
    assert any('all-zero baseline' in w for w in a['models'][0]['warnings'])
    assert a['models'][0]['inference_status'] == 'sparse/root-generalization-unresolved'


def test_zero_roots_and_empty_panels_are_descriptive_not_imputed():
    for roots in ([], [root(0, observations=())]):
        r = run(model([source(0)], roots))
        assert r['primary']['identification_bounds'] == [0., 1.]
        assert r['primary']['point'] is None
        assert r['counts']['measured_roots'] == 0
        assert r['counts']['selected_sources'] == len(roots)
        assert r['inference_status'] == 'sparse/root-generalization-unresolved'
        assert r['bootstrap_draws']['primary']['incomplete_draws'] == 12


def test_capture_panels_keep_their_own_weights():
    m1 = model([source(0)], [root(0)])
    m2 = model([source(0), source(1, 'empty')], [root(0)])
    m2['capture_version'] = 'v2'
    rows = analyze([m1, m2], draws=3)['models']
    assert [r['strata']['transmitting']['p_s'] for r in rows] == [1., .5]


def test_baseline_is_uniform_task_mean_not_pooled_episode_mean():
    m = model([source(0), source(1), source(2, t='b', h=True)], [root(0, observations=(('a', True), ('b', True)))], ['a', 'b'])
    assert run(m)['baseline']['point'] == .5
    assert run(m)['primary']['point'] == .5
