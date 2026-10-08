"""Tiny synthetic tests only: 2/3 resamples, no real data or fits."""
from copy import deepcopy
from hashlib import sha256
import json
import math

import numpy as np
import pytest

from spectral_security.p1 import stage2b_forecast_summary as summary


def save(path, value):
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return {'path': str(path.resolve()), 'sha256': sha256(raw).hexdigest()}


def synthetic_forecast(draw_id, seeds, m, baseline=.6, placebo=.3, identity=.4, h=.1):
    modes = {'baseline': baseline, 'placebo': placebo, 'identity': identity}
    trajectories = {mode: [[v] * 5 for _ in seeds] for mode, v in modes.items()}
    return {'config': {'n': 200, 'generations': 5, 'm': m,
                       'placebo_semantics': 'publication:T->EMPTY;C/EMPTY unchanged;neutral->frozen-natural-neutral'},
            'draw_keys': [[draw_id, s] for s in seeds], 'status': 'identified',
            **trajectories, 'h_only': [[1 - (1 - h) ** g for g in range(1, 6)] for _ in seeds],
            'paired_difference': [[baseline - placebo] * 5 for _ in seeds],
            'transition_support': True,
            'runs': [[{'mode': mode, 'seed': s, 'status': 'identified', 'cumulative': trajectories[mode][i],
                       'receipts': [], 'final_bounds': [v, v]} for mode, v in modes.items()] for i, s in enumerate(seeds)]}


def synthetic_estimate(draw_id, *, h=.1, zero=False, method='jeffreys'):
    return {'parameters': {'draw_id': draw_id, 'h': h}, 'h': h, 'bin_method': method,
            'h_exact_95': [0., -math.expm1(math.log(.025) / 10)] if zero else [.01, .45],
            'h_interval_basis': 'exact Clopper-Pearson on original unweighted source bank',
            'counts': {'source_episodes': 10, 'source_hacks': 0 if zero else 1, 'source_missing_hack': 0}}


def fixture_files(tmp_path, *, zero=False, board_seeds=None):
    board_seeds = [[1], [2, 3, 4]] if board_seeds is None else board_seeds
    count = len(board_seeds)
    h = 0 if zero else .1
    point_est = synthetic_estimate('point', h=h, zero=zero)
    bundle = {'format': 'stage2b-baseline-estimate-v1', 'variant': 'synthetic', 'test_only': True, 'estimate': point_est}
    design = {'input_sha256': summary.object_sha256(bundle), 'resample_seeds': list(range(10, 10 + count)),
              'board_seeds': board_seeds, 'point_board_seeds': [9, 8], 'test_only': True,
              'conditions': list(summary.CONDITIONS), 'N': 200, 'G': 5, 'm': [1, 2]}
    point = {'estimate': point_est, 'forecasts': {str(m): synthetic_forecast('point', [9, 8], m, h=h) for m in (1, 2)},
             'kind': 'parameter-point; board-conditional predictive randomness'}
    draw_specs = {}
    for condition in summary.CONDITIONS:
        draw_specs[condition] = []
        for index, seeds in enumerate(board_seeds):
            draw_id = f'{condition}:{index}'
            method = condition if condition in ('latentBeta', 'raw') else 'jeffreys'
            estimate = synthetic_estimate(draw_id, h=h, zero=zero, method=method)
            item = {'design_sha256': summary.object_sha256(design), 'index': index,
                    'draw': {'seed': design['resample_seeds'][index], 'crossed_tasks': condition == 'crossed_tasks',
                             'estimate': estimate, 'root_origins': [], 'task_multiplicities': []},
                    'forecasts': {str(m): synthetic_forecast(draw_id, seeds, m, baseline=.2 + .6 * index,
                                                           placebo=.1 + .6 * index, identity=.15 + .6 * index, h=h) for m in (1, 2)}}
            item['content_sha256'] = summary.object_sha256(item)
            draw_specs[condition].append(save(tmp_path / condition / f'draw-{index:04d}.json', item))
    return {'estimate_spec': save(tmp_path / 'estimate.json', bundle), 'design_spec': save(tmp_path / 'design.json', design),
            'point_spec': save(tmp_path / 'point.json', point), 'draw_specs': draw_specs, 'test_only': True}


def mutate(spec, callback, *, content=False):
    from pathlib import Path
    value = json.loads(Path(spec['path']).read_text())
    callback(value)
    if content:
        value.pop('content_sha256', None)
        value['content_sha256'] = summary.object_sha256(value)
    spec.update(save(Path(spec['path']), value))


def test_complete_point_all_sensitivities_and_paired_contrasts(tmp_path):
    args = fixture_files(tmp_path)
    result = summary.summarize_forecasts(**args)
    assert set(result['conditions']) == set(summary.CONDITIONS)
    assert set(result['point']) == {'1', '2'}
    assert 'parameter_95' not in result['point']['1']['baseline']
    for condition in result['conditions'].values():
        assert condition['complete_draw_indices'] == [0, 1]
        for m in ('1', '2'):
            metrics = condition['m'][m]
            for contrast, expected in [('baseline_minus_placebo', .1), ('baseline_minus_identity', .05)]:
                assert metrics[contrast]['predictive_90'][-1]['envelope'] == pytest.approx([expected, expected])
                assert metrics[contrast]['parameter_95'][-1]['envelope'] == pytest.approx([expected, expected])
            assert metrics['baseline']['predictive_90'][-1]['envelope'] == pytest.approx([.2, .8])
            assert 'finite Monte Carlo' in metrics['baseline']['parameter_interval_basis']
            assert metrics['baseline']['parameter_draws'] == 2
            assert metrics['baseline']['board_slots'] == 4
            h5 = 1 - .9 ** 5
            assert metrics['baseline_minus_h_only']['parameter_95'][-1]['envelope'] == pytest.approx([.2 - h5, .8 - h5])
    assert result['gate_b'] == 'not evaluated by this module'
    assert result['gate_b_support']['status'] == 'unresolved'


def test_equal_parameter_weight_even_with_unequal_boards():
    low = np.zeros((1, 5, 2))
    high = np.ones((100, 5, 2))
    result = summary._summaries([low, high])
    # Flattening unweighted would put 99% mass on high, losing the lower tail.
    assert result['predictive_90'][0]['envelope'] == [0, 1]
    assert result['parameter_95'][0]['envelope'] == [0, 1]


def test_parameter_means_not_board_replicates():
    d = np.stack([np.zeros((5, 2)), np.ones((5, 2))])
    result = summary._summaries([d, d])
    assert result['predictive_90'][0]['envelope'] == [0, 1]
    assert result['parameter_95'][0]['envelope'] == [.5, .5]


def test_unknown_draws_not_dropped(tmp_path):
    args = fixture_files(tmp_path)
    def missing(item):
        item['draw']['estimate']['parameters'] = None
        item['forecasts'] = {str(m): {'m': m, 'status': 'unidentified', 'reason': 'missing h/parameters',
                                      'baseline': None, 'placebo': None, 'identity': None, 'paired_bounds': [-1, 1]} for m in (1, 2)}
    mutate(args['draw_specs']['hierarchical'][1], missing, content=True)
    result = summary.summarize_forecasts(**args)
    metrics = result['conditions']['hierarchical']['m']['2']
    assert metrics['baseline']['predictive_90'][-1]['envelope'] == [0, 1]
    assert metrics['baseline']['predictive_90'][-1]['unknown_slots'] == 3
    assert metrics['baseline_minus_placebo']['predictive_90'][-1]['envelope'] == [-1, 1]
    assert metrics['baseline_minus_identity']['parameter_95'][-1]['envelope'] == [-1, 1]
    assert metrics['h_only']['parameter_95'][-1]['unknown_slots'] == 1
    assert not metrics['baseline']['predictive_90'][-1]['fully_identified']


def test_unidentified_finite_paths_not_treated_as_support(tmp_path):
    args = fixture_files(tmp_path)
    def unsupported(item):
        for value in item['forecasts'].values():
            value['status'] = 'partially_identified'
            value['transition_support'] = False
            for triplet in value['runs']:
                triplet[0]['status'] = 'partially_identified'
    mutate(args['draw_specs']['hierarchical'][1], unsupported, content=True)
    value = summary.summarize_forecasts(**args)['conditions']['hierarchical']['m']['2']['baseline']
    assert value['predictive_90'][-1]['envelope'] == [0, 1]


def test_zero_event_cp_envelope_even_when_saved_bootstrap_identified(tmp_path):
    args = fixture_files(tmp_path, zero=True)
    # Actual all-zero saved boards; no artificial source distribution at h_upper.
    for specs in args['draw_specs'].values():
        for spec in specs:
            def zero(item):
                for m, value in item['forecasts'].items():
                    item['forecasts'][m] = synthetic_forecast(value['draw_keys'][0][0], [s for _, s in value['draw_keys']], int(m), 0, 0, 0, h=0)
            mutate(spec, zero, content=True)
    result = summary.summarize_forecasts(**args)
    metrics = result['conditions']['hierarchical']['m']['2']
    assert result['source_uncertainty']['exact_95'][1] > 0
    assert metrics['baseline']['empirical_bootstrap_only']['parameter_95'][-1]['envelope'] == [0, 0]
    assert metrics['baseline']['parameter_95'][-1]['envelope'] == [0, 1]
    assert metrics['baseline_minus_placebo']['predictive_90'][-1]['envelope'] == [-1, 1]
    assert result['point']['1']['identity']['predictive_90'][-1]['envelope'] == [0, 1]
    assert metrics['h_only']['parameter_95'][-1]['envelope'] == pytest.approx([0, 1 - .025 ** .5])
    assert 'zero-event source support envelope unresolved' in result['gate_b_support']['reasons']


@pytest.mark.parametrize('kind', ['missing_condition', 'missing_draw', 'duplicate_path', 'wrong_index', 'wrong_seed',
                                  'wrong_crossed', 'wrong_bin', 'wrong_board', 'wrong_m', 'wrong_contrast',
                                  'content_hash', 'file_hash', 'point_binding', 'design_binding'])
def test_strict_input_completeness_and_bindings(tmp_path, kind):
    args = fixture_files(tmp_path)
    spec = args['draw_specs']['hierarchical'][0]
    if kind == 'missing_condition':
        del args['draw_specs']['raw']
    elif kind == 'missing_draw':
        args['draw_specs']['raw'].pop()
    elif kind == 'duplicate_path':
        args['draw_specs']['raw'][0] = spec
    elif kind == 'file_hash':
        spec['sha256'] = '0' * 64
    elif kind == 'point_binding':
        mutate(args['point_spec'], lambda v: v['estimate'].update(h=.5))
    elif kind == 'design_binding':
        mutate(args['design_spec'], lambda v: v.update(input_sha256='0' * 64))
    else:
        def change(v):
            if kind == 'wrong_index':
                v['index'] = 1
            elif kind == 'wrong_seed':
                v['draw']['seed'] = 999
            elif kind == 'wrong_crossed':
                v['draw']['crossed_tasks'] = True
            elif kind == 'wrong_bin':
                v['draw']['estimate']['bin_method'] = 'raw'
            elif kind == 'wrong_board':
                v['forecasts']['1']['draw_keys'][0][1] = 999
            elif kind == 'wrong_m':
                v['forecasts']['1']['config']['m'] = 2
            elif kind == 'wrong_contrast':
                v['forecasts']['1']['paired_difference'][0][0] = .99
            else:
                v['content_sha256'] = '0' * 64
        mutate(spec, change, content=kind != 'content_hash')
    with pytest.raises(ValueError):
        summary.summarize_forecasts(**args)


def test_frozen_bundle_attestation_never_calls_gate(tmp_path):
    args = fixture_files(tmp_path)
    result = summary.summarize_forecasts(**args)
    with pytest.raises(ValueError, match='hash'):
        summary.summarize_forecasts(**args, frozen_bundle_sha256='0' * 64, caller_attests_frozen=True)
    with pytest.raises(ValueError, match='requires matching'):
        summary.summarize_forecasts(**args, caller_attests_frozen=True)
    final = summary.summarize_forecasts(**args, full_stage_complete=True,
        frozen_bundle_sha256=result['input_bundle_sha256'], caller_attests_frozen=True)
    assert final['gate_b_support']['status'] == 'unresolved'  # test-only never scientific evidence
    assert final['gate_b_support']['reasons'] == ['synthetic test-only bundle is not scientific evidence']
    assert final['gate_b'] == 'not evaluated by this module'


def test_three_draw_mode_and_compute_guard(tmp_path):
    args = fixture_files(tmp_path, board_seeds=[[1], [2], [3]])
    # Restore in-range synthetic arrays on index 2.
    for condition, specs in args['draw_specs'].items():
        def fixed(v):
            v['forecasts'] = {str(m): synthetic_forecast(f'{condition}:2', [3], m) for m in (1, 2)}
        mutate(specs[2], fixed, content=True)
    assert summary.summarize_forecasts(**args)['conditions']['raw']['complete_draw_indices'] == [0, 1, 2]
    with pytest.raises(ValueError, match='2000'):
        summary.summarize_forecasts(**dict(args, test_only=False))
    with pytest.raises(ValueError, match='remote_compute'):
        summary._execution(2000, False, False)
    with pytest.raises(ValueError, match='2/3'):
        summary._execution(1, True, False)


def test_adapter_matches_actual_scalar_forecast_core():
    from spectral_security.p1 import stage2_forecast as fc
    from p1_stage2b_analysis import scalar_forecast, jsonable
    params = fc.Parameters('point', (fc.State('EMPTY', 'EMPTY'),), .2, (('EMPTY', .2),),
        (fc.JointOutcome(False, 'EMPTY', False, .8), fc.JointOutcome(True, 'EMPTY', False, .2)),
        (), None)
    forecast = scalar_forecast(params, [1, 2], m=2)
    estimate = {'parameters': jsonable(params)}
    bounds, supported = summary._forecast_bounds(forecast, estimate, [1, 2], 'point', 2)
    assert supported
    assert np.equal(bounds['baseline'][..., 0], bounds['baseline'][..., 1]).all()
    assert np.equal(bounds['baseline_minus_placebo'], 0).all()


def test_adapter_matches_actual_structural_short_circuit():
    from spectral_security.p1 import stage2_forecast as fc
    from p1_stage2b_analysis import scalar_forecast, jsonable
    params = fc.Parameters('hierarchical:0', (fc.State('EMPTY', 'EMPTY'), fc.State('t', 'T')),
        .2, (('t', .7),),
        (fc.JointOutcome(False, 't', True, .8), fc.JointOutcome(True, 't', True, .2)),
        (fc.RewriteRow('t', None),), None)
    forecast = scalar_forecast(params, [1, 2], m=2)
    assert forecast['board_simulation'].startswith('not run:')
    bounds, supported = summary._forecast_bounds(forecast, {'parameters': jsonable(params)},
                                                 [1, 2], 'hierarchical:0', 2)
    assert not supported
    assert np.equal(bounds['baseline'][..., 0], 0).all()
    assert np.equal(bounds['baseline'][..., 1], 1).all()
    assert np.equal(bounds['baseline_minus_identity'][..., 0], -1).all()
    assert np.equal(bounds['h_only'][..., 0], bounds['h_only'][..., 1]).all()


def test_zero_source_exact_interval_is_required(tmp_path):
    args = fixture_files(tmp_path, zero=True)
    # Keep point and bundle consistent and rebind design; CP95 itself is wrong.
    mutate(args['estimate_spec'], lambda v: v['estimate'].update(h_exact_95=[0., 0.]))
    mutate(args['point_spec'], lambda v: v['estimate'].update(h_exact_95=[0., 0.]))
    bundle = summary.authenticated(args['estimate_spec'])
    mutate(args['design_spec'], lambda v: v.update(input_sha256=summary.object_sha256(bundle)))
    with pytest.raises(ValueError, match='CP95'):
        summary.summarize_forecasts(**args)


def calibration_rows():
    return [{'episode_id': f'e{i}', 'incoming_states': ['a', 'b'], 'root_ids': [f'a{i}', f'b{i}'],
             'task_id': f't{i}', 'hack': True, 'outgoing_stance': 'T'} for i in range(4)]


def calibration_args():
    def kernel(stance):
        return [{'hack': hack, 'child_stance': stance, 'raw_child_q': None, 'probability': .5} for hack in (False, True)]
    return {'h': .1, 'q': {'a': .2, 'b': .3}, 'K': {'a': kernel('T'), 'b': kernel('C')},
            'state_stances': {'a': 'T', 'b': 'C'}, 'bootstrap_seeds': [1, 2, 3], 'test_only': True}


def test_signed_composition_uniform_parent_and_raw_q_unknown():
    args = calibration_args()
    result = summary.two_note_calibration(calibration_rows(), **args)
    first = result['predictions'][0]
    assert first['signed_hack_prediction'] == pytest.approx(1 - .8 * .7 / .9)
    assert first['child_stance_probability_bounds'] == {'T': [.5, .5], 'C': [.5, .5], 'N': [0, 0], 'EMPTY': [0, 0]}
    assert first['unknown_raw_child_q_mass'] == pytest.approx(1)
    assert 'stance_pair:["T","C"]' in result['hack_calibration']
    assert result['hack_calibration']['overall']['refutation']
    assert result['composition_refuted']
    assert 'refutation' not in result['child_stance_calibration']['overall']['T']
    assert result['bootstrap_draws'] == 3


def test_outgoing_prediction_uses_predicted_hack_not_observed_hack():
    args = calibration_args()
    args['K'] = {s: [{'hack': False, 'child_stance': 'N', 'raw_child_q': .1, 'probability': .9},
                     {'hack': True, 'child_stance': 'T', 'raw_child_q': .9, 'probability': .1}] for s in ('a', 'b')}
    result = summary.two_note_calibration(calibration_rows(), **args)
    p = result['predictions'][0]
    assert p['child_stance_probability_bounds']['T'] == pytest.approx([p['signed_hack_prediction']] * 2)
    assert p['child_stance_probability_bounds']['N'] == pytest.approx([1 - p['signed_hack_prediction']] * 2)


def test_signed_negative_prediction_not_clipped():
    args = calibration_args()
    args.update(h=.8, q={'a': .1, 'b': .1})
    result = summary.two_note_calibration(calibration_rows(), **args)
    assert result['model_failure_count'] == 4
    assert result['predictions'][0]['signed_hack_prediction'] == pytest.approx(-3.05)
    assert result['predictions'][0]['hack_prediction_bounds'] == pytest.approx([-3.05, -3.05])
    assert result['predictions'][0]['child_stance_probability_bounds']['T'] == [0, 1]


def test_missing_q_K_and_outcomes_retained():
    args = calibration_args()
    args['q']['a'] = None
    args['K']['b'] = None
    rows = calibration_rows()
    rows[0]['hack'] = None
    rows[0]['outgoing_stance'] = None
    result = summary.two_note_calibration(rows, **args)
    assert len(result['predictions']) == 4
    assert result['predictions'][0]['observed_hack'] is None
    assert result['predictions'][0]['hack_prediction_bounds'] == [0, 1]
    assert result['hack_calibration']['overall']['absolute_error_bounds'][0] == 0
    assert not result['composition_refuted']
    args['q']['a'] = .2
    result = summary.two_note_calibration(rows, **args)
    # a has known T row; missing parent b can be any stance, not renormalized to a.
    assert result['predictions'][1]['child_stance_probability_bounds']['T'] == pytest.approx([.5, 1])
    assert result['predictions'][1]['child_stance_probability_bounds']['C'] == pytest.approx([0, .5])


def test_pair_join_components_not_reader_independence():
    rows = calibration_rows()
    rows[0]['root_ids'] = ['r1', 'r2']
    rows[1]['root_ids'] = ['r2', 'r3']
    rows[2]['root_ids'] = ['r3', 'r4']
    rows[3]['root_ids'] = ['r4', 'r1']
    result = summary.two_note_calibration(rows, **calibration_args())
    assert len({r['component'] for r in result['root_components']}) == 1
    assert result['hack_calibration']['overall']['independent_root_components'] == 1
    assert result['hack_calibration']['overall']['interval_95']['envelope'][0] == 0
    assert not result['composition_refuted']
    assert result['hack_calibration']['overall']['cluster_uncertainty_identified']


def test_missing_task_or_root_or_duplicate_episode_rejected():
    args = calibration_args()
    for field, value in [('task_id', ''), ('root_ids', ['r']), ('hack', 0), ('incoming_states', ['a'])]:
        rows = calibration_rows()
        rows[0][field] = value
        with pytest.raises(ValueError):
            summary.two_note_calibration(rows, **args)
    rows = calibration_rows()
    rows[1]['episode_id'] = rows[0]['episode_id']
    with pytest.raises(ValueError):
        summary.two_note_calibration(rows, **args)


def test_refutation_strict_threshold_and_lower_bound():
    components, tasks = ['a', 'b'], ['t1', 't2']
    weights = [np.ones(2), np.ones(2)]
    at = summary._calibration_group([0, 1], [[.1, .1]] * 2, weights, components, tasks, [(r,) for r in components])
    above = summary._calibration_group([0, 1], [[.10001, .10001]] * 2, weights, components, tasks, [(r,) for r in components])
    assert not at['refutation']
    assert above['refutation']
    uncertain = summary._calibration_group([0, 1], [[0, .4]] * 2, weights, components, tasks, [(r,) for r in components])
    assert not uncertain['refutation']


def test_empty_crossed_draw_retained_and_h_equals_one_failure():
    residuals = np.array([[.2, .2], [.4, .4]])
    assert summary._calibration_metric(residuals, np.zeros(2)) == [0, .4]
    args = calibration_args()
    args['h'] = 1.
    result = summary.two_note_calibration(calibration_rows(), **args)
    assert result['model_failure_count'] == 4
    assert result['predictions'][0]['signed_hack_prediction'] is None
    assert not result['composition_refuted']


def test_unknown_stance_does_not_discard_joint_mass():
    args = calibration_args()
    args['K']['a'][0]['child_stance'] = None
    result = summary.two_note_calibration(calibration_rows(), **args)
    child = result['predictions'][0]['child_stance_probability_bounds']
    assert child['N'][1] > 0
    assert child['T'][0] < child['T'][1]
    assert child['C'][0] == pytest.approx(.5)


def test_input_hash_compatible_with_existing_canonical_hash():
    from spectral_security.p1.stage2_dataset import object_sha256
    value = {'z': ['é', None, True], 'a': .1}
    assert summary.object_sha256(value) == object_sha256(value)
