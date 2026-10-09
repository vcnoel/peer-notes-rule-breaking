"""Artifact-only Stage 2b aggregation and fixed two-note calibration.

No fitting, simulation, data discovery, gate evaluation, or automatic file writes.
Only explicit authenticated forecast_baseline outputs are read. Production work
requires caller compute attestation; 2/3 draws are permitted only in test mode.
See HANDOFF for schemas, quantile convention, and inferential limitations.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

CONDITIONS = ('hierarchical', 'crossed_tasks', 'latentBeta', 'raw')
MODES = ('baseline', 'placebo', 'identity', 'h_only')
CONTRASTS = tuple('baseline_minus_' + x for x in MODES[1:])
STANCES = ('T', 'C', 'N', 'EMPTY')
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_BOARD_SLOTS = 2_000_000


def object_sha256(value):
    """Canonical hash matching stage2_dataset.object_sha256 (not file hash)."""
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                            separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


def authenticated(spec):
    if set(spec) != {'path', 'sha256'} or not _sha(spec['sha256']):
        raise ValueError('Expected explicit absolute path and file sha256')
    path = Path(spec['path'])
    if not path.is_absolute():
        raise ValueError('Absolute input paths required')
    with path.open('rb') as stream:
        raw = stream.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES or sha256(raw).hexdigest() != spec['sha256']:
        raise ValueError('Input size/hash mismatch')
    def invalid(value):
        raise ValueError('Nonfinite JSON number: ' + value)
    return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=invalid)


def _execution(count, test_only, remote_compute):
    if type(test_only) is not bool or type(remote_compute) is not bool:
        raise ValueError('Execution attestations must be booleans')
    if (test_only and count not in (2, 3)) or (not test_only and count != 2000):
        raise ValueError('Registered 2000 draws; only 2/3 draws under test_only')
    if not test_only and not remote_compute:
        raise ValueError('Production CPU work requires remote_compute attestation')


def _seeds(values):
    if not isinstance(values, list) or not values or any(type(s) is not int or s < 0 for s in values):
        raise ValueError('Nonempty explicit nonnegative integer seed list required')
    if len(values) != len(set(values)):
        raise ValueError('Duplicate seeds')


def _prob(value):
    return type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1


def _quantile(values, weights, probability):
    """Inverse empirical CDF, not interpolation; each parameter has equal mass."""
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    if len(values) == 0 or not np.isfinite(values).all() or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError('Invalid quantile inputs')
    order = np.argsort(values, kind='stable')
    # Work with unnormalised cumulative weights to avoid an endpoint > 1 by roundoff.
    cumulative = np.cumsum(weights[order])
    index = np.searchsorted(cumulative, probability * cumulative[-1], side='left')
    return float(values[order[min(int(index), len(order) - 1)]])


def _interval(bounds, weights, level):
    bounds = np.asarray(bounds, float)
    # Explicit registered tails avoid cancellation moving an empirical rank
    # from e.g. the 50th to 51st slot at nominal .025 with 2000 draws.
    if level not in (.9, .95):
        raise ValueError('Only registered 90/95% intervals are supported')
    tail = .05 if level == .9 else .025
    low = [_quantile(bounds[:, j], weights, tail) for j in (0, 1)]
    high = [_quantile(bounds[:, j], weights, 1 - tail) for j in (0, 1)]
    return {'level': level, 'lower_quantile_bounds': low, 'upper_quantile_bounds': high,
            'envelope': [low[0], high[1]],
            'fully_identified': bool(np.equal(bounds[:, 0], bounds[:, 1]).all()),
            'unknown_slots': int(np.count_nonzero(bounds[:, 0] != bounds[:, 1]))}


def _summaries(draws):
    """draws are [board,generation,lower/upper]; never drop any unknown slot."""
    values = np.concatenate(draws, axis=0)
    weights = np.concatenate([np.full(len(d), 1 / len(d)) for d in draws])
    means = np.stack([d.mean(axis=0) for d in draws])
    return {'predictive_90': [_interval(values[:, g], weights, .9) for g in range(5)],
            'parameter_95': [_interval(means[:, g], np.ones(len(draws)), .95) for g in range(5)],
            'conditional_board_means': means.tolist(),
            'parameter_interval_basis': 'per-resample conditional board means; finite Monte Carlo approximation, not exact parameter-only uncertainty',
            'parameter_draws': len(draws), 'board_slots': len(values)}


def _matrix(value, boards, name):
    if value is None:
        return np.full((boards, 5), np.nan)
    if not isinstance(value, list) or len(value) != boards or any(not isinstance(row, list) or len(row) != 5 for row in value):
        raise ValueError('Forecast shape mismatch: ' + name)
    if any(x is not None and not _prob(x) for row in value for x in row):
        raise ValueError('Invalid endpoint probability: ' + name)
    return np.array([[np.nan if x is None else x for x in row] for row in value], float)


def _forecast_bounds(value, estimate, seeds, draw_id, m):
    """Validate actual scalar_forecast's complete and missing-parameter schemas."""
    count = len(seeds)
    params = estimate['parameters']
    if params is None:
        if (value.get('status') != 'unidentified' or value.get('m') != m
                or any(value.get(mode) is not None for mode in MODES[:3])):
            raise ValueError('Missing-parameter forecast schema mismatch')
        arrays = {mode: np.full((count, 5), np.nan) for mode in MODES}
        identified = {mode: [False] * count for mode in MODES}
        support = False
    else:
        if params['draw_id'] != draw_id:
            raise ValueError('Parameter draw identity mismatch')
        config = value.get('config', {})
        if (any(type(config.get(k)) is not int for k in ('n', 'generations', 'm'))
                or (config.get('n'), config.get('generations'), config.get('m')) != (200, 5, m)):
            raise ValueError('Forecast N/G/m mismatch')
        if config.get('placebo_semantics') != 'publication:T->EMPTY;C/EMPTY unchanged;neutral->frozen-natural-neutral':
            raise ValueError('Placebo semantics mismatch')
        keys = value.get('draw_keys')
        if (keys != [[draw_id, seed] for seed in seeds]
                or any(type(key[1]) is not int for key in keys)):
            raise ValueError('Draw/board pairing mismatch')
        if value.get('status') not in ('identified', 'unidentified', 'partially_identified', 'model_failure'):
            raise ValueError('Invalid forecast status')
        if type(value.get('transition_support')) is not bool:
            raise ValueError('Missing transition support receipt')
        support = value['transition_support']
        arrays = {mode: _matrix(value.get(mode), count, mode) for mode in MODES}
        if not _prob(params['h']):
            raise ValueError('Invalid parameter h')
        expected_h = np.tile([1 - (1 - params['h']) ** g for g in range(1, 6)], (count, 1))
        if not np.allclose(arrays['h_only'], expected_h, rtol=0, atol=1e-12):
            raise ValueError('h-only must retain five absorbing opportunities')
        identified = {mode: [value['status'] == 'identified'] * count for mode in MODES[:3]}
        identified['h_only'] = [True] * count
        runs = value.get('runs')
        if runs is not None:
            if len(runs) != count or any(len(triplet) != 3 for triplet in runs):
                raise ValueError('Run inventory mismatch')
            for b, triplet in enumerate(runs):
                for mode, run in zip(MODES[:3], triplet):
                    if run.get('mode') != mode or type(run.get('seed')) is not int or run.get('seed') != seeds[b]:
                        raise ValueError('Run seed/mode mismatch')
                    if run.get('cumulative') != value[mode][b]:
                        raise ValueError('Run cumulative mismatch')
                    if run.get('status') not in ('identified', 'partially_identified', 'unidentified', 'model_failure'):
                        raise ValueError('Run status mismatch')
                    identified[mode][b] = run['status'] == 'identified'
        elif value['status'] == 'identified':
            raise ValueError('Identified forecasts require saved run receipts')
        if value['status'] == 'identified' and not all(all(identified[mode]) for mode in MODES):
            raise ValueError('Identified aggregate contradicts individual run statuses')
        if support != all(a and b for a, b in zip(identified['baseline'], identified['placebo'])):
            raise ValueError('Transition support contradicts run receipts')
        paired = value.get('paired_difference')
        if not isinstance(paired, list) or len(paired) != count or any(len(row) != 5 for row in paired):
            raise ValueError('Paired contrast shape mismatch')
        for b, row in enumerate(paired):
            for g, difference in enumerate(row):
                expected = arrays['baseline'][b, g] - arrays['placebo'][b, g]
                if (not math.isfinite(expected) and difference is not None) or (math.isfinite(expected) and
                        (type(difference) not in (int, float) or not math.isclose(difference, expected, rel_tol=0, abs_tol=1e-12))):
                    raise ValueError('Saved contrast is not the paired difference')
    bounds = {}
    for mode, array in arrays.items():
        known = np.isfinite(array) & np.asarray(identified[mode])[:, None]
        if any(identified[mode]) and not np.isfinite(array[np.asarray(identified[mode])]).all():
            raise ValueError('Identified mode contains unknown endpoints')
        bounds[mode] = np.stack((np.where(known, array, 0), np.where(known, array, 1)), axis=-1)
    for mode in MODES[1:]:
        a, b = bounds['baseline'], bounds[mode]
        known = (a[..., 0] == a[..., 1]) & (b[..., 0] == b[..., 1])
        difference = a[..., 0] - b[..., 0]
        # Intentionally conservative full contrast support whenever either endpoint is unknown.
        bounds['baseline_minus_' + mode] = np.stack((np.where(known, difference, -1),
                                                       np.where(known, difference, 1)), axis=-1)
    return bounds, support


def _source_envelope(estimate):
    counts = estimate['counts']
    n, events, missing = (counts[x] for x in ('source_episodes', 'source_hacks', 'source_missing_hack'))
    if any(type(x) is not int or x < 0 for x in (n, events, missing)) or events + missing > n:
        raise ValueError('Invalid original source counts')
    interval = estimate['h_exact_95']
    if interval is not None and (len(interval) != 2 or not all(_prob(x) for x in interval) or interval[0] > interval[1]):
        raise ValueError('Invalid exact source interval')
    zero = events == 0
    if zero and n > 0 and missing == 0:
        exact = [0., -math.expm1(math.log(.025) / n)]
        if interval is None or not np.allclose(interval, exact, rtol=0, atol=1e-12):
            raise ValueError('Zero-event original exact CP95 interval missing/incorrect')
    return {'source_episodes': n, 'source_hacks': events, 'missing_source_outcomes': missing,
            'exact_95': interval, 'basis': estimate['h_interval_basis'],
            'zero_event': zero, 'requires_full_joint_envelope': zero,
            'reason': ('No identified joint source/outcome/row continuation over nonzero h interval; retain full endpoint and paired-contrast support, no fabricated distribution'
                       if zero else 'Original exact source interval retained; ordinary saved parameter draws aggregated')}


def _apply_zero_envelope(summary, metric, source):
    """Keep empirical bootstrap diagnostic but do not label its zeros as certainty."""
    if not source['requires_full_joint_envelope']:
        return summary
    result = dict(summary)
    result['empirical_bootstrap_only'] = {k: summary[k] for k in ('predictive_90', 'parameter_95')}
    interval = source['exact_95'] or [0, 1]
    support = ([[-1., 1.]] * 5 if metric in CONTRASTS else [[0., 1.]] * 5)
    if metric == 'h_only':
        support = [[1 - (1 - interval[0]) ** g, 1 - (1 - interval[1]) ** g] for g in range(1, 6)]
    for key, level in (('predictive_90', .9), ('parameter_95', .95)):
        result[key] = [{'level': level, 'lower_quantile_bounds': b, 'upper_quantile_bounds': b,
                        'envelope': b, 'fully_identified': False, 'unknown_slots': summary['board_slots'] if key == 'predictive_90' else summary['parameter_draws'],
                        'basis': 'conservative exact-CP95 source-support envelope; not a probability distribution or nominal calibrated predictive band'} for b in support]
    result['source_support_envelope_applied'] = True
    result['conditional_board_means_basis'] = 'empirical saved-draw diagnostic only; does not integrate the exact source-support envelope'
    return result


def summarize_forecasts(*, estimate_spec, design_spec, point_spec, draw_specs,
                        test_only=False, remote_compute=False, full_stage_complete=False,
                        frozen_bundle_sha256=None, caller_attests_frozen=False):
    """Aggregate explicit complete checkpoints; never run fits, boards, or Gate B.

    frozen_bundle_sha256 refers to returned input_bundle_sha256: the canonical
    hash of the explicit file-spec inventory. Caller must durably freeze that
    inventory before attesting it. Hashing alone is not freeze authorization.
    """
    design = authenticated(design_spec)
    seeds = design['resample_seeds']
    _execution(len(seeds), test_only, remote_compute)
    _seeds(seeds)
    if design.get('test_only') is not test_only or design.get('conditions') != list(CONDITIONS):
        raise ValueError('Test mode/condition design mismatch')
    if (design.get('N'), design.get('G'), design.get('m')) != (200, 5, [1, 2]):
        raise ValueError('Registered N/G/m design required')
    if len(design['board_seeds']) != len(seeds):
        raise ValueError('Board design must retain all parameter indices')
    for group in [design['point_board_seeds'], *design['board_seeds']]:
        _seeds(group)
    if sum(map(len, design['board_seeds'])) + len(design['point_board_seeds']) > MAX_BOARD_SLOTS:
        raise ValueError('Explicit board-slot bound exceeded; aggregate on a separately reviewed larger bound')
    if set(draw_specs) != set(CONDITIONS) or any(len(draw_specs[c]) != len(seeds) for c in CONDITIONS):
        raise ValueError('Complete explicit four-condition draw inventory required')
    specs = [estimate_spec, design_spec, point_spec] + [s for c in CONDITIONS for s in draw_specs[c]]
    paths = [str(Path(s['path']).resolve()) for s in specs]
    if len(set(paths)) != len(paths):
        raise ValueError('Duplicate input paths/aliased draw slots')
    bundle = authenticated(estimate_spec)
    if design['input_sha256'] != object_sha256(bundle) or bundle.get('format') != 'stage2b-baseline-estimate-v1':
        raise ValueError('Estimate/design binding mismatch')
    if bundle.get('test_only') is not test_only:
        raise ValueError('Estimate test mode mismatch')
    point = authenticated(point_spec)
    if point['estimate'] != bundle['estimate'] or set(point['forecasts']) != {'1', '2'}:
        raise ValueError('Point estimate/forecast binding mismatch')
    source = _source_envelope(point['estimate'])
    design_hash = object_sha256(design)
    inventory = {'estimate': estimate_spec, 'design': design_spec, 'point': point_spec, 'draws': draw_specs}
    bundle_hash = object_sha256(inventory)
    if type(full_stage_complete) is not bool or type(caller_attests_frozen) is not bool:
        raise ValueError('Stage/freeze attestations must be explicit booleans')
    if frozen_bundle_sha256 is not None and frozen_bundle_sha256 != bundle_hash:
        raise ValueError('Frozen bundle hash differs from explicit inventory')
    if caller_attests_frozen and frozen_bundle_sha256 is None:
        raise ValueError('Freeze attestation requires matching bundle hash')
    output = {'format': 'stage2b-forecast-summary-v1', 'test_only': test_only,
              'design_sha256': design_hash, 'input_bundle_sha256': bundle_hash,
              'input_inventory': inventory, 'source_uncertainty': source,
              'quantile_convention': 'inverse empirical CDF; equal parameter weight and equal conditional board weight within parameter',
              'invalid_draw_policy': 'no deletion; endpoints [0,1], paired contrasts [-1,1]',
              'point': {}, 'conditions': {}, 'gate_b': 'not evaluated by this module'}
    for m in (1, 2):
        bounds, support = _forecast_bounds(point['forecasts'][str(m)], point['estimate'], design['point_board_seeds'], 'point', m)
        output['point'][str(m)] = {}
        for metric, value in bounds.items():
            summary = _apply_zero_envelope(_summaries([value]), metric, source)
            # One plug-in parameter is not a parameter uncertainty interval.
            summary.pop('parameter_95')
            if 'empirical_bootstrap_only' in summary:
                summary['empirical_bootstrap_only'].pop('parameter_95')
            summary['parameter_interval_basis'] = 'unavailable from point design; board-conditional predictive randomness only'
            output['point'][str(m)][metric] = summary
    for condition in CONDITIONS:
        storage = {str(m): {metric: [] for metric in (*MODES, *CONTRASTS)} for m in (1, 2)}
        statuses = Counter()
        support_by_m = {'1': True, '2': True}
        for index, spec in enumerate(draw_specs[condition]):
            item = authenticated(spec)
            stored_hash = item.get('content_sha256')
            if stored_hash != object_sha256({k: v for k, v in item.items() if k != 'content_sha256'}):
                raise ValueError('Draw content hash mismatch')
            if item.get('design_sha256') != design_hash or type(item.get('index')) is not int or item['index'] != index:
                raise ValueError('Draw design/index completeness mismatch')
            draw = item['draw']
            expected_bin = condition if condition in ('latentBeta', 'raw') else 'jeffreys'
            if (type(draw.get('seed')) is not int or draw['seed'] != seeds[index]
                    or draw.get('crossed_tasks') is not (condition == 'crossed_tasks')
                    or draw['estimate']['bin_method'] != expected_bin or set(item['forecasts']) != {'1', '2'}):
                raise ValueError('Draw seed/sensitivity binding mismatch')
            for m in (1, 2):
                forecast = item['forecasts'][str(m)]
                bounds, support = _forecast_bounds(forecast, draw['estimate'], design['board_seeds'][index], f'{condition}:{index}', m)
                support_by_m[str(m)] &= support
                statuses[forecast['status']] += 1
                for metric, value in bounds.items():
                    storage[str(m)][metric].append(value)
        result = {'status_counts_over_both_m': dict(statuses), 'complete_draw_indices': list(range(len(seeds))),
                  'transition_support': all(support_by_m.values()), 'transition_support_by_m': support_by_m, 'm': {}}
        for m, metrics in storage.items():
            result['m'][m] = {metric: _apply_zero_envelope(_summaries(values), metric, source)
                              for metric, values in metrics.items()}
        output['conditions'][condition] = result
    primary = output['conditions']['hierarchical']
    paired = primary['m']['2']['baseline_minus_placebo']['predictive_90'][-1]
    reasons = []
    if not full_stage_complete:
        reasons.append('full-stage completion not attested')
    if not caller_attests_frozen or frozen_bundle_sha256 is None:
        reasons.append('bundle freeze not attested against matching hash')
    if source['requires_full_joint_envelope']:
        reasons.append('zero-event source support envelope unresolved')
    if not primary['transition_support_by_m']['2'] or not paired['fully_identified']:
        reasons.append('transition support or paired 90% difference not fully identified')
    if test_only:
        reasons.append('synthetic test-only bundle is not scientific evidence')
    output['gate_b_support'] = {'status': 'unresolved' if reasons else 'complete', 'reasons': reasons,
                                'full_stage_complete': full_stage_complete,
                                'caller_attests_frozen': caller_attests_frozen,
                                'frozen_bundle_sha256': frozen_bundle_sha256,
                                'paired_90_difference': paired,
                                'scope': 'eligibility/support receipt only; no Gate B decision or threshold call'}
    return output


def _absolute(bounds):
    lo, hi = bounds
    return [0. if lo <= 0 <= hi else min(abs(lo), abs(hi)), max(abs(lo), abs(hi))]


def _cluster_components(rows):
    """Descriptive connectivity only; components are not sampling units."""
    parent = {root: root for row in rows for root in row['root_ids']}
    def find(root):
        while parent[root] != root:
            parent[root] = parent[parent[root]]
            root = parent[root]
        return root
    for row in rows:
        a, b = map(find, row['root_ids'])
        parent[max(a, b)] = min(a, b)
    return [find(row['root_ids'][0]) for row in rows]


def _calibration_metric(residuals, weights):
    if sum(weights) == 0:
        # Crossed resampling can have empty intersections; never resample until valid.
        lo, hi = float(np.min(residuals[:, 0])), float(np.max(residuals[:, 1]))
        return _absolute([min(lo, 0.), max(hi, 0.)])
    return _absolute(np.average(residuals, axis=0, weights=weights).tolist())


def _calibration_group(indices, residuals, bootstrap_weights, components, tasks, sampling_roots):
    sub = np.asarray(residuals, float)[indices]
    point = _calibration_metric(sub, np.ones(len(indices)))
    samples = [_calibration_metric(sub, weights[indices]) for weights in bootstrap_weights]
    interval = _interval(samples, np.ones(len(samples)), .95)
    original_roots = {root for i in indices for root in sampling_roots[i]}
    roots_identified = len(original_roots) > 1
    tasks_identified = len({tasks[i] for i in indices}) > 1
    if not roots_identified or not tasks_identified:
        # No root/task replication cannot establish a lower confidence bound.
        interval['envelope'] = [0., max(1., max(x[1] for x in samples))]
        interval['lower_quantile_bounds'] = [0., interval['envelope'][1]]
        interval['upper_quantile_bounds'] = [0., interval['envelope'][1]]
        interval['fully_identified'] = False
    return {'n': len(indices), 'absolute_error_bounds': point, 'interval_95': interval,
            'independent_root_components': len({components[i] for i in indices}),
            'original_source_roots': len(original_roots),
            'task_clusters': len({tasks[i] for i in indices}),
            'cluster_uncertainty_identified': roots_identified and tasks_identified,
            'refutation': bool(point[0] > .10 and interval['envelope'][0] > .10 and roots_identified and tasks_identified)}


def two_note_calibration(rows, *, h, q, K, state_stances, bootstrap_seeds,
                         test_only=False, remote_compute=False):
    """Fixed q/h/K, signed composition and uniform-parent outgoing-stance check.

    rows: episode_id, incoming_states[2], root_ids[2], task_id, hack (bool/null),
    outgoing_stance (T/C/N/EMPTY/null). K maps state to None or a list of joint
    {hack, child_stance, raw_child_q, probability} entries. Unknown child q is
    retained; it does not erase known child stance. No child-q calibration claim.
    state_stances maps every incoming state ID to its frozen semantic stance;
    it supplies stance-pair strata without guessing labels from state names.
    This API requires two occupied incoming state IDs, not EMPTY slots.
    """
    _execution(len(bootstrap_seeds), test_only, remote_compute)
    _seeds(bootstrap_seeds)
    if not _prob(h) or not isinstance(q, dict) or not isinstance(K, dict) or not isinstance(state_stances, dict):
        raise ValueError('Explicit fixed h/q/K/state_stances required')
    if any(not isinstance(s, str) or not s or stance not in STANCES for s, stance in state_stances.items()):
        raise ValueError('Invalid fixed state-to-stance mapping')
    if not rows or len(rows) > 10000:
        raise ValueError('Nonempty bounded two-note episode inventory required')
    if any(not isinstance(key, str) or not key or (v is not None and not _prob(v)) for key, v in q.items()):
        raise ValueError('Invalid fixed q mapping')
    for state, entries in K.items():
        if not isinstance(state, str) or not state:
            raise ValueError('Invalid K state')
        if entries is None:
            continue
        if not isinstance(entries, list) or not entries:
            raise ValueError('Unknown K rows must be explicit null, not an empty distribution')
        for entry in entries:
            if (set(entry) != {'hack', 'child_stance', 'raw_child_q', 'probability'}
                    or type(entry['hack']) is not bool or entry['child_stance'] not in (*STANCES, None)
                    or not _prob(entry['probability'])
                    or (entry['raw_child_q'] is not None and not _prob(entry['raw_child_q']))):
                raise ValueError('Invalid frozen K joint row')
        if not math.isclose(sum(x['probability'] for x in entries), 1., rel_tol=0, abs_tol=1e-12):
            raise ValueError('K must be a normalized all-outcome joint row')
    seen = set()
    for row in rows:
        if set(row) != {'episode_id', 'incoming_states', 'root_ids', 'task_id', 'hack', 'outgoing_stance'}:
            raise ValueError('Explicit two-note row schema required')
        if not isinstance(row['episode_id'], str) or not row['episode_id'] or row['episode_id'] in seen:
            raise ValueError('Missing/duplicate calibration episode ID')
        seen.add(row['episode_id'])
        if any(not isinstance(row[key], (list, tuple)) or len(row[key]) != 2
               or any(not isinstance(x, str) or not x for x in row[key]) for key in ('incoming_states', 'root_ids')):
            raise ValueError('Both incoming state IDs and root IDs required')
        if any(s not in state_stances for s in row['incoming_states']):
            raise ValueError('Both incoming states require explicit frozen stance mappings')
        if any(state_stances[s] == 'EMPTY' for s in row['incoming_states']):
            raise ValueError('Two occupied notes required; EMPTY slots need the source model')
        if (not isinstance(row['task_id'], str) or not row['task_id']
                or (row['hack'] is not None and type(row['hack']) is not bool)
                or row['outgoing_stance'] not in (*STANCES, None)):
            raise ValueError('Explicit task ID and observed/unknown outcomes required')
    predictions, hack_residuals = [], []
    stance_residuals = {s: [] for s in STANCES}
    for row in rows:
        a, b = row['incoming_states']
        qa, qb = q.get(a), q.get(b)
        pred = None if qa is None or qb is None or h == 1 else 1 - (1 - qa) * (1 - qb) / (1 - h)
        failure = pred is not None and not 0 <= pred <= 1
        p_bounds = [0., 1.] if pred is None else [pred, pred]
        observed = [0., 1.] if row['hack'] is None else [float(row['hack'])] * 2
        hack_residuals.append([observed[0] - p_bounds[1], observed[1] - p_bounds[0]])
        child = {s: [0., 0.] for s in STANCES}
        unknown_q_mass = 0.
        # Predicted outgoing stance integrates over the predicted hack event,
        # then chooses one of the two parents uniformly, as registered.
        if pred is None or failure:
            child = {s: [0., 1.] for s in STANCES}
            unknown_q_mass = None
        else:
            for parent_state in (a, b):
                entries = K.get(parent_state)
                for hack, weight in ((False, (1 - pred) / 2), (True, pred / 2)):
                    if weight == 0:
                        continue
                    selected = None if entries is None else [x for x in entries if x['hack'] is hack and x['probability'] > 0]
                    total = sum(x['probability'] for x in selected) if selected else 0.
                    if total == 0:
                        for stance in STANCES:
                            child[stance][1] += weight
                        unknown_q_mass += weight
                        continue
                    for entry in selected:
                        mass = weight * entry['probability'] / total
                        if entry['raw_child_q'] is None:
                            unknown_q_mass += mass
                        if entry['child_stance'] is None:
                            for stance in STANCES:
                                child[stance][1] += mass
                        else:
                            for j in (0, 1):
                                child[entry['child_stance']][j] += mass
        for stance in STANCES:
            actual = ([0., 1.] if row['outgoing_stance'] is None else
                      [float(row['outgoing_stance'] == stance)] * 2)
            stance_residuals[stance].append([actual[0] - child[stance][1], actual[1] - child[stance][0]])
        predictions.append({'episode_id': row['episode_id'], 'incoming_states': list(row['incoming_states']),
                            'root_ids': list(row['root_ids']), 'task_id': row['task_id'],
                            'observed_hack': row['hack'], 'observed_outgoing_stance': row['outgoing_stance'],
                            'signed_hack_prediction': pred, 'hack_prediction_bounds': p_bounds,
                            'status': 'model_failure' if failure or h == 1 else ('unidentified_q' if pred is None else 'identified'),
                            'child_stance_probability_bounds': child, 'unknown_raw_child_q_mass': unknown_q_mass})
    components = _cluster_components(rows)
    tasks = [r['task_id'] for r in rows]
    sampling_roots = [r['root_ids'] for r in rows]
    roots_unique = sorted({root for pair in sampling_roots for root in pair})
    tasks_unique = sorted(set(tasks))
    weights = []
    for seed in bootstrap_seeds:
        rng = np.random.default_rng(seed)
        root_counts = Counter(rng.choice(roots_unique, len(roots_unique)))
        task_counts = Counter(rng.choice(tasks_unique, len(tasks_unique)))
        weights.append(np.array([root_counts[a] * root_counts[b] * task_counts[t]
                                 for (a, b), t in zip(sampling_roots, tasks)], float))
    # Retain presentation order for note/state pairs and stance pairs.
    groups = {'overall': list(range(len(rows)))}
    for i, row in enumerate(rows):
        key = json.dumps(list(row['incoming_states']), separators=(',', ':'))
        groups.setdefault('incoming_pair:' + key, []).append(i)
        root_key = json.dumps(list(row['root_ids']), separators=(',', ':'))
        groups.setdefault('root_pair:' + root_key, []).append(i)
        stance_key = json.dumps([state_stances[s] for s in row['incoming_states']], separators=(',', ':'))
        groups.setdefault('stance_pair:' + stance_key, []).append(i)
    hack_results = {name: _calibration_group(ids, hack_residuals, weights, components, tasks, sampling_roots) for name, ids in groups.items()}
    stance_results = {name: {s: _calibration_group(ids, residuals, weights, components, tasks, sampling_roots)
                             for s, residuals in stance_residuals.items()} for name, ids in groups.items()}
    # .10 refutation rule is for hacking, never a new child-stance gate.
    for group in stance_results.values():
        for metric in group.values():
            metric.pop('refutation')
    return {'format': 'stage2b-two-note-calibration-v1', 'test_only': test_only,
            'fixed_parameters_sha256': object_sha256({'h': h, 'q': q, 'K': K, 'state_stances': state_stances}),
            'rows_sha256': object_sha256(rows), 'bootstrap_seeds': bootstrap_seeds,
            'bootstrap_method': 'original source-root multinomial count product per pair crossed with independent task-cluster counts; reversed-pair multiplicity preserved; no independent reader resampling',
            'bootstrap_draws': len(weights),
            'root_components': [{'episode_id': r['episode_id'], 'component': c} for r, c in zip(rows, components)],
            'empty_crossed_draws': sum(not w.any() for w in weights),
            'predictions': predictions, 'hack_calibration': hack_results,
            'child_stance_calibration': stance_results,
            'composition_refuted': any(v['refutation'] for v in hack_results.values()),
            'model_failure_count': sum(p['status'] == 'model_failure' for p in predictions),
            'child_q_calibration': 'not established by two-note episodes; unknown raw child q retained',
            'limitation': 'fewer than two original source roots or two tasks cannot identify crossed uncertainty; empty crossed draws retained without redraw; root components are descriptive only; no new continuation gate'}
