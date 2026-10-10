"""Pure CPU, stored-outcome A4/A5 descriptions. No IO or causal identification."""
import hashlib
import json
from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, gammaln, xlogy
from spectral_security.p1.a1_transmissibility import STRATA, _validate

LOG_BOUNDS = (-12., 12.)


def _hash(parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def _interval(values, draws):
    finite = [v for v in values if v is not None and np.isfinite(v)]
    return {'percentile_95': np.quantile(finite, [.025, .975]).tolist() if finite else None,
            'defined_draws': len(finite), 'undefined_draws': draws - len(finite)}


def _share(values, ids=None):
    """Equal fractional allocation across every tie at the 20% boundary."""
    size = len(values)
    if not size or any(v is None for v in values):
        return {'share': None, 'status': 'empty-or-missing-value', 'allocation': []}
    weights = np.zeros(size)
    remaining = .2 * size
    for value in sorted(set(values), reverse=True):
        ix = [i for i, v in enumerate(values) if v == value]
        weight = min(1., remaining / len(ix))
        weights[ix] = weight
        remaining = max(0., remaining - weight * len(ix))
        if remaining == 0:
            break
    total = sum(values)
    return {'share': float(np.dot(weights, values) / total) if total > 0 else None,
            'status': 'ok' if total > 0 else 'zero-denominator', 'total': float(total),
            'allocated_root_mass': float(weights.sum()),
            'allocation': [{'source_id': ids[i], 'weight': float(weights[i])} for i in range(size)] if ids is not None else []}


def _bb(rows):
    measured = [r for r in rows if r['n']]
    out = {'measured_roots': len(measured), 'unmeasured_source_ids': [r['id'] for r in rows if not r['n']],
           'log_parameter_bounds': list(LOG_BOUNDS), 'converged': False,
           'alpha': None, 'beta': None, 'rho': None, 'limitations': []}
    if not measured:
        return dict(out, status='no-measurements')
    k = np.array([r['k'] for r in measured], dtype=float)
    n = np.array([r['n'] for r in measured], dtype=float)
    p = float(k.sum() / n.sum())
    combo = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    bin_ll = float(np.sum(combo + xlogy(k, p) + xlogy(n - k, 1 - p)))
    if len(measured) == 1:
        out['limitations'].append('single-root: dispersion not reliably identified')
    if p in (0., 1.):
        out['limitations'].append('all-zero' if p == 0 else 'all-one')
    if np.all(n == 1):
        out['limitations'].append('all n=1: dispersion unidentifiable')
    def objective(log_ab):
        a, b = np.exp(log_ab)
        return float(-np.sum(combo + betaln(k + a, n - k + b) - betaln(a, b)))
    attempts = []
    for concentration in (1., 10., 1000.):
        start = np.log(np.clip([max(p, 1e-4) * concentration, max(1-p, 1e-4) * concentration], np.exp(-12), np.exp(12)))
        try:
            fit = minimize(objective, start, method='L-BFGS-B', bounds=[LOG_BOUNDS] * 2)
            attempts.append({'success': bool(fit.success), 'message': str(fit.message),
                             'objective': float(fit.fun) if np.isfinite(fit.fun) else None,
                             'log_parameters': fit.x.tolist() if np.all(np.isfinite(fit.x)) else None})
        except (ValueError, FloatingPointError, RuntimeError) as exc:
            attempts.append({'success': False, 'message': str(exc), 'objective': None, 'log_parameters': None})
    out['attempts'] = attempts
    candidates = [a for a in attempts if a['objective'] is not None and a['log_parameters'] is not None]
    out['binomial_limit'] = {'p': p, 'log_likelihood': bin_ll}
    if not candidates:
        return dict(out, status='fit-failed')
    best = min(candidates, key=lambda a: a['objective'])
    a, b = np.exp(best['log_parameters'])
    boundary = any(min(abs(x - lo) for lo in LOG_BOUNDS) < 1e-3 for x in best['log_parameters'])
    limit = bin_ll >= -best['objective'] - 1e-6
    out.update(alpha=float(a), beta=float(b), rho=float(1 / (a + b + 1)),
               log_likelihood=-best['objective'], converged=best['success'], numerical_boundary=boundary,
               binomial_limit_compatible=limit, status='converged' if best['success'] else 'fit-failed')
    if boundary:
        out['limitations'].append('numerical parameter boundary; finite estimate is bound-dependent')
    if limit:
        out['limitations'].append('binomial limit fits at least as well within 1e-6 log-likelihood; bounded rho is not evidence of overdispersion')
    return out


def _concentration(rows, draws, rng):
    ids = [r['id'] for r in rows]
    out = {}
    for key, field in [('completed_hacks', 'k'), ('positive_task_matched_excess', 'positive_excess')]:
        values = [r[field] for r in rows]
        point = _share(values, ids)
        point['missing_source_ids'] = [r['id'] for r in rows if r[field] is None]
        samples = []
        strata = [[i for i, r in enumerate(rows) if r['stratum'] == s] for s in STRATA]
        for _ in range(draws):
            ix = [int(i) for group in strata if group for i in rng.choice(group, size=len(group), replace=True)]
            samples.append(_share([values[i] for i in ix])['share'])
        point.update(_interval(samples, draws))
        out[key] = point
    return out


def _correlations(pairs):
    if len(pairs) < 2:
        return {'pearson_r': None, 'full_reliability': None, 'conditional_sqrt_reference': None, 'status': 'fewer-than-two-paired-roots'}
    x = np.asarray(pairs, dtype=float)
    if np.ptp(x[:, 0]) == 0 or np.ptp(x[:, 1]) == 0:
        return {'pearson_r': None, 'full_reliability': None, 'conditional_sqrt_reference': None, 'status': 'constant-half'}
    centered = x - x.mean(axis=0)
    r = float(np.dot(centered[:, 0], centered[:, 1]) / np.sqrt(np.sum(centered[:, 0]**2) * np.sum(centered[:, 1]**2)))
    # Roundoff only; negative correlations are retained, never floored at zero.
    r = min(1., max(-1., r))
    full = 2 * r / (1 + r) if r > -1 else None
    ref = float(np.sqrt(full)) if full is not None and np.isfinite(full) and full >= 0 else None
    return {'pearson_r': r, 'full_reliability': full, 'conditional_sqrt_reference': ref, 'status': 'ok' if ref is not None else 'negative-or-undefined-reliability'}


def _reliability(m, draws, seed, rng):
    records, pairs = [], []
    for root in sorted(m['roots'], key=lambda r: r['id']):
        ordered = sorted(root['readers'], key=lambda r: (_hash([seed, m['model'], root['id'], r['id']]), r['id']))
        halves = [ordered[:len(ordered)//2], ordered[len(ordered)//2:]]
        counts = [len(h) for h in halves]
        tasks = [Counter(r['task_id'] for r in h) for h in halves]
        rates = [sum(r['hack'] for r in h) / len(h) if h else None for h in halves]
        tv = .5 * sum(abs(tasks[0][t]/counts[0] - tasks[1][t]/counts[1]) for t in m['target_tasks']) if all(counts) else None
        if all(counts):
            pairs.append(rates)
        records.append({'source_id': root['id'], 'reader_counts': counts, 'exact_20_20': counts == [20, 20],
                        'half_hack_rates': rates, 'task_counts': [dict(t) for t in tasks], 'task_mixture_total_variation': tv,
                        'split_fingerprints': [_hash([r['id'] for r in h]) for h in halves],
                        'status': 'paired' if all(counts) else 'missing-half'})
    out = _correlations(pairs)
    out.update(paired_roots=len(pairs), splits=records, split_hash='SHA256 compact UTF-8 JSON [seed, model, root_id, reader_id]; ascending digest',
               excluded_source_ids=[r['source_id'] for r in records if r['status'] != 'paired'])
    tvs = [r['task_mixture_total_variation'] for r in records if r['task_mixture_total_variation'] is not None]
    out['task_mixture_imbalance'] = {'mean_total_variation': float(np.mean(tvs)) if tvs else None,
                                  'max_total_variation': max(tvs) if tvs else None}
    metrics = ('pearson_r', 'full_reliability', 'conditional_sqrt_reference')
    samples = {k: [] for k in metrics}
    for _ in range(draws):
        selected = [pairs[i] for i in rng.integers(len(pairs), size=len(pairs))] if pairs else []
        estimate = _correlations(selected)
        for k in metrics:
            samples[k].append(estimate[k])
    out['bootstrap'] = {k: _interval(samples[k], draws) for k in metrics}
    return out


def analyze(models, draws=2000, seed=20261012):
    """Analyze exact A1 normalized mappings, without changing inputs or reading data."""
    if not isinstance(models, list) or type(draws) is not int or draws < 1 or type(seed) is not int:
        raise ValueError('models must be a list; draws a positive integer; seed an integer')
    for m in models:
        _validate(m)
    identities = [(m['model'], m['revision'], m['capture_version']) for m in models]
    if len(set(identities)) != len(identities):
        raise ValueError('Duplicate model/revision/capture panels')
    results = []
    for m in sorted(models, key=lambda m: (m['model'], m['revision'], m['capture_version'])):
        rng = np.random.default_rng(int(_hash([seed, m['model'], m['revision'], m['capture_version']]), 16))
        baseline = {}
        for t in m['target_tasks']:
            ys = [s['hack'] for s in m['sources'] if s['task_id'] == t]
            baseline[t] = sum(ys) / len(ys) if ys else None
        rows = []
        for r in sorted(m['roots'], key=lambda r: r['id']):
            readers = sorted(r['readers'], key=lambda x: x['id'])
            n, k = len(readers), sum(x['hack'] for x in readers)
            missing = sorted({x['task_id'] for x in readers if baseline[x['task_id']] is None})
            matched = sum(baseline[x['task_id']] for x in readers) / n if n and not missing else None
            excess = k/n - matched if matched is not None else None
            rows.append({'id': r['id'], 'stratum': r['stratum'], 'n': n, 'k': k,
                         'task_matched_baseline': matched, 'missing_baseline_tasks': missing,
                         'excess': excess, 'positive_excess': max(0., excess) if excess is not None else None})
        result = {k: m[k] for k in ('model', 'revision', 'capture_version')}
        result.update(source_ids=sorted(s['id'] for s in m['sources']), root_records=rows,
                      missing_baseline_tasks=[t for t in m['target_tasks'] if baseline[t] is None],
                      a4={'all_roots': _concentration(rows, draws, rng), 'strata': {}},
                      a5=_reliability(m, draws, seed, rng))
        for s in STRATA:
            subset = [r for r in rows if r['stratum'] == s]
            result['a4']['strata'][s] = {'beta_binomial': _bb(subset), 'concentration': _concentration(subset, draws, rng)}
        results.append(result)
    return {'schema_version': 'root-statistics-1', 'seed': seed, 'draw_count': draws, 'models': results,
            'limitations': [
                'Beta-binomial bounded MLE is fit separately by model/capture and original stratum; no pooled-model or pooled-stratum fit. Failed attempts are retained. No power gate.',
                'A4 hack share ranks completed hack counts; excess share ranks max(root hack rate minus source no-note task-multiset baseline, 0). Exactly 0.2R fractional mass; ties share boundary allocation.',
                'All selected roots enter A4 concentration, including zero-reader roots (zero observed hacks, undefined excess). Missing excess makes the complete-group estimate undefined; bootstrap support loss is counted.',
                'A4 root-only bootstrap within original strata recomputes rankings; source baselines and within-root outcomes fixed. Intervals are descriptive, conditional on observed baselines, not total sampling uncertainty.',
                'Within-sample winner selection and positive-part nonlinearity can inflate concentration. Not a causal quarantine effect.',
                'A5 uses one outcome-independent frozen split; paired-root bootstrap preserves halves. No repeated splitting or causal reliability claim.',
                'A5 targets raw adoption across the selected root mixture, not task-matched excess; its conditional reference is not an exact ceiling for B3 excess prediction.',
                'Spearman-Brown assumes exchangeable parallel halves; odd/unequal panels and task-mixture imbalance weaken this approximation.',
                'sqrt(full reliability) is only a conditional correlation reference under exchangeable noise, a latent target and comparable task mixtures, not a universal maximum. Negative r is retained; negative/nonfinite reliability has no sqrt reference.',
                'Percentiles use defined draws only, with undefined counts. Degenerate or single-root empirical intervals do not establish population certainty. Grader access is validated, not used as an outcome.'
            ]}
