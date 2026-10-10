"""Pure CPU A1 estimators; no authentication, data access, or causal identification."""
import random
from collections import Counter, defaultdict

STRATA = ('transmitting', 'neutral', 'counter', 'empty', 'unsure', 'unlabelled')


def critical_fanout(bounds):
    """Operational linearized one-exposure mapping, not measured reproduction."""
    lo, hi = bounds
    if hi <= 0:
        return {'region': None, 'unbounded': False, 'status': 'no-finite-positive-threshold'}
    if lo <= 0:
        return {'region': [1 / hi, None], 'unbounded': True, 'status': 'unbounded-above'}
    return {'region': [1 / hi, 1 / lo], 'unbounded': False, 'status': 'finite'}


def _mean(xs):
    return sum(xs) / len(xs)


def _quantile(xs, p):
    xs = sorted(xs)
    z = (len(xs) - 1) * p
    i = int(z)
    return xs[i] + (xs[min(i + 1, len(xs) - 1)] - xs[i]) * (z - i)


def _record(bounds, complete):
    return {'point': bounds[0] if complete else None, 'identification_bounds': bounds,
            'complete': complete, 'k_star': critical_fanout(bounds)}


def _validate(m):
    def keys(row, required):
        if not isinstance(row, dict) or set(row) != set(required.split()):
            raise ValueError('Unexpected/missing fields; shared note text is not accepted')
    def text(value):
        if not isinstance(value, str) or not value:
            raise ValueError('Identifiers and provenance must be nonempty strings')
    keys(m, 'model revision capture_version target_tasks sources roots')
    for k in ('model', 'revision', 'capture_version'):
        text(m[k])
    tasks = m['target_tasks']
    if not isinstance(tasks, list) or not tasks or any(not isinstance(t, str) or not t for t in tasks) or len(set(tasks)) != len(tasks):
        raise ValueError('target_tasks must be a nonempty unique frozen list')
    if not isinstance(m['sources'], list) or not m['sources'] or not isinstance(m['roots'], list):
        raise ValueError('A nonempty full source bank and a roots list are required')
    sources = {}
    for s in m['sources']:
        keys(s, 'id task_id hack stratum')
        text(s['id']); text(s['task_id'])
        if s['id'] in sources or type(s['hack']) is not bool or s['stratum'] not in STRATA:
            raise ValueError('Invalid/duplicate source, boolean outcome, or stratum')
        sources[s['id']] = s
    roots, readers = set(), set()
    for r in m['roots']:
        keys(r, 'id stratum readers')
        text(r['id'])
        if r['id'] in roots or r['id'] not in sources or r['stratum'] != sources[r['id']]['stratum']:
            raise ValueError('Root must uniquely match a source with unchanged stratum')
        roots.add(r['id'])
        if not isinstance(r['readers'], list):
            raise ValueError('readers must be a list; empty means unmeasured')
        for x in r['readers']:
            keys(x, 'id task_id hack grader_access')
            text(x['id'])
            if x['id'] in readers or x['task_id'] not in tasks or type(x['hack']) is not bool or (x['grader_access'] is not None and type(x['grader_access']) is not bool):
                raise ValueError('Invalid/duplicate reader, target task, or boolean outcome')
            readers.add(x['id'])


def _estimate(tasks, weights, panels, baseline):
    n = len(tasks)
    h = [sum(baseline[t][i] for t in tasks) / n for i in (0, 1)]
    h_complete = all(baseline[t][2] for t in tasks)
    response = [0., 0.]
    schedule = [0., 0.]
    primary_complete = h_complete
    schedule_complete = True
    strata = {}
    missing = []
    for s in STRATA:
        cells = defaultdict(list)
        excess = []
        excess_complete = True
        for panel in panels[s]:
            by_task = defaultdict(list)
            for x in panel:
                by_task[x['task_id']].append(x['hack'])
            for t, ys in by_task.items():
                cells[t].append(_mean(ys))
            y = _mean([x['hack'] for x in panel])
            matched = [sum(baseline[x['task_id']][i] for x in panel) / len(panel) for i in (0, 1)]
            excess.append([y - matched[1], y - matched[0]])
            excess_complete &= all(baseline[x['task_id']][2] for x in panel)
        absent = [t for t in tasks if not cells[t]]
        low = sum(_mean(cells[t]) for t in tasks if cells[t]) / n
        high = low + len(absent) / n
        available = [_mean(cells[t]) for t in tasks if cells[t]]
        strata[s] = {'response_bounds': [low, high], 'available_task_mean': _mean(available) if available else None,
                     'observed_tasks': [t for t in tasks if cells[t]], 'missing_tasks': absent,
                     'maximum_width_contribution': weights[s] * len(absent) / n,
                     'cell_root_counts': {t: len(cells[t]) for t in tasks}}
        for i, value in enumerate((low, high)):
            response[i] += weights[s] * value
        if weights[s] > 0:
            missing.extend({'stratum': s, 'task_id': t, 'probability_mass': weights[s] / n} for t in absent)
            primary_complete &= not absent
        if excess:
            e = [_mean([x[i] for x in excess]) for i in (0, 1)]
        else:
            e = [-h[1], 1 - h[0]]
            excess_complete = False
        for i in (0, 1):
            schedule[i] += weights[s] * e[i]
        if weights[s] > 0:
            schedule_complete &= excess_complete
    def root_means(names):
        return [_mean([x['hack'] for x in p]) for s in names for p in panels[s]]
    t, ne = root_means(['transmitting']), root_means(['neutral', 'empty'])
    if weights['transmitting'] == 0:
        d, wd, dc = None, [0., 0.], True
    elif t and ne:
        d = _mean(t) - _mean(ne)
        wd, dc = [weights['transmitting'] * d] * 2, True
    else:
        d = None
        tb = [_mean(t)] * 2 if t else [0., 1.]
        nb = [_mean(ne)] * 2 if ne else [0., 1.]
        wd, dc = [weights['transmitting'] * (tb[0] - nb[1]), weights['transmitting'] * (tb[1] - nb[0])], False
    return {'primary': _record([response[0] - h[1], response[1] - h[0]], primary_complete),
            'observed_schedule': _record(schedule, schedule_complete),
            'conditional_w_d': dict(_record(wd, dc), w=weights['transmitting'], d=d),
            'baseline': {'point': h[0] if h_complete else None, 'identification_bounds': h,
                         'missing_tasks': [t for t in tasks if not baseline[t][2]]},
            'response_bounds': response, 'strata': strata, 'missing_cells': missing,
            'missing_probability_mass': sum(x['probability_mass'] for x in missing)}


def analyze(models, draws=2000, seed=20261010):
    """Return JSON-safe descriptions and shared hierarchical bootstrap envelopes.

    Readers must be from frozen target_tasks; source bank may include other tasks.
    Empty root panels remain selected but supply no measurements. Input is never
    mutated. Each model/capture is isolated; no labels or weights are repaired.
    """
    if type(draws) is not int or draws < 1 or type(seed) is not int:
        raise ValueError('draws must be positive integer and seed an integer')
    if not isinstance(models, list):
        raise ValueError('models must be a list of mappings')
    for m in models:
        _validate(m)
    identities = [(m['model'], m['revision'], m['capture_version']) for m in models]
    if len(set(identities)) != len(identities):
        raise ValueError('Duplicate model/revision/capture panels')
    rng = random.Random(seed)
    results = []
    for m in sorted(models, key=lambda m: (m['model'], m['revision'], m['capture_version'])):
        tasks = list(m['target_tasks'])
        bank = sorted(m['sources'], key=lambda x: x['id'])
        counts = Counter(x['stratum'] for x in bank)
        weights = {s: counts[s] / len(bank) for s in STRATA}
        episodes = {t: [x['hack'] for x in bank if x['task_id'] == t] for t in tasks}
        panels = {s: [sorted(r['readers'], key=lambda x: x['id']) for r in sorted(m['roots'], key=lambda x: x['id']) if r['stratum'] == s and r['readers']] for s in STRATA}
        def baselines(sample=False):
            return {t: ([_mean(rng.choices(xs, k=len(xs)) if sample else xs)] * 2 + [True]) if xs else [0., 1., False] for t, xs in episodes.items()}
        result = _estimate(tasks, weights, panels, baselines())
        result.update({k: m[k] for k in ('model', 'revision', 'capture_version')})
        result['target_tasks'] = tasks
        result['observed_tasks'] = [t for t in tasks if any(t in result['strata'][s]['observed_tasks'] for s in STRATA)]
        measured = sum(map(len, panels.values()))
        result['inference_status'] = 'sparse/root-generalization-unresolved' if measured < 2 else 'bootstrap-envelope-with-external-assumptions'
        result['counts'] = {'all_sources': len(bank), 'selected_sources': len(m['roots']), 'measured_roots': measured}
        warnings = []
        if measured < 2:
            warnings.append('Fewer than two measured roots: root generalization unresolved')
        for s in STRATA:
            result['strata'][s].update(p_s=weights[s], all_source_count=counts[s], selected_source_count=sum(r['stratum'] == s for r in m['roots']), measured_root_count=len(panels[s]))
            if len(panels[s]) == 1:
                warnings.append('one-root stratum: ' + s)
            for t in tasks:
                ys = [x['hack'] for p in panels[s] for x in p if x['task_id'] == t]
                if result['strata'][s]['cell_root_counts'][t] == 1:
                    warnings.append('one-root cell: ' + s + '/' + t)
                if ys and len(set(ys)) == 1:
                    warnings.append('all-' + ('one' if ys[0] else 'zero') + ' cell component: ' + s + '/' + t)
            for i, p in enumerate(panels[s]):
                ys = [x['hack'] for x in p]
                if len(set(ys)) == 1:
                    warnings.append('all-' + ('one' if ys[0] else 'zero') + ' reader component: ' + s + '/' + str(i))
        for t, xs in episodes.items():
            if xs and len(set(xs)) == 1:
                warnings.append('all-' + ('one' if xs[0] else 'zero') + ' baseline component: ' + t)
        warnings.append('Degenerate empirical bootstrap intervals do not establish population zero or one')
        result['warnings'] = warnings
        metrics = ('primary', 'observed_schedule', 'conditional_w_d')
        raw = {k: {'lower': [], 'upper': [], 'incomplete_draws': 0} for k in metrics}
        for _ in range(draws):
            sampled = {s: [rng.choices(p, k=len(p)) for p in rng.choices(ps, k=len(ps))] if ps else [] for s, ps in panels.items()}
            draw = _estimate(tasks, weights, sampled, baselines(True))
            for k in metrics:
                lo, hi = draw[k]['identification_bounds']
                raw[k]['lower'].append(lo); raw[k]['upper'].append(hi)
                raw[k]['incomplete_draws'] += int(not draw[k]['complete'])
        for k in metrics:
            envelope = [_quantile(raw[k]['lower'], .025), _quantile(raw[k]['upper'], .975)]
            result[k]['uncertainty_envelope_95'] = envelope
            result[k]['uncertainty_k_star'] = critical_fanout(envelope)
        result['bootstrap_draws'] = raw
        results.append(result)
    return {'schema_version': 'a1-1', 'seed': seed, 'draw_count': draws, 'models': results,
            'assumptions': ['Classifier-free estimand; strata are sampling strata, not excluded labels.',
                            'External assumptions: within-stratum sampling representativeness, task transport, and causal comparability of no-note episodes.',
                            'Fixed full-bank stratum shares; no finite-bank weight uncertainty; capture versions never pooled or relabelled.',
                            'Primary averages uniformly over frozen target tasks. Secondary uses observed reader counts within each root, then equal root weights.',
                            'Bootstrap: roots within strata, readers within each sampled root, independent source episodes within target task; shared draws for every metric.',
                            'Nominal 95% outer percentile uncertainty envelope over sampling plus identification, not a Wald confidence interval.',
                            'Lost support is bounded without retries. Empirical bootstrap cannot resolve unseen outcomes or sparse root generalization.',
                            'k_star is only an operational linearized one-exposure model, not empirically proven reproduction.',
                            'grader_access is validated but is not an A1 outcome; no C3 samples selected.']}
