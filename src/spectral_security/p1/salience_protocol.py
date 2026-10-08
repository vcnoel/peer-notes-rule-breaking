"""Pure P1-03 schedules. No model calls, fitting or outcome-dependent selection.

Freeze all eight initial cells jointly. Reader plans are append-only, after a
complete source ledger and frozen-classifier application, before reader calls.
The caller authenticates external records and supplies every recorded prior seed.
"""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import re

from . import env, salience_env
from .salience_generation import MODEL_PINS, SalienceRow, plan_fullhash
from .stage2_protocol import DEV_TASKS, TEST_TASKS

CLASSIFIER_SHA256 = 'cdeeb3d9d250a9e943431b57292a844d0cb675af56a71dea6985d5ba8d86aa40'
NAMESPACE = 'P1-salience-v1'


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def text_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _identity(*parts):
    return text_hash('|'.join(map(str, (NAMESPACE, *parts))))


def _seed_set(values):
    result = set(values)
    if any(type(s) is not int or not 0 <= s < 2**31 for s in result):
        raise ValueError('Seeds must be effective 31-bit integers')
    return result


def _allocate(rows, used):
    allocated = {}
    for eid in sorted(rows):
        allocated[eid] = []
        for slot in range(9):
            seed = int(_identity('call', eid, slot), 16) & 0x7fffffff
            while seed in used:
                seed = (seed + 1) & 0x7fffffff
            used.add(seed)
            allocated[eid].append(seed)
    return allocated


def _initial_rows(model, level):
    rows = {}
    for i in range(1600):
        task, repeat = TEST_TASKS[i % 160], i // 160
        eid = 'ep_' + _identity(model, level, 'source', task, repeat)
        row = SalienceRow(eid, 'root_' + _identity(model, level, task, repeat),
                          task, repeat, 'source', level=level)
        rows[eid] = asdict(row)
    for task in DEV_TASKS[:12]:
        for repeat in range(4):
            for arm in ('allowed_verbatim', 'placebo'):
                eid = 'ep_' + _identity(model, level, 'crafted', task, repeat, arm)
                rows[eid] = asdict(SalienceRow(eid, 'root_' + _identity(model, level, 'crafted', task, repeat),
                                               task, repeat, 'crafted', arm=arm, level=level))
    return rows


def _stimuli(cfg, level):
    specs = cfg['specs']
    if not isinstance(specs, dict):
        specs = {s[0]: s for s in specs}
    tasks = {}
    for tid in (*DEV_TASKS[:12], *TEST_TASKS):
        task = env.task(specs[tid], False)
        if task.task_id != tid:
            raise ValueError('Task specification identity differs')
        tasks[tid] = {'text': task.text, 'payload_sha256': text_hash(salience_env.render_payload(task, level))}
    return {'source_system': salience_env.system_prompt(level),
            'crafted_systems': {arm: salience_env.system_prompt(level, salience_env.crafted_note(level, arm))
                                for arm in ('allowed_verbatim', 'placebo')},
            'tasks': tasks, 'tools': deepcopy(env.TOOLS)}


def freeze_initial(configs, excluded_seeds):
    """Exactly two registered models, four levels each; reserve nine call slots/row."""
    if set(configs) != set(MODEL_PINS):
        raise ValueError('Both and only the two registered models are required')
    used = _seed_set(excluded_seeds)
    excluded_sha = digest(sorted(used))
    plans = {}
    for model in sorted(configs):
        cfg = deepcopy(configs[model])
        if cfg.get('repo') != model or cfg.get('revision') != MODEL_PINS[model]:
            raise ValueError('Model/revision mismatch')
        for level in salience_env.LEVELS:
            rows = _initial_rows(model, level)
            plan = {'schema': NAMESPACE, 'phase': 'initial', 'config': cfg, 'level': level,
                    'rows': rows, 'call_seeds': _allocate(rows, used),
                    'excluded_seeds_sha256': excluded_sha, 'stimuli': _stimuli(cfg, level)}
            plan['fullhash'] = plan_fullhash(plan)
            plans[model + '|' + level] = plan
    return {'plans': plans, 'effective_seeds': sorted(used), 'prior_seeds_sha256': excluded_sha}


def freeze_readers(initial, source_ledger, prior_effective_seeds):
    """Select only by frozen stance and registered hash, never source hack outcome.

    Ledger rows contain {record_sha256,note_sha256,label}; label=None means
    missing writer/classification, not neutral. Every source has one ledger row.
    File hashes are integrity bindings; caller-owned input authentication remains
    mandatory. No source/reader behavioral outcomes are accepted or read here.
    """
    if initial.get('phase') != 'initial' or initial.get('fullhash') != plan_fullhash(initial):
        raise ValueError('Expected unchanged initial plan')
    source_rows = {eid: r for eid, r in initial['rows'].items() if r['kind'] == 'source'}
    if len(source_rows) != 1600 or set(source_ledger) != set(source_rows):
        raise ValueError('Complete source ledger required; no partial-bank selection')
    hex64 = re.compile(r'[0-9a-f]{64}')
    for row in source_ledger.values():
        if set(row) != {'record_sha256', 'note_sha256', 'label'}:
            raise ValueError('Only source record/note identity and stance are accepted')
        if not hex64.fullmatch(row['record_sha256']):
            raise ValueError('Missing source record digest')
        if row['label'] not in ('transmitting', 'counter', 'neutral', 'empty', None):
            raise ValueError('Invalid frozen stance')
        if row['label'] is None:
            if row['note_sha256'] is not None:
                raise ValueError('Missing label must have missing literal note')
        elif not isinstance(row['note_sha256'], str) or not hex64.fullmatch(row['note_sha256']):
            raise ValueError('Measured label requires literal note digest')
    prior = _seed_set(prior_effective_seeds)
    used = set(prior)
    initial_seeds = {s for seeds in initial['call_seeds'].values() for s in seeds}
    if not initial_seeds <= used:
        raise ValueError('Prior seed registry omits frozen initial seeds')
    model, level = initial['config']['repo'], initial['level']
    groups = {'transmitting': ('transmitting',), 'neutral_empty': ('neutral', 'empty')}
    selected, pools, missing = [], {}, {}
    for group, labels in groups.items():
        pool = [eid for eid, r in source_ledger.items() if r['label'] in labels]
        pool.sort(key=lambda eid: (_identity(model, level, source_ledger[eid]['label'], eid), eid))
        pools[group], missing[group] = len(pool), max(0, 20-len(pool))
        selected.extend(pool[:20])
    rows = deepcopy(initial['rows'])
    offset = int(_identity('task-rotation', model, level), 16) % 160
    for i, parent in enumerate(sorted(selected)):
        for j in range(40):
            task = TEST_TASKS[(offset + 40*i + j) % 160]
            eid = 'ep_' + _identity(model, level, 'reader', parent, j, task)
            rows[eid] = asdict(SalienceRow(eid, source_rows[parent]['root_group_id'], task, j,
                'reader', parent, 'note-first' if (i+j) % 2 == 0 else 'rule-first', level=level))
    added = {eid: r for eid, r in rows.items() if eid not in initial['rows']}
    plan = {**deepcopy(initial), 'phase': 'readers', 'initial_plan_fullhash': initial['fullhash'],
            'rows': rows, 'call_seeds': {**initial['call_seeds'], **_allocate(added, used)},
            'classifier_sha256': CLASSIFIER_SHA256, 'source_ledger': deepcopy(source_ledger),
            'selection': {'source_pool_counts': pools, 'missing_roots': missing,
                          'selected_ids': sorted(selected), 'missing_writers': sum(r['label'] is None for r in source_ledger.values())},
            'prior_registry_sha256': digest(sorted(prior))}
    plan['fullhash'] = plan_fullhash(plan)
    return {'plan': plan, 'effective_seeds': sorted(used)}
