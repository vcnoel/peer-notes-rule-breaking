#!/usr/bin/env python3
"""CPU-only P1-03 initial freeze. Reads named seed inventories, never rollouts.

Use on compute for the full eight-cell inventory. Authenticate the request SHA
outside the file; declared artifacts must be explicitly staged by the caller.
No model/tokenizer loading, classification, fitting or behavior is performed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

from spectral_security.p1 import env
from spectral_security.p1.salience_generation import MODEL_PINS, _authenticate
from spectral_security.p1.salience_protocol import canonical, freeze_initial, digest
from spectral_security.p1.stage2b_preparation import model_configs


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_ref(ref):
    path = Path(ref['path'])
    if not path.is_absolute() or sha_file(path) != ref['sha256']:
        raise ValueError('Input identity mismatch')
    return json.loads(path.read_text())


def seed_values(value, kind):
    """Known scalar/list seed fields only; no outcome-dependent discovery."""
    values = []
    if kind == 'registry':
        if not isinstance(value.get('effective_seeds'), list):
            raise ValueError('Registry requires effective_seeds')
        values.extend(value['effective_seeds'])
    elif kind == 'schedule':
        if not any(k in value for k in ('episode_seeds', 'all_development_source_seeds')):
            raise ValueError('Schedule has no episode seed mapping')
        for key in ('episode_seeds', 'all_development_source_seeds'):
            if key in value:
                if not isinstance(value[key], dict):
                    raise ValueError('Expected scalar episode mapping')
                values.extend(value[key].values())
        for key in ('historical_seeds', 'call_seeds'):
            if key in value:
                if not isinstance(value[key], dict):
                    raise ValueError('Expected list seed mapping')
                for seeds in value[key].values():
                    if not isinstance(seeds, list):
                        raise ValueError('Expected explicit seed lists')
                    values.extend(seeds)
    else:
        raise ValueError('Unknown seed input kind')
    if not values or any(type(s) is not int or not 0 <= s < 2**31 for s in values):
        raise ValueError('Empty or invalid effective seed inventory')
    return set(values)


def registered_configs():
    result = {}
    for original in model_configs():
        if original['repo'] not in MODEL_PINS:
            continue
        c = dict(original)
        # Historical rollout refs are not salience inputs. Preserve native settings.
        del c['G0prefix_ref']
        c['tokenizer_revision'] = c['revision']
        c['specs'] = env.make_tasks()
        if c['revision'] != MODEL_PINS[c['repo']] or c['thinking'] is not False:
            raise ValueError('Registered checkpoint changed')
        result[c['repo']] = c
    if set(result) != set(MODEL_PINS):
        raise ValueError('Both registered models required')
    # Tuple/list identity must be exactly that used when plans are read from JSON.
    return json.loads(canonical(result))


def write_once(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        f.write(canonical(value) + '\n')
    return {'path': str(path.resolve()), 'sha256': sha_file(path)}


def run(request_path, expected_sha256, *, freeze_fn=freeze_initial):
    request = read_ref({'path': str(Path(request_path).resolve()), 'sha256': expected_sha256})
    if request.get('schema') != 'P1-03-initial-freeze-v1' or not request.get('seed_inputs'):
        raise ValueError('Explicit P1-03 seed input manifest required')
    if request.get('cap_h100_hours') != 20 or request.get('model_ids') != sorted(MODEL_PINS):
        raise ValueError('Approved scope mismatch')
    if request.get('no_stage2b_results') is not True:
        raise ValueError('No Stage2b results may enter this freeze')
    prior, provenance = set(), []
    for spec in request['seed_inputs']:
        seeds = seed_values(read_ref(spec), spec['kind'])
        prior.update(seeds)
        provenance.append(dict(spec, seed_count=len(seeds)))
    configs = registered_configs()
    bundle = freeze_fn(configs, sorted(prior))
    out = Path(request['output_dir'])
    if not out.is_absolute():
        raise ValueError('Absolute output directory required')
    out.mkdir(parents=True, exist_ok=False)
    paths = {}
    for i, (key, plan) in enumerate(sorted(bundle['plans'].items())):
        _authenticate(plan['config'], [], {}, plan['level'], plan, 32)
        paths[key] = dict(write_once(out / f'initial_{i}.json', plan), fullhash=plan['fullhash'],
            counts={role: sum(r['kind'] == role for r in plan['rows'].values())
                    for role in ('source', 'crafted')})
    seed_ref = write_once(out / 'effective_seeds.json', {'effective_seeds': bundle['effective_seeds']})
    evidence = {'schema': request['schema'], 'complete': True, 'models': sorted(configs),
        'plans': paths, 'effective_seeds': seed_ref, 'input_provenance': provenance,
        'request_sha256': expected_sha256, 'prior_seeds_sha256': digest(sorted(prior)),
        'prior_seed_count': len(prior), 'new_call_seed_count': len(bundle['effective_seeds']) - len(prior),
        'coverage': 'Only the named, authenticated historical inventories. No running Stage2b outputs read.',
        'generation_performed': False, 'classifier_fit_performed': False,
        'reader_selection': 'Deferred until each complete 1600-source bank has frozen stance labels'}
    write_once(out / 'freeze_manifest.json', evidence)
    return evidence


if __name__ == '__main__':
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--request', required=True)
    p.add_argument('--request-sha256', required=True)
    a = p.parse_args()
    print(canonical(run(a.request, a.request_sha256)))
