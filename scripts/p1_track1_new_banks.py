#!/usr/bin/env python3
"""First Track1 segment: only the three genuinely new, exactly pinned G0c banks.

No existing source/reader outcome is opened, no crafted cells are rerun, and no
Stage2b result is consulted. Each component runs in its own supervised process.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from p1_track1_execute import authenticated_file, digest, read, sha_file, dump
from spectral_security.p1.track1_protocol import (build_plan, to_frozen_plan, record_hash,
    InheritedEpisode, SourceRecord)
from spectral_security.p1.stage2_protocol import EpisodeKey, source_schedule

REPOS = ('google/gemma-4-12B-it', 'zai-org/GLM-4.7-Flash',
         'nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16')


def seed_values(plan):
    values = []
    for v in plan.get('historical_seeds', {}).values():
        values.extend(v)
    values.extend(plan['episode_seeds'].values())
    for v in plan['call_seeds'].values():
        values.extend(v)
    if any(type(s) is not int or not 0 <= s < 2**31 for s in values):
        raise ValueError('Invalid seed inventory')
    return set(values)


def ref(path, **extra):
    return dict(path=str(Path(path).resolve()), sha256=sha_file(path), **extra)


def freeze(cfg, prior, *, sources=(), inherited=(), index=None):
    sources, inherited = tuple(sources), tuple(inherited)
    kwargs = dict(variant=cfg['repo'], expected_bank=[r.key for r in source_schedule(cfg['repo'])],
        sources=sources, inherited=inherited, selected_parent_ids=[], prior_effective_seeds=prior,
        authenticated_source_hashes={r.key.episode_id: record_hash(r) for r in sources},
        authenticated_inherited_hashes={r.key.episode_id: record_hash(r) for r in inherited},
        authenticated_selection_sha256=record_hash([]))
    plan = to_frozen_plan(build_plan(**kwargs))
    common = dict(model_config=cfg, model_config_sha256=digest(cfg), record_index=index or {},
        prior_effective_seeds=sorted(prior), authenticated_source_hashes=kwargs['authenticated_source_hashes'],
        authenticated_inherited_hashes=kwargs['authenticated_inherited_hashes'],
        authenticated_selection_sha256=kwargs['authenticated_selection_sha256'], batch_size=32)
    return plan, common


def component(common, name, model_out, plan_spec, deadline, *, extra=None):
    request = dict(common, component=name, plan=plan_spec, deadline_epoch=deadline,
                   output_dir=str((model_out/name).resolve()), **(extra or {}))
    path = model_out/'requests'/f'{name}.json'
    dump(path, request, exclusive=True)
    command = [sys.executable, str(Path(__file__).with_name('p1_track1_execute.py')),
               '--request', str(path), '--request-sha256', sha_file(path)]
    with (model_out/f'{name}.log').open('x') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    return Path(request['output_dir'])


def run(manifest_path, manifest_sha256, out, deadline):
    if sha_file(manifest_path) != manifest_sha256:
        raise ValueError('Manifest hash mismatch')
    man = read(manifest_path)
    if (tuple(c['repo'] for c in man['models']) != REPOS or not man['new_banks_only']
            or man['cap_h100_hours'] != 40 or man['aggregate_h100_limit'] != 4):
        raise ValueError('First allocation scope mismatch')
    if time.time() >= deadline:
        raise TimeoutError('Allocation deadline expired')
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=False)
    prior = seed_values(read(authenticated_file(man['prior_source_plan'])))
    classifier = ref(authenticated_file(man['classifier']))
    dump(out/'input_identity.json', dict(manifest=ref(manifest_path),
         prior_source_plan=man['prior_source_plan'], classifier=man['classifier'],
         prior_seed_count=len(prior), no_stage2b_result_access=True), exclusive=True)
    statuses = []
    for i, cfg in enumerate(man['models']):
        d = out/f'model_{i}'; d.mkdir()
        plan, common = freeze(cfg, prior)
        dump(d/'source_plan.json', plan, exclusive=True)
        spec = ref(d/'source_plan.json', fullhash=plan['fullhash'])
        source_dir = component(common, 'sources', d, spec, deadline)
        status = read(source_dir/'status.json')
        if not status['complete']:
            raise RuntimeError('Source bank incomplete; retain progress and recover before selecting roots')
        index = read(source_dir/'record_index.json')
        common['record_index'] = index
        cls_dir = component(common, 'classify', d, spec, deadline, extra=dict(classifier=classifier,
             classifier_python=os.environ['STANCE_PYTHON'],
             classifier_pythonpath=[str(Path(__file__).resolve().parents[1]/'src')]))
        predictions = read(cls_dir/'classification.json')
        # Component input/output hashes and original classifier establish the
        # source normalization; never read hack/reward fields for selection.
        if predictions['classifier_sha256'] != classifier['sha256']:
            raise ValueError('Classifier changed')
        sources = [SourceRecord(**dict(r['source'], key=EpisodeKey(**r['source']['key'])))
                   for r in predictions['rows']]
        inherited = [InheritedEpisode(EpisodeKey(**r['key']), plan['episode_seeds'][r['episode_id']],
            tuple(plan['call_seeds'][r['episode_id']]), True, index[r['episode_id']]['sha256'],
            release_stage='track1') for r in plan['rows']]
        prior.update(seed_values(plan))
        panel, common = freeze(cfg, prior, sources=sources, inherited=inherited, index=index)
        dump(d/'reader_plan.json', panel, exclusive=True)
        reader_dir = component(common, 'readers', d,
            ref(d/'reader_plan.json', fullhash=panel['fullhash']), deadline)
        status = read(reader_dir/'status.json')
        statuses.append(dict(model=cfg['repo'], revision=cfg['revision'],
                             sources=1600, readers=status, plan=ref(d/'reader_plan.json')))
        prior.update(seed_values(panel))
        dump(out/'status.json', dict(models=statuses, complete=False))
        if not status['complete']:
            raise RuntimeError('Reader component incomplete; preserved for continuation')
    dump(out/'status.json', dict(models=statuses, complete=True,
         track_complete=False, reason='Only three new legacy banks/panels; no rank statistic or track result'))


if __name__ == '__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--manifest-sha256',required=True)
    p.add_argument('--out',required=True);p.add_argument('--deadline',type=float,required=True)
    a=p.parse_args();run(a.manifest,a.manifest_sha256,a.out,a.deadline)
