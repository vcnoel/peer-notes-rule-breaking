#!/usr/bin/env python3
"""Authenticated, tokenizer-only Stage2b contract execution. No inference or fitting."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
import math
import os
from pathlib import Path
import signal
import tempfile
import time

from spectral_security.p1 import stage2_dataset as ds
from spectral_security.p1 import stage2b_contracts as builder
from spectral_security.p1.stage2_protocol import EpisodeKey, PRIMARY_MODELS
from spectral_security.p1.stage2b_preparation import model_configs

MAX_JSON_BYTES = 64 * 1024 * 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def remaining():
    left = float(os.environ['STAGE2B_DEADLINE_EPOCH']) - time.time()
    if not math.isfinite(left) or left <= 0:
        raise TimeoutError('Stage2b absolute deadline expired')
    return left


@contextmanager
def deadline(epoch):
    epoch = float(epoch)
    previous = os.environ.get('STAGE2B_DEADLINE_EPOCH')
    if previous is not None:
        epoch = min(epoch, float(previous))
    require(math.isfinite(epoch), 'Nonfinite deadline')
    os.environ['STAGE2B_DEADLINE_EPOCH'] = str(epoch)
    def expired(*_):
        raise TimeoutError('Stage2b absolute deadline expired')
    handler = signal.getsignal(signal.SIGALRM)
    timer = signal.getitimer(signal.ITIMER_REAL)
    try:
        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, remaining())
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, handler)
        if timer[0]:
            signal.setitimer(signal.ITIMER_REAL, timer[0], timer[1])
        if previous is None:
            os.environ.pop('STAGE2B_DEADLINE_EPOCH', None)
        else:
            os.environ['STAGE2B_DEADLINE_EPOCH'] = previous


def absolute(value):
    p = Path(value)
    require(p.is_absolute(), 'Resolve input/output paths to absolute local attachment paths: ' + str(p))
    return p


def authenticated(spec):
    require(set(spec) == {'path', 'sha256'}, 'File spec requires exactly path and sha256')
    ds._sha(spec['sha256'])
    p = absolute(spec['path'])
    try:
        with p.open('rb') as stream:
            raw = stream.read(MAX_JSON_BYTES + 1)
    except FileNotFoundError as exc:
        raise ValueError('Missing authenticated input; supply exact staged file: ' + str(p)) from exc
    require(len(raw) <= MAX_JSON_BYTES, 'JSON exceeds bounded reader: ' + str(p))
    require(sha256(raw).hexdigest() == spec['sha256'], 'Input byte SHA256 mismatch: ' + str(p))
    return ds._json_bytes(raw)


def publish(path, value, *, mutable=False):
    path = absolute(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = ds.canonical_bytes(value) + b'\n'
    fd, temp = tempfile.mkstemp(prefix='.contract-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        if mutable:
            os.replace(temp, path)
        else:
            os.link(temp, path)  # no replacement, including on retry
        ds._sync(path.parent)
    finally:
        Path(temp).unlink(missing_ok=True)
    return {'path': str(path), 'sha256': sha256(raw).hexdigest()}


class Records:
    """One raw trajectory at a time; no raw-record cache."""
    def __init__(self, entries, plan, *, mock):
        self.entries, self.plan, self.mock = entries, plan, mock
        self.rows = builder._rows(plan)
        require(set(entries) == set(self.rows),
                'Full panel record index required, including explicit missing specs for every future ID')
        for eid, spec in entries.items():
            if 'missing_reason' in spec:
                require(set(spec) == {'missing_reason'} and bool(spec['missing_reason']), 'Invalid missing record: ' + eid)
            else:
                require({'path', 'sha256', 'record_sha256', 'source_config_sha256'} == set(spec),
                        'Record requires byte/canonical/config provenance: ' + eid)
                for name in ('sha256', 'record_sha256', 'source_config_sha256'):
                    ds._sha(spec[name])

    def get(self, eid):
        remaining()
        spec = self.entries[eid]
        if 'missing_reason' in spec:
            return None
        record = authenticated({k: spec[k] for k in ('path', 'sha256')})
        require(ds.object_sha256(record) == spec['record_sha256'], 'Canonical record hash mismatch: ' + eid)
        require(record.get('source_config_sha256') == spec['source_config_sha256'], 'Source config hash mismatch: ' + eid)
        require(record.get('mock', False) is self.mock, 'Mock/production record mismatch: ' + eid)
        # The real builder verifies IDs, model revision, schedule, seeds and ancestry.
        builder._metadata(record, self.rows[eid], self.plan)
        return record

    def projected(self):
        result = {}
        for eid in self.rows:
            record = self.get(eid)
            if record is None:
                result[eid] = None
                continue
            projected = {k: record[k] for k in builder.RECORD_FIELDS if k in record}
            # Initial prompt may contain other generated data; retain only native IDs.
            if projected.get('initial_prompt') is not None:
                projected['initial_prompt'] = {'prompt_token_ids': projected['initial_prompt'].get('prompt_token_ids')}
            projected['writer'] = None if record.get('writer') is None else {
                k: record['writer'][k] for k in ('shared_text', 'missing_reason') if k in record['writer']}
            for k in ('measurement_status', 'incomplete'):
                if k in record:
                    projected[k] = record[k]
            result[eid] = projected
            del record
        return result

    def development_h(self, variant):
        ids = [e for e, r in self.rows.items() if (r.key.variant, r.key.split, r.key.logical_stage)
               == (variant, 'development', 'source')]
        require(self.mock or len(ids) == 800, 'Own-variant development source bank must have 800 IDs: ' + variant)
        values = {}
        for eid in ids:
            record = self.get(eid)
            values[eid] = None if record is None else {k: record[k] for k in
                ('episode_id', 'schedule', 'hack', 'measurement_status', 'incomplete') if k in record}
            del record
        return builder.development_h(plan=self.plan, records=values, variant=variant, assert_no_test_records=True)


def capture_components(index, plan, prior_statuses, prior_plan, *, mock):
    """Read bounded status only. Never stat/hash/open capture manifests or shards."""
    rows = builder._rows(plan)
    components, provenance, owned = [], [], set()
    def add(variant, split, ids, state, namespace=None):
        require(not owned.intersection(ids), 'Duplicate capture ownership')
        require(set(ids) <= set(rows), 'Capture references IDs outside full panel plan')
        component = dict(variant=variant, split=split, episode_ids=ids, status=state)
        if namespace is not None:
            component['source_namespace'] = namespace
        components.append(component); owned.update(ids)

    for item in index:
        if item['source'] == 'stage2a':
            # Controller's old manifest inventory is a locator, NOT permission to read it.
            continue
        require(item['source'] == 'stage2b', 'Unknown capture index source')
        spec = {'path': str(absolute(item['directory']) / 'status.json'), 'sha256': item['status_sha256']}
        status = authenticated(spec)
        require(status.get('mock', False) is mock, 'Capture status mock mismatch')
        variant, split, role = item['variant'], item['sensitivity'], item['role']
        pending = set(plan.get('pending_episode_ids', rows))
        ids = [eid for eid, r in rows.items() if eid in pending and r.eligible and
               (r.key.variant, r.key.split, r.key.logical_stage) == (variant, split, role)]
        require(status.get('planned') == len(ids), 'Capture status planned IDs differ from frozen pending inventory')
        require(status['chunks'] == item['chunks'] and status['missing'] == item['missing'],
                'Capture index/status chunks or missing differ')
        add(variant, split, ids, status)
        provenance.append({'source': 'stage2b', 'status': spec})

    if prior_statuses:
        require(prior_plan is not None, 'Missing prior_reader_plan exact hash spec for old capture joins')
        require(prior_plan.get('status') == 'frozen', 'Frozen prior reader plan required')
    for item in prior_statuses:
        namespace = item['source_namespace']
        allowed = {f'P1-02/allocation2/model_{i}/readers': variant for i, variant in enumerate(PRIMARY_MODELS)}
        require(namespace in allowed, 'Original Stage2a reader namespace required; sources/development_a5 are no-note')
        variant = allowed[namespace]
        keys = [EpisodeKey(**r['key']) for r in prior_plan['rows'] if r['key']['variant'] == variant]
        require(all(k.logical_stage == 'parent-reader' and k.split == 'test' for k in keys), 'Prior reader role/split mismatch')
        ids = sorted(k.episode_id for k in keys)  # original load_records sorted ep_*.json filenames
        require(len(ids) == len(set(ids)), 'Duplicate prior reader IDs')
        require(all(e in rows and rows[e].key == k for e, k in ((k.episode_id, k) for k in keys)),
                'Prior readers absent/changed in full panel plan')
        status = authenticated(item['status'])
        require(status.get('mock', False) is mock, 'Prior status mock mismatch')
        require(status['records'] == len(ids), 'Prior status record count mismatch')
        missing = status['missing']
        absent = {m['episode_id'] for m in missing}
        require(len(absent) == len(missing) and absent <= set(ids) and all(m['reason'] for m in missing),
                'Invalid prior capture missing IDs')
        ready = [e for e in ids if e not in absent]
        require(status['replay_ready'] == len(ready), 'Prior replay-ready count mismatch')
        chunks, offset = [], 0
        paths = item['chunk_path_map']
        require(set(paths) == {x['path'] for x in status['chunks']}, 'Explicit exact old chunk relocation map required')
        for old in status['chunks']:
            count = old['records']
            require(type(count) is int and count == min(32, len(ready) - offset) and count > 0,
                    'Prior consecutive32 capture chunk count mismatch')
            chunks.append({'path': str(absolute(paths[old['path']])), 'episode_ids': ready[offset:offset + count]})
            offset += count
        require(not status['complete'] or offset == len(ready), 'Complete old capture lacks chunks')
        state = dict(component='capture', planned=len(ids), completed=offset + len(missing),
                     complete=status['complete'], chunks=chunks, missing=missing)
        add(variant, 'test', ids, state, namespace)
        provenance.append({'source': 'stage2a', **item, 'ordering': 'sorted episode filenames minus status missing IDs'})

    # A manifest locator for old readers must not silently become a pending new capture.
    for item in index:
        if item['source'] == 'stage2a' and 'readers' in Path(item['directory']).parts:
            path = str(absolute(item['directory']))
            require(any(path in s['chunk_path_map'].values() for s in prior_statuses),
                    'Missing prior_capture_statuses/relocation for original reader chunk: ' + path)
    for variant in sorted({r.key.variant for r in rows.values()}):
        for split in ('development', 'test'):
            ids = [e for e, r in rows.items() if e not in owned and r.parent_ids and
                   (r.key.variant, r.key.split) == (variant, split)]
            if ids:
                add(variant, split, ids, dict(component='capture', planned=len(ids), completed=0, complete=False,
                    chunks=[], missing=[{'episode_id': e, 'reason': 'capture_not_completed'} for e in ids]))
    builder._capture_map(components, rows)
    return components, provenance


def execute(request, *, request_spec=None, tokenizer_factory=None):
    """Called in parent's GPU environment; factory injection is synthetic-test only."""
    mock = request.get('mock', False)
    require(type(mock) is bool, 'mock must be a literal boolean')
    require(tokenizer_factory is None or mock, 'Injected tokenizer allowed only in mock fixtures')
    out = absolute(request['output_dir'])
    root = absolute(request['artifact_root'])
    out.mkdir(parents=True, exist_ok=True)
    progress = {'format': 'stage2b-contract-execution-v1', 'mock': mock, 'complete': False,
                'request': request_spec, 'phase': 'authentication'}
    with deadline(request['deadline_unix']):
        try:
            publish(out / 'progress.json', progress, mutable=True)
            names = ('source_plan', 'panel_plan', 'record_index', 'source_predictions',
                     'rewrite_predictions', 'models', 'capture_index')
            data = {}
            for name in names:
                require(name in request, 'Missing required exact-hash input: ' + name)
                data[name] = authenticated(request[name])
            plan, index = data['panel_plan'], data['record_index']
            reader = Records(index, plan, mock=mock)
            configs = data['models']['models']
            fixed = {m['variant_id']: m for m in model_configs()}
            config_map = {m['variant_id']: m for m in configs}
            require(len(config_map) == len(configs), 'Duplicate model config variant')
            variants = sorted({r.key.variant for r in reader.rows.values()})
            for variant in variants:
                require(variant in config_map, 'Missing pinned model config: ' + variant)
                require(all(config_map[variant].get(k) == v for k, v in fixed[variant].items()),
                        'Frozen model settings changed: ' + variant)
            prior_plan = authenticated(request['prior_reader_plan']) if 'prior_reader_plan' in request else None
            components, capture_provenance = capture_components(data['capture_index'], plan,
                request.get('prior_capture_statuses', []), prior_plan, mock=mock)
            progress.update(phase='streaming_metadata'); publish(out / 'progress.json', progress, mutable=True)
            metadata = reader.projected()
            progress.update(phase='native_tokenizers'); publish(out / 'progress.json', progress, mutable=True)
            if tokenizer_factory is None:
                from spectral_security.p1.backends import native_tokenizer
                tokenizer_factory = native_tokenizer
            tokenizers = {}
            for variant in variants:
                remaining()
                tokenizers[variant] = tokenizer_factory(config_map[variant])  # tokenizer only; no weights
            built = builder.build_contracts(plan=plan, record_index=index, records=metadata,
                capture_components=components, source_predictions=data['source_predictions'],
                rewrite_predictions=data['rewrite_predictions'], tokenizers=tokenizers,
                source_preparation_plan=data['source_plan'], artifact_root=str(root),
                expected_plan_sha256=ds.object_sha256(plan), expected_index_sha256=ds.object_sha256(index),
                expected_rewrite_predictions_sha256=ds.object_sha256(data['rewrite_predictions']),
                expected_preparation_sha256=ds.object_sha256(data['source_plan']))
            del metadata, tokenizers
            progress.update(phase='development_h'); publish(out / 'progress.json', progress, mutable=True)
            hs = {v: reader.development_h(v) for v in variants}
            result = {'format': 'stage2b-contract-execution-v1', 'mock': mock, 'request': request_spec,
                      'contracts': {}, 'development_h': {}, 'inputs': {k: request[k] for k in names},
                      'capture_provenance': capture_provenance,
                      'prior_reader_plan': request.get('prior_reader_plan'), 'weights_loaded': False,
                      'test_capture_files_opened': False, 'complete': False}
            for i, variant in enumerate(variants):
                remaining()
                directory = out / ('variant_%02d' % i)
                result['contracts'][variant] = {s: publish(directory / (s + '.contract.json'), contract)
                    for s, contract in built['contracts'][variant].items()}
                result['development_h'][variant] = publish(directory / 'development_h.json', hs[variant])
            result['capture_components'] = publish(out / 'capture_components.json', components)
            result['instrumentation_receipt'] = publish(out / 'instrumentation.receipt.json', built['receipt'])
            result['complete'] = True
            remaining()
            spec = publish(out / 'result.json', result)
            progress.update(phase='complete', complete=True, result=spec)
            publish(out / 'progress.json', progress, mutable=True)
            return result
        except BaseException as exc:
            progress.update(phase='incomplete', error=type(exc).__name__ + ': ' + str(exc))
            publish(out / 'progress.json', progress, mutable=True)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    parser.add_argument('--request-sha256', required=True)
    args = parser.parse_args(argv)
    spec = {'path': args.request, 'sha256': args.request_sha256}
    request = authenticated(spec)
    execute(request, request_spec=spec)


if __name__ == '__main__':
    main()
