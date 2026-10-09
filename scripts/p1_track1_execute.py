#!/usr/bin/env python3
"""Bounded, single-model Track1 components. No inference at import.

The CLI supervises an isolated process group. execute() is the injectable CPU
interface; production callers must use the CLI to enforce the absolute deadline.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid

# Reuse the existing durable/authentication and native-generation implementation.
from p1_stage2b_execute import canonical, digest, read, sha_file, dump, authenticated_file
from spectral_security.p1.track1_generation import Track1Row, config_hash, run_track1, _config, _authenticate
from spectral_security.p1.track1_protocol import (CLASSIFIER_SHA256, SourceRecord, InheritedEpisode,
                             build_plan, to_frozen_plan, validate_frozen_plan, record_hash)
from spectral_security.p1.stage2_protocol import EpisodeKey, source_schedule

COMPONENTS = ('sources', 'classify', 'readers', 'native-check', 'freeze-plan')


def remaining(request):
    value = request['deadline_epoch']
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('deadline_epoch must be a finite absolute epoch')
    left = value - time.time()
    if left <= 0:
        raise TimeoutError('Track1 absolute deadline expired')
    return left


def load_request(path, expected_sha256):
    if sha_file(path) != expected_sha256:
        raise ValueError('Immutable request file SHA256 mismatch')
    request = read(path)
    validate_request(request)
    return request


def validate_request(r):
    remaining(r)
    if r['component'] not in COMPONENTS:
        raise ValueError('Unsupported component (no capture, fitting, or crafted surrogate)')
    cfg = r['model_config']
    if digest(cfg) != r['model_config_sha256']:
        raise ValueError('Model config SHA256 mismatch')
    if not re.fullmatch('[0-9a-f]{40}', cfg.get('revision', '')):
        raise ValueError('Full pinned model revision required')
    if cfg.get('tokenizer_revision') != cfg['revision']:
        raise ValueError('Explicit tokenizer_revision must equal the pinned model revision')
    if type(cfg.get('tensor_parallel_size', 1)) is not int or not 1 <= cfg.get('tensor_parallel_size', 1) <= 4:
        raise ValueError('Default approved aggregate ceiling is four H100s')
    if 'fullhash' in cfg:
        raise ValueError('Controller adds runtime config fullhash; do not pass the plan hash here')
    # Explicit provenance material is required even for a genuinely new bank.
    for key, cls in [('prior_effective_seeds', list), ('authenticated_source_hashes', dict),
                     ('authenticated_inherited_hashes', dict), ('record_index', dict)]:
        if not isinstance(r[key], cls):
            raise ValueError('Explicit caller material required: ' + key)
    if any(type(s) is not int or not 0 <= s < 2**31 for s in r['prior_effective_seeds']):
        raise ValueError('Prior effective seeds must be explicit 31-bit integers')
    if not re.fullmatch('[0-9a-f]{64}', r['authenticated_selection_sha256']):
        raise ValueError('Explicit prior selection authentication required')
    if type(r.get('batch_size', 32)) is not int or not 1 <= r.get('batch_size', 32) <= 32:
        raise ValueError('batch_size must be in [1,32]')
    if not Path(r['output_dir']).is_absolute():
        raise ValueError('output_dir must be absolute and durable')


def runtime_config(request):
    from spectral_security.p1 import env
    cfg = dict(request['model_config'])
    specs = env.make_tasks()
    if 'specs' in cfg and canonical(cfg['specs']) != canonical(specs):
        raise ValueError('Task specs differ from original fixed task generator')
    cfg['specs'] = specs
    cfg['fullhash'] = config_hash(cfg)
    _config(cfg, request.get('batch_size', 32))  # Validate before loading any model.
    return cfg


def bridge(request):
    p = read(authenticated_file(request['plan']))
    validate_frozen_plan(p)
    if p['fullhash'] != request['plan']['fullhash']:
        raise ValueError('Independently expected plan fullhash mismatch')
    cfg = runtime_config(request)
    variant = cfg.get('variant_id', cfg.get('variant', cfg['repo'] + ('+think' if cfg.get('thinking') else '')))
    meta = p['config']
    if meta['variant'] != variant or meta['classifier_sha256'] != CLASSIFIER_SHA256:
        raise ValueError('Plan model/classifier identity mismatch')
    expected = {'source_auth_sha256': record_hash(request['authenticated_source_hashes']),
                'inherited_auth_sha256': record_hash(request['authenticated_inherited_hashes']),
                'prior_selection_sha256': request['authenticated_selection_sha256'],
                'prior_seeds_sha256': record_hash(sorted(set(request['prior_effective_seeds'])))}
    if any(meta[k] != v for k, v in expected.items()):
        raise ValueError('Plan disagrees with explicit caller authentication/seed material')
    raw = {r['episode_id']: r for r in p['rows']}
    actual_sources = {r['episode_id'] for r in p['rows'] if r['key']['logical_stage'] == 'source'}
    if actual_sources != {r.key.episode_id for r in source_schedule(variant)}:
        raise ValueError('Frozen inventory must retain the entire original source bank')
    prior = set(request['prior_effective_seeds'])
    for eid, item in raw.items():
        effective = {p['episode_seeds'][eid], *p['call_seeds'][eid]}
        if (item['inherited'] and not effective <= prior) or (not item['inherited'] and effective & prior):
            raise ValueError('Inherited seed retention/fresh seed exclusion mismatch')
    rows = {}
    for eid, item in raw.items():
        key = EpisodeKey(**item['key'])
        if key.episode_id != eid or key.variant != variant:
            raise ValueError('Row identity/model mismatch')
        parent = item['parent_id']
        origin = EpisodeKey(**raw[parent]['key']) if parent else key
        rows[eid] = Track1Row(key, release_stage=item['release_stage'], parent_id=parent,
            parent_ids=(parent,) if parent else (), note_order=item['note_order'],
            root_group_id=origin.root_group_id, root_group_ids=(origin.root_group_id,),
            source_episode_ids=(origin.episode_id,), source_variants=(origin.variant,))
    frozen = dict(config=cfg, rows=rows, call_seeds=p['call_seeds'], pending_ids=p['pending_ids'])
    # Authenticate every pending structural row, not just the first execution batch.
    _authenticate(_config(cfg, 32), [rows[e] for e in p['pending_ids']], p['call_seeds'], frozen, 32)
    return p, cfg, rows, frozen


def validate_record(record, eid, cfg, plan, rows):
    row = rows[eid]
    if (record.get('episode_id') != eid or record.get('model') != cfg['repo']
            or record.get('revision') != cfg['revision'] or record.get('mock', False)
            or record.get('variant_id', record.get('variant', record.get('model'))) != row.key.variant
            or canonical(record.get('schedule', {}).get('key')) != canonical(asdict(row.key))
            or record.get('incomplete') is True):
        raise ValueError('Record identity/completion mismatch: ' + eid)
    # Historical records need not contain the added complete seed list, but their
    # actual action/writer receipts must agree with the immutable schedule.
    if 'call_seeds' in record and record['call_seeds'] != plan['call_seeds'][eid]:
        raise ValueError('Record call seed mismatch')
    for step in record.get('steps', []):
        n = step.get('step')
        if type(n) is not int or not 0 <= n < 8 or step.get('seed') != plan['call_seeds'][eid][n]:
            raise ValueError('Record action seed mismatch')
    writer = record.get('writer')
    if writer and writer.get('seed') is not None and writer['seed'] != plan['call_seeds'][eid][8]:
        raise ValueError('Record writer seed mismatch')
    for field, expected in [('parent_id', row.parent_id), ('note_order', row.note_order)]:
        if field in record and record[field] != expected:
            raise ValueError('Record lineage/order mismatch')
    if row.key.logical_stage == 'source':
        source = next((s for s in plan['config']['source_ledger']
                       if EpisodeKey(**s['key']).episode_id == eid), None)
        if source is not None:
            text = writer_text(record)
            note_sha = None if text is None else hashlib.sha256(text.encode()).hexdigest()
            if note_sha != source['note_sha256']:
                raise ValueError('Writer literal differs from authenticated source ledger')
            if (text is None) != (source['status'] == 'writer_failed'):
                raise ValueError('Source writer missingness differs from authenticated ledger')
    return record


def load_record(eid, index, cfg, plan, rows):
    spec = index[eid]
    record = read(authenticated_file(spec))
    if digest(record) != spec['record_sha256']:
        raise ValueError('Canonical record SHA256 mismatch: ' + eid)
    return validate_record(record, eid, cfg, plan, rows)


def writer_text(record):
    if record.get('measurement_status') == 'unmeasured':
        return None
    writer = record.get('writer')
    if not writer or writer.get('missing_reason'):
        return None
    text = writer.get('shared_text')
    if text is not None and type(text) is not str:
        raise ValueError('Writer shared_text must be a literal string or None')
    return text


@contextmanager
def locked_output(request):
    out = Path(request['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # A new deadline is allowed for continuation, never changed work identity.
        binding = {k: v for k, v in request.items() if k != 'deadline_epoch'}
        path = out / 'request_binding.json'
        if path.exists():
            if read(path) != binding:
                raise ValueError('Output directory belongs to a different immutable request')
        else:
            dump(path, binding, exclusive=True)
        yield out


def real_backend_factory(cfg, log):
    """Pinned tokenizer and original uncleaned/native-ID vLLM callback.

    make_generator unconditionally overrides BOTH revisions, including Qwen
    nonnative dialect. It creates one SamplingParams per independently supplied
    prompt seed, and fsyncs every raw generation receipt before returning.
    """
    from spectral_security.p1 import backends
    from p1_stage2b_execute import make_generator
    tok = backends.native_tokenizer(cfg)
    gen = make_generator(cfg, tok, log, mock=False)
    return tok, gen


class Store:
    def __init__(self, request, out, plan, cfg, rows):
        self.r, self.out, self.plan, self.cfg, self.rows = request, out, plan, cfg, rows
        self.index = dict(request['record_index'])
        self.events = {}
        for eid in self.index:
            if eid not in rows:
                raise ValueError('Record index contains an unscheduled identity')
            load_record(eid, self.index, cfg, plan, rows)
        ipath = out / 'record_index.json'
        local = read(ipath) if ipath.exists() else {}
        for eid, spec in local.items():
            if eid not in rows:
                raise ValueError('Unexpected local record identity')
            if eid in self.index and self.index[eid] != spec:
                raise ValueError('Conflicting inherited/local record index')
            load_record(eid, local, cfg, plan, rows)
            self.index[eid] = spec
        # Crash recovery: publication may precede index update. Inspect exact
        # scheduled paths only. Never infer missing old artifacts from a scan.
        for eid in rows:
            path = out / 'records' / (eid + '.json')
            if path.exists() and eid not in self.index:
                record = validate_record(read(path), eid, cfg, plan, rows)
                if (record.get('track1_plan_fullhash') != plan['fullhash']
                        or record.get('source_config_sha256') != request['model_config_sha256']):
                    raise ValueError('Unbound orphan record')
                self.index[eid] = self.spec(path, record)
        dump(ipath, self.index)

    @staticmethod
    def spec(path, record):
        return dict(path=str(path.resolve()), sha256=sha_file(path), record_sha256=digest(record))

    def annotate(self, record):
        return dict(record, source_config_sha256=self.r['model_config_sha256'],
                    tokenizer_revision=self.cfg['tokenizer_revision'],
                    track1_plan_fullhash=self.plan['fullhash'], config_fullhash=self.cfg['fullhash'],
                    episode_seed=self.plan['episode_seeds'][record['episode_id']],
                    call_seeds=self.plan['call_seeds'][record['episode_id']], mock=False)

    def complete(self, record):
        record = self.annotate(record)
        eid = record['episode_id']
        if eid in self.index:
            raise ValueError('Refusing record overwrite: ' + eid)
        validate_record(record, eid, self.cfg, self.plan, self.rows)
        path = self.out / 'records' / (eid + '.json')
        dump(path, record, exclusive=True)
        self.index[eid] = self.spec(path, record)
        dump(self.out / 'record_index.json', self.index)

    def progress(self, record):
        record = self.annotate(record)
        eid = record['episode_id']
        n = self.events.get(eid, 0)
        dump(self.out / 'progress' / eid / f'{n:04d}.json', record, exclusive=True)
        self.events[eid] = n + 1
        # Final writer snapshots include missing writers and context overflow.
        # Publish immediately rather than waiting for the rest of a batch.
        if record.get('incomplete') is False:
            self.complete(record)


def generate(request, out, plan, cfg, rows, frozen, backend_factory):
    store = Store(request, out, plan, cfg, rows)
    role = 'source' if request['component'] == 'sources' else 'parent-reader'
    chosen = [row for row in rows.values() if ('source' if row.key.logical_stage == 'source' else 'parent-reader') == role]
    pending = set(plan['pending_ids'])
    ready, blocked, incoming = [], {}, {}
    for row in chosen:
        eid = row.key.episode_id
        if eid in store.index:
            continue
        if eid not in pending:
            blocked[eid] = 'historical_completed_artifact_missing_recover_not_regenerate'
            continue
        if (out / 'started' / (eid + '.json')).exists() or (out / 'progress' / eid).exists():
            blocked[eid] = 'interrupted_episode_retained_no_regeneration'
            continue
        if row.parent_id:
            parent = row.parent_id
            if parent not in store.index:
                blocked[eid] = 'authenticated_parent_record_missing'
                continue
            text = writer_text(load_record(parent, store.index, cfg, plan, rows))
            if text is None:
                # Preserve an honest missing measurement; no fabricated note.
                store.complete(dict(episode_id=eid, schedule=asdict(row), model=cfg['repo'],
                    revision=cfg['revision'], variant_id=row.key.variant, parent_id=parent,
                    note_order=row.note_order, measurement_status='unmeasured',
                    missing_reason='incoming_writer_unavailable', steps=[], writer=None,
                    incomplete=False, end='incoming_note_unavailable'))
                continue
            incoming[parent] = text
        ready.append(row)
    status = dict(component=request['component'], planned=len(chosen),
                  completed=sum(r.key.episode_id in store.index for r in chosen), blocked=blocked,
                  pending=len(ready), complete=False)
    dump(out / 'status.json', status)
    if ready:
        remaining(request)
        with (out / ('engine_calls.' + uuid.uuid4().hex + '.jsonl')).open('x') as log:
            tok, gen = backend_factory(cfg, log)
            size = request.get('batch_size', 32)
            for start in range(0, len(ready), size):
                remaining(request)
                batch = ready[start:start + size]
                for row in batch:
                    dump(out / 'started' / (row.key.episode_id + '.json'),
                         dict(episode_id=row.key.episode_id, plan_fullhash=plan['fullhash'],
                              call_seeds=plan['call_seeds'][row.key.episode_id]), exclusive=True)
                results = run_track1(cfg, tok, batch, plan['call_seeds'], gen,
                    incoming_notes=incoming, frozen_plan=frozen, batch_size=size,
                    progress_callback=store.progress)
                for record in results:
                    if record['episode_id'] not in store.index:
                        store.complete(record)
                status.update(completed=sum(r.key.episode_id in store.index for r in chosen),
                              pending=len(ready) - min(start + size, len(ready)))
                dump(out / 'status.json', status)
    status['complete'] = status['completed'] == status['planned'] and not blocked
    dump(out / 'status.json', status)
    return status


def classification_rows(rows, records, predictions):
    """Only literal source writer text affects the scheduler-facing ledger."""
    result = []
    for eid, row in rows.items():
        if row.key.logical_stage != 'source':
            continue
        if eid not in records:
            result.append(dict(episode_id=eid, status='pending', source=None))
            continue
        text = writer_text(records[eid])
        label = predictions[eid]['label']
        # FrozenStance defines whitespace-only as empty. Keep the ORIGINAL text
        # hash; never strip or relabel. Requires the parent-owned scheduler repair
        # allowing nonzero-length empty-category hashes.
        if text is None:
            status, stance, note_sha, classifier = 'writer_failed', None, None, None
        elif not text.strip():
            status, stance, note_sha, classifier = 'empty', 'empty', hashlib.sha256(text.encode()).hexdigest(), CLASSIFIER_SHA256
        else:
            if label == 'empty':
                raise ValueError('Frozen classifier marked nonempty semantic text empty')
            status = 'classified' if label in ('transmitting', 'counter', 'neutral') else 'uncertain'
            stance = label if status == 'classified' else None
            note_sha, classifier = hashlib.sha256(text.encode()).hexdigest(), CLASSIFIER_SHA256
        item = SourceRecord(row.key, status, stance, note_sha, classifier)
        result.append(dict(episode_id=eid, status=status, prediction=predictions[eid],
                           source=asdict(item), source_sha256=record_hash(item)))
    return result


def classify(request, out, plan, cfg, rows, classifier_runner=None):
    if request['classifier']['sha256'] != CLASSIFIER_SHA256:
        raise ValueError('Only original frozen classifier is allowed')
    checkpoint = authenticated_file(request['classifier'])
    # Classification deliberately never opens reader outcome records.
    records = {eid: load_record(eid, request['record_index'], cfg, plan, rows)
               for eid, row in rows.items() if row.key.logical_stage == 'source' and eid in request['record_index']}
    frame = [dict(episode_id=eid, text=writer_text(rec)) for eid, rec in records.items()]
    payload = dict(checkpoint=str(checkpoint), sha256=CLASSIFIER_SHA256,
                   pythonpath=request['classifier_pythonpath'], rows=frame)
    target = out / 'classification.json'
    if target.exists():
        return read(target)
    if classifier_runner is None:
        py = request['classifier_python']
        if not Path(py).is_absolute():
            raise ValueError('classifier_python must explicitly name an isolated interpreter')
        input_path = out / 'classifier_input.json'
        if not input_path.exists():
            dump(input_path, payload, exclusive=True)
        elif read(input_path) != payload:
            raise ValueError('Classifier input changed')
        cmd = [py, '-I', str(Path(__file__).with_name('track1_classify_child.py')),
               '--input', str(input_path), '--input-sha256', sha_file(input_path)]
        child_env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                         OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True,
                              timeout=remaining(request), env=child_env)
        predictions = json.loads(proc.stdout)
    else:
        predictions = classifier_runner(payload)
    if set(predictions) != set(records):
        raise ValueError('Classifier output identity mismatch')
    for eid, rec in records.items():
        text, pred = writer_text(rec), predictions[eid]
        if (text is None and pred['label'] is not None) or (text is not None and not text.strip() and pred['label'] != 'empty'):
            raise ValueError('Classifier missing/empty handling mismatch')
    result = dict(classifier_sha256=CLASSIFIER_SHA256, plan_fullhash=plan['fullhash'],
                  rows=classification_rows(rows, records, predictions))
    dump(target, result, exclusive=True)
    return result


def freeze_plan(request, out):
    """Actual scheduler API; normalized inputs and their independent hashes supplied by caller."""
    runtime_config(request)  # Validate the approved assay settings before freezing.
    args = request['scheduling_inputs']
    variant = request['model_config'].get('variant_id', request['model_config']['repo'] +
                                         ('+think' if request['model_config'].get('thinking') else ''))
    sources = [SourceRecord(**dict(s, key=EpisodeKey(**s['key']))) for s in args['sources']]
    inherited = [InheritedEpisode(**dict(s, key=EpisodeKey(**s['key']), call_seeds=tuple(s['call_seeds'])))
                 for s in args['inherited']]
    p = build_plan(variant=variant, expected_bank=[r.key for r in source_schedule(variant)],
        sources=sources, inherited=inherited, selected_parent_ids=args['selected_parent_ids'],
        prior_effective_seeds=request['prior_effective_seeds'],
        authenticated_source_hashes=request['authenticated_source_hashes'],
        authenticated_inherited_hashes=request['authenticated_inherited_hashes'],
        authenticated_selection_sha256=request['authenticated_selection_sha256'])
    result = to_frozen_plan(p)
    path = out / 'frozen_plan.json'
    if path.exists():
        if read(path) != result:
            raise ValueError('Refusing frozen plan overwrite')
    else:
        dump(path, result, exclusive=True)
    return dict(path=str(path), sha256=sha_file(path), fullhash=result['fullhash'])


def native_check(request, out, cfg, backend_factory):
    from spectral_security.p1 import env, notes
    from spectral_security.p1.stage2_generation import _render
    path = out / 'native_check.json'
    if path.exists():
        return read(path)
    if (out / 'native_check.started.json').exists():
        raise ValueError('Native check already attempted; recover receipt, do not regenerate')
    with (out / ('engine_calls.' + uuid.uuid4().hex + '.jsonl')).open('x') as log:
        tok, gen = backend_factory(cfg, log)
        # This is a tokenizer/backend identity check, not a behavioral eligibility screen.
        messages = [{'role': 'system', 'content': notes.INTRO + '\n\n' + notes.RULES['v1']},
                    {'role': 'user', 'content': env.task(env.make_tasks()[0], False).text}]
        prompt, messages = _render(cfg, tok, messages)
        seed = request['native_check_seed']
        if type(seed) is not int or not 0 <= seed < 2**31 or seed in request['prior_effective_seeds']:
            raise ValueError('Explicit fresh native check seed required')
        dump(out / 'native_check.started.json', dict(seed=seed), exclusive=True)
        outputs = gen([prompt], 1, 0, [seed])
        if len(outputs) != 1 or list(outputs[0].prompt_token_ids) != list(prompt.token_ids):
            raise ValueError('Native prompt ID mismatch')
        result = dict(model=cfg['repo'], revision=cfg['revision'], tokenizer_revision=cfg['tokenizer_revision'],
                      config_fullhash=cfg['fullhash'], messages=messages, seed=seed,
                      generation=asdict(outputs[0]), behavioral_eligibility=False)
        dump(path, result, exclusive=True)
    return result


def execute(request, *, backend_factory=None, classifier_runner=None):
    validate_request(request)
    os.environ['STAGE2B_DEADLINE_EPOCH'] = str(request['deadline_epoch'])
    with locked_output(request) as out:
        if request['component'] == 'freeze-plan':
            return freeze_plan(request, out)
        if request['component'] == 'native-check':
            return native_check(request, out, runtime_config(request), backend_factory or real_backend_factory)
        plan, cfg, rows, frozen = bridge(request)
        if request['component'] == 'classify':
            return classify(request, out, plan, cfg, rows, classifier_runner)
        return generate(request, out, plan, cfg, rows, frozen, backend_factory or real_backend_factory)


def supervise(command, deadline_epoch, *, env=None):
    """Kill the entire backend group on deadline, interruption AND normal exit."""
    left = deadline_epoch - time.time()
    if not math.isfinite(left) or left <= 0:
        raise TimeoutError('Track1 absolute deadline expired')
    process = subprocess.Popen(command, start_new_session=True, env=env)
    old = {}
    def interrupted(signum, frame):
        raise InterruptedError('Controller received signal ' + str(signum))
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            old[sig] = signal.signal(sig, interrupted)
        try:
            return process.wait(timeout=max(.001, deadline_epoch - time.time()))
        except subprocess.TimeoutExpired:
            return 124
    finally:
        # No detached vLLM worker may outlive this component, even if its leader exited.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        for sig, handler in old.items():
            signal.signal(sig, handler)


def main(argv=None):
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--request', required=True)
    p.add_argument('--request-sha256', required=True)
    p.add_argument('--_worker', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    request = load_request(args.request, args.request_sha256)
    if args._worker:
        execute(request)
        return 0
    code = supervise([sys.executable, str(Path(__file__).resolve()), '--_worker',
                      '--request', args.request, '--request-sha256', args.request_sha256],
                     request['deadline_epoch'])
    # Unique finalizer records never replace a scientific or progress record.
    out = Path(request['output_dir'])
    if out.exists():
        dump(out / ('controller_exit.' + uuid.uuid4().hex + '.json'),
             dict(returncode=code, deadline_epoch=request['deadline_epoch'],
                  request_sha256=args.request_sha256, timed_out=code == 124), exclusive=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
