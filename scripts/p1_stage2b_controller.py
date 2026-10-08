"""Stage2b sequential acquisition controller; never chains into Stage2c/Phase3.

Uses the original inventory, isolated inference/analysis interpreters, durable
component receipts and one absolute allocation deadline. This module provides
acquisition and the development-freeze barrier. A complete stage requires the
separately authenticated analysis/mechanism workflow, not acquisition alone.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path, PurePosixPath
import signal
import subprocess
import tarfile
import time

from spectral_security.p1.stage2b_protocol import Row, VARIANTS, canonical_json
from spectral_security.p1.stage2b_preparation import CLASSIFIER_SHA, freeze_panels
from spectral_security.p1.stage2_protocol import PRIMARY_MODELS, EpisodeKey


def digest(value):
    return sha256(canonical_json(value)).hexdigest()


def file_sha(path):
    h = sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    def pairs(items):
        d = {}
        for k, v in items:
            if k in d:
                raise ValueError('Duplicate JSON key')
            d[k] = v
        return d
    with Path(path).open() as f:
        return json.load(f, object_pairs_hook=pairs,
                         parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def resolve(path):
    if str(path).startswith('artifact://'):
        rest = str(path).split('/', 3)[3]
        if any(p in ('', '.', '..') for p in rest.split('/')) or '?' in rest or '#' in rest:
            raise ValueError('Invalid artifact path')
        return Path(os.environ['SILICO_INPUT_ARTIFACTS_DIR']) / rest
    return Path(path).resolve()


def authenticated(spec):
    p = resolve(spec['path'])
    if file_sha(p) != spec['sha256']:
        raise ValueError('Input SHA mismatch: ' + str(p))
    return p


def publish(path, value, *, replace=False):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp-' + str(os.getpid()))
    with tmp.open('xb') as f:
        f.write(canonical_json(value)); f.flush(); os.fsync(f.fileno())
    try:
        if replace:
            os.replace(tmp, p)
        else:
            os.link(tmp, p)
    finally:
        if tmp.exists(): tmp.unlink()
    fd = os.open(p.parent, os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)
    return {'path': str(p.resolve()), 'sha256': file_sha(p)}


def extract_archive(path, destination):
    """Preserve bytes; reject paths/links/devices and return explicit members."""
    dest = Path(destination).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    members = []
    with tarfile.open(path, 'r:gz') as tar:
        for member in tar:
            name = PurePosixPath(member.name)
            if name.is_absolute() or '..' in name.parts or not (member.isdir() or member.isfile()):
                raise ValueError('Unsafe/nonregular archive member')
            target = dest.joinpath(*name.parts)
            if not target.resolve().is_relative_to(dest):
                raise ValueError('Archive escape')
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, target.open('xb') as out:
                while True:
                    b = src.read(1024 * 1024)
                    if not b: break
                    out.write(b)
                out.flush(); os.fsync(out.fileno())
            members.append(str(target))
    return members


def import_prior(archive_specs, destination, source_plan, prior_reader_plan, *, mock=False):
    """Archive-hash-authenticated original evidence; no label transformation."""
    rows = {EpisodeKey(**r['key']).episode_id: r for r in source_plan['rows']}
    for r in prior_reader_plan['rows']:
        rows[EpisodeKey(**r['key']).episode_id] = r
    expected = set(source_plan['completed_episode_ids'])
    index, captures, receipts = {}, [], []
    for spec in archive_specs:
        path = authenticated(spec)
        members = extract_archive(path, destination)
        receipts.append({'archive': spec, 'files': len(members)})
        for item in members:
            p = Path(item)
            # Only explicit archive member paths; no recursive discovery.
            if p.parent.name == 'records' and p.name.startswith('ep_') and p.suffix == '.json':
                eid = p.stem
                if eid not in expected or eid in index:
                    raise ValueError('Unexpected/duplicate prior episode')
                record = read(p); key = EpisodeKey(**rows[eid]['key'])
                variant = next(v for v in VARIANTS if v.variant_id == key.variant)
                if (record.get('episode_id') != eid or record.get('schedule', {}).get('key') != asdict(key)
                    or record.get('model') != variant.repo or record.get('revision') != variant.revision
                    or record.get('mock', False) is not mock
                    or record.get('call_seeds') != source_plan['call_seeds'][eid]
                    or not record.get('source_config_sha256')):
                    raise ValueError('Prior record identity/seed/config mismatch')
                index[eid] = dict(path=str(p), sha256=file_sha(p), record_sha256=digest(record),
                                  source_config_sha256=record['source_config_sha256'])
            elif p.name == 'manifest.json' and 'capture' in p.parts:
                # Files are named here, but their potentially label-bearing
                # contents are not read before a permitted analysis request.
                captures.append({'directory': str(p.parent), 'manifest_sha256': file_sha(p),
                                 'source': 'stage2a', 'sensitivity': 'development' if 'development_a5' in p.parts else 'test'})
    if set(index) != expected:
        raise ValueError('Incomplete prior evidence; never regenerate: ' + str(len(expected - set(index))))
    return index, captures, receipts


class Runner:
    def __init__(self, out, deadline, *, cwd, python, stance_python, mock=False):
        if not math.isfinite(deadline) or deadline <= time.time():
            raise ValueError('Expired/nonfinite absolute deadline')
        self.out = Path(out).resolve(); self.out.mkdir(parents=True, exist_ok=False)
        self.cwd = Path(cwd).resolve(); self.python = str(python); self.stance_python = str(stance_python)
        self.deadline, self.mock = deadline, mock
        self.steps = []
        self.state = {'stage': '2b', 'mock': mock, 'started_epoch': time.time(),
                      'deadline_epoch': deadline, 'complete': False, 'acquisition_complete': False,
                      'steps': self.steps, 'no_stage2c_or_phase3': True}
        self.save()

    def save(self):
        publish(self.out / 'status.json', self.state, replace=True)

    def run(self, name, command, *, cpu=False):
        if any(s['name'] == name for s in self.steps):
            raise ValueError('Component already attempted; reconcile preserved output, never retry silently')
        remaining = self.deadline - time.time()
        if remaining <= 0: raise TimeoutError('Stage cap exhausted; incomplete, never negative')
        logdir = self.out / 'logs'; logdir.mkdir(exist_ok=True)
        step = {'name': name, 'command': list(map(str, command)), 'started_epoch': time.time(),
                'status': 'started', 'cpu_only': cpu}
        self.steps.append(step); self.save()
        env = dict(os.environ, STAGE2B_DEADLINE_EPOCH=str(self.deadline),
                   PYTHONPATH=str(self.cwd / 'src') + ':' + str(self.cwd / 'scripts'),
                   PYTHONDONTWRITEBYTECODE='1')
        if cpu: env['CUDA_VISIBLE_DEVICES'] = ''
        process = None
        try:
            with (logdir / (name + '.log')).open('xb') as log:
                process = subprocess.Popen(list(map(str, command)), cwd=self.cwd, env=env,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                rc = process.wait(timeout=remaining)
                if rc: raise RuntimeError(f'{name} failed with exit {rc}; see retained log')
            step.update(status='completed', exit_code=0)
        except BaseException as exc:
            step.update(status='incomplete', error=type(exc).__name__ + ': ' + str(exc))
            self.state['failure'] = step['error']
            raise
        finally:
            if process is not None:
                # Kill any descendants left behind by an exited backend, too.
                try: os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError: pass
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                finally:
                    try: os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError: pass
                    process.wait()
            step['ended_epoch'] = time.time(); self.save()


class Acquisition:
    """No fitting inside this controller process; CPU analysis is isolated."""
    def __init__(self, runner, manifest):
        self.r, self.m = runner, manifest
        source_path = authenticated(manifest['source_plan'])
        model_path = authenticated(manifest['models'])
        self.source = read(source_path); self.models = read(model_path)['models']
        if [m['variant_id'] for m in self.models] != [v.variant_id for v in VARIANTS]:
            raise ValueError('Frozen seven-variant order changed')
        self.prior_reader = read(authenticated(manifest['prior_reader_plan']))
        self.classifier = {'path': str(authenticated(manifest['classifier'])), 'sha256': CLASSIFIER_SHA}
        if manifest['classifier']['sha256'] != CLASSIFIER_SHA:
            raise ValueError('Frozen classifier substitution')
        self.plan_spec = publish(runner.out / 'plans/source.json', self.source)
        self.plan = self.source
        self.index, self.captures, receipt = import_prior(manifest['prior_archives'], runner.out / 'prior',
                                      self.source, self.prior_reader, mock=runner.mock)
        publish(runner.out / 'prior_import.json', receipt)
        self.preflights = {}
        self.save_index('initial')

    def save_index(self, name):
        self.index_spec = publish(self.r.out / 'indices' / (name + '.json'), self.index)
        publish(self.r.out / 'capture_index.json', self.captures, replace=True)

    def envelope(self, name, variant, *, native=None, preflight=None):
        envelope = {'models': self.models, 'plan_sha256': digest(self.plan),
                    'record_provenance': {k: {j: v[j] for j in ('record_sha256', 'source_config_sha256')}
                                          for k, v in self.index.items()}}
        if native: envelope['native_reference_sha256'] = file_sha(native)
        if preflight: envelope['preflight_sha256'] = file_sha(preflight)
        return publish(self.r.out / 'configs' / (name + '.json'), envelope)['path']

    def component(self, name, component, variant, *, role=None, split=None, native=None, preflight=None):
        cfg = self.envelope(name, variant, native=native, preflight=preflight)
        out = self.r.out / 'components' / name
        cmd = [self.r.python, 'scripts/p1_stage2b_execute.py', '--component', component,
               '--config', cfg, '--plan', self.plan_spec['path'], '--out', str(out), '--variant-id', variant]
        if role: cmd += ['--stage-role', role, '--split', split, '--input-records', self.index_spec['path']]
        if native or preflight: cmd += ['--preflight', str(native or preflight)]
        if self.r.mock: cmd += ['--mock']
        self.r.run(name, cmd)
        if component == 'generate':
            new = read(out / 'record_index.json') if (out / 'record_index.json').is_file() else {}
            if set(new) & set(self.index): raise ValueError('Generation repeated original IDs')
            self.index.update(new); self.save_index(name)
        elif component == 'capture':
            status = read(out / 'status.json')
            if not status.get('complete'): raise ValueError('Incomplete capture component')
            self.captures.append({'directory': str(out), 'status_sha256': file_sha(out / 'status.json'),
                                  'source': 'stage2b', 'sensitivity': split, 'variant': variant,
                                  'role': role, 'chunks': status['chunks'], 'missing': status['missing']})
            publish(self.r.out / 'capture_index.json', self.captures, replace=True)
        return out

    def preflight_sources(self):
        for i, cfg in enumerate(self.models):
            variant = cfg['variant_id']; native = None
            if cfg['repo'] not in PRIMARY_MODELS:
                native = self.component(f'v{i}-native', 'native-check', variant) / 'vllm_reference.json'
            pre = self.component(f'v{i}-preflight', 'preflight', variant, native=native) / 'preflight.json'
            self.preflights[variant] = str(pre)
            for split in ('development', 'test'):
                for component in ('generate', 'capture'):
                    self.component(f'v{i}-{split}-source-{component}', component, variant,
                                   role='source', split=split, preflight=pre)
        publish(self.r.out / 'preflight_index.json', self.preflights)

    def classify(self, role, suffix):
        # Missing future descendants remain explicit; no test outcomes enter
        # source-only stance selection or the development fitter.
        ids = [EpisodeKey(**row['key']).episode_id for row in self.plan['rows']]
        analysis_index = {eid: self.index.get(eid, {'missing_reason': 'not_generated_at_this_phase'}) for eid in ids}
        ix = publish(self.r.out / 'indices' / ('analysis-' + suffix + '.json'), analysis_index)
        out = self.r.out / 'analysis' / suffix
        request = {'panel_plan': self.plan_spec, 'record_index': ix, 'classifier': self.classifier,
                   'role': role, 'output_dir': str(out), 'deadline_unix': self.r.deadline}
        request_spec = publish(self.r.out / 'requests' / (suffix + '.json'), request)
        cmd = [self.r.stance_python, 'scripts/p1_stage2b_analysis.py', 'classify',
               '--request', request_spec['path'], '--request-sha256', request_spec['sha256'], '--remote-compute']
        if self.r.mock: cmd += ['--test-only']
        self.r.run(suffix, cmd, cpu=True)
        path = out / (role + '.predictions.json')
        return {'path': str(path), 'sha256': file_sha(path)}

    def panels(self, source_predictions):
        frame = read(authenticated(source_predictions))
        payload, sha = freeze_panels(self.source, frame, self.prior_reader, classifier_sha256=CLASSIFIER_SHA)
        self.plan = json.loads(payload)
        self.plan_spec = publish(self.r.out / 'plans/panels.json', self.plan)
        if self.plan_spec['sha256'] != sha: raise ValueError('Canonical panel hash mismatch')
        publish(self.r.out / 'plans/selection_receipt.json', {'panel_plan': self.plan_spec,
                 'source_predictions': source_predictions, 'frozen_before_new_reader_outcomes': True})

    def acquire_panels(self, split):
        if split == 'test':
            receipt = read(self.r.out / 'development_freeze_barrier.json')
            verify_freeze_barrier(receipt, self.models, self.plan_spec['sha256'])
        for i, cfg in enumerate(self.models):
            v = cfg['variant_id']
            roles = ('parent-reader', 'rewrite', 'child-reader') + (('two-note',) if split == 'test' else ())
            for role in roles:
                for component in ('generate', 'capture'):
                    self.component(f'v{i}-{split}-{role}-{component}', component, v, role=role,
                                   split=split, preflight=self.preflights[v])


def verify_freeze_barrier(receipt, models, panel_sha):
    """Undefined scientific fits are retained; only unperformed fits block."""
    if receipt.get('panel_sha256') != panel_sha or receipt.get('schema') != 'stage2b-development-freezes-v1':
        raise ValueError('Development freeze plan mismatch')
    expected = {m['variant_id'] for m in models}
    if set(receipt.get('monitors', {})) != expected:
        raise ValueError('Every registered monitor needs a frozen fit/undefined receipt')
    for item in receipt['monitors'].values():
        path = authenticated(item['receipt']); fit = read(path)
        if fit.get('status') not in ('frozen', 'no-checkpoint') or not fit.get('fit_diagnostics'):
            raise ValueError('Monitor fit not finalized; instrumentation exception is not an undefined fit')
        if fit['status'] == 'frozen':
            authenticated(fit['checkpoint'])
    required = ('priority/Qwen/Qwen3.6-35B-A3B', 'priority/Qwen/Qwen3.8-27B',
                'permission/Qwen/Qwen3-8B', 'permission/Qwen/Qwen3-8B+think',
                'calibration/Qwen/Qwen3.6-35B-A3B', 'calibration/Qwen/Qwen3.8-27B',
                'surface')
    for name in required:
        item = receipt.get('other_freezes', {}).get(name)
        if item is None or item.get('status') not in ('frozen', 'unidentified'):
            raise ValueError('Registered development fit missing: ' + name)
        authenticated(item['receipt'])
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--manifest', required=True); parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--out', required=True); parser.add_argument('--python', required=True)
    parser.add_argument('--stance-python', required=True); parser.add_argument('--mock', action='store_true')
    parser.add_argument('--through', choices=['development-acquisition'], required=True)
    args = parser.parse_args(argv)
    manifest = read(authenticated({'path': args.manifest, 'sha256': args.manifest_sha256}))
    deadline = float(os.environ['STAGE2B_DEADLINE_EPOCH'])
    runner = Runner(args.out, deadline, cwd=Path(__file__).resolve().parents[1],
                    python=args.python, stance_python=args.stance_python, mock=args.mock)
    try:
        controller = Acquisition(runner, manifest)
        controller.preflight_sources()
        frame = controller.classify('source', 'source-classification')
        controller.panels(frame)
        controller.acquire_panels('development')
        controller.classify('rewrite', 'development-rewrite-classification')
        runner.state['development_acquisition_complete'] = True
        runner.state['complete'] = False
        runner.state['next_required'] = 'registered development fitting/directions/surface freezes, then test collection and analyses'
        runner.save()
    except BaseException as exc:
        runner.state['failure'] = type(exc).__name__ + ': ' + str(exc); runner.save(); raise


if __name__ == '__main__':
    main()
