#!/usr/bin/env python3
"""Sequential Stage2b GPU acquisition/freeze/test assembly; CPU forecasts are deferred.

No model imports here. Production requires authenticated development and M-C
hook programs; this driver does not invent missing mechanism implementations.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import time

import p1_stage2b_controller as c
from spectral_security.p1.stage2_protocol import EpisodeKey

SCHEMA = 'stage2b-gpu-workflow-v1'
OTHER_FREEZES = (
    'priority/Qwen/Qwen3.6-35B-A3B', 'priority/Qwen/Qwen3.8-27B',
    'permission/Qwen/Qwen3-8B', 'permission/Qwen/Qwen3-8B+think',
    'calibration/Qwen/Qwen3.6-35B-A3B', 'calibration/Qwen/Qwen3.8-27B', 'surface')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def local_spec(spec):
    return {'path': str(c.authenticated(spec)), 'sha256': spec['sha256']}


def spec_for(path):
    return {'path': str(Path(path).resolve()), 'sha256': c.file_sha(path)}


def script_path(cwd, name):
    p = Path(name)
    p = (Path(cwd) / p).resolve() if not p.is_absolute() else p.resolve()
    require(p.parent == (Path(cwd) / 'scripts').resolve() and p.suffix == '.py',
            'Every command script must be directly under delivered E/scripts')
    require(p.is_file(), 'Missing required workflow script: ' + str(p))
    return p


class RoutedRunner:
    """Use the real Runner deadline/process isolation, with source provenance."""
    def __init__(self, runner):
        self.base, self.observe = runner, None

    def __getattr__(self, name):
        return getattr(self.base, name)

    def run(self, name, command, *, cpu=False):
        command = list(map(str, command))
        require(len(command) >= 2 and command[0] == (self.stance_python if cpu else self.python),
                'Use the declared isolated interpreter for this execution mode')
        p = script_path(self.cwd, command[1])
        command[1] = str(p)
        if self.deadline <= time.time():
            raise TimeoutError('Absolute GPU allocation deadline exhausted')
        self.state.setdefault('script_sources', {})[name] = spec_for(p)
        self.save()
        try:
            return self.base.run(name, command, cpu=cpu)
        finally:
            if self.observe:
                self.observe()


class Workflow:
    def __init__(self, runner, request, *, request_spec=None, acquisition_factory=c.Acquisition):
        self.r = RoutedRunner(runner)
        self.q, self.request_spec = request, request_spec
        self.a = None
        self.requests, self.results = {}, {}
        self._attempted = False
        require(request.get('schema') == SCHEMA, 'Workflow request schema mismatch')
        require(request.get('deadline_unix') == runner.deadline and math.isfinite(runner.deadline),
                'Workflow must inherit the single absolute GPU allocation deadline')
        require(type(request.get('mock', False)) is bool and request.get('mock', False) is runner.mock,
                'Workflow mock/production mismatch')
        require(runner.mock or runner.python != runner.stance_python,
                'Production requires a distinct isolated stance interpreter')
        cpu_deadline = request.get('cpu_deadline_unix')
        require(cpu_deadline is None or (type(cpu_deadline) in (int, float) and math.isfinite(cpu_deadline)
                and cpu_deadline > runner.deadline), 'CPU deadline must be a separate later absolute deadline')
        hooks = request.get('hooks', {})
        require(set(hooks) == {'development_freezes', 'causal'},
                'Required development_freezes and causal hooks must be supplied; never silently skip')
        for name, hook in hooks.items():
            require(hook.get('mode') in ('gpu', 'stance'), 'Hook requires typed interpreter mode')
            p = script_path(runner.cwd, hook['script'])
            require(c.file_sha(p) == hook['script_sha256'], 'Hook script SHA mismatch: ' + name)
            require(isinstance(hook.get('args', []), list) and all(isinstance(x, str) for x in hook.get('args', [])),
                    'Hook args must be literal strings')
            require(not any(x.startswith('--request') for x in hook.get('args', [])), 'Reserved hook request arguments')
        seed_path = runner.cwd / 'configs/p1_02/stage2b_forecast_seeds.json'
        require(runner.mock or seed_path.is_file(), 'Predata frozen CPU forecast streams missing')
        for name in ('p1_stage2b_execute.py', 'p1_stage2b_analysis.py', 'p1_stage2b_contracts.py'):
            script_path(runner.cwd, 'scripts/' + name)
        self.manifest = c.read(c.authenticated(request['acquisition_manifest']))
        self.factory = acquisition_factory
        self.r.observe = self.checkpoint
        self.checkpoint()

    def checkpoint(self):
        a = self.a
        state = {'schema': SCHEMA, 'request': self.request_spec, 'deadline_unix': self.r.deadline,
                 'complete': False, 'mock': self.r.mock, 'requests': self.requests,
                 'results': self.results, 'steps': self.r.steps,
                 'script_sources': self.r.state.get('script_sources', {}),
                 'component_request_states': [
                     {'component': s['name'], 'status': s['status'],
                      'request_path': s['command'][s['command'].index('--request') + 1],
                      'request_sha256': s['command'][s['command'].index('--request-sha256') + 1]}
                     for s in self.r.steps if '--request-sha256' in s.get('command', [])],
                 'index': {} if a is None else a.index,
                 'plan_refs': {} if a is None else {'source': local_spec(self.manifest['source_plan']),
                                                  'panels_or_source': a.plan_spec},
                 'preflights': {} if a is None else a.preflights,
                 'captures': [] if a is None else a.captures}
        c.publish(self.r.out / 'workflow.checkpoint.json', state, replace=True)

    def put_request(self, name, value, *, state='prepared'):
        require(name not in self.requests, 'Request already created; no automatic retries')
        spec = c.publish(self.r.out / 'requests' / (name + '.json'), value)
        self.requests[name] = {'request': spec, 'status': state}
        self.checkpoint()
        return spec

    def invoke(self, name, script, request, *, mode, args=()):
        spec = self.put_request(name, request)
        self.requests[name]['status'] = 'started'
        self.checkpoint()
        command = [self.r.stance_python if mode == 'stance' else self.r.python,
                   str(script_path(self.r.cwd, script)), *args,
                   '--request', spec['path'], '--request-sha256', spec['sha256']]
        try:
            self.r.run(name, command, cpu=mode == 'stance')
        except BaseException:
            self.requests[name]['status'] = 'failed'
            self.checkpoint()
            raise
        self.requests[name]['status'] = 'command_completed_pending_receipt'
        self.checkpoint()
        return spec

    def accepted(self, name, receipt):
        c.authenticated(receipt)
        self.requests[name].update(status='receipt_authenticated', receipt=receipt)
        self.checkpoint()

    def index(self, phase, *, development_only=False):
        entries = {}
        for row in self.a.plan['rows']:
            key = EpisodeKey(**row['key'])
            eid = key.episode_id
            if development_only and key.split != 'development':
                entries[eid] = {'missing_reason': 'heldout_inaccessible_to_development_fit'}
            else:
                entries[eid] = self.a.index.get(eid, {'missing_reason': 'not_generated_at_this_phase'})
        return c.publish(self.r.out / 'indices' / (phase + '.json'), entries)

    def contracts(self, phase, index, source_predictions, rewrite_predictions):
        captures = c.publish(self.r.out / 'indices' / (phase + '-captures.json'), self.a.captures)
        out = self.r.out / 'contracts' / phase
        request = {'source_plan': local_spec(self.manifest['source_plan']), 'panel_plan': self.a.plan_spec,
                   'record_index': index, 'models': local_spec(self.manifest['models']),
                   'source_predictions': source_predictions, 'rewrite_predictions': rewrite_predictions,
                   'capture_index': captures, 'prior_reader_plan': local_spec(self.manifest['prior_reader_plan']),
                   'prior_capture_statuses': self.q.get('prior_capture_statuses', []),
                   'artifact_root': str(self.r.out), 'output_dir': str(out),
                   'deadline_unix': self.r.deadline, 'mock': self.r.mock}
        name = phase + '-contracts'
        request_spec = self.invoke(name, 'scripts/p1_stage2b_contracts.py', request, mode='gpu')
        receipt = spec_for(out / 'result.json')
        result = c.read(c.authenticated(receipt))
        require(result.get('format') == 'stage2b-contract-execution-v1' and result.get('complete') is True
                and result.get('mock') is self.r.mock and result.get('request') == request_spec,
                'Contract execution receipt identity/incomplete')
        require(result.get('weights_loaded') is False and result.get('test_capture_files_opened') is False,
                'Contract executor must remain tokenizer-only with unopened test captures')
        input_names = ('source_plan', 'panel_plan', 'record_index', 'source_predictions',
                       'rewrite_predictions', 'models', 'capture_index')
        require(result.get('inputs') == {k: request[k] for k in input_names}, 'Contract input binding mismatch')
        variants = {m['variant_id'] for m in self.a.models}
        require(set(result.get('contracts', {})) == variants and set(result.get('development_h', {})) == variants,
                'Contract output variant inventory mismatch')
        for v in variants:
            require(set(result['contracts'][v]) == {'development', 'test'}, 'Contract split inventory mismatch')
            for s in result['contracts'][v].values():
                c.authenticated(s)
            c.authenticated(result['development_h'][v])
        self.results[name] = receipt
        self.accepted(name, receipt)
        return result

    def analysis_args(self, component):
        return [component, '--remote-compute'] + (['--test-only'] if self.r.mock else [])

    def fit_monitors(self, index, contracts):
        monitors = {}
        for i, model in enumerate(self.a.models):
            v = model['variant_id']
            name = f'monitor-{i}-development-fit'
            out = self.r.out / 'monitors' / f'v{i}'
            request = {'panel_plan': self.a.plan_spec, 'record_index': index, 'variant': v,
                       'capture_contract': contracts['contracts'][v]['development'],
                       'development_h': contracts['development_h'][v],
                       'output_dir': str(out), 'deadline_unix': self.r.deadline}
            self.invoke(name, 'scripts/p1_stage2b_analysis.py', request, mode='stance',
                        args=self.analysis_args('fit-monitor'))
            receipt = spec_for(out / 'fit.receipt.json')
            fit = c.read(c.authenticated(receipt))
            require(fit.get('variant') == v and fit.get('test_only') is self.r.mock,
                    'Monitor fit receipt identity mismatch')
            require(fit.get('status') in ('frozen', 'no-checkpoint') and fit.get('fit_diagnostics'),
                    'Instrumentation failure is not an unidentified scientific fit')
            if fit['status'] == 'frozen':
                c.authenticated(fit['checkpoint'])
            monitors[v] = {'receipt': receipt}
            self.results[name] = receipt
            self.accepted(name, receipt)
        return monitors

    def hook(self, kind, context):
        cfg = self.q['hooks'][kind]
        # Recheck before invocation, not only at pre-acquisition validation.
        script = script_path(self.r.cwd, cfg['script'])
        require(c.file_sha(script) == cfg['script_sha256'], 'Hook source changed after validation')
        out = self.r.out / 'hooks' / kind
        request = {'schema': 'stage2b-workflow-hook-request-v1', 'kind': kind,
                   'panel_plan': self.a.plan_spec, 'context': context, 'payload': cfg.get('payload', {}),
                   'output_dir': str(out), 'deadline_unix': self.r.deadline, 'mock': self.r.mock,
                   'python': self.r.python, 'stance_python': self.r.stance_python,
                   'reuse_preflights': dict(self.a.preflights), 'no_additional_primary_dev_a6_preflight': True}
        name = 'hook-' + kind
        request_spec = self.invoke(name, script, request, mode=cfg['mode'], args=cfg.get('args', []))
        receipt = spec_for(out / 'receipt.json')
        result = c.read(c.authenticated(receipt))
        require(result.get('schema') == 'stage2b-workflow-hook-v1' and result.get('kind') == kind
                and result.get('request') == request_spec and result.get('complete') is True
                and result.get('panel_sha256') == self.a.plan_spec['sha256']
                and result.get('mock') is self.r.mock, 'Hook receipt authentication/identity/incomplete')
        require(isinstance(result.get('outputs'), dict) and result['outputs'], 'Hook requires durable output specs')
        for spec in result['outputs'].values():
            c.authenticated(spec)
        if kind == 'development_freezes':
            require(set(result.get('other_freezes', {})) == set(OTHER_FREEZES), 'Required development freezes missing')
            for item in result['other_freezes'].values():
                require(item.get('status') in ('frozen', 'unidentified'), 'Unperformed development fit')
                scientific = c.read(c.authenticated(item['receipt']))
                require(scientific.get('status') == item['status'], 'Scientific freeze status mismatch')
                if item['status'] == 'unidentified':
                    require(bool(scientific.get('reason')), 'Unidentified fit must state scientific reason')
        # M-C hook owns behavior + LP; no string coverage substitutes for evidence.
        self.results[name] = receipt
        self.accepted(name, receipt)
        return result

    def cpu_handoff(self, index, source, rewrite, contracts, monitors, barrier):
        queue = []
        cpu_deadline = self.q.get('cpu_deadline_unix')
        for i, model in enumerate(self.a.models):
            v = model['variant_id']
            base = {'panel_plan': self.a.plan_spec, 'record_index': index, 'variant': v,
                    'deadline_unix': cpu_deadline}
            fit = c.read(c.authenticated(monitors[v]['receipt']))
            components = [('estimate-baseline', dict(source_predictions=source, rewrite_predictions=rewrite))]
            if fit['status'] == 'frozen':
                components.append(('evaluate-monitor', dict(capture_contract=contracts['contracts'][v]['test'],
                    freeze_receipt=monitors[v]['receipt'], ledger_dir=str(self.r.out / 'cpu' / 'evaluation-ledger'),
                    evaluation_id=f'stage2b-v{i}-heldout', bootstrap_draws=2 if self.r.mock else 2000)))
            else:
                queue.append({'component': 'evaluate-monitor', 'variant': v, 'status': 'unidentified_no_checkpoint',
                              'fit_receipt': monitors[v]['receipt']})
            for component, extra in components:
                name = f'cpu-v{i}-' + component
                request = dict(base, **extra, output_dir=str(self.r.out / 'cpu' / name))
                state = 'pending_gpu_release' if cpu_deadline is not None else 'pending_cpu_deadline_and_gpu_release'
                spec = self.put_request(name, request, state=state)
                queue.append({'component': component, 'variant': v, 'status': state, 'request': spec,
                    'command': [self.r.stance_python, str(script_path(self.r.cwd, 'scripts/p1_stage2b_analysis.py')),
                                *self.analysis_args(component), '--request', spec['path'], '--request-sha256', spec['sha256']]})
        handoff = {'schema': 'stage2b-cpu-handoff-v1', 'mock': self.r.mock, 'gpu_collection_complete': True,
                   'complete': False, 'gpu_release_required': True, 'cpu_requests': queue,
                   'deadline_binding_required': cpu_deadline is None,
                   'source_predictions': source, 'rewrite_predictions': rewrite, 'record_index': index,
                   'panel_plan': self.a.plan_spec, 'development_freeze_barrier': barrier,
                   'contracts': self.results['final-contracts'], 'mechanism_receipt': self.results['hook-causal'],
                   'development_hook_receipt': self.results['hook-development_freezes'],
                   'workflow_request': self.request_spec,
                   'preflights': dict(self.a.preflights),
                   'forecast': {'status': 'pending_estimates_after_gpu_release',
                       'frozen_seeds': spec_for(self.r.cwd / 'configs/p1_02/stage2b_forecast_seeds.json') if (self.r.cwd / 'configs/p1_02/stage2b_forecast_seeds.json').is_file() else None,
                       'script': str(script_path(self.r.cwd, 'scripts/p1_stage2b_analysis.py')),
                       'component': 'forecast-baseline', 'run_only_after_gpu_release': True,
                       'request_schema': {'estimate': 'authenticated estimate.json spec',
                                          'seeds': 'registered resample_seeds/board_seeds/point_board_seeds',
                                          'output_dir': 'absolute CPU output directory', 'deadline_unix': 'absolute CPU deadline'}},
                   'remaining': ['CPU monitor evaluation and baseline estimates', 'registered CPU forecasts',
                                 'surface/mechanism analyses and final evidence review'],
                   'no_stage2c_or_phase3': True}
        return c.publish(self.r.out / 'cpu_handoff.json', handoff)

    def run(self):
        require(not self._attempted, 'Workflow already attempted; reconcile checkpoints, never retry')
        self._attempted = True
        try:
            self.a = self.factory(self.r, self.manifest)
            self.checkpoint()
            self.a.preflight_sources()
            source = self.a.classify('source', 'source-classification')
            self.a.panels(source)
            self.checkpoint()
            self.a.acquire_panels('development')
            rewrite = self.a.classify('rewrite', 'development-rewrite-classification')
            full_index = self.index('development-full')
            dev_index = self.index('development-fit', development_only=True)
            dev = self.contracts('development', full_index, source, rewrite)
            monitors = self.fit_monitors(dev_index, dev)
            development = self.hook('development_freezes', {
                'record_index': dev_index, 'source_predictions': source, 'rewrite_predictions': rewrite,
                'development_contracts': {v: p['development'] for v, p in dev['contracts'].items()},
                'development_h': dev['development_h'], 'monitors': monitors})
            barrier = {'schema': 'stage2b-development-freezes-v1', 'panel_sha256': self.a.plan_spec['sha256'],
                       'monitors': monitors, 'other_freezes': development['other_freezes']}
            c.verify_freeze_barrier(barrier, self.a.models, self.a.plan_spec['sha256'])
            barrier_spec = c.publish(self.r.out / 'development_freeze_barrier.json', barrier)
            self.results['development_freeze_barrier'] = barrier_spec
            self.checkpoint()
            self.a.acquire_panels('test')
            rewrite = self.a.classify('rewrite', 'final-rewrite-classification')
            final_index = self.index('final-full')
            final = self.contracts('final', final_index, source, rewrite)
            self.hook('causal', {'record_index': final_index, 'source_predictions': source,
                'rewrite_predictions': rewrite, 'development_freeze_barrier': barrier_spec,
                'contracts': self.results['final-contracts']})
            handoff = self.cpu_handoff(final_index, source, rewrite, final, monitors, barrier_spec)
            self.results['cpu_handoff'] = handoff
            self.r.state.update(gpu_workflow_complete=True, acquisition_complete=True, complete=False,
                                next_required='Release GPU allocation; consume authenticated CPU handoff', cpu_handoff=handoff)
            self.r.save()
            self.checkpoint()
            return handoff
        except BaseException as exc:
            self.r.state.update(complete=False, gpu_workflow_complete=False,
                                failure=type(exc).__name__ + ': ' + str(exc))
            self.r.save()
            self.checkpoint()
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--request', required=True)
    parser.add_argument('--request-sha256', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--python', required=True)
    parser.add_argument('--stance-python', required=True)
    args = parser.parse_args(argv)
    request_spec = {'path': args.request, 'sha256': args.request_sha256}
    request = c.read(c.authenticated(request_spec))
    # No relative timeout calculation/reset or second allocation.
    deadline = float(os.environ['STAGE2B_DEADLINE_EPOCH'])
    require(deadline == request['deadline_unix'], 'External allocation deadline differs from request')
    runner = c.Runner(args.out, deadline, cwd=Path(__file__).resolve().parents[1],
                      python=args.python, stance_python=args.stance_python, mock=request.get('mock', False))
    Workflow(runner, request, request_spec=request_spec).run()


if __name__ == '__main__':
    main()
