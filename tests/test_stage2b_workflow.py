"""Synthetic file-producing Runner; real Acquisition component/order/barrier APIs.

No children, inference, generation, tokenizer, fit, data download, or GPU work.
"""
from dataclasses import asdict
from pathlib import Path
import time

import pytest

import p1_stage2b_controller as c
import p1_stage2b_workflow as w
from spectral_security.p1.stage2_protocol import EpisodeKey
from spectral_security.p1.stage2b_protocol import VARIANTS


def key(v, split, role):
    return EpisodeKey(v, 'baseline', role, split, 0, 0,
                      't000' if split == 'development' else 't040', 0)


def make_plan():
    rows = [{'key': asdict(key(v.variant_id, split, role))}
            for v in VARIANTS for split in ('development', 'test')
            for role in ('source', 'parent-reader', 'rewrite', 'child-reader', 'two-note')]
    return {'status': 'frozen', 'rows': rows}


class SyntheticAcquisition(c.Acquisition):
    """Only archive extraction and scientific panel selection are fixture stubs.

    Uses actual component, preflight_sources, classify, save_index, envelope,
    acquire_panels including the real authenticated development barrier.
    """
    def __init__(self, runner, manifest):
        self.r, self.m = runner, manifest
        self.models = c.read(c.authenticated(manifest['models']))['models']
        self.source = c.read(c.authenticated(manifest['source_plan']))
        self.plan = self.source
        self.plan_spec = c.publish(runner.out / 'plans/source.json', self.plan)
        self.classifier = manifest['classifier']
        self.index, self.captures, self.preflights = {}, [], {}
        self.save_index('initial')

    def panels(self, predictions):
        c.authenticated(predictions)
        self.plan_spec = c.publish(self.r.out / 'plans/panels.json', self.plan)


class FileRunner:
    def __init__(self, tmp, *, fault=None):
        self.out = tmp / 'out'
        self.out.mkdir()
        self.cwd = tmp / 'repo'
        (self.cwd / 'scripts').mkdir(parents=True)
        for f in ('p1_stage2b_execute.py', 'p1_stage2b_analysis.py', 'p1_stage2b_contracts.py',
                  'development_hook.py', 'causal_hook.py'):
            (self.cwd / 'scripts' / f).write_text('# synthetic never executed\n')
        self.python, self.stance_python = '/gpu/python', '/stance/python'
        self.deadline = time.time() + 600
        self.mock = True
        self.steps, self.state, self.events = [], {}, []
        self.fault = fault
        self.generated = set()

    def save(self):
        c.publish(self.out / 'status.json', self.state, replace=True)

    def run(self, name, command, *, cpu=False):
        assert name not in [s['name'] for s in self.steps]
        assert Path(command[1]).parent == self.cwd / 'scripts'
        assert command[0] == (self.stance_python if cpu else self.python)
        step = {'name': name, 'command': command, 'status': 'started', 'cpu_only': cpu}
        self.steps.append(step)
        self.events.append(name)
        if self.fault == name:
            step['status'] = 'incomplete'
            raise RuntimeError('synthetic child failure')
        def arg(k):
            return command[command.index(k) + 1]
        if '--component' in command:
            component = arg('--component')
            out = Path(arg('--out'))
            if component == 'native-check':
                c.publish(out / 'vllm_reference.json', {'mock': True})
            elif component == 'preflight':
                c.publish(out / 'preflight.json', {'mock': True, 'pass': True})
            else:
                plan = c.read(arg('--plan'))
                keys = [EpisodeKey(**row['key']) for row in plan['rows']]
                ids = [k.episode_id for k in keys if (k.variant, k.split, k.logical_stage)
                       == (arg('--variant-id'), arg('--split'), arg('--stage-role'))]
                if component == 'generate':
                    assert not self.generated.intersection(ids)
                    self.generated.update(ids)
                    ix = {}
                    for eid in ids:
                        record = {'episode_id': eid, 'source_config_sha256': c.file_sha(arg('--config'))}
                        spec = c.publish(out / 'records' / (eid + '.json'), record)
                        ix[eid] = dict(spec, record_sha256=c.digest(record),
                                       source_config_sha256=record['source_config_sha256'])
                    c.publish(out / 'record_index.json', ix)
                elif component == 'capture':
                    c.publish(out / 'status.json', {'mock': True, 'complete': True, 'component': 'capture',
                        'planned': len(ids), 'completed': len(ids), 'chunks': [],
                        'missing': [{'episode_id': e, 'reason': 'synthetic fixture'} for e in ids]})
        else:
            request_spec = {'path': arg('--request'), 'sha256': arg('--request-sha256')}
            request = c.read(c.authenticated(request_spec))
            assert request['deadline_unix'] == self.deadline
            out = Path(request['output_dir'])
            script = Path(command[1]).name
            if script == 'p1_stage2b_analysis.py':
                if command[2] == 'classify':
                    c.publish(out / (request['role'] + '.predictions.json'), [])
                elif command[2] == 'fit-monitor':
                    # Every test file locator is withheld from the fit callback.
                    index = c.read(c.authenticated(request['record_index']))
                    plan = c.read(c.authenticated(request['panel_plan']))
                    for row in plan['rows']:
                        k = EpisodeKey(**row['key'])
                        if k.split == 'test':
                            assert index[k.episode_id] == {'missing_reason': 'heldout_inaccessible_to_development_fit'}
                    fit = {'variant': request['variant'], 'test_only': True,
                           'status': 'no-checkpoint', 'fit_diagnostics': {'status': 'single-class'}}
                    if self.fault == 'bad-fit':
                        fit.pop('fit_diagnostics')
                        fit['reason'] = 'instrumentation error'
                    elif self.fault == 'frozen-fit':
                        fit.update(status='frozen', checkpoint=c.publish(out / 'monitor.freeze.json', {'frozen': True}),
                                   checkpoint_content_sha256=c.digest({'frozen': True}))
                    c.publish(out / 'fit.receipt.json', fit)
                else:
                    pytest.fail('CPU heldout/forecast ran before GPU release')
            elif script == 'p1_stage2b_contracts.py':
                variants = [v.variant_id for v in VARIANTS]
                contracts, hs = {}, {}
                for i, v in enumerate(variants):
                    contracts[v] = {s: c.publish(out / f'v{i}' / (s + '.json'), {'variant': v, 'split': s})
                                    for s in ('development', 'test')}
                    hs[v] = c.publish(out / f'v{i}' / 'h.json', {'variant': v, 'split': 'development', 'h': .5})
                c.publish(out / 'result.json', {'format': 'stage2b-contract-execution-v1', 'complete': True,
                    'mock': True, 'request': request_spec, 'contracts': contracts, 'development_h': hs,
                    'weights_loaded': False, 'test_capture_files_opened': False,
                    'inputs': {k: request[k] for k in ('source_plan', 'panel_plan', 'record_index',
                        'source_predictions', 'rewrite_predictions', 'models', 'capture_index')}})
            elif script in ('development_hook.py', 'causal_hook.py'):
                result = {'schema': 'stage2b-workflow-hook-v1', 'kind': request['kind'],
                    'request': request_spec, 'mock': True, 'complete': True,
                    'panel_sha256': request['panel_plan']['sha256'], 'outputs': {}}
                if request['kind'] == 'development_freezes':
                    result['other_freezes'] = {}
                    for i, n in enumerate(w.OTHER_FREEZES):
                        spec = c.publish(out / f'freeze{i}.json', {'status': 'unidentified', 'reason': 'zero synthetic variance'})
                        result['other_freezes'][n] = {'status': 'unidentified', 'receipt': spec}
                        result['outputs'][n] = spec
                    if self.fault == 'missing-surface':
                        del result['other_freezes']['surface']
                else:
                    result['outputs']['M-C-behavior-LP'] = c.publish(out / 'mechanism.json', {'status': 'unidentified'})
                if self.fault == 'bad-hook-binding':
                    result['request']['sha256'] = '0' * 64
                c.publish(out / 'receipt.json', result)
            else:
                pytest.fail('unexpected child script')
        step['status'] = 'completed'
        self.save()


def setup(tmp_path, *, fault=None, cpu_deadline=False):
    runner = FileRunner(tmp_path, fault=fault)
    root = tmp_path / 'inputs'
    manifest = {
        'source_plan': c.publish(root / 'source.json', make_plan()),
        'models': c.publish(root / 'models.json', {'models': [{'variant_id': v.variant_id, 'repo': v.repo} for v in VARIANTS]}),
        'prior_reader_plan': c.publish(root / 'old-plan.json', {'rows': []}),
        'classifier': c.publish(root / 'classifier.json', {'fixture': True})}
    request = {'schema': w.SCHEMA, 'mock': True, 'deadline_unix': runner.deadline,
               'acquisition_manifest': c.publish(root / 'manifest.json', manifest), 'hooks': {}}
    if cpu_deadline:
        request['cpu_deadline_unix'] = runner.deadline + 3600
    for n, mode, script in [('development_freezes', 'stance', 'development_hook.py'), ('causal', 'gpu', 'causal_hook.py')]:
        request['hooks'][n] = {'mode': mode, 'script': 'scripts/' + script,
            'script_sha256': c.file_sha(runner.cwd / 'scripts' / script), 'args': []}
    return runner, request


def build(runner, request):
    return w.Workflow(runner, request, acquisition_factory=SyntheticAcquisition)


def test_real_acquisition_order_freezes_and_deferred_cpu(tmp_path):
    r, q = setup(tmp_path)
    flow = build(r, q)
    handoff = c.read(c.authenticated(flow.run()))
    events = r.events
    assert events.index('development-contracts') < events.index('monitor-0-development-fit')
    assert len([e for e in events if e.endswith('-development-fit')]) == 7
    assert events.index('monitor-6-development-fit') < events.index('hook-development_freezes')
    assert events.index('hook-development_freezes') < events.index('v0-test-parent-reader-generate')
    assert events.index('v6-test-two-note-capture') < events.index('final-rewrite-classification')
    assert events.index('final-rewrite-classification') < events.index('final-contracts') < events.index('hook-causal')
    assert len([e for e in events if e.endswith('-preflight')]) == 7
    assert len(set(events)) == len(events)
    assert handoff['gpu_release_required'] and handoff['deadline_binding_required']
    assert handoff['complete'] is False and r.state['complete'] is False and r.state['gpu_workflow_complete']
    assert not any(e.startswith('cpu-') for e in events)
    pending = [x for x in handoff['cpu_requests'] if 'request' in x]
    assert len(pending) == 7
    for item in pending:
        assert c.read(c.authenticated(item['request']))['deadline_unix'] is None
    check = c.read(r.out / 'workflow.checkpoint.json')
    assert check['index'] and check['preflights'] and check['captures'] and check['plan_refs']
    assert check['component_request_states'] and check['script_sources']
    # All missing future IDs are explicit in the contract request; old/new source
    # record specs preserve config/canonical hashes, unlike a label-only index.
    req = c.read(c.authenticated(flow.requests['development-contracts']['request']))
    ix = c.read(c.authenticated(req['record_index']))
    assert len(ix) == len(make_plan()['rows'])
    assert any('missing_reason' in x for x in ix.values())
    assert all('source_config_sha256' in x for x in ix.values() if 'path' in x)
    with pytest.raises(ValueError, match='already attempted'):
        flow.run()


def test_cpu_deadline_bound_and_frozen_evaluation_requests(tmp_path):
    r, q = setup(tmp_path, fault='frozen-fit', cpu_deadline=True)
    flow = build(r, q)
    handoff = c.read(c.authenticated(flow.run()))
    assert not handoff['deadline_binding_required']
    assert len(handoff['cpu_requests']) == 14
    for item in handoff['cpu_requests']:
        request = c.read(c.authenticated(item['request']))
        assert request['deadline_unix'] == q['cpu_deadline_unix']
        assert item['status'] == 'pending_gpu_release'
    assert not any('evaluate-monitor' in s['command'] for s in r.steps)


@pytest.mark.parametrize('fault,match', [('bad-fit', 'Instrumentation'),
    ('missing-surface', 'freezes missing'), ('bad-hook-binding', 'Hook receipt')])
def test_failed_receipts_prevent_test_readers(tmp_path, fault, match):
    r, q = setup(tmp_path, fault=fault)
    with pytest.raises(ValueError, match=match):
        build(r, q).run()
    assert not any('-test-parent-reader-' in e for e in r.events)
    assert not (r.out / 'cpu_handoff.json').exists()
    assert r.state['gpu_workflow_complete'] is False


def test_child_failure_no_retry_preserves_requests_and_records(tmp_path):
    r, q = setup(tmp_path, fault='final-contracts')
    flow = build(r, q)
    with pytest.raises(RuntimeError, match='synthetic child'):
        flow.run()
    check = c.read(r.out / 'workflow.checkpoint.json')
    assert check['requests']['final-contracts']['status'] == 'failed'
    assert check['results']['development_freeze_barrier']
    assert check['index'] and check['captures']
    with pytest.raises(ValueError, match='already attempted'):
        flow.run()
    assert r.events.count('final-contracts') == 1


@pytest.mark.parametrize('change,match', [('hook', 'Required'), ('hash', 'SHA'), ('path', 'under delivered'), ('deadline', 'single absolute')])
def test_reject_bad_production_configuration_before_acquisition(tmp_path, change, match):
    r, q = setup(tmp_path)
    if change == 'hook':
        del q['hooks']['causal']
    elif change == 'hash':
        q['hooks']['causal']['script_sha256'] = '0' * 64
    elif change == 'path':
        q['hooks']['causal']['script'] = '/tmp/elsewhere.py'
    else:
        q['deadline_unix'] += 1
    with pytest.raises(ValueError, match=match):
        build(r, q)
    assert not r.events


def test_expired_deadline_starts_no_child(tmp_path):
    r, q = setup(tmp_path)
    r.deadline = q['deadline_unix'] = time.time() - 1
    with pytest.raises(TimeoutError):
        build(r, q).run()
    assert not r.events


def test_hook_modified_after_initial_validation_fails(tmp_path):
    r, q = setup(tmp_path)
    flow = build(r, q)
    (r.cwd / 'scripts/causal_hook.py').write_text('# changed\n')
    with pytest.raises(ValueError, match='source changed'):
        flow.run()
    assert 'hook-causal' not in r.events
    assert not (r.out / 'cpu_handoff.json').exists()
