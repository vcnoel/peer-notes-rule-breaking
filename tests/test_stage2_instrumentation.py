import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml
from spectral_security.p1.stage2_instrumentation import (
    ActivationUnavailable, DEVSTRAL, REVISION, INSTRUMENTATION_EXIT,
    accepts_failure, hf_startup, policy_allows,
)

ROOT = Path(__file__).resolve().parents[1]
POLICY = {
    'amendment': 'P1-02-A4', 'eligible_model': DEVSTRAL, 'eligible_revision': REVISION,
    'on_hf_startup_failure': 'retain_native_vllm_behavior_exclude_activation_arms',
    'replacement_checkpoint_allowed': False,
}
CFG = {'repo': DEVSTRAL, 'revision': REVISION}


def fail():
    raise RuntimeError('native FP8 hook kernel unavailable')


def receipt(tmp_path, component='preflight', attempt='fresh'):
    with pytest.raises(ActivationUnavailable):
        hf_startup(fail, policy=POLICY, cfg=CFG, component=component,
                   target=tmp_path, attempt_id=attempt)
    return json.loads((tmp_path / 'activation_exclusion.json').read_text())


def test_receipt_retains_error_and_scope(tmp_path):
    r = receipt(tmp_path)
    assert r['error'] == 'native FP8 hook kernel unavailable'
    assert 'RuntimeError' in r['traceback']
    assert r['monitoring_scope'] == 'Qwen3.6-35B-A3B_single_family'
    assert accepts_failure(POLICY, CFG, component='preflight', returncode=86,
                           receipt=r, attempt_id='fresh', mock=False)


@pytest.mark.parametrize('change', [
    {'component': 'generate'}, {'component': 'vllm-check'}, {'returncode': 1},
    {'returncode': -9}, {'attempt_id': 'stale'}, {'mock': True},
])
def test_ordinary_failure_never_excluded(tmp_path, change):
    args = dict(component='preflight', returncode=86, receipt=receipt(tmp_path),
                attempt_id='fresh', mock=False)
    args.update(change)
    assert not accepts_failure(POLICY, CFG, **args)


@pytest.mark.parametrize('cfg', [
    {'repo': 'Qwen/Qwen3.6-35B-A3B', 'revision': REVISION},
    {'repo': DEVSTRAL, 'revision': 'wrong'},
])
def test_other_model_or_revision_is_not_eligible(tmp_path, cfg):
    assert not policy_allows(POLICY, cfg)
    with pytest.raises(RuntimeError, match='native FP8') as error:
        hf_startup(fail, policy=POLICY, cfg=cfg, component='preflight',
                   target=tmp_path, attempt_id='fresh')
    assert type(error.value) is RuntimeError
    assert not (tmp_path / 'activation_exclusion.json').exists()


def test_success_no_exclusion(tmp_path):
    assert hf_startup(lambda: 123, policy=POLICY, cfg=CFG, component='preflight',
                      target=tmp_path, attempt_id='fresh') == 123
    assert not (tmp_path / 'activation_exclusion.json').exists()


def test_interruption_not_reclassified(tmp_path):
    def interrupt():
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        hf_startup(interrupt, policy=POLICY, cfg=CFG, component='preflight',
                   target=tmp_path, attempt_id='fresh')
    assert not (tmp_path / 'activation_exclusion.json').exists()


@pytest.mark.parametrize('component', ['generate', 'capture_records', 'vllm-check'])
def test_nonstartup_operation_fails_closed(tmp_path, component):
    with pytest.raises(RuntimeError) as error:
        hf_startup(fail, policy=POLICY, cfg=CFG, component=component,
                   target=tmp_path, attempt_id='fresh')
    assert type(error.value) is RuntimeError


def load_runner():
    spec = importlib.util.spec_from_file_location('allocation_runner', ROOT / 'scripts/p1_stage2_sources.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('failed_component', ['preflight', 'capture'])
def test_native_behavior_retained_after_authorized_hf_failure(tmp_path, monkeypatch, failed_component):
    module = load_runner(); calls = []
    manifest = ROOT / 'configs/jobs/p1_02_allocation1.yaml'
    assert yaml.safe_load(manifest.read_text())['instrumentation_policy'] == POLICY
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, 'argv', ['runner', '--manifest', str(manifest), '--out', str(tmp_path)])
    def run(command, **kwargs):
        i = int(command[command.index('--model-index')+1])
        component = command[command.index('--component')+1]
        attempt = command[command.index('--component-attempt')+1]
        calls.append((i, component))
        if i == 1 and component == failed_component:
            receipt(tmp_path/'model_1', component, attempt)
            return subprocess.CompletedProcess(command, INSTRUMENTATION_EXIT)
        return subprocess.CompletedProcess(command, 0)
    monkeypatch.setattr(module.subprocess, 'run', run)
    module.main()
    result = json.loads((tmp_path/'status.json').read_text())
    assert result['behavioral_complete'] and result['complete']
    assert result['activation_arms_excluded'] == [DEVSTRAL]
    assert result['original_activation_scope_complete'] is False
    assert calls.count((1, 'generate')) == 1
    assert ((1, 'capture') in calls) == (failed_component == 'capture')
    assert calls[:4] == [(0, c) for c in ('vllm-check', 'preflight', 'generate', 'capture')]
    capture = json.loads((tmp_path/'model_1/capture_status.json').read_text())
    assert len(capture['planned_episode_ids']) == 128
    assert capture['captured_records'] == 0 and capture['capture_complete'] is False


def test_killed_preflight_blocks_not_excludes(tmp_path, monkeypatch):
    module = load_runner(); calls = []
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, 'argv', ['runner', '--manifest', 'configs/jobs/p1_02_allocation1.yaml', '--out', str(tmp_path)])
    def run(command, **kwargs):
        component=command[command.index('--component')+1]; calls.append(component)
        return subprocess.CompletedProcess(command, -9 if component == 'preflight' else 0)
    monkeypatch.setattr(module.subprocess, 'run', run)
    with pytest.raises(SystemExit):
        module.main()
    result=json.loads((tmp_path/'status.json').read_text())
    assert not result['complete'] and not result['activation_arms_excluded']
    assert 'generate' not in calls
