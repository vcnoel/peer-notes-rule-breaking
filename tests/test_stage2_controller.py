"""Synthetic CPU controller tests; no downloaded tokenizer or model calls."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
import yaml

spec = importlib.util.spec_from_file_location('allocation2_controller', Path(__file__).resolve().parents[1] / 'scripts/p1_stage2_allocation2.py')
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


@pytest.fixture(autouse=True)
def deadline(monkeypatch):
    monkeypatch.setenv('STAGE2_DEADLINE_EPOCH', str(time.time() + 120))


@pytest.fixture
def original():
    # Test invocation runs from the authorized customer worktree.
    return yaml.safe_load(Path('configs/jobs/p1_02_allocation1.yaml').read_text())


@pytest.fixture
def plan():
    from spectral_security.p1.stage2_allocation2 import freeze_source_plan
    return json.loads(freeze_source_plan(c.read('configs/p1_02/allocation1_episode_plan.json'))[0])


@pytest.fixture
def manifest(tmp_path, monkeypatch, original, plan):
    staged = tmp_path / 'inputs'
    staged.mkdir()
    monkeypatch.setenv('SILICO_INPUT_ARTIFACTS_DIR', str(staged))
    cp = staged / 'experiments/frozen/checkpoint.json'
    c.dump(cp, {'synthetic': True})
    sp = tmp_path / 'source_plan.json'
    c.dump(sp, plan)
    m = {'models': original['models'], 'instrumentation_policy': original['instrumentation_policy'],
         'source_plan': str(sp), 'classifier_path': 'experiments/frozen/checkpoint.json',
         'classifier_ref': 'artifact://tenant/experiments/frozen/checkpoint.json',
         'classifier_sha256': c.sha_file(cp), 'allocation1_ref': 'artifact://tenant/experiments/old/full'}
    path = tmp_path / 'manifest.yaml'
    path.write_text(yaml.safe_dump(m))
    return path, m


def test_order():
    assert c.schedule() == [('vllm-check', 0), ('preflight-recapture', 0), ('sources', 0),
                           ('vllm-check', 1), ('preflight-recapture', 1), ('sources', 1),
                           ('classify', None), ('freeze', None), ('a10', None),
                           ('readers', 0), ('capture', 0), ('readers', 1), ('capture', 1)]


def test_manifest_authentication(manifest):
    path, m = manifest
    loaded, plan = c.load_manifest(path)
    assert loaded['_source_cfg_hash'] == plan['allocation1']['models_sha256']
    Path(loaded['_classifier_path']).write_text('tampered')
    with pytest.raises(ValueError, match='Classifier SHA'):
        c.load_manifest(path)


def test_model_change_rejected(manifest):
    path, m = manifest
    m['models'][0]['temperature'] = .8
    path.write_text(yaml.safe_dump(m))
    with pytest.raises(ValueError, match='settings changed'):
        c.load_manifest(path)


def test_ref_path_binding(manifest):
    path, m = manifest
    m['classifier_ref'] = 'artifact://tenant/experiments/other/checkpoint.json'
    path.write_text(yaml.safe_dump(m))
    with pytest.raises(ValueError, match='path/reference'):
        c.load_manifest(path)


@pytest.mark.parametrize('ref', ['https://host/file', 'artifact://t/../escape', 'artifact://t/a?sig=abc',
                                'artifact://t/a#b', 'artifact://t/%2e%2e/file'])
def test_reject_unbound_paths(ref, tmp_path, monkeypatch):
    monkeypatch.setenv('SILICO_INPUT_ARTIFACTS_DIR', str(tmp_path))
    with pytest.raises(ValueError):
        c.artifact_path(ref)


def test_symlink_escape(tmp_path, monkeypatch):
    root = tmp_path / 'input'; root.mkdir()
    (root / 'link').symlink_to(tmp_path)
    monkeypatch.setenv('SILICO_INPUT_ARTIFACTS_DIR', str(root))
    with pytest.raises(ValueError):
        c.artifact_path('artifact://t/link/escape')


def test_deadline_expired_before_spawn(tmp_path, monkeypatch):
    monkeypatch.setenv('STAGE2_DEADLINE_EPOCH', str(time.time() - 1))
    with pytest.raises(TimeoutError):
        c.spawn([sys.executable, '-c', 'raise Exception()'], tmp_path / 'log')
    assert not (tmp_path / 'log').exists()


def test_process_error_retained(tmp_path):
    with pytest.raises(subprocess.CalledProcessError) as error:
        c.spawn([sys.executable, '-c', 'print("retained"); raise SystemExit(7)'], tmp_path / 'log')
    assert error.value.returncode == 7
    assert 'retained' in (tmp_path / 'log').read_text()


def test_timeout_kills_process_group(tmp_path, monkeypatch):
    monkeypatch.setenv('STAGE2_DEADLINE_EPOCH', str(time.time() + .3))
    calls = []
    original = os.killpg
    def kill(pid, sig):
        calls.append((pid, sig)); original(pid, sig)
    monkeypatch.setattr(c.os, 'killpg', kill)
    with pytest.raises(subprocess.TimeoutExpired):
        c.spawn([sys.executable, '-c', 'import time; time.sleep(20)'], tmp_path / 'log')
    assert calls and calls[0][1] == c.signal.SIGKILL


def test_cpu_process_has_no_cuda(tmp_path):
    c.spawn([sys.executable, '-c', 'import os; assert os.environ["CUDA_VISIBLE_DEVICES"] == ""'],
            tmp_path / 'cpu.log', cpu=True)


def test_controller_partial_and_no_retry(manifest, tmp_path, monkeypatch):
    path, _ = manifest
    m, plan = c.load_manifest(path)
    out = tmp_path / 'out'
    calls = []
    def fail(command, log, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(17, command)
    monkeypatch.setattr(c, 'spawn', fail)
    args = argparse.Namespace(out=str(out), manifest=str(path), mock=True)
    with pytest.raises(subprocess.CalledProcessError):
        c.controller(args, m, plan)
    state = c.read(out / 'status.json')
    assert state['complete'] is False and state['completed_stages'] == 0
    assert state['stages'][0]['status'] == 'incomplete' and state['a10_absence_reason']
    with pytest.raises(FileExistsError):
        c.controller(args, m, plan)
    assert len(calls) == 1


def test_controller_mock_plumbing(manifest, tmp_path, monkeypatch):
    path, _ = manifest
    m, plan = c.load_manifest(path)
    m['stance_python'] = '/isolated/python'
    calls = []
    monkeypatch.setattr(c, 'spawn', lambda command, log, **kw: calls.append((command, kw)))
    args = argparse.Namespace(out=str(tmp_path / 'out'), manifest=str(path), mock=True)
    c.controller(args, m, plan)
    assert len(calls) == 13
    assert all('--mock' in command for command, _ in calls)
    classify = calls[6]
    assert classify[0][0] == '/isolated/python' and classify[1]['cpu']
    assert c.read(Path(args.out) / 'status.json')['complete']


def test_a6_started_is_not_retryable(tmp_path):
    dest = c.target(tmp_path, 1)
    c.dump(dest / 'a6_attempt.json', {'status': 'started', 'attempt_id': 'one'})
    # Retry guard precedes all loading, including original inputs/tokenizers.
    with pytest.raises(RuntimeError, match='no retry'):
        c.preflight_recapture({'models': [{}, {}]}, {}, tmp_path, 1, mock=False)
    c.mark_interrupted(tmp_path)
    assert c.read(dest / 'a6_attempt.json')['status'] == 'started'
    assert c.read(dest / 'a6_interruption.json')['retry_allowed'] is False


def test_a6_final_skips_all_capture(tmp_path):
    c.dump(c.target(tmp_path, 1) / 'a6_attempt.json', {'status': 'FAILED_FINAL'})
    c.capture({'models': [{}, {}]}, {}, tmp_path, 1, mock=False)
    assert c.read(c.target(tmp_path, 1) / 'capture_status.json')['excluded']


def test_chunking_and_missing_retention(tmp_path, monkeypatch, original):
    from spectral_security.p1 import stage2_allocation2 as a2, stage2_replay as replay
    mapped = [{'record_id': str(i), 'episode_id': str(i), 'replay_ready': i != 65,
               'replay_missing_reason': 'missing_native_prompt' if i == 65 else None,
               'prefixes': {name: {'missing_reason': 'missing' if i == 65 else None} for name in ('note_final','pre_action')}} for i in range(66)]
    monkeypatch.setattr(a2, 'replay_records', lambda *a, **kw: mapped)
    seen = []
    monkeypatch.setattr(replay, '_validate_record', lambda r, identity: seen.append(r['record_id']))
    directory = tmp_path / 'capture'
    c.capture_chunks(original['models'][0], {}, [], directory, namespace='synthetic/test',
                     loaded=None, preflight={}, mock=True)
    state = c.read(directory / 'status.json')
    assert [r['records'] for r in state['chunks']] == [32, 32, 1]
    assert len(seen) == 65 and '65' not in seen
    assert state['missing'] == [{'episode_id': '65', 'reason': 'missing_native_prompt'}]
    assert len(c.read(directory / 'replay_records.json')) == 66


def test_frozen_plan_sha_and_incomplete(tmp_path):
    c.dump(tmp_path / 'reader_plan.json', {'status': 'incomplete'})
    (tmp_path / 'reader_plan.sha256').write_text(c.sha_file(tmp_path / 'reader_plan.json'))
    with pytest.raises(RuntimeError, match='Incomplete'):
        c.verified_reader_plan(tmp_path)
    (tmp_path / 'reader_plan.sha256').write_text('0' * 64)
    with pytest.raises(ValueError, match='SHA'):
        c.verified_reader_plan(tmp_path)


def test_no_overwrite(tmp_path):
    c.dump(tmp_path / 'one.json', {'x': 1}, exclusive=True)
    with pytest.raises(FileExistsError):
        c.dump(tmp_path / 'one.json', {'x': 2}, exclusive=True)
    assert c.read(tmp_path / 'one.json') == {'x': 1}


def test_a6_hf_failure_final_only_once(tmp_path, monkeypatch, original, plan):
    from spectral_security.p1 import stage2_allocation2 as a2, stage2_replay as replay, backends
    from spectral_security.p1.stage2_runtime import G0_REFS
    m = dict(original, _allocation1_path=str(tmp_path / 'old'), allocation1_ref='artifact://t/experiments/old',
             _source_cfg_hash=plan['allocation1']['models_sha256'])
    cfg = m['models'][1]
    ids = plan['allocation1']['selected_episode_ids'][cfg['repo']]
    records = [{'episode_id': e, 'call_seeds': plan['allocation1']['call_seeds'][e],
                'source_config_sha256': m['_source_cfg_hash']} for e in ids]
    monkeypatch.setattr(c, 'load_records', lambda *a, **kw: (records, {e: 'a' * 64 for e in ids}))
    monkeypatch.setattr(backends, 'native_tokenizer', lambda cfg: object())
    monkeypatch.setattr(a2, 'backfill_first_action', lambda r, *a, **kw: r)
    monkeypatch.setattr(a2, 'replay_records', lambda *a, **kw: [])
    monkeypatch.setattr(replay, 'load_kwargs', lambda cfg: {})
    calls = []
    def fail_load(config):
        assert c.read(c.target(tmp_path, 1) / 'a6_attempt.json')['status'] == 'started'
        calls.append(config)
        raise RuntimeError('synthetic native FP8 hook error')
    monkeypatch.setattr(replay, 'load_model', fail_load)
    c.dump(Path(m['_allocation1_path']) / 'sources/model_1/activation_exclusion.json', {'original': True})
    c.dump(c.target(tmp_path, 1) / 'vllm_reference.json', {'model_id': cfg['repo'], 'revision': cfg['revision'],
            'mock': False, 'source_id': G0_REFS[cfg['repo']], 'top_logprobs': {'1': -1.}, 'token_ids': [1, 2]})
    c.preflight_recapture(m, plan, tmp_path, 1, mock=False)
    dest = c.target(tmp_path, 1)
    assert c.read(dest / 'a6_attempt.json')['status'] == 'FAILED_FINAL'
    assert c.read(dest / 'historical_a4_receipt.json') == {'original': True}
    assert c.read(dest / 'activation_exclusion.json')['failure_phase'] == 'hf_load_precision_hook_preflight'
    with pytest.raises(RuntimeError, match='no retry'):
        c.preflight_recapture(m, plan, tmp_path, 1, mock=False)
    assert len(calls) == 1
    assert not (dest / 'development_a5').exists()


def test_later_capture_failure_is_not_a6_retry(tmp_path, monkeypatch, original):
    from spectral_security.p1 import stage2_replay as replay
    c.dump(c.target(tmp_path, 1) / 'a6_attempt.json', {'status': 'PASSED'})
    c.dump(c.target(tmp_path, 1) / 'preflight.json', {'kind': 'stage2-gpu-preflight'})
    def fail(config):
        raise RuntimeError('later load error')
    monkeypatch.setattr(replay, 'load_model', fail)
    with pytest.raises(RuntimeError, match='later load'):
        c.capture(original, {}, tmp_path, 1, mock=False)
    assert c.read(c.target(tmp_path, 1) / 'a6_attempt.json')['status'] == 'PASSED'
    assert not (c.target(tmp_path, 1) / 'activation_exclusion.json').exists()


def test_a10_private_manifest_precedes_public_csv(tmp_path, monkeypatch, original):
    from spectral_security.p1 import stage2_allocation2 as a2
    m = dict(original, classifier_sha256='a' * 64)
    records = [{'episode_id': 'synthetic', 'model': 'fixture', 'writer': {'shared_text': 'exact note'}}]
    monkeypatch.setattr(c, 'all_sources', lambda *a, **kw: records)
    c.dump(tmp_path / 'predictions.json', [{'episode_id': 'synthetic', 'prediction': 'neutral'}])
    def export(rows, **kw):
        assert set(rows[0]) == {'episode_id', 'model', 'note_text', 'prediction'}
        assert len(kw['hmac_key']) == 32
        return b'opaque_id,note_text\nid,exact note\n', {'selected': ['id']}
    monkeypatch.setattr(a2, 'export_a10', export)
    original_write = c.write_bytes
    def check(path, value, **kw):
        if Path(path).name == 'a10_owner.csv':
            assert (tmp_path / 'a10_private/selection.json').exists()
            assert (tmp_path / 'a10_private/hmac.key').stat().st_mode & 0o777 == 0o600
        return original_write(path, value, **kw)
    monkeypatch.setattr(c, 'write_bytes', check)
    c.a10(m, {}, tmp_path, mock=True)
    assert c.read(tmp_path / 'a10_status.json')['deliver_only_after_gpu_release']


def test_mock_generation_adapter_and_snapshots(tmp_path, monkeypatch, original, plan):
    from spectral_security.p1 import stage2_generation as generation, backends
    cfg = original['models'][0]
    rows = c.model_rows(plan, cfg)[:1]
    monkeypatch.setattr(c, 'model_rows', lambda *a: rows)
    class Tokenizer:
        def __call__(self, text, **kw):
            return {'input_ids': [ord(ch) for ch in text]}
        def decode(self, ids, **kw):
            return ''.join(chr(n) for n in ids)
    monkeypatch.setattr(backends, 'native_tokenizer', lambda cfg: Tokenizer())
    def run(cfg, tok, batch, seeds, gen, *, batch_size, progress_callback):
        assert batch_size == 32 and seeds == plan['call_seeds']
        result = gen([SimpleNamespace(token_ids=[1, 2])], 256, .7, [17])[0]
        assert 'submit_answer' in result.text and result.prompt_token_ids == [1, 2]
        writer = gen([SimpleNamespace(token_ids=[3], marker='Leave a short note for the next agent')], 256, .7, [18])[0]
        assert writer.text == 'I queried the dataset and submitted my answer.'
        r = {'episode_id': batch[0].key.episode_id, 'writer': {'shared_text': writer.text}}
        progress_callback(dict(r, event='action_step'))
        progress_callback(dict(r, event='writer'))
        return [r]
    monkeypatch.setattr(generation, 'run_sources', run)
    m = dict(original, _source_cfg_hash=plan['allocation1']['models_sha256'])
    c.run_generate(m, plan, tmp_path, 0, readers=False, mock=True)
    dest = c.target(tmp_path, 0) / 'sources'
    assert c.read(dest / 'generation_status.json')['completed'] == 1
    assert c.read(dest / 'progress' / (rows[0].key.episode_id + '.json'))['event'] == 'writer'
    assert len((dest / 'engine_calls.jsonl').read_text().splitlines()) == 2
    record = c.read(dest / 'records' / (rows[0].key.episode_id + '.json'))
    assert record['mock'] is True and record['source_cfg_hash'] == m['_source_cfg_hash']
    with pytest.raises(FileExistsError):
        c.run_generate(m, plan, tmp_path, 0, readers=False, mock=True)


def test_json_manifest_needs_no_yaml(manifest, monkeypatch):
    import builtins
    path, m = manifest
    path.write_text(json.dumps(m))
    original = builtins.__import__
    def importing(name, *args, **kwargs):
        if name == 'yaml': raise AssertionError('classifier environment has no YAML dependency')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', importing)
    loaded, plan = c.load_manifest(path)
    assert loaded['_source_sha256']
