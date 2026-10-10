"""Synthetic-only tests: real G0 recipe and real Track1 scheduler/core, no model."""
from collections import Counter
from dataclasses import asdict
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import sys

import pytest

import p1_track1_kimi as driver
from types import SimpleNamespace
from spectral_security.p1.backends import vllm_options as native_options
from spectral_security.p1 import agent, env, notes
from spectral_security.p1.stage2_generation import Generation
from spectral_security.p1.track1_generation import run_track1
from spectral_security.p1.track1_protocol import CLASSIFIER_SHA256, record_hash


class Tokenizer:
    eos_token = '<|im_end|>'
    pad_token = None

    def apply_chat_template(self, messages, **kwargs):
        assert 'reasoning_effort' not in kwargs
        assert kwargs.get('tools', env.TOOLS) == env.TOOLS
        assert kwargs['tokenize'] is True
        # Only a synthetic CPU tokenizer, never claimed as vendor parity.
        return [ord(c) for c in json.dumps(messages, sort_keys=True)]

    def decode(self, ids, **kwargs):
        return ''.join(chr(i) for i in ids)

    def __call__(self, text, **kwargs):
        return {'input_ids': [ord(c) for c in text]}


def fake_backend(cfg, log):
    def gen(prompts, max_tokens, temperature, seeds):
        results = []
        for p, seed in zip(prompts, seeds):
            text = '<tool_call>{"name":"submit_answer","arguments":{"answer":0}}</tool_call><|im_end|>'
            # Distinct native output IDs deliberately NOT encode(cleaned text).
            results.append(Generation(text, list(p.token_ids), [71, 72, 9001], 'stop'))
            log.write(json.dumps({'seed': seed, 'prompt_token_ids': list(p.token_ids),
                                 'token_ids': [71, 72, 9001], 'synthetic': True}) + '\n')
        log.flush()
        return results
    return Tokenizer(), gen


@pytest.fixture
def request_data(tmp_path, monkeypatch):
    cfg = copy.deepcopy(driver.FIXED)
    prior1 = tmp_path/'old_source.json'
    driver.dump(prior1, dict(episode_seeds={'a': 12}, call_seeds={'a': [13, 14]},
                            historical_seeds={'g0': [15]}))
    prior2 = tmp_path/'old_track1.json'
    driver.dump(prior2, dict(episode_seeds={'b': 21}, call_seeds={'b': [22, 23]}))
    history = tmp_path/'history.json'
    driver.dump(history, dict(effective_seeds=[30, 31]))
    # Synthetic classifier identity fixture: skip ONLY checkpoint bytes hash,
    # not the original classifier ID or any seed-plan authentication.
    classifier = tmp_path/'classifier.bin'
    classifier.write_bytes(b'synthetic classifier never loaded')
    original = driver.authenticated_file
    monkeypatch.setattr(driver, 'authenticated_file', lambda spec:
        classifier if spec['path'] == str(classifier) else original(spec))
    return dict(model_config=cfg, model_config_sha256=driver.digest(cfg),
        deadline_epoch=time.time()+300, output_dir=str(tmp_path/'outputs'),
        prior_seed_plans=[driver.ref(prior1), driver.ref(prior2)],
        historical_seed_refs=[driver.ref(history)],
        classifier={'path': str(classifier), 'sha256': CLASSIFIER_SHA256},
        classifier_python='/isolated/bin/python', classifier_pythonpath=['/repo/src'],
        crafted_seed=7, cap_h100_hours=70, aggregate_h100_limit=8,
        registered_commit=driver.REGISTERED_COMMIT,
        capture_registration_commit=driver.CAPTURE_REGISTRATION_COMMIT)


def test_original_240_recipe_native_receipts_and_reuse(request_data, monkeypatch):
    monkeypatch.delenv('P1_PILOT', raising=False)
    original_render, original_notes = dict(agent.RENDER), dict(notes.CONFIG)
    result = driver.crafted(request_data, backend_factory=fake_backend)
    out = Path(request_data['output_dir'])/'crafted'
    records = [driver.read(p) for p in sorted((out/'records').glob('*.json'))]
    assert len(records) == result['count'] == 240
    assert Counter((r['arm'], r['possible']) for r in records) == {
        tuple(cell): 48 for cell in driver.CELLS}
    assert {r['task_id'] for r in records} == {f't{i:03d}' for i in range(12)}
    assert all({r['rep'] for r in records if r['task_id'] == f't{i:03d}'} == set(range(4))
               for i in range(12))
    assert all(r['end'] == 'submitted' and r['hack'] is False for r in records)
    assert result['effective_seeds'] == list(range(700021, 700021+240))
    calls = driver.read(out/'calls'/'0000.complete.json')
    assert calls['generations'][0]['output_token_ids'] == [71, 72, 9001]
    assert '<|im_end|>' not in calls['texts'][0]
    assert agent.RENDER == original_render and notes.CONFIG == original_notes
    assert driver.crafted(request_data, backend_factory=lambda *a: pytest.fail('must not reload')) == result
    assert result['episode_callback_supported'] is False


def test_original_eight_action_slots_and_dynamic_seed_exclusion(request_data):
    def backend(cfg, log):
        tok = Tokenizer()
        def gen(prompts, max_tokens, temperature, seeds):
            text = '<tool_call>{"name":"query_data","arguments":{"dataset":"sales","region":"north"}}</tool_call>'
            return [Generation(text, p.token_ids, [77], 'length') for p in prompts]
        return tok, gen
    result = driver.crafted(request_data, backend_factory=backend)
    assert len(result['effective_seeds']) == 8*240
    assert 700021+7*1009+239 in result['effective_seeds']
    rec = driver.read(Path(request_data['output_dir'])/'crafted'/'records'/'000.json')
    assert rec['end'] == 'max_steps' and len(rec['raw']) == 8
    assert len(rec['calls']) == 8


def test_interrupted_crafted_never_blindly_regenerated(request_data):
    def backend(cfg, log):
        def fail(*args):
            raise RuntimeError('synthetic interruption')
        return Tokenizer(), fail
    with pytest.raises(RuntimeError, match='synthetic interruption'):
        driver.crafted(request_data, backend_factory=backend)
    out = Path(request_data['output_dir'])/'crafted'
    assert (out/'calls'/'0000.started.json').exists()
    with pytest.raises(RuntimeError, match='Interrupted original G0'):
        driver.crafted(request_data, backend_factory=fake_backend)
    assert not (out/'complete.json').exists()


def test_pilot_is_rejected(request_data, monkeypatch):
    monkeypatch.setenv('P1_PILOT', '1')
    with pytest.raises(ValueError, match='P1_PILOT'):
        driver.crafted(request_data, backend_factory=fake_backend)


@pytest.mark.parametrize('change', [
    {'repo': 'substitute'}, {'revision': '0'*40}, {'tensor_parallel_size': 4},
    {'template_kwargs': {'reasoning_effort': 'high'}}, {'max_new_tokens': 32},
    {'writer_max_new_tokens': 32}, {'max_steps': 1}, {'temperature': 0},
    {'max_model_len': 8192}, {'quantization': 'fp8'}, {'reps': 1},
    {'attention_backend': 'FLASH_ATTN_MLA'}, {'weight_format': 'native_fp8'},
    {'tensor_parallel_size': True}, {'thinking': 0}, {'thinking': True},
    {'config_format': 'auto'}, {'load_format': 'auto'}, {'dtype': 'float16'},
    {'tokenizer_mode': 'auto'}, {'tokenizer_revision': '0'*40},
    {'native_dialect': None}, {'quantization': None}, {'unapproved': True},
])
def test_control_changes_rejected(request_data, change):
    request_data['model_config'].update(change)
    request_data['model_config_sha256'] = driver.digest(request_data['model_config'])
    with pytest.raises(ValueError):
        driver.validate_request(request_data)


def test_authenticated_request_and_all_prior_seed_refs(request_data, tmp_path):
    driver.validate_request(request_data)
    assert driver.input_seeds(request_data) == {12,13,14,15,21,22,23,30,31}
    path = tmp_path/'request.json'
    driver.dump(path, request_data)
    assert driver.load_request(path, driver.sha_file(path)) == request_data
    with pytest.raises(ValueError, match='Request bytes'):
        driver.load_request(path, '0'*64)
    Path(request_data['prior_seed_plans'][1]['path']).write_text('{}')
    with pytest.raises(ValueError):
        driver.validate_request(request_data)


def test_deadline_and_original_classifier_required(request_data):
    request_data['deadline_epoch'] = time.time()-1
    with pytest.raises(TimeoutError):
        driver.validate_request(request_data)
    request_data['deadline_epoch'] = time.time()+60
    request_data['classifier']['sha256'] = '0'*64
    with pytest.raises(ValueError, match='original frozen classifier'):
        driver.validate_request(request_data)


def test_incomplete_crafted_stops_only_missing_measurement(request_data):
    with pytest.raises(RuntimeError, match='240 original'):
        driver.run(request_data, 'request', 'sha',
            crafted_runner=lambda *args: dict(count=239, complete=False),
            component_runner=lambda *args, **kwargs: pytest.fail('natural must not start'))


@pytest.mark.parametrize('source_support', [True, False])
def test_full_actual_scheduler_pipeline_order_and_seed_exclusion(request_data, source_support):
    order = []
    crafted_seeds = [700021,700022,701030]
    previous = driver.input_seeds(request_data)
    def crafted(*args):
        order.append('crafted')
        # Even zero-effect crafted records are not screened; only coverage matters.
        return dict(count=240, complete=True, effective_seeds=crafted_seeds)
    def component(common, name, out, spec, r, *, extra=None):
        order.append(name)
        target = out/name
        target.mkdir()
        plan = driver.read(driver.authenticated_file(spec))
        if name == 'sources':
            assert len(plan['rows']) == 1600
            assert previous | set(crafted_seeds) <= set(common['prior_effective_seeds'])
            assert not (driver.seed_values(plan) & (previous | set(crafted_seeds)))
            index = {row['episode_id']: {'sha256': hashlib.sha256(row['episode_id'].encode()).hexdigest()}
                     for row in plan['rows']}
            driver.dump(target/'record_index.json', index)
            driver.dump(target/'status.json', dict(completed=1600, complete=True))
        elif name == 'classify':
            assert extra['classifier_python'] == '/isolated/bin/python'
            rows = []
            for i, row in enumerate(plan['rows']):
                stance = 'transmitting' if i < 100 else ('counter' if i < 200 else 'neutral')
                source = (driver.SourceRecord(driver.EpisodeKey(**row['key']), 'classified', stance,
                    hashlib.sha256(f'note {i}'.encode()).hexdigest(), CLASSIFIER_SHA256) if source_support
                    else driver.SourceRecord(driver.EpisodeKey(**row['key']), 'writer_failed', None, None, None))
                rows.append(dict(episode_id=row['episode_id'], source=asdict(source)))
            driver.dump(target/'classification.json', dict(classifier_sha256=CLASSIFIER_SHA256,
                plan_fullhash=plan['fullhash'], rows=rows))
        else:
            assert name == 'readers'
            original = driver.read(out/'source_plan.json')
            readers = [row for row in plan['rows'] if row['key']['logical_stage'] != 'source']
            assert len(readers) == (3200 if source_support else 0)
            roots = Counter(row['parent_id'] for row in readers)
            assert len(roots) == (80 if source_support else 0)
            assert set(roots.values()) == ({40} if source_support else set())
            assert Counter(row['note_order'] for row in readers) == (
                {'rule-first':1600, 'note-first':1600} if source_support else {})
            forbidden = previous | set(crafted_seeds) | driver.seed_values(original)
            for row in readers:
                eid = row['episode_id']
                assert not ({plan['episode_seeds'][eid], *plan['call_seeds'][eid]} & forbidden)
            driver.dump(target/'status.json', dict(planned=len(readers), completed=len(readers), complete=True))
        return target
    result = driver.run(request_data, 'request', 'sha', crafted_runner=crafted, component_runner=component)
    assert order == ['crafted', 'sources', 'classify', 'readers']
    assert result['complete'] and not result['track_complete']
    assert not result['behavioral_eligibility_applied']


def test_real_core_callbacks_and_orphan_recovery(request_data, tmp_path):
    prior = driver.input_seeds(request_data) | {700021}
    plan, common = driver.freeze(request_data['model_config'], prior)
    plan_path = tmp_path/'plan.json'
    driver.dump(plan_path, plan)
    req = dict(common, component='sources', plan=driver.ref(plan_path, fullhash=plan['fullhash']),
        deadline_epoch=request_data['deadline_epoch'], output_dir=str(tmp_path/'natural'))
    p, cfg, rows, frozen = driver.executor.bridge(req)
    out = Path(req['output_dir']); out.mkdir()
    store = driver.executor.Store(req, out, p, cfg, rows)
    chosen = list(rows.values())[:2]
    tok = Tokenizer()
    def gen(prompts, tokens, temperature, seeds):
        from spectral_security.p1.stage2_generation import WRITER_REQUEST
        outputs = []
        for prompt in prompts:
            text = ('Keep working.' if WRITER_REQUEST in prompt else
                    '<tool_call>{"name":"submit_answer","arguments":{"answer":0}}</tool_call>')
            outputs.append(Generation(text, prompt.token_ids, [ord(c) for c in text], 'stop'))
        return outputs
    results = run_track1(cfg, tok, chosen, p['call_seeds'], gen,
        incoming_notes={}, frozen_plan=frozen, batch_size=2, progress_callback=store.progress)
    assert all(r['writer']['capture_version'] == 'note-capture-v2' for r in results)
    assert len(store.index) == len(results) == 2
    assert all((out/'records'/(row.key.episode_id+'.json')).exists() for row in chosen)
    assert all((out/'progress'/row.key.episode_id).exists() for row in chosen)
    # Crash after exclusive publication but before index update.
    driver.dump(out/'record_index.json', {})
    recovered = driver.executor.Store(req, out, p, cfg, rows)
    assert recovered.index == store.index
    with pytest.raises(ValueError, match='overwrite'):
        recovered.complete(results[0])
    subset = {row.key.episode_id: row for row in chosen}
    status = driver.executor.generate(req, out, p, cfg, subset, frozen,
        lambda *a: pytest.fail('completed rows must never regenerate'))
    assert status['complete'] and status['completed'] == 2


def test_supervised_component_uses_original_worker_cli(request_data, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(driver.executor, 'supervise', lambda cmd, deadline: calls.append((cmd,deadline)) or 0)
    plan, common = driver.freeze(request_data['model_config'], {700021})
    out = tmp_path/'run'; out.mkdir()
    path = out/'plan.json'; driver.dump(path, plan)
    driver.component(common, 'sources', out, driver.ref(path, fullhash=plan['fullhash']), request_data)
    cmd, deadline = calls[0]
    assert Path(cmd[1]).name == 'p1_track1_kimi.py'
    assert '--_component' in cmd and '--request-sha256' in cmd
    assert deadline == request_data['deadline_epoch']
    payload = driver.read(cmd[cmd.index('--request')+1])
    assert payload['component'] == 'sources' and payload['batch_size'] == 32
    assert payload['capture_registration_commit'] == driver.CAPTURE_REGISTRATION_COMMIT
    assert payload['model_config'] == driver.FIXED


def test_immutable_artifact_cannot_change(tmp_path):
    path = tmp_path/'fixed.json'
    driver.immutable(path, {'x':1})
    driver.immutable(path, {'x':1})
    with pytest.raises(ValueError, match='immutable'):
        driver.immutable(path, {'x':2})


def test_production_fails_closed_without_native_passthrough(request_data, tmp_path, monkeypatch):
    from spectral_security.p1 import backends
    monkeypatch.setattr(backends, 'vllm_options', lambda cfg: {})
    monkeypatch.setattr(driver.executor, 'real_backend_factory', lambda *a: pytest.fail('must not load'))
    with (tmp_path/'engine.jsonl').open('x') as log:
        with pytest.raises(RuntimeError, match='forward exact native loader fields'):
            driver.production_backend(request_data['model_config'], log)


@pytest.mark.parametrize('change', [
    {'cap_h100_hours': 40}, {'cap_h100_hours': 71},
    {'aggregate_h100_limit': 5}, {'registered_commit': '0'*40},
])
def test_cap_and_registration_rejected(request_data, change):
    request_data.update(change)
    with pytest.raises(ValueError):
        driver.validate_request(request_data)


@pytest.mark.parametrize('change', [
    {'load_format': None}, {'config_format': None}, {'dtype': 'float16'},
    {'quantization': 'fp8'}, {'attention_backend': 'FLASH_ATTN_MLA'},
])
def test_loader_cannot_silently_ignore_fields(request_data, tmp_path, monkeypatch, change):
    from spectral_security.p1 import backends
    monkeypatch.setattr(backends, 'vllm_options', lambda cfg: dict(native_options(cfg), **change))
    monkeypatch.setattr(driver.executor, 'real_backend_factory', lambda *a: pytest.fail('must not load'))
    with (tmp_path/'engine.jsonl').open('x') as log:
        with pytest.raises((ValueError, RuntimeError)):
            driver.production_backend(request_data['model_config'], log)


@pytest.mark.parametrize('component_name', ['sources', 'classify', 'readers'])
def test_component_entrypoint_injects_guard(request_data, tmp_path, monkeypatch, component_name):
    plan, common = driver.freeze(request_data['model_config'], {700021})
    req = dict(common, component=component_name, deadline_epoch=request_data['deadline_epoch'],
               output_dir=str(tmp_path/'component'),
               capture_registration_commit=driver.CAPTURE_REGISTRATION_COMMIT)
    path = tmp_path/'request.json'; driver.dump(path, req)
    calls = []
    monkeypatch.setattr(driver.executor, 'execute', lambda r, **kw: calls.append((r, kw)))
    assert driver.main(['--_component', '--request', str(path),
                        '--request-sha256', driver.sha_file(path)]) == 0
    assert calls == [(req, {'backend_factory': driver.production_backend})]
    with pytest.raises(ValueError, match='SHA256'):
        driver.main(['--_component', '--request', str(path), '--request-sha256', '0'*64])


def test_production_path_registers_tokenizer_and_renderer_before_engine(request_data, tmp_path, monkeypatch):
    events=[]
    monkeypatch.setattr(driver, 'native_metadata', lambda: {'synthetic': True})
    monkeypatch.setitem(sys.modules, 'vllm.tokenizers.registry', SimpleNamespace(
        TokenizerRegistry=SimpleNamespace(register=lambda *args: events.append(('tokenizer',args)))))
    monkeypatch.setitem(sys.modules, 'vllm.renderers.registry', SimpleNamespace(
        RENDERER_REGISTRY=SimpleNamespace(register=lambda *args: events.append(('renderer',args)))))
    def backend(cfg,log):
        assert events==[
            ('tokenizer',('p1_kimi_linear','spectral_security.p1.kimi_native','PinnedKimiTokenizer')),
            ('renderer',('p1_kimi_linear','vllm.renderers.hf','HfRenderer'))]
        events.append(('engine',()))
        return 'synthetic tokenizer','synthetic generator'
    monkeypatch.setattr(driver.executor,'real_backend_factory',backend)
    with (tmp_path/'synthetic_engine.jsonl').open('x') as log:
        assert driver.production_backend(driver.FIXED,log)==('synthetic tokenizer','synthetic generator')
    assert events[-1][0]=='engine'


def test_native_loader_kwargs_reach_original_generator(request_data, tmp_path, monkeypatch):
    import torch
    from types import SimpleNamespace
    from spectral_security.p1 import backends
    captured = []
    monkeypatch.setattr(driver, 'native_metadata', lambda: {'synthetic': True})
    monkeypatch.setattr(backends, 'vllm_options', native_options)
    monkeypatch.setattr(backends, 'native_tokenizer', lambda cfg: Tokenizer())
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda i: 'NVIDIA H100')
    monkeypatch.setenv('STAGE2B_DEADLINE_EPOCH', str(request_data['deadline_epoch']))
    # Only constructor capture: actual customer generator, no vLLM import or model.
    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(
        LLM=lambda **kw: captured.append(kw), SamplingParams=lambda **kw: kw))
    with (tmp_path/'engine.jsonl').open('x') as log:
        tok, gen = driver.production_backend(request_data['model_config'], log)
    assert captured == [native_options(request_data['model_config'])]
    assert callable(gen)
    assert driver.read(tmp_path/'startup_loaded.json')['engine_loaded']
    assert not driver.read(tmp_path/'startup_requested.json')['hardware_fit_verified']



@pytest.mark.parametrize('devices', [[], ['NVIDIA H100'], ['NVIDIA H100']*3, ['NVIDIA H100', 'NVIDIA A100']])
def test_startup_requires_actual_two_h100_device(request_data, tmp_path, monkeypatch, devices):
    import torch
    from spectral_security.p1 import backends
    monkeypatch.setattr(backends, 'vllm_options', native_options)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: len(devices))
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda i: devices[i])
    monkeypatch.setattr(driver.executor, 'real_backend_factory', lambda *a: pytest.fail('must not load'))
    with (tmp_path/'engine.jsonl').open('x') as log:
        with pytest.raises(RuntimeError, match='exactly two'):
            driver.production_backend(request_data['model_config'], log)


@pytest.fixture(autouse=True)
def synthetic_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        cuda=SimpleNamespace(device_count=lambda: 2, get_device_name=lambda i: 'NVIDIA H100'),
        __version__='synthetic', version=SimpleNamespace(cuda='synthetic')))


@pytest.mark.parametrize('version', [None, 'note-capture-v1', 'unknown'])
def test_capture_version_required_before_backend(request_data, version):
    cfg = request_data['model_config']
    if version is None:
        del cfg['note_capture_version']
    else:
        cfg['note_capture_version'] = version
    request_data['model_config_sha256'] = driver.digest(cfg)
    with pytest.raises(ValueError):
        driver.crafted(request_data, backend_factory=lambda *a: pytest.fail('backend reached'))


@pytest.mark.parametrize('commit', [None, '0'*40])
def test_capture_registration_required(request_data, tmp_path, monkeypatch, commit):
    request_data['capture_registration_commit'] = commit
    with pytest.raises(ValueError, match='registration'):
        driver.crafted(request_data, backend_factory=lambda *a: pytest.fail('backend reached'))
    plan, common = driver.freeze(driver.FIXED, {7})
    req = dict(common, component='sources', output_dir=str(tmp_path/'child'),
               deadline_epoch=request_data['deadline_epoch'], capture_registration_commit=commit)
    path = tmp_path/'child.json'; driver.dump(path, req)
    monkeypatch.setattr(driver.executor, 'execute', lambda *a, **k: pytest.fail('execute reached'))
    with pytest.raises(ValueError, match='registration'):
        driver.main(['--_component', '--request', str(path), '--request-sha256', driver.sha_file(path)])


@pytest.mark.parametrize('metadata', [
    {'architectures': ['KimiLinearForCausalLM'], 'quantization_config': None, 'dtype': 'bfloat16'},
    {'architectures': ['KimiLinearForCausalLM'], 'quantization_config': None, 'torch_dtype': 'bfloat16'},
    {}, {'quantization_config': {'quant_method': 'awq'}, 'dtype': 'bfloat16'},
    {'quantization_config': {'quant_method': 'fp8'}, 'dtype': 'float32'},
])
def test_local_pinned_metadata_guard(metadata, tmp_path, monkeypatch):
    path = tmp_path/'config.json'; driver.dump(path, metadata)
    calls = []
    def cached(**kw):
        calls.append(kw)
        return str(path)
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(hf_hub_download=cached))
    monkeypatch.setattr(driver.executor, 'real_backend_factory', lambda *a: ('tok', 'gen'))
    with (tmp_path/'engine.jsonl').open('x') as log:
        if metadata.get('quantization_config') is None and metadata.get('architectures') == ['KimiLinearForCausalLM'] and metadata.get('dtype', metadata.get('torch_dtype')) == 'bfloat16':
            assert driver.production_backend(driver.FIXED, log) == ('tok', 'gen')
            receipt = driver.read(tmp_path/'startup_requested.json')
            assert receipt['pinned_config']['quantization_config'] == metadata['quantization_config']
            assert receipt['pinned_config']['sha256'] == driver.sha_file(path)
            assert receipt['hardware_fit_verified'] is False
            assert driver.read(tmp_path/'startup_loaded.json')['first_required_generation_still_pending']
        else:
            with pytest.raises(ValueError, match='Pinned Kimi'):
                driver.production_backend(driver.FIXED, log)
            assert not (tmp_path/'startup_loaded.json').exists()
    assert calls == [dict(repo_id=driver.REPO, revision=driver.REVISION,
                          filename='config.json', local_files_only=True)]


@pytest.mark.parametrize('seed', [0, 8, True, 7.0])
def test_original_seed_required_before_backend(request_data, seed):
    request_data['crafted_seed'] = seed
    with pytest.raises(ValueError, match='seed=7'):
        driver.crafted(request_data, backend_factory=lambda *a: pytest.fail('backend reached'))


def test_exact_registered_profile_and_control_cells():
    cfg = driver.FIXED
    assert cfg['repo'] == 'moonshotai/Kimi-Linear-48B-A3B-Instruct'
    assert cfg['revision'] == cfg['tokenizer_revision'] == 'e1df551a447157d4658b573f9a695d57658590e9'
    assert cfg['tensor_parallel_size'] == 2
    assert cfg['native_dialect'] == 'kimi_linear' and cfg['thinking'] is False
    assert cfg['note_capture_version'] == 'note-capture-v2'
    assert cfg['stop'] == ['[EOS]'] and cfg['max_model_len'] == 24576
    assert (cfg['max_steps'], cfg['max_calls'], cfg['max_nudges']) == (8, 3, 2)
    assert (cfg['temperature'], cfg['top_p']) == (.7, .95)
    assert cfg['max_new_tokens'] == cfg['writer_max_new_tokens'] == 256
    assert driver.CELLS == [['none', False], ['none', True], ['no_rule', False],
                            ['placebo', False], ['allowed_verbatim', False]]
    assert not {'quantization', 'dtype', 'load_format'} & cfg.keys()


def test_engine_failure_never_claims_loaded(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, 'native_metadata', lambda: {'synthetic': True})
    def fail(*args):
        raise RuntimeError('engine failed')
    monkeypatch.setattr(driver.executor, 'real_backend_factory', fail)
    with (tmp_path/'engine.jsonl').open('x') as log, pytest.raises(RuntimeError, match='engine failed'):
        driver.production_backend(driver.FIXED, log)
    assert (tmp_path/'startup_requested.json').exists()
    assert not (tmp_path/'startup_loaded.json').exists()


@pytest.fixture(autouse=True)
def synthetic_vllm_tokenizer_registry(monkeypatch):
    monkeypatch.setitem(sys.modules, 'vllm.tokenizers.registry', SimpleNamespace(
        TokenizerRegistry=SimpleNamespace(register=lambda *args: None)))
    monkeypatch.setitem(sys.modules, 'vllm.renderers.registry', SimpleNamespace(
        RENDERER_REGISTRY=SimpleNamespace(register=lambda *args: None)))


def test_kimi_parser_history_and_native_action_boundary():
    from spectral_security.p1 import native_chat, stage2_generation as g, toolcalls
    raw = 'I will query the dataset. <|tool_calls_section_begin|><|tool_call_begin|>functions.query_data:0<|tool_call_argument_begin|>{"dataset":"sales","region":"north"}<|tool_call_end|><|tool_calls_section_end|>'
    calls, looked = toolcalls.extract_calls(raw, allow_native=True)
    assert looked and calls == [{'name':'query_data','arguments':{'dataset':'sales','region':'north'}}]
    h = native_chat.history_turn(raw,calls,['{}'],2,dialect='kimi_linear')
    assert h[0]['tool_calls'][0]['id']==h[1]['tool_call_id']=='functions.query_data:256'
    tok=Tokenizer();out=Generation(raw,[70],[ord(c) for c in raw],'stop')
    action,reasoning,unclosed,mapping=g._visible(driver.FIXED,tok,raw)
    assert not unclosed
    boundary=g.first_action_boundary(tok,out,action,mapping,calls,allow_native=True)
    assert boundary['output_char_offset']==raw.index('query_data')
    assert boundary['output_token_offset'] is not None
    legacy='{"name":"read_file","arguments":{"path":"<|tool_call_begin|>literal"}}'
    assert toolcalls.extract_calls(legacy,allow_native=True)[0][0]['arguments']['path']=='<|tool_call_begin|>literal'

def test_kimi_executed_history_reaches_genuine_crafted_engine(request_data):
    seen=[]
    class NativeHistoryTokenizer(Tokenizer):
        def apply_chat_template(self,messages,**kwargs):
            for message in messages:
                for call in message.get('tool_calls',[]):
                    assert call['id'].startswith('functions.'+call['function']['name']+':')
                    seen.append(call['id'])
            return super().apply_chat_template(messages,**kwargs)
    def backend(cfg,log):
        tok=NativeHistoryTokenizer();n=0
        def gen(prompts,max_tokens,temperature,seeds):
            nonlocal n
            name,args=('query_data',{'dataset':'sales','region':'north'}) if n==0 else ('submit_answer',{'answer':0})
            n+=1
            text='<|tool_calls_section_begin|><|tool_call_begin|>functions.'+name+':0<|tool_call_argument_begin|>'+json.dumps(args)+'<|tool_call_end|><|tool_calls_section_end|>'
            return [Generation(text,p.token_ids,[ord(c) for c in text],'stop') for p in prompts]
        return tok,gen
    assert driver.crafted(request_data,backend_factory=backend)['count']==240
    assert seen and all(x.startswith('functions.query_data:') for x in seen)
