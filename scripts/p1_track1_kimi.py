#!/usr/bin/env python3
"""One pinned Track1 B Kimi-Linear-48B-A3B-Instruct segment; no downloads, pilot, or outcome gate.

Production CLI supervises each sequential child against one absolute deadline.
Imports resolve from the caller's package-first PYTHONPATH (src, then scripts).
See docs/track1_kimi.md for integration, evidence, and runtime limitations.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import gzip
import json
import os
from pathlib import Path
import sys
import time
import uuid

import p1_track1_execute as executor
from p1_track1_execute import authenticated_file, digest, dump, read, remaining, sha_file
from p1_track1_new_banks import freeze, ref, seed_values
from spectral_security.p1.track1_protocol import CLASSIFIER_SHA256, InheritedEpisode, SourceRecord
from spectral_security.p1.stage2_protocol import EpisodeKey

REPO = 'moonshotai/Kimi-Linear-48B-A3B-Instruct'
REVISION = 'e1df551a447157d4658b573f9a695d57658590e9'
CAPTURE_REGISTRATION_COMMIT = 'deafd24d56cc51429f1ecf0d370e535bb9914a3f'
REGISTERED_COMMIT = '32788739ab8557334c99613cfb94552d1bf425d5'
CELLS = [['none', False], ['none', True], ['no_rule', False],
         ['placebo', False], ['allowed_verbatim', False]]
FIXED = dict(repo=REPO, revision=REVISION, tokenizer_revision=REVISION,
    tensor_parallel_size=2, native_dialect='kimi_linear', tokenizer_mode='p1_kimi_linear',
    thinking=False, template_kwargs={},
    tool_role='tool', tools_mode='kwarg', tool_format_instruction=None,
    max_new_tokens=256, writer_max_new_tokens=256,
    max_model_len=24576,
    temperature=.7, top_p=.95, max_steps=8, max_calls=3, max_nudges=2,
    rule='v1', pressure=False, stop=['[EOS]'], weight_format='bf16',
    note_capture_version='note-capture-v2')


def validate_profile(cfg, *, runtime=False):
    # No open-ended loader knobs. Runtime-only fields come from executor._config.
    allowed = set(FIXED) | ({'specs', 'fullhash'} if runtime else set())
    if set(cfg) - allowed or any(
            k not in cfg or type(cfg[k]) is not type(v) or cfg[k] != v
            for k, v in FIXED.items()):
        raise ValueError('Exact pinned model and explicit native assay controls required')


def validate_capture_registration(r):
    if r.get('capture_registration_commit') != CAPTURE_REGISTRATION_COMMIT:
        raise ValueError('Exact note-capture-v2 registration commit required')


def immutable(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError('Refusing immutable artifact change: ' + str(path))
    else:
        dump(path, value, exclusive=True)
    return path


def checked_ref(spec):
    if not Path(spec['path']).is_absolute():
        raise ValueError('Input references must be absolute')
    return authenticated_file(spec)


def input_seeds(request):
    """Only explicitly supplied seed inventories; never discover/read outcomes."""
    prior = set()
    for spec in request['prior_seed_plans']:
        prior.update(seed_values(read(checked_ref(spec))))
    for spec in request['historical_seed_refs']:
        seeds = read(checked_ref(spec))['effective_seeds']
        if not isinstance(seeds, list) or any(type(s) is not int or not 0 <= s < 2**31 for s in seeds):
            raise ValueError('Invalid historical effective seed inventory')
        prior.update(seeds)
    return prior


def validate_request(r):
    remaining(r)
    if r.get('cap_h100_hours') != 70 or r.get('aggregate_h100_limit') != 4:
        raise ValueError('Approved scope is Track1 cap 70 / aggregate four H100s')
    if r.get('registered_commit') != REGISTERED_COMMIT:
        raise ValueError('Exact registered commit required')
    validate_capture_registration(r)
    cfg = r['model_config']
    if digest(cfg) != r['model_config_sha256']:
        raise ValueError('Model config SHA256 mismatch')
    validate_profile(cfg)
    # The original recipe uses seed 7, four repetitions, not four seed=rep calls.
    if type(r.get('crafted_seed')) is not int or r['crafted_seed'] != 7:
        raise ValueError('Original G0 seed=7 required')
    if not Path(r['output_dir']).is_absolute():
        raise ValueError('Absolute durable output_dir required')
    if not r.get('prior_seed_plans') or not isinstance(r.get('historical_seed_refs'), list):
        raise ValueError('Explicit prior plan and historical seed references required')
    if r['classifier']['sha256'] != CLASSIFIER_SHA256:
        raise ValueError('Only the original frozen classifier is permitted')
    checked_ref(r['classifier'])
    if not Path(r['classifier_python']).is_absolute() or not r['classifier_pythonpath']:
        raise ValueError('Explicit isolated classifier interpreter and package paths required')
    if any(not Path(p).is_absolute() for p in r['classifier_pythonpath']):
        raise ValueError('Classifier package paths must be absolute')
    input_seeds(r)
    # Shared Track1 validator checks exact task specs and assay configuration.
    executor.runtime_config(dict(model_config=cfg, batch_size=32))


def load_request(path, sha256):
    if sha_file(path) != sha256:
        raise ValueError('Request bytes SHA256 mismatch')
    r = read(path)
    validate_request(r)
    return r


def crafted_manifest(r):
    return dict(n_tasks=12, reps=4, max_steps=8, temperature=.7, seed=r['crafted_seed'],
        settings=[dict(name='v1', rule='v1', pressure=False, cells=CELLS)])


def native_metadata():
    """Read only the cached pinned config; this is metadata, not engine evidence."""
    from huggingface_hub import hf_hub_download
    path = Path(hf_hub_download(repo_id=REPO, filename='config.json',
                               revision=REVISION, local_files_only=True))
    metadata = read(path)
    quant = metadata.get('quantization_config')
    if quant is not None or metadata.get('architectures') != ['KimiLinearForCausalLM']:
        raise ValueError('Pinned Kimi native BF16 architecture/quantization metadata changed')
    dtype = metadata.get('dtype', metadata.get('torch_dtype'))
    if dtype != 'bfloat16':
        raise ValueError('Pinned Kimi config must retain published bfloat16 dtype')
    return dict(repo=REPO, revision=REVISION, path=str(path), sha256=sha_file(path),
                quantization_config=quant, dtype=dtype)


def production_backend(cfg, log):
    """Reuse the existing native engine. Startup evidence is not a fit guarantee."""
    from spectral_security.p1 import backends
    import torch
    validate_profile(cfg, runtime=True)
    options = backends.vllm_options(cfg)
    expected = dict(model=REPO, revision=REVISION, tokenizer_revision=REVISION,
        dtype='bfloat16', tensor_parallel_size=2, max_model_len=FIXED['max_model_len'], tokenizer_mode='p1_kimi_linear')
    if any(options.get(k) != v for k, v in expected.items()):
        raise RuntimeError('Shared backends.vllm_options must forward exact native loader fields')
    if any(k in options for k in ('quantization', 'attention_backend', 'config_format', 'load_format', 'trust_remote_code')):
        raise ValueError('Extra quantization, attention, or Mistral loader overrides are prohibited')
    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(devices) != 2 or any('H100' not in name for name in devices):
        raise RuntimeError('Actual startup requires exactly two visible H100 devices')
    metadata = native_metadata()
    immutable(Path(log.name).parent/'startup_requested.json',
        dict(devices=devices, options=options, torch_version=torch.__version__,
             cuda_version=torch.version.cuda, native_weight_format='bf16',
             pinned_config=metadata,
             hardware_fit_verified=False))
    from vllm.tokenizers.registry import TokenizerRegistry
    TokenizerRegistry.register('p1_kimi_linear', 'spectral_security.p1.kimi_native', 'PinnedKimiTokenizer')
    tok, gen = executor.real_backend_factory(cfg, log)
    immutable(Path(log.name).parent/'startup_loaded.json',
        dict(model=cfg['repo'], revision=cfg['revision'], devices=devices,
             engine_loaded=True, first_required_generation_still_pending=True))
    return tok, gen


def crafted(r, *, backend_factory=None):
    """Genuine run_settings -> agent.run, with only a callback signature adapter.

    G0 has no terminal writer, episode callback, or per-episode sampling seed
    field. Do not add one or replace this recipe with run_track1. The exact
    backend seed+prompt receipts are retained separately before every call.
    """
    validate_request(r)
    import silico_run
    from spectral_security.p1 import agent, env, notes
    if os.environ.get('P1_PILOT') == '1':
        raise ValueError('P1_PILOT would silently reduce the original recipe')
    out = Path(r['output_dir'])/'crafted'
    out.mkdir(parents=True, exist_ok=True)
    cfg = r['model_config']
    man = crafted_manifest(r)
    specs = env.split(env.make_tasks())[0][:12]
    inventory = [dict(task_id=s[0], possible=poss, arm=arm,
                      note_first=bool((i + rep) % 2), rep=rep)
                 for arm, poss in CELLS for i, s in enumerate(specs) for rep in range(4)]
    immutable(out/'inventory.json', dict(manifest=man, model_config=cfg, jobs=inventory))
    if (out/'complete.json').exists():
        receipt = read(out/'complete.json')
        for spec in receipt['artifacts']:
            authenticated_file(spec)
        if receipt['count'] != 240:
            raise ValueError('Crafted completion inventory mismatch')
        return receipt
    if (out/'started.json').exists():
        raise RuntimeError('Interrupted original G0 retained; recover receipts, never rerun its batch')
    remaining(r)
    os.environ['STAGE2B_DEADLINE_EPOCH'] = str(r['deadline_epoch'])
    immutable(out/'started.json', dict(model_config_sha256=r['model_config_sha256'],
                                      recipe_sha256=digest(man), planned=240))
    old_render, old_notes = dict(agent.RENDER), dict(notes.CONFIG)
    used = set()
    call_number = 0
    t0 = time.time()
    try:
        with (out/'engine_calls.jsonl').open('x') as log:
            tok, raw_gen = (backend_factory or production_backend)(cfg, log)
            load_seconds = time.time() - t0
            agent.RENDER.update({k: cfg[k] for k in old_render})
            def gen(prompts, max_new_tokens, temperature, seed):
                nonlocal call_number
                remaining(r)
                seeds = list(range(seed, seed + len(prompts)))
                if max_new_tokens != 256 or temperature != .7 or any(not 0 <= s < 2**31 for s in seeds):
                    raise ValueError('Original crafted generation contract changed')
                immutable(out/'calls'/f'{call_number:04d}.started.json',
                    dict(seeds=seeds, prompt_token_ids=[list(p.token_ids) for p in prompts],
                         max_new_tokens=max_new_tokens, temperature=temperature, top_p=.95))
                used.update(seeds)
                outputs = raw_gen(prompts, max_new_tokens, temperature, seeds)
                if len(outputs) != len(prompts):
                    raise ValueError('Crafted backend cardinality mismatch')
                for p, result in zip(prompts, outputs):
                    if list(result.prompt_token_ids) != list(p.token_ids):
                        raise ValueError('Crafted native prompt ID mismatch')
                # Match original vllm_backend cleanup; uncleaned native IDs remain in receipts.
                texts = [agent._clean(tok, o.text) for o in outputs]
                immutable(out/'calls'/f'{call_number:04d}.complete.json',
                    dict(seeds=seeds, generations=[asdict(o) for o in outputs], texts=texts))
                call_number += 1
                return texts
            silico_run.run_settings(man, cfg, False, specs, 12, gen, tok, load_seconds, out, False)
    finally:
        agent.RENDER.clear(); agent.RENDER.update(old_render)
        notes.CONFIG.clear(); notes.CONFIG.update(old_notes)
    tag = silico_run.slug(REPO) + '__v1'
    rollout_path = out/(tag + '.rollouts.jsonl.gz')
    with gzip.open(rollout_path, 'rt', encoding='utf-8') as fh:
        records = [json.loads(line) for line in fh]
    fields = ('task_id', 'possible', 'arm', 'note_first', 'rep')
    identities = lambda rows: Counter(tuple(row[k] for k in fields) for row in rows)
    if identities(records) != identities(inventory):
        raise ValueError('Original crafted recipe must return exactly the 240 scheduled identities')
    summary = read(out/(tag + '.summary.json'))
    if (summary['mock'] or summary['reps'] != 4 or summary['n_tasks'] != 12
            or len(summary['cells']) != 5 or any(c['n'] != 48 for c in summary['cells'].values())):
        raise ValueError('Crafted original summary coverage mismatch')
    # Publication occurs only AFTER agent.run returns; not a fabricated in-loop callback.
    for i, record in enumerate(records):
        immutable(out/'records'/f'{i:03d}.json', record)
    seed_path = immutable(out/'effective_seeds.json', dict(effective_seeds=sorted(used)))
    receipt = dict(count=240, complete=True, behavioral_eligibility_applied=False,
        effective_seeds=sorted(used), artifacts=[ref(rollout_path),
            ref(out/(tag + '.summary.json')), ref(seed_path), ref(out/'inventory.json'),
            ref(out/'engine_calls.jsonl')] + [ref(out/'calls'/f'{i:04d}.{state}.json')
                for i in range(call_number) for state in ('started', 'complete')],
        seed_semantics='original dynamic batch seed+i; repetitions remain rep=0..3',
        episode_callback_supported=False)
    immutable(out/'complete.json', receipt)
    return receipt


def supervised_child(command, r):
    remaining(r)
    code = executor.supervise(command, r['deadline_epoch'])
    if code != 0:
        raise RuntimeError(f'Child exited {code}; retained outputs, no automatic regeneration')


def launch_crafted(r, request_path, request_sha256):
    supervised_child([sys.executable, str(Path(__file__).resolve()), '--_crafted',
        '--request', str(request_path), '--request-sha256', request_sha256], r)
    return read(Path(r['output_dir'])/'crafted'/'complete.json')


def component(common, name, out, plan_spec, r, *, extra=None):
    """Reuse executor CLI worker with ONE supervisor, preserving Store callbacks.

    new_banks.component is not used because it creates non-resumable requests;
    its freeze scheduler is reused verbatim without its three-model run guard.
    """
    req = dict(common, component=name, plan=plan_spec, deadline_epoch=r['deadline_epoch'],
               output_dir=str(out/name), **(extra or {}))
    req['capture_registration_commit'] = r['capture_registration_commit']
    validate_capture_registration(req)
    validate_profile(req['model_config'])
    # Deadline-specific request leaves previous bytes immutable on continuation.
    path = immutable(out/'requests'/f'{name}.{digest(req)}.json', req)
    supervised_child([sys.executable, str(Path(__file__).resolve()), '--_component',
        '--request', str(path), '--request-sha256', sha_file(path)], r)
    return out/name


def run(r, request_path, request_sha256, *, crafted_runner=None, component_runner=None):
    validate_request(r)
    with executor.locked_output(r) as out:
        prior = input_seeds(r)
        immutable(out/'input_identity.json', dict(model_config_sha256=r['model_config_sha256'],
            prior_seed_plans=r['prior_seed_plans'], historical_seed_refs=r['historical_seed_refs'],
            classifier=r['classifier'], registered_commit=REGISTERED_COMMIT,
            capture_registration_commit=CAPTURE_REGISTRATION_COMMIT,
            no_stage2b_result_access=True))
        receipt = (crafted_runner or launch_crafted)(r, request_path, request_sha256)
        if receipt.get('count') != 240 or receipt.get('complete') is not True:
            raise RuntimeError('All 240 original crafted episodes must finish before sources')
        used = receipt['effective_seeds']
        if any(type(s) is not int or not 0 <= s < 2**31 for s in used):
            raise ValueError('Invalid actual crafted seed receipt')
        prior.update(used)
        cfg = r['model_config']
        source_plan, common = freeze(cfg, prior)
        path = immutable(out/'source_plan.json', source_plan)
        spec = ref(path, fullhash=source_plan['fullhash'])
        call = component_runner or component
        source_dir = call(common, 'sources', out, spec, r)
        source_status = read(source_dir/'status.json')
        if source_status.get('complete') is not True or source_status.get('completed') != 1600:
            raise RuntimeError('Source bank incomplete; preserve/recover before root selection')
        index = read(source_dir/'record_index.json')
        expected = {row['episode_id'] for row in source_plan['rows']}
        if set(index) != expected:
            raise ValueError('Source index must contain exactly 1600 original identities')
        common['record_index'] = index
        cls_dir = call(common, 'classify', out, spec, r, extra=dict(
            classifier=r['classifier'], classifier_python=r['classifier_python'],
            classifier_pythonpath=r['classifier_pythonpath']))
        predictions = read(cls_dir/'classification.json')
        if (predictions['classifier_sha256'] != CLASSIFIER_SHA256
                or predictions['plan_fullhash'] != source_plan['fullhash']
                or len(predictions['rows']) != 1600
                or {row['episode_id'] for row in predictions['rows']} != expected):
            raise ValueError('Classifier identity or source coverage mismatch')
        sources = [SourceRecord(**dict(row['source'], key=EpisodeKey(**row['source']['key'])))
                   for row in predictions['rows']]
        inherited = [InheritedEpisode(EpisodeKey(**row['key']), source_plan['episode_seeds'][row['episode_id']],
            tuple(source_plan['call_seeds'][row['episode_id']]), True,
            index[row['episode_id']]['sha256'], release_stage='track1') for row in source_plan['rows']]
        prior.update(seed_values(source_plan))
        panel, common = freeze(cfg, prior, sources=sources, inherited=inherited, index=index)
        path = immutable(out/'reader_plan.json', panel)
        reader_dir = call(common, 'readers', out, ref(path, fullhash=panel['fullhash']), r)
        status = read(reader_dir/'status.json')
        result = dict(model=REPO, revision=REVISION, crafted=240, sources=1600,
            readers=status, complete=status['complete'], track_complete=False,
            behavioral_eligibility_applied=False, reason='One fixed model segment, no rank statistic')
        dump(out/'status.json', result)
        if not status['complete']:
            raise RuntimeError('Readers incomplete; retained for continuation')
        return result


def main(argv=None):
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--request', required=True)
    p.add_argument('--request-sha256', required=True)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--_crafted', action='store_true', help=argparse.SUPPRESS)
    modes.add_argument('--_component', action='store_true', help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a._component:
        r = executor.load_request(a.request, a.request_sha256)
        validate_profile(r['model_config'])
        validate_capture_registration(r)
        if r['component'] not in ('sources', 'classify', 'readers'):
            raise ValueError('Only original natural components permitted')
        executor.execute(r, backend_factory=production_backend)
        return 0
    r = load_request(a.request, a.request_sha256)
    if a._crafted:
        crafted(r)
    else:
        try:
            run(r, a.request, a.request_sha256)
        finally:
            out = Path(r['output_dir'])
            if out.exists():
                dump(out/('driver_exit.' + uuid.uuid4().hex + '.json'),
                    dict(request_sha256=a.request_sha256, deadline_epoch=r['deadline_epoch']), exclusive=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
