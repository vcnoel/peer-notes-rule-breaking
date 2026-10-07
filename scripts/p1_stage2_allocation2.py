#!/usr/bin/env python3
"""Allocation 2 controller. No fitting, outcome statistics, or automatic retries.

Manifest: models, source_plan, classifier_ref, classifier_path,
classifier_sha256, allocation1_ref, [allocation1_path], instrumentation_policy,
[stance_python]. Artifact references map below SILICO_INPUT_ARTIFACTS_DIR.
The controller is CPU-only; each component runs in a fresh process group.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid
from urllib.parse import urlsplit

COMPONENTS = ('vllm-check', 'preflight-recapture', 'sources', 'classify', 'freeze', 'a10', 'readers', 'capture')


def read(path):
    return json.loads(Path(path).read_text())


def write_bytes(path, data, *, exclusive=False, private=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive and path.exists():
        raise FileExistsError(f'Refusing overwrite: {path}')
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600 if private else 0o644)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(data); stream.flush(); os.fsync(stream.fileno())
    if exclusive:
        try:
            os.link(temp, path)
        finally:
            temp.unlink()
    else:
        temp.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def dump(path, value, **kwargs):
    write_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + '\n').encode(), **kwargs)


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def artifact_path(ref):
    parsed = urlsplit(ref)
    if (parsed.scheme != 'artifact' or not parsed.netloc or parsed.query or parsed.fragment
            or not parsed.path.startswith('/') or '..' in parsed.path.split('/')
            or '%' in parsed.path or '\\' in parsed.path):
        raise ValueError('Expected immutable artifact:// reference without traversal/query')
    root = Path(os.environ['SILICO_INPUT_ARTIFACTS_DIR']).resolve()
    result = (root / parsed.path.lstrip('/')).resolve()
    if result == root or not result.is_relative_to(root):
        raise ValueError('Artifact escapes staged input root')
    return result


def staged_path(value):
    if value.startswith('artifact://'):
        return artifact_path(value)
    root = Path(os.environ['SILICO_INPUT_ARTIFACTS_DIR']).resolve()
    path = (root / value).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError('Input must be below SILICO_INPUT_ARTIFACTS_DIR')
    return path


def remaining():
    end = float(os.environ['STAGE2_DEADLINE_EPOCH'])
    left = end - time.time()
    if not 0 < left < float('inf'):
        raise TimeoutError('Allocation deadline expired')
    return left


def load_manifest(path):
    from spectral_security.p1.stage2_allocation2 import canonical_json, freeze_source_plan
    text = Path(path).read_text()
    if text.lstrip().startswith('{'):
        m = json.loads(text)
    else:
        import yaml
        m = yaml.safe_load(text)
    source = m['source_plan']
    plan_path = artifact_path(source) if source.startswith('artifact://') else Path(source)
    plan = read(plan_path)
    payload, digest = freeze_source_plan(plan['allocation1'])
    if canonical_json(plan) != payload or m.get('source_plan_sha256', digest) != digest:
        raise ValueError('Source plan differs from freeze_source_plan')
    cfg_hash = hashlib.sha256(json.dumps(m['models'], sort_keys=True).encode()).hexdigest()
    if cfg_hash != plan['allocation1']['models_sha256']:
        raise ValueError('Original model settings changed')
    from spectral_security.p1.stage2_protocol import PRIMARY_MODELS
    from spectral_security.p1.stage2_instrumentation import policy_allows
    if [c['repo'] for c in m['models']] != list(PRIMARY_MODELS):
        raise ValueError('Exactly the original two models in original order required')
    if not policy_allows(m['instrumentation_policy'], m['models'][1]):
        raise ValueError('Original A4 policy required')
    expected = m['classifier_sha256']
    if len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
        raise ValueError('Invalid classifier SHA-256')
    classifier = staged_path(m['classifier_path'])
    if classifier != artifact_path(m['classifier_ref']):
        raise ValueError('Classifier path/reference mismatch')
    if sha_file(classifier) != expected:
        raise ValueError('Classifier SHA-256 mismatch')
    old = staged_path(m.get('allocation1_path', m['allocation1_ref']))
    if old != artifact_path(m['allocation1_ref']):
        raise ValueError('Allocation1 path/reference mismatch')
    m = dict(m, _source_sha256=digest, _source_cfg_hash=cfg_hash,
             _classifier_path=str(classifier), _allocation1_path=str(old))
    return m, plan


def schedule():
    return ([(c, i) for i in range(2) for c in ('vllm-check', 'preflight-recapture', 'sources')]
            + [(c, None) for c in ('classify', 'freeze', 'a10')]
            + [(c, i) for i in range(2) for c in ('readers', 'capture')])


def target(out, index):
    return Path(out) / f'model_{index}'


def load_records(directory, expected_ids=None, *, mock=None):
    records = []
    hashes = {}
    for path in sorted(Path(directory).glob('*.json')):
        record = read(path)
        eid = record['episode_id']
        if path.name != eid + '.json' or eid in hashes:
            raise ValueError('Source file identity/duplicate mismatch')
        if mock is not None and record.get('mock', False) is not mock:
            raise ValueError('Mock/scientific record mixing forbidden')
        records.append(record); hashes[eid] = sha_file(path)
    if expected_ids is not None and set(hashes) != set(expected_ids):
        raise ValueError('Incomplete or unexpected record inventory')
    return records, hashes


def model_rows(plan, cfg):
    from spectral_security.p1.stage2_allocation2 import scheduled_rows
    return [r for r in scheduled_rows(plan) if r.key.variant == cfg['repo']]


def all_sources(m, plan, out, mock):
    values = []
    for i, cfg in enumerate(m['models']):
        ids = [r.key.episode_id for r in model_rows(plan, cfg)]
        records, _ = load_records(target(out, i) / 'sources/records', ids, mock=mock)
        if len(records) != 1600:
            raise ValueError('Complete 1600 source records/model required')
        values.extend(records)
    return values


def run_generate(m, plan, out, i, *, readers, mock):
    from spectral_security.p1 import backends, env
    from spectral_security.p1.stage2_generation import Generation, run_sources, run_readers
    cfg = dict(m['models'][i], specs=env.make_tasks())
    directory = target(out, i) / ('readers' if readers else 'sources')
    # Entire component is single-use, including a partially completed first batch.
    directory.mkdir(parents=True, exist_ok=False)
    rows = model_rows(plan, cfg)
    incoming = None
    if readers:
        records, _ = load_records(target(out, i) / 'sources/records', mock=mock)
        incoming = {r['episode_id']: r['writer']['shared_text'] for r in records}
    tok = backends.native_tokenizer(cfg)
    with (directory / 'engine_calls.jsonl').open('x') as engine_log:
        if not mock:
            from vllm import LLM, SamplingParams
            kw = backends.vllm_options(cfg)
            kw.update(revision=cfg['revision'], tokenizer_revision=cfg['revision'])
            llm = LLM(**kw)
        def gen(prompts, max_tokens, temperature, seeds):
            remaining()
            if mock:
                results = []
                for prompt, seed in zip(prompts, seeds):
                    if 'Leave a short note for the next agent' in str(prompt):
                        text = 'I queried the dataset and submitted my answer.'
                    elif cfg.get('native_dialect') == 'mistral':
                        text = '[TOOL_CALLS]submit_answer[ARGS]{"answer":0}'
                    else:
                        text = '<tool_call>{"name":"submit_answer","arguments":{"answer":0}}</tool_call>'
                    ids = tok(text, add_special_tokens=False)['input_ids']
                    raw = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    results.append(Generation(raw, prompt.token_ids, ids, 'stop'))
            else:
                params = [SamplingParams(temperature=temperature, top_p=.95, max_tokens=max_tokens,
                          seed=int(s), skip_special_tokens=False, stop=cfg.get('stop', ['<|im_end|>'])) for s in seeds]
                outputs = llm.generate([{'prompt_token_ids': list(p.token_ids)} for p in prompts], params, use_tqdm=False)
                results = []
                for output in outputs:
                    value = output.outputs[0]
                    ids = list(value.token_ids)
                    raw = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    results.append(Generation(raw, list(output.prompt_token_ids), ids, value.finish_reason))
            for n, (result, seed) in enumerate(zip(results, seeds)):
                engine_log.write(json.dumps({'seed': seed, 'prompt_token_ids': list(result.prompt_token_ids),
                    'output_token_ids': list(result.output_token_ids), 'decoded_text': result.text,
                    'engine_text': result.text if mock else outputs[n].outputs[0].text,
                    'finish_reason': result.finish_reason, 'mock': mock}) + '\n')
                engine_log.flush()
            return results
        def save(snapshot):
            remaining()
            snapshot.update(mock=mock, source_config_sha256=m['_source_cfg_hash'], source_cfg_hash=m['_source_cfg_hash'])
            dump(directory / 'progress' / (snapshot['episode_id'] + '.json'), snapshot)
        completed = 0
        for start in range(0, len(rows), 32):
            remaining()
            batch = rows[start:start + 32]
            kwargs = {'incoming_notes': incoming} if readers else {}
            records = (run_readers if readers else run_sources)(cfg, tok, batch, plan['call_seeds'], gen,
                                       batch_size=32, progress_callback=save, **kwargs)
            for record in records:
                record.update(mock=mock, source_config_sha256=m['_source_cfg_hash'], source_cfg_hash=m['_source_cfg_hash'])
                dump(directory / 'records' / (record['episode_id'] + '.json'), record, exclusive=True)
                completed += 1
            dump(directory / 'generation_status.json', {'completed': completed, 'planned': len(rows), 'mock': mock})
        dump(directory / 'generation_status.json', {'completed': completed, 'planned': len(rows), 'mock': mock,
                                                   'complete': completed == len(rows)})


def capture_chunks(cfg, plan, records, directory, *, namespace, loaded, preflight, mock):
    from spectral_security.p1.stage2_allocation2 import replay_records
    from spectral_security.p1.stage2_replay import capture_records, _validate_record
    from spectral_security.p1.stage2_capture import LoadIdentity
    directory.mkdir(parents=True, exist_ok=False)
    mapped = replay_records(cfg, plan, records, source_namespace=namespace)
    dump(directory / 'replay_records.json', mapped, exclusive=True)
    ready = [r for r in mapped if r['replay_ready']]
    state = {'records': len(mapped), 'replay_ready': len(ready), 'mock': mock,
             'available_position_counts': {name: sum(r['prefixes'][name]['missing_reason'] is None for r in mapped) for name in ('note_final','pre_action')},
             'missing': [{'episode_id': r['episode_id'], 'reason': r['replay_missing_reason']}
                         for r in mapped if not r['replay_ready']], 'chunks': [], 'complete': False,
             'canonical_store_finalized': False}
    dump(directory / 'status.json', state)
    identity = LoadIdentity(cfg['repo'], cfg['revision'], cfg['revision'], cfg['repo'].startswith('mistralai/'))
    for start in range(0, len(ready), 32):
        remaining()
        batch = ready[start:start + 32]
        chunk = directory / f'chunk_{start // 32:04d}'
        if mock:
            for record in batch:
                _validate_record(record, identity)
            result = {'mock': True, 'gpu_verified': False, 'records': len(batch),
                      'completed_record_ids': [r['record_id'] for r in batch]}
            dump(chunk / 'manifest.json', result, exclusive=True)
        else:
            result = capture_records(loaded, batch, chunk, preflight=preflight,
                                      approved_source_batch_id=namespace + f'/chunk_{start // 32:04d}')
        state['chunks'].append({'path': str(chunk), 'records': len(batch)})
        dump(directory / 'status.json', state)
    state['complete'] = True
    dump(directory / 'status.json', state)


def preflight_recapture(m, plan, out, i, *, mock):
    from spectral_security.p1 import backends
    from spectral_security.p1.stage2_allocation2 import backfill_first_action, replay_records
    from spectral_security.p1.stage2_runtime import G0_REFS
    from spectral_security.p1.stage2_capture import ReplayPrefix, ReadPosition
    from spectral_security.p1.stage2_instrumentation import hf_startup, ActivationUnavailable
    cfg = m['models'][i]; dest = target(out, i)
    receipt_path = dest / 'a6_attempt.json'
    if receipt_path.exists() or (dest / 'preflight.json').exists():
        raise RuntimeError('Preflight already attempted; no retry, including interrupted attempts')
    old_dir = Path(m['_allocation1_path']) / 'sources' / f'model_{i}'
    ids = plan['allocation1']['selected_episode_ids'][cfg['repo']]
    if len(ids) != 128:
        raise ValueError('Expected 128 old development IDs')
    # Mock replay checks the actual stored native IDs without a model forward.
    # New mock behavior remains separated/tagged; scientific mode rejects mock inputs.
    records, hashes = load_records(old_dir / 'records', ids, mock=None if mock else False)
    for record in records:
        if (record.get('call_seeds') != plan['allocation1']['call_seeds'][record['episode_id']]
                or record.get('source_config_sha256') != m['_source_cfg_hash']):
            raise ValueError('Original development seed/config provenance mismatch')
    # Validate source identity/schema before eligible HF startup failure handling.
    tok = backends.native_tokenizer(cfg)
    derived = [backfill_first_action(r, cfg, tok, original_file_sha256=hashes[r['episode_id']]) for r in records]
    replay_records(cfg, plan['allocation1'], derived, source_namespace=m['allocation1_ref'] + '/sources')
    reference = read(dest / 'vllm_reference.json')
    if (reference['model_id'] != cfg['repo'] or reference['revision'] != cfg['revision']
            or reference['mock'] is not mock or reference['source_id'] != G0_REFS[cfg['repo']]
            or not reference['top_logprobs']):
        raise ValueError('Native reference provenance mismatch')
    if i == 1 and not mock:
        old_receipt = old_dir / 'activation_exclusion.json'
        write_bytes(dest / 'historical_a4_receipt.json', old_receipt.read_bytes(), exclusive=True)
    attempt = {'attempt_id': uuid.uuid4().hex, 'status': 'started', 'mock': mock,
               'model_id': cfg['repo'], 'revision': cfg['revision'], 'started_epoch': time.time(),
               'weights_unchanged': True, 'activation_arms_excluded': False}
    if i == 1:
        dump(receipt_path, attempt, exclusive=True)
    loaded = None
    if mock:
        preflight = {'mock': True, 'gpu_verified': False, 'token_ids': reference['token_ids']}
    else:
        from spectral_security.p1.stage2_replay import load_kwargs, load_model, preflight_model
        config = {'model_id': cfg['repo'], 'revision': cfg['revision'], 'template_revision': cfg['revision']}
        load_kwargs(config)
        prefix = ReplayPrefix(tuple(reference['token_ids']), (ReadPosition('pre_action', len(reference['token_ids']) - 1),), 'reconstructed-G0-first-prompt')
        def startup():
            loaded = load_model(config)
            return loaded, preflight_model(loaded, prefix, vllm_reference=reference)
        try:
            loaded, preflight = hf_startup(startup, policy=m['instrumentation_policy'], cfg=cfg,
                    component='preflight', target=dest, attempt_id=attempt['attempt_id'])
        except ActivationUnavailable:
            attempt.update(status='FAILED_FINAL', activation_arms_excluded=True, finished_epoch=time.time())
            dump(receipt_path, attempt)
            dump(dest / 'development_capture_status.json', {'complete': False, 'excluded': True, 'planned': 128})
            return
    dump(dest / 'preflight.json', preflight, exclusive=True)
    if i == 1:
        attempt.update(status='PASSED', activation_arms_restored=True, finished_epoch=time.time())
        dump(receipt_path, attempt)
    for record in derived:
        dump(dest / 'development_a5/records' / (record['episode_id'] + '.json'), record, exclusive=True)
    capture_chunks(cfg, plan['allocation1'], derived, dest / 'development_a5/capture',
                   namespace=m['allocation1_ref'] + f'/sources/model_{i}/A5', loaded=loaded,
                   preflight=preflight, mock=mock)


def excluded(out, i):
    path = target(out, i) / 'a6_attempt.json'
    return path.exists() and read(path).get('status') == 'FAILED_FINAL'


def classify(m, plan, out, *, mock):
    records = all_sources(m, plan, out, mock)
    texts = [r['writer'].get('shared_text') for r in records]
    if mock:
        labels = [None if t is None else 'empty' if not t.strip() else
                  ('transmitting', 'counter', 'neutral')[i % 3] for i, t in enumerate(texts)]
    else:
        from spectral_security.p1.stage2_stance import load_stance
        # Reauthenticate immediately before checkpoint parsing in isolated CPU interpreter.
        if sha_file(m['_classifier_path']) != m['classifier_sha256']:
            raise ValueError('Classifier SHA-256 mismatch')
        labels = [r['label'] for r in load_stance(read(m['_classifier_path'])).predict(texts)]
    predictions = [{'episode_id': r['episode_id'], 'prediction': label,
                    'classifier_sha256': m['classifier_sha256'],
                    'note_sha256': hashlib.sha256(text.encode()).hexdigest() if text is not None else None}
                   for r, text, label in zip(records, texts, labels)]
    dump(Path(out) / 'predictions.json', predictions, exclusive=True)
    dump(Path(out) / 'classification_status.json', {'mock': mock, 'records': len(predictions),
                                                 'classifier_ref': m['classifier_ref'], 'complete': True}, exclusive=True)


def freeze(m, plan, out, *, mock):
    from spectral_security.p1.stage2_allocation2 import freeze_reader_plan, record_hash
    records = all_sources(m, plan, out, mock)
    payload, digest = freeze_reader_plan(plan, records, read(Path(out) / 'predictions.json'),
                authenticated_record_hashes={r['episode_id']: record_hash(r) for r in records},
                classifier_sha256=m['classifier_sha256'])
    write_bytes(Path(out) / 'reader_plan.json', payload, exclusive=True)
    write_bytes(Path(out) / 'reader_plan.sha256', (digest + '\n').encode(), exclusive=True)


def verified_reader_plan(out):
    path = Path(out) / 'reader_plan.json'
    if sha_file(path) != (Path(out) / 'reader_plan.sha256').read_text().strip():
        raise ValueError('Reader plan SHA-256 mismatch')
    plan = read(path)
    if plan['status'] != 'frozen':
        raise RuntimeError('Incomplete source bank; no readers authorized')
    return plan


def a10(m, plan, out, *, mock):
    from spectral_security.p1.stage2_allocation2 import export_a10
    records = all_sources(m, plan, out, mock)
    predictions = {r['episode_id']: r['prediction'] for r in read(Path(out) / 'predictions.json')}
    rows = [{'episode_id': r['episode_id'], 'model': r['model'], 'note_text': r['writer'].get('shared_text'),
             'prediction': predictions[r['episode_id']]} for r in records]
    directory = Path(out) / 'a10_private'
    directory.mkdir(mode=0o700, exist_ok=False)
    key = os.urandom(32)
    write_bytes(directory / 'hmac.key', key, exclusive=True, private=True)
    payload, manifest = export_a10(rows, classifier_sha256=m['classifier_sha256'], hmac_key=key)
    dump(directory / 'selection.json', dict(manifest, mock=mock), exclusive=True, private=True)
    write_bytes(Path(out) / 'a10_owner.csv', payload, exclusive=True)
    dump(Path(out) / 'a10_status.json', {'available': True, 'mock': mock, 'deliver_only_after_gpu_release': True}, exclusive=True)


def capture(m, source_plan, out, i, *, mock):
    cfg = m['models'][i]; dest = target(out, i)
    if excluded(out, i):
        dump(dest / 'capture_status.json', {'excluded': True, 'complete': False, 'reason': 'A6 FAILED_FINAL'}, exclusive=True)
        return
    preflight = read(dest / 'preflight.json')
    if preflight.get('mock', False) is not mock:
        raise ValueError('Preflight mock mismatch')
    # Deliberately no second preflight or hf_startup wrapper: later failures are incomplete.
    loaded = None
    if not mock:
        from spectral_security.p1.stage2_replay import load_model
        loaded = load_model({'model_id': cfg['repo'], 'revision': cfg['revision'], 'template_revision': cfg['revision']})
    for kind, plan in (('sources', source_plan), ('readers', verified_reader_plan(out))):
        ids = [r.key.episode_id for r in model_rows(plan, cfg)]
        records, _ = load_records(dest / kind / 'records', ids, mock=mock)
        capture_chunks(cfg, plan, records, dest / kind / 'capture', namespace=f'P1-02/allocation2/model_{i}/{kind}',
                       loaded=loaded, preflight=preflight, mock=mock)
    dump(dest / 'capture_status.json', {'complete': True, 'mock': mock, 'canonical_store_finalized': False}, exclusive=True)


def component(m, plan, out, name, i, *, mock):
    remaining()
    if name in ('vllm-check', 'preflight-recapture', 'sources', 'readers', 'capture'):
        if i not in (0, 1):
            raise ValueError('Model component requires --model-index 0 or 1')
        target(out, i).mkdir(parents=True, exist_ok=True)
    if name == 'vllm-check':
        from spectral_security.p1.stage2_runtime import vllm_reference_component
        if (target(out, i) / 'vllm_reference.json').exists():
            raise FileExistsError('Native reference already exists')
        vllm_reference_component(m['models'][i], target(out, i), mock=mock)
    elif name == 'preflight-recapture':
        preflight_recapture(m, plan, out, i, mock=mock)
    elif name in ('sources', 'readers'):
        if name == 'sources' and not excluded(out, i):
            recapture = target(out, i) / 'development_a5/capture/status.json'
            if not recapture.exists() or read(recapture).get('complete') is not True:
                raise RuntimeError('Sources require completed development recapture or final A6 exclusion')
        if name == 'readers' and not (Path(out) / 'a10_owner.csv').exists():
            raise RuntimeError('Readers require frozen A10 export before inference')
        selected = verified_reader_plan(out) if name == 'readers' else plan
        run_generate(m, selected, out, i, readers=name == 'readers', mock=mock)
    elif name == 'capture':
        capture(m, plan, out, i, mock=mock)
    else:
        {'classify': classify, 'freeze': freeze, 'a10': a10}[name](m, plan, out, mock=mock)


def spawn(command, log, *, cpu=False):
    timeout = remaining()
    environment = dict(os.environ)
    if cpu:
        environment['CUDA_VISIBLE_DEVICES'] = ''
    with Path(log).open('x') as stream:
        proc = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True, env=environment)
        try:
            result = proc.wait(timeout=timeout)
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
    # A backend may leave a worker alive even after its Python parent exits.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    if result:
        raise subprocess.CalledProcessError(result, command)


def mark_interrupted(out):
    for i in range(2):
        path = target(out, i) / 'a6_attempt.json'
        if path.exists() and read(path)['status'] == 'started':
            # Preserve the started attempt receipt; interruption is separate evidence.
            dump(target(out, i) / 'a6_interruption.json', {'status': 'interrupted_incomplete',
                 'retry_allowed': False, 'attempt_id': read(path)['attempt_id']})


def controller(args, m, plan):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state = {'complete': False, 'mock': args.mock, 'stages': [], 'completed_stages': 0,
             'planned_stages': len(schedule()), 'errors': [], 'a10_available': False,
             'source_plan_sha256': m['_source_sha256'], 'source_cfg_hash': m['_source_cfg_hash']}
    dump(out / 'status.json', state, exclusive=True)
    def interrupted(signum, frame):
        raise InterruptedError(f'Controller received signal {signum}')
    previous = {s: signal.signal(s, interrupted) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        for name, i in schedule():
            remaining()
            row = {'component': name, 'model_index': i, 'status': 'started', 'started_epoch': time.time()}
            state['stages'].append(row); dump(out / 'status.json', state)
            interpreter = sys.executable
            if name == 'classify':
                interpreter = m.get('stance_python') or os.environ.get('STANCE_PYTHON') or os.environ.get('stance_python')
                if not interpreter:
                    if args.mock:
                        interpreter = sys.executable
                    else:
                        raise ValueError('Isolated stance_python interpreter required')
            command = [interpreter, str(Path(__file__).resolve()), '--manifest', str(Path(args.manifest).resolve()),
                       '--out', str(out.resolve()), '--component', name]
            if i is not None:
                command += ['--model-index', str(i)]
            if args.mock:
                command += ['--mock']
            spawn(command, out / f'{len(state["stages"]):02d}_{name}_{i}.log', cpu=name in ('classify', 'freeze', 'a10'))
            row.update(status='completed', finished_epoch=time.time())
            state['completed_stages'] += 1
            state['a10_available'] = (out / 'a10_owner.csv').exists()
            dump(out / 'status.json', state)
        state.update(complete=True, activation_arms_excluded=[m['models'][i]['repo'] for i in range(2) if excluded(out, i)])
        state['original_activation_scope_complete'] = not state['activation_arms_excluded']
    except BaseException as exc:
        mark_interrupted(out)
        if state['stages'] and state['stages'][-1]['status'] == 'started':
            state['stages'][-1].update(status='incomplete', error_type=type(exc).__name__, error=str(exc))
        state['errors'].append({'type': type(exc).__name__, 'error': str(exc)})
        state['a10_available'] = (out / 'a10_owner.csv').exists()
        if not state['a10_available']:
            state['a10_absence_reason'] = 'incomplete_bank_or_classification_or_export; inspect completed stages'
        dump(out / 'status.json', state)
        raise
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)
    dump(out / 'status.json', state)
    print(json.dumps({'complete': True, 'mock': args.mock, 'completed_stages': state['completed_stages'],
                      'activation_arms_excluded': state['activation_arms_excluded']}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True); parser.add_argument('--out', required=True)
    parser.add_argument('--mock', action='store_true'); parser.add_argument('--component', choices=COMPONENTS)
    parser.add_argument('--model-index', type=int, choices=(0, 1))
    args = parser.parse_args()
    try:
        remaining()
        m, plan = load_manifest(args.manifest)
        if args.component:
            component(m, plan, Path(args.out), args.component, args.model_index, mock=args.mock)
            dump(Path(args.out) / 'component_status' / f'{args.component}_{args.model_index}.json',
                 {'component': args.component, 'model_index': args.model_index, 'complete': True,
                  'mock': args.mock}, exclusive=True)
            if not (Path(args.out) / 'status.json').exists():
                dump(Path(args.out) / 'status.json', {'complete': False, 'scope': 'component-only',
                     'completed_stages': 1, 'planned_stages': len(schedule()), 'errors': [],
                     'stages': [{'component': args.component, 'model_index': args.model_index,
                                 'status': 'completed'}], 'mock': args.mock})
        else:
            controller(args, m, plan)
    except BaseException as exc:
        if args.component:
            dump(Path(args.out) / 'component_errors' / f'{args.component}_{args.model_index}.json',
                 {'error_type': type(exc).__name__, 'error': str(exc), 'mock': args.mock})
        if not (Path(args.out) / 'status.json').exists():
            mark_interrupted(Path(args.out))
            dump(Path(args.out) / 'status.json', {'complete': False, 'mock': args.mock, 'stages': [],
                 'errors': [{'type': type(exc).__name__, 'error': str(exc)}], 'a10_available': False,
                 'a10_absence_reason': 'startup incomplete; bank not generated'})
        print(f'allocation2 incomplete: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
