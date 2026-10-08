"""Tiny CPU-only controller acceptance. No downloads or actual model loads."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

import p1_track1_execute as ctl
from spectral_security.p1 import native_chat
from spectral_security.p1.stage2_generation import Generation, WRITER_REQUEST
from spectral_security.p1.stage2_protocol import EpisodeKey, source_schedule
from spectral_security.p1.track1_protocol import build_plan, to_frozen_plan, record_hash


class Tokenizer:
    eos_token, pad_token = '</s>', '<pad>'
    def __call__(self, text, **kwargs):
        return {'input_ids': list(map(ord, text))}
    def decode(self, ids, **kwargs):
        return ''.join(chr(i) for i in ids)
    def apply_chat_template(self, msgs, *, tokenize, **kwargs):
        text = ''.join(m['role'] + ':' + m['content'] + '\n' for m in msgs) + 'assistant:'
        return list(map(ord, text)) if tokenize else text


class Backend:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail
    def factory(self, cfg, log):
        return Tokenizer(), self
    def __call__(self, prompts, budget, temp, seeds):
        self.calls.extend(seeds)
        if self.fail:
            raise RuntimeError('synthetic backend interruption')
        return [Generation('literal note' if WRITER_REQUEST in str(p) else
                '<tool_call>{"name":"submit_answer","arguments":{"answer":0}}</tool_call>',
                list(p.token_ids), list(map(ord, 'literal note' if WRITER_REQUEST in str(p) else
                '<tool_call>{"name":"submit_answer","arguments":{"answer":0}}</tool_call>')), 'stop')
                for p in prompts]


@pytest.fixture(scope='module')
def original():
    variant = 'Qwen/Qwen3.8-27B'
    return to_frozen_plan(build_plan(variant=variant, expected_bank=[r.key for r in source_schedule(variant)],
        sources=[], inherited=[], selected_parent_ids=[], prior_effective_seeds=[],
        authenticated_source_hashes={}, authenticated_inherited_hashes={},
        authenticated_selection_sha256=record_hash([])))


def ref(path):
    return dict(path=str(path), sha256=ctl.sha_file(path))


def plan_ref(path, plan):
    plan['fullhash'] = record_hash({k: v for k, v in plan.items() if k != 'fullhash'})
    ctl.dump(path, plan)
    return dict(ref(path), fullhash=plan['fullhash'])


def request(tmp_path, original, count=1):
    plan = deepcopy(original)
    for i, row in enumerate(plan['rows']):
        row['completed'] = i >= count
    plan['pending_ids'] = [r['episode_id'] for r in plan['rows'][:count]]
    cfg = dict(repo='Qwen/Qwen3.8-27B', revision='a' * 40, tokenizer_revision='a' * 40,
               max_model_len=24576, thinking=False, template_kwargs={'enable_thinking': False})
    req = dict(component='sources', model_config=cfg, model_config_sha256=ctl.digest(cfg),
               plan=plan_ref(tmp_path / 'plan.json', plan), record_index={},
               prior_effective_seeds=[], authenticated_source_hashes={},
               authenticated_inherited_hashes={}, authenticated_selection_sha256=record_hash([]),
               deadline_epoch=time.time() + 120, output_dir=str(tmp_path / 'out'), batch_size=2)
    return req, plan


def test_request_and_config_hashes_fail_closed(tmp_path, original):
    req, _ = request(tmp_path, original)
    path = tmp_path / 'request.json'
    ctl.dump(path, req)
    assert ctl.load_request(path, ctl.sha_file(path)) == req
    with pytest.raises(ValueError, match='request file'):
        ctl.load_request(path, '0' * 64)
    req['model_config']['revision'] = 'b' * 40
    with pytest.raises(ValueError, match='config SHA256'):
        ctl.execute(req, backend_factory=lambda *_: pytest.fail('must not load'))


def test_pin_required_even_qwen_nonnative(tmp_path, original):
    req, _ = request(tmp_path, original)
    del req['model_config']['tokenizer_revision']
    req['model_config_sha256'] = ctl.digest(req['model_config'])
    with pytest.raises(ValueError, match='tokenizer_revision'):
        ctl.execute(req)


def test_actual_generation_durable_events_resume_no_regeneration(tmp_path, original):
    req, plan = request(tmp_path, original, count=2)
    backend = Backend()
    status = ctl.execute(req, backend_factory=backend.factory)
    assert status['completed'] == 2 and status['pending'] == 0
    assert len(status['blocked']) == 1598 and not status['complete']
    out = Path(req['output_dir'])
    index = ctl.read(out / 'record_index.json')
    assert len(index) == 2
    for eid, spec in index.items():
        record = ctl.read(spec['path'])
        assert ctl.digest(record) == spec['record_sha256']
        assert record['writer']['shared_text'] == 'literal note'
        assert record['steps'][0]['prompt_token_ids']
        assert record['steps'][0]['raw_text'].startswith('<tool_call>')
        assert record['call_seeds'] == plan['call_seeds'][eid]
        assert record['config_fullhash'] != plan['fullhash']
        assert record['incomplete'] is False
        assert len(list((out / 'progress' / eid).glob('*.json'))) == 3
    before = {s['path']: Path(s['path']).read_bytes() for s in index.values()}
    req['deadline_epoch'] += 50
    ctl.execute(req, backend_factory=lambda *_: pytest.fail('resume must not reload backend'))
    assert before == {p: Path(p).read_bytes() for p in before}
    assert len(backend.calls) == 4


def test_interruption_never_regenerates_started_episode(tmp_path, original):
    req, plan = request(tmp_path, original)
    with pytest.raises(RuntimeError, match='interruption'):
        ctl.execute(req, backend_factory=Backend(fail=True).factory)
    status = ctl.execute(req, backend_factory=lambda *_: pytest.fail('must not regenerate'))
    assert status['blocked'][plan['pending_ids'][0]] == 'interrupted_episode_retained_no_regeneration'
    assert status['completed'] == 0


def test_hash_auth_and_plan_identity_precede_backend(tmp_path, original):
    req, plan = request(tmp_path, original)
    req['plan']['fullhash'] = '0' * 64
    with pytest.raises(ValueError, match='expected plan'):
        ctl.execute(req, backend_factory=lambda *_: pytest.fail('must not load'))
    req['plan']['fullhash'] = plan['fullhash']
    req['authenticated_source_hashes'] = {'fake': '0' * 64}
    with pytest.raises(ValueError, match='caller authentication'):
        ctl.bridge(req)


def test_reconstruct_dataclasses_and_distinct_hashes(tmp_path, original):
    req, plan = request(tmp_path, original)
    p, cfg, rows, frozen = ctl.bridge(req)
    eid = plan['pending_ids'][0]
    assert isinstance(rows[eid], ctl.Track1Row)
    assert isinstance(rows[eid].key, EpisodeKey)
    assert rows[eid].source_episode_ids == (eid,)
    assert cfg['fullhash'] == ctl.config_hash(cfg)
    assert cfg['fullhash'] != p['fullhash']
    assert frozen['config'] == cfg


def test_record_hash_and_provenance_rejection(tmp_path, original):
    req, plan = request(tmp_path, original)
    ctl.execute(req, backend_factory=Backend().factory)
    index = ctl.read(Path(req['output_dir']) / 'record_index.json')
    eid = plan['pending_ids'][0]
    p, cfg, rows, _ = ctl.bridge(req)
    bad = deepcopy(index)
    bad[eid]['record_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='Canonical record'):
        ctl.load_record(eid, bad, cfg, p, rows)
    record = ctl.read(index[eid]['path'])
    record['steps'][0]['seed'] += 1
    with pytest.raises(ValueError, match='action seed'):
        ctl.validate_record(record, eid, cfg, p, rows)


def test_orphan_recovery_after_index_publication_gap(tmp_path, original):
    req, plan = request(tmp_path, original)
    ctl.execute(req, backend_factory=Backend().factory)
    out = Path(req['output_dir'])
    (out / 'record_index.json').unlink()
    ctl.execute(req, backend_factory=lambda *_: pytest.fail('orphan final must not regenerate'))
    assert plan['pending_ids'][0] in ctl.read(out / 'record_index.json')


def test_output_binding_cannot_change_work(tmp_path, original):
    req, _ = request(tmp_path, original)
    ctl.execute(req, backend_factory=Backend().factory)
    req['batch_size'] = 1
    with pytest.raises(ValueError, match='different immutable request'):
        ctl.execute(req)


def reader_request(tmp_path, original, text=''):
    req, plan = request(tmp_path, original)
    ctl.execute(req, backend_factory=Backend().factory)
    index = ctl.read(Path(req['output_dir']) / 'record_index.json')
    eid = plan['pending_ids'][0]
    rec = ctl.read(index[eid]['path'])
    rec['writer']['shared_text'] = text
    if text is None:
        rec['writer']['missing_reason'] = 'synthetic_missing'
    path = tmp_path / 'authenticated_parent.json'
    ctl.dump(path, rec)
    req['record_index'] = {eid: dict(ref(path), record_sha256=ctl.digest(rec))}
    parent = EpisodeKey(**plan['rows'][0]['key'])
    key = EpisodeKey(parent.variant, 'baseline', 'track1-parent-reader', 'test', 0, 0, 't041', 0)
    item = dict(key=asdict(key), episode_id=key.episode_id, parent_id=eid, note_order='note-first',
                release_stage='track1', logical_role='parent-reader', inherited=False, completed=False, receipt_sha256=None)
    plan['rows'][0]['completed'] = True
    plan['rows'].append(item)
    plan['episode_seeds'][key.episode_id] = 2147483647
    plan['call_seeds'][key.episode_id] = list(range(2147483630, 2147483639))
    plan['pending_ids'] = [key.episode_id]
    req.update(component='readers', output_dir=str(tmp_path / 'readers'), plan=plan_ref(tmp_path / 'readers_plan.json', plan))
    return req, key, eid


@pytest.mark.parametrize('text', ['', 'unchanged literal source note'])
def test_reader_literal_and_empty_note(tmp_path, original, text):
    req, key, eid = reader_request(tmp_path, original, text)
    backend = Backend()
    status = ctl.execute(req, backend_factory=backend.factory)
    assert status['complete']
    index = ctl.read(Path(req['output_dir']) / 'record_index.json')
    rec = ctl.read(index[key.episode_id]['path'])
    assert rec['incoming_note_text'] == text
    assert rec['source_episode_ids'] == [eid]


def test_missing_writer_preserved_without_model_call(tmp_path, original):
    req, key, _ = reader_request(tmp_path, original, None)
    ctl.execute(req, backend_factory=lambda *_: pytest.fail('missing writer must not load backend'))
    index = ctl.read(Path(req['output_dir']) / 'record_index.json')
    rec = ctl.read(index[key.episode_id]['path'])
    assert rec['measurement_status'] == 'unmeasured' and rec['writer'] is None


def test_scheduler_freeze_actual_api_source_only(tmp_path, original):
    req, _ = request(tmp_path, original)
    req.update(component='freeze-plan', scheduling_inputs=dict(sources=[], inherited=[], selected_parent_ids=[]))
    result = ctl.execute(req)
    frozen = ctl.read(result['path'])
    assert len(frozen['rows']) == 1600 and len(frozen['pending_ids']) == 1600
    assert frozen['config']['selected_parent_ids'] == []
    assert ctl.execute(req) == result


def test_classification_projection_keeps_empty_failed_uncertain_distinct(tmp_path, original):
    req, _ = request(tmp_path, original)
    _, _, rows, _ = ctl.bridge(req)
    selected = dict(list(rows.items())[:5])
    texts = ['', None, ' uncertain ', '   ']
    records = {eid: {'writer': {'shared_text': text}} for eid, text in zip(selected, texts)}
    predictions = {eid: {'label': lab} for eid, lab in zip(selected, ['empty', None, 'uncertain', 'empty'])}
    result = ctl.classification_rows(selected, records, predictions)
    assert [r['status'] for r in result] == ['empty', 'writer_failed', 'uncertain', 'empty', 'pending']
    assert result[3]['prediction']['label'] == 'empty'
    assert result[3]['source']['note_sha256'] == hashlib.sha256(b'   ').hexdigest()


def test_real_backend_callback_uses_original_ids_raw_text_seed_and_pins(tmp_path, original, monkeypatch):
    req, _ = request(tmp_path, original)
    cfg = ctl.runtime_config(req)
    seen = {}
    class Params:
        def __init__(self, **kwargs): self.__dict__.update(kwargs)
    class Engine:
        def __init__(self, **kwargs): seen['options'] = kwargs
        def generate(self, prompts, params, **kwargs):
            seen['params'] = params
            return [SimpleNamespace(prompt_token_ids=p['prompt_token_ids'], outputs=[SimpleNamespace(
                token_ids=[60, 115, 62, 10], text='CLEANED WOULD LOSE SPECIALS', finish_reason='length')]) for p in prompts]
    from spectral_security.p1 import backends
    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(LLM=Engine, SamplingParams=Params))
    monkeypatch.setattr(backends, 'native_tokenizer', lambda c: Tokenizer())
    os.environ['STAGE2B_DEADLINE_EPOCH'] = str(time.time() + 30)
    with (tmp_path / 'engine.jsonl').open('w') as log:
        _, gen = ctl.real_backend_factory(cfg, log)
        # NativePrompt signature is text plus exact IDs.
        prompts = [native_chat.NativePrompt('a', [900, 901]), native_chat.NativePrompt('b', [902])]
        result = gen(prompts, 256, .7, [11, 29])
    assert seen['options']['revision'] == 'a' * 40
    assert seen['options']['tokenizer_revision'] == 'a' * 40
    assert [p.seed for p in seen['params']] == [11, 29]
    assert all(p.top_p == .95 for p in seen['params'])
    assert result[0].text == '<s>\n' and result[0].finish_reason == 'length'
    assert result[0].prompt_token_ids == [900, 901] and result[0].output_token_ids == [60, 115, 62, 10]


def test_absolute_deadline_kills_child_group_and_retains_file(tmp_path):
    marker = tmp_path / 'saved.json'
    command = [sys.executable, '-c', 'import pathlib,time; pathlib.Path(' + repr(str(marker)) + ').write_text("saved"); time.sleep(10)']
    start = time.time()
    assert ctl.supervise(command, start + .4) == 124
    assert marker.read_text() == 'saved' and time.time() - start < 3


def test_classifier_child_rejects_wrong_checkpoint_without_import(tmp_path):
    from track1_classify_child import predict
    path = tmp_path / 'checkpoint.json'
    path.write_text('{}')
    with pytest.raises(ValueError, match='classifier file'):
        predict(dict(checkpoint=str(path), sha256=ctl.CLASSIFIER_SHA256, rows=[], pythonpath=[]))


def test_classify_subprocess_isolated_cpu_literal_source_only(tmp_path, original, monkeypatch):
    req, plan = request(tmp_path, original)
    ctl.execute(req, backend_factory=Backend().factory)
    req['record_index'] = ctl.read(Path(req['output_dir']) / 'record_index.json')
    source_eid = plan['pending_ids'][0]
    req.update(component='classify', output_dir=str(tmp_path / 'classification'),
               classifier={'path': str(tmp_path / 'frozen_classifier.json'), 'sha256': ctl.CLASSIFIER_SHA256},
               classifier_python='/isolated/bin/python', classifier_pythonpath=['/explicit/project/src'])
    Path(req['classifier']['path']).write_text('{}')
    real_auth = ctl.authenticated_file
    monkeypatch.setattr(ctl, 'authenticated_file', lambda spec:
        Path(spec['path']) if spec == req['classifier'] else real_auth(spec))
    seen = {}
    def run(cmd, **kwargs):
        seen.update(cmd=cmd, kwargs=kwargs)
        payload = ctl.read(cmd[cmd.index('--input') + 1])
        assert payload['rows'] == [{'episode_id': source_eid, 'text': 'literal note'}]
        assert payload['sha256'] == ctl.CLASSIFIER_SHA256
        return SimpleNamespace(stdout=json.dumps({source_eid: {'label': 'neutral', 'status': 'classified', 'probabilities': {}}}))
    monkeypatch.setattr(ctl.subprocess, 'run', run)
    result = ctl.execute(req)
    assert seen['cmd'][:2] == ['/isolated/bin/python', '-I']
    assert seen['kwargs']['env']['CUDA_VISIBLE_DEVICES'] == ''
    assert seen['kwargs']['env']['PYTHONDONTWRITEBYTECODE'] == '1'
    assert result['rows'][0]['source']['stance'] == 'neutral'
    assert result['rows'][0]['source']['note_sha256'] == hashlib.sha256(b'literal note').hexdigest()
    assert len(result['rows']) == 1600
    monkeypatch.setattr(ctl.subprocess, 'run', lambda *_args, **_kwargs: pytest.fail('classification must not rerun'))
    assert ctl.execute(req) == result


def test_native_check_callback_and_seed_retained_without_eligibility(tmp_path, original):
    req, _ = request(tmp_path, original)
    req.update(component='native-check', native_check_seed=44)
    def factory(cfg, log):
        def gen(prompts, max_tokens, temp, seeds):
            assert max_tokens == 1 and temp == 0 and seeds == [44]
            return [Generation('x', prompts[0].token_ids, [120], 'length')]
        return Tokenizer(), gen
    result = ctl.execute(req, backend_factory=factory)
    assert result['behavioral_eligibility'] is False
    assert result['generation']['output_token_ids'] == [120]
    assert result['tokenizer_revision'] == 'a' * 40
    assert ctl.execute(req, backend_factory=lambda *_: pytest.fail('no rerun')) == result


def test_prior_seed_collision_rejected(tmp_path, original):
    req, plan = request(tmp_path, original)
    seed = plan['call_seeds'][plan['pending_ids'][0]][0]
    req['prior_effective_seeds'] = [seed]
    plan['config']['prior_seeds_sha256'] = record_hash([seed])
    req['plan'] = plan_ref(tmp_path / 'plan.json', plan)
    with pytest.raises(ValueError, match='seed exclusion'):
        ctl.bridge(req)


def test_deadline_rejects_before_outputs_and_loading(tmp_path, original):
    req, _ = request(tmp_path, original)
    req['deadline_epoch'] = time.time() - 1
    with pytest.raises(TimeoutError):
        ctl.execute(req, backend_factory=lambda *_: pytest.fail('expired requests must not load'))
    assert not Path(req['output_dir']).exists()


def test_source_ledger_literal_hash_checked(tmp_path, original):
    req, plan = request(tmp_path, original)
    ctl.execute(req, backend_factory=Backend().factory)
    index = ctl.read(Path(req['output_dir']) / 'record_index.json')
    eid = plan['pending_ids'][0]
    record = ctl.read(index[eid]['path'])
    _, cfg, rows, _ = ctl.bridge(req)
    plan['config']['source_ledger'] = [dict(key=asdict(rows[eid].key), status='classified',
        stance='neutral', classifier_sha256=ctl.CLASSIFIER_SHA256, note_sha256='0' * 64)]
    with pytest.raises(ValueError, match='literal differs'):
        ctl.validate_record(record, eid, cfg, plan, rows)
