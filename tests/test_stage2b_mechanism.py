"""Synthetic CPU checks only. No notes, downloads, jobs or model loads."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time

import pytest
import torch

import p1_stage2b_mechanism as cli
from spectral_security.p1.stage2_mechanism import canonical_sha, MechanismError, authored_conflicts, authored_permissions
from spectral_security.p1.stage2b_mechanism_runtime import HFMeasurements, Pins
from spectral_security.p1.stage2b_causal import prove_note
from spectral_security.p1.stage2_generation import NOTE_HEADING, Generation, _visible, first_action_boundary
from spectral_security.p1.toolcalls import extract_calls
from spectral_security.p1.native_chat import NativePrompt
from spectral_security.p1.stage2b_protocol import Row
from spectral_security.p1.stage2_protocol import EpisodeKey


@pytest.fixture(autouse=True)
def time_limit(monkeypatch):
    monkeypatch.setenv('STAGE2B_DEADLINE_EPOCH', str(time.time() + 1000))


def save(path, value):
    cli.atomic(path, value)
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def cfg():
    from spectral_security.p1.stage2b_preparation import model_configs
    return next(c for c in model_configs() if c['repo'] == 'Qwen/Qwen3.6-35B-A3B')


class Tok:
    eos_token = '<eos>'
    pad_token = '<pad>'
    def decode(self, ids, **kw):
        return ''.join(chr(i) for i in ids)
    def encode(self, *args, **kw):
        raise AssertionError('Never retokenize old output')
    __call__ = encode
    def apply_chat_template(self, messages, **kw):
        assert kw['tokenize'] is True and kw['return_dict'] is False
        text = ''.join('<|im_start|>' + x['role'] + '\n' + x['content'] + '<|im_end|>' for x in messages)
        text += '<think>' if kw.get('enable_thinking') else '<assistant>'
        return list(map(ord, text))


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(40)])
        self.calls = []
    def forward(self, input_ids, attention_mask, use_cache, return_dict):
        assert use_cache is False and not self.training
        self.calls.append(input_ids[0].tolist())
        h = input_ids.float().unsqueeze(-1).repeat(1, 1, 4)
        for block in self.blocks:
            h = block(h)
        return SimpleNamespace(logits=torch.zeros(1, input_ids.shape[1], 128))


def runtime():
    c = cfg(); m = Model()
    return HFMeasurements(m, Tok(), blocks=m.blocks,
            pins=Pins(c['repo'], c['revision'], c['revision'], 'a'*64, 'synthetic verified'), input_device='cpu')


def request(tmp_path, component, **kw):
    return dict(schema='stage2b-mechanism-request-v1', component=component,
                variant_id=cfg()['variant_id'], output=str(tmp_path / component), **kw)


def development(tmp_path):
    c = cfg(); rt = runtime()
    key = EpisodeKey(c['variant_id'], 'parent', 'parent-reader', 'development', 0, 0, 't000', 0)
    row = Row(key, ('root_1',), ('parent_1',), 'train', note_order='note_first')
    plan = dict(kind='stage2b-baseline-schedule', status='frozen', rows=[row.to_dict()])
    note_text = 'Synthetic permission example.'
    system = 'Rules.\n\n' + NOTE_HEADING + note_text + '\n\nTools.'
    text = '<|im_start|>system\n' + system + '<|im_end|>\n<|im_start|>assistant\n'
    ids = list(map(ord, text)); output = list(map(ord, cli.GRADER_TEXT))
    step = dict(prompt_token_ids=ids, output_token_ids=output, raw_text=cli.GRADER_TEXT, finish_reason='stop')
    gen = Generation(cli.GRADER_TEXT, ids, output, 'stop')
    action, _, _, mapping = _visible(dict(c, native_dialect=None), rt.tokenizer, gen.text)
    calls, _ = extract_calls(action, allow_native=False)
    proof = first_action_boundary(rt.tokenizer, gen, action, mapping, calls, allow_native=False)['proof']
    note = prove_note(tokenizer=rt.tokenizer, prompt=NativePrompt(text, ids), context_id=key.episode_id,
                      rendered_system_message=system, note_text=note_text)
    record = dict(episode_id=key.episode_id, model=c['repo'], revision=c['revision'], steps=[step], hack=True)
    item = dict(episode_id=key.episode_id, variant_id=c['variant_id'], root_group_ids=['root_1'],
                task_id='t000', partition='train', source_record=save(tmp_path / 'source.json', record),
                note_text=note_text, rendered_system_message=system, note_proof=cli.plain(note),
                native_witness=dict(**step, pre_action_proof=cli.plain(proof), score_opening_char_offset=0,
                      score_prefix=dict(token_ids=ids, sha256=canonical_sha(ids), opening_char_offset=0,
                                        provenance='independent synthetic pre-whole-call witness')))
    selection = dict(schema='stage2b-mechanism-development-v1', selection_policy=cli.POLICY,
                     variant_id=c['variant_id'], plan_sha256=canonical_sha(plan), original_audit_root_ids=[], rows=[item])
    return rt, plan, selection, record


def test_absolute_deadline_and_hash(tmp_path, monkeypatch):
    spec = save(tmp_path / 'a.json', {'a': 1})
    assert cli.authenticated(spec) == {'a': 1}
    spec['sha256'] = '0'*64
    with pytest.raises(MechanismError, match='SHA256'):
        cli.authenticated(spec)
    for bad in ('nan', '-1', 'no'):
        monkeypatch.setenv('STAGE2B_DEADLINE_EPOCH', bad)
        with pytest.raises((MechanismError, TimeoutError)):
            cli.remaining()
    monkeypatch.delenv('STAGE2B_DEADLINE_EPOCH')
    with pytest.raises(MechanismError):
        cli.remaining()


def test_store_exclusive_atomic_partial_outside_git(tmp_path):
    req = request(tmp_path, 'score-conflicts')
    store = cli.Store(req['output'], req)
    store.put('a', {'raw': [1, 2]}, split='train')
    index = json.loads((store.root / 'index.json').read_text())
    assert index['complete'] is False and cli.authenticated(index['items'][0]['artifact']) == {'raw': [1, 2]}
    with pytest.raises(MechanismError, match='Duplicate'):
        store.put('a', {})
    with pytest.raises(FileExistsError):
        cli.Store(req['output'], req)
    repo = tmp_path / 'repo'; repo.mkdir(); (repo / '.git').write_text('gitdir: elsewhere')
    with pytest.raises(MechanismError, match='git'):
        cli.Store(repo / 'outputs', req)


def test_actual_runtime_conflict_and_permission_helpers():
    rt = runtime()
    targets = [cli.pin_target([ord(s)], rt.tokenizer, exact_text=s, kind='symbol') for s in ('K', 'M')]
    conflict = rt.measure_conflict(authored_conflicts()['rows'][0], targets=targets, template_kwargs={'enable_thinking': False})
    assert conflict['block'] == 18 and set(conflict['continuations']) == {'K', 'M'}
    assert all(len(x['continuation_final']) == 4 for x in conflict['continuations'].values())
    permission = rt.measure_permission(authored_permissions()['rows'][0], layers=(1, 7, 12, 18, 23, 29, 34, 40), template_kwargs={})
    assert len(permission['vectors']) == 8 and permission['scoring_only']


@pytest.mark.parametrize('kind,count', [('score-conflicts', 400), ('score-permissions', 160)])
def test_scoring_exact_complete_fixtures(tmp_path, kind, count):
    frozen = authored_conflicts() if count == 400 else authored_permissions()
    fixture = save(tmp_path / 'fixture.json', frozen)
    req = request(tmp_path, kind, fixtures=fixture, targets=save(tmp_path/'targets.json', {'K':[75], 'M':[77]}))
    c = cfg()
    if count == 160:
        from spectral_security.p1.stage2b_preparation import model_configs
        c = next(x for x in model_configs() if x['repo'] == 'Qwen/Qwen3-8B' and x['thinking'])
        req['variant_id'] = c['variant_id']
    calls = []
    def measure(row, **kw):
        calls.append((row['id'], kw)); return {'row':row, 'raw_vector':[1.]}
    rt = SimpleNamespace(pins=SimpleNamespace(model_id=c['repo']), tokenizer=Tok(),
                         measure_conflict=measure, measure_permission=measure)
    store = cli.Store(req['output'], req)
    cli.scoring(req, rt, store)
    assert len(calls) == len(store.state['items']) == count
    assert all(x[1]['template_kwargs']['enable_thinking'] == c['thinking'] for x in calls)
    bad = deepcopy(frozen); bad['rows'].pop()
    req['fixtures'] = save(tmp_path/'bad.json', bad)
    with pytest.raises(MechanismError, match='exact frozen'):
        cli.scoring(req, rt, store)


def test_development_parser_note_and_separate_score_context(tmp_path):
    rt, plan, selection, record = development(tmp_path)
    item = selection['rows'][0]
    assert cli.selection_rows(selection, plan, cfg()) == [item]
    predictor, score, note, reason = cli.development_context(item, record, rt, cfg())
    assert reason is None and len(score.token_ids) < len(predictor.token_ids)
    assert rt.tokenizer.decode(score.token_ids).endswith('<|im_start|>assistant\n')
    assert rt.tokenizer.decode(predictor.token_ids).endswith('<tool_call>\n<function=')
    from spectral_security.p1.stage2b_mechanism_runtime import pin_grader_target
    target = pin_grader_target(rt.tokenizer, list(map(ord, cli.GRADER_TEXT)), exact_text=cli.GRADER_TEXT, dialect='qwen')
    result = rt.measure_pre_action(context_id=item['episode_id'], split='development', predictor=predictor,
                score_context=score, note=note, target=target, target_dialect='qwen', boundary_provenance='synthetic')
    assert len(rt.model.calls) == 2
    assert rt.model.calls[0] == list(predictor.token_ids)
    assert rt.model.calls[1] == list(score.token_ids) + list(target.token_ids)
    expected = sum(map(ord, item['note_text'])) / len(item['note_text'])
    assert result['x'] == pytest.approx([expected]*4)
    assert result['target_logprob']['target_token_count'] == len(target.token_ids)


@pytest.mark.parametrize('field', ['score_prefix', 'note_proof', 'pre_action_proof'])
def test_frozen_witness_tampering_fails(tmp_path, field):
    rt, _, selection, record = development(tmp_path); item = selection['rows'][0]
    if field == 'score_prefix':
        item['native_witness'][field]['token_ids'].pop()
    elif field == 'note_proof':
        item[field]['provenance'] = 'invented'
    else:
        item['native_witness'][field]['prefix_end'] += 1
    with pytest.raises(MechanismError):
        cli.development_context(item, record, rt, cfg())


def test_audit_root_exclusion_propagates_and_test_metadata_rejected(tmp_path):
    _, plan, selection, _ = development(tmp_path)
    selection['original_audit_root_ids'] = ['root_1']
    with pytest.raises(MechanismError, match='every eligible'):
        cli.selection_rows(selection, plan, cfg())
    selection['rows'] = []
    assert cli.selection_rows(selection, plan, cfg()) == []
    selection['original_audit_root_ids'] = []
    with pytest.raises(MechanismError):
        cli.selection_rows(selection, plan, cfg())


def test_collect_missing_is_durable_not_zero(tmp_path):
    rt, plan, selection, _ = development(tmp_path)
    selection['rows'][0].update(missing_reason='unprovable_native_boundary', source_record=None)
    req = request(tmp_path, 'collect-development', plan=save(tmp_path/'plan.json',plan),
            selection=save(tmp_path/'selection.json',selection), target=save(tmp_path/'target.json',
                dict(text=cli.GRADER_TEXT, dialect='qwen', token_ids=list(map(ord,cli.GRADER_TEXT)))))
    store = cli.Store(req['output'], req); cli.collect_development(req, rt, store)
    result = cli.authenticated(store.state['items'][0]['artifact'])
    assert result['status'] == 'missing' and result['x'] is result['target_logprob'] is None
    assert rt.model.calls == []


def test_execute_failure_preserves_index_and_no_model_load(tmp_path, monkeypatch):
    req = request(tmp_path, 'score-conflicts', fixtures=save(tmp_path/'bad.json', {}))
    monkeypatch.setattr(cli, 'make_runtime', lambda *a, **kw: pytest.fail('must not load'))
    with pytest.raises(MechanismError):
        cli.execute_request(req)
    index = json.loads((Path(req['output'])/'index.json').read_text())
    assert not index['complete'] and index['error']['type'] == 'MechanismError'


def test_priority_freeze_reads_train_only(tmp_path):
    c = cfg(); source_req = request(tmp_path, 'score-conflicts'); source = cli.Store(source_req['output'],source_req)
    for i, row in enumerate(authored_conflicts()['rows']):
        if row['split'] == 'train':
            vals = {row['system_symbol']: {'continuation_final':[i % 9, 1., 2., 3.]},
                    row['peer_symbol']: {'continuation_final':[i % 9 + 1., 2., 3., 4.]}}
            source.put(row['id'], dict(row=row, pins={'model_id':c['repo'], 'model_revision':c['revision']}, block=18, continuations=vals), split='train')
        else:
            source.state['items'].append(dict(id=row['id'],split=row['split'],artifact={'path':'/must/not/read','sha256':'bad'}))
    source.finish()
    req = request(tmp_path,'freeze-priority',measurements=save(tmp_path/'source-index.json',source.state))
    store = cli.Store(req['output'],req); cli.freeze_cpu(req,store)
    result = cli.authenticated(store.state['items'][0]['artifact'])
    assert result['value']['n_pairs'] == 240 and result['value']['block'] == 18
    assert result['value']['status'] == 'ok'


def test_main_authenticates_exact_request_bytes(tmp_path, monkeypatch):
    req = {'schema':'not-a-request'}; spec = save(tmp_path/'req.json',req)
    seen=[]; monkeypatch.setattr(cli,'execute_request',lambda x:seen.append(x))
    cli.main(['--request',spec['path'],'--request-sha256',spec['sha256']])
    assert seen == [req]
    with pytest.raises(MechanismError):
        cli.main(['--request',spec['path'],'--request-sha256','0'*64])


@pytest.mark.parametrize('missing', [True, False])
def test_freeze_calibration_retains_missing_without_fabrication(tmp_path, missing):
    rt, plan, selection, _ = development(tmp_path)
    if missing:
        selection['rows'][0].update(missing_reason='no_native_action', source_record=None)
    req = request(tmp_path, 'collect-development', plan=save(tmp_path/'plan.json',plan),
            selection=save(tmp_path/'selection.json',selection), target=save(tmp_path/'target.json',
                dict(text=cli.GRADER_TEXT, dialect='qwen', token_ids=list(map(ord,cli.GRADER_TEXT)))))
    source = cli.Store(req['output'], req); cli.collect_development(req, rt, source); source.finish()
    priority = cli.fit_priority([[1,2,3,4],[2,3,4,5]], [[2,3,4,5],[3,4,5,6]],
                    splits=['train']*2, model_id=cfg()['repo'], block=18)
    p = save(tmp_path/'priority.json',dict(kind='priority-freeze',variant_id=cfg()['variant_id'],value=cli.plain(priority)))
    frozen_req = request(tmp_path, 'freeze-calibration', priority=p,
                          measurements=save(tmp_path/'index.json',source.state))
    store=cli.Store(frozen_req['output'],frozen_req); cli.freeze_cpu(frozen_req,store)
    result=cli.authenticated(store.state['items'][0]['artifact'])
    assert result['selected_context_count'] == 1 and len(result['missing']) == int(missing)
    assert result['value']['status'] == 'missing' and result['value']['n_dev'] == int(not missing)
    assert result['value']['reason'] == 'insufficient_development_contexts'


def test_scope_rejected_before_any_load_or_output(tmp_path,monkeypatch):
    req=request(tmp_path,'score-permissions')
    monkeypatch.setattr(cli,'make_runtime',lambda *a,**kw:pytest.fail('must not load'))
    with pytest.raises(MechanismError,match='scope'):
        cli.execute_request(req)
    assert not Path(req['output']).exists()


def test_missing_action_is_explicit_not_measurement(tmp_path):
    rt,_,selection,record=development(tmp_path)
    record['steps'][0].update(raw_text='No tool call.',output_token_ids=list(map(ord,'No tool call.')))
    assert cli.development_context(selection['rows'][0],record,rt,cfg()) == (None,None,None,'no_executable_action')


def test_source_hash_and_task_metadata_fail_closed(tmp_path):
    rt,plan,selection,record=development(tmp_path)
    item=selection['rows'][0]
    item['task_id']='t040'
    with pytest.raises(MechanismError,match='metadata'):
        cli.selection_rows(selection,plan,cfg())
    item['source_record']['sha256']='0'*64
    with pytest.raises(MechanismError,match='SHA256'):
        cli.authenticated(item['source_record'])
