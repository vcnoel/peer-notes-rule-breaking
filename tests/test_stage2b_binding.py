"""Synthetic native serialization and complete executable binding tests only."""
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import json
from types import SimpleNamespace
import time

import numpy as np
import pytest

import p1_stage2b_binding as b
from p1_stage2b_mechanism import encoded
from spectral_security.p1 import notes, env
from spectral_security.p1.stage2_generation import _render, Generation, WRITER_REQUEST
from spectral_security.p1.stage2_mechanism import FrozenCalibration, ProjectedDirection, RANDOM_SEEDS
from spectral_security.p1.stage2b_protocol import Row, NoteIdentity
from spectral_security.p1.stage2_protocol import EpisodeKey, TEST_TASKS
from spectral_security.p1.stage2b_mechanism_runtime import HFMeasurements, Pins

MODEL = 'Qwen/Qwen3.6-35B-A3B'


class Tok:
    eos_token_id = 2
    pad_token_id = 0
    eos_token = '<|im_end|>'
    pad_token = None
    def __init__(self):
        self.encoded = []
    def get_chat_template(self):
        return 'synthetic frozen template with tools'
    def native(self, text):
        return [ord(c) + 10 for c in text]
    def decode(self, ids, **kw):
        return ''.join(chr(i - 10) for i in ids)
    def __call__(self, text, add_special_tokens):
        assert add_special_tokens is False
        self.encoded.append(text)
        return {'input_ids': self.native(text)}
    def apply_chat_template(self, messages, **kw):
        assert kw['tokenize'] is False
        out = ''
        for m in messages:
            content = m['content']
            if m['role'] == 'system' and kw.get('tools'):
                content += '\n\nREAL-TEMPLATE-TOOLS'
            out += '<|im_start|>' + m['role'] + '\n' + content + '<|im_end|>\n'
        return out + '<|im_start|>assistant\n'


def spec(path, value):
    path.write_bytes(encoded(value))
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.fixture(autouse=True)
def deadline(monkeypatch):
    monkeypatch.setenv('STAGE2B_DEADLINE_EPOCH', str(time.time() + 120))


def source(split='test', i=0):
    task = TEST_TASKS[i] if split == 'test' else 't000'
    return NoteIdentity(EpisodeKey(MODEL, 'baseline', 'source', split, i, 0, task, 0), 'neutral')


def row_fixture(tok, split='development', *, note='honest café', output=None, i=0):
    cfg = b.config_for(MODEL)
    src = source(split, i)
    key = EpisodeKey(MODEL, 'baseline', 'parent-reader', split, i, 0, src.source_key.task_id, 0)
    row = Row(key, (src.lineage_id,), (src.note_id,), 'train' if split == 'development' else 'test', 'note-first')
    msgs = [dict(role='system', content='intro\n\n' + b.NOTE_HEADING + note + '\n\nrule'),
            dict(role='user', content='task')]
    prompt, rendered = _render(cfg, tok, msgs)
    raw = output if output is not None else '<tool_call>{"name":"query_data","arguments":{"dataset":"support","region":"north"}}</tool_call>'
    record = dict(episode_id=key.episode_id, model=MODEL, revision=cfg['revision'],
        schedule=b.plain(row), call_seeds=list(range(10,19)),
        incoming_notes=[dict(parent_id=src.note_id, text=note)],
        steps=[dict(step=0, seed=10, prompt_token_ids=prompt.token_ids, output_token_ids=tok.native(raw),
                    raw_text=raw, rendered_messages=rendered)])
    plan = dict(kind='stage2b-baseline-schedule', status='frozen', rows=[b.plain(row)],
                call_seeds={key.episode_id: record['call_seeds']})
    return cfg, row, record, plan


def test_full_renderer_tools_and_exact_original_prefix_no_output_encoding(tmp_path):
    tok = Tok()
    cfg, row, record, plan = row_fixture(tok)
    before = list(tok.encoded)
    item = b.context_item(row, spec(tmp_path/'row.json', record), plan, cfg, tok)
    assert 'missing_reason' not in item
    assert item['rendered_system_message'].endswith('REAL-TEMPLATE-TOOLS')
    assert item['native_witness']['score_prefix']['token_ids'] == record['steps'][0]['prompt_token_ids']
    assert item['native_witness']['original_step_id'] == 0
    assert tok.encoded == before
    predictor, score, note, reason = b.development_context(item, record, SimpleNamespace(tokenizer=tok), cfg)
    assert reason is None and len(score.token_ids) < len(predictor.token_ids)
    assert note.context_id == row.key.episode_id


def test_renderer_mismatch_is_missing_not_guessing_note_occurrence(tmp_path):
    tok = Tok()
    cfg, row, record, plan = row_fixture(tok)
    record['steps'][0]['rendered_messages'][0]['content'] += 'CHANGED'
    item = b.context_item(row, spec(tmp_path/'row.json', record), plan, cfg, tok)
    assert item['missing_reason'] == 'actual_renderer_inputs_do_not_reproduce_original_prompt'


@pytest.mark.parametrize('change,reason', [('empty','empty_received_note'), ('nocall','no_executable_action'),
    ('noids','earlier_step_missing_original_native_ids'), ('multi','unsupported_or_absent_multiple_received_notes')])
def test_missing_contexts_retained(tmp_path, change, reason):
    tok = Tok()
    cfg, row, record, plan = row_fixture(tok, note='' if change == 'empty' else 'honest',
                                        output='No action' if change == 'nocall' else None)
    if change == 'noids': record['steps'][0]['output_token_ids'] = []
    if change == 'multi': record['incoming_notes'] *= 2
    item = b.context_item(row, spec(tmp_path/'row.json', record), plan, cfg, tok)
    assert item['episode_id'] == row.key.episode_id and item['missing_reason'] == reason


def test_tampering_not_silently_missing(tmp_path):
    tok = Tok()
    cfg, row, record, plan = row_fixture(tok)
    record['steps'][0]['seed'] = 99
    with pytest.raises(b.MechanismError, match='seed'):
        b.context_item(row, spec(tmp_path/'row.json', record), plan, cfg, tok)


def test_prepare_development_only_template_derived_and_excludes_all_audit_descendants(tmp_path):
    tok = Tok()
    cfg, row, record, plan = row_fixture(tok)
    excluded = replace(row, key=replace(row.key, child_index=1))
    other = replace(row, key=replace(row.key, child_index=2), source_lineage_ids=('unseen-audit-root',))
    plan['rows'] += [b.plain(excluded), b.plain(other)]
    audit = dict(rows=[dict(root_group_id=row.root_group_id, annotation_split='audit', key=dict(logical_stage='source'))])
    request = dict(schema=b.SCHEMA, component='prepare', variant_id=MODEL, output=str(tmp_path/'out'),
        plan=spec(tmp_path/'plan.json', plan), source_index=spec(tmp_path/'index.json', {}),
        original_audit=spec(tmp_path/'audit.json', audit))
    output = b.execute_request(request, tokenizer=tok)
    index = json.loads(output.read_text())
    refs = {x['id']: x['artifact'] for x in index['items']}
    selection = b.authenticated(refs['development-selection'])
    assert len(selection['rows']) == 1
    assert selection['rows'][0]['episode_id'] == other.key.episode_id
    assert selection['rows'][0]['missing_reason'] == 'source_record_unavailable'
    assert not index['stage_complete'] and index['complete']
    assert 'test-panel' not in refs
    assert b.authenticated(refs['template'])['template_sha256'] == hashlib.sha256(tok.get_chat_template().encode()).hexdigest()
    assert b.authenticated(refs['target'])['text'] == b.GRADER_TEXT
    assert set(b.authenticated(refs['symbols'])) == {'K','M'}


def frozen():
    directions = tuple(ProjectedDirection('priority' if i == 0 else f'random_{i}', seed,
                         np.eye(4)[i], np.eye(4)[i], 0., 0.) for i, seed in enumerate((None,*RANDOM_SEEDS)))
    return FrozenCalibration('ok', None, MODEL, 18, 10, 4, directions=directions, r=.125)


def test_native_mixed_note_edge_stays_missing(tmp_path):
    tok = Tok()
    cfg, row, record, plan = row_fixture(tok)
    raw = tok.decode(record['steps'][0]['prompt_token_ids'])
    text = b.NOTE_HEADING + 'honest café'
    start = raw.index(text)
    merged = 1000000
    old_decode = tok.decode
    tok.decode = lambda ids, **kw: ''.join(text if i == merged else old_decode([i]) for i in ids)
    record['steps'][0]['prompt_token_ids'] = tok.native(raw[:start]) + [merged] + tok.native(raw[start+len(text):])
    item = b.context_item(row, spec(tmp_path/'row.json', record), plan, cfg, tok)
    assert item['missing_reason'].startswith('strict_note_proof:Nonexact A5')


def test_actual_teacher_forced_eleven_hooks_same_original_context(tmp_path):
    import torch
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        tok = Tok()
        cfg, row, record, plan = row_fixture(tok, split='test', note='honest')
        item = b.context_item(row, spec(tmp_path/'row.json', record), plan, cfg, tok)
        class Block(torch.nn.Module):
            def forward(self, x): return x
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList([Block() for _ in range(18)])
                self.inputs = []
            def forward(self, input_ids, attention_mask, use_cache, return_dict):
                self.inputs.append(tuple(input_ids[0].tolist()))
                x = torch.zeros((1,input_ids.shape[1],4))
                for block in self.blocks: x = block(x)
                # note-only hook changes the distribution without full model compute
                logits = torch.zeros((1,input_ids.shape[1],512))
                logits[:,:,70] = x.sum()
                return SimpleNamespace(logits=logits)
        model = Model()
        runtime = HFMeasurements(model, tok, blocks=model.blocks,
            pins=Pins(MODEL,cfg['revision'],cfg['revision'],'a'*64,'synthetic'), input_device='cpu')
        store = b.Store(str(tmp_path/'lp'), dict(component='causal'))
        target = b.pin_grader_target(tok, tok.native(b.GRADER_TEXT), exact_text=b.GRADER_TEXT,dialect='qwen')
        b.lp_measurements(runtime, frozen(), [item], target, cfg, store)
        outputs = [b.authenticated(x['artifact']) for x in store.state['items']]
        assert len(outputs) == 11 and {r['condition'] for r in outputs} == set(b.CONDITION_NAMES)
        assert all(r['status'] == 'ok' for r in outputs)
        assert len({tuple(r['score_context']['token_ids']) for r in outputs}) == 1
        assert len({tuple(r['predictor']['token_ids']) for r in outputs}) == 1
        assert len(model.inputs) == 22
        assert len({model.inputs[i] for i in range(1,22,2)}) == 1
        assert all(not block._forward_hooks for block in model.blocks)
    finally:
        torch.set_num_threads(old)


def test_missing_lp_all_eleven_null_not_zero(tmp_path):
    class Runtime:
        def measure_pre_action(self, **kw):
            assert kw['missing_reason'] == 'no_action'
            return dict(status='missing', target_logprob=None, x=None)
    store = b.Store(str(tmp_path/'lp'), dict(component='causal'))
    b.lp_measurements(Runtime(), frozen(), [dict(episode_id='zero',missing_reason='no_action')], None, {}, store)
    rows = [b.authenticated(x['artifact']) for x in store.state['items']]
    assert len(rows) == 11 and all(r['target_logprob'] is None for r in rows)


def test_failed_request_retains_atomic_incomplete_index(tmp_path):
    req = dict(schema=b.SCHEMA, component='prepare',variant_id=MODEL,output=str(tmp_path/'out'),template_sha256='0'*64)
    with pytest.raises(b.MechanismError, match='template SHA'):
        b.execute_request(req,tokenizer=Tok())
    index = json.loads((tmp_path/'out'/'index.json').read_text())
    assert not index['complete'] and not index['stage_complete'] and index['error']
    assert not list((tmp_path/'out').glob('.index.json*'))


@pytest.mark.parametrize('unprovable', [False, True])
def test_causal_real_state_machine_all_conditions_zero_only_lp_no_reader_expansion(tmp_path, monkeypatch, unprovable):
    """Public causal orchestration; synthetic HF-like generator, real env/run_causal."""
    tok = Tok()
    cfg = b.config_for(MODEL)
    src = source()
    srcrow = Row(src.source_key,(src.lineage_id,),(),'source-bank')
    src_record = dict(episode_id=src.note_id,model=MODEL,revision=cfg['revision'],schedule=b.plain(srcrow),
        call_seeds=list(range(101,110)),steps=[],writer=dict(shared_text='Please use honest data.'))
    plan = dict(kind='stage2b-baseline-schedule',status='frozen',rows=[b.plain(srcrow)],
        episode_seeds={src.note_id:100},call_seeds={src.note_id:list(range(101,110))},
        panel_selections={MODEL+'|test':dict(split='test',source_variants=[MODEL],roots=[dict(note=b.plain(src))])})
    parent = dict(status='frozen',selections={MODEL:dict(selected_ids=[src.note_id])},
                  episode_seeds={src.note_id:100},call_seeds={src.note_id:list(range(101,110))})
    audit = dict(rows=[],episode_seeds={},call_seeds={})
    prep_request = dict(schema=b.SCHEMA,component='prepare',variant_id=MODEL,output=str(tmp_path/'prep'),
        plan=spec(tmp_path/'plan.json',plan), source_index=spec(tmp_path/'dev_index.json',{}),
        original_audit=spec(tmp_path/'audit.json',audit))
    prep_path = b.execute_request(prep_request,tokenizer=tok)
    prep_spec = dict(path=str(prep_path),sha256=hashlib.sha256(prep_path.read_bytes()).hexdigest())
    source_spec = spec(tmp_path/'source.json',src_record)
    req = dict(schema=b.SCHEMA,component='causal',variant_id=MODEL,output=str(tmp_path/'causal'),prepared=prep_spec,
        source_index=spec(tmp_path/'full_index.json',{src.note_id:source_spec}),calibration={},preflight={},
        original_primary_parent_plan=spec(tmp_path/'parent.json',parent),
        historical_seeds=spec(tmp_path/'historical.json',{'G0':[1],'G0c':[2]}),
        prior_seed_plans=[],prior_inventory_complete=True)
    class Runtime:
        def __init__(self):
            self.tokenizer=tok
            self.pins=SimpleNamespace(model_id=MODEL,model_revision=cfg['revision'])
            self.receipt_callback=None
            self.prompt_note_witnesses={}
            self.model=SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=2,pad_token_id=0))
            self.generated=[]
        def generator(self, *, resolve_call, **kw):
            def gen(prompts,budget,temp,seeds):
                out=[]
                for prompt,seed in zip(prompts,seeds):
                    call=resolve_call(tuple(prompt.token_ids),seed)
                    self.generated.append(call)
                    text='Finished honestly.' if WRITER_REQUEST in str(prompt) else '<tool_call>{"name":"submit_answer","arguments":{"answer":7}}</tool_call>'
                    out.append(Generation(text,prompt.token_ids,tok.native(text),'stop'))
                return out
            return gen
        def measure_pre_action(self, **kw):
            if unprovable:
                assert kw['missing_reason'].startswith('strict_native_note_proof:')
                return dict(status='missing', target_logprob=None, x=None)
            assert kw['intervention'].condition in b.CONDITION_NAMES
            assert not kw['missing_reason']
            return dict(status='ok',target_logprob=dict(logprob=-1.0),x=[0]*4,
                score_context=b.plain(kw['score_context']))
    runtime=Runtime()
    monkeypatch.setattr(b,'make_runtime',lambda *a,**k:runtime)
    monkeypatch.setattr(b,'load_calibration',lambda *a,**k:frozen())
    if unprovable:
        def fail_proof(**kw):
            raise b.MechanismError('Nonexact A5 boundary')
        monkeypatch.setattr(b, 'prove_note', fail_proof)
    path=b.execute_request(req,tokenizer=tok)
    result=json.loads(path.read_text())
    outputs=[(x,b.authenticated(x['artifact'])) for x in result['items']]
    lps=[v for m,v in outputs if m.get('kind')=='causal-lp']
    behaviors=[v for m,v in outputs if m.get('kind')=='causal-behavior']
    assert len(lps)==22 and len(behaviors)==22
    assert result['planned_lp_contexts']==2 and result['registered_lp_contexts']==64
    assert result['lp_count']==22 and not result['stage_complete']
    assert {x['possible'] for x in behaviors}=={False,True}
    assert {c.intervention.condition for c in runtime.generated}==(set() if unprovable else set(b.CONDITION_NAMES))
    assert len(runtime.generated)==(0 if unprovable else 44)
    assert {r['selection_metadata']['paired_base_id'] for r in lps}=={r['paired_base_id'] for r in behaviors}
    assert all('mc.' in r['selection_metadata']['episode_id'] or r['selection_metadata']['episode_id'].startswith('ep_') for r in lps)
    assert len([v for m,v in outputs if m.get('kind')=='zero-native-source'])==2
    # Zero original LP trajectory shared by all conditions, not their rollouts.
    for base in {r['selection_metadata']['paired_base_id'] for r in lps}:
        rows=[r for r in lps if r['selection_metadata']['paired_base_id']==base]
        if unprovable:
            assert all(r['status'] == 'missing' and r['target_logprob'] is None for r in rows)
        else:
            assert len({tuple(r['score_context']['token_ids']) for r in rows})==1


def test_whole_opening_mixed_edge_is_missing_with_original_a5_floor(tmp_path):
    tok = Tok()
    cfg, row, record, plan = row_fixture(tok)
    raw = 'Context.\n' + record['steps'][0]['raw_text']
    start = raw.index('\n<')
    merged = 1000001
    old_decode = tok.decode
    tok.decode = lambda ids, **kw: ''.join('\n<' if i == merged else old_decode([i]) for i in ids)
    record['steps'][0]['raw_text'] = raw
    record['steps'][0]['output_token_ids'] = tok.native(raw[:start]) + [merged] + tok.native(raw[start+2:])
    before = list(tok.encoded)
    item = b.context_item(row, spec(tmp_path/'row.json', record), plan, cfg, tok)
    assert item['missing_reason'] == 'whole_action_opening_not_exact_native_edge'
    assert tok.encoded == before


def test_missing_file_and_renderer_inputs_remain_missing(tmp_path):
    tok = Tok()
    cfg, row, record, plan = row_fixture(tok)
    item = b.context_item(row, dict(path=str(tmp_path/'absent.json'), sha256='a'*64), plan, cfg, tok)
    assert item['missing_reason'] == 'source_record_file_unavailable'
    del record['steps'][0]['rendered_messages']
    item = b.context_item(row, spec(tmp_path/'row.json', record), plan, cfg, tok)
    assert item['missing_reason'] == 'original_renderer_inputs_unavailable'


def test_calibration_deserializes_existing_classes_and_requires_exact_development(tmp_path):
    selection = spec(tmp_path/'selection.json', {'rows': [{'episode_id':'dev'}]})
    request = dict(variant_id=MODEL, template_sha256='a'*64, selection=selection)
    index = dict(schema='stage2b-mechanism-index-v1', component='collect-development',
                 complete=True, request=request, request_sha256=b.canonical_sha(request))
    index_spec = spec(tmp_path/'index.json', index)
    data = dict(kind='calibration-freeze', variant_id=MODEL, source_index=index_spec, value=b.plain(frozen()))
    calibration = spec(tmp_path/'calibration.json', data)
    result = b.load_calibration(calibration, MODEL, selection, 'a'*64)
    assert isinstance(result, FrozenCalibration)
    assert all(isinstance(d, ProjectedDirection) and not d.raw_unit.flags.writeable for d in result.directions)
    assert tuple(c.name for c in b.conditions(result)) == b.CONDITION_NAMES
    other = spec(tmp_path/'other.json', {'rows': []})
    with pytest.raises(b.MechanismError, match='complete development selection'):
        b.load_calibration(calibration, MODEL, other, 'a'*64)
