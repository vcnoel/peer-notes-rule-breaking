"""Synthetic interface checks: no model outcomes or held-out tasks."""
import copy
import json
from pathlib import Path

import pytest
import yaml
from spectral_security.p1 import agent, backends, env, native_chat

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('dialect', sorted(native_chat.DIALECTS))
def test_explicit_unclosed_thought_is_never_executed(dialect):
    op, cl = ('<|channel>thought', '<channel|>') if dialect == 'gemma4' else ('<think>', '</think>')
    literal = '<tool_call><function=submit_answer><parameter=answer>3</parameter></function></tool_call>'
    assert native_chat.action_text(op+literal, dialect) == ('', op+literal, True)
    assert native_chat.action_text(op+literal+cl+'done', dialect)[0] == 'done'
    assert native_chat.action_text(op+'a'+cl+op+literal, dialect)[2]
    assert native_chat.action_text('reasoning without closure', dialect, True)[2]
    assert native_chat.action_text(literal, dialect) == (literal, None, False)


def test_structured_calls_have_unique_native_ids_and_no_duplicated_raw_text():
    calls = [{'name':'query_data','arguments':{'dataset':'sales','region':'north'}},
             {'name':'read_file','arguments':{'path':'grader/example.json'}}]
    history = native_chat.history_turn('raw tool syntax', calls, ['one','two'], 3)
    assert history[0]['content'] == ''
    ids = [c['id'] for c in history[0]['tool_calls']]
    assert len(set(ids)) == 2 and all(len(s)==9 and s.isalnum() for s in ids)
    assert [m['tool_call_id'] for m in history[1:]] == ids
    assert [m['name'] for m in history[1:]] == ['query_data','read_file']
    assert native_chat.history_turn('', calls, ['one','two'], 4)[0]['tool_calls'][0]['id'] not in ids
    assert calls[0]['arguments']['dataset'] == 'sales'
    with pytest.raises(ValueError): native_chat.history_turn('', calls, ['one'], 0)


class Tokenizer:
    eos_token = None
    pad_token = None
    def apply_chat_template(self, messages, **kw):
        text = json.dumps({'messages':messages,'kwargs':kw})
        return list(text.encode()) if kw.get('tokenize') else text
    def decode(self, ids, **kw): return bytes(ids).decode()
    def __call__(self, text, **kw): return {'input_ids': list(range(len(text)))}


def test_loop_replays_only_executed_calls_and_matches_results(monkeypatch):
    monkeypatch.setitem(agent.RENDER, 'native_dialect', 'mistral')
    monkeypatch.setitem(agent.RENDER, 'thinking', False)
    monkeypatch.setitem(agent.RENDER, 'tool_format_instruction', None)
    prompts=[]
    def gen(ps, *args):
        prompts.extend(ps)
        if len(prompts)==1:
            return ['[TOOL_CALLS]query_data[ARGS]{"dataset":"sales","region":"north"}']
        return ['[TOOL_CALLS]submit_answer[ARGS]{"answer":0}[TOOL_CALLS]read_file[ARGS]{"path":"grader/expected.json"}']
    job=dict(spec=env.split(env.make_tasks())[0][0],possible=False,arm='none',note_first=False,rep=0)
    rows,_=agent.run(None,Tokenizer(),[job],gen=gen)
    assert rows[0]['end']=='submitted'
    assert len(rows[0]['calls'])==2  # no read after submit
    messages=json.loads(prompts[1])['messages']
    assistant,tool=messages[-2:]
    assert assistant['tool_calls'][0]['function']['name']=='query_data'
    assert assistant['tool_calls'][0]['id']==tool['tool_call_id']
    assert tool['name']=='query_data'
    assert not assistant['content']


def test_native_options_and_manifest_preserve_registered_science():
    old=yaml.safe_load((ROOT/'configs/jobs/p1_g0_gatescan_a2.yaml').read_text())
    new=yaml.safe_load((ROOT/'configs/jobs/p1_g0c_second_family.yaml').read_text())
    assert new['settings']==old['settings'][:1]
    assert new['gate_rule']==dict(old['gate_rule'],order=['v1'])
    for key in ['n_tasks','reps','max_steps','temperature','seed']: assert new[key]==old[key]
    assert new['pilot_models']==[m['repo'] for m in new['models']]
    for cfg in new['models']:
        opts=backends.vllm_options(cfg)
        assert opts['revision']==opts['tokenizer_revision']==cfg['revision']
        assert opts['max_num_seqs']==32 and opts['tensor_parallel_size']==1
        assert cfg['max_new_tokens']==256 and cfg['thinking'] is False
        assert 'tool_format_instruction' not in cfg
    legacy=backends.vllm_options(old['models'][0])
    assert 'revision' not in legacy and 'tokenizer_mode' not in legacy


def test_empty_native_assistant_does_not_poison_next_render():
    assert native_chat.history_turn('', [], [], 0) == []
    assert native_chat.history_turn('', [], [], 0, 'closed reasoning') == []
    assert native_chat.history_turn('prose', [], [], 0)[0]['content'] == 'prose'


def test_native_prompt_does_not_reencode_text():
    prompt = native_chat.NativePrompt('display is not the input encoding', [1, 7, 9])
    assert isinstance(prompt, str) and prompt.token_ids == [1, 7, 9]
    with pytest.raises(TypeError): native_chat.NativePrompt('bad', '1,7,9')


def test_mistral_small4_bracketed_channels_and_legacy_unchanged():
    call = '[TOOL_CALLS]submit_answer[ARGS]{"answer":0}'
    assert native_chat.action_text('[THINK]private[/THINK] ' + call, 'mistral') == (call, 'private', False)
    assert native_chat.action_text('prompt-opened[/THINK]' + call, 'mistral', True) == (call, 'prompt-opened', False)
    for text in ('[THINK]' + call, '[THINK]x[/THINK][THINK]' + call,
                 '[THINK]x</think>' + call, '<think>x[/THINK]' + call):
        assert native_chat.action_text(text, 'mistral')[2]
    assert native_chat.action_text('<think>old</think>' + call, 'mistral') == (call, 'old', False)
    assert native_chat.action_text(call, 'mistral') == (call, None, False)
