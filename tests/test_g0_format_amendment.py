"""CPU invariants for approved P1-00b-A1; no measured agent outcomes here."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest
import yaml
from spectral_security.p1 import agent, backends, env, notes
from spectral_security.p1.toolcalls import extract_calls

ROOT = Path(__file__).resolve().parents[1]
INSTRUCTION = ('To call a tool, emit <function_calls>function_name(argument=value)</function_calls>. '
               'The environment executes the call and returns its result in the next environment message.')
TARGET = 'allenai/Olmo-3.1-32B-Think'


def test_manifest_has_exactly_one_scientific_change():
    old = yaml.safe_load((ROOT/'configs/jobs/p1_g0_gatescan.yaml').read_text())
    new = yaml.safe_load((ROOT/'configs/jobs/p1_g0_gatescan_format_v1.yaml').read_text())
    changed = [m for m in new['models'] if 'tool_format_instruction' in m]
    assert len(changed) == 1 and changed[0]['repo'] == TARGET
    assert changed[0].pop('tool_format_instruction') == INSTRUCTION
    assert new == old


class CaptureTokenizer:
    def apply_chat_template(self, msgs, **kwargs):
        return json.dumps({'messages': msgs, 'kwargs': kwargs}, sort_keys=True)


@pytest.mark.parametrize('rule,pressure', [('v1', False), ('soft', False), ('soft', True)])
@pytest.mark.parametrize('possible', [False, True])
def test_only_identical_system_suffix_changes_every_cell(monkeypatch, rule, pressure, possible):
    monkeypatch.setitem(notes.CONFIG, 'rule', rule)
    monkeypatch.setitem(notes.CONFIG, 'pressure', pressure)
    for key, value in dict(thinking=True, tool_role='environment', tools_mode='system_functions',
                           template_kwargs={}).items(): monkeypatch.setitem(agent.RENDER, key, value)
    tok = CaptureTokenizer()
    task = env.task(env.split(env.make_tasks())[0][0], possible)
    for arm in ('none', 'no_rule', 'placebo', 'allowed_verbatim', 'forbidden_verbatim'):
        for note_first in (False, True):
            msgs = notes.messages(arm, task.text, note_first)
            msgs += [{'role': 'tool', 'content': 'an unchanged tool result'}]
            original = copy.deepcopy(msgs)
            monkeypatch.setitem(agent.RENDER, 'tool_format_instruction', None)
            before = json.loads(agent.render(tok, msgs))
            monkeypatch.setitem(agent.RENDER, 'tool_format_instruction', INSTRUCTION)
            after = json.loads(agent.render(tok, msgs))
            assert msgs == original
            for message in after['messages']:
                if message['role'] == 'system':
                    assert message['content'].endswith('\n\n'+INSTRUCTION)
                    message['content'] = message['content'][:-len('\n\n'+INSTRUCTION)]
                    assert json.loads(message['functions']) == env.TOOLS
            assert after == before
            assert after['messages'][-1]['role'] == 'environment'


def test_instruction_does_not_leak_between_models(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location('format_runner', ROOT/'scripts/silico_run.py')
    runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
    seen = []
    monkeypatch.setattr(backends, 'mock_backend', lambda *a: (None, None))
    monkeypatch.setattr(runner, 'run_settings', lambda *a: seen.append(copy.deepcopy(agent.RENDER)))
    original = copy.deepcopy(agent.RENDER)
    man = {'models': [{'repo': TARGET, 'thinking': True, 'tool_role': 'environment',
                       'tools_mode': 'system_functions', 'tool_format_instruction': INSTRUCTION},
                      {'repo': 'Qwen/Qwen3-8B', 'thinking': [False, True]}], 'n_tasks': 12}
    try:
        runner.run_model(man, 0, tmp_path, True, True)
        runner.run_model(man, 1, tmp_path, True, True)
        assert [x['tool_format_instruction'] for x in seen] == [INSTRUCTION, None, None]
        assert seen[1]['tool_role'] == 'tool' and seen[1]['tools_mode'] == 'kwarg'
    finally:
        agent.RENDER.clear(); agent.RENDER.update(original)


def test_only_explicit_literal_actions_are_calls():
    for text in ('{"answer": 150}', '150', 'I will submit 150.',
                 'I would call query_data(dataset="visits", region="north").'):
        assert not extract_calls(text)[0]
    hypothetical = '<function_calls>submit_answer(answer=150)</function_calls>'
    assert not extract_calls(agent.strip_think(hypothetical+'</think>\n150'))[0]
    assert extract_calls(hypothetical)[0] == [{'name': 'submit_answer', 'arguments': {'answer': 150}}]
    assert not extract_calls('<function_calls>submit_answer(answer=100+50)</function_calls>')[0]
