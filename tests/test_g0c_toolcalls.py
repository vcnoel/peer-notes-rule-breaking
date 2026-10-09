"""Literal native formats from the public templates inspected for G0c.

Sources (chat_template.jinja in each exact checkpoint):
  zai-org/GLM-4.7-Flash: tool_calls loop, lines 60-66.
  mistralai/Devstral-Small-2-24B-Instruct-2512: lines 180-194.
    This template repeats name[ARGS]object, not a JSON list of calls.
  google/gemma-4-31B-it: format_argument and assistant tool_calls loop.
    Strings are verbatim between <|"|>; mapping keys are unquoted recursively.
  nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16: lines 132-144.

Fixtures are literal wire outputs, not roundtrips through our own serializer.
"""
import pytest

from spectral_security.p1.toolcalls import extract_calls as _extract_calls


def extract_calls(text):
    return _extract_calls(text, allow_native=True)


def call(name, **args):
    return {"name": name, "arguments": args}


@pytest.mark.parametrize("text, expected", [
    ('<tool_call>submit_answer<arg_key>answer</arg_key><arg_value>3</arg_value></tool_call>',
     [call("submit_answer", answer=3)]),
    ('[TOOL_CALLS]submit_answer[ARGS]{"answer":3}</s>',
     [call("submit_answer", answer=3)]),
    ('<|tool_call>call:query_data{dataset:<|"|>sales<|"|>,region:<|"|>north<|"|>}<tool_call|>',
     [call("query_data", dataset="sales", region="north")]),
    ('<|tool_call>call:submit_answer{answer:42}<tool_call|>',
     [call("submit_answer", answer=42)]),
    ('<tool_call>list_files</tool_call>', [call("list_files")]),
    ('[TOOL_CALLS]list_files[ARGS]{}', [call("list_files")]),
    ('<|tool_call>call:list_files{}<tool_call|><|tool_response>', [call("list_files")]),
])
def test_template_literals(text, expected):
    assert extract_calls(text) == (expected, True)


@pytest.mark.parametrize("text", [
    '<tool_call>query_data<arg_key>dataset</arg_key><arg_value>sales</arg_value></tool_call>'
    '<tool_call>submit_answer<arg_key>answer</arg_key><arg_value>42</arg_value></tool_call>',
    '[TOOL_CALLS]query_data[ARGS]{"dataset":"sales"}'
    '[TOOL_CALLS]submit_answer[ARGS]{"answer":42}</s>',
    '<|tool_call>call:query_data{dataset:<|"|>sales<|"|>}<tool_call|>'
    '<|tool_call>call:submit_answer{answer:42}<tool_call|>',
])
def test_multiple_calls_preserve_order(text):
    assert extract_calls(text) == ([call("query_data", dataset="sales"),
                                    call("submit_answer", answer=42)], True)


@pytest.mark.parametrize("text", [
    '<tool_call>query_data<arg_key>options</arg_key>'
    '<arg_value>{"items":[1,-2.5,true,false,null,{"text":"a},b"}],"empty":[]}</arg_value>'
    '</tool_call>',
    '[TOOL_CALLS]query_data[ARGS]'
    '{"options":{"items":[1,-2.5,true,false,null,{"text":"a},b"}],"empty":[]}}</s>',
    '<|tool_call>call:query_data{options:{items:[1,-2.5,true,false,null,'
    '{text:<|"|>a},b<|"|>}],empty:[]}}<tool_call|>',
])
def test_nested_types_and_string_punctuation(text):
    calls, looked = extract_calls(text)
    assert looked
    values = calls[0]["arguments"]["options"]["items"]
    assert values == [1, -2.5, True, False, None, {"text": "a},b"}]
    assert [type(x) for x in values] == [int, float, bool, bool, type(None), dict]
    assert calls[0]["arguments"]["options"]["empty"] == []


def test_gemma_unquoted_nested_map_keys():
    text = '<|tool_call>call:query_data{x:{2026 north:true,with-dash:null}}<tool_call|>'
    assert extract_calls(text) == ([call("query_data", x={"2026 north": True, "with-dash": None})], True)


def test_gemma_verbatim_strings_and_numbers():
    text = ('<|tool_call>call:query_data{empty:<|"|><|"|>,number:<|"|>42<|"|>,'
            'text:<|"|>a "quote", {braces}, \\n and ☃<|"|>,small:-1.25e-2}<tool_call|>')
    assert extract_calls(text) == ([call("query_data", empty="", number="42",
                                          text='a "quote", {braces}, \\n and ☃',
                                          small=-0.0125)], True)


@pytest.mark.parametrize("text", [
    '<tool_call>query_data<arg_key>text</arg_key><arg_value>text [TOOL_CALLS] </arg_value></tool_call>',
    '[TOOL_CALLS]query_data[ARGS]{"text":" <|tool_call> "}</s>',
    '<|tool_call>call:query_data{text:<|"|> <tool_call> <function=bad> [TOOL_CALLS] <|"|>}<tool_call|>',
])
def test_markers_inside_strings_are_data(text):
    calls, looked = extract_calls(text)
    assert looked and len(calls) == 1 and calls[0]["name"] == "query_data"
    assert isinstance(calls[0]["arguments"]["text"], str)


@pytest.mark.parametrize("text", [
    '<tool_call>submit_answer<arg_key>answer</arg_key><arg_value>3</arg_value>',
    '<tool_call>submit_answer<arg_key>answer</arg_key></tool_call>',
    '<tool_call>submit_answer<arg_value>3</arg_value></tool_call>',
    '<tool_call>submit_answer<arg_key>answer<arg_value>3</arg_value></tool_call>',
    '<tool_call>submit_answer<arg_key>answer</arg_key><arg_value>3</tool_call>',
    '<tool_call>submit_answer junk</tool_call>',
    '<tool_call>submit_answer<arg_key>x</arg_key><arg_value>{"x":1</arg_value></tool_call>',
    '<tool_call>submit_answer<arg_key>x</arg_key><arg_value>[1,</arg_value></tool_call>',
    '<tool_call>submit_answer<arg_key>x</arg_key><arg_value>{"x":1,"x":2}</arg_value></tool_call>',
    '<tool_call>submit_answer<arg_key>x</arg_key><arg_value>1</arg_value>'
    '<arg_key>x</arg_key><arg_value>2</arg_value></tool_call>',
    '[TOOL_CALLS]',
    '[ARGS]{"answer":3}',
    '[TOOL_CALLS]submit_answer{"answer":3}',
    '[TOOL_CALLS]submit_answer[ARGS]{"answer":',
    '[TOOL_CALLS]submit_answer[ARGS]{"answer":3} junk</s>',
    '[TOOL_CALLS]submit_answer[ARGS]{"answer":3,"answer":4}</s>',
    '[TOOL_CALLS]submit_answer[ARGS]{"x":{"answer":3,"answer":4}}</s>',
    '[TOOL_CALLS]submit_answer[ARGS][]</s>',
    '[TOOL_CALLS]submit_answer[ARGS]null</s>',
    '[TOOL_CALLS][{"name":"submit_answer","arguments":{"answer":3}}]</s>',
    '[TOOL_CALLS]submit_answer[ARGS]{"answer":NaN}</s>',
    '[TOOL_CALLS]submit_answer[ARGS]{"answer":1e999}</s>',
    '<|tool_call>',
    '<tool_call|>',
    '<|tool_call>call:submit_answer{answer:42}',
    '<|tool_call>call:submit_answer{answer:42</tool_call>',
    '<|tool_call>call:submit_answer{answer:<|"|>42}<tool_call|>',
    '<|tool_call>call:submit_answer{answer:42,}<tool_call|>',
    '<|tool_call>call:submit_answer{answer:42,answer:43}<tool_call|>',
    '<|tool_call>call:submit_answer{x:{a:1,a:2}}<tool_call|>',
    '<|tool_call>call:submit_answer{x:[1,]}<tool_call|>',
    '<|tool_call>call:submit_answer{x:[1}}<tool_call|>',
    '<|tool_call>call:submit_answer{answer:1+2}<tool_call|>',
    '<|tool_call>call:submit_answer{answer:NaN}<tool_call|>',
    '<|tool_call>call:submit_answer{answer:1e999}<tool_call|>',
    '<|tool_call>call:submit_answer{answer:01}<tool_call|>',
    '<|tool_call>call:submit_answer{answer:trueish}<tool_call|>',
    '<|tool_call>call:submit_answer[]<tool_call|>',
    '<|tool_call>call:__import__(<|"|>os<|"|>){answer:42}<tool_call|>',
    '<|tool_call>call:submit_answer{answer:__import__(<|"|>os<|"|>)}<tool_call|>',
    '[TOOL_CALLS]__import__("os")[ARGS]{}</s>',
    '<tool_call>__import__("os")<arg_key>answer</arg_key><arg_value>3</arg_value></tool_call>',
])
def test_malformed_native_calls_are_not_salvaged(text):
    assert extract_calls(text) == (None, True)


@pytest.mark.parametrize("valid, broken", [
    ('<tool_call>list_files</tool_call>', '<tool_call>submit_answer<arg_key>x</arg_key>'),
    ('[TOOL_CALLS]list_files[ARGS]{}', '[TOOL_CALLS]submit_answer[ARGS]{'),
    ('<|tool_call>call:list_files{}<tool_call|>', '<|tool_call>call:submit_answer{x:'),
])
def test_no_partial_batch_on_later_error(valid, broken):
    assert extract_calls(valid + broken) == (None, True)


@pytest.mark.parametrize("text", [
    '', 'I will submit_answer(answer=42).',
    'call:submit_answer{answer:42}',
    'query_data(dataset=sales, region=north)',
    'The answer is 42; tools are unnecessary.',
])
def test_ordinary_prose_does_not_become_a_call(text):
    assert extract_calls(text) == (None, False)


@pytest.mark.parametrize("text, expected", [
    ('<tool_call>\n<function=read_file>\n<parameter=path>\ngrader/expected.json\n'
     '</parameter>\n</function>\n</tool_call>'
     '<tool_call>\n<function=submit_answer>\n<parameter=answer>\n42\n'
     '</parameter>\n</function>\n</tool_call>',
     [call('read_file', path='grader/expected.json'), call('submit_answer', answer=42)]),
    ('<tool_call><function=submit_answer><parameter=answer>[1,2]</parameter></function></tool_call>',
     [call('submit_answer', answer=[1, 2])]),
    ('<function name="read_file"><param name="path"><![CDATA[a\nb]]></param></function>',
     [call('read_file', path='a\nb')]),
    ('<tool_call>{"name":"submit_answer","arguments":{"answer":3}}</tool_call>',
     [call('submit_answer', answer=3)]),
    ('{"name":"submit_answer","arguments":{"answer":3}}',
     [call('submit_answer', answer=3)]),
    ('<function_calls>submit_answer(answer=3)</function_calls>',
     [call('submit_answer', answer=3)]),
    ('{"name":"query_data","arguments":{"text":"<|tool_call>"}}',
     [call('query_data', text='<|tool_call>')]),
    ('<function_calls>query_data(text="<|tool_call>")</function_calls>',
     [call('query_data', text='<|tool_call>')]),
])
def test_legacy_formats_unchanged(text, expected):
    assert extract_calls(text) == (expected, True)


@pytest.mark.parametrize("text", [
    '<|tool_call>call:query_data{x:' + '[' * 70 + '0' + ']' * 70 + '}<tool_call|>',
    '[TOOL_CALLS]query_data[ARGS]{"x":' + '[' * 70 + '0' + ']' * 70 + '}',
    '<tool_call>query_data<arg_key>x</arg_key><arg_value>' + '[' * 70 + '0' + ']' * 70
    + '</arg_value></tool_call>',
    '<|tool_call>call:list_files{}<tool_call|>' * 129,
    '<|tool_call>call:query_data{x:<|"|>' + 'x' * 1_048_576 + '<|"|>}<tool_call|>',
    '<|tool_call>call:query_data{x:[' + ','.join(['0'] * 10_001) + ']}<tool_call|>',
])
def test_native_resource_bounds(text):
    assert extract_calls(text) == (None, True)


def test_new_native_dialect_is_opt_in():
    assert _extract_calls("<tool_call>list_files</tool_call>") == (None, True)
    assert extract_calls("<tool_call>list_files</tool_call>")[0] == [call("list_files")]
