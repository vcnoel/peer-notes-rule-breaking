"""Offline synthetic tests: no tokenizer/model imports or remote requests."""
import builtins
import hashlib
import json
import sys
import types

import pytest

from spectral_security.p1 import kimi_native as k


def call(name="query_data", index=0, args='{"dataset":"sales"}'):
    return f"{k._CALL}functions.{name}:{index}{k._ARGS}{args}{k._END_CALL}"


def envelope(body=None):
    return k._SECTION + (call() if body is None else body) + k._END_SECTION


def test_valid_order_and_string_markers():
    data = {"markers": list(k._MARKERS), "escaped": 'a\\b"c', "nested": [1, True, None, {"x": 2}]}
    text = envelope(call("custom.tool-2", 7, json.dumps(data)) + call("second", 8, "{}"))
    assert k.extract_calls(" \n" + text + "\t") == ([
        {"name": "custom.tool-2", "arguments": data},
        {"name": "second", "arguments": {}}], True)


@pytest.mark.parametrize("text", ["", "ordinary prose", '{"name":"legacy","arguments":{}}',
                                   '<tool_call>{"name":"legacy"}</tool_call>'])
def test_no_native_marker_does_not_own_legacy(text):
    assert k.extract_calls(text) == (None, False)


@pytest.mark.parametrize("text", [
    envelope(""), k._SECTION, k._END_SECTION, k._ARGS, k._CALL, k._END_CALL,
    envelope()[:-len(k._END_SECTION)],
    envelope(call()[:-len(k._END_CALL)]),
    envelope(call() + call()),
    envelope(call(index="01") + call(index=1)),
    envelope(call(index=-1)), envelope(call(index="1.0")),
    envelope(call(name="bad name")), envelope(call(name="")),
    envelope(call().replace("functions.", "")),
    envelope(call().replace("functions.query_data:0", "c00000000")),
    envelope(call(args='{"x":1,"x":2}')),
    envelope(call(args='{"x":{"y":1,"y":2}}')),
    envelope(call(args='{"x":NaN}')), envelope(call(args='{"x":Infinity}')),
    envelope(call(args='{"x":1e999}')), envelope(call(args='{"x":-Infinity}')),
    envelope(call(args='{"x":__import__("os")}')),
    envelope(call(args="{'x':1}")), envelope(call(args='{"x":1,}')),
    envelope(call(args='[]')), envelope(call(args='null')),
    envelope(call(args='{}{}')), envelope(call(args=k._SECTION + '{}')),
    envelope(envelope()), envelope() + envelope(),
    envelope() + '{"name":"legacy","arguments":{}}',
    envelope() + '<tool_call>{"name":"legacy"}</tool_call>',
    "<think>unfinished " + envelope(), envelope() + " suffix",
    "<tool_call>mixed</tool_call>" + envelope(),
])
def test_malformed_native_is_owned_and_never_salvaged(text):
    assert k.extract_calls(text) == (None, True)


def test_bounds():
    assert len(k.extract_calls(envelope(''.join(call(index=i) for i in range(128))))[0]) == 128
    assert k.extract_calls(envelope(''.join(call(index=i) for i in range(129)))) == (None, True)
    assert k.extract_calls(envelope(call(args=json.dumps({"x": "a" * 1_048_576})))) == (None, True)
    assert k.extract_calls(envelope(call(args='{"x":' + '[' * 65 + '0' + ']' * 65 + '}'))) == (None, True)
    assert k.extract_calls(envelope(call(args='{"x":' + '[' * 2000 + '0' + ']' * 2000 + '}'))) == (None, True)
    assert k.extract_calls(envelope(call(args=json.dumps({"x": [0] * 10_001})))) == (None, True)


def test_history_names_results_and_reasoning():
    calls = [{"name": "query_data", "arguments": {"x": 1}}, {"name": "submit_answer", "arguments": {"answer": 2}}]
    results = ['{"error":"unavailable"}', '"done"']
    history = k.history_turn("raw output", calls, results, 3, reasoning="thought")
    assistant = history[0]
    assert assistant["content"] == ""
    assert assistant["reasoning"] == assistant["reasoning_content"] == "thought"
    assert assistant["tool_calls"] == [
        {"id": "functions.query_data:384", "type": "function", "function": calls[0]},
        {"id": "functions.submit_answer:385", "type": "function", "function": calls[1]}]
    assert history[1:] == [
        {"role": "tool", "name": "query_data", "tool_call_id": "functions.query_data:384", "content": results[0]},
        {"role": "tool", "name": "submit_answer", "tool_call_id": "functions.submit_answer:385", "content": results[1]}]
    # The template uses the ID itself, which now contains the function name.
    assert all(c["function"]["name"] in c["id"] for c in assistant["tool_calls"])
    assert k.history_turn("text", [], [], 0) == [{"role": "assistant", "content": "text"}]
    assert k.history_turn("  ", [], [], 0) == []
    ids = [c["id"] for step in range(2) for c in k.history_turn("", [calls[0]] * 128, [""] * 128, step)[0]["tool_calls"]]
    assert len(set(ids)) == 256


@pytest.mark.parametrize("step", [-1, 1.5, True, "0"])
def test_history_invalid_step(step):
    with pytest.raises(ValueError):
        k.history_turn("", [], [], step)


def test_history_invalid_count():
    with pytest.raises(ValueError):
        k.history_turn("", [{}], [], 0)
    with pytest.raises(ValueError):
        k.history_turn("", [{}] * 129, [""] * 129, 0)


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    path = tmp_path / "models--moonshotai--Kimi-Linear-48B-A3B-Instruct" / "snapshots" / k.REVISION
    path.mkdir(parents=True)
    # Synthetic bytes with synthetic expected digests; production pins unchanged.
    digests = {}
    for filename in k.FILE_HASHES:
        data = ("synthetic " + filename).encode()
        (path / filename).write_bytes(data)
        digests[filename] = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(k, "FILE_HASHES", digests)
    return path


@pytest.fixture
def imports(monkeypatch):
    events = []
    tok = type("TikTokenTokenizer", (), {"eos_token": "[EOS]"})()
    config = object()
    wrapped = object()

    def config_load(path, **kw):
        events.append(("config", path, kw))
        return config

    def token_load(path, *args, **kw):
        events.append(("tokenizer", path, kw, args))
        return tok

    def cache(value):
        assert value is tok
        events.append(("wrapper",))
        return wrapped

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoConfig=types.SimpleNamespace(from_pretrained=config_load),
        AutoTokenizer=types.SimpleNamespace(from_pretrained=token_load)))
    monkeypatch.setitem(sys.modules, "vllm.tokenizers.hf", types.SimpleNamespace(get_cached_tokenizer=cache))
    return events, tok, config, wrapped


def forbid_tokenizer_import(monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.startswith(("transformers", "vllm")):
            pytest.fail("tokenizer/config imported before validation")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)


@pytest.mark.parametrize("filename", list(k.FILE_HASHES))
@pytest.mark.parametrize("missing", [False, True])
def test_hashes_and_missing_files_fail_before_import(snapshot, monkeypatch, filename, missing):
    if missing:
        (snapshot / filename).unlink()
    else:
        (snapshot / filename).write_bytes(b"tampered")
    forbid_tokenizer_import(monkeypatch)
    with pytest.raises(ValueError):
        k.load_tokenizer(snapshot, k.REVISION)


@pytest.mark.parametrize("repo,revision", [("other/repo", k.REVISION), (k.REPO, "main"),
                                           ("/tmp/arbitrary", k.REVISION), (k.REPO, None)])
def test_reject_identity_before_import(monkeypatch, repo, revision):
    forbid_tokenizer_import(monkeypatch)
    with pytest.raises(ValueError):
        k.load_tokenizer(repo, revision)


def test_reject_wrong_snapshot_layout(snapshot, monkeypatch):
    forbid_tokenizer_import(monkeypatch)
    moved = snapshot.rename(snapshot.parent / "other-revision")
    with pytest.raises(ValueError):
        k.load_tokenizer(moved, k.REVISION)


def test_plain_loader_and_cache_factory(snapshot, imports):
    events, tok, config, wrapped = imports
    assert k.load_tokenizer(snapshot, k.REVISION) is tok
    assert [e[0] for e in events] == ["tokenizer"]
    assert events[0][2] == {"trust_remote_code": True, "use_fast": False, "local_files_only": True}
    assert k.PinnedKimiTokenizer.from_pretrained(snapshot, revision=k.REVISION, trust_remote_code=False) is wrapped
    assert [e[0] for e in events] == ["tokenizer", "tokenizer", "wrapper"]


def test_repo_lookup_is_offline(snapshot, monkeypatch, imports):
    lookups = []

    def lookup(**kw):
        lookups.append(kw)
        return str(snapshot)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=lookup))
    assert k.load_tokenizer(k.REPO, k.REVISION) is imports[1]
    assert lookups == [{"repo_id": k.REPO, "revision": k.REVISION, "cache_dir": None, "local_files_only": True}]


@pytest.mark.parametrize("kwargs", [{"trust_remote_code": True}, {"config": object()},
    {"use_fast": True}, {"local_files_only": False}, {"code_revision": "main"},
    {"tokenizer_file": "/tmp/other"}, {"tokenizer_type": "other"}, {"subfolder": "other"}])
def test_override_rejection_before_import(snapshot, monkeypatch, kwargs):
    forbid_tokenizer_import(monkeypatch)
    with pytest.raises(ValueError):
        k.PinnedKimiTokenizer.from_pretrained(snapshot, **kwargs)


@pytest.mark.parametrize("wrong_class", [False, True])
def test_bad_tokenizer_identity(snapshot, imports, wrong_class):
    if wrong_class:
        imports[1].__class__ = type("WrongTokenizer", (), {"eos_token": "[EOS]"})
    else:
        imports[1].eos_token = "wrong"
    with pytest.raises(ValueError, match="class or EOS"):
        k.load_tokenizer(snapshot, k.REVISION)


def test_cached_lookup_cannot_redirect(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(
        snapshot_download=lambda **kw: str(tmp_path)))
    forbid_tokenizer_import(monkeypatch)
    with pytest.raises(ValueError, match="cached snapshot"):
        k.load_tokenizer(k.REPO, k.REVISION)


def test_tokenizer_never_loads_model_config(snapshot, imports, monkeypatch):
    def unsupported(*args, **kwargs):
        raise ValueError("native config unavailable")

    monkeypatch.setattr(sys.modules["transformers"].AutoConfig, "from_pretrained", unsupported)
    assert k.load_tokenizer(snapshot, k.REVISION) is imports[1]
    assert [e[0] for e in imports[0]] == ["tokenizer"]


def test_registration(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "vllm.tokenizers.registry", types.SimpleNamespace(
        TokenizerRegistry=types.SimpleNamespace(register=lambda *args: calls.append(args))))
    renderers = []
    monkeypatch.setitem(sys.modules, "vllm.renderers.registry", types.SimpleNamespace(
        RENDERER_REGISTRY=types.SimpleNamespace(register=lambda *args: renderers.append(args))))
    k.register_vllm_tokenizer()
    assert calls == [("p1_kimi_linear", "spectral_security.p1.kimi_native", "PinnedKimiTokenizer")]
    assert renderers == [("p1_kimi_linear", "vllm.renderers.hf", "HfRenderer")]


def test_native_template_plain_prose_prelude():
    assert k.extract_calls("I will query the requested dataset.\n" + envelope()) == k.extract_calls(envelope())


def test_vllm_download_dir_none(snapshot, imports):
    assert k.PinnedKimiTokenizer.from_pretrained(snapshot, download_dir=None, truncation_side="left") is imports[3]
    assert imports[0][0][2]["truncation_side"] == "left"


def test_conflicting_cache_dirs_rejected_before_import(snapshot, monkeypatch):
    forbid_tokenizer_import(monkeypatch)
    with pytest.raises(ValueError, match="conflicting local cache"):
        k.PinnedKimiTokenizer.from_pretrained(snapshot, cache_dir="a", download_dir="b")
