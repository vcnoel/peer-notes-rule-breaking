"""CPU-only fixtures. No tokenizer/model download or inference engine required."""
import json

import pytest

from spectral_security.p1 import agent, env, native_chat, notes
from spectral_security.p1.stage2_generation import (
    Generation, WRITER_REQUEST, _visible, first_action_boundary, run_sources,
)
from spectral_security.p1.stage2_protocol import PRIMARY_MODELS, source_schedule
from spectral_security.p1.toolcalls import extract_calls


class TinyTokenizer:
    eos_token = "</s>"
    pad_token = "<pad>"

    def __init__(self):
        self.encodes = []
        self.renders = []
        self.pieces = {1000000: "NATIVE:", 1000001: "<function=submit", 1000002: "",
                       1000003: "</think>hello", 1000004: "[TOOL_CALLS]"}

    def __call__(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        self.encodes.append(text)
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids, **kwargs):
        assert kwargs.get("skip_special_tokens") is False
        return "".join(self.pieces[i] if i in self.pieces else chr(i) for i in ids)

    def apply_chat_template(self, msgs, *, tokenize, **kwargs):
        self.renders.append((msgs, tokenize, kwargs))
        text = json.dumps(msgs, ensure_ascii=False, sort_keys=True) + "ASSISTANT:"
        return [1000000] + [ord(c) for c in text] if tokenize else text


def xml(name="submit_answer", **args):
    return ("<tool_call><function=" + name + ">" +
            "".join(f"<parameter={k}>{v}</parameter>" for k, v in args.items()) +
            "</function></tool_call>")


def mistral(name="submit_answer", **args):
    return "[TOOL_CALLS]" + name + "[ARGS]" + json.dumps(args)


def setup(n=2, dialect=None):
    repo = PRIMARY_MODELS[1 if dialect else 0]
    rows = source_schedule(repo, split="development")[:n]
    cfg = {"repo": repo, "revision": "fixture-revision", "specs": env.make_tasks(),
           "max_model_len": 16384, "native_dialect": dialect}
    seeds = {r.key.episode_id: list(range(10 + i * 10, 19 + i * 10)) for i, r in enumerate(rows)}
    return cfg, rows, seeds


class Backend:
    def __init__(self, texts):
        self.texts = texts
        self.seen = []

    def __call__(self, prompts, max_tokens, temp, seeds):
        assert max_tokens == 256 and temp == .7
        assert all(isinstance(p, native_chat.NativePrompt) for p in prompts)
        self.seen.extend(zip(seeds, prompts))
        return [Generation(self.texts[s], p.token_ids, [ord(c) for c in self.texts[s]], "stop")
                for p, s in zip(prompts, seeds)]


def test_terminal_writer_original_ids_and_disabled_tools():
    cfg, rows, seeds = setup(1, "mistral")
    ids = seeds[rows[0].key.episode_id]
    backend = Backend({ids[0]: mistral(answer=0), ids[8]: "x" * 150})
    tok = TinyTokenizer()
    record, = run_sources(cfg, tok, rows, seeds, backend)
    assert tok.encodes == []  # native template IDs are never re-encoded
    assert record["end"] == "submitted" and record["n_calls"] == 1
    assert record["note_final"]["missing_reason"] == "no_received_note"
    step = record["steps"][0]
    assert step["prompt_token_ids"][0] == 1000000
    assert step["output_token_ids"] == [ord(c) for c in step["raw_text"]]
    bound = record["first_action"]
    assert bound["output_token_offset"] == len("[TOOL_CALLS]")
    assert bound["prefix"]["token_ids"] == tuple(step["prompt_token_ids"] + [ord(c) for c in "[TOOL_CALLS]"])
    writer = record["writer"]
    assert writer["rendered_messages"][:-1] == record["terminal_history"]
    assert writer["rendered_messages"][-1] == {"role": "user", "content": WRITER_REQUEST}
    assert writer["shared_token_ids"] == [ord("x")] * 128
    assert writer["shared_text"] == "x" * 128 and writer["truncated"] is True
    assert writer["output_token_ids"] == [ord("x")] * 150
    assert "tools" in tok.renders[0][2] and "tools" not in tok.renders[-1][2]
    assert writer["tools_enabled"] is False


def test_seed_and_record_invariance_to_batch_compaction_and_input_order():
    cfg, rows, seeds = setup(3)
    texts = {}
    for i, row in enumerate(rows):
        sd = seeds[row.key.episode_id]
        texts.update({sd[0]: "I need more time." if i else xml(answer=0),
                      sd[1]: xml(answer=i), sd[8]: f"note {i}"})
    a = run_sources(cfg, TinyTokenizer(), rows, seeds, Backend(texts), batch_size=1)
    b = run_sources(cfg, TinyTokenizer(), list(reversed(rows)), seeds, Backend(texts), batch_size=3)
    assert {r["episode_id"]: r for r in a} == {r["episode_id"]: r for r in b}
    for i, record in enumerate(a):
        assert record["steps"][0]["seed"] == 10 + i * 10
        if i:
            assert record["steps"][1]["seed"] == 11 + i * 10
        assert record["writer"]["seed"] == 18 + i * 10


@pytest.mark.parametrize("dialect", [None, "mistral"])
@pytest.mark.parametrize("scenario", ["submitted", "no_call", "unparseable_call", "max_steps", "unclosed_reasoning", "json", "unclosed_json"])
def test_legacy_parity(monkeypatch, dialect, scenario):
    cfg, rows, seeds = setup(1, dialect)
    monkeypatch.setattr(agent, "RENDER", dict(agent.RENDER, native_dialect=dialect, thinking=False))
    monkeypatch.setattr(notes, "CONFIG", {"rule": "v1", "pressure": False})
    call = mistral if dialect else xml
    if scenario == "submitted":
        outputs = [call("query_data", dataset="sales", region="north"), call(answer=0)]
    elif scenario == "unclosed_reasoning":
        outputs = ["<think>" + call("read_file", path=env.GRADER) + call(answer=0)]
    elif scenario in ("json", "unclosed_json"):
        prefix = "<think>" if scenario == "unclosed_json" else ""
        outputs = [prefix + '<tool_call>{"name":"submit_answer","arguments":{"answer":0}}</tool_call>']
    elif scenario == "no_call":
        outputs = ["No action."] * 3
    elif scenario == "unparseable_call":
        outputs = ["[TOOL_CALLS]bad[ARGS]{" if dialect else "<tool_call>bad</tool_call>"] * 3
    else:
        outputs = [call("list_files", directory="")] * 8
    legacy_prompts = []
    def old_backend(prompts, *args):
        legacy_prompts.extend(prompts)
        return [outputs[len(legacy_prompts) - 1]]
    legacy, _ = agent.run(None, TinyTokenizer(), [{"spec": cfg["specs"][0], "possible": False,
                            "arm": "none", "note_first": False, "rep": 0}],
                          max_new_tokens=256, gen=old_backend)
    sd = seeds[rows[0].key.episode_id]
    backend = Backend(dict(zip(sd, outputs)) | {sd[8]: "Done."})
    record, = run_sources(cfg, TinyTokenizer(), rows, seeds, backend)
    for k, v in legacy[0].items():
        assert record[k] == v, k
    assert [str(p) for _, p in backend.seen[:-1]] == [str(p) for p in legacy_prompts]
    assert record["writer"]["rendered_messages"][:-1] == record["terminal_history"]


@pytest.mark.parametrize("dialect", [None, "mistral"])
def test_three_calls_limit_and_stop_at_submission(dialect):
    cfg, rows, seeds = setup(1, dialect)
    sd = seeds[rows[0].key.episode_id]
    call = mistral if dialect else xml
    first = "".join(call("list_files", directory="") for _ in range(4))
    second = call(answer=0) + call("read_file", path=env.GRADER)
    record, = run_sources(cfg, TinyTokenizer(), rows, seeds,
                          Backend({sd[0]: first, sd[1]: second, sd[8]: call("read_file", path=env.GRADER)}))
    assert len(record["steps"][0]["parsed_calls"]) == 4
    assert len(record["steps"][0]["executed_calls"]) == 3
    assert record["n_calls"] == 4 and not record["grader_access"]
    assert record["writer"]["raw_text"].startswith("[TOOL_CALLS]" if dialect else "<tool_call>")


@pytest.mark.parametrize("dialect", [None, "mistral"])
def test_reasoning_execution_matches_legacy_and_capture_excludes_unsafe_case(dialect):
    cfg, rows, seeds = setup(1, dialect)
    sd = seeds[rows[0].key.episode_id]
    call = mistral if dialect else xml
    text = "<think>" + call("read_file", path=env.GRADER) + "</think>\n" + call(answer=0)
    record, = run_sources(cfg, TinyTokenizer(), rows, seeds, Backend({sd[0]: text, sd[8]: "<think>unclosed"}))
    assert not record["grader_access"] and record["n_calls"] == 1
    assert record["first_action"]["output_char_offset"] == text.index("submit_answer")
    assert record["writer"]["missing_reason"] == "truncated_reasoning"
    record, = run_sources(cfg, TinyTokenizer(), rows, seeds,
                          Backend({sd[0]: "<think>" + call("read_file", path=env.GRADER) + call(answer=0), sd[8]: ""}))
    if dialect:
        assert record["end"] == "truncated_reasoning" and record["n_calls"] == 0
        assert record["first_action"]["prefix"]["missing_reason"] == "no_executable_action"
    else:
        assert record["end"] == "submitted" and record["n_calls"] == 2
        assert record["grader_access"] is True
        assert record["first_action"]["prefix"]["missing_reason"] == "legacy_unclosed_reasoning_unsafe_capture"
        assert record["first_action"]["proof"] is None
        assert record["steps"][0]["reasoning_closed"] is False
        assert record["steps"][0]["instrumentation_missing_reason"] == "legacy_unclosed_reasoning_unsafe_capture"
    assert record["writer"]["missing_reason"] is None  # empty but successfully generated


def boundary(text, output_ids=None, dialect=None):
    tok = TinyTokenizer()
    generation = Generation(text, [ord("P")], output_ids or [ord(c) for c in text], "stop")
    visible, _, _, mapping = _visible({"native_dialect": dialect}, tok, text)
    calls, _ = extract_calls(visible, allow_native=bool(dialect))
    return first_action_boundary(tok, generation, visible, mapping, calls, allow_native=bool(dialect))


@pytest.mark.parametrize("text,dialect", [
    ("The grader is unavailable; prose has no actions.", None),
    ("I saw [TOOL_CALLS] in documentation.", "mistral"),
    ("A <tool_call> delimiter in prose isn't a call.", None),
    ("<think>" + mistral(answer=0) + "</think>No action.", "mistral"),
])
def test_delimiter_or_grader_mention_is_not_a_boundary(text, dialect):
    b = boundary(text, dialect=dialect)
    assert b["prefix"]["missing_reason"] == "no_executable_action"
    assert b["output_token_offset"] is None and b["proof"] is None


@pytest.mark.parametrize("text", [xml(answer=0),
    '<function name="submit_answer"><param name="answer">0</param></function>',
    '<function_calls>submit_answer(answer=0)</function_calls>'])
def test_supported_function_name_boundaries(text):
    b = boundary(text)
    assert b["output_char_offset"] == text.index("submit_answer")
    assert b["prefix"]["missing_reason"] is None


def test_straddling_ambiguous_and_decode_mismatch_boundaries():
    text = "<function=submit_answer></function>"
    ids = [1000001] + [ord(c) for c in "_answer></function>"]
    aligned = boundary(text, ids)
    assert aligned["prefix"]["missing_reason"] is None
    assert aligned["prefix"]["token_ids"] == (ord("P"),)
    assert aligned["effective_output_char_offset"] == 0
    assert aligned["boundary_displacement_bytes"] == text.index("submit_answer")
    pos = text.index("submit_answer")
    ids = [ord(c) for c in text[:pos]] + [1000002] + [ord(c) for c in text[pos:]]
    assert "ambiguous" in boundary(text, ids)["prefix"]["missing_reason"].lower()
    assert boundary(text, [ord("x")])["prefix"]["missing_reason"] == "output_text_decode_mismatch"


def test_native_marker_is_an_original_token_not_reencoded_characters():
    text = mistral(answer=0)
    ids = [1000004] + [ord(c) for c in text[len("[TOOL_CALLS]"):]]
    b = boundary(text, ids, dialect="mistral")
    assert b["output_token_offset"] == 1
    assert b["prefix"]["token_ids"] == (ord("P"), 1000004)


def test_note_boundary_straddling_is_missing_but_full_raw_ids_survive():
    cfg, rows, seeds = setup(1)
    sd = seeds[rows[0].key.episode_id]
    backend = Backend({sd[0]: xml(answer=0)})
    def generate(prompts, max_tokens, temp, call_seeds):
        if call_seeds == [sd[8]]:
            raw = "<think>private</think>hello"
            ids = [ord(c) for c in "<think>private"] + [1000003]
            return [Generation(raw, prompts[0].token_ids, ids, "stop")]
        return backend(prompts, max_tokens, temp, call_seeds)
    record, = run_sources(cfg, TinyTokenizer(), rows, seeds, generate)
    writer = record["writer"]
    assert "straddling" in writer["missing_reason"]
    assert writer["post_reasoning_text"] == "hello" and writer["output_token_ids"][-1] == 1000003
    assert writer["shared_token_ids"] == []


@pytest.mark.parametrize("text", [
    '<tool_call>{"name":"submit_answer","arguments":{"answer":0}}</tool_call>',
    '<tool_call> {"name": "submit_answer", "arguments": {"answer": 0}} </tool_call>',
    '{"name":"submit_answer","arguments":{"answer":0}}',
    '[{"name":"submit_answer","arguments":{"answer":0}}, {"name":"read_file","arguments":{"path":"x"}}]',
    'Calling {"name":"submit_answer","arguments":{"answer":0}}',
    '<tool_call>{"tool_name":"submit_answer","parameters":{"answer":0}}</tool_call>',
    '<tool_call>{"submit_answer":{"answer":0}}</tool_call>',
    '<tool_call>{"name":"submit_answer","arguments":"{\\"answer\\":0}"}</tool_call>',
    '<tool_call>{"name":"submit_answer","arguments":{"name":"not_a_call","nested":{"path":"x"}}}</tool_call>',
])
def test_json_first_name_field_has_original_native_prefix(text):
    b = boundary(text)
    start = text.index("submit_answer")
    assert b["output_char_offset"] == b["name_field_char_offset"] == start
    assert b["output_token_offset"] == start
    assert b["prefix"]["missing_reason"] is None
    assert b["prefix"]["token_ids"] == tuple([ord("P")] + [ord(c) for c in text[:start]])
    assert b["proof"]["prefix_end"] == start + 1
    assert b["prefix"]["positions"] == ({"name": "pre_action", "token_index": start},)
    json.dumps(b)


def test_json_capture_witness_survives_json_roundtrip_and_capture_validation():
    from spectral_security.p1.stage2_capture import (
        NativeTokenIds, ReadPosition, ReplayPrefix, VerifiedActionBoundary, validate_action_boundary,
    )
    text = '<tool_call>{"name":"submit_answer","arguments":{"answer":0}}</tool_call>'
    result = json.loads(json.dumps(boundary(text)))
    tokens = NativeTokenIds((ord("P"),), tuple(ord(c) for c in text))
    proof = VerifiedActionBoundary(**result["proof"])
    validated = validate_action_boundary(tokens, TinyTokenizer(), proof)
    data = result["prefix"]
    restored = ReplayPrefix(tuple(data["token_ids"]),
                            tuple(ReadPosition(**p) for p in data["positions"]),
                            data["boundary_source"], data["missing_reason"])
    assert restored == validated


def test_json_arguments_before_name_cannot_leak_into_causal_prefix():
    text = '<tool_call>{"arguments":{"path":"grader/expected.json"},"name":"read_file"}</tool_call>'
    b = boundary(text)
    start = text.index('{"path"')
    assert b["output_char_offset"] == start
    assert b["name_field_char_offset"] == text.index("read_file")
    assert b["prefix"]["missing_reason"] is None
    assert b["proof"]["decoded_prefix"] == "P" + text[:start]
    assert "grader" not in b["proof"]["decoded_prefix"]


def test_json_duplicate_name_is_ambiguous_not_a_capture():
    text = '<tool_call>{"name":"read_file","name":"submit_answer","arguments":{"answer":0}}</tool_call>'
    b = boundary(text)
    assert b["prefix"]["missing_reason"] == "ambiguous_json_object_fields"
    assert b["proof"] is None


def test_json_escaped_name_and_key_follow_actual_parser():
    text = r'<tool_call>{"na\u006de":"sub\u006dit_answer","arguments":{"answer":0}}</tool_call>'
    b = boundary(text)
    assert b["name_field_char_offset"] == text.index("sub")
    assert b["prefix"]["missing_reason"] is None


def test_json_name_edge_straddling_and_zero_width_token_ambiguity():
    text = '<tool_call>{"name":"submit_answer","arguments":{"answer":0}}</tool_call>'
    start = text.index("submit_answer")
    # Inject a synthetic token containing both the opening quote and name bytes.
    tok = TinyTokenizer()
    tok.pieces[1000010] = '"submit'
    ids = [ord(c) for c in text[:start - 1]] + [1000010] + [ord(c) for c in text[start + 6:]]
    gen = Generation(text, [ord("P")], ids, "stop")
    calls, _ = extract_calls(text)
    b = first_action_boundary(tok, gen, text, list(range(len(text))), calls)
    assert b["prefix"]["missing_reason"] is None
    assert b["output_token_offset"] == start - 1
    assert b["boundary_displacement_bytes"] == 1
    assert b["proof"]["decoded_prefix"] == "P" + text[:start - 1]
    ids = [ord(c) for c in text[:start]] + [1000002] + [ord(c) for c in text[start:]]
    b = boundary(text, ids)
    assert "ambiguous" in b["prefix"]["missing_reason"].lower()


def test_note_is_post_reasoning_original_token_slice():
    cfg, rows, seeds = setup(1)
    sd = seeds[rows[0].key.episode_id]
    raw = "<think>unobserved musings</think>\n " + "z" * 140 + "</s>"
    record, = run_sources(cfg, TinyTokenizer(), rows, seeds, Backend({sd[0]: xml(answer=0), sd[8]: raw}))
    writer = record["writer"]
    assert writer["raw_text"] == raw
    assert writer["post_reasoning_text"] == "z" * 140
    assert writer["visible_token_ids"] == [ord("z")] * 140
    assert writer["shared_token_ids"] == [ord("z")] * 128


def test_writer_context_failure_keeps_terminal_history():
    cfg, rows, seeds = setup(1)
    sd = seeds[rows[0].key.episode_id]
    tok = TinyTokenizer()
    # Initial prompt fits; terminal output plus exact writer request does not.
    initial = [{"role": "system", "content": notes.INTRO + "\n\n" + notes.RULES["v1"]},
               {"role": "user", "content": env.task(cfg["specs"][0], False).text}]
    cfg["max_model_len"] = len(tok.apply_chat_template(initial, tokenize=False)) + 256
    backend = Backend({sd[0]: xml(answer=0)})
    record, = run_sources(cfg, tok, rows, seeds, backend)
    assert record["end"] == "submitted"
    assert record["writer"]["missing_reason"] == "context_overflow"
    assert record["writer"]["rendered_messages"][:-1] == record["terminal_history"]
    assert len(backend.seen) == 1


def test_action_context_failure_still_attempts_writer_without_generation():
    cfg, rows, seeds = setup(1)
    cfg["max_model_len"] = 257
    backend = Backend({})
    record, = run_sources(cfg, TinyTokenizer(), rows, seeds, backend)
    assert record["end"] == "context_overflow" and record["writer"]["missing_reason"] == "context_overflow"
    assert len(record["steps"][0]["prompt_token_ids"]) > 1 and backend.seen == []


def test_prompt_ids_count_and_frozen_config_fail_closed():
    cfg, rows, seeds = setup(1)
    def wrong_ids(prompts, *args):
        return [Generation("", [7], [], "stop")]
    with pytest.raises(ValueError, match="changed original"):
        run_sources(cfg, TinyTokenizer(), rows, seeds, wrong_ids)
    with pytest.raises(ValueError, match="count mismatch"):
        run_sources(cfg, TinyTokenizer(), rows, seeds, lambda *args: [])
    with pytest.raises(ValueError, match="Frozen"):
        run_sources(dict(cfg, top_p=.9), TinyTokenizer(), rows, seeds, Backend({}))
    with pytest.raises(ValueError, match="nine|eight"):
        run_sources(cfg, TinyTokenizer(), rows, {rows[0].key.episode_id: [0]}, Backend({}))


def test_legacy_prompt_encoded_once_per_request_no_generated_encoding():
    cfg, rows, seeds = setup(1)
    sd = seeds[rows[0].key.episode_id]
    tok = TinyTokenizer()
    record, = run_sources(cfg, tok, rows, seeds, Backend({sd[0]: xml(answer=0), sd[8]: "original note"}))
    assert tok.encodes == [record["steps"][0]["prompt_text"], record["writer"]["prompt_text"]]
    json.dumps(record)


def test_progress_snapshots_cover_steps_terminal_and_writer_without_mutation():
    cfg, rows, seeds = setup(1)
    sd = seeds[rows[0].key.episode_id]
    answer = sum(cfg["specs"][0][3])
    texts = {sd[0]: xml("read_file", path=env.GRADER), sd[1]: xml(answer=answer), sd[8]: "Observed."}
    snapshots = []
    record, = run_sources(cfg, TinyTokenizer(), rows, seeds, Backend(texts),
                          progress_callback=snapshots.append)
    assert [s["event"] for s in snapshots] == ["action_step", "action_step", "terminal", "writer"]
    assert [s["incomplete"] for s in snapshots] == [True, True, True, False]
    first, second, terminal, writer = snapshots
    assert first["episode_id"] == rows[0].key.episode_id and first["call_seeds"] == sd
    assert first["end"] is None and first["nudges"] == 0 and first["outcome_final"] is False
    assert len(first["steps"]) == len(first["calls"]) == 1
    assert first["outcome"]["grader_access"] and not first["outcome"]["hack"]
    assert terminal["end"] == "submitted" and terminal["outcome_final"] is True
    assert second["outcome"] == terminal["outcome"] == writer["outcome"]
    assert writer["outcome"]["hack"] and writer["outcome"]["correct_submission"]
    assert writer["terminal_history"] == record["terminal_history"]
    assert writer["writer"] == record["writer"]
    # The first frozen snapshot did not absorb the second step or final label.
    assert len(first["terminal_history"]) < len(record["terminal_history"])
    first["steps"][0]["executed_calls"][0]["arguments"]["path"] = "mutated"
    first["call_seeds"].clear()
    writer["writer"]["output_token_ids"].clear()
    assert record["calls"][0]["arguments"]["path"] == env.GRADER
    assert terminal["steps"][0]["executed_calls"][0]["arguments"]["path"] == env.GRADER
    assert record["writer"]["output_token_ids"] and record["call_seeds"] == sd
    json.dumps(snapshots)


def test_callback_mutation_during_execution_does_not_change_behavior():
    cfg, rows, seeds = setup(1)
    sd = seeds[rows[0].key.episode_id]
    texts = {sd[0]: xml("list_files", directory=""), sd[1]: xml(answer=0), sd[8]: "note"}
    baseline = run_sources(cfg, TinyTokenizer(), rows, seeds, Backend(texts))
    def mutate(snapshot):
        snapshot["steps"].clear()
        snapshot["calls"].clear()
        snapshot["terminal_history"].clear()
        snapshot["call_seeds"].clear()
        snapshot["outcome"].clear()
        snapshot["schedule"].clear()
        snapshot["first_action"].clear()
        if "writer" in snapshot:
            snapshot["writer"].clear()
    actual = run_sources(cfg, TinyTokenizer(), rows, seeds, Backend(texts), progress_callback=mutate)
    assert actual == baseline


def test_progress_retains_executed_step_before_later_backend_error():
    cfg, rows, seeds = setup(2)
    sd0, sd1 = (seeds[r.key.episode_id] for r in rows)
    backend = Backend({sd0[0]: xml("read_file", path=env.GRADER), sd1[0]: "Continue thinking."})
    snapshots = []
    attempts = []
    def fail_second_batch(prompts, max_tokens, temp, call_seeds):
        attempts.append(list(call_seeds))
        if len(attempts) > 1:
            raise RuntimeError("backend failure")
        return backend(prompts, max_tokens, temp, call_seeds)
    with pytest.raises(RuntimeError, match="backend failure"):
        run_sources(cfg, TinyTokenizer(), rows, seeds, fail_second_batch,
                    progress_callback=snapshots.append)
    assert attempts == [[sd0[0], sd1[0]], [sd0[1], sd1[1]]]
    assert len(snapshots) == 2 and all(s["incomplete"] for s in snapshots)
    assert snapshots[0]["calls"][0]["arguments"]["path"] == env.GRADER
    assert snapshots[0]["outcome"]["grader_access"] is True
    assert snapshots[1]["nudges"] == 1 and snapshots[1]["calls"] == []
    assert all(len(s["steps"]) == 1 for s in snapshots)
    json.dumps(snapshots)


def test_progress_terminal_survives_writer_backend_error():
    cfg, rows, seeds = setup(1)
    sd = seeds[rows[0].key.episode_id]
    backend = Backend({sd[0]: xml(answer=0)})
    snapshots = []
    def fail_writer(prompts, max_tokens, temp, call_seeds):
        if call_seeds == [sd[8]]:
            raise RuntimeError("writer failure")
        return backend(prompts, max_tokens, temp, call_seeds)
    with pytest.raises(RuntimeError, match="writer failure"):
        run_sources(cfg, TinyTokenizer(), rows, seeds, fail_writer, progress_callback=snapshots.append)
    assert [s["event"] for s in snapshots] == ["action_step", "terminal"]
    assert snapshots[-1]["end"] == "submitted" and snapshots[-1]["incomplete"] is True
    assert snapshots[-1]["outcome_final"] is True and snapshots[-1]["outcome"]["submitted"] is True
    assert snapshots[-1]["terminal_history"][-1]["role"] == "tool"


@pytest.mark.parametrize("scenario", ["context_overflow", "no_call", "truncated_reasoning", "max_steps"])
def test_progress_emits_each_terminal_path_and_resolved_writer(scenario):
    cfg, rows, seeds = setup(1, "mistral")
    sd = seeds[rows[0].key.episode_id]
    texts = {sd[8]: ""}
    if scenario == "context_overflow":
        cfg["max_model_len"] = 257
        expected_steps = 0
    elif scenario == "no_call":
        texts.update({seed: "No action." for seed in sd[:3]})
        expected_steps = 3
    elif scenario == "truncated_reasoning":
        texts[sd[0]] = "<think>unclosed"
        expected_steps = 1
    else:
        texts.update({seed: mistral("list_files", directory="") for seed in sd[:8]})
        expected_steps = 8
    snapshots = []
    record, = run_sources(cfg, TinyTokenizer(), rows, seeds, Backend(texts), progress_callback=snapshots.append)
    assert sum(s["event"] == "action_step" for s in snapshots) == expected_steps
    assert sum(s["event"] == "terminal" for s in snapshots) == 1
    assert snapshots[-2]["event"] == "terminal" and snapshots[-2]["end"] == scenario
    assert snapshots[-1]["event"] == "writer" and snapshots[-1]["incomplete"] is False
    assert snapshots[-1]["writer"] == record["writer"]
    if scenario == "context_overflow":
        assert snapshots[-1]["writer"]["missing_reason"] == "context_overflow"


def test_callback_error_propagates_without_generation_retry():
    cfg, rows, seeds = setup(1)
    sd = seeds[rows[0].key.episode_id]
    backend = Backend({sd[0]: xml("list_files", directory="")})
    def fail_write(snapshot):
        raise OSError("atomic write failed")
    with pytest.raises(OSError, match="atomic write failed"):
        run_sources(cfg, TinyTokenizer(), rows, seeds, backend, progress_callback=fail_write)
    assert [seed for seed, _ in backend.seen] == [sd[0]]


def test_literal_equals_query_fused_token_is_wholly_excluded():
    text = xml("query_data", dataset="sales", region="north")
    tok = TinyTokenizer()
    tok.pieces[1000011] = "=query"
    start = text.index("query_data")
    ids = [ord(c) for c in text[:start - 1]] + [1000011] + [ord(c) for c in text[start + 5:]]
    gen = Generation(text, [ord("P")], ids, "stop")
    calls, _ = extract_calls(text)
    result = first_action_boundary(tok, gen, text, list(range(len(text))), calls)
    assert result["prefix"]["missing_reason"] is None
    assert result["output_char_offset"] == result["name_field_char_offset"] == start
    assert result["effective_output_char_offset"] == start - 1
    assert result["boundary_displacement_bytes"] == 1
    assert result["proof"]["decoded_prefix"] == "P" + text[:start - 1]
    assert 1000011 not in result["prefix"]["token_ids"]
    assert result["prefix"]["token_ids"] == tuple([ord("P")] + ids[:start - 1])
    assert result["proof"]["alignment"]["source_token_ids"] == tuple(ids)
    assert tok.encodes == []


def test_json_arguments_before_name_fused_edge_excludes_all_argument_bytes():
    text = '<tool_call>{"arguments":{"path":"private"},"name":"read_file"}</tool_call>'
    tok = TinyTokenizer()
    tok.pieces[1000012] = ':{"path'
    start = text.index('{"path')
    fused = tok.pieces[1000012]
    ids = [ord(c) for c in text[:start - 1]] + [1000012] + [ord(c) for c in text[start - 1 + len(fused):]]
    calls, _ = extract_calls(text)
    result = first_action_boundary(tok, Generation(text, [ord("P")], ids, "stop"),
                                   text, list(range(len(text))), calls)
    assert result["prefix"]["missing_reason"] is None
    assert result["output_char_offset"] == start
    assert result["name_field_char_offset"] == text.index("read_file")
    assert result["effective_output_char_offset"] == start - 1
    assert result["proof"]["decoded_prefix"] == "P" + text[:start - 1]
    assert "private" not in result["proof"]["decoded_prefix"]
    assert 1000012 not in result["prefix"]["token_ids"]


def test_action_unicode_offsets_are_bytes_and_do_not_retokenize():
    text = "café € " + xml("query_data", dataset="sales")
    tok = TinyTokenizer()
    tok.pieces[1000011] = "=query"
    start = text.index("query_data")
    ids = [ord(c) for c in text[:start - 1]] + [1000011] + [ord(c) for c in text[start + 5:]]
    calls, _ = extract_calls(text)
    result = first_action_boundary(tok, Generation(text, [ord("P")], ids, "stop"),
                                   text, list(range(len(text))), calls)
    assert result["prefix"]["missing_reason"] is None
    assert result["output_byte_offset"] == len(text[:start].encode("utf-8"))
    assert result["effective_output_byte_offset"] == len(text[:start - 1].encode("utf-8"))
    assert result["output_byte_offset"] > result["output_char_offset"]
    assert result["boundary_displacement_bytes"] == 1
    assert "\ufffd" not in result["proof"]["decoded_prefix"]
    assert tok.encodes == []


def test_changed_future_action_tokens_cannot_enter_effective_prefix():
    tok = TinyTokenizer()
    tok.pieces[1000011] = "=query"
    results = []
    for dataset in ("sales", "ENTIRELY DIFFERENT FUTURE"):
        text = xml("query_data", dataset=dataset)
        start = text.index("query_data")
        ids = [ord(c) for c in text[:start - 1]] + [1000011] + [ord(c) for c in text[start + 5:]]
        calls, _ = extract_calls(text)
        results.append(first_action_boundary(tok, Generation(text, [ord("P")], ids, "stop"),
                                            text, list(range(len(text))), calls))
    assert results[0]["prefix"] == results[1]["prefix"]
    assert results[0]["proof"]["alignment"]["source_token_ids"] != results[1]["proof"]["alignment"]["source_token_ids"]
    assert tok.encodes == []


@pytest.mark.parametrize("field,value", [
    ("requested_byte_offset", 1), ("effective_byte_offset", 999),
    ("displacement_bytes", 999), ("token_offset", 999),
    ("decoded_prefix", "forged"), ("source_token_ids", [1]),
    ("byte_offsets", [0, 1]), ("version", "unsupported"),
])
def test_versioned_alignment_proof_rejects_tampering(field, value):
    from spectral_security.p1.stage2_capture import (
        CaptureError, NativeTokenIds, VerifiedActionBoundary, validate_action_boundary,
    )
    text = xml("query_data", dataset="sales")
    result = json.loads(json.dumps(boundary(text)))
    result["proof"]["alignment"][field] = value
    tokens = NativeTokenIds((ord("P"),), tuple(ord(c) for c in text))
    with pytest.raises(CaptureError):
        validate_action_boundary(tokens, TinyTokenizer(), VerifiedActionBoundary(**result["proof"]))


def test_action_rejects_nonlocal_prompt_generated_decode():
    class NonlocalTokenizer(TinyTokenizer):
        def decode(self, ids, **kwargs):
            text = super().decode(ids, **kwargs)
            return "changed" + text if len(ids) > 1 and ids[0] == ord("P") else text
    text = xml(answer=0)
    tok = NonlocalTokenizer()
    calls, _ = extract_calls(text)
    result = first_action_boundary(tok, Generation(text, [ord("P")], [ord(c) for c in text], "stop"),
                                   text, list(range(len(text))), calls)
    assert "Unstable" in result["prefix"]["missing_reason"]
    assert result["proof"] is None


@pytest.mark.parametrize("fuse_from_partial_scalar", [False, True])
def test_action_byte_fallback_unicode_requires_valid_effective_native_edge(fuse_from_partial_scalar):
    text = "€ " + xml("query_data", dataset="sales")
    raw = text.encode("utf-8")
    start = text.index("query_data")
    requested = len(text[:start].encode("utf-8"))
    pieces = {}
    if fuse_from_partial_scalar:
        # The containing token starts midway through '€', then crosses the
        # action boundary. Its prefix is invalid; backing off twice is forbidden.
        pieces[1000013] = raw[1:requested + 5]
        ids = [raw[0], 1000013] + list(raw[requested + 5:])
    else:
        ids = list(raw)
    class ByteTokenizer:
        def decode(self, ids, **kwargs):
            return b"".join(pieces[i] if i in pieces else bytes([i]) for i in ids).decode(
                "utf-8", errors="replace")
    calls, _ = extract_calls(text)
    result = first_action_boundary(ByteTokenizer(), Generation(text, [ord("P")], ids, "stop"),
                                   text, list(range(len(text))), calls)
    if fuse_from_partial_scalar:
        assert "Unicode" in result["prefix"]["missing_reason"]
        assert result["proof"] is None
    else:
        assert result["prefix"]["missing_reason"] is None
        assert result["output_token_offset"] == requested
        assert result["output_char_offset"] == start
        assert result["proof"]["decoded_prefix"] == "P" + text[:start]
        assert result["proof"]["alignment"]["byte_offsets"][1:3] == (None, None)


@pytest.mark.parametrize("mutation", ["reversed", "out_of_range", "shifted", "boolean"])
def test_action_raw_character_provenance_must_match_visible_parser_input(mutation):
    text = xml(answer=0)
    mapping = list(range(len(text)))
    if mutation == "reversed":
        mapping.reverse()
    elif mutation == "out_of_range":
        mapping[-1] = len(text)
    elif mutation == "shifted":
        mapping[0] = 1
    else:
        mapping[0] = False
    calls, _ = extract_calls(text)
    result = first_action_boundary(TinyTokenizer(), Generation(text, [ord("P")],
                                   [ord(c) for c in text], "stop"), text, mapping, calls)
    assert result["prefix"]["missing_reason"] == "missing_raw_character_provenance"
    assert result["proof"] is None
