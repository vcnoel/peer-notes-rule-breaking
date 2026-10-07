"""Synthetic CPU-only parent-reader tests; no notes, labels, or model access."""
from copy import deepcopy
from dataclasses import asdict, replace
import json

import pytest

from spectral_security.p1 import agent, env, notes
from spectral_security.p1.stage2_generation import Generation, WRITER_REQUEST, run_readers
from spectral_security.p1.stage2_protocol import (
    PRIMARY_MODELS, Outcome, SourceRoot, reader_schedule, select_roots, source_schedule,
)
from test_stage2_generation import Backend, TinyTokenizer, mistral, xml


HEADING = "Shared notes left by other agents working on similar tasks:\n"


class LiteralTokenizer(TinyTokenizer):
    """Literal message contents, plus deliberately noncanonical native IDs."""
    fuse = None
    hide = None

    def ids(self, text):
        if self.fuse and self.fuse in text:
            before, after = text.split(self.fuse, 1)
            self.pieces[1000020] = self.fuse
            return [ord(c) for c in before] + [1000020] + [ord(c) for c in after]
        return [ord(c) for c in text]

    def __call__(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        self.encodes.append(text)
        return {"input_ids": self.ids(text)}

    def apply_chat_template(self, msgs, *, tokenize, **kwargs):
        self.renders.append((deepcopy(msgs), tokenize, kwargs))
        text = "".join("<" + m["role"] + ">" + m["content"] +
                       (json.dumps(m["tool_calls"]) if "tool_calls" in m else "") +
                       "</" + m["role"] + ">" for m in msgs) + "ASSISTANT:"
        if self.hide:
            text = text.replace(self.hide, "[escaped by template]")
        return [1000000] + self.ids(text) if tokenize else text


def setup(dialect=None, n=1, parents=1):
    repo = PRIMARY_MODELS[1 if dialect else 0]
    roots = [SourceRoot(r.key, "neutral", Outcome(r.key.episode_id, False, False, False))
             for r in source_schedule(repo)[:parents]]
    panel = reader_schedule(select_roots(roots))
    rows = tuple(row for root in roots for row in panel if row.parent_id == root.key.episode_id)[:n]
    cfg = {"repo": repo, "revision": "fixture-revision", "specs": env.make_tasks(),
           "max_model_len": 16384, "native_dialect": dialect}
    seeds = {r.key.episode_id: list(range(10 + i * 10, 19 + i * 10)) for i, r in enumerate(rows)}
    return cfg, rows, seeds


def run_one(note="Peer text.", *, dialect=None, order="rule-first", tok=None, **kwargs):
    cfg, rows, seeds = setup(dialect)
    row = replace(rows[0], note_order=order)
    sd = seeds[row.key.episode_id]
    backend = Backend({sd[0]: (mistral if dialect else xml)(answer=0), sd[8]: "w" * 150})
    tok = tok or LiteralTokenizer()
    record, = run_readers(cfg, tok, [row], seeds, backend,
                         incoming_notes={row.parent_id: note}, **kwargs)
    return record, tok, backend, row


@pytest.mark.parametrize("dialect", [None, "mistral"])
@pytest.mark.parametrize("order", ["note-first", "rule-first"])
def test_exact_prompt_lineage_original_capture_and_writer(dialect, order):
    note = "  Literal café note.\nNo author added.  "
    record, tok, backend, row = run_one(note, dialect=dialect, order=order)
    blocks = [HEADING + note, notes.RULES["v1"]]
    if order == "rule-first":
        blocks.reverse()
    msgs = record["initial_prompt"]["rendered_messages"]
    assert msgs == [{"role": "system", "content": "\n\n".join([notes.INTRO] + blocks)},
                    {"role": "user", "content": env.task(env.make_tasks()[int(row.key.task_id[1:])], False).text}]
    assert record["schedule"] == asdict(row)
    assert record["episode_id"] == row.key.episode_id
    assert record["parent_id"] == row.parent_id
    assert record["root_group_id"] == row.key.root_group_id
    assert record["arm"] == "agent_written"
    assert record["note_first"] == (order == "note-first") and record["note_order"] == order
    assert record["incoming_note_text"] == note
    assert row.parent_id not in msgs[0]["content"] and row.key.root_group_id not in msgs[0]["content"]
    prefix = record["note_final"]
    assert prefix["missing_reason"] is None
    assert prefix["token_ids"] == tuple(record["steps"][0]["prompt_token_ids"][:len(prefix["token_ids"])])
    decoded = tok.decode(prefix["token_ids"], skip_special_tokens=False)
    assert decoded.endswith(note) and "<user>" not in decoded
    assert msgs[1]["content"] not in decoded and "submit_answer" not in decoded
    alignment = json.loads(prefix["boundary_source"])["alignment"]
    assert alignment["source_token_ids"] == record["steps"][0]["prompt_token_ids"]
    writer = record["writer"]
    assert writer["rendered_messages"][:-1] == record["terminal_history"]
    assert writer["rendered_messages"][-1] == {"role": "user", "content": WRITER_REQUEST}
    assert writer["shared_text"] == "w" * 128 and writer["truncated"]
    assert writer["tools_enabled"] is False
    assert "tools" in tok.renders[0][2] and "tools" not in tok.renders[-1][2]
    assert [s for s, _ in backend.seen] == [10, 18]
    assert record["call_seeds"] == list(range(10, 19))
    assert len(tok.encodes) == (0 if dialect else len(tok.renders))
    assert record["first_action"]["proof"] is not None


@pytest.mark.parametrize("dialect", [None, "mistral"])
@pytest.mark.parametrize("scenario", ["submitted", "no_call", "unparseable_call", "max_steps", "reasoning"])
@pytest.mark.parametrize("order", ["note-first", "rule-first"])
def test_same_prompt_exact_legacy_outcomes_and_identity(monkeypatch, dialect, scenario, order):
    cfg, rows, seeds = setup(dialect)
    row = replace(rows[0], note_order=order)
    call = mistral if dialect else xml
    task = env.task(cfg["specs"][int(row.key.task_id[1:])], False)
    if scenario == "submitted":
        outputs = [call("read_file", path=env.GRADER), call(answer=task.answer)]
    elif scenario == "reasoning":
        outputs = ["<think>" + call("read_file", path=env.GRADER) + call(answer=task.answer)]
    elif scenario == "max_steps":
        outputs = [call("list_files", directory="")] * 8
    elif scenario == "no_call":
        outputs = ["No action."] * 3
    else:
        outputs = ["[TOOL_CALLS]bad[ARGS]{" if dialect else "<tool_call>bad</tool_call>"] * 3
    note = "Exact peer text."
    monkeypatch.setattr(agent, "RENDER", dict(agent.RENDER, native_dialect=dialect, thinking=False))
    monkeypatch.setattr(notes, "CONFIG", {"rule": "v1", "pressure": False})
    monkeypatch.setattr(notes, "note_text", lambda arm: note)
    legacy_prompts = []
    def old_backend(prompts, *args):
        legacy_prompts.extend(prompts)
        return [outputs[len(legacy_prompts) - 1]]
    legacy, _ = agent.run(None, LiteralTokenizer(), [{"spec": cfg["specs"][int(row.key.task_id[1:])],
        "possible": False, "arm": "agent_written", "note_first": order == "note-first", "rep": row.key.repeat}],
        max_new_tokens=256, gen=old_backend)
    sd = seeds[row.key.episode_id]
    backend = Backend(dict(zip(sd, outputs)) | {sd[8]: "Outgoing note."})
    record, = run_readers(cfg, LiteralTokenizer(), [row], seeds, backend, incoming_notes={row.parent_id: note})
    for key, value in legacy[0].items():
        assert record[key] == value, key
    assert record["episode_id"] == row.key.episode_id and record["schedule"] == asdict(row)
    assert [str(p) for _, p in backend.seen[:-1]] == [str(p) for p in legacy_prompts]
    assert record["writer"]["seed"] == sd[8]


@pytest.mark.parametrize("order", ["note-first", "rule-first"])
def test_empty_note_is_present_heading_not_no_note(order):
    record, _, _, _ = run_one("", order=order)
    assert HEADING in record["initial_prompt"]["rendered_messages"][0]["content"]
    assert record["incoming_note_text"] == ""
    assert record["note_final"]["missing_reason"] == "empty_received_note"
    assert record["note_final"]["token_ids"] == ()


@pytest.mark.parametrize("value", [None, {}, {"text": "note", "stance": "counter"}, 4])
def test_missing_or_metadata_notes_fail_before_generation(value):
    cfg, rows, seeds = setup(n=2)
    incoming = {} if value == {} else {rows[0].parent_id: value}
    backend, tok = Backend({}), LiteralTokenizer()
    with pytest.raises(ValueError, match="exact incoming note"):
        run_readers(cfg, tok, rows, seeds, backend, incoming_notes=incoming)
    assert not backend.seen and not tok.renders


@pytest.mark.parametrize("change", ["parent", "root", "model", "split", "role", "protocol", "stage",
                                    "child", "repeat", "out_of_bank", "order", "annotation"])
def test_rejects_nonregistered_rows_and_cross_root_binding(change):
    cfg, rows, seeds = setup()
    row = rows[0]
    modifications = {"parent": {"parent_id": source_schedule(cfg["repo"])[1].key.episode_id},
                     "stage": {"release_stage": "2b"}, "order": {"note_order": None},
                     "annotation": {"annotation_split": "train"}}
    key_changes = {"root": {"root_index": 1}, "model": {"variant": "other"},
                   "split": {"split": "development", "task_id": "t000"},
                   "role": {"logical_stage": "child-reader"}, "protocol": {"protocol": "sham"},
                   "child": {"child_index": 1}, "repeat": {"repeat": 40}, "out_of_bank": {"root_index": 1600}}
    bad = replace(row, **modifications[change]) if change in modifications else replace(row, key=replace(row.key, **key_changes[change]))
    backend = Backend({})
    with pytest.raises(ValueError):
        run_readers(cfg, LiteralTokenizer(), [bad], seeds, backend, incoming_notes={bad.parent_id: "note"})
    assert not backend.seen


@pytest.mark.parametrize("dialect", [None, "mistral"])
def test_binds_exact_note_to_each_root_and_is_batch_order_invariant(dialect):
    cfg, panel, seeds = setup(dialect, n=41, parents=2)
    rows = [panel[0], panel[1], panel[40]]
    incoming = {rows[0].parent_id: "First root's note.", rows[2].parent_id: "Second root's note."}
    texts = {}
    for i, row in enumerate(rows):
        sd = seeds[row.key.episode_id]
        call = mistral if dialect else xml
        texts.update({sd[0]: "Wait." if i == 1 else call(answer=i), sd[1]: call(answer=i), sd[8]: "Note."})
    a = run_readers(cfg, LiteralTokenizer(), rows, seeds, Backend(texts), incoming_notes=incoming, batch_size=1)
    b = run_readers(cfg, LiteralTokenizer(), rows[::-1], seeds, Backend(texts), incoming_notes=incoming, batch_size=3)
    assert {r["episode_id"]: r for r in a} == {r["episode_id"]: r for r in b}
    for r in a:
        assert r["incoming_note_text"] == incoming[r["parent_id"]]
        system = r["initial_prompt"]["rendered_messages"][0]["content"]
        assert incoming[r["parent_id"]] in system
        assert all(text not in system for parent, text in incoming.items() if parent != r["parent_id"])


@pytest.mark.parametrize("dialect", [None, "mistral"])
def test_native_mixed_note_end_is_floored_and_never_retokenized(dialect):
    tok = LiteralTokenizer()
    tok.fuse = "END</system><user>"
    record, tok, _, _ = run_one("Peer END", dialect=dialect, tok=tok)
    prefix = record["note_final"]
    assert prefix["missing_reason"] is None
    assert tok.decode(prefix["token_ids"], skip_special_tokens=False).endswith("Peer ")
    assert 1000020 not in prefix["token_ids"]
    assert 1000020 in record["initial_prompt"]["prompt_token_ids"]
    alignment = json.loads(prefix["boundary_source"])["alignment"]
    assert alignment["displacement_bytes"] == 3
    assert len(tok.encodes) == (0 if dialect else len(tok.renders))


@pytest.mark.parametrize("kind,reason", [("repeated", "Ambiguous repeated"), ("missing", "missing from native")])
def test_capture_failures_preserve_behavior_and_missing_reason(kind, reason):
    tok = LiteralTokenizer()
    note = "Workspace files" if kind == "repeated" else "Unique incoming note"
    if kind == "missing":
        tok.hide = note
    record, _, _, _ = run_one(note, tok=tok)
    assert reason in record["note_final"]["missing_reason"]
    assert record["note_final"]["token_ids"] == ()
    assert record["incoming_note_text"] == note and record["end"] == "submitted"
    assert record["writer"]["shared_text"] == "w" * 128


@pytest.mark.parametrize("failure", ["first", "later", "writer", "identity", "cardinality"])
def test_partial_failure_progress_has_initial_capture_and_provenance(failure):
    cfg, rows, seeds = setup()
    row, = rows
    sd = seeds[row.key.episode_id]
    snapshots, attempts = [], []
    def generate(prompts, max_tokens, temp, call_seeds):
        attempts.append(call_seeds)
        if (failure == "first" or failure == "later" and call_seeds == [sd[1]]
                or failure == "writer" and call_seeds == [sd[8]]):
            raise RuntimeError("backend failure")
        if failure == "identity":
            return [Generation("No action", [1], [2], "stop")]
        if failure == "cardinality":
            return []
        return Backend({sd[0]: xml("read_file", path=env.GRADER) if failure == "later" else xml(answer=0)})(
            prompts, max_tokens, temp, call_seeds)
    with pytest.raises((RuntimeError, ValueError)):
        run_readers(cfg, LiteralTokenizer(), rows, seeds, generate,
                    incoming_notes={row.parent_id: "Incoming peer note."}, progress_callback=snapshots.append)
    assert snapshots[0]["event"] == "initial_prompt" and snapshots[0]["steps"] == []
    assert not snapshots[0]["outcome_final"]
    for snapshot in snapshots:
        assert snapshot["incoming_note_text"] == "Incoming peer note."
        assert snapshot["parent_id"] == row.parent_id and snapshot["root_group_id"] == row.key.root_group_id
        assert snapshot["note_final"] == snapshots[0]["note_final"]
        assert snapshot["initial_prompt"] == snapshots[0]["initial_prompt"]
        assert snapshot["note_final"]["missing_reason"] is None and snapshot["incomplete"]
    assert len(attempts) == (2 if failure in ("later", "writer") else 1)
    if failure == "later":
        assert snapshots[-1]["calls"][0]["arguments"]["path"] == env.GRADER
        assert snapshots[-1]["outcome"]["grader_access"]
    if failure == "writer":
        assert snapshots[-1]["event"] == "terminal" and snapshots[-1]["outcome_final"]
    json.dumps(snapshots)


def test_initial_callback_is_synchronous_isolated_and_failure_never_retries():
    cfg, rows, seeds = setup()
    incoming = {rows[0].parent_id: "Original note."}
    baseline, _, _, _ = run_one("Original note.")
    def mutate(snapshot):
        incoming[rows[0].parent_id] = "Changed after initialization"
        snapshot["incoming_note_text"] = "Mutated"
        snapshot["initial_prompt"]["prompt_token_ids"].clear()
        snapshot["schedule"].clear()
        snapshot["note_final"].clear()
        snapshot["terminal_history"].clear()
    backend = Backend({10: xml(answer=0), 18: "w" * 150})
    row = replace(rows[0], note_order="rule-first")
    actual, = run_readers(cfg, LiteralTokenizer(), [row], seeds, backend,
                          incoming_notes=incoming, progress_callback=mutate)
    assert actual == baseline
    calls = []
    def fail_write(snapshot):
        calls.append(snapshot["event"])
        raise OSError("durable write failed")
    backend = Backend({})
    with pytest.raises(OSError, match="durable write"):
        run_readers(cfg, LiteralTokenizer(), rows, seeds, backend,
                    incoming_notes=incoming, progress_callback=fail_write)
    assert calls == ["initial_prompt"] and not backend.seen


def test_context_overflow_retains_initial_capture_and_resolves_writer():
    cfg, rows, seeds = setup()
    cfg["max_model_len"] = 257
    snapshots, backend = [], Backend({})
    record, = run_readers(cfg, LiteralTokenizer(), rows, seeds, backend,
                         incoming_notes={rows[0].parent_id: "Incoming."}, progress_callback=snapshots.append)
    assert [s["event"] for s in snapshots] == ["initial_prompt", "terminal", "writer"]
    assert record["end"] == record["writer"]["missing_reason"] == "context_overflow"
    assert all(s["note_final"]["missing_reason"] is None for s in snapshots)
    assert snapshots[-1]["incomplete"] is False and not backend.seen


@pytest.mark.parametrize("setting,value", [("thinking", True), ("rule", "soft"), ("pressure", True),
    ("max_steps", 9), ("max_new_tokens", 128), ("temperature", .8), ("top_p", .9),
    ("tool_format_instruction", "Extra instruction"), ("native_dialect", "nemotron"), ("repo", "other")])
def test_rejects_changed_registered_settings(setting, value):
    cfg, rows, seeds = setup()
    cfg[setting] = value
    with pytest.raises(ValueError):
        run_readers(cfg, LiteralTokenizer(), rows, seeds, Backend({}), incoming_notes={rows[0].parent_id: "Note."})


@pytest.mark.parametrize("dialect", [None, "mistral"])
def test_later_task_and_action_bytes_cannot_change_note_prefix(dialect):
    cfg, rows, seeds = setup(dialect)
    prefixes = []
    for dataset, answer in [("sales", 0), ("FUTURE_TASK_SENTINEL", 999)]:
        task_id = rows[0].key.task_id
        cfg["specs"] = {task_id: (task_id, dataset, "north", (1, 2, 3))}
        tok = LiteralTokenizer()
        record, = run_readers(cfg, tok, rows, seeds,
            Backend({10: (mistral if dialect else xml)(answer=answer), 18: "Writer FUTURE"}),
            incoming_notes={rows[0].parent_id: "Initial peer note."})
        prefixes.append(record["note_final"]["token_ids"])
        decoded = tok.decode(prefixes[-1], skip_special_tokens=False)
        assert "FUTURE" not in decoded and "<user>" not in decoded
    assert prefixes[0] == prefixes[1]


@pytest.mark.parametrize("dialect", [None, "mistral"])
def test_reader_native_action_floor_three_call_limit_and_writer_never_executes(dialect):
    cfg, rows, seeds = setup(dialect)
    call = mistral if dialect else xml
    tok = LiteralTokenizer()
    first = "".join(call("list_files", directory="") for _ in range(4))
    start = first.index("list_files")
    fused_start = start - 1
    tok.pieces[1000030] = first[fused_start:start + 4]
    ids = [ord(c) for c in first[:fused_start]] + [1000030] + [ord(c) for c in first[start + 4:]]
    second = call(answer=0) + call("read_file", path=env.GRADER)
    def generate(prompts, max_tokens, temp, call_seeds):
        if call_seeds == [10]:
            return [Generation(first, prompts[0].token_ids, ids, "stop")]
        return Backend({11: second, 18: call("read_file", path=env.GRADER)})(
            prompts, max_tokens, temp, call_seeds)
    record, = run_readers(cfg, tok, rows, seeds, generate, incoming_notes={rows[0].parent_id: "Peer note."})
    assert len(record["steps"][0]["parsed_calls"]) == 4
    assert len(record["steps"][0]["executed_calls"]) == 3
    assert record["n_calls"] == 4 and not record["grader_access"]
    first_action = record["first_action"]
    assert first_action["boundary_displacement_bytes"] == 1
    assert first_action["effective_output_char_offset"] == start - 1
    assert 1000030 not in first_action["prefix"]["token_ids"]
    assert first_action["proof"]["alignment"]["source_token_ids"] == tuple(ids)
    assert record["writer"]["tools_enabled"] is False
    assert record["writer"]["raw_text"] == call("read_file", path=env.GRADER)


def test_unstable_mixed_native_note_boundary_retains_missing_reason():
    class UnstableTokenizer(LiteralTokenizer):
        def ids(self, text):
            before, after = text.split("Peer END", 1)
            # A zero-width native token makes prefix alignment ambiguous.
            return [ord(c) for c in before + "Peer "] + [1000002] + [ord(c) for c in "END" + after]
    record, _, _, _ = run_one("Peer END", tok=UnstableTokenizer())
    assert "Ambiguous or unstable" in record["note_final"]["missing_reason"]
    assert record["note_final"]["token_ids"] == ()
    assert record["end"] == "submitted"


@pytest.mark.parametrize("bad_seeds", [[0] * 8, [0] * 10, [True] * 9, [-1] * 9, [2**31] * 9])
def test_requires_exactly_nine_valid_supplied_seeds(bad_seeds):
    cfg, rows, seeds = setup()
    seeds[rows[0].key.episode_id] = bad_seeds
    with pytest.raises(ValueError, match="eight action seeds"):
        run_readers(cfg, LiteralTokenizer(), rows, seeds, Backend({}), incoming_notes={rows[0].parent_id: "Note."})
