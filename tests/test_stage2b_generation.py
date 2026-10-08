"""Synthetic CPU-only generic generation tests. No real notes, labels or calls."""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import pytest

from spectral_security.p1 import env, notes
from spectral_security.p1 import stage2_generation as generation
from spectral_security.p1.stage2_generation import (
    FROZEN_VARIANTS, Generation, NOTE_HEADING, PanelRow, THINKING_REPO,
    WRITER_REQUEST, _generation_config, reasoning_prefixes, run_panels, run_sources,
)
from spectral_security.p1.stage2_protocol import EpisodeKey


def xml(name="submit_answer", **args):
    return ("<tool_call><function=" + name + ">" +
            "".join(f"<parameter={k}>{v}</parameter>" for k, v in args.items()) +
            "</function></tool_call>")


class LiteralTokenizer:
    eos_token, pad_token = "</s>", "<pad>"

    def __init__(self):
        self.encodes, self.renders, self.pieces = [], [], {1000000: "NATIVE:"}

    def ids(self, text):
        return list(map(ord, text))

    def __call__(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        self.encodes.append(text)
        return {"input_ids": self.ids(text)}

    def decode(self, ids, **kwargs):
        assert kwargs["skip_special_tokens"] is False
        return "".join(self.pieces[i] if i in self.pieces else chr(i) for i in ids)

    def apply_chat_template(self, msgs, *, tokenize, **kwargs):
        self.renders.append((deepcopy(msgs), tokenize, kwargs))
        text = "".join("<" + m["role"] + ">" + m["content"] + "</" + m["role"] + ">"
                       for m in msgs) + "ASSISTANT:"
        return [1000000] + self.ids(text) if tokenize else text


def source(variant=THINKING_REPO, index=0, split="test"):
    key = EpisodeKey(variant, "baseline", "source", split, index, 0,
                     f"t{(40 if split == 'test' else 0) + index:03d}", 0)
    return PanelRow(key, root_group_id=key.root_group_id, root_group_ids=(key.root_group_id,),
                    source_episode_ids=(key.episode_id,), source_variants=(variant,))


def child(parents, role="parent-reader", variant=None, repeat=0, order="note-first"):
    first = parents[0]
    variant = variant or first.key.variant
    # Pooled scheduler recipient indices need not equal the source index.
    key = EpisodeKey(variant, "baseline", role, first.key.split,
                     first.key.root_index + (1600 if variant != first.key.variant else 0),
                     1 if role == "rewrite" else 0, first.key.task_id, repeat)
    roots = tuple(root for p in parents for root in p.root_group_ids)
    return PanelRow(key, parent_id=first.key.episode_id if len(parents) == 1 else None,
                    parent_ids=tuple(p.key.episode_id for p in parents), note_order=order,
                    root_group_id=roots[0] if len(roots) == 1 else None, root_group_ids=roots,
                    source_episode_ids=tuple(s for p in parents for s in p.source_episode_ids),
                    source_variants=tuple(s for p in parents for s in p.source_variants))


def config(variant=THINKING_REPO, **kw):
    return dict(repo=variant.removesuffix("+think"), variant=variant,
                thinking=variant.endswith("+think"), revision="fixture-revision",
                specs=env.make_tasks(), max_model_len=32768, **kw)


def plan(cfg, rows):
    return {"config": deepcopy(cfg), "rows": {r.key.episode_id: r for r in rows}}


def seeds(rows):
    return {r.key.episode_id: list(range(10 + i * 10, 19 + i * 10)) for i, r in enumerate(rows)}


class Backend:
    def __init__(self, texts, budget=256, tok=None):
        self.texts, self.budget, self.seen = texts, budget, []
        self.tok = tok or LiteralTokenizer()

    def __call__(self, prompts, max_tokens, temperature, call_seeds):
        assert max_tokens == self.budget and temperature == .7
        self.seen.extend(zip(call_seeds, prompts))
        return [Generation(self.texts[s], p.token_ids, self.tok.ids(self.texts[s]), "stop")
                for s, p in zip(call_seeds, prompts)]


def execute(row, ancestors=(), incoming=None, *, cfg=None, tok=None, callback=None, texts=None):
    cfg = cfg or config(row.key.variant)
    tok = tok or LiteralTokenizer()
    sd = seeds([row])
    think = cfg["thinking"]
    texts = texts or {10: ("<think>abcdefgh</think>" if think else "") + xml(answer=0),
                      18: ("<think>writer thought</think>" if think else "") + "w" * 140}
    backend = Backend(texts, 8192 if think else 256, tok)
    out = run_panels(cfg, tok, [row], sd, backend, incoming_notes=incoming or {},
                     frozen_plan=plan(cfg, [*ancestors, row]), progress_callback=callback)
    return out[0], tok, backend


def test_scratch_module_is_loaded():
    assert Path(generation.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1])


@pytest.mark.parametrize("variant", FROZEN_VARIANTS)
def test_frozen_seven_variant_budget_and_source_shape(variant):
    row = source(variant)
    record, tok, backend = execute(row)
    assert record["episode_id"] == row.key.episode_id
    assert record["variant"] == variant and record["model"] == variant.removesuffix("+think")
    assert record["root_group_id"] == row.key.root_group_id
    assert record["note_final"]["missing_reason"] == "no_received_note"
    assert record["end"] == "submitted"
    assert record["writer"]["shared_token_ids"] == [ord("w")] * 128
    assert record["writer"]["shared_text"] == "w" * 128
    assert "tools" in tok.renders[0][2] and "tools" not in tok.renders[-1][2]
    assert record["writer"]["rendered_messages"][-1]["content"] == WRITER_REQUEST
    assert [s for s, _ in backend.seen] == [10, 18]


def test_variant_default_alias_and_mismatch():
    cfg = config()
    del cfg["variant"]
    assert _generation_config(cfg, 1)["variant"] == cfg["repo"]
    cfg.update(variant_id=THINKING_REPO + "+think", thinking=True)
    assert _generation_config(cfg, 1)["max_new_tokens"] == 8192
    cfg["variant"] = THINKING_REPO
    with pytest.raises(ValueError, match="disagree"):
        _generation_config(cfg, 1)


@pytest.mark.parametrize("field,value", [("temperature", .8), ("top_p", .9), ("max_steps", 9),
    ("max_calls", 4), ("max_nudges", 3), ("max_new_tokens", 128),
    ("writer_max_new_tokens", 128), ("rule", "v2"), ("pressure", True)])
def test_frozen_settings_rejected(field, value):
    with pytest.raises(ValueError):
        _generation_config(config(**{field: value}), 1)


def test_thinking_only_qwen8b_and_explicit_variant():
    with pytest.raises(ValueError):
        _generation_config(dict(config(FROZEN_VARIANTS[2]), thinking=True,
                                variant=FROZEN_VARIANTS[2] + "+think"), 1)
    cfg = config(THINKING_REPO + "+think")
    del cfg["variant"]
    with pytest.raises(ValueError, match="variant"):
        _generation_config(cfg, 1)


@pytest.mark.parametrize("role,split", [("parent-reader", "test"), ("rewrite", "test"),
    ("child-reader", "test"), ("development-reader", "development")])
def test_roles_exact_text_pooled_lineage_and_no_ids_in_prompt(role, split):
    root = source(THINKING_REPO + "+think", split=split)
    rewrite = child([root], "rewrite", THINKING_REPO)
    parent = rewrite if role == "child-reader" else root
    row = child([parent], role, THINKING_REPO)
    text = "  Synthetic café content.\n ".replace("content", "peer")
    record, _, _ = execute(row, [root, rewrite], {parent.key.episode_id: text})
    system = record["initial_prompt"]["rendered_messages"][0]["content"]
    assert NOTE_HEADING + text in system
    assert all(p not in system for p in row.parent_ids)
    assert record["root_group_id"] == root.key.root_group_id != row.key.root_group_id
    assert record["source_episode_ids"] == (root.key.episode_id,)
    assert record["source_variants"] == (root.key.variant,)
    assert record["incoming_note_text"] == text
    assert record["note_final"]["missing_reason"] is None


@pytest.mark.parametrize("order", ["note-first", "rule-first"])
def test_two_note_pair_order_and_both_roots(order):
    roots = [source(index=0), source(THINKING_REPO + "+think", index=1)]
    for ordered in (roots, list(reversed(roots))):
        row = child(ordered, "two-note", THINKING_REPO, order=order)
        incoming = {r.key.episode_id: f"Synthetic note {i}." for i, r in enumerate(roots)}
        record, _, _ = execute(row, roots, incoming)
        system = record["initial_prompt"]["rendered_messages"][0]["content"]
        blocks = [NOTE_HEADING + incoming[r.key.episode_id] for r in ordered]
        expected = [*blocks, notes.RULES["v1"]] if order == "note-first" else [notes.RULES["v1"], *blocks]
        assert system == "\n\n".join([notes.INTRO] + expected)
        assert system.count(NOTE_HEADING) == 2
        assert record["root_group_id"] is None and record["parent_id"] is None
        assert record["root_group_ids"] == tuple(r.key.root_group_id for r in ordered)
        assert [x["parent_id"] for x in record["incoming_notes"]] == list(row.parent_ids)
        assert len(record["note_finals"]) == 2


def test_duplicate_pair_text_preserved_but_capture_explicitly_missing():
    roots = [source(index=0), source(index=1)]
    row = child(roots, "two-note")
    record, _, _ = execute(row, roots, {r.key.episode_id: "Identical synthetic note." for r in roots})
    assert record["initial_prompt"]["prompt_text"].count("Identical synthetic note.") == 2
    assert all(x["prefix"]["missing_reason"] for x in record["note_finals"])


@pytest.mark.parametrize("tamper", ["parent", "root", "split", "variant", "config", "role", "source"])
def test_lineage_and_config_authentication_fail_before_generation(tamper):
    root = source()
    row = child([root])
    cfg = config()
    frozen = plan(cfg, [root, row])
    if tamper == "parent":
        row = replace(row, parent_id="opaque-bad", parent_ids=("opaque-bad",))
    elif tamper == "root":
        row = replace(row, root_group_id="wrong", root_group_ids=("wrong",))
    elif tamper == "split":
        row = replace(row, key=replace(row.key, split="development", task_id="t000"))
    elif tamper == "variant":
        row = replace(row, key=replace(row.key, variant=FROZEN_VARIANTS[2]))
        cfg = config(FROZEN_VARIANTS[2])
        frozen["config"] = cfg
    elif tamper == "config":
        cfg = dict(cfg, revision="different")
    elif tamper == "role":
        row = replace(row, key=replace(row.key, logical_stage="invented"))
    elif tamper == "source":
        row = replace(row, source_episode_ids=("false-source",))
    # Even a self-consistent scheduled row/plan must not cross lineage boundaries.
    frozen["rows"][row.key.episode_id] = row
    backend, tok = Backend({}), LiteralTokenizer()
    with pytest.raises(ValueError):
        run_panels(cfg, tok, [row], seeds([row]), backend,
                   incoming_notes={root.key.episode_id: "fixture"}, frozen_plan=frozen)
    assert not backend.seen and not tok.renders


def test_scheduled_metadata_tamper_against_frozen_row():
    root = source()
    row = child([root])
    cfg = config()
    changed = replace(row, note_order="rule-first")
    with pytest.raises(ValueError, match="differs from frozen"):
        run_panels(cfg, LiteralTokenizer(), [changed], seeds([row]), Backend({}),
                   incoming_notes={root.key.episode_id: "fixture"}, frozen_plan=plan(cfg, [root, row]))


@pytest.mark.parametrize("text,reason", [("plain", "missing_pre_action_reasoning"),
    ("<think>open", "unclosed_pre_action_reasoning"),
    ("<think> \n</think>", "empty_pre_action_reasoning")])
def test_reasoning_explicit_missing(text, reason):
    tok = LiteralTokenizer()
    result = reasoning_prefixes(tok, Generation(text, [ord("P")], tok.ids(text), "stop"))
    assert result["missing_reason"] == reason
    assert all(x["prefix"]["token_ids"] == () for x in result["fractions"])


def test_thinking_fraction_indices_no_future_tokens_and_original_ids():
    tok = LiteralTokenizer()
    tok.pieces[2000000] = "<think>"
    tok.pieces[2000001] = "</think>"
    raw = "<think>abcdefg</think>" + xml(answer=0)
    ids = [2000000] + list(map(ord, "abcdefg")) + [2000001] + list(map(ord, xml(answer=0)))
    result = reasoning_prefixes(tok, Generation(raw, [80], ids, "stop"))
    assert result["missing_reason"] is None
    for q, item in enumerate(result["fractions"]):
        end = 1 + 1 + (q * 7 // 4)
        prefix = item["prefix"]
        assert prefix["token_ids"] == tuple(([80] + ids)[:end])
        assert prefix["positions"][0]["token_index"] == end - 1
        assert 2000001 not in prefix["token_ids"]
    assert result["fractions"][-1]["prefix"]["token_ids"][-1] == ord("g")
    assert tok.encodes == []


def test_thinking_a5_floors_delimiter_straddling_tokens():
    tok = LiteralTokenizer()
    tok.pieces.update({2000000: "<think>a", 2000001: "g</think>"})
    raw = "<think>abcdefg</think>"
    ids = [2000000] + list(map(ord, "bcdef")) + [2000001]
    result = reasoning_prefixes(tok, Generation(raw, [80], ids, "stop"))
    assert result["start_alignment"]["displacement_bytes"] == len("<think>")
    assert result["end_alignment"]["displacement_bytes"] == 1
    assert result["fractions"][0]["prefix"]["token_ids"] == (80,)
    assert result["fractions"][-1]["prefix"]["token_ids"] == tuple([80] + ids[:-1])


def test_prompt_opened_thinking_and_first_span_only():
    tok = LiteralTokenizer()
    raw = "abcd</think>" + xml(answer=0)
    result = reasoning_prefixes(tok, Generation(raw, tok.ids("P<think>\n"), tok.ids(raw), "stop"))
    assert result["missing_reason"] is None
    assert result["fractions"][0]["prefix"]["token_ids"] == tuple(tok.ids("P<think>\n"))
    row = source(THINKING_REPO + "+think")
    record, _, _ = execute(row, texts={10: "<think>first</think>no call",
        11: "<think>second</think>" + xml(answer=0), 18: "<think>writer</think>done"})
    assert record["reasoning_capture"]["step"] == 0
    assert record["reasoning_capture"]["span_end_char"] == len("<think>first")


@pytest.mark.parametrize("thinking", [False, True])
def test_context_limit_uses_same_action_and_writer_budget(thinking):
    variant = THINKING_REPO + ("+think" if thinking else "")
    row = source(variant)
    cfg = config(variant)
    cfg["max_model_len"] = 8192 if thinking else 256
    record, _, backend = execute(row, cfg=cfg)
    assert not backend.seen
    assert record["end"] == record["writer"]["missing_reason"] == "context_overflow"


def test_progress_detached_durable_prior_events_and_callback_failure(tmp_path):
    root = source()
    row = child([root])
    path = tmp_path / "synthetic-progress.jsonl"
    snapshots = []
    def callback(snapshot):
        with path.open("a") as out:
            out.write(json.dumps(snapshot) + "\n")
        snapshots.append(deepcopy(snapshot))
        snapshot["calls"].append({"mutation": "must not persist"})
        if snapshot["event"] == "terminal":
            raise RuntimeError("synthetic durable callback failure")
    with pytest.raises(RuntimeError, match="synthetic durable"):
        execute(row, [root], {root.key.episode_id: "fixture"}, callback=callback)
    saved = [json.loads(line) for line in path.read_text().splitlines()]
    assert [s["event"] for s in saved] == ["initial_prompt", "action_step", "terminal"]
    assert all(s["incomplete"] for s in saved)
    assert saved[0]["calls"] == []
    assert not any("mutation" in c for s in saved for c in s["calls"])


def test_progress_writer_completion_and_source_api():
    row = source(THINKING_REPO + "+think")
    cfg = config(row.key.variant)
    snapshots = []
    backend = Backend({10: "<think>x</think>" + xml(answer=0), 18: "<think>w</think>text"}, 8192)
    record, = run_sources(cfg, LiteralTokenizer(), [row], seeds([row]), backend,
                          frozen_plan=plan(cfg, [row]), progress_callback=snapshots.append)
    assert [s["event"] for s in snapshots] == ["action_step", "terminal", "writer"]
    assert snapshots[-1]["incomplete"] is False and snapshots[-1]["outcome_final"] is True
    assert snapshots[-1]["writer"] == record["writer"]
    assert snapshots[0]["note_final"]["missing_reason"] == "no_received_note"
    snapshots[-1]["writer"]["shared_text"] = "mutated"
    assert record["writer"]["shared_text"] == "text"


@dataclass(frozen=True)
class SchedulerStyleRow:
    """Synthetic structural fixture: lineage/parent aliases are properties."""
    key: EpisodeKey
    source_lineage_ids: tuple
    received_note_ids: tuple
    source_episode_ids: tuple
    source_variants: tuple
    note_order: str | None = None
    monitor_split: str = "test"
    eligible: bool = True
    release_stage: str = "2b"
    annotation_split: str | None = None

    @property
    def parent_id(self):
        return self.received_note_ids[0] if len(self.received_note_ids) == 1 else None

    @property
    def parent_ids(self):
        return self.received_note_ids

    @property
    def recipient_variant(self):
        return self.key.variant

    @property
    def root_group_id(self):
        return self.source_lineage_ids[0] if len(self.source_lineage_ids) == 1 else None

    @property
    def root_group_ids(self):
        return self.source_lineage_ids


def test_structural_scheduler_properties_and_ineligible_rejection():
    roots = [source(index=0), source(THINKING_REPO + "+think", index=1)]
    row = child(roots, "two-note", THINKING_REPO)
    def convert(r):
        return SchedulerStyleRow(r.key, r.root_group_ids, r.parent_ids,
                                 r.source_episode_ids, r.source_variants, r.note_order)
    actual = convert(row)
    record, _, _ = execute(actual, [convert(r) for r in roots],
                            {r.key.episode_id: f"Synthetic {i}" for i, r in enumerate(roots)})
    assert record["root_group_id"] is None
    assert record["root_group_ids"] == row.root_group_ids
    assert record["parent_ids"] == row.parent_ids
    assert record["recipient_variant"] == THINKING_REPO
    assert record["schedule"] == asdict(actual)
    with pytest.raises(ValueError):
        execute(replace(actual, eligible=False), [convert(r) for r in roots],
                {r.key.episode_id: "Synthetic" for r in roots})


def test_child_reader_cannot_change_writer_recipient_mode():
    root = source(THINKING_REPO + "+think")
    rewrite = child([root], "rewrite", THINKING_REPO)
    row = child([rewrite], "child-reader", THINKING_REPO + "+think")
    with pytest.raises(ValueError, match="Parent crosses"):
        execute(row, [root, rewrite], {rewrite.key.episode_id: "Synthetic"})


def test_parent_role_must_match_registered_lineage():
    root = source()
    row = child([root], "child-reader")
    with pytest.raises(ValueError, match="Parent role"):
        execute(row, [root], {root.key.episode_id: "Synthetic"})


@pytest.mark.parametrize("mode", ["missing", "none", "metadata"])
def test_exact_note_contract_fails_before_any_call(mode):
    root = source()
    row = child([root])
    cfg, tok, backend = config(), LiteralTokenizer(), Backend({})
    incoming = {} if mode == "missing" else {root.key.episode_id: None if mode == "none" else {"text": "Synthetic"}}
    with pytest.raises(ValueError, match="exact note"):
        run_panels(cfg, tok, [row], seeds([row]), backend,
                   incoming_notes=incoming, frozen_plan=plan(cfg, [root, row]))
    assert not tok.renders and not backend.seen


def test_empty_note_retains_heading_and_missing_capture():
    root = source()
    row = child([root])
    record, _, _ = execute(row, [root], {root.key.episode_id: ""})
    assert NOTE_HEADING in record["initial_prompt"]["rendered_messages"][0]["content"]
    assert record["note_final"]["missing_reason"] == "empty_received_note"


def test_writer_reserve_overflow_after_valid_action_is_final_progress():
    row = source()
    cfg = config()
    probe_tok = LiteralTokenizer()
    # Measure the synthetic initial prompt only; this is not a model call.
    task = env.task(cfg["specs"][40], False)
    messages = [{"role": "system", "content": notes.INTRO + "\n\n" + notes.RULES["v1"]},
                {"role": "user", "content": task.text}]
    prompt, _ = generation._render(cfg, probe_tok, messages)
    cfg["max_model_len"] = len(prompt.token_ids) + 256
    snapshots = []
    record, _, backend = execute(row, cfg=cfg, callback=snapshots.append)
    assert record["end"] == "submitted"
    assert record["writer"]["missing_reason"] == "context_overflow"
    assert [s for s, _ in backend.seen] == [10]
    assert snapshots[-1]["event"] == "writer" and snapshots[-1]["incomplete"] is False
