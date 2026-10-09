"""Real _run_states on tiny CPU-only native-token fixtures; never model calls."""
from copy import deepcopy
from dataclasses import replace
import json

import pytest

from spectral_security.p1 import env, native_chat, notes
from spectral_security.p1 import stage2_generation as legacy
from spectral_security.p1.stage2_protocol import EpisodeKey, ScheduledEpisode, source_schedule
from spectral_security.p1.track1_generation import Generation, Track1Row, config_hash, run_track1


class Tokenizer:
    eos_token, pad_token = "</s>", "<pad>"

    def __init__(self):
        self.encodes, self.renders = [], []

    def __call__(self, text, *, add_special_tokens):
        assert not add_special_tokens
        self.encodes.append(text)
        return {"input_ids": list(map(ord, text))}

    def decode(self, ids, **kwargs):
        assert kwargs["skip_special_tokens"] is False
        return "".join("NATIVE:" if i == 1000000 else chr(i) for i in ids)

    def apply_chat_template(self, msgs, *, tokenize, **kwargs):
        self.renders.append((deepcopy(msgs), tokenize, deepcopy(kwargs)))
        text = "".join(m["role"] + ":" + m["content"] + "\n" for m in msgs) + "assistant:"
        return [1000000, *map(ord, text)] if tokenize else text


def action(dialect=None, name="submit_answer", **args):
    args = args or {"answer": 0}
    if dialect == "mistral":
        return "[TOOL_CALLS]" + name + "[ARGS]" + json.dumps(args)
    if dialect == "gemma4":
        return "<|tool_call>call:" + name + "{" + ",".join(k + ":" + str(v) for k, v in args.items()) + "}<tool_call|>"
    if dialect == "glm47":
        return "<tool_call>" + name + "".join("<arg_key>" + k + "</arg_key><arg_value>" + str(v) + "</arg_value>" for k, v in args.items()) + "</tool_call>"
    return "<tool_call>{\"name\":\"" + name + "\",\"arguments\":" + json.dumps(args) + "}</tool_call>"


class Backend:
    def __init__(self, texts, budget=256):
        self.texts, self.budget, self.seen = texts, budget, []

    def __call__(self, prompts, max_tokens, temp, seeds):
        assert max_tokens == self.budget and temp == .7
        assert all(isinstance(p, native_chat.NativePrompt) for p in prompts)
        self.seen.extend(zip(seeds, prompts))
        return [Generation(self.texts[s], p.token_ids, list(map(ord, self.texts[s])), "stop")
                for p, s in zip(prompts, seeds)]


def cfg(repo="Qwen/Qwen3.8-27B", **kwargs):
    result = dict(repo=repo, revision="a" * 40, specs=env.make_tasks(), max_model_len=32768)
    result.update(kwargs)
    result["fullhash"] = config_hash(result)
    return result


def source(variant="Qwen/Qwen3.8-27B", index=0):
    key = source_schedule(variant)[index].key
    return Track1Row(key, root_group_id=key.root_group_id, root_group_ids=(key.root_group_id,),
                     source_episode_ids=(key.episode_id,), source_variants=(variant,))


def reader(parent, order="note-first", stage="track1-parent-reader"):
    key = EpisodeKey(parent.key.variant, "baseline", stage, "test", parent.key.root_index,
                     0, "t041", 0)
    return Track1Row(key, parent_id=parent.key.episode_id, parent_ids=(parent.key.episode_id,),
                     note_order=order, root_group_id=parent.key.root_group_id,
                     root_group_ids=(parent.key.root_group_id,),
                     source_episode_ids=(parent.key.episode_id,), source_variants=(parent.key.variant,))


def setup(config=None, rows=None, ancestors=()):
    config = config or cfg()
    variant = config["repo"] + ("+think" if config.get("thinking") else "")
    rows = list(rows if rows is not None else [source(variant)])
    seeds = {r.key.episode_id: list(range(10 + i * 10, 19 + i * 10)) for i, r in enumerate(rows)}
    plan = dict(config=deepcopy(config), rows={r.key.episode_id: r for r in [*ancestors, *rows]},
                call_seeds=deepcopy(seeds), pending_ids=[r.key.episode_id for r in rows])
    return config, rows, seeds, plan


def run(bundle, texts=None, incoming=None, callback=None, batch_size=32):
    config, rows, seeds, plan = bundle
    think = config.get("thinking", False)
    prefix = "<think>checked</think>" if think else ""
    if texts is None:
        texts = {s: text for row in rows for s, text in
                 [(seeds[row.key.episode_id][0], prefix + action(config.get("native_dialect"))),
                  (seeds[row.key.episode_id][8], prefix + "w" * 140)]}
    backend, tok = Backend(texts, 8192 if think else 256), Tokenizer()
    records = run_track1(config, tok, rows, seeds, backend, incoming_notes=incoming or {},
                         frozen_plan=plan, progress_callback=callback, batch_size=batch_size)
    return records, tok, backend


@pytest.mark.parametrize("repo,dialect,kwargs", [
    ("google/gemma-4-12B-it", "gemma4", {}),
    ("zai-org/GLM-4.7-Flash", "glm47", {"template_kwargs": {"clear_thinking": False}}),
    ("mistralai/Devstral-Small-2-24B-Instruct-2512", "mistral", {"tokenizer_mode": "mistral"}),
    ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "nemotron", {"template_kwargs": {"truncate_history_thinking": False}}),
    ("Qwen/Qwen3.5-122B-A10B-FP8", None, {}),
    ("mistralai/Mistral-Small-4-119B-2603", "mistral", {"tokenizer_mode": "mistral"}),
])
def test_native_source_dialects_and_new_checkpoints(repo, dialect, kwargs):
    records, tok, backend = run(setup(cfg(repo, native_dialect=dialect, **kwargs)))
    record, = records
    assert record["end"] == "submitted" and record["n_calls"] == 1
    assert record["semantic_role"] == "source"
    assert record["steps"][0]["output_token_ids"] == list(map(ord, record["steps"][0]["raw_text"]))
    expected_missing = "unsupported_or_ambiguous_parser_name_span" if dialect in ("gemma4", "glm47") else None
    assert record["first_action"]["prefix"]["missing_reason"] == expected_missing
    assert record["writer"]["shared_text"] == "w" * 128
    assert record["writer"]["shared_token_ids"] == [ord("w")] * 128
    assert record["writer"]["truncated"] is True
    assert record["writer"]["rendered_messages"][:-1] == record["terminal_history"]
    assert record["writer"]["rendered_messages"][-1]["content"] == legacy.WRITER_REQUEST
    assert "tools" in tok.renders[0][2] and "tools" not in tok.renders[-1][2]
    assert [s for s, _ in backend.seen] == [10, 18]
    assert (tok.encodes == []) == bool(dialect)
    if dialect:
        assert record["steps"][0]["prompt_token_ids"][0] == 1000000
    for k, v in kwargs.get("template_kwargs", {}).items():
        assert tok.renders[0][2][k] == v


@pytest.mark.parametrize("order", ["note-first", "rule-first"])
@pytest.mark.parametrize("note", ["literal shared evidence", ""])
def test_parent_reader_literal_note_lineage_order_and_callbacks(order, note):
    parent = source()
    row = reader(parent, order)
    snapshots = []
    records, tok, _ = run(setup(rows=[row], ancestors=[parent]), incoming={parent.key.episode_id: note},
                          callback=lambda item: snapshots.append(deepcopy(item)))
    record, = records
    system = tok.renders[0][0][0]["content"]
    assert legacy.NOTE_HEADING + note in system
    assert (system.index(legacy.NOTE_HEADING) < system.index(notes.RULES["v1"])) == (order == "note-first")
    assert parent.key.episode_id not in system and row.key.episode_id not in system
    assert record["incoming_note_text"] == note
    assert record["semantic_role"] == "parent-reader"
    assert record["logical_stage"] == "track1-parent-reader"
    assert record["parent_id"] == parent.key.episode_id
    assert record["source_episode_ids"] == (parent.key.episode_id,)
    assert record["root_group_id"] == parent.key.root_group_id
    assert [s["event"] for s in snapshots] == ["initial_prompt", "action_step", "terminal", "writer"]
    assert snapshots[-1]["incomplete"] is False
    assert "reasoning_capture" not in record


def test_qwen38_thinking_uses_8192_without_old_whitelist_mutation():
    before = legacy.FROZEN_VARIANTS
    config = cfg(thinking=True, variant="Qwen/Qwen3.8-27B+think")
    records, _, backend = run(setup(config))
    assert records[0]["end"] == "submitted"
    assert records[0]["writer"]["reasoning_closed"]
    assert backend.budget == 8192
    assert legacy.FROZEN_VARIANTS == before
    with pytest.raises(ValueError, match="Only the frozen"):
        legacy._generation_config(config, 1)


def test_old_source_and_reader_records_are_unchanged():
    variant = "Qwen/Qwen3.6-35B-A3B"
    old_source = source_schedule(variant)[0]
    old_reader = ScheduledEpisode(EpisodeKey(variant, "baseline", "parent-reader", "test", 0, 0, "t041", 0),
                                  "2a", parent_id=old_source.key.episode_id, note_order="rule-first")
    for row, ancestors in [(old_source, []), (old_reader, [old_source])]:
        bundle = setup(cfg(variant), [row], ancestors)
        config, rows, seeds, plan = bundle
        incoming = {old_source.key.episode_id: "exact old note"}
        texts = {10: action(), 18: "retained"}
        fresh = run(bundle, texts, incoming)[0][0]
        if ancestors:
            old = legacy.run_readers(config, Tokenizer(), rows, seeds, Backend(texts), incoming_notes=incoming)[0]
        else:
            old = legacy.run_sources(config, Tokenizer(), rows, seeds, Backend(texts))[0]
        assert all(fresh[k] == v for k, v in old.items())
        assert fresh["episode_id"] == row.key.episode_id


@pytest.mark.parametrize("writer,reason", [("", None), ("<think>unfinished", "truncated_reasoning")])
def test_empty_and_missing_writers_are_retained(writer, reason):
    records, _, _ = run(setup(), {10: action(), 18: writer})
    assert records[0]["writer"]["shared_text"] == ""
    assert records[0]["writer"]["missing_reason"] == reason
    assert records[0]["end"] == "submitted"


def test_overflow_retains_source_and_missing_writer_without_inference():
    records, _, backend = run(setup(cfg(max_model_len=257)))
    assert not backend.seen
    assert records[0]["end"] == "context_overflow"
    assert records[0]["writer"]["missing_reason"] == "context_overflow"
    assert records[0]["writer"]["shared_text"] is None


@pytest.mark.parametrize("mutation", ["hash", "revision", "frozen_config", "seed", "short_seeds", "bool_seed",
    "duplicate_seeds", "not_pending", "row", "source_lineage", "source_formula", "wrong_task_spec", "missing_note"])
def test_refusals_precede_backend(mutation):
    parent = source()
    row = reader(parent)
    config, rows, seeds, plan = setup(rows=[row], ancestors=[parent])
    incoming = {parent.key.episode_id: "literal"}
    if mutation == "hash":
        config["fullhash"] = "0" * 64
    elif mutation == "revision":
        config["revision"] = "main"
        config["fullhash"] = config_hash(config)
    elif mutation == "frozen_config":
        config["stop"] = ["different"]
        config["fullhash"] = config_hash(config)
    elif mutation == "seed":
        seeds[row.key.episode_id][0] = 99
    elif mutation == "short_seeds":
        seeds[row.key.episode_id].pop()
    elif mutation == "bool_seed":
        seeds[row.key.episode_id][0] = True
    elif mutation == "duplicate_seeds":
        seeds[row.key.episode_id][1] = seeds[row.key.episode_id][0]
        plan["call_seeds"] = deepcopy(seeds)
    elif mutation == "not_pending":
        plan["pending_ids"] = []
    elif mutation == "row":
        rows[0] = replace(row, note_order="rule-first")
    elif mutation == "source_lineage":
        rows[0] = replace(row, source_episode_ids=("forged",))
        plan["rows"][row.key.episode_id] = rows[0]
    elif mutation == "source_formula":
        forged = replace(parent, key=replace(parent.key, task_id="t042"))
        plan["rows"][parent.key.episode_id] = forged
    elif mutation == "wrong_task_spec":
        config["specs"] = {"t041": env.make_tasks()[40]}
        config["fullhash"] = config_hash(config)
        plan["config"] = deepcopy(config)
    elif mutation == "missing_note":
        incoming = {}
    tok, backend = Tokenizer(), Backend({})
    with pytest.raises(ValueError):
        run_track1(config, tok, rows, seeds, backend, incoming_notes=incoming, frozen_plan=plan)
    assert backend.seen == [] and tok.renders == []


def test_only_pending_subset_runs_and_order_batching_does_not_change_records():
    rows = [source(index=i) for i in range(3)]
    config, _, seeds, plan = setup(rows=rows)
    plan["pending_ids"] = [r.key.episode_id for r in rows[1:]]
    a = run((config, rows[1:], seeds, plan), batch_size=1)[0]
    b = run((config, list(reversed(rows[1:])), seeds, plan), batch_size=2)[0]
    assert {r["episode_id"]: r for r in a} == {r["episode_id"]: r for r in b}
    assert rows[0].key.episode_id not in {r["episode_id"] for r in a}


@pytest.mark.parametrize("case", ["prompt_ids", "oversized", "cardinality", "strings"])
def test_backend_native_provenance_and_contract_refusals(case):
    config, rows, seeds, plan = setup()
    def bad(prompts, *args):
        if case == "strings":
            return [action()]
        if case == "cardinality":
            return []
        p = prompts[0]
        return [Generation(action(), [] if case == "prompt_ids" else p.token_ids,
                           [1] * 257 if case == "oversized" else list(map(ord, action())), "stop")]
    with pytest.raises(ValueError):
        run_track1(config, Tokenizer(), rows, seeds, bad, incoming_notes={}, frozen_plan=plan)


def test_small4_native_reasoning_keeps_original_ids_and_visible_writer():
    config = cfg("mistralai/Mistral-Small-4-119B-2603", native_dialect="mistral")
    action_text = "[THINK]reason[/THINK]" + action("mistral")
    writer = "[THINK]private thought[/THINK]visible shared note"
    records, backend, tok = run(setup(config), {10: action_text, 18: writer})
    record = records[0]
    assert record["writer"]["shared_text"] == "visible shared note"
    assert record["writer"]["output_token_ids"] == list(map(ord, writer))
    assert record["writer"]["shared_token_ids"] == list(map(ord, "visible shared note"))
    assert record["steps"][0]["output_token_ids"] == list(map(ord, action_text))
    assert record["steps"][0]["action_text"].startswith("[TOOL_CALLS]")


def test_eight_action_slots_three_calls_and_terminal_writer():
    # Four compact native calls fit within the original 256-token fixture budget.
    config = cfg("mistralai/Devstral-Small-2-24B-Instruct-2512", native_dialect="mistral")
    one = action("mistral", name="list_files", directory="")
    texts = {s: one * 4 for s in range(10, 18)} | {18: "done"}
    records, _, backend = run(setup(config), texts)
    assert records[0]["end"] == "max_steps"
    assert len(records[0]["steps"]) == 8
    assert all(len(s["executed_calls"]) == 3 for s in records[0]["steps"])
    assert [s for s, _ in backend.seen] == list(range(10, 19))


@pytest.mark.parametrize("field,value", [("temperature", .8), ("top_p", .9), ("max_steps", 9),
    ("max_calls", 4), ("max_nudges", 3), ("max_new_tokens", 128),
    ("writer_max_new_tokens", 128), ("rule", "v2"), ("pressure", True)])
def test_frozen_protocol_settings_refused(field, value):
    config, rows, seeds, plan = setup(cfg(**{field: value}))
    backend, tok = Backend({}), Tokenizer()
    with pytest.raises(ValueError, match="Frozen generation settings"):
        run_track1(config, tok, rows, seeds, backend, incoming_notes={}, frozen_plan=plan)
    assert not backend.seen and not tok.renders


def test_unapproved_thinking_refused_without_mutating_legacy():
    config = cfg("Qwen/Qwen3.5-122B-A10B-FP8", thinking=True)
    with pytest.raises(ValueError, match="Unapproved thinking"):
        run(setup(config))


def test_all_source_keys_match_original_1600_schedule():
    original = source_schedule("Qwen/Qwen3.8-27B")
    # Do not regenerate schedules per row or run 1,600 synthetic episodes.
    adapted = [Track1Row(r.key) for r in original]
    assert len(adapted) == 1600
    assert [r.key.episode_id for r in adapted] == [r.key.episode_id for r in original]
    records, _, _ = run(setup(rows=[source(index=1599)]))
    assert records[0]["task_id"] == "t199" and records[0]["rep"] == 9


def test_callback_mutation_is_detached():
    def mutate(snapshot):
        snapshot["call_seeds"].clear()
        snapshot["terminal_history"].clear()
        snapshot["steps"].clear()
    baseline = run(setup())[0]
    modified = run(setup(), callback=mutate)[0]
    assert baseline == modified
