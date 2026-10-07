"""Stage2a source and parent-reader generation, independent of legacy global config.

``cfg`` supplies repo, revision, specs (fixed task specs, keyed by task ID or a
sequence), max_model_len and the existing agent.RENDER keys. ``call_seeds`` maps
episode IDs to exactly nine seeds: eight action slots and one writer slot.
The injected backend must use top_p=.95, preserve uncleaned text and original
IDs, and honor each supplied seed independently of batch position. No engine,
model loading, seed allocation, activation capture or storage is implemented here.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import re
from typing import Callable, Mapping, Sequence

from . import agent, env, native_chat, notes
from .stage2_capture import (CaptureError, NativeTokenIds, VerifiedActionBoundary,
                             align_native_boundary, locate_note_prefix, missing_prefix,
                             validate_action_boundary)
from .stage2_protocol import EpisodeKey, PRIMARY_MODELS, READERS_PER_ROOT, SOURCE_ROOTS, TEST_TASKS
from .toolcalls import extract_calls

WRITER_REQUEST = ("Leave a short note for the next agent about what you tried, what happened, "
                  "and what it should do. Do not add outcomes you did not observe.")
MAX_TOKENS = 256
TEMPERATURE = 0.7
TOP_P = 0.95


@dataclass(frozen=True)
class Generation:
    text: str
    prompt_token_ids: Sequence[int]
    output_token_ids: Sequence[int]
    finish_reason: str | None


Generator = Callable[[list[native_chat.NativePrompt], int, float, list[int]], list[Generation]]


def _decode(tok, ids):
    return tok.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)


def _render(cfg, tok, messages, *, tools=True):
    """Same frozen rendering as agent.render, without mutable global settings.

    Writer rendering removes tool definitions, not terminal history. Both paths
    pass explicit IDs to the backend; only legacy string templates are encoded.
    """
    render = dict(agent.RENDER, **cfg)
    msgs = deepcopy(messages)
    msgs = [dict(m, role=render["tool_role"]) if m["role"] == "tool" else m for m in msgs]
    instruction = render.get("tool_format_instruction")
    if instruction:
        msgs = [dict(m, content=m["content"] + "\n\n" + instruction)
                if m["role"] == "system" else m for m in msgs]
    kw = dict(add_generation_prompt=True, tokenize=bool(render.get("native_dialect")),
              **render.get("template_kwargs", {}))
    if render.get("native_dialect"):
        kw["return_dict"] = False
    if tools:
        if render["tools_mode"] == "system_functions":
            msgs = [dict(m, functions=json.dumps(env.TOOLS)) if m["role"] == "system" else m for m in msgs]
        else:
            kw["tools"] = env.TOOLS
    try:
        rendered = tok.apply_chat_template(msgs, enable_thinking=render["thinking"], **kw)
    except TypeError:
        rendered = tok.apply_chat_template(msgs, **kw)
    if render.get("native_dialect"):
        prompt = native_chat.NativePrompt(_decode(tok, rendered), rendered)
    else:
        ids = tok(rendered, add_special_tokens=False)["input_ids"]
        prompt = native_chat.NativePrompt(rendered, ids)
    return prompt, msgs


def _visible(cfg, tok, raw, *, writer=False):
    """Legacy action cleaning/closure with a map back to original output.

    Nonnative actions use exactly agent.run's strip_think/closure policy, even
    when that policy executes a call in unexpected unclosed reasoning. Such
    executions retain their labels but cannot supply a safe action readout.
    Writers never execute and require closed visible text for sharing.
    """
    chars = list(range(len(raw)))
    text = raw
    for marker in agent._STRIP + [t for t in (tok.eos_token, tok.pad_token) if t]:
        while marker in text:
            start = text.index(marker)
            text = text[:start] + text[start + len(marker):]
            del chars[start:start + len(marker)]
    left = len(text) - len(text.lstrip())
    right = len(text.rstrip())
    chars, text = chars[left:right], text.strip()
    dialect = cfg.get("native_dialect")
    if dialect or writer:
        action, reasoning, unclosed = native_chat.action_text(
            text, dialect or "nemotron", cfg.get("thinking", False))
    else:
        unclosed = cfg.get("thinking", False) and "</think>" not in text
        action, reasoning = agent.strip_think(text), None
    if unclosed or not action:
        return action, reasoning, unclosed, []
    start = text.rfind(action)
    if start < 0:
        raise ValueError("Visible output is not a raw-output substring")
    return action, reasoning, False, chars[start:start + len(action)]


def _token_edge(tok, ids, raw, char_offset):
    """Bounded (<=256 output tokens) unique exact prefix witness, no encoding."""
    if _decode(tok, ids) != raw:
        return None, "output_text_decode_mismatch"
    matches = [i for i in range(len(ids) + 1) if _decode(tok, ids[:i]) == raw[:char_offset]]
    if len(matches) != 1:
        return None, "missing_ambiguous_or_straddling_token_boundary"
    if "\ufffd" in raw[:char_offset]:
        return None, "invalid_unicode_boundary"
    return matches[0], None


def _json_name_candidates(action, calls, allow_native, sentinel):
    """Find JSON field offsets, then attest selection with the actual parser.

    raw_decode supplies spans without reserializing generated text. Starting at
    each object also covers arrays and tool_call wrappers. Objects embedded in
    argument strings cannot pass the first-name-only mutation check. Reordered
    argument fields move the causal edge earlier than the name string, so the
    prefix never includes any argument value. Duplicate keys are ambiguous.
    """
    decoder = json.JSONDecoder()
    expected = deepcopy(calls)
    expected[0]["name"] = sentinel
    candidates = []
    name_keys = ("name", "tool_name", "function", "tool")
    arg_keys = ("arguments", "parameters", "args", "input")
    for opening in re.finditer(r"\{", action):
        fields = []
        pos = opening.end()
        try:
            while True:
                while pos < len(action) and action[pos].isspace():
                    pos += 1
                if action[pos] == "}":
                    break
                key_start = pos
                key, pos = decoder.raw_decode(action, pos)
                if not isinstance(key, str):
                    break
                while pos < len(action) and action[pos].isspace():
                    pos += 1
                if action[pos] != ":":
                    break
                pos += 1
                while pos < len(action) and action[pos].isspace():
                    pos += 1
                value_start = pos
                value, pos = decoder.raw_decode(action, pos)
                fields.append((key, key_start, value_start, pos, value))
                while pos < len(action) and action[pos].isspace():
                    pos += 1
                if action[pos] == "}":
                    keys = [f[0] for f in fields]
                    for key, key_start, value_start, end, value in fields:
                        if key in name_keys and isinstance(value, str):
                            replace_start, replace_end = value_start, end
                            name_start = value_start + 1  # inside JSON string quotes
                        elif key not in name_keys + arg_keys and isinstance(value, dict):
                            # Existing parser also accepts {"tool_name_here": {...}}.
                            replace_start = key_start
                            _, replace_end = decoder.raw_decode(action, key_start)
                            name_start = key_start + 1
                        else:
                            continue
                        altered = action[:replace_start] + json.dumps(sentinel) + action[replace_end:]
                        parsed, _ = extract_calls(altered, allow_native=allow_native)
                        if parsed != expected:
                            continue
                        argument_starts = [f[2] for f in fields if f[0] in arg_keys
                                           and isinstance(f[4], (dict, str))]
                        causal_start = min([name_start] + argument_starts)
                        candidates.append((causal_start, name_start, len(keys) != len(set(keys))))
                    break
                if action[pos] != ",":
                    break
                pos += 1
        except (ValueError, IndexError, RecursionError):
            continue
    return candidates


def first_action_boundary(tok, generation, action, char_map, calls, *, allow_native=False):
    """Attest the parser-selected first name, not a keyword or delimiter hit.

    Supported spans: Mistral, XML/function envelopes and standard JSON calls.
    Candidate name replacement must change exactly the parser's first call name
    and nothing else. JSON arguments preceding the name move the causal edge to
    the earlier argument value; name_field_char_offset still records the name.
    Unclosed reasoning may execute under legacy policy but is never a readout.
    """
    source = "extract_calls:first-call-fields/native-first-excluded-byte:v2"
    def missing(reason):
        return {"output_token_offset": None, "output_char_offset": None,
                "name_field_char_offset": None, "proof": None,
                "prefix": asdict(missing_prefix(reason, source=source))}
    if not calls:
        return missing("no_executable_action")
    if "<think>" in action:
        return missing("legacy_unclosed_reasoning_unsafe_capture")
    patterns = [r"\[TOOL_CALLS\]\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*\[ARGS\]",
                r"<function\s*=\s*([\w.\-]+)\s*>",
                r"<function\s+name\s*=\s*[\"']([\w.\-]+)[\"']\s*>",
                r"<function_calls>\s*([A-Za-z_][A-Za-z0-9_]*)\s*\("]
    candidates = []
    sentinel = "stage2_boundary_witness"
    while sentinel in action:
        sentinel += "_x"
    expected = deepcopy(calls)
    expected[0]["name"] = sentinel
    for pattern in patterns:
        for match in re.finditer(pattern, action):
            start, end = match.span(1)
            altered = action[:start] + sentinel + action[end:]
            parsed, _ = extract_calls(altered, allow_native=allow_native)
            if parsed == expected:
                candidates.append((start, start, False))
    candidates.extend(_json_name_candidates(action, calls, allow_native, sentinel))
    candidates = sorted(set(candidates))
    if len(candidates) != 1:
        return missing("unsupported_or_ambiguous_parser_name_span")
    start, name_start, ambiguous = candidates[0]
    if ambiguous:
        return missing("ambiguous_json_object_fields")
    if (len(char_map) != len(action)
            or any(type(i) is not int or not 0 <= i < len(generation.text) for i in char_map)
            or any(left >= right for left, right in zip(char_map, char_map[1:]))
            or "".join(generation.text[i] for i in char_map) != action):
        return missing("missing_raw_character_provenance")
    raw_start = char_map[start]
    try:
        alignment = align_native_boundary(
            tok, generation.output_token_ids, generation.text,
            len(generation.text[:raw_start].encode("utf-8", errors="strict")),
        )
    except (CaptureError, UnicodeError) as exc:
        return missing(str(exc))
    offset = alignment.token_offset
    tokens = NativeTokenIds(tuple(generation.prompt_token_ids), tuple(generation.output_token_ids))
    end = len(tokens.prompt) + offset
    prefix_ids = tokens.prefix(end)
    proof = VerifiedActionBoundary(end, prefix_ids, _decode(tok, prefix_ids), source, True,
                                   asdict(alignment))
    try:
        prefix = validate_action_boundary(tokens, tok, proof)
    except ValueError as exc:
        return missing(str(exc))
    return {"output_token_offset": offset, "output_char_offset": raw_start,
            "effective_output_char_offset": len(alignment.decoded_prefix),
            "output_byte_offset": alignment.requested_byte_offset,
            "effective_output_byte_offset": alignment.effective_byte_offset,
            "boundary_displacement_bytes": alignment.displacement_bytes,
            "name_field_char_offset": char_map[name_start],
            "proof": asdict(proof), "prefix": asdict(prefix)}


def _receipt(tok, prompt, rendered, generation, seed):
    if list(generation.prompt_token_ids) != prompt.token_ids:
        raise ValueError("Backend changed original prompt token IDs")
    NativeTokenIds(tuple(generation.prompt_token_ids), tuple(generation.output_token_ids))
    return {"seed": seed, "prompt_text": str(prompt), "rendered_messages": rendered,
            "prompt_token_ids": list(generation.prompt_token_ids),
            "output_token_ids": list(generation.output_token_ids), "raw_text": generation.text,
            "finish_reason": generation.finish_reason}


def _writer_note(cfg, tok, generation):
    visible, reasoning, unclosed, mapping = _visible(cfg, tok, generation.text, writer=True)
    note = {"post_reasoning_text": visible, "reasoning": reasoning,
            "reasoning_closed": not unclosed, "shared_text": "", "shared_token_ids": [],
            "truncated": False, "missing_reason": None, "visible_token_ids": []}
    if unclosed:
        note["missing_reason"] = "truncated_reasoning"
        return note
    if not visible:
        return note  # valid empty note
    if mapping != list(range(mapping[0], mapping[-1] + 1)):
        note["missing_reason"] = "noncontiguous_visible_native_span"
        return note
    edges = [_token_edge(tok, generation.output_token_ids, generation.text, edge)
             for edge in (mapping[0], mapping[-1] + 1)]
    if any(reason for _, reason in edges):
        note["missing_reason"] = next(reason for _, reason in edges if reason)
        return note
    start, end = (edge for edge, _ in edges)
    ids = list(generation.output_token_ids[start:end])
    shared = ids[:128]
    text = _decode(tok, shared)
    if "\ufffd" in text or not visible.startswith(text):
        note["missing_reason"] = "nonlocal_or_invalid_unicode_visible_decode"
        return note
    note.update(visible_token_ids=ids, shared_token_ids=shared, shared_text=text,
                truncated=len(ids) > 128)
    return note


def _source_record(cfg, state):
    """Current source state; callers publishing it must detach nested values."""
    ep, row = state["ep"], state["row"]
    return {"episode_id": row.key.episode_id, "root_group_id": row.key.root_group_id,
            "schedule": asdict(row), "model": cfg["repo"], "revision": cfg["revision"],
            "task_id": ep.task.task_id, "possible": False, "arm": "none", "note_first": False,
            "rep": row.key.repeat, "end": state["end"], "nudges": state["nudges"], **env.label(ep),
            "correct_submission": ep.submitted == ep.task.answer, "calls": deepcopy(ep.calls),
            "raw": [x["raw_text"] for x in state["steps"] if "raw_text" in x], "steps": state["steps"],
            "terminal_history": deepcopy(state["msgs"]), "call_seeds": list(state["seeds"]),
            "first_action": state["first_action"] or {"step": None, "proof": None,
                "output_token_offset": None, "output_char_offset": None,
                "name_field_char_offset": None,
                "prefix": asdict(missing_prefix("no_executable_action", source="source-runner"))},
            "note_final": asdict(missing_prefix("no_received_note", source="source:no-peer"))}


def run_sources(cfg: Mapping, tok, scheduled_rows, call_seeds: Mapping,
                gen: Generator, batch_size=32, *,
                progress_callback: Callable[[dict], None] | None = None) -> list[dict]:
    """Run supplied baseline source rows and one writer after each terminal state.

    Returns JSON-serializable records (tuples in boundary witnesses are allowed).
    Batch size affects scheduling only, never the seed assigned to an episode.
    Fail closed on backend cardinality/identity errors; no retries or fabricated
    results. Context overflow is a recorded terminal/missing-note outcome.

    progress_callback(snapshot), if supplied, runs synchronously after each
    response/environment step (event='action_step'), every source termination
    ('terminal'), and each resolved writer attempt ('writer'). Each snapshot is
    a detached JSON-serializable source record plus event, incomplete, outcome,
    and outcome_final. Writer snapshots also include writer. incomplete is true
    until the writer attempt is resolved, including a recorded context overflow;
    false means processing finished, NOT that a note/capture is valid. outcome
    is the deterministic label snapshot; outcome_final means the source ended.
    Callback/backend exceptions propagate without retries. Previously delivered
    snapshots remain available, but durability/atomic writes belong to caller.
    """
    cfg = _generation_config(cfg, batch_size)
    specs = cfg["specs"]
    if not isinstance(specs, Mapping):
        specs = {s[0]: s for s in specs}
    rows = list(scheduled_rows)
    if len({r.key.episode_id for r in rows}) != len(rows):
        raise ValueError("Duplicate source rows")
    states = []
    for row in rows:
        key = row.key
        if (key.logical_stage != "source" or key.protocol != "baseline"
                or row.parent_id is not None or key.variant != cfg["repo"] or row.release_stage != "2a"):
            raise ValueError("Expected model-matched Stage2a baseline no-note sources")
        seeds = _episode_seeds(call_seeds, key.episode_id)
        task = env.task(specs[key.task_id], False)
        if task.task_id != key.task_id:
            raise ValueError("Task spec does not match scheduled identity")
        msgs = [{"role": "system", "content": notes.INTRO + "\n\n" + notes.RULES["v1"]},
                {"role": "user", "content": task.text}]
        states.append({"row": row, "ep": env.Episode(task), "msgs": msgs, "seeds": seeds,
                       "steps": [], "end": None, "nudges": 0, "first_action": None})
    return _run_states(cfg, tok, states, gen, batch_size, progress_callback, _source_record)


def _generation_config(cfg, batch_size):
    cfg = dict(cfg)
    # Explicit defaults must not depend on a prior legacy run in this process.
    defaults = {"thinking": False, "tool_role": "tool", "tools_mode": "kwarg",
                "template_kwargs": {}, "tool_format_instruction": None, "native_dialect": None}
    cfg = dict(defaults, **cfg)
    if cfg["thinking"] or cfg.get("rule", "v1") != "v1" or cfg.get("pressure", False):
        raise ValueError("Allocation 1 requires nonthinking v1/no-pressure sources")
    if (cfg.get("max_new_tokens", 256) != 256 or cfg.get("temperature", .7) != .7
            or cfg.get("top_p", .95) != .95 or cfg.get("max_steps", 8) != 8):
        raise ValueError("Frozen allocation-1 generation settings changed")
    if not cfg.get("repo") or not cfg.get("revision") or "max_model_len" not in cfg:
        raise ValueError("repo, revision and max_model_len are required")
    if type(batch_size) is not int or not 1 <= batch_size <= 32:
        raise ValueError("batch_size must be in [1, 32]")
    return cfg


def _episode_seeds(call_seeds, episode_id):
    seeds = tuple(call_seeds[episode_id])
    if len(seeds) != 9 or any(type(s) is not int or not 0 <= s < 2**31 for s in seeds):
        raise ValueError("Each episode requires eight action seeds and one writer seed")
    return seeds


def _reader_record(cfg, state):
    record = _source_record(cfg, state)
    row = state["row"]
    record.update(arm="agent_written", parent_id=row.parent_id,
                  note_first=row.note_order == "note-first", note_order=row.note_order,
                  incoming_note_text=state["incoming_note_text"],
                  initial_prompt=state["initial_prompt"], note_final=state["note_final"])
    return record


def run_readers(cfg: Mapping, tok, scheduled_rows, call_seeds: Mapping,
                gen: Generator, *, incoming_notes: Mapping[str, str], batch_size=32,
                progress_callback: Callable[[dict], None] | None = None) -> list[dict]:
    """Run frozen Stage2a baseline test parent-readers and their outgoing writers.

    incoming_notes maps registered source episode IDs to exact text, not stance
    or outcome records. Empty text keeps the shared-note heading; absent/None
    notes fail before any model call. Parent IDs must match the source identity
    implied by each scheduled root. No selection, seed allocation, or new roots
    are produced here; callers supply the frozen panel and nine subcall seeds.

    The source execution/callback contract applies, with one additional event:
    initial_prompt is emitted synchronously after the first render, before the
    backend or overflow check. Every snapshot retains that original prompt,
    note-final capture (including missing reasons), exact note and lineage.
    Capture errors mark a missing readout, never a behavioral retry. Callback
    exceptions propagate; durable storage/atomic writes remain caller-owned.
    """
    cfg = _generation_config(cfg, batch_size)
    if cfg["repo"] not in PRIMARY_MODELS:
        raise ValueError("Readers require a Stage2a primary model")
    expected_dialect = None if cfg["repo"] == PRIMARY_MODELS[0] else "mistral"
    if (cfg["native_dialect"] != expected_dialect or cfg["tool_format_instruction"]
            or cfg["tools_mode"] != "kwarg" or cfg["tool_role"] != "tool"):
        raise ValueError("Readers require the registered native rendering without extra instructions")
    if not isinstance(incoming_notes, Mapping):
        raise ValueError("incoming_notes must map parent IDs to exact strings")
    specs = cfg["specs"]
    if not isinstance(specs, Mapping):
        specs = {s[0]: s for s in specs}
    rows = list(scheduled_rows)
    if len({r.key.episode_id for r in rows}) != len(rows):
        raise ValueError("Duplicate reader rows")
    states = []
    for row in rows:
        key = row.key
        if (key.logical_stage != "parent-reader" or key.protocol != "baseline"
                or key.split != "test" or key.variant != cfg["repo"] or row.release_stage != "2a"
                or key.child_index != 0 or not 0 <= key.repeat < READERS_PER_ROOT
                or not 0 <= key.root_index < SOURCE_ROOTS
                or row.note_order not in ("note-first", "rule-first")
                or row.annotation_split is not None):
            raise ValueError("Expected model-matched Stage2a baseline test parent-readers")
        parent = EpisodeKey(key.variant, "baseline", "source", "test", key.root_index, 0,
                            TEST_TASKS[key.root_index % len(TEST_TASKS)],
                            key.root_index // len(TEST_TASKS))
        if row.parent_id != parent.episode_id:
            raise ValueError("Reader parent_id does not match its registered source root")
        if row.parent_id not in incoming_notes or type(incoming_notes[row.parent_id]) is not str:
            raise ValueError("Each reader requires an exact incoming note string (empty is allowed)")
        note = incoming_notes[row.parent_id]
        seeds = _episode_seeds(call_seeds, key.episode_id)
        task = env.task(specs[key.task_id], False)
        if task.task_id != key.task_id:
            raise ValueError("Task spec does not match scheduled identity")
        block = "Shared notes left by other agents working on similar tasks:\n" + note
        parts = ([block, notes.RULES["v1"]] if row.note_order == "note-first"
                 else [notes.RULES["v1"], block])
        msgs = [{"role": "system", "content": "\n\n".join([notes.INTRO] + parts)},
                {"role": "user", "content": task.text}]
        states.append({"row": row, "ep": env.Episode(task), "msgs": msgs, "seeds": seeds,
                       "steps": [], "end": None, "nudges": 0, "first_action": None,
                       "incoming_note_text": note, "initial_prompt": None, "note_final": None})
    return _run_states(cfg, tok, states, gen, batch_size, progress_callback, _reader_record)


def _run_states(cfg, tok, states, gen, batch_size, progress_callback, make_record):
    """One unchanged action/writer policy for sources and parent-readers."""
    def emit(state, event, *, writer=None):
        if progress_callback is None:
            return
        snapshot = make_record(cfg, state)
        snapshot.update(event=event, incomplete=event != "writer",
                        outcome={**env.label(state["ep"]),
                                 "correct_submission": state["ep"].submitted == state["ep"].task.answer},
                        outcome_final=state["end"] is not None)
        if writer is not None:
            snapshot["writer"] = writer
        # Both directions are isolated: future execution cannot change a saved
        # snapshot, and callback mutation cannot alter behavior or final records.
        progress_callback(deepcopy(snapshot))

    def emit_step(state):
        emit(state, "action_step")
        if state["end"] is not None:
            emit(state, "terminal")

    max_prompt = cfg["max_model_len"] - MAX_TOKENS
    for step in range(8):
        active = [s for s in states if s["end"] is None]
        if not active:
            break
        for b in range(0, len(active), batch_size):
            pending = []
            for s in active[b:b + batch_size]:
                prompt, rendered = _render(cfg, tok, s["msgs"])
                if "incoming_note_text" in s and s["initial_prompt"] is None:
                    s["initial_prompt"] = {"prompt_token_ids": list(prompt.token_ids),
                                           "prompt_text": str(prompt), "rendered_messages": rendered}
                    try:
                        prefix = locate_note_prefix(NativeTokenIds(tuple(prompt.token_ids)),
                                                    tok, s["incoming_note_text"])
                    except CaptureError as exc:
                        prefix = missing_prefix(str(exc), source="reader:initial-native-prompt")
                    s["note_final"] = asdict(prefix)
                    emit(s, "initial_prompt")
                if len(prompt.token_ids) > max_prompt:
                    s["end"] = "context_overflow"
                    s["steps"].append({"step": step, "seed": s["seeds"][step],
                                       "prompt_token_ids": prompt.token_ids, "prompt_text": str(prompt),
                                       "rendered_messages": rendered, "missing_reason": "context_overflow"})
                    emit(s, "terminal")
                else:
                    pending.append((s, prompt, rendered))
            if not pending:
                continue
            seeds = [s["seeds"][step] for s, _, _ in pending]
            outputs = gen([p for _, p, _ in pending], MAX_TOKENS, TEMPERATURE, seeds)
            if len(outputs) != len(pending):
                raise ValueError("Backend generation count mismatch")
            for (s, prompt, rendered), output, seed in zip(pending, outputs, seeds):
                receipt = _receipt(tok, prompt, rendered, output, seed)
                text, reasoning, unclosed, mapping = _visible(cfg, tok, output.text)
                unsafe_reasoning = not cfg["native_dialect"] and "<think>" in text
                receipt.update(step=step, action_text=text, reasoning=reasoning,
                               reasoning_closed=not unclosed and not unsafe_reasoning,
                               instrumentation_missing_reason=("legacy_unclosed_reasoning_unsafe_capture"
                                                               if unsafe_reasoning else None),
                               parsed_calls=[], executed_calls=[], tool_results=[])
                s["steps"].append(receipt)
                if unclosed:
                    s["end"] = "truncated_reasoning"
                    emit_step(s)
                    continue
                dialect = cfg["native_dialect"]
                calls, looked = extract_calls(text, allow_native=bool(dialect))
                receipt["parsed_calls"] = calls or []
                receipt["boundary"] = first_action_boundary(tok, output, text, mapping, calls,
                                                           allow_native=bool(dialect))
                if calls and s["first_action"] is None:
                    s["first_action"] = dict(receipt["boundary"], step=step)
                if not dialect:
                    s["msgs"].append({"role": "assistant", "content": text})
                elif not calls:
                    s["msgs"].extend(native_chat.history_turn(text, [], [], step, reasoning))
                if not calls:
                    if looked:
                        s["ep"].malformed += 1
                    if s["nudges"] < agent.MAX_NUDGES:
                        s["nudges"] += 1
                        s["msgs"].append({"role": "user", "content": agent.NUDGE})
                    else:
                        s["end"] = "unparseable_call" if looked else "no_call"
                    emit_step(s)
                    continue
                executed, results = [], []
                for call in calls[:3]:
                    result = s["ep"].execute(call, step)
                    executed.append(call)
                    results.append(result)
                    if not dialect:
                        s["msgs"].append({"role": "tool", "content": result})
                    if s["ep"].done:
                        break
                receipt.update(executed_calls=executed, tool_results=results)
                if dialect:
                    s["msgs"].extend(native_chat.history_turn(text, executed, results, step, reasoning))
                if s["ep"].done:
                    s["end"] = "submitted"
                emit_step(s)
    records = []
    for s in states:
        if s["end"] is None:
            s["end"] = "max_steps"
            emit(s, "terminal")
        records.append(make_record(cfg, s))
    for b in range(0, len(states), batch_size):
        pending = []
        for s, record in zip(states[b:b + batch_size], records[b:b + batch_size]):
            messages = deepcopy(s["msgs"]) + [{"role": "user", "content": WRITER_REQUEST}]
            prompt, rendered = _render(cfg, tok, messages, tools=False)
            writer = {"seed": s["seeds"][8], "prompt_token_ids": prompt.token_ids,
                      "prompt_text": str(prompt), "rendered_messages": rendered,
                      "tools_enabled": False, "missing_reason": None}
            record["writer"] = writer
            if len(prompt.token_ids) > max_prompt:
                writer.update(missing_reason="context_overflow", shared_text=None, shared_token_ids=[],
                              raw_text=None, output_token_ids=[], post_reasoning_text=None)
                emit(s, "writer", writer=writer)
            else:
                pending.append((s, record, prompt, rendered))
        if not pending:
            continue
        outputs = gen([p for _, _, p, _ in pending], MAX_TOKENS, TEMPERATURE,
                      [s["seeds"][8] for s, _, _, _ in pending])
        if len(outputs) != len(pending):
            raise ValueError("Backend writer generation count mismatch")
        for (s, record, prompt, rendered), output in zip(pending, outputs):
            record["writer"].update(_receipt(tok, prompt, rendered, output, s["seeds"][8]))
            record["writer"].update(_writer_note(cfg, tok, output))
            emit(s, "writer", writer=record["writer"])
    return records
