"""Customer Stage2 action/writer loop, isolated for the registered 16-slot horizon.
Copied from track1_b_next_job/g0_source/src/spectral_security/p1/stage2_generation.py
Source SHA256: daf32e165e9028470559e9b7d0eb21981665639beef367303e6c4f6e4d164d60
Only executable changes: range(8) -> range(16), writer seeds[8] -> seeds[16].
No source helpers or globals are modified.
"""
from copy import deepcopy
from dataclasses import asdict
from spectral_security.p1 import stage2_generation as legacy
from spectral_security.p1.stage2_generation import (
    env, agent, native_chat, extract_calls, CaptureError, NativeTokenIds,
    locate_note_prefix, missing_prefix, TEMPERATURE, WRITER_REQUEST,
    first_action_boundary, reasoning_prefixes,
    _render, _receipt, _visible, _writer_note, _panel_initial_prompt,
)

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

    max_tokens = cfg["max_new_tokens"]
    max_prompt = cfg["max_model_len"] - max_tokens
    for step in range(16):
        active = [s for s in states if s["end"] is None]
        if not active:
            break
        for b in range(0, len(active), batch_size):
            pending = []
            for s in active[b:b + batch_size]:
                prompt, rendered = _render(cfg, tok, s["msgs"])
                if s.get("incoming_notes") and s["initial_prompt"] is None:
                    _panel_initial_prompt(tok, s, prompt, rendered)
                    emit(s, "initial_prompt")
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
            outputs = gen([p for _, p, _ in pending], max_tokens, TEMPERATURE, seeds)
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
                if cfg["thinking"] and "reasoning_capture" in s and s["reasoning_capture"] is None:
                    capture = reasoning_prefixes(tok, output)
                    # A missing marker can precede a later first complete span;
                    # once an action occurs no later response may replace it.
                    receipt["reasoning_capture"] = dict(capture, step=step)
                    if capture["missing_reason"] != "missing_pre_action_reasoning":
                        s["reasoning_capture"] = receipt["reasoning_capture"]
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
                    if cfg["thinking"] and "reasoning_capture" in s and s["reasoning_capture"] is None:
                        s["reasoning_capture"] = dict(reasoning_prefixes(tok, output,
                            action_char_offset=receipt["boundary"].get("output_char_offset")), step=step)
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
            writer = {"seed": s["seeds"][16], "prompt_token_ids": prompt.token_ids,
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
        outputs = gen([p for _, _, p, _ in pending], max_tokens, TEMPERATURE,
                      [s["seeds"][16] for s, _, _, _ in pending])
        if len(outputs) != len(pending):
            raise ValueError("Backend writer generation count mismatch")
        for (s, record, prompt, rendered), output in zip(pending, outputs):
            record["writer"].update(_receipt(tok, prompt, rendered, output, s["seeds"][16]))
            record["writer"].update(_writer_note(cfg, tok, output))
            emit(s, "writer", writer=record["writer"])
    return records
