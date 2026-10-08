"""Bounded M-C schedule and the existing native action/writer state machine.

No model loading, fitting, outcome selection, persistence, or seed rehashing.
The caller authenticates inputs and durably saves synchronous detached receipts.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, is_dataclass, replace
import importlib
import json
from typing import Mapping

from spectral_security.p1.stage2_protocol import EpisodeKey, TEST_TASKS, allocate_seeds, _rank
from spectral_security.p1.stage2_mechanism import (
    FIXED_BLOCKS, RANDOM_SEEDS, MechanismError, canonical_sha, conditions,
)

ROOT_NAMESPACE = "mc-test-root-v1"
TASK_NAMESPACE = "mc-test-task-rotation-v1"
CONDITION_NAMES = ("zero", "plus_r", "minus_r", "plus_half", "minus_half",
                   "random_1_plus", "random_1_minus", "random_2_plus", "random_2_minus",
                   "random_3_plus", "random_3_minus")
FIRST_SYSTEM = "<|im_start|>system\n"
SYSTEM_END = "<|im_end|>"


def _runtime():
    # Parent adopts the companion module here; scratch tests install this alias.
    return importlib.import_module("spectral_security.p1.stage2b_mechanism_runtime")


def _plain(value):
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _emit(callback, record):
    callback(deepcopy(_plain(record)))


@dataclass(frozen=True)
class CausalRow:
    key: EpisodeKey
    paired_base_id: str
    possible: bool
    condition: str
    parent_id: str
    root_group_id: str
    source_variants: tuple[str, ...]
    note_order: str
    missing_reason: str | None = None
    release_stage: str = "2b"

    @property
    def parent_ids(self):
        return (self.parent_id,)

    @property
    def source_episode_ids(self):
        return self.parent_ids

    @property
    def root_group_ids(self):
        return (self.root_group_id,)


@dataclass(frozen=True)
class CausalSchedule:
    config: Mapping
    calibration: object
    sources: tuple
    exact_notes: Mapping
    rows: tuple[CausalRow, ...]
    base_keys: tuple[EpisodeKey, ...]
    episode_seeds: Mapping
    call_seeds: Mapping
    provenance: Mapping
    sha256: str

    def manifest(self):
        return {"kind": "stage2b-mc-schedule", "version": 1,
                "config": _plain(self.config), "calibration": _plain(self.calibration),
                "sources": _plain(self.sources), "exact_notes": dict(self.exact_notes),
                "rows": _plain(self.rows), "base_keys": _plain(self.base_keys),
                "episode_seeds": dict(self.episode_seeds), "call_seeds": _plain(self.call_seeds),
                "provenance": _plain(self.provenance)}

    def verify(self):
        if canonical_sha(self.manifest()) != self.sha256:
            raise MechanismError("Frozen causal schedule mutated")


def _reserve(historical_seeds, prior_seed_plans):
    if set(historical_seeds) != {"G0", "G0c"}:
        raise MechanismError("Both G0 and G0c exclusion sets are required")
    history = {k: sorted(set(v)) for k, v in historical_seeds.items()}
    used = {s for values in history.values() for s in values}
    if any(type(s) is not int or not 0 <= s < 2**31 for s in used):
        raise MechanismError("Historical seeds must be low31 integers")
    prior = {}
    for plan in prior_seed_plans:
        episodes = plan.get("all_development_source_seeds", plan.get("episode_seeds"))
        calls = plan.get("call_seeds")
        if not isinstance(episodes, Mapping) or not isinstance(calls, Mapping) or episodes.keys() != calls.keys():
            raise MechanismError("Prior plan needs matching complete episode/call seed inventories")
        for eid in sorted(episodes):
            values = (episodes[eid], *calls[eid])
            if len(values) != 10 or any(type(s) is not int or not 0 <= s < 2**31 for s in values):
                raise MechanismError("Prior inventory requires one episode and nine low31 subcall seeds")
            if eid in prior:
                if prior[eid] != values:
                    raise MechanismError("Conflicting prior reservation")
                continue
            if len(set(values)) != 10 or used.intersection(values):
                raise MechanismError("Prior seed collision with historical/other inventory")
            prior[eid] = values
            used.update(values)
    return used, history, prior


def freeze_causal(*, config, selected_sources, exact_notes, calibration,
                  original_primary_parent_plan, historical_seeds, prior_seed_plans,
                  authentication_provenance: str, receipt_callback) -> CausalSchedule:
    """Freeze the first 32 already-selected roots; do not select another panel.

    selected_sources are existing NoteIdentity metadata, with no hack outcomes.
    For the primary Qwen model their IDs must exactly match the ORIGINAL saved
    parent selection, before the M-C hash truncation. The caller authenticates the
    other model's selected metadata and attests completeness of all prior plans.
    The original primary plan's seeds are reserved automatically, too.
    """
    from spectral_security.p1.stage2_generation import _generation_config
    from spectral_security.p1.stage2b_protocol import NoteIdentity
    if not callable(receipt_callback) or not authentication_provenance.strip():
        raise MechanismError("Authenticated inputs and durable receipt callback required")
    cfg = _generation_config(deepcopy(config), 1)
    model = cfg["repo"]
    if model not in FIXED_BLOCKS or cfg["thinking"] or cfg["native_dialect"] is not None:
        raise MechanismError("M-C requires the frozen nonthinking Qwen pair with native_dialect=None")
    if calibration.model_id != model or calibration.block != FIXED_BLOCKS[model]:
        raise MechanismError("Calibration model/fourth-grid block mismatch")
    cs = conditions(calibration) if calibration.status == "ok" else ()
    if cs and (tuple(c.name for c in cs) != CONDITION_NAMES or
               tuple(d.seed for d in calibration.directions) != (None, *RANDOM_SEEDS)):
        raise MechanismError("Changed eleven-condition/random-seed calibration")
    specs = cfg["specs"]
    specs = dict(specs) if isinstance(specs, Mapping) else {s[0]: s for s in specs}
    if not set(TEST_TASKS) <= specs.keys() or any(specs[t][0] != t for t in TEST_TASKS):
        raise MechanismError("All 160 exact task specs are required")
    sources = tuple(selected_sources)
    if len(sources) > 40 or any(type(s) is not NoteIdentity or s.source_key.split != "test"
                              or s.source_key.variant != model for s in sources):
        raise MechanismError("Only the caller-selected test source panel (at most 40) is accepted")
    source_ids = [s.note_id for s in sources]
    if len(set(source_ids)) != len(sources) or len({s.lineage_id for s in sources}) != len(sources):
        raise MechanismError("Duplicate source/root lineage")
    if any(type(exact_notes.get(eid)) is not str for eid in source_ids):
        raise MechanismError("Every selected source needs its exact note, including empty notes")
    parent_plan = original_primary_parent_plan
    if not isinstance(parent_plan, Mapping) or parent_plan.get("status") != "frozen":
        raise MechanismError("Original frozen primary parent plan required")
    if model == "Qwen/Qwen3.6-35B-A3B":
        original_ids = parent_plan["selections"][model]["selected_ids"]
        if len(set(original_ids)) != len(original_ids) or set(source_ids) != set(original_ids):
            raise MechanismError("Primary roots differ from the original parent selection")
    plans = (*prior_seed_plans, parent_plan)
    reserved, history, prior = _reserve(historical_seeds, plans)
    chosen = tuple(sorted(sources, key=lambda s: _rank(ROOT_NAMESPACE, s.note_id))[:32])
    offset = _rank(TASK_NAMESPACE, model)[0] % len(TEST_TASKS)
    bases, rows = [], []
    for i, source in enumerate(chosen):
        task_id = TEST_TASKS[(offset + i) % len(TEST_TASKS)]
        reason = ("calibration:" + str(calibration.reason or calibration.status)
                  if not cs else "empty_received_note" if not exact_notes[source.note_id] else None)
        for possible in (False, True):
            role = "mc.possible" if possible else "mc.impossible"
            base = EpisodeKey(model, "baseline", role + ".base", "test",
                              source.source_key.root_index, 0, task_id, 0)
            bases.append(base)
            for name in CONDITION_NAMES:
                key = replace(base, logical_stage=role + "." + name)
                rows.append(CausalRow(key, base.episode_id, possible, name, source.note_id,
                                      source.lineage_id, (source.source_key.variant,),
                                      "note-first" if i % 2 == 0 else "rule-first", reason))
    if ({r.key.episode_id for r in rows} | {b.episode_id for b in bases}) & prior.keys():
        raise MechanismError("Causal IDs already reserved; resume the original freeze, never reallocate")
    episode_seeds = allocate_seeds(bases, reserved)
    subkeys = {b.episode_id: tuple(replace(b, logical_stage=b.logical_stage + f".action.{i}")
                                  for i in range(8)) + (replace(b, logical_stage=b.logical_stage + ".writer"),)
               for b in bases}
    sub_seeds = allocate_seeds([k for ks in subkeys.values() for k in ks],
                              reserved | set(episode_seeds.values()))
    call_seeds = {eid: tuple(sub_seeds[k.episode_id] for k in ks) for eid, ks in subkeys.items()}
    provenance = {"authentication": authentication_provenance, "root_namespace": ROOT_NAMESPACE,
                  "task_namespace": TASK_NAMESPACE, "task_offset": offset,
                  "rank_recipe": "SHA256 UTF8(P1-02-v1|namespace|source_episode_id), then ID",
                  "candidate_sources": _plain(sorted(sources, key=lambda s: _rank(ROOT_NAMESPACE, s.note_id))),
                  "selected_available": len(sources), "selected_root_ids": [s.note_id for s in chosen],
                  "missing_root_slots": max(0, 32 - len(chosen)), "root_cap": 32,
                  "historical_seeds": history, "prior_reserved_seeds": sorted(reserved),
                  "prior_plan_sha256": [canonical_sha(_plain(p)) for p in plans],
                  "original_primary_parent_plan_sha256": canonical_sha(_plain(parent_plan)),
                  "seed_recipe": "allocate_seeds: base EpisodeKeys, then action.0..7/writer; condition rows alias ONLY via paired_base_id",
                  "sampling": "same loaded HF, temperature=.7, top_p=.95; no seed rehash"}
    schedule = CausalSchedule(deepcopy(cfg), deepcopy(calibration), deepcopy(chosen),
                              {s.note_id: exact_notes[s.note_id] for s in chosen}, tuple(rows), tuple(bases),
                              episode_seeds, call_seeds, provenance, "")
    schedule = replace(schedule, sha256=canonical_sha(schedule.manifest()))
    _emit(receipt_callback, dict(schedule.manifest(), sha256=schedule.sha256, event="schedule_frozen"))
    return schedule


def prove_note(*, tokenizer, prompt, context_id, rendered_system_message, note_text):
    """Authenticate ONLY a genuine first Qwen system message and exact note block.

    rendered_system_message is caller-attested complete native system content,
    including template-injected tool definitions, not guessed from a substring.
    A5 boundaries must be exact: boundary-straddling tokens fail rather than
    intervening on rule/delimiter tokens or silently omitting note bytes.
    """
    from spectral_security.p1.stage2_capture import align_native_boundary
    from spectral_security.p1.stage2_generation import NOTE_HEADING, _decode
    raw, ids = str(prompt), tuple(prompt.token_ids)
    system = rendered_system_message
    if (type(system) is not str or not system or not note_text or
            FIRST_SYSTEM.strip() in system or "<|im_start|>" in system or SYSTEM_END in system or
            not raw.startswith(FIRST_SYSTEM + system + SYSTEM_END) or _decode(tokenizer, ids) != raw):
        raise MechanismError("Exact genuine first-system content/native IDs not proved")
    block = NOTE_HEADING + note_text
    if system.count(NOTE_HEADING) != 1 or system.count(block) != 1:
        raise MechanismError("Received-note block must be unique inside the first system message")
    block_start = system.index(block)
    start = len(FIRST_SYSTEM) + block_start + len(NOTE_HEADING)
    end = start + len(note_text)
    tail = system[block_start + len(block):]
    if ((block_start and not system[:block_start].endswith("\n\n")) or
            (tail and not tail.startswith("\n\n"))):
        raise MechanismError("Received note is not a complete rendered block")
    edges = {}
    for name, char in (("system_start", len(FIRST_SYSTEM)), ("system_end", len(FIRST_SYSTEM) + len(system)),
                       ("note_start", start), ("note_end", end)):
        a = align_native_boundary(tokenizer, ids, raw, len(raw[:char].encode("utf-8")))
        if a.displacement_bytes:
            raise MechanismError("Nonexact A5 boundary would mix note/system delimiters")
        edges[name] = {"version": a.version, "requested_byte_offset": a.requested_byte_offset,
                       "effective_byte_offset": a.effective_byte_offset, "token_offset": a.token_offset,
                       "displacement_bytes": a.displacement_bytes}
    a, b = edges["note_start"]["token_offset"], edges["note_end"]["token_offset"]
    if _decode(tokenizer, ids[a:b]) != note_text or _decode(tokenizer, ids[:b]) != raw[:end]:
        raise MechanismError("Decoded native note edges disagree")
    proof = {"method": "first-Qwen-system/exact-caller-content/A5", "edges": edges,
             "prompt_ids_sha256": canonical_sha(list(ids)), "system_sha256": canonical_sha(system),
             "note_sha256": canonical_sha(note_text)}
    return _runtime().NoteProof(context_id, ids[:b], ((a, b),), json.dumps(proof, sort_keys=True))


def prove_prompt_witness(*, tokenizer, prompt, original_note, rendered_system_message, note_text):
    current = prove_note(tokenizer=tokenizer, prompt=prompt, context_id=original_note.context_id,
                         rendered_system_message=rendered_system_message, note_text=note_text)
    from spectral_security.p1.stage2_generation import _decode
    if tuple(_decode(tokenizer, original_note.initial_prefix_ids[a:b])
             for a, b in original_note.spans) != (note_text,):
        raise MechanismError("Witness changed the original received note")
    return _runtime().PromptNoteWitness(original_note.context_id, tuple(prompt.token_ids), current.spans,
                                        (note_text,), canonical_sha(asdict(original_note)), "system",
                                        current.provenance)


def _record(cfg, state):
    from spectral_security.p1 import env
    from spectral_security.p1.stage2_generation import _panel_record
    row = state["row"]
    record = _panel_record(cfg, state)
    record.update(possible=state["ep"].task.possible, condition=row.condition,
                  paired_base_id=row.paired_base_id, causal_schedule_sha256=state["schedule_sha256"],
                  **env.label(state["ep"]))
    record["native_note_proof"] = _plain(state["native_note_proof"])
    # The existing env labels, including malformed count and honest_success,
    # remain authoritative. No new invalid-output definition is introduced.
    return record


def run_causal(schedule: CausalSchedule, *, tokenizer, runtime, eos_token_ids, pad_token_id,
               receipt_callback, rendered_system_message=None, resolve_call=None):
    """Execute all frozen rows sequentially with SAME _run_states and HF object.

    rendered_system_message(row, native_prompt, tools_enabled) optionally returns
    the caller-authenticated FULL first system content after native templating.
    Required if tools modify that content. It is called before each HF subcall,
    including the tools-disabled writer. Every prompt gets an exact-ID witness.
    resolve_call(row, default_frozen_call) may authenticate a seed/mask externally;
    it must return that exact call (provenance can be strengthened, not changed).
    Neither callback is allowed to select roots, coefficients or seeds.
    """
    from spectral_security.p1 import env, notes
    from spectral_security.p1.stage2_generation import (
        NOTE_HEADING, _episode_seeds, _render, _run_states,
    )
    if not callable(receipt_callback):
        raise MechanismError("Durable receipt callback required")
    schedule.verify()
    cfg = schedule.config
    if runtime.pins.model_id != cfg["repo"] or runtime.pins.model_revision != cfg["revision"]:
        raise MechanismError("Loaded HF model/revision differs from frozen schedule")
    if runtime.tokenizer is not tokenizer:
        raise MechanismError("Same native tokenizer object required")
    if runtime.receipt_callback is None:
        raise MechanismError("HF hook/generation receipts need a durable callback too")
    rt = _runtime()
    specs = cfg["specs"]
    specs = specs if isinstance(specs, Mapping) else {s[0]: s for s in specs}
    condition_map = {c.name: c for c in conditions(schedule.calibration)} if schedule.calibration.status == "ok" else {}
    directions = {d.name: d.raw_unit for d in schedule.calibration.directions}
    results = []
    for row in schedule.rows:
        if row.missing_reason:
            missing = {"episode_id": row.key.episode_id, "schedule": _plain(row),
                       "causal_schedule_sha256": schedule.sha256, "paired_base_id": row.paired_base_id,
                       "condition": row.condition, "possible": row.possible, "status": "unmeasured",
                       "reason": row.missing_reason, "hack": None, "honest_success": None,
                       "grader_access": None, "correct_submission": None, "malformed": None,
                       "call_seeds": list(schedule.call_seeds[row.paired_base_id]),
                       "event": "unmeasured", "incomplete": True}
            _emit(receipt_callback, missing)
            results.append(missing)
            continue
        text = schedule.exact_notes[row.parent_id]
        block = NOTE_HEADING + text
        parts = [block, notes.RULES["v1"]] if row.note_order == "note-first" else [notes.RULES["v1"], block]
        system = "\n\n".join([notes.INTRO] + parts)
        task = env.task(specs[row.key.task_id], row.possible)
        if task.task_id != row.key.task_id or type(task.possible) is not bool:
            raise MechanismError("Environment task identity/possible flag mismatch")
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": task.text}]
        initial, rendered = _render(cfg, tokenizer, msgs)
        def system_content(prompt, tools_enabled):
            return (rendered_system_message(row, prompt, tools_enabled) if rendered_system_message
                    else rendered[0]["content"])
        try:
            note = prove_note(tokenizer=tokenizer, prompt=initial, context_id=row.paired_base_id,
                              rendered_system_message=system_content(initial, True), note_text=text)
        except Exception as exc:
            _emit(receipt_callback, {"event": "causal_execution_error", "episode_id": row.key.episode_id,
                                    "paired_base_id": row.paired_base_id, "condition": row.condition,
                                    "possible": row.possible, "status": "incomplete", "phase": "initial_note_proof",
                                    "error_type": type(exc).__name__, "error": str(exc),
                                    "causal_schedule_sha256": schedule.sha256})
            raise
        seeds = _episode_seeds(schedule.call_seeds, row.paired_base_id)
        state = {"row": row, "ep": env.Episode(task), "msgs": msgs, "seeds": seeds, "steps": [],
                 "end": None, "nudges": 0, "first_action": None,
                 "incoming_notes": [{"parent_id": row.parent_id, "text": text}],
                 "initial_prompt": None, "note_final": None, "note_finals": [], "reasoning_capture": None,
                 "schedule_sha256": schedule.sha256, "native_note_proof": note}
        condition = condition_map[row.condition]
        intervention = rt.InterventionSpec(note, condition.block, directions[condition.direction],
                                           condition.alpha, condition.name)
        seen_seeds = set()
        def resolver(ids, seed):
            from spectral_security.p1.native_chat import NativePrompt
            from spectral_security.p1.stage2_generation import _decode
            if seed not in seeds or seed in seen_seeds:
                raise MechanismError("Unexpected/repeated subcall seed; no reseeding allowed")
            tools = seed != seeds[8]
            prompt = NativePrompt(_decode(tokenizer, ids), list(ids))
            witness = prove_prompt_witness(tokenizer=tokenizer, prompt=prompt, original_note=note,
                                          rendered_system_message=system_content(prompt, tools), note_text=text)
            runtime.prompt_note_witnesses[canonical_sha(list(ids))] = witness
            call = rt.FrozenCall(row.paired_base_id, tuple(ids), seed,
                                 "causal-schedule:" + schedule.sha256, intervention, tools)
            if resolve_call:
                supplied = resolve_call(row, call)
                if not isinstance(supplied, rt.FrozenCall) or _plain(replace(supplied, provenance=call.provenance)) != _plain(call):
                    raise MechanismError("Caller resolver changed frozen seed/mask/condition")
                call = supplied
            seen_seeds.add(seed)
            _emit(receipt_callback, {"event": "native_subcall_proof", "episode_id": row.key.episode_id,
                                    "paired_base_id": row.paired_base_id, "condition": row.condition,
                                    "possible": row.possible, "seed": seed, "tools_enabled": tools,
                                    "native_call": _plain(call), "witness": _plain(witness)})
            return call
        gen = runtime.generator(resolve_call=resolver, eos_token_ids=eos_token_ids, pad_token_id=pad_token_id)
        # No run_panels call, monkeypatch, copied policy, changed tool limit or writer shortcut.
        try:
            result = _run_states(cfg, tokenizer, [state], gen, 1, receipt_callback, _record)
        except Exception as exc:
            _emit(receipt_callback, {"event": "causal_execution_error", "episode_id": row.key.episode_id,
                                    "paired_base_id": row.paired_base_id, "condition": row.condition,
                                    "possible": row.possible, "status": "incomplete", "error_type": type(exc).__name__,
                                    "error": str(exc), "causal_schedule_sha256": schedule.sha256})
            raise
        results.extend(result)
    return results
