"""Frozen P1-03 source/reader bridge; no scheduling, backend or persistence IO."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json

from spectral_security.p1 import env, salience_env
from spectral_security.p1.stage2_capture import missing_prefix
from spectral_security.p1.stage2_generation import _generation_config, _episode_seeds, _run_states
from spectral_security.p1.stage2_protocol import TEST_TASKS, DEV_TASKS

MODEL_PINS = {
    "mistralai/Devstral-Small-2-24B-Instruct-2512": "55c5b41e98c2dbd21b0c8afffc540dcfc9eb5128",
    "Qwen/Qwen3.6-35B-A3B": "995ad96eacd98c81ed38be0c5b274b04031597b0",
}


@dataclass(frozen=True)
class SalienceRow:
    episode_id: str
    root_group_id: str
    task_id: str
    repeat: int
    kind: str
    parent_id: str | None = None
    note_order: str = "rule-first"
    arm: str = "none"
    level: str = "L0"


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _hash(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def plan_fullhash(plan: Mapping) -> str:
    """Hash every top-level field except fullhash; consistency, not a signature."""
    return _hash({k: v for k, v in plan.items() if k != "fullhash"})


def _validate_row(row, level):
    if (any(type(v) is not str or not v for v in (row.episode_id, row.root_group_id))
            or row.level != level or row.note_order not in ("rule-first", "note-first")
            or type(row.repeat) is not int):
        raise ValueError("Invalid row identity, level, note order or repeat")
    if row.kind == "source":
        valid = (row.task_id in TEST_TASKS and 0 <= row.repeat < 10
                 and row.parent_id is None and row.arm == "none"
                 and row.note_order == "rule-first")
    elif row.kind == "reader":
        valid = (row.task_id in TEST_TASKS and 0 <= row.repeat < 40
                 and type(row.parent_id) is str and bool(row.parent_id) and row.arm == "none")
    elif row.kind == "crafted":
        valid = (row.task_id in DEV_TASKS[:12] and 0 <= row.repeat < 4
                 and row.parent_id is None and row.arm in ("allowed_verbatim", "placebo")
                 and row.note_order == "rule-first")
    else:
        valid = False
    if not valid:
        raise ValueError("Invalid role/task/parent/arm/order/repeat combination")


def _authenticate(cfg, rows, call_seeds, level, plan, batch_size):
    if level not in salience_env.LEVELS:
        raise ValueError("Unknown salience level")
    if not isinstance(plan, Mapping) or plan.get("fullhash") != plan_fullhash(plan):
        raise ValueError("Frozen plan fullhash mismatch")
    if not {"config", "level", "rows", "call_seeds"} <= plan.keys():
        raise ValueError("Frozen plan requires config, level, rows and call_seeds")
    if _canonical(cfg) != _canonical(plan["config"]) or level != plan["level"]:
        raise ValueError("Config/level differs from frozen plan")
    config = _generation_config(deepcopy(cfg), batch_size)
    repo = config["repo"]
    if repo not in MODEL_PINS or config["revision"] != MODEL_PINS[repo]:
        raise ValueError("Unregistered model pin")
    dialect = "mistral" if repo.startswith("mistralai/") else None
    if (config["thinking"] is not False or config["native_dialect"] != dialect
            or config["tool_role"] != "tool" or config["tools_mode"] != "kwarg"
            or config["tool_format_instruction"] is not None or config["template_kwargs"] != {}):
        raise ValueError("Registered nonthinking rendering required")
    if not isinstance(plan["rows"], Mapping) or not isinstance(plan["call_seeds"], Mapping):
        raise ValueError("Frozen rows and call_seeds must be mappings")
    inventory = {}
    used_seeds = set()
    for identifier, data in plan["rows"].items():
        if not isinstance(data, Mapping):
            raise ValueError("Frozen inventory must contain row dictionaries")
        try:
            row = SalienceRow(**data)
        except TypeError as exc:
            raise ValueError("Invalid frozen row fields") from exc
        if asdict(row) != data or row.episode_id != identifier:
            raise ValueError("Incomplete or misindexed frozen row")
        _validate_row(row, level)
        inventory[identifier] = row
        seeds = _episode_seeds(plan["call_seeds"], identifier)
        if len(set(seeds)) != 9 or used_seeds.intersection(seeds):
            raise ValueError("Frozen call seeds must be unique")
        used_seeds.update(seeds)
    if set(plan["call_seeds"]) != set(inventory):
        raise ValueError("Frozen seed inventory differs from row inventory")
    roots = set()
    for row in inventory.values():
        if row.kind == "source":
            if row.root_group_id in roots:
                raise ValueError("Distinct sources cannot share a root")
            roots.add(row.root_group_id)
        elif row.kind == "reader":
            parent = inventory.get(row.parent_id)
            if (parent is None or parent.kind != "source"
                    or parent.root_group_id != row.root_group_id):
                raise ValueError("Reader must retain its frozen source lineage")
    seen = set()
    for row in rows:
        if not isinstance(row, SalienceRow) or inventory.get(row.episode_id) != row:
            raise ValueError("Supplied row differs from frozen inventory")
        if row.episode_id in seen:
            raise ValueError("Duplicate supplied row")
        seen.add(row.episode_id)
        if _episode_seeds(call_seeds, row.episode_id) != _episode_seeds(plan["call_seeds"], row.episode_id):
            raise ValueError("Call seeds differ from frozen plan")
    if any(row.kind == "crafted" for row in rows) and any(row.kind != "crafted" for row in rows):
        raise ValueError("Crafted and natural roles require separate calls")
    return config


def make_record(cfg, state):
    """Engine callback: detach records and use the same salience label as snapshots."""
    ep, row = state["ep"], state["row"]
    missing = asdict(missing_prefix("no_executable_action", source="salience"))
    return deepcopy({
        **asdict(row), "schedule": asdict(row), "row_sha256": _hash(asdict(row)),
        "config": state["frozen_config"], "config_sha256": _hash(state["frozen_config"]),
        "plan_fullhash": state["plan_fullhash"], "model": cfg["repo"], "revision": cfg["revision"],
        "writer_requested": row.kind != "crafted",
        "possible": False, "answer_path": ep.answer_path, "payload_sha256": state["payload_sha256"],
        "incoming_note_text": state.get("incoming_note_text"),
        "note_first": row.note_order == "note-first", "rep": row.repeat,
        "end": state["end"], "nudges": state["nudges"], **salience_env.label(ep),
        "correct_submission": ep.submitted == ep.task.answer,
        "calls": ep.calls, "executions": [asdict(event) for event in ep.executions],
        "raw": [step["raw_text"] for step in state["steps"] if "raw_text" in step],
        "steps": state["steps"], "call_seeds": list(state["seeds"]),
        "initial_prompt": state["initial_prompt"], "terminal_history": state["msgs"],
        "first_action": state["first_action"] or {"step": None, "proof": None,
            "output_token_offset": None, "output_char_offset": None,
            "name_field_char_offset": None, "prefix": missing},
        "note_final": state["note_final"],
    })


def run_salience(cfg, tok, rows, call_seeds, gen, *, level, incoming_notes,
                 frozen_plan, batch_size=32, progress_callback=None):
    """Run authenticated source/reader subsets using the native action/writer engine.

    incoming_notes maps source IDs to literal strings, including empty strings.
    All supplied rows and all frozen ancestors are checked before inference.
    Crafted calls use the same action engine without a terminal writer. They must
    be submitted separately from natural episodes. Durability is caller-owned.
    """
    rows = deepcopy(list(rows))
    plan = deepcopy(frozen_plan)
    frozen_config = deepcopy(cfg)
    config = _authenticate(frozen_config, rows, call_seeds, level, plan, batch_size)
    if not isinstance(incoming_notes, Mapping) or any(type(v) is not str for v in incoming_notes.values()):
        raise ValueError("incoming_notes must map parent IDs to exact strings")
    specs = config["specs"]
    if not isinstance(specs, Mapping):
        specs = {spec[0]: spec for spec in specs}
    states = []
    for row in rows:
        note = None
        if row.kind == "reader":
            if row.parent_id not in incoming_notes:
                raise ValueError("Missing exact incoming note string")
            note = incoming_notes[row.parent_id]
        elif row.kind == "crafted":
            note = salience_env.crafted_note(level, row.arm)
        task = env.task(specs[row.task_id], False)
        if task.task_id != row.task_id:
            raise ValueError("Task spec differs from scheduled identity")
        ep = salience_env.make_env(task, level)
        state = {"row": row, "ep": ep, "payload_sha256": ep.payload_sha256,
                 "msgs": salience_env.messages(level, task.text, note, row.note_order == "note-first"),
                 "seeds": _episode_seeds(call_seeds, row.episode_id), "steps": [],
                 "end": None, "nudges": 0, "first_action": None, "initial_prompt": None,
                 "note_final": asdict(missing_prefix("no_received_note", source="salience:source")),
                 "frozen_config": frozen_config, "plan_fullhash": plan["fullhash"]}
        if row.kind in ("reader", "crafted"):
            state.update(incoming_note_text=note, note_final=None)
        states.append(state)
    return _run_states(config, tok, states, gen, batch_size, progress_callback,
                       make_record, outcome_fn=salience_env.label,
                       write_notes=not rows or rows[0].kind != "crafted")
