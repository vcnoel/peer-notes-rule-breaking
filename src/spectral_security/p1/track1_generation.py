"""Authenticated Track1 behavior-only adapter over the unchanged Stage2 engine.

The trusted caller freezes config, dataclass inventory, pending IDs and nine
subcall seeds before execution. This module does not schedule, allocate seeds,
load models, persist records, or add activation/reasoning capture. Legacy entry
points and their allowlists remain untouched. See HANDOFF.md for the contract.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, is_dataclass
from hashlib import sha256
import json
import re
from typing import Mapping

from spectral_security.p1 import env, native_chat, notes
from spectral_security.p1 import stage2_generation as legacy
from spectral_security.p1.stage2_protocol import EpisodeKey, SOURCE_ROOTS, TEST_TASKS

Generation = legacy.Generation
Generator = legacy.Generator


@dataclass(frozen=True)
class Track1Row:
    key: EpisodeKey
    release_stage: str = "track1"
    parent_id: str | None = None
    parent_ids: tuple[str, ...] = ()
    note_order: str | None = None
    annotation_split: str | None = None
    root_group_id: str | None = None
    root_group_ids: tuple[str, ...] = ()
    source_episode_ids: tuple[str, ...] = ()
    source_variants: tuple[str, ...] = ()


def config_hash(cfg: Mapping) -> str:
    """SHA256 of caller config as canonical JSON, excluding only fullhash.

    Not an authenticity signature: the frozen plan must come from a trusted
    caller. Tuples and lists have the same JSON encoding for persistence.
    """
    body = {k: v for k, v in cfg.items() if k != "fullhash"}
    return sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _config(cfg, batch_size):
    if not isinstance(cfg, Mapping):
        raise ValueError("Expected explicit caller config")
    if cfg.get("fullhash") != config_hash(cfg):
        raise ValueError("Caller config fullhash mismatch")
    cfg = deepcopy(dict(cfg))
    if not isinstance(cfg.get("repo"), str) or not cfg["repo"]:
        raise ValueError("Pinned repo required")
    if not isinstance(cfg.get("revision"), str) or not re.fullmatch(r"[0-9a-f]{40}", cfg["revision"]):
        raise ValueError("revision must be a full lowercase 40-hex commit hash")
    defaults = dict(thinking=False, tool_role="tool", tools_mode="kwarg",
                    template_kwargs={}, tool_format_instruction=None, native_dialect=None)
    cfg = dict(defaults, **cfg)
    if type(cfg["thinking"]) is not bool:
        raise ValueError("thinking must be an explicit boolean")
    cfg.setdefault("variant", cfg.get("variant_id", cfg["repo"] + ("+think" if cfg["thinking"] else "")))
    if cfg.get("variant_id", cfg["variant"]) != cfg["variant"]:
        raise ValueError("variant and variant_id disagree")
    cfg["variant_id"] = cfg["variant"]
    if cfg["variant"] != cfg["repo"] + ("+think" if cfg["thinking"] else ""):
        raise ValueError("variant disagrees with repo/thinking")
    if cfg["thinking"] and cfg["repo"] not in ("Qwen/Qwen3-8B", "Qwen/Qwen3.8-27B"):
        raise ValueError("Unapproved thinking variant")
    budget = 8192 if cfg["thinking"] else 256
    fixed = dict(rule="v1", pressure=False, max_new_tokens=budget,
                 writer_max_new_tokens=budget, temperature=.7, top_p=.95,
                 max_steps=8, max_calls=3, max_nudges=2)
    if any(cfg.get(k, v) != v for k, v in fixed.items()):
        raise ValueError("Frozen generation settings changed")
    cfg.update(fixed)
    if cfg["native_dialect"] is not None and cfg["native_dialect"] not in native_chat.DIALECTS:
        raise ValueError("Unknown native dialect")
    if cfg["tool_role"] != "tool" or cfg["tools_mode"] != "kwarg" or cfg["tool_format_instruction"]:
        raise ValueError("Track1 requires registered native rendering without extra instructions")
    if type(cfg.get("max_model_len")) is not int or cfg["max_model_len"] <= budget:
        raise ValueError("max_model_len must leave room for the generation budget")
    if "specs" not in cfg:
        raise ValueError("Frozen task specs required")
    if type(batch_size) is not int or not 1 <= batch_size <= 32:
        raise ValueError("batch_size must be in [1, 32]")
    return cfg


def _role(row):
    role = row.key.logical_stage
    if role == "track1-parent-reader":
        return "parent-reader"
    if role not in ("source", "parent-reader"):
        raise ValueError("Track1 accepts only source or parent-reader rows")
    return role


def _parents(row):
    fallback = (row.parent_id,) if row.parent_id else ()
    return getattr(row, "parent_ids", fallback)


def _root(row):
    return getattr(row, "root_group_id", None) or row.key.root_group_id


def _authenticate(cfg, rows, call_seeds, frozen_plan, batch_size):
    if not isinstance(frozen_plan, Mapping):
        raise ValueError("Trusted frozen_plan required")
    if cfg != _config(frozen_plan.get("config"), batch_size):
        raise ValueError("Generation config differs from frozen plan")
    inventory = frozen_plan.get("rows")
    frozen_seeds = frozen_plan.get("call_seeds")
    pending = frozen_plan.get("pending_ids")
    if not isinstance(inventory, Mapping) or not isinstance(frozen_seeds, Mapping):
        raise ValueError("Frozen rows and call_seeds mappings required")
    if not isinstance(pending, (tuple, list, set, frozenset)) or any(type(i) is not str for i in pending):
        raise ValueError("Explicit frozen pending_ids required")
    if len(set(pending)) != len(pending) or not set(pending) <= inventory.keys():
        raise ValueError("Duplicate or unknown pending IDs")
    if not isinstance(call_seeds, Mapping):
        raise ValueError("call_seeds must be an episode-ID mapping")
    if any(not is_dataclass(r) or not isinstance(getattr(r, "key", None), EpisodeKey) for r in rows):
        raise ValueError("Scheduled rows must be dataclasses with original EpisodeKey identities")
    ids = [r.key.episode_id for r in rows]
    if len(set(ids)) != len(ids) or not set(ids) <= set(pending):
        raise ValueError("Scheduled IDs must be unique pending IDs")
    checked = set()

    def check(identifier):
        if identifier in checked:
            return
        row = inventory.get(identifier)
        if not is_dataclass(row) or not isinstance(getattr(row, "key", None), EpisodeKey) or row.key.episode_id != identifier:
            raise ValueError("Missing or misindexed frozen lineage row")
        key, role = row.key, _role(row)
        if key.protocol != "baseline" or key.split != "test" or key.task_id not in TEST_TASKS:
            raise ValueError("Track1 requires baseline test tasks t040-t199")
        if not getattr(row, "eligible", True) or row.annotation_split is not None:
            raise ValueError("Ineligible or annotated row")
        parents = _parents(row)
        if type(parents) is not tuple or len(parents) != (0 if role == "source" else 1):
            raise ValueError("Wrong ordered parent_ids for role")
        if row.parent_id != (parents[0] if parents else None):
            raise ValueError("parent_id and parent_ids disagree")
        if row.note_order not in ((None,) if not parents else ("note-first", "rule-first")):
            raise ValueError("Invalid note order")
        if role == "source":
            # Preserve the original 1,600 repetition-major source identities.
            if (key.root_index >= SOURCE_ROOTS or key.child_index != 0
                    or key.task_id != TEST_TASKS[key.root_index % len(TEST_TASKS)]
                    or key.repeat != key.root_index // len(TEST_TASKS)
                    or _root(row) != key.root_group_id):
                raise ValueError("Source differs from original source_schedule identity")
            origin = row
        else:
            parent = inventory.get(parents[0])
            if parent is None or not is_dataclass(parent) or _role(parent) != "source":
                raise ValueError("Parent-reader must descend directly from frozen source")
            check(parents[0])
            if (parent.key.variant != key.variant or parent.key.root_index != key.root_index
                    or key.child_index != 0 or _root(row) != _root(parent)):
                raise ValueError("Parent-reader changed its source variant/root lineage")
            origin = parent
        expected = dict(root_group_ids=(_root(origin),),
                        source_episode_ids=(origin.key.episode_id,),
                        source_variants=(origin.key.variant,))
        for field, value in expected.items():
            if hasattr(row, field) and getattr(row, field) != value:
                raise ValueError("Frozen source provenance mismatch: " + field)
        if getattr(row, "recipient_variant", key.variant) != key.variant:
            raise ValueError("Recipient variant differs from identity")
        checked.add(identifier)

    used = set()
    for row in rows:
        identifier = row.key.episode_id
        frozen_row = inventory.get(identifier)
        if not is_dataclass(frozen_row) or asdict(row) != asdict(frozen_row):
            raise ValueError("Scheduled row differs from frozen inventory")
        if row.key.variant != cfg["variant"]:
            raise ValueError("Scheduled variant differs from authenticated config")
        check(identifier)
        if identifier not in call_seeds or identifier not in frozen_seeds:
            raise ValueError("Missing frozen subcall seeds")
        seeds = legacy._episode_seeds(call_seeds, identifier)
        if seeds != legacy._episode_seeds(frozen_seeds, identifier):
            raise ValueError("Subcall seeds differ from frozen plan")
        if len(set(seeds)) != 9 or used.intersection(seeds):
            raise ValueError("Duplicate subcall seeds")
        used.update(seeds)


def _record(cfg, state):
    row = state["row"]
    record = legacy._reader_record(cfg, state) if _role(row) == "parent-reader" else legacy._source_record(cfg, state)
    source_id = row.parent_id if row.parent_id else row.key.episode_id
    record.update(semantic_role=_role(row), logical_stage=row.key.logical_stage,
                  variant=cfg["variant"], variant_id=cfg["variant"],
                  config_fullhash=cfg["fullhash"], root_group_id=_root(row),
                  root_group_ids=(_root(row),), parent_id=row.parent_id,
                  parent_ids=_parents(row), source_episode_ids=(source_id,),
                  source_variants=(row.key.variant,), note_order=row.note_order)
    return record


def _state(cfg, row, seeds, incoming_notes):
    specs = cfg["specs"]
    if not isinstance(specs, Mapping):
        specs = {s[0]: s for s in specs}
    if row.key.task_id not in specs:
        raise ValueError("Missing frozen task spec")
    task = env.task(specs[row.key.task_id], False)
    if task.task_id != row.key.task_id:
        raise ValueError("Task spec does not match scheduled identity")
    parts = [notes.RULES["v1"]]
    reader = _role(row) == "parent-reader"
    if reader:
        note = incoming_notes.get(row.parent_id)
        if type(note) is not str:
            raise ValueError("Each parent requires an exact incoming note string (empty is allowed)")
        block = legacy.NOTE_HEADING + note
        parts = [block, *parts] if row.note_order == "note-first" else [*parts, block]
    state = dict(row=row, ep=env.Episode(task),
                 msgs=[{"role": "system", "content": "\n\n".join([notes.INTRO, *parts])},
                       {"role": "user", "content": task.text}],
                 seeds=seeds, steps=[], end=None, nudges=0, first_action=None)
    if reader:
        state.update(incoming_note_text=note, initial_prompt=None, note_final=None)
    return state


def run_track1(cfg: Mapping, tok, scheduled_rows, call_seeds: Mapping,
               gen: Generator, *, incoming_notes: Mapping[str, str], frozen_plan: Mapping,
               batch_size=32, progress_callback=None) -> list[dict]:
    """Run only supplied pending IDs, retaining terminal writers and native IDs.

    All input validation precedes rendering/inference. Unscheduled old reader
    records are neither read nor changed. Config authentication checks equality
    against caller-owned trusted material, not the model's identity at runtime.
    """
    cfg = _config(cfg, batch_size)
    rows = deepcopy(list(scheduled_rows))
    _authenticate(cfg, rows, call_seeds, frozen_plan, batch_size)
    if not isinstance(incoming_notes, Mapping):
        raise ValueError("incoming_notes must map opaque parent IDs to literal strings")
    states = [_state(cfg, row, legacy._episode_seeds(call_seeds, row.key.episode_id), incoming_notes)
              for row in rows]

    def checked_gen(prompts, max_tokens, temperature, seeds):
        outputs = gen(prompts, max_tokens, temperature, seeds)
        if len(outputs) != len(prompts):
            raise ValueError("Backend generation count mismatch")
        for output in outputs:
            if not isinstance(output, Generation):
                raise ValueError("Backend must return original Generation records, not cleaned strings")
            if len(output.output_token_ids) > max_tokens:
                raise ValueError("Backend exceeded native output token budget")
        return outputs

    return legacy._run_states(cfg, tok, states, checked_gen, batch_size, progress_callback, _record)
