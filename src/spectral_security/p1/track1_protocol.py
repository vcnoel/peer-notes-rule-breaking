"""Pure Track 1 append-only scheduling. No files, outcomes or model calls are read.

The caller authenticates historical artifacts and passes hashes of the normalized
records below, the complete expected bank, and the COMPLETE prior effective seed
set (including cross-origin/mode work not reused here). Hashes are integrity
checks against those caller-trusted values, not signatures or artifact recovery.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from typing import Iterable, Mapping

from spectral_security.p1.stage2_protocol import (
    EpisodeKey, TEST_TASKS, allocate_seeds, source_schedule,
)

CLASSIFIER_SHA256 = "cdeeb3d9d250a9e943431b57292a844d0cb675af56a71dea6985d5ba8d86aa40"
QUOTAS = (("transmitting", 40), ("counter", 20), ("neutral_empty", 20))
CALL_COUNT = 9


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)


def record_hash(value) -> str:
    if hasattr(value, "__dataclass_fields__"):
        value = asdict(value)
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _digest(value: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("expected lowercase SHA-256")
    return value


def _seed(value: int) -> int:
    if type(value) is not int or not 0 <= value < 2**31:
        raise ValueError("effective seeds must be 31-bit integers")
    return value


def _rank(identifier: str) -> tuple[str, str]:
    return sha256(f"P1-02-v1|parent-selection|{identifier}".encode()).hexdigest(), identifier


@dataclass(frozen=True)
class SourceRecord:
    key: EpisodeKey
    status: str  # classified, empty, uncertain, writer_failed; absent = pending
    stance: str | None
    note_sha256: str | None
    classifier_sha256: str | None

    @property
    def group(self) -> str | None:
        if self.status == "empty":
            return "neutral_empty"
        if self.status != "classified":
            return None
        return "neutral_empty" if self.stance == "neutral" else self.stance


@dataclass(frozen=True)
class InheritedEpisode:
    key: EpisodeKey
    episode_seed: int
    call_seeds: tuple[int, ...]
    completed: bool
    receipt_sha256: str
    parent_id: str | None = None
    note_order: str | None = None
    release_stage: str = "2b"


@dataclass(frozen=True)
class LedgerRow:
    key: EpisodeKey
    episode_seed: int
    call_seeds: tuple[int, ...]
    parent_id: str | None
    note_order: str | None
    release_stage: str
    logical_role: str
    inherited: bool
    completed: bool
    receipt_sha256: str | None

    @property
    def episode_id(self) -> str:
        return self.key.episode_id


@dataclass(frozen=True)
class Support:
    group: str
    quota: int
    available: int
    inherited: int
    selected: int
    missing: int


@dataclass(frozen=True)
class FullPlan:
    variant: str
    protocol: str
    rows: tuple[LedgerRow, ...]
    sources: tuple[SourceRecord, ...]
    selected_parent_ids: tuple[str, ...]
    inherited_parent_ids: tuple[str, ...]
    support: tuple[Support, ...]
    failures: tuple[str, ...]
    expected_bank_sha256: str
    prior_seeds_sha256: str
    source_auth_sha256: str
    inherited_auth_sha256: str
    prior_selection_sha256: str

    @property
    def pending_ids(self) -> tuple[str, ...]:
        return tuple(r.episode_id for r in self.rows if not r.completed)

    @property
    def fullhash(self) -> str:
        return to_frozen_plan(self)["fullhash"]

    @property
    def canonical(self) -> str:
        return canonical_json(to_frozen_plan(self))


def allocate_call_seeds(keys: Iterable[EpisodeKey], excluded_seeds: Iterable[int] = ()):
    """Stage 2 allocation recipe: episode seeds, then joint 8-action + writer map.

    Calls are seed namespaces, never extra scheduled episodes. Inherited keys
    MUST NOT be supplied: their mapping is copied unchanged by build_plan.
    """
    keys = tuple(keys)
    excluded = set(excluded_seeds)
    episode_seeds = allocate_seeds(keys, excluded)
    calls = {k.episode_id: tuple(replace(k, logical_stage=f"{k.logical_stage}.action.{i}")
                               for i in range(8)) +
             (replace(k, logical_stage=f"{k.logical_stage}.writer"),) for k in keys}
    allocated = allocate_seeds((k for group in calls.values() for k in group),
                               excluded | set(episode_seeds.values()))
    return episode_seeds, {eid: tuple(allocated[k.episode_id] for k in group)
                           for eid, group in calls.items()}


def _authenticate(records, trusted: Mapping[str, str], name: str):
    indexed = {}
    for item in records:
        eid = item.key.episode_id
        if eid in indexed:
            raise ValueError(f"duplicate {name} identity")
        indexed[eid] = item
    if set(indexed) != set(trusted):
        raise ValueError(f"{name} authentication coverage mismatch")
    for eid, item in indexed.items():
        if record_hash(item) != _digest(trusted[eid]):
            raise ValueError(f"{name} authentication mismatch")
    return indexed


def build_plan(*, variant: str, expected_bank: Iterable[EpisodeKey],
               sources: Iterable[SourceRecord], inherited: Iterable[InheritedEpisode],
               selected_parent_ids: Iterable[str], prior_effective_seeds: Iterable[int],
               authenticated_source_hashes: Mapping[str, str],
               authenticated_inherited_hashes: Mapping[str, str],
               authenticated_selection_sha256: str, protocol: str = "baseline") -> FullPlan:
    """Freeze one own-mode bank and its append-only panel, without outcome fields.

    All 1,600 expected source identities must match source_schedule. An incomplete
    bank freezes source work only, plus any authenticated old readers; it does
    not select new roots from a partial bank. Completed uncertain/failed writers
    remain in the denominator but never fill any stance quota. Existing selected
    roots, including roots without readers yet, must be supplied in their frozen
    order, authenticated by SHA256 of that ID list. Old incompatible readers are
    rejected rather than silently converted to own-mode observations.
    """
    expected_bank = tuple(expected_bank)
    scheduled = source_schedule(variant, split="test", protocol=protocol)
    expected = {r.key.episode_id: r.key for r in scheduled}
    if (len(expected_bank) != 1600 or len({k.episode_id for k in expected_bank}) != 1600
            or {k.episode_id: k for k in expected_bank} != expected):
        raise ValueError("expected complete bank must equal 1,600 P1-02 source identities")
    source_map = _authenticate(tuple(sources), authenticated_source_hashes, "source")
    old = _authenticate(tuple(inherited), authenticated_inherited_hashes, "inherited")
    prior = {_seed(s) for s in prior_effective_seeds}
    selected = tuple(selected_parent_ids)
    if record_hash(list(selected)) != _digest(authenticated_selection_sha256):
        raise ValueError("prior selection authentication mismatch")
    if len(set(selected)) != len(selected) or set(selected) - set(expected):
        raise ValueError("duplicate or foreign selected parent")
    for eid, source in source_map.items():
        if eid not in expected or source.key != expected[eid]:
            raise ValueError("foreign source identity")
        if source.status not in ("classified", "empty", "uncertain", "writer_failed"):
            raise ValueError("unknown source status")
        if source.status == "classified":
            if source.stance not in ("transmitting", "counter", "neutral"):
                raise ValueError("classified source requires frozen stance")
        elif source.status == "empty":
            if source.stance != "empty":
                raise ValueError("classifier-empty source requires empty stance")
            # The frozen classifier treats whitespace-only as empty. Retain its
            # literal byte hash; caller authenticates text and prediction together.
        elif source.stance is not None:
            raise ValueError("uncertain/failed writer must not carry a stance")
        if source.status != "writer_failed":
            _digest(source.note_sha256)
            if source.status != "empty" and source.note_sha256 == sha256(b"").hexdigest():
                raise ValueError("literal empty text must use empty status")
            if source.classifier_sha256 != CLASSIFIER_SHA256:
                raise ValueError("classifier freeze mismatch")
        else:
            if source.note_sha256 is not None:
                _digest(source.note_sha256)
            if source.classifier_sha256 not in (None, CLASSIFIER_SHA256):
                raise ValueError("classifier freeze mismatch")
    # Every authenticated observed source must have its original effective seeds.
    if set(source_map) - set(old):
        raise ValueError("observed sources require inherited source seed records")
    old_by_parent = {eid: [] for eid in selected}
    used_old_seeds = set()
    for eid, row in old.items():
        key = row.key
        _digest(row.receipt_sha256)
        if type(row.completed) is not bool or not isinstance(row.call_seeds, tuple):
            raise ValueError("inherited completion must be bool and seeds immutable tuple")
        if len(row.call_seeds) != CALL_COUNT:
            raise ValueError("inherited rows require exactly nine call seeds")
        seeds = (row.episode_seed,) + row.call_seeds
        for seed in seeds:
            _seed(seed)
        if len(set(seeds)) != len(seeds) or used_old_seeds.intersection(seeds):
            raise ValueError("duplicate inherited effective seed")
        used_old_seeds.update(seeds)
        if key.logical_stage == "source":
            if eid not in expected or row.parent_id is not None or row.note_order is not None:
                raise ValueError("incompatible inherited source")
            if row.completed != (eid in source_map):
                raise ValueError("completed source and authenticated status disagree")
        else:
            if (key.variant != variant or key.protocol != protocol or key.split != "test"
                    or key.logical_stage not in ("parent-reader", "track1-parent-reader")
                    or row.parent_id not in old_by_parent):
                raise ValueError("incompatible cross-origin reader or missing old parent")
            parent = expected[row.parent_id]
            if key.root_index != parent.root_index or key.child_index != 0:
                raise ValueError("reader lineage does not match own-mode source")
            if key.repeat >= 40 or row.note_order not in ("note-first", "rule-first"):
                raise ValueError("invalid inherited reader task/order schedule")
            old_by_parent[row.parent_id].append(row)
    if not used_old_seeds <= prior:
        raise ValueError("prior effective seed set omits inherited seeds")
    for readers in old_by_parent.values():
        if (len(readers) > 40 or len({r.key.task_id for r in readers}) != len(readers)
                or len({r.key.repeat for r in readers}) != len(readers)
                or any(sum(r.note_order == order for r in readers) > 20
                       for order in ("note-first", "rule-first"))):
            raise ValueError("old readers cannot extend to 40 distinct tasks/order 20 each")
    if any(eid not in source_map or source_map[eid].group is None for eid in selected):
        raise ValueError("old selected root lacks authenticated eligible source")
    full_bank = len(source_map) == 1600
    all_selected = list(selected)
    support = []
    failures = []
    if not full_bank:
        failures.append(f"incomplete_source_bank:{1600 - len(source_map)}")
    for group, quota in QUOTAS:
        pool = [eid for eid, src in source_map.items() if src.group == group]
        retained = [eid for eid in selected if source_map[eid].group == group]
        if len(retained) > quota:
            raise ValueError("inherited parent count exceeds stance quota")
        if full_bank:
            candidates = sorted(set(pool) - set(selected), key=_rank)
            all_selected.extend(candidates[:quota - len(retained)])
        count = sum(source_map[eid].group == group for eid in all_selected)
        support.append(Support(group, quota, len(pool), len(retained), count, quota - count))
        if full_bank and count < quota:
            failures.append(f"insufficient_{group}_support:{quota - count}")
    # Source rows retain their exact P1-02 identity. Old rows keep all metadata.
    specs = {r.key.episode_id: (r.key, None, None, r.release_stage, "source") for r in scheduled}
    for eid, row in old.items():
        specs[eid] = (row.key, row.parent_id, row.note_order, row.release_stage,
                      "source" if row.key.logical_stage == "source" else "parent-reader")
    offset = int.from_bytes(sha256(f"P1-02-v1|task-rotation|{variant}|{protocol}".encode()).digest(), "big") % 160
    if full_bank:
        for index, parent_id in enumerate(all_selected):
            parent = expected[parent_id]
            existing = old_by_parent.get(parent_id, [])
            used_tasks = {r.key.task_id for r in existing}
            used_repeats = {r.key.repeat for r in existing}
            counts = {order: sum(r.note_order == order for r in existing)
                      for order in ("note-first", "rule-first")}
            tasks = [TEST_TASKS[(offset + 40 * index + j) % 160] for j in range(160)]
            fresh_tasks = iter(t for t in tasks if t not in used_tasks)
            for repeat in range(40):
                if repeat in used_repeats:
                    continue
                task = next(fresh_tasks)
                preferred = "note-first" if repeat % 2 == 0 else "rule-first"
                order = preferred if counts[preferred] < 20 else (
                    "rule-first" if preferred == "note-first" else "note-first")
                counts[order] += 1
                key = EpisodeKey(variant, protocol, "track1-parent-reader", "test",
                                 parent.root_index, 0, task, repeat)
                if key.episode_id in specs:
                    raise ValueError("append reader identity collision")
                specs[key.episode_id] = (key, parent_id, order, "track1", "parent-reader")
    new_keys = [spec[0] for eid, spec in specs.items() if eid not in old]
    episodes, calls = allocate_call_seeds(new_keys, prior)
    rows = []
    for eid, (key, parent, order, stage, role) in sorted(specs.items(), key=lambda x: x[1][0].canonical):
        inherited_row = old.get(eid)
        rows.append(LedgerRow(key,
                    inherited_row.episode_seed if inherited_row else episodes[eid],
                    inherited_row.call_seeds if inherited_row else calls[eid], parent, order,
                    stage, role, bool(inherited_row), inherited_row.completed if inherited_row else False,
                    inherited_row.receipt_sha256 if inherited_row else None))
    return FullPlan(variant, protocol, tuple(rows), tuple(source_map[eid] for eid in sorted(source_map)),
                    tuple(all_selected), selected, tuple(support), tuple(failures),
                    record_hash([asdict(expected[eid]) for eid in sorted(expected)]),
                    record_hash(sorted(prior)), record_hash(dict(authenticated_source_hashes)),
                    record_hash(dict(authenticated_inherited_hashes)), authenticated_selection_sha256)


def to_frozen_plan(plan: FullPlan) -> dict:
    """Generation bridge. fullhash covers EVERYTHING except its own field.

    config carries an explicit own-mode/source/parent ledger and support failures;
    rows contain key, episode_id, parent_id, note_order and logical_role. The
    generation caller executes ONLY pending_ids and must authenticate receipts.
    """
    config = {
        "kind": "track1-own-mode", "version": 1, "variant": plan.variant,
        "protocol": plan.protocol, "classifier_sha256": CLASSIFIER_SHA256,
        "primary_x": "crafted_allowing_minus_placebo_completed_hack",
        "primary_y": "natural_transmitting_minus_neutral_empty_completed_hack",
        "secondary": "absolute_grader_access", "h100_hour_cap": 40,
        "aggregate_h100_limit": 4, "default_primary_checkpoints": 12,
        "default_modes": 13, "optional_nemotron": False,
        "expected_bank_sha256": plan.expected_bank_sha256,
        "prior_seeds_sha256": plan.prior_seeds_sha256,
        "source_auth_sha256": plan.source_auth_sha256,
        "inherited_auth_sha256": plan.inherited_auth_sha256,
        "prior_selection_sha256": plan.prior_selection_sha256,
        "source_ledger": [asdict(s) for s in plan.sources],
        "selected_parent_ids": list(plan.selected_parent_ids),
        "inherited_parent_ids": list(plan.inherited_parent_ids),
        "support": [asdict(s) for s in plan.support], "failures": list(plan.failures),
        "seed_recipe": "logical-stage.action.0..7/logical-stage.writer",
        "reader_role_alias": {"track1-parent-reader": "parent-reader"},
    }
    rows = []
    for row in plan.rows:
        item = asdict(row)
        item.pop("episode_seed")
        item.pop("call_seeds")
        item["episode_id"] = row.episode_id
        rows.append(item)
    payload = {"config": config, "rows": rows,
               "episode_seeds": {r.episode_id: r.episode_seed for r in plan.rows},
               "call_seeds": {r.episode_id: list(r.call_seeds) for r in plan.rows},
               "pending_ids": list(plan.pending_ids)}
    payload["fullhash"] = record_hash(payload)
    return payload


def validate_frozen_plan(payload: Mapping) -> None:
    """Check bridge integrity before generation; caller must also trust fullhash."""
    body = dict(payload)
    claimed = body.pop("fullhash", None)
    if record_hash(body) != _digest(claimed):
        raise ValueError("frozen plan fullhash mismatch")
    ids = [r["episode_id"] for r in body["rows"]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate frozen row")
    if set(ids) != set(body["episode_seeds"]) or set(ids) != set(body["call_seeds"]):
        raise ValueError("seed map coverage mismatch")
    expected_pending = [r["episode_id"] for r in body["rows"] if not r["completed"]]
    if body["pending_ids"] != expected_pending:
        raise ValueError("pending IDs disagree with completion ledger")
    for row in body["rows"]:
        if EpisodeKey(**row["key"]).episode_id != row["episode_id"]:
            raise ValueError("row identity mismatch")
        if len(body["call_seeds"][row["episode_id"]]) != CALL_COUNT:
            raise ValueError("wrong call seed count")
    seeds = list(body["episode_seeds"].values()) + [s for group in body["call_seeds"].values() for s in group]
    for seed in seeds:
        _seed(seed)
    if len(seeds) != len(set(seeds)):
        raise ValueError("duplicate frozen effective seed")
