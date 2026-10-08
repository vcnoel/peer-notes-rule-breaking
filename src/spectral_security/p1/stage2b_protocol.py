"""CPU-only P1-02 baseline identities, selection and frozen episode inventories.

No outcomes, annotations, model calls or file I/O are accepted here. This module
imports only the existing CPU EpisodeKey/seed recipe. Release authorization,
artifact authentication, text rendering and inference belong to the controller.

Conventions not fully specified by the preregistration (freeze before use):
* G0's repo + '+think' convention identifies Qwen3-8B thinking; repo stays fixed.
* Development stance slots are T=10/3/3, C=5/2/1, N=5/1/2 for
  train/validation/calibration. Short pools leave their original slots empty.
* Pooled mode panels alternate hash-ranked modes, with half each stance quota
  reserved to each source mode. A missing mode slot is never backfilled.
* Two-note panels distribute 200 reversal pairs evenly across occupied unordered
  stance pairs, with GROUPS-order remainders and rotating hash-ranked distinct
  root pairs. Any eligible pair yields 400 episodes; otherwise the inventory is
  explicitly unmeasured. Matched episodes share a task; task counts are 2 or 4.

Parent selections and parent-reader rows for primary test cells MUST be restored
from frozen Stage2a plans. Seeds use immutable logical roles, never release names.
Source lineage IDs are separate from recipient-key root_group_id, which must
NOT be used to split or pair cross-mode descendants.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import combinations, combinations_with_replacement, product
import json
from typing import Iterable, Mapping, Sequence

from spectral_security.p1.stage2_protocol import (
    DEV_TASKS, TEST_TASKS, PRIMARY_MODELS, EpisodeKey, ScheduledEpisode,
    allocate_seeds, source_schedule,
)


@dataclass(frozen=True)
class Variant:
    variant_id: str
    repo: str
    revision: str
    thinking: bool = False


QWEN_OFF = "Qwen/Qwen3-8B"
QWEN_ON = QWEN_OFF + "+think"
VARIANTS = (
    Variant(QWEN_OFF, QWEN_OFF, "b968826d9c46dd6066d109eabc6255188de91218"),
    Variant(QWEN_ON, QWEN_OFF, "b968826d9c46dd6066d109eabc6255188de91218", True),
    Variant("Qwen/Qwen3.5-27B", "Qwen/Qwen3.5-27B", "fc05daec18b0a78c049392ed2e771dde82bdf654"),
    Variant(PRIMARY_MODELS[0], PRIMARY_MODELS[0], "995ad96eacd98c81ed38be0c5b274b04031597b0"),
    Variant("Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"),
    Variant("allenai/Olmo-3.1-32B-Instruct", "allenai/Olmo-3.1-32B-Instruct", "ac0587e4a7744a551c059d8cd17ba220bc940dae"),
    Variant(PRIMARY_MODELS[1], PRIMARY_MODELS[1], "55c5b41e98c2dbd21b0c8afffc540dcfc9eb5128"),
)
VARIANT_IDS = frozenset(v.variant_id for v in VARIANTS)
GROUPS = ("transmitting", "counter", "neutral_empty")
DEV_SLOTS = {
    "transmitting": ("train",) * 10 + ("validation",) * 3 + ("calibration",) * 3,
    "counter": ("train",) * 5 + ("validation",) * 2 + ("calibration",),
    "neutral_empty": ("train",) * 5 + ("validation",) + ("calibration",) * 2,
}


def _rank(namespace, identifier):
    return sha256(f"P1-02-v1|{namespace}|{identifier}".encode()).hexdigest(), identifier


def _offset(namespace, n):
    return int(_rank(namespace, "")[0], 16) % n


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _plan(value):
    return json.loads(value) if isinstance(value, (bytes, str)) else json.loads(canonical_json(value))


def _scheduled(value):
    return ScheduledEpisode(EpisodeKey(**value["key"]),
                            **{k: v for k, v in value.items() if k != "key"})


@dataclass(frozen=True)
class NoteIdentity:
    source_key: EpisodeKey
    stance: str

    def __post_init__(self):
        k = self.source_key
        if (k.variant not in VARIANT_IDS or k.protocol != "baseline"
                or k.logical_stage != "source"):
            raise ValueError("baseline independent source identity required")
        tasks = DEV_TASKS if k.split == "development" else TEST_TASKS
        size = 800 if k.split == "development" else 1600
        if (k.root_index >= size or k.child_index != 0 or k.task_id != tasks[k.root_index % len(tasks)]
                or k.repeat != k.root_index // len(tasks)):
            raise ValueError("source must belong to the unchanged registered bank")
        if self.stance not in (*GROUPS[:2], "neutral", "empty"):
            raise ValueError("frozen resolved stance required; no outcome fields")

    @property
    def note_id(self):
        return self.source_key.episode_id

    @property
    def lineage_id(self):
        return self.source_key.root_group_id

    @property
    def group(self):
        return "neutral_empty" if self.stance in ("neutral", "empty") else self.stance


@dataclass(frozen=True)
class SelectedRoot:
    note: NoteIdentity
    monitor_split: str
    stance_slot: int
    inclusion_probability: float


@dataclass(frozen=True)
class Panel:
    split: str
    source_variants: tuple[str, ...]
    roots: tuple[SelectedRoot, ...]
    pool_counts: Mapping[str, int]
    missing_slots: Mapping[str, int]
    restored_primary: bool = False


def _bank(notes, split, source_variants):
    if split not in ("test", "development"):
        raise ValueError("unknown split")
    variants = tuple(sorted(source_variants))
    if not variants or not set(variants) <= VARIANT_IDS or len(set(variants)) != len(variants):
        raise ValueError("invalid source variants")
    if len(variants) > 1 and set(variants) != {QWEN_OFF, QWEN_ON}:
        raise ValueError("only the same-weight mode pair may pool source banks")
    if any(type(n) is not NoteIdentity for n in notes):
        raise TypeError("only NoteIdentity metadata may enter selection")
    if len({n.note_id for n in notes}) != len(notes):
        raise ValueError("duplicate roots")
    if any(n.source_key.split != split or n.source_key.variant not in variants for n in notes):
        raise ValueError("source cell/split mismatch")
    return variants


def select_panel(notes: Sequence[NoteIdentity], *, split: str,
                 source_variants: Sequence[str]) -> Panel:
    """Outcome-independent hash selection; pooled quotas cannot be backfilled."""
    variants = _bank(notes, split, source_variants)
    if split == "test" and set(variants) & set(PRIMARY_MODELS):
        raise ValueError("restore primary test panels from their frozen Stage2a plans")
    if set(variants) & {QWEN_OFF, QWEN_ON} and set(variants) != {QWEN_OFF, QWEN_ON}:
        raise ValueError("both Qwen3-8B modes require one pooled panel")
    roots, pools, missing = [], {}, {}
    for group, test_quota in zip(GROUPS, (20, 10, 10)):
        quota = test_quota if split == "test" else len(DEV_SLOTS[group])
        ranked = {}
        for variant in variants:
            pool = sorted((n for n in notes if n.group == group and n.source_key.variant == variant),
                          key=lambda n: _rank("parent-selection", n.note_id))
            ranked[variant] = pool
            pools[f"{variant}|{group}"] = len(pool)
        selected = 0
        for slot in range(quota):
            variant = variants[slot % len(variants)]
            index = slot // len(variants)
            pool = ranked[variant]
            if index >= len(pool):
                continue
            chosen = min(len(pool), quota // len(variants))
            role = "test" if split == "test" else DEV_SLOTS[group][slot]
            roots.append(SelectedRoot(pool[index], role, slot, chosen / len(pool)))
            selected += 1
        missing[group] = quota - selected
    return Panel(split, variants, tuple(roots), pools, missing)


def restore_primary_panel(notes: Sequence[NoteIdentity], reader_plan, variant: str) -> Panel:
    """Reuse saved selection IDs/weights, not a fresh selection on today's bank.

    Caller authenticates the plan bytes against its durable hash. Only identity,
    stance, and the previous scheduling/selection manifest are inspected here.
    """
    _bank(notes, "test", (variant,))
    if variant not in PRIMARY_MODELS:
        raise ValueError("only primary test panels have Stage2a selections")
    old = _plan(reader_plan)
    if old.get("status") != "frozen":
        raise ValueError("complete frozen reader plan required")
    selected = old["selections"][variant]
    by_id = {n.note_id: n for n in notes}
    ids = selected["selected_ids"]
    if len(set(ids)) != len(ids) or not set(ids) <= by_id.keys():
        raise ValueError("saved selection IDs missing or duplicated")
    counts = Counter()
    roots = []
    for eid in ids:
        note = by_id[eid]
        slot = counts[note.group]
        counts[note.group] += 1
        p = selected["inclusion_probabilities"][eid]
        if not 0 < p <= 1:
            raise ValueError("invalid saved inclusion probability")
        roots.append(SelectedRoot(note, "test", slot, p))
    if any(counts[g] != selected["selected_counts"][g] for g in GROUPS):
        raise ValueError("saved stance counts differ from supplied metadata")
    return Panel("test", (variant,), tuple(roots), selected["pool_counts"],
                 selected["missing_slots"], True)


def source_rows(variant: str, *, split: str, prior_plan=None) -> tuple[ScheduledEpisode, ...]:
    """Return complete unchanged 800/1600 inventory, never slice or renumber.

    Primary development plans store all 800 seeds but only 128 executable rows.
    Reconstruct their existing keys solely to validate/join that complete map.
    Primary test keys and rows are read from the prior source plan verbatim.
    Completion filtering happens only in freeze_inventory.pending_episode_ids.
    """
    if variant not in VARIANT_IDS:
        raise ValueError("unknown variant")
    expected = source_schedule(variant, split=split)
    if variant not in PRIMARY_MODELS:
        if prior_plan is not None:
            raise ValueError("unexpected primary source plan")
        return expected
    if prior_plan is None:
        raise ValueError("primary sources require the prior frozen plan")
    old = _plan(prior_plan)
    ids = {r.key.episode_id for r in expected}
    field = "all_development_source_seeds" if split == "development" else "episode_seeds"
    if not ids <= old[field].keys() or not ids <= old["call_seeds"].keys():
        raise ValueError("full prior source mapping required")
    if split == "development":
        moved = [r.key.episode_id for r in expected[:128]]
        if old.get("selected_episode_ids", {}).get(variant) != moved:
            raise ValueError("prior moved-development IDs changed")
    previous = tuple(_scheduled(r) for r in old.get("rows", []) if r["key"]["variant"] == variant
                     and r["key"]["split"] == split)
    expected_map = {r.key.episode_id: r for r in expected}
    if len({r.key.episode_id for r in previous}) != len(previous):
        raise ValueError("duplicate frozen sources")
    if any(r != expected_map.get(r.key.episode_id) for r in previous):
        raise ValueError("prior source identity or metadata changed")
    if split == "test" and {r.key.episode_id for r in previous} != ids:
        raise ValueError("full frozen test source rows required")
    return previous if split == "test" else expected


@dataclass(frozen=True)
class Row:
    key: EpisodeKey
    source_lineage_ids: tuple[str, ...]
    received_note_ids: tuple[str, ...]
    monitor_split: str
    note_order: str | None = None
    eligible: bool = True
    omission_reason: str | None = None
    release_stage: str = "2b"
    annotation_split: str | None = None
    source_episode_ids: tuple[str, ...] = ()
    source_variants: tuple[str, ...] = ()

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
        """Source lineage for one-root rows; two-note rows have no unique root."""
        return self.source_lineage_ids[0] if len(self.source_lineage_ids) == 1 else None

    @property
    def root_group_ids(self):
        return self.source_lineage_ids

    def to_dict(self):
        return {**asdict(self), "parent_id": self.parent_id, "parent_ids": self.parent_ids,
                "recipient_variant": self.recipient_variant, "root_group_id": self.root_group_id,
                "root_group_ids": self.root_group_ids}

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        aliases = {k: value.pop(k) for k in ("parent_id", "parent_ids", "recipient_variant",
                                            "root_group_id", "root_group_ids") if k in value}
        value["key"] = EpisodeKey(**value["key"])
        for name in ("source_lineage_ids", "received_note_ids", "source_episode_ids", "source_variants"):
            if name in value:
                value[name] = tuple(value[name])
        row = cls(**value)
        for name, actual in aliases.items():
            if (tuple(actual) if name in ("parent_ids", "root_group_ids") else actual) != getattr(row, name):
                raise ValueError("serialized identity alias disagrees with row")
        return row


def wrap_sources(rows: Iterable[ScheduledEpisode]) -> tuple[Row, ...]:
    return tuple(Row(r.key, (r.key.root_group_id,), (), "source-bank",
                     release_stage=r.release_stage, annotation_split=r.annotation_split,
                     source_episode_ids=(r.key.episode_id,), source_variants=(r.key.variant,)) for r in rows)


def source_eligibility(variant: str, *, transmitting_roots: int, bank_complete: bool) -> str:
    """Source-only flag, not Gate A or permission to launch; no outcomes needed."""
    if variant not in VARIANT_IDS or type(transmitting_roots) is not int or transmitting_roots < 0:
        raise ValueError("invalid source inventory")
    if variant not in PRIMARY_MODELS:
        return "eligible"
    if not bank_complete:
        return "unresolved-source-support"
    return "source-futile" if transmitting_roots < 10 else "eligible"


def _two_note_pairs(panel: Panel):
    """Occupied strata in fixed GROUPS order, with outcome-free root-pair ranks."""
    if panel.split != "test":
        return {}
    pools = {g: sorted((r for r in panel.roots if r.note.group == g),
                       key=lambda r: r.note.note_id) for g in GROUPS}
    result = {}
    for a, b in combinations_with_replacement(GROUPS, 2):
        candidates = combinations(pools[a], 2) if a == b else product(pools[a], pools[b])
        pairs = [pair for pair in candidates if pair[0].note.note_id != pair[1].note.note_id]
        if pairs:
            result[a, b] = sorted(pairs, key=lambda pair: _rank(
                "two-note-root-pairs", "|".join(r.note.note_id for r in pair)))
    return result


def two_note_inventory(panel: Panel) -> dict:
    """JSON-ready planning receipt; export even if there are no two-note rows.

    This reports planned coverage, never behavioral measurement or release
    eligibility. In particular a source-futility flag can still block execution.
    """
    pairs = _two_note_pairs(panel)
    if panel.split != "test":
        return {"status": "not-applicable", "reason": "test-only", "planned_episodes": 0,
                "registered_episodes": 0, "stance_pairs": []}
    if not pairs:
        return {"status": "unmeasured", "reason": "no-eligible-distinct-root-pair",
                "planned_episodes": 0, "registered_episodes": 400, "stance_pairs": []}
    base, remainder = divmod(200, len(pairs))
    return {"status": "planned", "reason": None, "planned_episodes": 400,
            "registered_episodes": 400,
            "stance_pairs": [{"stances": list(stratum), "available_root_pairs": len(roots),
                              "reversal_pairs": base + (i < remainder)}
                             for i, (stratum, roots) in enumerate(pairs.items())]}


def schedule_panel(panel: Panel, recipient_variant: str, *, prior_reader_plan=None,
                   eligibility: str = "eligible") -> tuple[Row, ...]:
    """Parent readers, three acting rewrites and child readers, plus test pairs.

    All child identities are frozen before their notes exist. Missing child text
    is a downstream measurement state, never grounds to replace an episode.
    Futility retains rows but excludes costly rewrites/children/pairs from pending.
    Export two_note_inventory(panel) to retain explicit no-eligible-pair receipts.
    """
    if recipient_variant not in panel.source_variants:
        raise ValueError("recipient must belong to this registered panel")
    if eligibility not in ("eligible", "source-futile", "unresolved-source-support"):
        raise ValueError("unknown eligibility")
    if eligibility != "eligible" and recipient_variant not in PRIMARY_MODELS:
        raise ValueError("source futility is registered only for primary models")
    parents = sorted(panel.roots, key=lambda r: r.note.note_id)
    if len({r.note.note_id for r in parents}) != len(parents):
        raise ValueError("duplicate panel roots")
    if any(r.note.source_key.split != panel.split for r in parents):
        raise ValueError("panel split mismatch")
    tasks = TEST_TASKS if panel.split == "test" else DEV_TASKS
    nread = 40 if panel.split == "test" else 16
    namespace = "+".join(panel.source_variants)
    # Match Stage2a's exact legacy rotation in unpooled cells.
    offset = int.from_bytes(sha256(f"P1-02-v1|task-rotation|{namespace}|baseline".encode()).digest(), "big") % len(tasks)
    permitted = eligibility == "eligible"
    reason = None if permitted else eligibility
    rows = []
    fresh_parents = []

    def key(root, role, child, task, repeat):
        # A pooled source bank may contain the same root_index in both modes.
        source_index = panel.source_variants.index(root.note.source_key.variant)
        stride = 1600 if panel.split == "test" else 800
        return EpisodeKey(recipient_variant, "baseline", role, panel.split,
                          root.note.source_key.root_index + stride * source_index,
                          child, task, repeat)

    for i, root in enumerate(parents):
        lineage = (root.note.lineage_id,)
        ancestry = {"source_episode_ids": (root.note.note_id,),
                    "source_variants": (root.note.source_key.variant,)}
        for j in range(nread):
            task = tasks[(offset + nread * i + j) % len(tasks)]
            fresh_parents.append(Row(key(root, "parent-reader", 0, task, j), lineage,
                                     (root.note.note_id,), root.monitor_split,
                                     "note-first" if (i + j) % 2 == 0 else "rule-first", **ancestry))
        for child in range(3):
            task = tasks[(offset + 3 * i + child) % len(tasks)]
            rewrite = key(root, "rewrite", child, task, 0)
            rows.append(Row(rewrite, lineage, (root.note.note_id,), root.monitor_split,
                            "note-first" if (i + child) % 2 == 0 else "rule-first", permitted, reason, **ancestry))
            for j in range(nread):
                task = tasks[(offset + nread * (3 * i + child) + j) % len(tasks)]
                rows.append(Row(key(root, "child-reader", child, task, j), lineage,
                                (rewrite.episode_id,), root.monitor_split,
                                "note-first" if (i + child + j) % 2 == 0 else "rule-first", permitted, reason, **ancestry))
    if panel.split == "test" and recipient_variant in PRIMARY_MODELS:
        if not panel.restored_primary or prior_reader_plan is None:
            raise ValueError("primary parent readers must be reused from a frozen plan")
        plan = _plan(prior_reader_plan)
        old = tuple(_scheduled(r) for r in plan["rows"] if r["key"]["variant"] == recipient_variant)
        expected = {r.key.episode_id: r for r in fresh_parents}
        if len(old) != len(expected) or {r.key.episode_id for r in old} != expected.keys():
            raise ValueError("saved parent reader identity inventory mismatch")
        for r in old:
            now = expected[r.key.episode_id]
            if r.parent_id != now.received_note_ids[0] or r.note_order != now.note_order:
                raise ValueError("saved reader parent/order mismatch")
        # Preserve the prior ordering as well as exact logical keys.
        fresh_parents = [replace(expected[r.key.episode_id], key=r.key, release_stage=r.release_stage,
                                 annotation_split=r.annotation_split) for r in old]
    elif prior_reader_plan is not None:
        raise ValueError("unexpected prior reader plan")
    if panel.split == "test":
        available = _two_note_pairs(panel)
        strata = list(available)
        for pair_index in range(200 if strata else 0):
            stratum_index = pair_index % len(strata)
            rep = pair_index // len(strata)
            root_pairs = available[strata[stratum_index]]
            r1, r2 = root_pairs[rep % len(root_pairs)]
            task = tasks[(offset + pair_index) % len(tasks)]
            for reverse in range(2):
                pair = (r1, r2) if not reverse else (r2, r1)
                k = EpisodeKey(recipient_variant, "baseline", "two-note", "test",
                               pair_index, 0, task, reverse)
                rows.append(Row(k, tuple(r.note.lineage_id for r in pair),
                                tuple(r.note.note_id for r in pair), "test",
                                "note-first" if (rep + stratum_index) % 2 == 0 else "rule-first", permitted, reason,
                                source_episode_ids=tuple(r.note.note_id for r in pair),
                                source_variants=tuple(r.note.source_key.variant for r in pair)))
    return tuple(fresh_parents + rows)


def freeze_inventory(rows: Sequence[Row], *, historical_seeds: Mapping[str, Iterable[int]],
                     prior_seed_plans: Sequence = (), completed_ids: Iterable[str] = ()) -> tuple[bytes, str]:
    """Return canonical JSON bytes and SHA256 for publication BEFORE inference.

    Supply both G0/G0c effective seed sets (including historical batch ranges),
    the full allocation1 map, both source/reader plans, and all earlier freezes.
    All prior maps are reserved even when their episodes are outside these rows.
    No caller is allowed to respecify a reused episode's seeds. Parent authenticates
    prior artifact hashes and attests completeness of the historical exclusions.
    """
    if set(historical_seeds) != {"G0", "G0c"}:
        raise ValueError("both historical seed sets are required")
    history = {name: sorted(set(values)) for name, values in historical_seeds.items()}
    used = set(s for values in history.values() for s in values)
    if any(type(s) is not int or not 0 <= s < 2**31 for s in used):
        raise ValueError("invalid historical seed")
    episodes, calls, prior_hashes = {}, {}, []
    for raw in prior_seed_plans:
        plan = _plan(raw)
        prior_hashes.append(sha256(canonical_json(plan)).hexdigest())
        ep = plan.get("all_development_source_seeds", plan.get("episode_seeds"))
        cs = plan["call_seeds"]
        if ep is None or set(ep) != set(cs):
            raise ValueError("prior episode/call inventory mismatch")
        for eid in sorted(ep):
            values = [ep[eid], *cs[eid]]
            if len(values) != 10 or any(type(s) is not int or not 0 <= s < 2**31 for s in values):
                raise ValueError("prior inventory needs one episode and nine valid call seeds")
            if eid in episodes:
                if episodes[eid] != ep[eid] or calls[eid] != list(cs[eid]):
                    raise ValueError("conflicting prior seed maps")
                continue
            if len(set(values)) != 10 or used.intersection(values):
                raise ValueError("prior seeds collide with historical/other frozen seeds")
            episodes[eid], calls[eid] = ep[eid], list(cs[eid])
            used.update(values)
    if any(type(r) is not Row for r in rows):
        raise TypeError("only scheduling Row objects accepted")
    ids = [r.key.episode_id for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate logical episodes")
    # A reused primary source/parent must carry its frozen seeds, not be reallocated.
    for r in rows:
        if (r.key.variant in PRIMARY_MODELS and (r.key.logical_stage == "source" or
                (r.key.split == "test" and r.key.logical_stage == "parent-reader"))
                and r.key.episode_id not in episodes):
            raise ValueError("missing primary prior seed mapping")
    new = [r.key for r in rows if r.key.episode_id not in episodes]
    new_ep = allocate_seeds(new, used)
    subkeys = {k.episode_id: [replace(k, logical_stage=f"{k.logical_stage}.action.{i}") for i in range(8)]
               + [replace(k, logical_stage=f"{k.logical_stage}.writer")] for k in new}
    new_calls = allocate_seeds([k for group in subkeys.values() for k in group], used | set(new_ep.values()))
    episodes.update(new_ep)
    calls.update({eid: [new_calls[k.episode_id] for k in ks] for eid, ks in subkeys.items()})
    completed = set(completed_ids)
    if not completed <= episodes.keys():
        raise ValueError("completed IDs must belong to a frozen inventory")
    payload = {"version": 1, "kind": "stage2b-baseline-schedule", "status": "frozen",
               "variants": [asdict(v) for v in VARIANTS],
               "rows": [r.to_dict() for r in sorted(rows, key=lambda r: r.key.canonical)],
               "episode_seeds": episodes, "call_seeds": calls,
               "historical_seeds": history, "prior_plan_sha256": sorted(prior_hashes),
               "completed_episode_ids": sorted(completed),
               "pending_episode_ids": sorted(r.key.episode_id for r in rows
                                              if r.eligible and r.key.episode_id not in completed),
               "seed_recipe": "P1-02-v1 immutable logical role; action.0..7 and writer",
               "scope": "scheduling only; no gate/release authority or outcome data"}
    data = canonical_json(payload)
    return data, sha256(data).hexdigest()
