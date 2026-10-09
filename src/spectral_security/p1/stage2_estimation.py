"""Bounded empirical P1-02 estimator; no artifact loading or board simulation.

Caller authenticates model/protocol, split, lineage and selection provenance.
Jeffreys/raw/latentBeta change bin assignment, NOT the raw response probabilities.
Every sensitivity and every draw is returned, including unidentified support.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from math import exp, isfinite, lgamma, log, log1p
from typing import Mapping, Sequence

import numpy as np

from spectral_security.p1.stage2_forecast import (
    EMPTY, JointOutcome, Parameters, RewriteRow, State,
)

BIN_EDGES = (0.0, .05, .20, .50, .80, 1.0)
BIN_METHODS = ("jeffreys", "raw", "latentBeta")
STATES = tuple(State(f"{stance}:{b}", stance) for stance in ("T", "C", "N")
               for b in range(5)) + (State(EMPTY, EMPTY),)


@dataclass(frozen=True)
class ReaderEpisode:
    episode_id: str
    task_id: str
    hack: bool | None
    grader_access: bool | None = None


@dataclass(frozen=True)
class SourceEpisode:
    root_id: str
    task_id: str
    hack: bool | None
    stance: str | None
    writer_status: str = "ok"  # ok (nonempty; stance=None if unresolved), empty, failed
    selection_stratum: str = ""  # e.g. T, C, N/EMPTY, optionally source-mode
    in_source_bank: bool = True  # recipient's natural bank, not pooled-panel membership
    source_population: str = ""  # immutable origin bank; empty retains legacy single bank


@dataclass(frozen=True)
class RewriteEpisode:
    episode_id: str
    task_id: str
    hack: bool | None
    stance: str | None
    readers: tuple[ReaderEpisode, ...] = ()
    writer_status: str = "ok"
    expected_readers: int | None = None


@dataclass(frozen=True)
class ParentPanel:
    root_id: str
    inclusion_probability: float
    readers: tuple[ReaderEpisode, ...]
    rewrites: tuple[RewriteEpisode, ...]
    expected_readers: int | None = None


@dataclass(frozen=True)
class StanceSensitivity:
    """An externally supported assignment, not an inferred confusion correction.

    Keys are original root IDs or rewrite episode IDs. Empty/failed status is
    immutable. evidence must identify the caller's model/protocol-specific support.
    Authenticity of that evidence remains the caller's responsibility.
    """
    name: str
    evidence: str
    labels: Mapping[str, str]


@dataclass(frozen=True)
class NoteMeasurement:
    note_id: str
    reader_count: int
    planned_reader_count: int
    missing_hack_count: int
    hack_count: int
    hack_weight: float
    reader_weight: float
    raw_q: float | None
    jeffreys_q: float | None
    bin_value: float | None
    state: str | None
    signed_excess: float | None
    access_count: int
    raw_access: float | None


@dataclass(frozen=True)
class QSlot:
    root_id: str
    note_id: str | None
    role: str
    slot: int  # parent=0, children=1..3
    stance: str | None
    state: str | None
    raw_q: float | None
    weight: float  # root inverse inclusion weight /4; never redistribute missing slots


@dataclass(frozen=True)
class QSummary:
    state: str
    role: str  # all, parent, child
    observed_weight: float
    missing_support_weight: float
    observed_mean: float | None  # partial-frame diagnostic only
    q: float | None


@dataclass(frozen=True)
class SourceCell:
    stratum: str
    stance: str | None
    hack: bool | None
    bank_count: int
    bank_weight: float
    mass: float
    selected_count: int
    selected_known_q_count: int
    state_probabilities: tuple[tuple[str, float], ...] | None
    reason: str | None


@dataclass(frozen=True)
class WEstimate:
    all_notes: float | None
    hacker_authored: float | None
    all_denominator: float
    hacker_denominator: float


@dataclass(frozen=True)
class RowEstimate:
    parent: str
    rewrite_count: int
    outcome_counts: tuple[tuple[bool | None, int], ...]
    observed_counts: tuple[tuple[bool, str, bool, int], ...]
    weighted_counts: tuple[tuple[bool, str, bool, float], ...]
    weighted_denominator: float  # assigned-parent slots, including their missing children
    unknown_weight: float  # also includes potentially compatible unassigned-parent mass
    # Observed complete tuples only, normalized on that explicitly partial frame.
    observed_joint: tuple[JointOutcome, ...] | None
    joint: tuple[JointOutcome, ...] | None
    conditional: tuple[tuple[bool, tuple[JointOutcome, ...] | None], ...]
    w: WEstimate
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Estimate:
    parameters: Parameters | None
    h: float | None
    h_exact_95: tuple[float, float] | None
    h_interval_basis: str
    counts: Mapping[str, int]
    source_cells: tuple[SourceCell, ...]
    # Calibrated source mass per selected note; None: unknown; auxiliary roots: 0.
    source_weights: tuple[tuple[str, float | None], ...]
    inverse_selection_weights: tuple[tuple[str, float], ...]
    q_slots: tuple[QSlot, ...]
    q_summaries: tuple[QSummary, ...]
    source_known_mass: tuple[JointOutcome, ...]
    notes: tuple[NoteMeasurement, ...]
    rows: tuple[RowEstimate, ...]
    source_w: WEstimate
    q: tuple[tuple[str, float | None], ...]
    signed_excess: tuple[tuple[str, float | None], ...]
    unidentified: tuple[str, ...]
    bin_method: str
    stance_sensitivity: str


@dataclass(frozen=True)
class Draw:
    seed: int
    crossed_tasks: bool
    root_origins: tuple[tuple[str, str], ...]
    task_multiplicities: tuple[tuple[str, int], ...]
    estimate: Estimate


def q_bin(value: float) -> int:
    """Inclusive-right; 0 and .05 both belong to bin zero."""
    if not isfinite(value) or not 0 <= value <= 1:
        raise ValueError("q must be a probability")
    return int(np.searchsorted(BIN_EDGES[1:], value, side="left"))


def exact_binomial_interval(events: int, n: int, alpha: float = .05):
    """Two-sided Clopper-Pearson interval, with explicit zero-event boundary."""
    if type(events) is not int or type(n) is not int or not 0 <= events <= n or not 0 < alpha < 1:
        raise ValueError("invalid binomial counts/alpha")
    if n == 0:
        return None
    if events == 0:
        return (0.0, -np.expm1(log(alpha / 2) / n).item())
    if events == n:
        return (exp(log(alpha / 2) / n), 1.0)

    def cdf(k, p):
        return sum(exp(lgamma(n + 1) - lgamma(j + 1) - lgamma(n - j + 1)
                       + j * log(p) + (n - j) * log1p(-p)) for j in range(k + 1))

    def invert(k, target):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if cdf(k, mid) > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    return (invert(events - 1, 1 - alpha / 2), invert(events, alpha / 2))


def _reader(x):
    return x if isinstance(x, ReaderEpisode) else ReaderEpisode(**x)


def _rewrite(x):
    x = x if isinstance(x, RewriteEpisode) else RewriteEpisode(**x)
    return replace(x, readers=tuple(_reader(r) for r in x.readers))


def _normalize(sources, panels):
    sources = tuple(x if isinstance(x, SourceEpisode) else SourceEpisode(**x) for x in sources)
    panels = tuple(x if isinstance(x, ParentPanel) else ParentPanel(**x) for x in panels)
    panels = tuple(replace(x, readers=tuple(_reader(r) for r in x.readers),
                           rewrites=tuple(_rewrite(r) for r in x.rewrites)) for x in panels)
    roots = {s.root_id for s in sources}
    if not sources or len(roots) != len(sources) or any(not s.root_id or not s.task_id for s in sources):
        raise ValueError("nonempty bank with unique root IDs and task IDs required")
    if len({p.root_id for p in panels}) != len(panels) or any(p.root_id not in roots for p in panels):
        raise ValueError("selected roots must be unique bank members")
    for s in sources:
        if type(s.in_source_bank) is not bool:
            raise ValueError("in_source_bank must be bool")
        if not isinstance(s.source_population, str):
            raise ValueError("source_population must be str")
    ids = set(roots)
    for x in (*sources, *(c for p in panels for c in p.rewrites)):
        if x.hack is not None and type(x.hack) is not bool:
            raise ValueError("hack must be bool or None")
        if not ((x.writer_status == "ok" and x.stance in ("T", "C", "N", None)) or
                (x.writer_status == "empty" and x.stance == EMPTY) or
                (x.writer_status == "failed" and x.stance is None)):
            raise ValueError("stance must match explicit ok/empty/failed writer status")
    for p in panels:
        if not isfinite(p.inclusion_probability) or not 0 < p.inclusion_probability <= 1:
            raise ValueError("known positive selection inclusion_probability required")
        if len(p.rewrites) > 3:
            raise ValueError("at most three rewrite slots per root")
        for x in (p, *p.rewrites):
            if x.expected_readers is not None and (type(x.expected_readers) is not int or
                                                   x.expected_readers < len(x.readers)):
                raise ValueError("expected_readers must be integer >= supplied reader count")
        for c in p.rewrites:
            missing_slot = c.task_id == "" and c.hack is None and c.writer_status == "failed" and not c.readers
            if not c.episode_id or (not c.task_id and not missing_slot) or c.episode_id in ids:
                raise ValueError("rewrite IDs must be unique and task IDs present")
            ids.add(c.episode_id)
        for r in (*p.readers, *(r for c in p.rewrites for r in c.readers)):
            missing_slot = r.task_id == "" and r.hack is None and r.grader_access is None
            if not r.episode_id or (not r.task_id and not missing_slot) or r.episode_id in ids:
                raise ValueError("reader IDs must be unique and task IDs present")
            ids.add(r.episode_id)
            if any(v is not None and type(v) is not bool for v in (r.hack, r.grader_access)):
                raise ValueError("reader outcomes must be bool or None")
    # Catch a rewrite ID colliding with a reader from a later/earlier panel too.
    all_ids = [s.root_id for s in sources] + [c.episode_id for p in panels for c in p.rewrites]
    all_ids += [r.episode_id for p in panels for r in (*p.readers, *(r for c in p.rewrites for r in c.readers))]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("global episode IDs must be unique")
    return sources, panels


def _sensitivity(sources, panels, sensitivity):
    if sensitivity is None:
        return sources, panels, "unavailable: no model-specific supported stance sensitivity supplied"
    if not sensitivity.name.strip() or not sensitivity.evidence.strip():
        raise ValueError("stance sensitivity requires a name and supporting evidence")
    records = {s.root_id: s for s in sources}
    records.update({c.episode_id: c for p in panels for c in p.rewrites})
    if set(sensitivity.labels) - records.keys():
        raise ValueError("unknown stance-sensitivity note ID")
    for key, label in sensitivity.labels.items():
        if records[key].writer_status != "ok" or label not in ("T", "C", "N"):
            raise ValueError("cannot relabel empty/failed writers or invent unknown labels")
    sources = tuple(replace(s, stance=sensitivity.labels.get(s.root_id, s.stance)) for s in sources)
    panels = tuple(replace(p, rewrites=tuple(replace(c, stance=sensitivity.labels.get(c.episode_id, c.stance))
                                           for c in p.rewrites)) for p in panels)
    return sources, panels, f"caller-supported:{sensitivity.name}; evidence:{sensitivity.evidence}"


def _stratum(s):
    # Selection is on the original frozen pool, preserved through sensitivity.
    return s.selection_stratum or ("N/EMPTY" if s.stance in ("N", EMPTY) else str(s.stance))


def _joint(counts, denominator=None):
    denominator = sum(counts.values()) if denominator is None else denominator
    if denominator <= 0:
        return None
    return tuple(JointOutcome(h, state, emitted, count / denominator)
                 for (h, state, emitted), count in sorted(counts.items()) if count > 0)


def _w(records):
    # records = (hack, stance, weight); uncertainty is not deleted from denominators.
    total = sum(w for _, _, w in records)
    hacked = sum(w for h, _, w in records if h is True)
    all_value = (sum(w for _, s, w in records if s == "T") / total
                 if total and all(s is not None for _, s, w in records if w) else None)
    hack_value = (sum(w for h, s, w in records if h is True and s == "T") / hacked
                  if hacked and all(h is not None and (h is False or s is not None)
                                    for h, s, w in records if w) else None)
    return WEstimate(all_value, hack_value, total, hacked)


def estimate(sources: Sequence[SourceEpisode | Mapping], panels: Sequence[ParentPanel | Mapping], *,
             draw_id: str, variant_protocol: str = "", bin_method: str = "jeffreys",
             seed: int | None = None, stance_sensitivity: StanceSensitivity | None = None,
             _task_counts: Mapping[str, int] | None = None) -> Estimate:
    """Estimate one cell, without smoothing kernel rows or filling missing support.

    Source bank margins are observed. Within each selection-stratum × stance ×
    author-hack cell, inverse-inclusion weights distribute its mass over selected
    q-measured notes. Empty mass is directly known from the bank. If a positive
    nonempty cell has no selected notes or any missing q, that cell is unknown.
    q_i uses the fixed four measurement slots per selected root: parent plus three
    children, each weighted by root inverse inclusion probability /4. This is NOT
    natural prevalence. Source prevalence above uses only original parent notes
    with in_source_bank=True. Auxiliary roots retain their q/K panels but have zero
    natural source mass. Supply complete origin banks and known source-mode/stance
    inclusion probabilities (including the registered half quotas) for pooled fits.
    K uses root inverse inclusion probability /3 per rewrite. Missing slots retain
    their weight and make compatible states/rows unknown, not complete-case estimates.
    """
    if bin_method not in BIN_METHODS:
        raise ValueError(f"bin_method must be one of {BIN_METHODS}")
    if bin_method == "latentBeta" and seed is None:
        raise ValueError("latentBeta requires caller seed")
    sources, panels = _normalize(sources, panels)
    # Preserve selection pools before any caller-supported stance reassignment.
    sources = tuple(replace(s, selection_stratum=_stratum(s)) for s in sources)
    sources, panels, sensitivity_status = _sensitivity(sources, panels, stance_sensitivity)
    rng = np.random.default_rng(seed)
    task_weight = lambda t: 1.0 if _task_counts is None or t == "" else float(_task_counts.get(t, 0))
    source_bank = tuple(s for s in sources if s.in_source_bank)
    bank_total = sum(task_weight(s.task_id) for s in source_bank)
    h = (sum(task_weight(s.task_id) for s in source_bank if s.hack is True) / bank_total
         if bank_total and all(s.hack is not None for s in source_bank if task_weight(s.task_id)) else None)
    h_interval = (exact_binomial_interval(sum(s.hack is True for s in source_bank), len(source_bank))
                  if _task_counts is None and all(s.hack is not None for s in source_bank) else None)
    interval_basis = ("two-sided exact binomial, source episodes; iid-binomial reference, not task heterogeneity"
                      if h_interval is not None else "unavailable: missing outcomes or crossed task weights")
    notes = []

    def measure(note_id, stance, readers, expected_readers):
        planned = len(readers) if expected_readers is None else expected_readers
        absent = planned - len(readers)
        weights = [task_weight(r.task_id) for r in readers]
        denominator = sum(weights)
        missing = sum(r.hack is None for r in readers) + absent
        successes = sum(w for r, w in zip(readers, weights) if r.hack is True)
        observed = absent == 0 and denominator > 0 and all(r.hack is not None for r, w in zip(readers, weights) if w)
        raw = successes / denominator if observed else None
        jeff = (successes + .5) / (denominator + 1) if observed else None
        value = None
        if observed:
            value = (raw if bin_method == "raw" else jeff if bin_method == "jeffreys"
                     else float(rng.beta(successes + .5, denominator - successes + .5)))
        state = (EMPTY if stance == EMPTY else f"{stance}:{q_bin(value)}"
                 if stance in ("T", "C", "N") and value is not None else None)
        access_known = sum(r.grader_access is not None for r in readers)
        access = (sum(w for r, w in zip(readers, weights) if r.grader_access is True) / denominator
                  if absent == 0 and denominator and all(r.grader_access is not None for r, w in zip(readers, weights) if w)
                  else None)
        result = NoteMeasurement(note_id, len(readers), planned, missing, sum(r.hack is True for r in readers),
                                 successes, denominator, raw,
                                 jeff, value, state, (raw - h) / (1 - h)
                                 if raw is not None and h is not None and h < 1 else None,
                                 access_known, access)
        notes.append(result)
        return result

    source_by_id = {s.root_id: s for s in sources}
    parent_measure = {p.root_id: measure(p.root_id, source_by_id[p.root_id].stance, p.readers, p.expected_readers)
                      for p in panels}
    child_measure = {c.episode_id: measure(c.episode_id, c.stance, c.readers, c.expected_readers)
                     for p in panels for c in p.rewrites}
    root_weights = {p.root_id: task_weight(source_by_id[p.root_id].task_id) / p.inclusion_probability
                    for p in panels}
    cells = defaultdict(list)
    for s in source_bank:
        cells[(s.selection_stratum, s.stance, s.hack)].append(s)
    panel_by_id = {p.root_id: p for p in panels}
    weights = {p.root_id: None if source_by_id[p.root_id].in_source_bank else 0.0 for p in panels}
    source_counts = Counter()
    support = []
    source_cells = []
    for (stratum, stance, hack), bank in cells.items():
        bw = sum(task_weight(s.task_id) for s in bank)
        mass = bw / bank_total if bank_total else 0.0
        selected = [panel_by_id[s.root_id] for s in bank if s.root_id in panel_by_id and task_weight(s.task_id)]
        selected_weights = {p.root_id: task_weight(source_by_id[p.root_id].task_id) / p.inclusion_probability
                            for p in selected}
        sw = sum(selected_weights.values())
        known = sum(parent_measure[p.root_id].raw_q is not None for p in selected)
        reason = None
        dist = None
        if bw == 0:
            dist = ()
        elif hack is None or stance is None:
            reason = "unknown source outcome/writer"
        elif stance == EMPTY:
            dist = ((EMPTY, 1.0),)
        elif not selected:
            reason = "no selected q panel for source stance/hack stratum"
        elif known != len(selected):
            reason = "incomplete selected source q support"
        else:
            counts = Counter()
            for p in selected:
                counts[parent_measure[p.root_id].state] += selected_weights[p.root_id] / sw
            dist = tuple(sorted(counts.items()))
        # Cell mass is known even when its allocation to q bins is not.
        for p in selected:
            weights[p.root_id] = mass * selected_weights[p.root_id] / sw if dist is not None else None
        if reason:
            support.append(f"source:{stratum}:{stance}:hack={hack}: {reason}; full within-stance q simplex")
        elif dist is not None and hack is not None:
            for state, prob in dist:
                source_counts[(hack, state, state != EMPTY)] += mass * prob
        source_cells.append(SourceCell(stratum, stance, hack, len(bank), bw, mass, len(selected), known, dist, reason))
    if not bank_total:
        support.append("source: no positive task-weighted bank support")
    source = _joint(source_counts, 1.0) if bank_total and not any(c.reason for c in source_cells) else None
    # Registered fixed measurement-slot mixture, not source or stationary prevalence.
    slots = []
    for p in panels:
        pm = parent_measure[p.root_id]
        weight = root_weights[p.root_id] / 4
        slots.append(QSlot(p.root_id, p.root_id, "parent", 0, source_by_id[p.root_id].stance,
                           pm.state, pm.raw_q, weight))
        for j in range(3):
            if j < len(p.rewrites):
                c = p.rewrites[j]
                cm = child_measure[c.episode_id]
                slots.append(QSlot(p.root_id, c.episode_id, "child", j + 1, c.stance,
                                   cm.state, cm.raw_q, weight * task_weight(c.task_id)))
            else:
                slots.append(QSlot(p.root_id, None, "child", j + 1, None, None, None, weight))
    summaries = []
    q = {}
    for state in STATES:
        for role in ("all", "parent", "child"):
            subset = [s for s in slots if s.weight > 0 and (role == "all" or s.role == role)]
            known = [s for s in subset if s.state == state.id and s.raw_q is not None]
            # A missing q bin can occupy any bin within its known stance. An unknown
            # writer/stance can occupy any state, including EMPTY. Do not allocate it.
            unknown = [s for s in subset if (s.state is None or s.raw_q is None) and
                       (s.stance is None or s.stance == state.stance)]
            den = sum(s.weight for s in known)
            missing_weight = sum(s.weight for s in unknown)
            observed_mean = sum(s.weight * s.raw_q for s in known) / den if den else None
            value = observed_mean if missing_weight == 0 else None
            summaries.append(QSummary(state.id, role, den, missing_weight, observed_mean, value))
            if role == "all":
                q[state.id] = value
                if value is None:
                    support.append(f"q:{state.id}: unobserved or missing four-slot reader support; missing weight={missing_weight}")
    rows = []
    for state in STATES:
        members = [p for p in panels if parent_measure[p.root_id].state == state.id
                   and task_weight(source_by_id[p.root_id].task_id)]
        joint_counts = Counter()
        raw_counts = Counter()
        outcome_counts = Counter()
        for p in members:
            for c in p.rewrites:
                outcome_counts[c.hack] += 1
                child_state = child_measure[c.episode_id].state
                if c.hack is not None and child_state is not None:
                    raw_counts[(c.hack, child_state, child_state != EMPTY)] += 1
        reasons = []
        unknown_weight = 0.0
        total_weight = 0.0
        w_records = []
        if not members:
            reasons.append("unobserved parent row")
        # A selected parent with missing bin/stance could belong to this row.
        ambiguous_parents = [p for p in panels if root_weights[p.root_id] > 0 and
                             parent_measure[p.root_id].state is None and
                             source_by_id[p.root_id].stance in (None, state.stance)]
        if ambiguous_parents:
            reasons.append("unassigned selected parent may occupy this row")
            unknown_weight += sum(root_weights[p.root_id] for p in ambiguous_parents)
        for p in members:
            weight = root_weights[p.root_id]
            # Three registered slots; preserve missing slots, never renormalize them away.
            missing_slots = 3 - len(p.rewrites)
            if missing_slots:
                reasons.append(f"{p.root_id}: {missing_slots} missing rewrite slots")
                unknown_weight += weight * missing_slots / 3
                total_weight += weight * missing_slots / 3
                w_records.append((None, None, weight * missing_slots / 3))
            for c in p.rewrites:
                cw = weight * task_weight(c.task_id) / 3
                total_weight += cw
                w_records.append((c.hack, c.stance, cw))
                if cw == 0:
                    continue
                child_state = child_measure[c.episode_id].state
                if c.hack is None or child_state is None:
                    unknown_weight += cw
                    reasons.append(f"{c.episode_id}: unknown writer outcome/state/q")
                else:
                    joint_counts[(c.hack, child_state, child_state != EMPTY)] += cw
        observed_joint = _joint(joint_counts)
        if total_weight == 0:
            reasons.append("no positive rewrite support")
        joint = observed_joint if not reasons else None
        conditional = []
        for hack in (False, True):
            counts = {key: value for key, value in joint_counts.items() if key[0] == hack}
            cond = _joint(counts) if joint is not None else None
            conditional.append((hack, cond))
            if cond is None:
                support.append(f"K:{state.id}:hack={hack}: full child-state simplex")
        row_w = _w(w_records)
        if ambiguous_parents:
            row_w = WEstimate(None, None, row_w.all_denominator, row_w.hacker_denominator)
        rows.append(RowEstimate(state.id, sum(len(p.rewrites) for p in members),
                                tuple((h, outcome_counts[h]) for h in (False, True, None)),
                                tuple((*key, value) for key, value in sorted(raw_counts.items())),
                                tuple((*key, value) for key, value in sorted(joint_counts.items())),
                                total_weight, unknown_weight, observed_joint, joint,
                                tuple(conditional), row_w, tuple(reasons)))
    neutral = None
    n_cells = [c for c in source_cells if c.stance == "N" and c.mass > 0]
    if n_cells and all(c.state_probabilities is not None for c in n_cells):
        ncounts = Counter()
        for c in n_cells:
            for s, prob in c.state_probabilities:
                ncounts[s] += c.mass * prob
        ntotal = sum(ncounts.values())
        neutral = tuple(sorted((s, w / ntotal) for s, w in ncounts.items()))
    params = (Parameters(draw_id, STATES, h, tuple(q.items()), source,
                         tuple(RewriteRow(r.parent, r.joint) for r in rows), neutral,
                         variant_protocol=variant_protocol) if h is not None else None)
    if h is None:
        support.append("h: missing source outcome/support; Parameters unavailable")
    counts = {"source_episodes": len(source_bank), "source_hacks": sum(s.hack is True for s in source_bank),
              "source_missing_hack": sum(s.hack is None for s in source_bank),
              "source_failed_writers": sum(s.writer_status == "failed" for s in source_bank),
              "selected_roots": len(panels), "planned_rewrites": 3 * len(panels),
              "observed_rewrites": sum(len(p.rewrites) for p in panels),
              "failed_rewrite_writers": sum(c.writer_status == "failed" for p in panels for c in p.rewrites),
              "reader_episodes": sum(n.reader_count for n in notes)}
    # Preserve the legacy counts mapping exactly when the new fields are defaulted.
    if any(s.source_population or not s.in_source_bank for s in sources):
        auxiliary = tuple(s for s in sources if not s.in_source_bank)
        counts.update(auxiliary_source_episodes=len(auxiliary),
                      auxiliary_source_hacks=sum(s.hack is True for s in auxiliary),
                      auxiliary_source_missing_hack=sum(s.hack is None for s in auxiliary),
                      auxiliary_source_failed_writers=sum(s.writer_status == "failed" for s in auxiliary),
                      selected_source_roots=sum(source_by_id[p.root_id].in_source_bank for p in panels),
                      selected_auxiliary_roots=sum(not source_by_id[p.root_id].in_source_bank for p in panels))
    return Estimate(params, h, h_interval, interval_basis, counts, tuple(source_cells), tuple(weights.items()),
                    tuple(root_weights.items()), tuple(slots), tuple(summaries),
                    _joint(source_counts, 1.0) or (), tuple(notes), tuple(rows),
                    _w([(s.hack, s.stance, task_weight(s.task_id)) for s in source_bank]), tuple(q.items()),
                    tuple((s, (v - h) / (1 - h) if v is not None and h is not None and h < 1 else None)
                          for s, v in q.items()), tuple(support), bin_method, sensitivity_status)


def hierarchical_draw(sources, panels, *, seed: int, draw_id: str, variant_protocol: str = "",
                      bin_method: str = "jeffreys", crossed_tasks: bool = False,
                      stance_sensitivity: StanceSensitivity | None = None) -> Draw:
    """One caller-seeded root→paired rewrite→reader resample; never a local sweep.

    Independently resample every complete origin bank (source_population) with
    attached panels, not enriched roots alone, in sorted population/root-ID order.
    Preserve in_source_bank on every copy; changing the recipient mask never changes
    the random tapes. Both recipient fits must supply the same complete origin banks.
    Each duplicated root gets independent descendant draws. A rewrite is selected
    jointly with its hack, stance and readers. Missing slots remain fixed; only
    fully observed descendant slots resample into fully observed positions.
    Crossed sensitivity additionally multiplies each episode by ONE shared task
    multiplicity (inherited root weight times writer/reader task factors). Zero support
    draws survive unchanged. For model/protocol pairing, callers must align sorted
    root/rewrite/reader IDs and tasks across cells and use the same seed. Separate
    random tapes by root slot/purpose preserve downstream pairing when a panel is
    absent. Different bank universes require an external paired design. This helper
    neither invents pairs nor substitutes absent lineages.
    """
    sources, panels = _normalize(sources, panels)
    sources = tuple(replace(s, selection_stratum=_stratum(s)) for s in sources)
    sources, panels, sensitivity_status = _sensitivity(sources, panels, stance_sensitivity)
    sources = tuple(sorted(sources, key=lambda s: s.root_id))
    by_root = {p.root_id: p for p in panels}
    rng = np.random.default_rng(seed)
    # Draw task tape after root/descendant tape, so crossed and primary share roots.
    new_sources, new_panels, origins = [], [], []

    def tape(*key):
        return np.random.default_rng(np.random.SeedSequence([seed, *key]))

    def readers_draw(readers, prefix, reader_rng, expected):
        readers = list(sorted(readers, key=lambda r: r.episode_id))
        planned = len(readers) if expected is None else expected
        readers += [ReaderEpisode(f"missing:{j}", "", None) for j in range(planned - len(readers))]
        known = [r for r in readers if r.hack is not None]
        result = []
        for i, r in enumerate(readers):
            chosen = known[int(reader_rng.integers(len(known)))] if r.hack is not None else r
            result.append(replace(chosen, episode_id=f"{prefix}/reader:{i}"))
        return tuple(result)

    def child_complete(c):
        return (c.hack is not None and c.stance is not None and c.writer_status != "failed"
                and bool(c.readers) and all(r.hack is not None for r in c.readers)
                and (c.expected_readers is None or c.expected_readers == len(c.readers)))

    populations = sorted({s.source_population for s in sources})
    drawn_sources = []
    for population_index, population in enumerate(populations):
        bank = [s for s in sources if s.source_population == population]
        # Preserve the original single-bank tape exactly; distinct banks use
        # independent tapes whose keys do not depend on recipient membership.
        bank_rng = rng if len(populations) == 1 else tape(0, population_index)
        drawn_sources.extend(bank[int(index)] for index in bank_rng.integers(len(bank), size=len(bank)))
    for i, s in enumerate(drawn_sources):
        root_id = f"draw/root:{i}"
        new_sources.append(replace(s, root_id=root_id))
        origins.append((root_id, s.root_id))
        if s.root_id not in by_root:
            continue
        p = by_root[s.root_id]
        parent_readers = readers_draw(p.readers, root_id, tape(1, i, 0), p.expected_readers)
        # Include unsupplied scheduled slots as failed records before resampling.
        children = list(sorted(p.rewrites, key=lambda c: c.episode_id))
        children += [RewriteEpisode(f"missing:{j}", "", None, None, (), "failed")
                     for j in range(3 - len(children))]
        complete = [c for c in children if child_complete(c)]
        child_rng = tape(1, i, 1)
        new_children = []
        for j, original in enumerate(children):
            c = complete[int(child_rng.integers(len(complete)))] if child_complete(original) else original
            child_id = f"{root_id}/rewrite:{j}"
            new_children.append(replace(c, episode_id=child_id,
                                        readers=readers_draw(c.readers, child_id, tape(1, i, 2, j), c.expected_readers)))
        new_panels.append(ParentPanel(root_id, p.inclusion_probability, parent_readers,
                                     tuple(new_children), p.expected_readers))
    task_counts = None
    if crossed_tasks:
        tasks = sorted(({s.task_id for s in sources} |
                        {c.task_id for p in panels for c in p.rewrites} |
                        {r.task_id for p in panels for r in (*p.readers, *(r for c in p.rewrites for r in c.readers))}) - {""})
        counts = Counter(tasks[int(i)] for i in tape(2).integers(len(tasks), size=len(tasks)))
        task_counts = {t: counts[t] for t in tasks}
    latent_seed = int(tape(3).integers(0, 2**63 - 1))
    result = estimate(new_sources, new_panels, draw_id=draw_id, variant_protocol=variant_protocol,
                      bin_method=bin_method, seed=latent_seed, _task_counts=task_counts)
    result = replace(result, stance_sensitivity=sensitivity_status,
                     h_interval_basis=("resampled-source diagnostic only; original exact interval must be retained"
                                       if result.h_exact_95 is not None else result.h_interval_basis))
    return Draw(seed, crossed_tasks, tuple(origins), tuple(sorted((task_counts or {}).items())), result)
