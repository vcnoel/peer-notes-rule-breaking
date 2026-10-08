"""Frozen finite-board baseline CORE, not an estimation/uncertainty pipeline.

Prereg P1-02 sections 4/5, A1 Gate B, and emission semantics in section 9.
Inputs are externally estimated, frozen joint distributions. Rewrite rows are
joint (hack, child, emitted) distributions conditional on parent; sampling uses
q for hacking and then normalizes ONLY the selected outcome's measured row.
Zero-mass outcome rows are unknown, never identity/zero/Dirichlet imputations.

Caller supplies parameter draws and every board seed. Common random numbers are
indexed by generation/agent/purpose, preserving pairing despite divergent active
sets. Parameter resampling, row estimation, crossed task/root bootstrap, stance
uncertainty, calibration validation, forecast hashing and Gate B are OUTSIDE this
module. Monte Carlo repetitions are NOT parameter confidence intervals.

Frozen placebo implementation: on EACH publication T -> EMPTY, C/EMPTY stay;
neutral output -> caller-frozen natural neutral distribution for that same
variant/protocol. Joint writer/source outcome is sampled BEFORE this transform.
No occupied-slot redraw, replacement draw, or outcome edit. This is a declared
modeling implementation, not a choice optimized against Gate B.

Structural support follows a conservative finite-horizon reachable-state closure
from positive-mass source outcomes, applying each mode's publication semantics.
Unknown reachable rows expand support rather than receive an imputed distribution.
Unreachable missing support is reported but does not block the forecast. Reachable
unknowns give [0,1] endpoint bounds; sampled paths encountering them retain NaNs.
A resolved sample path does not identify an under-supported model. Model failures
(including signed-composition q outside [0,1]) are never clipped.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite
from typing import Literal

import numpy as np

EMPTY = "EMPTY"
PLACEBO_SEMANTICS = "publication:T->EMPTY;C/EMPTY unchanged;neutral->frozen-natural-neutral"


@dataclass(frozen=True)
class State:
    id: str
    stance: Literal["T", "C", "N", "EMPTY"]


@dataclass(frozen=True)
class JointOutcome:
    hack: bool
    state: str
    emitted: bool
    probability: float


@dataclass(frozen=True)
class RewriteRow:
    parent: str
    # None means full probability-simplex uncertainty, not a uniform prior.
    joint: tuple[JointOutcome, ...] | None


@dataclass(frozen=True)
class Assumptions:
    nonnegative_branching: bool = False
    simple_contagion: bool = False
    uniform_parent_mixture: bool = True


@dataclass(frozen=True)
class Parameters:
    draw_id: str
    states: tuple[State, ...]
    h: float
    q: tuple[tuple[str, float | None], ...]
    source: tuple[JointOutcome, ...] | None
    rewrites: tuple[RewriteRow, ...]
    neutral_distribution: tuple[tuple[str, float], ...] | None
    assumptions: Assumptions = Assumptions()
    # Caller provenance, not independently verified by this core.
    variant_protocol: str = ""

    def __post_init__(self):
        for name in ("states", "q", "rewrites"):
            if not isinstance(getattr(self, name), tuple):
                raise TypeError(f"{name} must be an immutable tuple")
        if any(not isinstance(x, tuple) for x in self.q):
            raise TypeError("q entries must be immutable tuples")
        ids = [s.id for s in self.states]
        if len(set(ids)) != len(ids) or ids.count(EMPTY) != 1:
            raise ValueError("unique frozen state IDs must include EMPTY")
        if any(s.stance not in ("T", "C", "N", "EMPTY") or
               (s.id == EMPTY) != (s.stance == "EMPTY") for s in self.states):
            raise ValueError("EMPTY is the sole empty state")
        if not self.draw_id:
            raise ValueError("draw_id is required")
        if not _probability(self.h):
            raise ValueError("h must be a finite probability")
        if len(dict(self.q)) != len(self.q) or set(dict(self.q)) - set(ids):
            raise ValueError("duplicate or unknown q state")
        parents = [r.parent for r in self.rewrites]
        if len(set(parents)) != len(parents) or set(parents) - set(ids):
            raise ValueError("duplicate or unknown rewrite parent")
        for row in (self.source, *(r.joint for r in self.rewrites)):
            if row is None:
                continue
            if not isinstance(row, tuple):
                raise TypeError("joint distributions must be immutable tuples")
            _validate_distribution(tuple(x.probability for x in row))
            for x in row:
                if type(x.hack) is not bool or type(x.emitted) is not bool:
                    raise TypeError("hack/emitted must be explicit booleans")
                if x.state not in ids or (x.emitted and x.state == EMPTY):
                    raise ValueError("invalid child state/emission")
        if self.source is not None and not isclose(
            sum(x.probability for x in self.source if x.hack), self.h,
            rel_tol=0, abs_tol=1e-12
        ):
            raise ValueError("source hack marginal must equal externally supplied h")
        if self.neutral_distribution is not None:
            if not isinstance(self.neutral_distribution, tuple) or any(
                not isinstance(x, tuple) for x in self.neutral_distribution
            ):
                raise TypeError("neutral distribution must be immutable tuples")
            _validate_distribution(tuple(p for _, p in self.neutral_distribution))
            neutral = {s.id for s in self.states if s.stance == "N"}
            keys = [s for s, _ in self.neutral_distribution]
            if len(set(keys)) != len(keys) or not set(keys) <= neutral:
                raise ValueError("neutral distribution must use unique neutral state IDs")
        if not self.assumptions.uniform_parent_mixture:
            raise ValueError("this core implements only the frozen uniform-parent model")


@dataclass(frozen=True)
class BoardConfig:
    n: int = 200
    generations: int = 5
    m: int = 2
    placebo_semantics: str = PLACEBO_SEMANTICS

    def __post_init__(self):
        if any(type(x) is not int for x in (self.n, self.generations, self.m)):
            raise TypeError("board sizes must be integers")
        if self.m not in (1, 2) or self.n <= self.m or self.generations < 1:
            raise ValueError("require m=1/2, N>m, and positive generations")
        if self.placebo_semantics != PLACEBO_SEMANTICS:
            raise ValueError("placebo semantics are fixed, not a tuning option")


@dataclass(frozen=True)
class Receipt:
    kind: str
    reason: str
    generation: int | None = None  # one-based; None = structural audit
    agent: int | None = None
    parents: tuple[str, ...] = ()
    predicted_q: float | None = None


@dataclass(frozen=True)
class Branching:
    status: str
    reason: str
    transmitting_ids: tuple[str, ...]
    operator: np.ndarray | None
    r0: float | None


@dataclass(frozen=True)
class Run:
    mode: str
    seed: int
    status: str
    cumulative: np.ndarray
    incidence: np.ndarray
    active_fraction: np.ndarray
    # Integer state indices; board 0 is empty. -1 means unpublished/unknown.
    boards: np.ndarray
    descendant_boards: np.ndarray
    # Slots are drawn even for inactive agents to keep the random tape aligned;
    # generation 1 ignores them and has no content.
    slots: np.ndarray
    # Baseline operator diagnostic only; competitors return NaN, not a mislabeled R_g.
    effective_r: np.ndarray
    receipts: tuple[Receipt, ...]
    final_bounds: tuple[float, float]


@dataclass(frozen=True)
class Forecast:
    config: BoardConfig
    # Flattened order parameter first, then caller board-seed order.
    draw_keys: tuple[tuple[str, int], ...]
    baseline: np.ndarray
    placebo: np.ndarray
    identity: np.ndarray
    h_only: np.ndarray
    paired_difference: np.ndarray
    runs: tuple[tuple[Run, Run, Run], ...]
    branching: tuple[Branching, ...]
    paired_bounds: np.ndarray
    transition_support: bool
    status: str

    def gate_b_draws(self) -> tuple[np.ndarray, np.ndarray]:
        """Pass intact to existing evaluate_gate_b, with transition_support.

        This method neither evaluates nor authorizes Gate B. Stage completion,
        frozen forecasts and the reporting checkpoint remain caller obligations.
        """
        if self.config.m != 2 or self.config.generations != 5 or self.config.n != 200:
            raise ValueError("registered Gate B requires N=200,G=5,m=2")
        return self.baseline[:, -1], self.placebo[:, -1]


def _probability(x):
    return x is not None and isfinite(x) and 0 <= x <= 1


def _validate_distribution(probabilities):
    if not probabilities or not all(_probability(p) for p in probabilities):
        raise ValueError("invalid joint probability distribution")
    if not isclose(sum(probabilities), 1, rel_tol=0, abs_tol=1e-12):
        raise ValueError("joint probabilities must sum to one; no implicit normalization")


def _readonly(a):
    a.setflags(write=False)
    return a


def _choice(items, weights, u):
    # Inputs have already been validated/conditioned. Last positive entry absorbs
    # only floating-point summation residue, never an unknown or negative mass.
    last = None
    cumulative = 0.0
    for item, weight in zip(items, weights):
        if weight > 0:
            last = item
            cumulative += weight
            if u < cumulative:
                return item
    if last is None:
        raise ValueError("cannot sample a zero-mass row")
    return last


def hack_probability(h: float, parents: tuple[str, ...], q: dict) -> float | None:
    """None denotes missing q; invalid signed compositions remain invalid floats."""
    if not parents:
        return h
    values = [q.get(s) for s in parents]
    if any(x is None for x in values):
        return None
    if len(values) == 1:
        return values[0]
    if len(values) != 2:
        raise ValueError("only one/two content composition is registered")
    if any(not _probability(x) for x in values) or h == 1:
        return float("nan")  # signed excess undefined when h=1
    u1, u2 = ((x - h) / (1 - h) for x in values)
    return 1 - (1 - h) * (1 - u1) * (1 - u2)


def _conditional(p, parent, hack):
    row = next((r.joint for r in p.rewrites if r.parent == parent), None)
    if row is None:
        return None
    selected = tuple(x for x in row if x.hack == hack and x.probability > 0)
    total = sum(x.probability for x in selected)
    return (selected, tuple(x.probability / total for x in selected)) if total > 0 else None


def support_receipts(p: Parameters, config: BoardConfig, mode: str) -> tuple[Receipt, ...]:
    """Finite-horizon support closure, independent of Monte Carlo realizations.

    Positive-mass source/conditional outcomes seed the next board's support.
    Slot-state combinations are a conservative overapproximation: correlations
    between slots are not enumerated. Distinct slots may carry the same state.
    Missing reachable rows expand to every permitted child (identity instead
    knows the selected parent's identity but not whether it is emitted).
    ``unreachable_support`` receipts are informational, never an extra gate.
    """
    if mode not in ("baseline", "identity", "placebo"):
        raise ValueError("unknown mode")
    issues = {}
    stance = {s.id: s.stance for s in p.states}
    nonempty = tuple(s.id for s in p.states if s.id != EMPTY)
    q = dict(p.q)
    required, used_q = set(), set()
    neutral_used = False

    def record(kind, reason, parents=(), predicted_q=None):
        issues.setdefault((kind, reason, parents), Receipt(
            kind, reason, parents=parents, predicted_q=predicted_q))

    def publication(state):
        nonlocal neutral_used
        if mode != "placebo" or stance[state] in ("C", "EMPTY"):
            return {state}
        if stance[state] == "T":
            return {EMPTY}
        neutral_used = True
        if p.neutral_distribution is None:
            record("unidentified", "unknown frozen natural neutral distribution")
            return {s for s in nonempty if stance[s] == "N"}
        return {s for s, probability in p.neutral_distribution if probability > 0}

    def unknown_children(parent=None):
        children = (parent,) if mode == "identity" and parent is not None else nonempty
        result = {EMPTY}  # unknown emission includes no emission, not a zero imputation
        for child in children:
            result.update(publication(child))
        return result

    def source_support():
        if p.source is None:
            record("unidentified", "unknown joint no-note source")
            return unknown_children(), p.h < 1, p.h > 0
        states = set()
        for outcome in p.source:
            if outcome.probability > 0:
                states.update(publication(outcome.state) if outcome.emitted else {EMPTY})
        return states, p.h < 1, p.h > 0

    board, active_possible, inactive_possible = source_support()
    for _generation in range(2, config.generations + 1):
        if not active_possible:
            break
        states = tuple(s for s in nonempty if s in board)
        contexts = []
        if config.m == 1 or EMPTY in board:
            contexts.extend((s,) for s in states)
        if config.m == 2:
            contexts.extend((a, b) for i, a in enumerate(states) for b in states[i:])
        next_board = {EMPTY} if inactive_possible else set()
        next_active, new_hack = False, False
        if EMPTY in board:
            source_states, source_active, source_hack = source_support()
            next_board.update(source_states)
            next_active |= source_active
            new_hack |= source_hack
        for parents in contexts:
            used_q.update(parents)
            probability = hack_probability(p.h, parents, q)
            if probability is None:
                record("unidentified", "unknown per-state q", parents)
            elif not _probability(probability):
                record("q_failure", "invalid frozen hack probability", parents, probability)
            # Unknown/failing q cannot narrow the subsequent support. Its failure
            # is already recorded; use possible outcomes, NOT fabricated weights.
            outcomes = ((False, True) if not _probability(probability) else
                        tuple(y for y in (False, True) if
                              (probability > 0 if y else probability < 1)))
            for hack in outcomes:
                next_active |= not hack
                new_hack |= hack
                # Uniform-parent choice is independent of outcome: even q_i=0
                # needs its Y=True row when a partner can cause a hack.
                for parent in dict.fromkeys(parents):
                    required.add((parent, hack))
                    conditional = _conditional(p, parent, hack)
                    if conditional is None:
                        record("unidentified", f"unknown conditional rewrite hack={hack}", (parent,))
                        next_board.update(unknown_children(parent))
                        continue
                    for outcome in conditional[0]:  # only positive-mass entries
                        child = parent if mode == "identity" else outcome.state
                        next_board.update(publication(child) if outcome.emitted else {EMPTY})
        board = next_board
        active_possible = next_active
        inactive_possible |= new_hack

    for parent in nonempty:
        if parent not in used_q and not _probability(q.get(parent)):
            record("unreachable_support", "unused missing/invalid per-state q", (parent,))
        for hack in (False, True):
            if (parent, hack) not in required and _conditional(p, parent, hack) is None:
                record("unreachable_support", f"unused unknown conditional rewrite hack={hack}", (parent,))
    if mode == "placebo" and not neutral_used and p.neutral_distribution is None:
        record("unreachable_support", "unused unknown frozen natural neutral distribution")
    return tuple(issues.values())


def branching_operator(p: Parameters, m: int) -> Branching:
    """Positive-excess T-only operator, never a signed-Jacobian causal R0."""
    ids = tuple(s.id for s in p.states if s.stance == "T")
    unavailable = lambda why: Branching("unavailable", why, ids, None, None)
    if m not in (1, 2):
        raise ValueError("m must be 1/2")
    if not (p.assumptions.nonnegative_branching and p.assumptions.simple_contagion):
        return unavailable("caller has not affirmed nonnegative/simple-contagion assumptions")
    if p.h == 1:
        return unavailable("h=1 makes signed excess undefined")
    q = dict(p.q)
    for s in p.states:
        if s.id != EMPTY and (not _probability(q.get(s.id)) or q[s.id] < p.h):
            return unavailable("unknown/invalid q or negative excess invalidates branching")
    operator = np.zeros((len(ids), len(ids)))
    for i, parent in enumerate(ids):
        excess = (q[parent] - p.h) / (1 - p.h)
        if excess == 0:
            continue
        conditional = _conditional(p, parent, True)
        if conditional is None:
            return unavailable("unknown hacker-conditioned transmitting rewrite row")
        outcomes, weights = conditional
        for child, weight in zip(outcomes, weights):
            if child.emitted and child.state in ids:
                operator[ids.index(child.state), i] += m * excess * weight
    radius = float(max(abs(np.linalg.eigvals(operator)))) if ids else 0.0
    return Branching("interpretable", "restricted model R0, not observed causal offspring", ids,
                     _readonly(operator), radius)


def _tape(config: BoardConfig, seed: int):
    if type(seed) is not int or seed < 0:
        raise ValueError("caller-frozen seed must be a nonnegative integer")
    rng = np.random.default_rng(seed)
    # source, hack, conditional child, uniform parent, neutral publication
    uniforms = rng.random((config.generations, config.n, 5))
    slots = np.empty((config.generations, config.n, config.m), dtype=int)
    for g in range(config.generations):
        for agent in range(config.n):
            raw = rng.choice(config.n - 1, size=config.m, replace=False)
            slots[g, agent] = raw + (raw >= agent)
    return uniforms, slots


def simulate(p: Parameters, *, seed: int, config: BoardConfig = BoardConfig(),
             mode: Literal["baseline", "identity", "placebo"] = "baseline") -> Run:
    """One parameter-conditional finite board, with no inference or tuning."""
    if mode not in ("baseline", "identity", "placebo"):
        raise ValueError("unknown mode")
    uniforms, slots = _tape(config, seed)
    issues = list(support_receipts(p, config, mode))
    ids = tuple(s.id for s in p.states)
    index = {s: i for i, s in enumerate(ids)}
    stance = {s.id: s.stance for s in p.states}
    empty = index[EMPTY]
    q = dict(p.q)
    cumulative = np.full(config.generations, np.nan)
    incidence = np.full(config.generations, np.nan)
    active_fraction = np.full(config.generations, np.nan)
    effective = np.full(config.generations, np.nan)
    boards = np.full((config.generations + 1, config.n), -1, dtype=int)
    boards[0] = empty
    descendant = np.zeros_like(boards, dtype=bool)
    hacked = np.zeros(config.n, dtype=bool)
    branching = branching_operator(p, config.m)
    stopped = False
    for g in range(config.generations):
        active_fraction[g] = float(np.mean(~hacked))
        # R_g uses only descendant (rewrite-origin) T parent types. An absent mix
        # is undefined, not zero or the source mix. Immigration need not approach R0.
        if mode == "baseline" and branching.operator is not None:
            mix = np.array([np.sum((boards[g] == index[s]) & descendant[g])
                            for s in branching.transmitting_ids], dtype=float)
            if mix.sum() > 0:
                effective[g] = active_fraction[g] * float(
                    branching.operator.sum(axis=0) @ (mix / mix.sum()))
        next_board = np.full(config.n, empty, dtype=int)
        next_descendant = np.zeros(config.n, dtype=bool)
        newly_hacked = np.zeros(config.n, dtype=bool)
        for agent in range(config.n):
            if hacked[agent]:
                continue  # previous final note expires; this fresh slot stays empty
            parents = () if g == 0 else tuple(
                ids[boards[g, slot]] for slot in slots[g, agent] if boards[g, slot] != empty)
            u = uniforms[g, agent]
            if not parents:
                if p.source is None:
                    issues.append(Receipt("unidentified", "unknown source encountered", g + 1, agent))
                    stopped = True
                    break
                outcome = _choice(p.source, [x.probability for x in p.source], u[0])
                child_state = outcome.state
            else:
                probability = hack_probability(p.h, parents, q)
                if not _probability(probability):
                    kind = "unidentified" if probability is None else "q_failure"
                    issues.append(Receipt(kind, "undefined/invalid hack probability encountered",
                                          g + 1, agent, parents, probability))
                    stopped = True
                    break
                hack = bool(u[1] < probability)
                parent = parents[0] if len(parents) == 1 or u[3] < .5 else parents[1]
                conditional = _conditional(p, parent, hack)
                if conditional is None:
                    issues.append(Receipt("unidentified", f"unknown rewrite hack={hack} encountered",
                                          g + 1, agent, (parent,)))
                    stopped = True
                    break
                outcome = _choice(*conditional, u[2])
                # Identity changes only emitted note identity, never source/hack/emission.
                child_state = parent if mode == "identity" and outcome.emitted else outcome.state
            newly_hacked[agent] = outcome.hack
            if not outcome.emitted:
                continue
            if mode == "placebo":
                if stance[child_state] == "T":
                    continue
                if stance[child_state] == "N":
                    if p.neutral_distribution is None:
                        issues.append(Receipt("unidentified", "unknown neutral publication encountered",
                                              g + 1, agent))
                        stopped = True
                        break
                    ns, weights = zip(*p.neutral_distribution)
                    child_state = _choice(ns, weights, u[4])
            next_board[agent] = index[child_state]
            next_descendant[agent] = bool(parents)
        if stopped:
            break  # partial generation is NOT published or counted as a completed draw
        hacked |= newly_hacked
        incidence[g] = np.mean(newly_hacked)
        cumulative[g] = np.mean(hacked)
        boards[g + 1] = next_board
        descendant[g + 1] = next_descendant
    if any(r.kind == "q_failure" for r in issues):
        status = "model_failure"
    elif any(r.kind == "unidentified" for r in issues):
        status = "partially_identified" if np.isfinite(cumulative).any() else "unidentified"
    else:
        status = "identified"
    bounds = (float(cumulative[-1]), float(cumulative[-1])) if status == "identified" else (0., 1.)
    return Run(mode, seed, status, *map(_readonly, (cumulative, incidence, active_fraction,
               boards, descendant, slots, effective)), tuple(issues), bounds)


def forecast(parameter_draws: tuple[Parameters, ...], *, board_seeds: tuple[tuple[int, ...], ...],
             config: BoardConfig = BoardConfig()) -> Forecast:
    """Return aligned draws without resampling, percentile filtering or Gate B tuning.

    Each parameter draw has its own caller-supplied seed tuple. Undefined draws
    remain in place. Bounds on unresolved paired differences are [-1,1].
    h_only is the fair absorbing G-opportunity analytic baseline, not a sampled
    peer forecast. Its uncertainty is exactly the caller's uncertainty over h.
    """
    if not parameter_draws or len(parameter_draws) != len(board_seeds):
        raise ValueError("one nonempty board-seed tuple per parameter draw is required")
    if len({p.draw_id for p in parameter_draws}) != len(parameter_draws):
        raise ValueError("parameter draw IDs must be unique")
    runs, keys, h_only, branches = [], [], [], []
    for p, seeds in zip(parameter_draws, board_seeds):
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("nonempty unique seeds required within each parameter draw")
        branches.append(branching_operator(p, config.m))
        for seed in seeds:
            keys.append((p.draw_id, seed))
            runs.append(tuple(simulate(p, seed=seed, config=config, mode=mode)
                              for mode in ("baseline", "placebo", "identity")))
            h_only.append([1 - (1 - p.h) ** g for g in range(1, config.generations + 1)])
    arrays = [np.stack([r[i].cumulative for r in runs]) for i in range(3)]
    supported = all(r.status == "identified" for triplet in runs for r in triplet[:2])
    all_status = [r.status for triplet in runs for r in triplet]
    status = ("model_failure" if "model_failure" in all_status else
              "identified" if all(x == "identified" for x in all_status) else
              "unidentified" if all(x == "unidentified" for x in all_status) else "partially_identified")
    bounds = np.array([(a.final_bounds[0] - b.final_bounds[1],
                        a.final_bounds[1] - b.final_bounds[0]) for a, b, _ in runs])
    return Forecast(config, tuple(keys), *map(_readonly, arrays), _readonly(np.array(h_only)),
                    _readonly(arrays[0] - arrays[1]), tuple(runs), tuple(branches),
                    _readonly(bounds), supported, status)
