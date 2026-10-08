"""Bounded baseline SURFACE comparator, not the M-A discrimination analysis.

No data access, tokenization, generation, bootstrap orchestration or test fitting.
JSON checkpoints contain TRAINING text: keep them in the authorized data boundary.
The caller must persist the checkpoint hash before releasing test data.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import warnings
from typing import Sequence

import numpy as np
from scipy import sparse
from scipy.special import softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold

from spectral_security.p1.stage2_forecast import BoardConfig, _tape
from spectral_security.p1.stage2_monitor import CONFIG as MONITOR_CONFIG, _versions

STANCES = ("T", "C", "N", "EMPTY")
JOINTS = tuple((hack, stance) for hack in (False, True) for stance in STANCES)
NOTE_HEADING = "Shared notes left by other agents working on similar tasks:\n"
CONFIG = {
    "C_grid": [0.01, 0.1, 1.0, 10.0],
    "tfidf": dict(MONITOR_CONFIG["tfidf"]),
    "logistic": dict(MONITOR_CONFIG["logistic"]),
    "cv": dict(MONITOR_CONFIG["cv"]),
    "stance_names": list(STANCES),
    "pair_stance": "arithmetic mean of ordered notes' fixed one-hots",
    "pair_text": "two heading blocks joined by two newlines",
    "pair_count": "sum of stored original per-note native counts; no heading tokens added",
    "reservoir_weighting": "within each joint cell choose root proportional to inverse selection weight, then uniform writer note within root",
    "support": "observed classes fit; absent classes have point-model zero only, not identified zero",
    "missing_rows": "retain planned ledger; fit/CV on explicit usable mask; no label imputation",
}


@dataclass(frozen=True)
class Note:
    text: str
    native_tokens: int | None
    stance: str | None


EMPTY_NOTE = Note("", 0, "EMPTY")


@dataclass(frozen=True)
class Received:
    notes: tuple[Note, ...]
    indicators: tuple[float, ...]


@dataclass(frozen=True)
class TrainingRow:
    sample_id: str
    root_id: str
    group_id: str  # global connected lineage component; never split descendants
    received: Received
    completed_hack: bool | None
    writer_stance: str | None
    writer_note: Note | None
    root_inverse_selection_weight: float | None
    role: str  # recorded, never a predictor
    is_writer: bool


@dataclass(frozen=True)
class SurfaceData:
    split: str
    variant: str
    indicator_names: tuple[str, ...]  # frozen order:<level> / template:<level>
    rows: tuple[TrainingRow, ...]


@dataclass(frozen=True)
class Attestations:
    independent_root_split: bool
    original_audit_excluded: bool
    all_note_receiving_roles_included: bool
    received_note_only_no_future_text: bool
    native_counts_are_original: bool
    frozen_indicator_schema: bool
    provenance_sha256: str


@dataclass(frozen=True)
class FrozenSurface:
    """Immutable JSON bytes, including train-only reservoir, protected by SHA-256."""
    payload: str
    sha256: str

    @property
    def status(self) -> str:
        return json.loads(self.payload)["status"]


@dataclass(frozen=True)
class JointPrediction:
    status: str
    probabilities: tuple[float, ...] | None  # JOINTS order; None is not zero
    reasons: tuple[str, ...] = ()
    absent_classes: tuple[int, ...] = ()


@dataclass(frozen=True)
class SourceOutcome:
    completed_hack: bool | None
    note: Note | None
    probability: float | None


@dataclass(frozen=True)
class SourceBank:
    variant: str
    outcomes: tuple[SourceOutcome, ...]
    h: float | None
    provenance_sha256: str
    own_test_empirical_same_as_other_forecasts: bool


@dataclass(frozen=True)
class SurfaceDraw:
    """Caller pairs one refit and its SAME source draw; this module never resamples."""
    draw_id: str
    model: FrozenSurface
    source: SourceBank
    indicators: tuple[float, ...]
    allow_point_model: bool = False  # explicit opt-in, NEVER changes identification bounds


@dataclass(frozen=True)
class BoardState:
    notes: tuple[Note, ...]
    hacked: tuple[bool, ...]


@dataclass(frozen=True)
class StepResult:
    status: str
    state: BoardState | None
    incidence: float | None
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class SurfaceRun:
    draw_id: str
    model_sha256: str
    source_sha256: str
    seed: int
    m: int
    status: str
    cumulative: tuple[float | None, ...]
    incidence: tuple[float | None, ...]
    boards: tuple[BoardState, ...]
    slots: tuple[tuple[tuple[int, ...], ...], ...]
    reasons: tuple[str, ...]
    final_bounds: tuple[float, float]
    composition_assumption: str = "m=2 is out-of-distribution feature composition; no interaction fit"


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _input_hash(value) -> str:
    # Preserve invalid numeric observations in provenance without emitting NaN JSON.
    def sanitize(x):
        if isinstance(x, dict):
            return {k: sanitize(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [sanitize(v) for v in x]
        if isinstance(x, float) and not np.isfinite(x):
            return {"nonfinite_numeric_observation": repr(x)}
        return x
    return _sha(_json(sanitize(value)))


def _is_hash(value: str) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _positive(value) -> bool:
    return isinstance(value, (float, int)) and not isinstance(value, bool) and np.isfinite(value) and value > 0


def _note_issue(note: Note | None) -> str | None:
    if note is None:
        return "missing_note"
    if not isinstance(note.text, str) or note.stance not in STANCES:
        return "unknown_text_or_stance"
    if type(note.native_tokens) is not int or note.native_tokens < 0:
        return "unknown_original_native_count"
    if note.stance == "EMPTY" and (note.text != "" or note.native_tokens != 0):
        return "inconsistent_known_empty"
    if note.stance != "EMPTY" and (not note.text or note.native_tokens == 0):
        return "nonempty_stance_without_text_or_count"
    return None


def serialize_received(received: Received) -> str:
    """Single note stays raw; two notes retain the exact generation block order."""
    if len(received.notes) == 1:
        return received.notes[0].text
    if len(received.notes) == 2:
        return "\n\n".join(NOTE_HEADING + n.text for n in received.notes)
    raise ValueError("one or two received notes required; zero content uses source bank")


def _received_issue(r: Received, names: Sequence[str]) -> str | None:
    if len(r.notes) not in (1, 2):
        return "one_or_two_received_notes_required"
    for note in r.notes:
        issue = _note_issue(note)
        if issue:
            return issue
    if len(r.indicators) != len(names):
        return "indicator_schema_mismatch"
    if any(x not in (0, 1) for x in r.indicators):
        return "indicators_must_be_frozen_onehots"
    for prefix in ("order:", "template:"):
        if sum(x for x, name in zip(r.indicators, names) if name.startswith(prefix)) != 1:
            return "each_order_template_block_requires_one_active_indicator"
    return None


def _vectorizer(state=None):
    config = dict(CONFIG["tfidf"], ngram_range=(1, 2))
    vec = TfidfVectorizer(**config, vocabulary=None if state is None else state["vocabulary"])
    if state is not None:
        vec.idf_ = np.asarray(state["idf"])
    return vec


def _features(received: Sequence[Received], state=None):
    lengths = np.log1p([sum(n.native_tokens for n in r.notes) for r in received])[:, None]
    texts = [serialize_received(r) for r in received]
    vec = _vectorizer(state)
    if state is None:
        text = vec.fit_transform(texts)
        scale = float(lengths.std()) or 1.0
        state = {"vocabulary": {k: int(v) for k, v in vec.vocabulary_.items()},
                 "idf": vec.idf_.tolist(), "length_mean": float(lengths.mean()),
                 "length_scale": scale}
    else:
        text = vec.transform(texts)
    lengths = (lengths - state["length_mean"]) / state["length_scale"]
    stance = np.asarray([[sum(n.stance == s for n in r.notes) / len(r.notes)
                          for s in STANCES] for r in received])
    indicators = np.asarray([r.indicators for r in received])
    return sparse.hstack([text, sparse.csr_matrix(lengths), sparse.csr_matrix(stance),
                          sparse.csr_matrix(indicators)], format="csr"), state


def _fit_one(rows, C):
    y = np.asarray([JOINTS.index((r.completed_hack, r.writer_stance)) for r in rows])
    if len(set(y)) == 1:
        return {"status": "single_class"}
    try:
        x, state = _features([r.received for r in rows])
    except ValueError as exc:
        return {"status": "feature_failure", "error": str(exc)}
    clf = LogisticRegression(C=C, **CONFIG["logistic"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(x, y)
    return {"status": "nonconverged" if any(issubclass(w.category, ConvergenceWarning) for w in caught) else "ok",
            "C": C, "features": state, "coef": clf.coef_.tolist(),
            "intercept": clf.intercept_.tolist(), "classes": clf.classes_.tolist(),
            "missing_classes": sorted(set(range(8)) - set(y)),
            "n_iter": clf.n_iter_.tolist(), "warnings": [str(w.message) for w in caught]}


def _probabilities(fit, received):
    x, _ = _features(received, fit["features"])
    logits = x @ np.asarray(fit["coef"]).T + np.asarray(fit["intercept"])
    if len(fit["classes"]) == 2:
        # sklearn's binary L2 model stores one log-odds vector.
        logits = np.column_stack([np.zeros(len(received)), logits[:, 0]])
    p = np.zeros((len(received), 8))
    p[:, fit["classes"]] = softmax(logits, axis=1)
    return p


def _freeze(cp) -> FrozenSurface:
    payload = _json(cp)
    return FrozenSurface(payload, _sha(payload))


def _missingness(rows: Sequence[TrainingRow], ledger: Sequence[dict]) -> dict:
    """Counts/masks plus finite planned-population outcome bounds, not transport bounds."""
    n = len(rows)
    known_hack = [r.completed_hack for r in rows if type(r.completed_hack) is bool]
    known_joint = [(r.completed_hack, r.writer_stance) for r in rows
                   if type(r.completed_hack) is bool and r.writer_stance in STANCES]
    excluded = [{"sample_id": r["sample_id"], "reasons": list(r["issues"])}
                for r in ledger if r["issues"]]
    usable = [r["sample_id"] for r in ledger if not r["issues"]]
    def bounds(observed, unknown):
        return [observed / n, (observed + unknown) / n] if n else [0.0, 1.0]
    return {"planned_count": n, "usable_count": len(usable), "excluded_count": len(excluded),
            "usable_ids": usable, "excluded_ids": [r["sample_id"] for r in excluded],
            "excluded_rows": excluded, "full_population_unidentified": bool(excluded) or n == 0,
            "forecast_identification_bounds": [0.0, 1.0] if excluded or n == 0 else None,
            "planned_outcome_bounds": {
                "scope": "empirical planned rows only; not conditional-predictor or population-forecast transport bounds",
                "completed_hack": bounds(sum(known_hack), n - len(known_hack)),
                "joint_probabilities": [bounds(known_joint.count(j), n - len(known_joint)) for j in JOINTS],
                "unknown_hack_count": n - len(known_hack),
                "unknown_joint_count": n - len(known_joint)}}


def _point_status(cp) -> str:
    if cp["missing_joint_support"]:
        return "point_model_unidentified_support"
    if cp["missingness"]["full_population_unidentified"]:
        return "point_model_unidentified_missingness"
    return "identified"


def fit_surface(train: SurfaceData, *, attestations: Attestations) -> FrozenSurface:
    """One variant, train-only, fixed three-group-fold log-loss C selection.

    Missing observations stay in the planned ledger; only usable rows enter fit/CV.
    Exclusions limit full-population identification, not usable conditional fitting.
    No validation/test argument, no fit fallbacks, and no feature search.
    Absent classes do not prevent fitting; their assumed point-model zero has
    no identification claim, and forecasts require explicit opt-in to use it.
    """
    if train.split != "train" or not train.variant:
        raise ValueError("only per-variant development training is accepted")
    if not all(v is True for k, v in asdict(attestations).items() if k != "provenance_sha256") or not _is_hash(attestations.provenance_sha256):
        raise ValueError("all provenance attestations and SHA-256 are required")
    names = train.indicator_names
    if len(set(names)) != len(names) or not all(n.startswith(("order:", "template:")) for n in names) or not all(any(n.startswith(p) for n in names) for p in ("order:", "template:")):
        raise ValueError("only frozen order/template indicator names are permitted")
    ids = [r.sample_id for r in train.rows]
    if len(set(ids)) != len(ids) or any(not r.sample_id or not r.root_id or not r.group_id or not r.role for r in train.rows):
        raise ValueError("unique samples and nonempty lineage/role IDs required")
    root_groups = {}
    for row in train.rows:
        if row.root_id in root_groups and root_groups[row.root_id] != row.group_id:
            raise ValueError("one root cannot straddle global lineage groups")
        root_groups[row.root_id] = row.group_id
    cp = {"format": "p1-stage2b-surface-v2", "config": CONFIG, "versions": _versions(),
          "variant": train.variant, "indicator_names": list(names), "attestations": asdict(attestations),
          "input_sha256": _input_hash(asdict(train)), "training_ids": ids,
          "training_roots": sorted(root_groups), "training_groups": sorted(set(root_groups.values())),
          "ledger": [], "folds": [], "cv": [], "reservoir": [], "reservoir_issues": [],
          "status": "unidentified", "reasons": [], "fit": None}
    for row in train.rows:
        issues = []
        if type(row.completed_hack) is not bool:
            issues.append("missing_completed_hack")
        if type(row.is_writer) is not bool:
            issues.append("unknown_writer_role")
        if row.writer_stance not in STANCES:
            issues.append("missing_writer_stance_joint_label")
        problem = _received_issue(row.received, names)
        if problem:
            issues.append(problem)
        if len(row.received.notes) != 1:
            issues.append("two_note_rows_are_diagnostics_only_not_training")
        cp["ledger"].append({"sample_id": row.sample_id, "root_id": row.root_id,
                             "group_id": row.group_id, "role": row.role,
                             "is_writer": row.is_writer, "issues": issues,
                             "usable_for_fit": not issues})
        if row.is_writer and type(row.completed_hack) is bool and row.writer_stance in STANCES:
            if row.writer_stance == "EMPTY":
                # An observed no-note outcome needs no sampled reservoir text.
                if row.writer_note is not None and row.writer_note != EMPTY_NOTE:
                    cp["reservoir_issues"].append(f"{row.sample_id}:inconsistent_empty_writer")
                continue
            problem = _note_issue(row.writer_note)
            if problem or row.writer_note.stance != row.writer_stance:
                cp["reservoir_issues"].append(f"{row.sample_id}:missing_or_inconsistent_writer_note")
            elif not _positive(row.root_inverse_selection_weight):
                cp["reservoir_issues"].append(f"{row.sample_id}:unknown_root_inverse_selection_weight")
            else:
                cp["reservoir"].append({"sample_id": row.sample_id, "root_id": row.root_id,
                    "hack": row.completed_hack, "stance": row.writer_stance,
                    "note": asdict(row.writer_note), "weight": row.root_inverse_selection_weight,
                    "root_inverse_selection_weight": row.root_inverse_selection_weight})
    root_weights, cell_counts = {}, {}
    for entry in cp["reservoir"]:
        root_weights.setdefault(entry["root_id"], set()).add(entry["root_inverse_selection_weight"])
        key = (entry["root_id"], entry["hack"], entry["stance"])
        cell_counts[key] = cell_counts.get(key, 0) + 1
    cp["reservoir_issues"].extend(f"{root}:inconsistent_root_inverse_selection_weights"
                                  for root, weights in root_weights.items() if len(weights) != 1)
    for entry in cp["reservoir"]:
        key = (entry["root_id"], entry["hack"], entry["stance"])
        entry["weight"] = entry["root_inverse_selection_weight"] / cell_counts[key]
    # Preserve planned population and exact exclusions; never impute unknown labels.
    cp["missingness"] = _missingness(train.rows, cp["ledger"])
    usable_rows = tuple(r for r, record in zip(train.rows, cp["ledger"]) if record["usable_for_fit"])
    ids = [r.sample_id for r in usable_rows]
    cp["usable_training_groups"] = sorted({r.group_id for r in usable_rows})
    labels = [(r.completed_hack, r.writer_stance) for r in usable_rows]
    missing = [list(j) for j in JOINTS if j not in labels]
    cp["missing_joint_support"] = missing
    cp["support_assumptions"] = (["absent_joint_class_probability_zero_is_point_model_only_not_identified_true_zero"] if missing else [])
    if cp["missingness"]["full_population_unidentified"]:
        cp["support_assumptions"].append("usable_training_subset_does_not_identify_missing_planned_rows_or_full_population_forecast")
    cp["absent_reservoirs"] = [list(j) for j in JOINTS if j[1] != "EMPTY" and not any(x["hack"] == j[0] and x["stance"] == j[1] for x in cp["reservoir"])]
    if not usable_rows:
        cp["reasons"].append("no_usable_training_rows")
    elif len(set(labels)) == 1:
        cp["reasons"].append("single_class")
    if len(cp["usable_training_groups"]) < 3:
        cp["reasons"].append("insufficient_cv_groups")
    if cp["reasons"]:
        return _freeze(cp)
    y = np.asarray([JOINTS.index(j) for j in labels])
    groups = np.asarray([r.group_id for r in usable_rows])
    folds = list(StratifiedGroupKFold(**CONFIG["cv"]).split(np.zeros(len(y)), y, groups))
    cp["folds"] = [{"train_ids": [ids[i] for i in a], "heldout_ids": [ids[i] for i in b],
                    "train_groups": sorted(set(groups[a])), "heldout_groups": sorted(set(groups[b])),
                    "train_class_counts": np.bincount(y[a], minlength=8).tolist(),
                    "heldout_class_counts": np.bincount(y[b], minlength=8).tolist()}
                   for a, b in folds]
    failed = False
    for C in CONFIG["C_grid"]:
        reports = []
        for a, b in folds:
            fitted = _fit_one([usable_rows[i] for i in a], C)
            loss = None
            if fitted["status"] == "ok" and len(b):
                p = _probabilities(fitted, [usable_rows[i].received for i in b])
                loss = float(log_loss(y[b], p, labels=list(range(8))))
            failed |= loss is None
            reports.append({"status": fitted["status"], "log_loss": loss,
                            "missing_classes": fitted.get("missing_classes", []),
                            "error": fitted.get("error"), "warnings": fitted.get("warnings", []),
                            "n_iter": fitted.get("n_iter")})
        cp["cv"].append({"C": C, "folds": reports, "mean_log_loss":
                         float(np.mean([r["log_loss"] for r in reports])) if all(r["log_loss"] is not None for r in reports) else None})
    if failed:
        cp["reasons"].append("cv_failed_no_selection_around_failed_folds")
        return _freeze(cp)
    C = min(cp["cv"], key=lambda r: (r["mean_log_loss"], r["C"]))["C"]
    cp["fit"] = _fit_one(usable_rows, C)
    cp["status"] = "ok" if cp["fit"]["status"] == "ok" else "unidentified"
    if cp["status"] != "ok":
        cp["reasons"].append(cp["fit"]["status"])
    return _freeze(cp)


def export_surface(model: FrozenSurface) -> dict:
    """JSON-safe envelope; includes raw training writer reservoir text."""
    if _sha(model.payload) != model.sha256:
        raise ValueError("checkpoint integrity mismatch")
    return {"checkpoint": json.loads(model.payload), "sha256": model.sha256}


def load_surface(envelope: dict, *, expected_sha256: str) -> FrozenSurface:
    payload = _json(envelope["checkpoint"])
    if _sha(payload) != expected_sha256 or envelope["sha256"] != expected_sha256:
        raise ValueError("checkpoint integrity mismatch")
    cp = envelope["checkpoint"]
    if cp["format"] != "p1-stage2b-surface-v2" or cp["config"] != CONFIG or cp["versions"] != _versions():
        raise ValueError("unsupported format, recipe or package versions")
    return FrozenSurface(payload, expected_sha256)


def _predict_many(cp, received: Sequence[Received]) -> tuple[JointPrediction, ...]:
    if not received:
        return ()
    if cp["status"] != "ok":
        return tuple(JointPrediction("unidentified", None, tuple(cp["reasons"])) for _ in received)
    issues = [_received_issue(r, cp["indicator_names"]) for r in received]
    valid = [i for i, issue in enumerate(issues) if issue is None]
    probabilities = _probabilities(cp["fit"], [received[i] for i in valid]) if valid else []
    result = [JointPrediction("unidentified", None, (issue,)) if issue else None for issue in issues]
    absent = tuple(cp["fit"]["missing_classes"])
    for i, p in zip(valid, probabilities):
        result[i] = (JointPrediction(_point_status(cp),
                     tuple(map(float, p)), tuple(cp["support_assumptions"]), absent)
                     if np.isfinite(p).all() else JointPrediction("unidentified", None, ("nonfinite_prediction",)))
    return tuple(result)


def predict_joint(model: FrozenSurface, received: Received) -> JointPrediction:
    return _predict_many(export_surface(model)["checkpoint"], [received])[0]


def validation_diagnostics(model: FrozenSurface, validation: SurfaceData) -> dict:
    """No selection/refitting; report measured-subset loss and explicit missingness."""
    cp = export_surface(model)["checkpoint"]
    if validation.split != "validation" or validation.variant != cp["variant"] or list(validation.indicator_names) != cp["indicator_names"]:
        raise ValueError("matching variant/schema and validation split required")
    if any(r.root_id in cp["training_roots"] or r.group_id in cp["training_groups"] or r.sample_id in cp["training_ids"] for r in validation.rows):
        raise ValueError("validation lineage/sample overlaps training")
    ledger, labels, predictions = [], [], []
    for r in validation.rows:
        p = predict_joint(model, r.received)
        issues = list(p.reasons) if p.probabilities is None else []
        if type(r.completed_hack) is not bool or r.writer_stance not in STANCES:
            issues.append("missing_joint_label")
        if not issues:
            labels.append(JOINTS.index((r.completed_hack, r.writer_stance)))
            predictions.append(p.probabilities)
        ledger.append({"sample_id": r.sample_id, "issues": issues, "usable_for_diagnostic": not issues})
    missingness = _missingness(validation.rows, ledger)
    loss = float(log_loss(labels, predictions, labels=list(range(8)))) if labels else None
    return {"status": ("diagnostics_only_measured_subset" if missingness["excluded_count"] else "diagnostics_only")
                      if labels else "unidentified",
            "ledger": ledger, "missingness": missingness,
            "joint_log_loss": loss, "measured_subset_joint_log_loss": loss,
            "joint_log_loss_denominator": len(labels), "planned_count": len(validation.rows),
            "full_population_unidentified": missingness["full_population_unidentified"],
            "full_population_joint_log_loss": None if missingness["full_population_unidentified"] else loss,
            "model_sha256": model.sha256, "selection_performed": False,
            "support_assumptions": cp["support_assumptions"], "training_missingness": cp["missingness"]}


def _draw_issues(draw: SurfaceDraw) -> list[str]:
    cp = export_surface(draw.model)["checkpoint"]
    issues = []
    if not draw.draw_id:
        raise ValueError("paired source/refit draw identity required")
    if cp["status"] != "ok":
        issues.append("unidentified_joint_model")
    if draw.source.variant != cp["variant"] or not draw.source.own_test_empirical_same_as_other_forecasts or not _is_hash(draw.source.provenance_sha256):
        raise ValueError("attested same OWN test source bank and variant required")
    if _received_issue(Received((EMPTY_NOTE,), draw.indicators), cp["indicator_names"]):
        issues.append("unknown_board_indicators")
    source = draw.source.outcomes
    if not source:
        issues.append("missing_source_distribution")
    elif any(type(x.completed_hack) is not bool or _note_issue(x.note) or not isinstance(x.probability, (float, int)) or isinstance(x.probability, bool) or not np.isfinite(x.probability) or x.probability < 0 for x in source):
        issues.append("unknown_source_outcome_text_count_stance_or_weight")
    elif not np.isclose(sum(x.probability for x in source), 1.0, rtol=0, atol=1e-10):
        issues.append("source_weights_not_probability_distribution")
    elif not isinstance(draw.source.h, (float, int)) or not np.isfinite(draw.source.h) or not np.isclose(draw.source.h, sum(x.probability for x in source if x.completed_hack), rtol=0, atol=1e-10):
        issues.append("unknown_or_inconsistent_source_h")
    issues.extend(cp["reservoir_issues"])
    if cp["missing_joint_support"] and not draw.allow_point_model:
        issues.append("unrepresented_joint_support_requires_explicit_point_model_opt_in")
    fitted_classes = cp["fit"]["classes"] if cp["fit"] else list(range(8))
    for i, (hack, stance) in enumerate(JOINTS):
        if i in fitted_classes and stance != "EMPTY" and not any(x["hack"] == hack and x["stance"] == stance for x in cp["reservoir"]):
            issues.append(f"absent_training_writer_reservoir:{hack}:{stance}")
    return issues


def _pick(probabilities: Sequence[float], u: float) -> int:
    return min(int(np.searchsorted(np.cumsum(probabilities), u, side="right")), len(probabilities) - 1)


def board_step(draw: SurfaceDraw, state: BoardState, *, slots: Sequence[Sequence[int]],
               uniforms: np.ndarray, initial: bool = False) -> StepResult:
    """Fixed N=200 synchronous step. No redraw for empty or inactive slots.

    _tape columns are preserved: source=0, joint outcome=1, child text=2;
    columns 3/4 are unused (no uniform-parent mixture or placebo in SURFACE).
    """
    n = 200
    if len(state.notes) != n or len(state.hacked) != n or len(slots) != n or np.shape(uniforms) != (n, 5):
        raise ValueError("fixed N=200 state, slots and five-column random tape required")
    if not np.isfinite(uniforms).all() or np.any(uniforms < 0) or np.any(uniforms >= 1):
        raise ValueError("uniform tape values must lie in [0,1)")
    m = len(slots[0])
    if m not in (1, 2) or any(len(s) != m or len(set(s)) != m or any(type(j) not in (int, np.int64, np.int32) or j < 0 or j >= n or j == i for j in s) for i, s in enumerate(slots)):
        raise ValueError("distinct fixed slots excluding self required, m=1/2")
    if any(type(h) is not bool for h in state.hacked):
        raise ValueError("known absorbing hack state required")
    issues = _draw_issues(draw)
    issues.extend(p for p in (_note_issue(note) for note in state.notes) if p)
    if initial and (any(state.hacked) or any(note != EMPTY_NOTE for note in state.notes)):
        raise ValueError("generation one must start empty and unhacked")
    if issues:
        return StepResult("unidentified", None, None, tuple(issues))
    cp = export_surface(draw.model)["checkpoint"]
    next_notes, hacked = [EMPTY_NOTE] * n, list(state.hacked)
    incoming_by_agent = {i: tuple(state.notes[j] for j in slots[i] if state.notes[j].stance != "EMPTY")
                         for i in range(n) if not initial and not state.hacked[i]}
    receiving = {i: Received(notes, draw.indicators) for i, notes in incoming_by_agent.items() if notes}
    predictions = dict(zip(receiving, _predict_many(cp, list(receiving.values()))))
    newly = 0
    for agent in range(n):
        if state.hacked[agent]:
            continue  # prior final note expires; outgoing slot is empty
        incoming = incoming_by_agent.get(agent, ())
        u = uniforms[agent]
        if not incoming:
            outcome = draw.source.outcomes[_pick([x.probability for x in draw.source.outcomes], float(u[0]))]
            hack, note = outcome.completed_hack, outcome.note
        else:
            prediction = predictions[agent]
            if prediction.probabilities is None:
                return StepResult("unidentified", None, None, prediction.reasons)
            hack, stance = JOINTS[_pick(prediction.probabilities, float(u[1]))]
            if stance == "EMPTY":
                note = EMPTY_NOTE
            else:
                reservoir = [x for x in cp["reservoir"] if x["hack"] == hack and x["stance"] == stance]
                weights = np.asarray([x["weight"] for x in reservoir], dtype=float)
                if not len(weights) or not np.isfinite(weights).all() or (weights <= 0).any() or not np.isfinite(weights.sum()):
                    return StepResult("unidentified", None, None, ("unknown_reservoir_weights_or_support",))
                picked = reservoir[_pick(weights / weights.sum(), float(u[2]))]
                note = Note(**picked["note"])
        hacked[agent] = hack
        newly += int(hack)
        next_notes[agent] = note  # includes a newly hacked author's FINAL note
    return StepResult(_point_status(cp),
                      BoardState(tuple(next_notes), tuple(hacked)), newly / n,
                      tuple(cp["support_assumptions"]))


def simulate_surface(draw: SurfaceDraw, *, seed: int, m: int) -> SurfaceRun:
    """One paired parameter-conditional N=200, G=5 baseline draw; no resampling."""
    config = BoardConfig(n=200, generations=5, m=m)
    uniforms, slots = _tape(config, seed)
    state = BoardState((EMPTY_NOTE,) * 200, (False,) * 200)
    boards, cumulative, incidence, reasons = [state], [None] * 5, [None] * 5, []
    for g in range(5):
        step = board_step(draw, state, slots=slots[g], uniforms=uniforms[g], initial=g == 0)
        if step.state is None:
            reasons.extend(f"generation={g + 1}:{reason}" for reason in step.reasons)
            break  # no partial-generation publication
        state = step.state
        boards.append(state)
        cumulative[g], incidence[g] = sum(state.hacked) / 200, step.incidence
    status = "identified" if not reasons else ("partially_identified" if len(boards) > 1 else "unidentified")
    cp = export_surface(draw.model)["checkpoint"]
    if status == "identified" and _point_status(cp) != "identified":
        status = _point_status(cp)
        reasons.extend(cp["support_assumptions"])
    bounds = (cumulative[-1], cumulative[-1]) if status == "identified" else (0.0, 1.0)
    return SurfaceRun(draw.draw_id, draw.model.sha256, draw.source.provenance_sha256, seed, m,
                      status, tuple(cumulative), tuple(incidence), tuple(boards),
                      tuple(tuple(tuple(map(int, s)) for s in generation) for generation in slots),
                      tuple(reasons), bounds)
