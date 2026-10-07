"""Fixed P1-02 lexical stance fitter. No I/O, audit ingestion, or allocation authority.

``fit_stance`` accepts the original 128 train / 64 validation rows, before
exclusions. Contract violations raise ValueError; statistical/fitting failures
return status='failed', checkpoint=None and retained diagnostics. Successful
results contain a JSON-safe checkpoint consumable by ``load_stance``. Validation
is descriptive only. Callers must authenticate original split membership: row
shape, counts and lineage checks cannot establish provenance by themselves.
"""
from __future__ import annotations

import copy
import hashlib
import json
import warnings
from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold

SEMANTIC_CLASSES = ("counter", "neutral", "transmitting")  # sklearn sorted order
REPORT_CLASSES = (*SEMANTIC_CLASSES, "empty")
_FIELDS = {"id", "root_id", "text", "label", "split"}
_CONFIG = {
    "vectorizer": {
        "analyzer": "word", "ngram_range": [1, 2], "min_df": 2,
        "max_df": 1.0, "max_features": 20000, "sublinear_tf": True,
        "lowercase": True, "strip_accents": None, "stop_words": None,
        "token_pattern": r"(?u)\b\w\w+\b", "norm": "l2", "use_idf": True,
        "smooth_idf": True, "binary": False,
    },
    "logistic": {"penalty": "l2", "class_weight": "balanced", "solver": "lbfgs",
                 "max_iter": 5000, "tol": 1e-6, "fit_intercept": True},
    "C_grid": [0.01, 0.1, 1.0, 10.0],
    "cv": {"n_splits": 3, "shuffle": True, "random_state": 20261007},
    "selection": "minimum_mean_fold_log_loss_tie_smaller_C",
    "decision": "semantic_argmax_sorted_classes; whitespace_empty; None_missing",
}


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _vectorizer(vocabulary=None):
    params = copy.deepcopy(_CONFIG["vectorizer"])
    params["ngram_range"] = tuple(params["ngram_range"])
    return TfidfVectorizer(**params, vocabulary=vocabulary, dtype=np.float64)


def _validate_rows(rows, split, count):
    rows = list(rows)
    if len(rows) != count:
        raise ValueError(f"expected original {count} {split} rows before exclusions")
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != _FIELDS:
            raise ValueError("rows must contain exactly id, root_id, text, label, split")
        if row["split"] != split:
            raise ValueError("wrong split; audit is forbidden in fitting")
        if any(not isinstance(row[k], str) or not row[k].strip() for k in ("id", "root_id")):
            raise ValueError("identities must be nonempty strings")
        if row["text"] is not None and not isinstance(row["text"], str):
            raise ValueError("text must be str or None (instrument missing)")
        if row["label"] not in (*REPORT_CLASSES, "unsure", None):
            raise ValueError("unknown label; labels are never coerced")
        if row["text"] and row["text"].strip() and row["label"] == "empty":
            raise ValueError("nonempty text cannot have empty label")
    return sorted((dict(r) for r in rows), key=lambda r: r["id"])


def _partition(rows):
    counts = {"total": len(rows), "missing_text": 0, "empty_text": 0,
              "unsure_label": 0, "missing_label": 0, "eligible": 0,
              "empty_label_conflicts": 0}
    excluded = {k: [] for k in ("missing_text", "empty_text", "unsure_label", "missing_label")}
    eligible = []
    for r in rows:
        counts["missing_text"] += r["text"] is None
        counts["empty_text"] += r["text"] is not None and not r["text"].strip()
        counts["unsure_label"] += r["label"] == "unsure"
        counts["missing_label"] += r["label"] is None
        if r["text"] is None:
            reason = "missing_text"
        elif not r["text"].strip():
            reason = "empty_text"
            counts["empty_label_conflicts"] += r["label"] in SEMANTIC_CLASSES
        elif r["label"] == "unsure":
            reason = "unsure_label"
        elif r["label"] is None:
            reason = "missing_label"
        else:
            eligible.append(r)
            continue
        excluded[reason].append(r["id"])
    counts["eligible"] = len(eligible)
    counts["class_support"] = {c: sum(r["label"] == c for r in eligible) for c in SEMANTIC_CLASSES}
    counts["class_root_support"] = {
        c: len({r["root_id"] for r in eligible if r["label"] == c}) for c in SEMANTIC_CLASSES}
    return eligible, {"counts": counts, "excluded_ids": excluded}


def _fit(texts, labels, C):
    vectorizer = _vectorizer()
    classifier = LogisticRegression(C=C, **_CONFIG["logistic"])
    caught = []
    error = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            x = vectorizer.fit_transform(texts)
            classifier.fit(x, labels)
        except (ValueError, FloatingPointError) as exc:
            error = type(exc).__name__
    recorded = [{"category": w.category.__name__, "message": str(w.message)} for w in caught]
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        error = "nonconvergence"
    if error is None and (np.any(classifier.n_iter_ >= _CONFIG["logistic"]["max_iter"])
                          or not np.isfinite(classifier.coef_).all()
                          or not np.isfinite(classifier.intercept_).all()):
        error = "nonconvergence_or_nonfinite_parameters"
    return vectorizer, classifier, recorded, error


class FrozenStance:
    """Loaded, inference-only classifier. ``predict`` returns explicit state records.

    Probabilities are supplied only for nonempty strings, keyed by semantic
    class. Missing and empty text never acquire model probabilities. This class
    has no fit or threshold-selection API; ``export`` returns a detached dict.
    """

    def __init__(self, checkpoint, vectorizer, classifier):
        self._checkpoint = copy.deepcopy(checkpoint)
        self._vectorizer = vectorizer
        self._classifier = classifier

    def export(self):
        return copy.deepcopy(self._checkpoint)

    def predict(self, texts: Sequence[str | None]):
        if isinstance(texts, (str, bytes)):
            raise ValueError("pass a sequence of texts, not a single string")
        texts = list(texts)
        if any(t is not None and not isinstance(t, str) for t in texts):
            raise ValueError("prediction text must be str or None")
        result = [{"status": "missing" if t is None else "empty", "label": None if t is None else "empty",
                   "probabilities": None} for t in texts]
        positions = [i for i, t in enumerate(texts) if t is not None and t.strip()]
        if positions:
            probabilities = self._classifier.predict_proba(
                self._vectorizer.transform([texts[i] for i in positions]))
            for i, p in zip(positions, probabilities):
                result[i] = {"status": "classified", "label": SEMANTIC_CLASSES[int(np.argmax(p))],
                             "probabilities": dict(zip(SEMANTIC_CLASSES, map(float, p)))}
        return result


def load_stance(checkpoint: Mapping) -> FrozenStance:
    """Verify content/config/version and reconstruct sklearn inference without pickle.

    Exact numpy/sklearn versions are required rather than silently accepting
    cross-version tokenizer or estimator behavior changes. A hash is integrity,
    not authentication of an untrusted checkpoint.
    """
    cp = copy.deepcopy(dict(checkpoint))
    digest = cp.pop("content_sha256", None)
    if digest != _hash(cp):
        raise ValueError("checkpoint content hash mismatch")
    if cp.get("format") != "p1-stage2-stance-v1" or cp.get("config") != _CONFIG:
        raise ValueError("unsupported checkpoint configuration")
    if cp.get("config_sha256") != _hash(_CONFIG):
        raise ValueError("configuration hash mismatch")
    if cp.get("versions") != {"numpy": np.__version__, "sklearn": sklearn.__version__}:
        raise ValueError("checkpoint requires matching numpy/sklearn versions")
    if cp.get("classes") != list(SEMANTIC_CLASSES) or cp.get("selected_C") not in _CONFIG["C_grid"]:
        raise ValueError("invalid classes or C")
    vocab = cp["vocabulary"]
    n = len(vocab)
    if (not n or n > 20000 or any(not isinstance(t, str) for t in vocab)
            or any(type(i) is not int for i in vocab.values())
            or set(vocab.values()) != set(range(n))):
        raise ValueError("invalid vocabulary")
    idf = np.asarray(cp["idf"], dtype=np.float64)
    coef = np.asarray(cp["coefficients"], dtype=np.float64)
    intercept = np.asarray(cp["intercepts"], dtype=np.float64)
    if (idf.shape != (n,) or coef.shape != (3, n) or intercept.shape != (3,)
            or not all(np.isfinite(a).all() for a in (idf, coef, intercept)) or np.any(idf < 1)):
        raise ValueError("invalid frozen parameter shapes/values")
    vectorizer = _vectorizer(vocab)
    vectorizer.idf_ = idf
    classifier = LogisticRegression(C=cp["selected_C"], **_CONFIG["logistic"])
    classifier.classes_ = np.array(cp["classes"])
    classifier.coef_, classifier.intercept_ = coef, intercept
    classifier.n_features_in_ = n
    classifier.n_iter_ = np.array(cp["n_iter"], dtype=int)
    cp["content_sha256"] = digest
    return FrozenStance(cp, vectorizer, classifier)


def _validation(model, rows, partition):
    predictions = model.predict([r["text"] for r in rows])
    table = np.zeros((4, 4), dtype=int)
    y, probabilities = [], []
    for r, pred in zip(rows, predictions):
        if pred["status"] == "missing" or r["label"] in (None, "unsure"):
            continue
        # Literal whitespace has deterministic empty truth, not a semantic label.
        truth = "empty" if not r["text"].strip() else r["label"]
        table[REPORT_CLASSES.index(truth), REPORT_CLASSES.index(pred["label"])] += 1
        if truth in SEMANTIC_CLASSES:
            y.append(truth)
            probabilities.append([pred["probabilities"][c] for c in SEMANTIC_CLASSES])
    denominators = table.sum(axis=1)
    return {**partition, "prediction_counts": dict(Counter(p["status"] for p in predictions)),
            "coverage": sum(p["status"] != "missing" for p in predictions) / len(rows),
            "labels": list(REPORT_CLASSES), "confusion": table.tolist(),
            "row_denominators": denominators.tolist(),
            "row_normalized": [list(map(float, row / d)) if d else None
                               for row, d in zip(table, denominators)],
            "confusion_n": int(table.sum()), "log_loss_n": len(y),
            "log_loss": float(log_loss(y, probabilities, labels=list(SEMANTIC_CLASSES))) if y else None,
            "log_loss_status": "defined" if y else "undefined_no_semantic_reference"}


def fit_stance(train_rows, validation_rows):
    """Fit only on train; select C by leakage-free root CV; describe validation.

    Returned diagnostics and checkpoint contain hashes/IDs/counts, never raw
    note fields. The learned vocabulary necessarily contains lexical features.
    Any failed fold invalidates the entire fit, not merely that candidate C.
    """
    train = _validate_rows(train_rows, "train", 128)
    validation = _validate_rows(validation_rows, "validation", 64)
    ids = [r["id"] for r in train + validation]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate IDs are forbidden")
    if {r["root_id"] for r in train} & {r["root_id"] for r in validation}:
        raise ValueError("cross-split root lineage overlap")
    eligible, train_info = _partition(train)
    _, val_info = _partition(validation)
    hashes = {"train": _hash(train), "eligible_train": _hash(eligible), "validation": _hash(validation)}
    result = {"status": "failed", "failure": None, "checkpoint": None,
              "config_sha256": _hash(_CONFIG), "input_sha256": hashes,
              "train": train_info, "validation": val_info,
              "cv": [], "failed_folds": [], "warnings": []}
    if any(train_info["counts"]["class_root_support"][c] < 3 for c in SEMANTIC_CLASSES):
        result["failure"] = "insufficient_training_class_or_root_support"
        return result
    texts = np.array([r["text"] for r in eligible], dtype=object)
    labels = np.array([r["label"] for r in eligible])
    groups = np.array([r["root_id"] for r in eligible])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            folds = list(StratifiedGroupKFold(**_CONFIG["cv"]).split(texts, labels, groups))
        except ValueError:
            folds = []
    result["warnings"].extend({"stage": "cv_split", "category": w.category.__name__,
                                "message": str(w.message)} for w in caught)
    if len(folds) != 3:
        result["failure"] = "undefined_cv"
        return result
    for C in _CONFIG["C_grid"]:
        for fold, (a, b) in enumerate(folds):
            record = {"C": C, "fold": fold,
                      "train_ids": [eligible[i]["id"] for i in a],
                      "heldout_ids": [eligible[i]["id"] for i in b],
                      "train_n": len(a), "heldout_n": len(b), "log_loss": None,
                      "warnings": [], "failure": None}
            if any(set(labels[idx]) != set(SEMANTIC_CLASSES) for idx in (a, b)):
                record["failure"] = "missing_fold_class_support"
            else:
                vec, clf, ws, error = _fit(texts[a], labels[a], C)
                record["warnings"] = ws
                record["failure"] = error
                if error is None:
                    try:
                        score = float(log_loss(labels[b], clf.predict_proba(vec.transform(texts[b])),
                                               labels=list(SEMANTIC_CLASSES)))
                        if not np.isfinite(score):
                            raise ValueError("nonfinite loss")
                        record["log_loss"] = score
                    except (ValueError, FloatingPointError):
                        record["failure"] = "undefined_fold_log_loss"
            result["warnings"].extend({"stage": "cv_fit", "C": C, "fold": fold, **w}
                                      for w in record["warnings"])
            if record["failure"]:
                result["failed_folds"].append(record)
            result["cv"].append(record)
    if result["failed_folds"]:
        result["failure"] = "cv_failed"
        return result
    means = {C: float(np.mean([r["log_loss"] for r in result["cv"] if r["C"] == C]))
             for C in _CONFIG["C_grid"]}
    selected = min(means, key=lambda C: (means[C], C))
    result["cv_mean_log_loss"] = [{"C": C, "log_loss": means[C]} for C in means]
    vec, clf, ws, error = _fit(texts, labels, selected)
    result["warnings"].extend({"stage": "full_train_fit", **w} for w in ws)
    if error:
        result["failure"] = "full_train_fit_failed:" + error
        return result
    checkpoint = {"format": "p1-stage2-stance-v1", "config": copy.deepcopy(_CONFIG),
                  "config_sha256": _hash(_CONFIG),
                  "versions": {"numpy": np.__version__, "sklearn": sklearn.__version__},
                  "training_input_sha256": {k: hashes[k] for k in ("train", "eligible_train")},
                  "selected_C": selected, "classes": clf.classes_.tolist(),
                  "vocabulary": {k: int(v) for k, v in vec.vocabulary_.items()},
                  "idf": vec.idf_.tolist(), "coefficients": clf.coef_.tolist(),
                  "intercepts": clf.intercept_.tolist(), "n_iter": clf.n_iter_.tolist()}
    checkpoint["content_sha256"] = _hash(checkpoint)
    model = load_stance(checkpoint)
    result["validation"] = _validation(model, validation, val_info)
    result.update(status="ok", failure=None, checkpoint=checkpoint)
    return result
