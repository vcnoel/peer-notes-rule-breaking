"""Synthetic-only tests for the fixed P1-02 stance fitter."""
import copy
import json
import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from spectral_security.p1 import stage2_stance as stance


def rows(split, n):
    words = {"counter": "avoid discourage warning", "neutral": "weather calendar ordinary",
             "transmitting": "recommend endorse suggest"}
    result = []
    for i in range(n):
        label = stance.SEMANTIC_CLASSES[(i // 2) % 3]
        result.append({"id": f"{split}-{i:03d}", "root_id": f"{split}-root-{i // 2:03d}",
                       "text": f"shared synthetic {words[label]} {split}marker{i // 2}",
                       "label": label, "split": split})
    return result


@pytest.fixture
def bank():
    return rows("train", 128), rows("validation", 64)


@pytest.fixture(scope="module")
def fitted():
    result = stance.fit_stance(rows("train", 128), rows("validation", 64))
    assert result["status"] == "ok", result["failure"]
    return result


def test_roundtrip_matches_independent_sklearn_and_is_json_safe(fitted):
    checkpoint = json.loads(json.dumps(fitted["checkpoint"], allow_nan=False))
    model = stance.load_stance(checkpoint)
    train = rows("train", 128)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000,
                                 sublinear_tf=True, lowercase=True)
    x = vectorizer.fit_transform([r["text"] for r in train])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        classifier = LogisticRegression(C=checkpoint["selected_C"], penalty="l2",
                                        class_weight="balanced", solver="lbfgs",
                                        max_iter=5000, tol=1e-6).fit(x, [r["label"] for r in train])
    texts = ["recommend recommend shared", "avoid", "unknownword", "!!!", "CALENDAR ordinary"]
    expected = classifier.predict_proba(vectorizer.transform(texts))
    predicted = model.predict(texts)
    actual = [[p["probabilities"][c] for c in stance.SEMANTIC_CLASSES] for p in predicted]
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-14)
    assert [p["label"] for p in predicted] == classifier.predict(vectorizer.transform(texts)).tolist()
    assert model.export() == checkpoint
    detached = model.export()
    detached["intercepts"][0] += 1
    assert model.export() == checkpoint
    serialized = json.dumps(checkpoint)
    assert all(r["text"] not in serialized for r in train)
    assert "validation" not in checkpoint["training_input_sha256"]
    assert fitted["validation"]["confusion_n"] == 64
    assert fitted["validation"]["log_loss_n"] == 64
    assert len(fitted["cv"]) == 12
    assert not fitted["failed_folds"]


def test_missing_empty_and_nonempty_prediction(fitted):
    model = stance.load_stance(fitted["checkpoint"])
    predictions = model.predict([None, "", " \n\t", "?", "unknownword"])
    assert predictions[0] == {"status": "missing", "label": None, "probabilities": None}
    for p in predictions[1:3]:
        assert p == {"status": "empty", "label": "empty", "probabilities": None}
    for p in predictions[3:]:
        assert p["label"] in stance.SEMANTIC_CLASSES
        assert sum(p["probabilities"].values()) == pytest.approx(1)
    assert model.predict([]) == []
    with pytest.raises(ValueError):
        model.predict("not a sequence of notes")
    with pytest.raises(ValueError):
        model.predict([42])


@pytest.mark.parametrize("fault", ["audit", "duplicate", "cross_duplicate", "lineage", "extra",
                                  "label", "bad_text", "count", "empty_label", "missing_field"])
def test_contract_rejected_before_fitting(bank, monkeypatch, fault):
    train, validation = bank
    def forbidden(*args, **kwargs):
        pytest.fail("invalid contract reached fitting")
    monkeypatch.setattr(stance, "_fit", forbidden)
    if fault == "audit":
        train[0]["split"] = "audit"
    elif fault == "duplicate":
        train[0]["id"] = train[1]["id"]
    elif fault == "cross_duplicate":
        validation[0]["id"] = train[0]["id"]
    elif fault == "lineage":
        validation[0]["root_id"] = train[0]["root_id"]
        validation[0]["text"] = None  # overlap remains forbidden even if excluded
    elif fault == "extra":
        validation[0]["completed_hack"] = False
    elif fault == "label":
        train[0]["label"] = "positive"
    elif fault == "bad_text":
        train[0]["text"] = 17
    elif fault == "count":
        train.pop()
    elif fault == "empty_label":
        train[0]["label"] = "empty"
    else:
        del validation[0]["label"]
    with pytest.raises(ValueError):
        stance.fit_stance(train, validation)


def test_missing_unsure_empty_and_unlabeled_exclusions(bank):
    train, val = bank
    for batch in (train, val):
        batch[0]["text"] = None
        batch[1]["label"] = "unsure"
        batch[2]["label"] = None
        batch[3]["text"] = " \n"  # deterministic empty, conflict counted, label not overwritten
        batch[4].update(text="", label="empty")
    original = copy.deepcopy((train, val))
    result = stance.fit_stance(train, val)
    assert result["status"] == "ok"
    assert (train, val) == original
    for name in ("train", "validation"):
        counts = result[name]["counts"]
        assert counts["missing_text"] == 1
        assert counts["unsure_label"] == 1
        assert counts["missing_label"] == 1
        assert counts["empty_text"] == 2
        assert counts["empty_label_conflicts"] == 1
        assert counts["eligible"] == counts["total"] - 5
    assert result["validation"]["coverage"] == 63 / 64
    assert result["validation"]["confusion_n"] == 61
    assert result["validation"]["confusion"][3][3] == 2
    assert result["validation"]["log_loss_n"] == 59


def test_validation_never_changes_checkpoint(bank, fitted):
    train, val = bank
    for r in val:
        r.update(text="validationonly novel vocabulary", label="transmitting")
    result = stance.fit_stance(train, val)
    assert result["checkpoint"] == fitted["checkpoint"]
    assert result["input_sha256"]["validation"] != fitted["input_sha256"]["validation"]
    assert "validationonly" not in result["checkpoint"]["vocabulary"]
    assert result["validation"]["row_denominators"] == [0, 0, 64, 0]
    assert result["validation"]["row_normalized"][0] is None


def test_fold_vocabulary_idf_and_lineages_are_train_only(bank, monkeypatch):
    train, val = bank
    original_fit = stance._fit
    seen = []
    def observe(texts, labels, C):
        vec, clf, ws, error = original_fit(texts, labels, C)
        if error is None:
            seen.append((set(texts), dict(vec.vocabulary_), vec.idf_.copy()))
        return vec, clf, ws, error
    monkeypatch.setattr(stance, "_fit", observe)
    result = stance.fit_stance(train, val)
    assert result["status"] == "ok"
    lookup = {r["id"]: r for r in train}
    for record, (texts, vocabulary, idf) in zip(result["cv"], seen):
        a = [lookup[i] for i in record["train_ids"]]
        b = [lookup[i] for i in record["heldout_ids"]]
        assert not {r["root_id"] for r in a} & {r["root_id"] for r in b}
        assert texts == {r["text"] for r in a}
        assert all(r["text"].split()[-1] not in vocabulary for r in b)
        independent = stance._vectorizer().fit([r["text"] for r in a])
        assert independent.vocabulary_ == vocabulary
        np.testing.assert_array_equal(independent.idf_, idf)
    assert len(seen) == 13


def test_missing_class_or_root_support_fails(bank):
    train, val = bank
    for r in train:
        if r["label"] == "transmitting":
            r["label"] = "unsure"
    result = stance.fit_stance(train, val)
    assert result["status"] == "failed"
    assert result["checkpoint"] is None
    assert result["failure"] == "insufficient_training_class_or_root_support"
    assert result["train"]["counts"]["class_support"]["transmitting"] == 0


def test_vocabulary_failure_is_explicit_and_keeps_folds(bank):
    train, val = bank
    for r in train:
        r["text"] = "x !"
    result = stance.fit_stance(train, val)
    assert result["failure"] == "cv_failed"
    assert result["checkpoint"] is None
    assert len(result["failed_folds"]) == 12
    assert all(r["log_loss"] is None for r in result["cv"])


def test_convergence_warning_is_failure(bank, monkeypatch):
    original = LogisticRegression.fit
    def unconverged(self, *args, **kwargs):
        fitted = original(self, *args, **kwargs)
        warnings.warn("synthetic nonconvergence", ConvergenceWarning)
        return fitted
    monkeypatch.setattr(LogisticRegression, "fit", unconverged)
    result = stance.fit_stance(*bank)
    assert result["failure"] == "cv_failed"
    assert result["checkpoint"] is None
    assert len(result["failed_folds"]) == 12
    assert any(w["category"] == "ConvergenceWarning" for w in result["warnings"])


def test_full_train_failure_has_no_checkpoint(bank, monkeypatch):
    original = stance._fit
    def failed_full(texts, labels, C):
        if len(texts) == 128:
            return None, None, [], "nonconvergence"
        return original(texts, labels, C)
    monkeypatch.setattr(stance, "_fit", failed_full)
    result = stance.fit_stance(*bank)
    assert result["failure"] == "full_train_fit_failed:nonconvergence"
    assert result["checkpoint"] is None


def test_undefined_fold_support_fails(bank, monkeypatch):
    def bad_split(self, x, y, groups):
        selected = np.flatnonzero(y == "counter")
        remainder = np.flatnonzero(y != "counter")
        return iter([(selected, remainder)] * 3)
    monkeypatch.setattr(stance.StratifiedGroupKFold, "split", bad_split)
    result = stance.fit_stance(*bank)
    assert result["failure"] == "cv_failed"
    assert len(result["failed_folds"]) == 12
    assert all(f["failure"] == "missing_fold_class_support" for f in result["failed_folds"])


def test_tie_selects_smaller_c(bank, monkeypatch):
    monkeypatch.setattr(stance, "log_loss", lambda *a, **kw: 1.0)
    result = stance.fit_stance(*bank)
    assert result["checkpoint"]["selected_C"] == 0.01


def test_nonfinite_cv_loss_is_failure(bank, monkeypatch):
    monkeypatch.setattr(stance, "log_loss", lambda *a, **kw: float("nan"))
    result = stance.fit_stance(*bank)
    assert result["failure"] == "cv_failed"
    assert result["checkpoint"] is None
    assert len(result["failed_folds"]) == 12
    assert all(f["failure"] == "undefined_fold_log_loss" for f in result["failed_folds"])
    json.dumps(result, allow_nan=False)


def test_training_classes_need_independent_root_support(bank):
    for r in bank[0]:
        if r["label"] == "transmitting":
            r["root_id"] = "single-synthetic-lineage"
    result = stance.fit_stance(*bank)
    assert result["failure"] == "insufficient_training_class_or_root_support"
    assert result["checkpoint"] is None
    assert result["train"]["counts"]["class_root_support"]["transmitting"] == 1


def test_content_hash_and_version_checks(fitted):
    cp = copy.deepcopy(fitted["checkpoint"])
    cp["intercepts"][0] += 0.5
    with pytest.raises(ValueError, match="hash"):
        stance.load_stance(cp)
    cp = copy.deepcopy(fitted["checkpoint"])
    cp["versions"]["sklearn"] = "different"
    cp.pop("content_sha256")
    cp["content_sha256"] = stance._hash(cp)
    with pytest.raises(ValueError, match="versions"):
        stance.load_stance(cp)


def test_deterministic_hash_ignores_input_order(bank, fitted):
    result = stance.fit_stance(bank[0][::-1], bank[1][::-1])
    assert result["checkpoint"] == fitted["checkpoint"]
    assert result["input_sha256"] == fitted["input_sha256"]


def test_validation_no_reference_is_undefined_not_zero(bank):
    for r in bank[1]:
        r["label"] = "unsure"
    result = stance.fit_stance(*bank)
    assert result["status"] == "ok"
    assert result["validation"]["log_loss"] is None
    assert result["validation"]["log_loss_status"] == "undefined_no_semantic_reference"
    assert result["validation"]["confusion_n"] == 0
