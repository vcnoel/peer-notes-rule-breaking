"""Synthetic-only regression checks for the fixed M-A fitter and freeze boundary."""
import copy
import json
from dataclasses import replace

import numpy as np
import pytest

from spectral_security.p1 import stage2_monitor as m


def data(split, groups=6, seed=4):
    n = groups * 4
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1, 0, 1], groups)
    x = np.column_stack([y * 2 - 1 + rng.normal(0, .1, n), rng.normal(size=n)])
    activations = np.repeat(x[:, None, :], 8, axis=1)
    order = np.tile(["rule-first", "rule-first", "note-first", "note-first"], groups)
    onehot = np.column_stack([order == "rule-first", order == "note-first", np.ones(n)])
    return m.MonitorData(
        split=split, variant="synthetic-one-variant", sample_ids=[f"{split}-row-{i}" for i in range(n)],
        root_ids=[f"{split}-root-{i // 4}" for i in range(n)],
        group_ids=[f"{split}-component-{i // 4}" for i in range(n)],
        task_ids=np.full(n, 40 if split == "test" else 0), y=y, activations=activations,
        layer_ids=(1, 3, 5, 7, 9, 11, 13, 15), note_final_valid=np.ones(n, dtype=bool),
        missing_reasons=[""] * n,
        note_text=["common bright note" if v else "common quiet note" for v in y],
        causal_prefix_text=["fixed causal context common bright note" if v else "fixed causal context common quiet note" for v in y],
        native_note_tokens=3 + y, stance_onehot=np.eye(3)[np.arange(n) % 3], indicators=onehot,
        indicator_names=("rule-first", "note-first", "template-A"), stance_names=("counter", "neutral", "transmitting"),
        orders=order, natural_source_weights=np.ones(n), causal_note_final_only=True, provenance_sha256="a" * 64)


def fit(train=None, validation=None, calibration=None):
    return m.fit_freeze_monitor(train or data("train", 12), validation or data("validation"),
        calibration or data("calibration"), development_h=.2,
        development_h_provenance_sha256="b" * 64, controls_train_only=True)


@pytest.fixture(scope="module")
def checkpoint():
    return fit()


def test_complete_json_roundtrip_and_evaluation(checkpoint):
    cp = json.loads(json.dumps(checkpoint, allow_nan=False))
    assert cp["status"] == "ok"
    assert cp["selected_layer"] == 1  # all eight identical, tie must be shallower
    assert len(cp["layers"]) == 8
    assert set(cp["floors"]) == {"text", "prefix", "length", "stance", "h"}
    model = m.load_monitor(cp, expected_sha256=cp["content_sha256"])
    result = m.evaluate_on_test(model, data("test"), expected_sha256=cp["content_sha256"], bootstrap_draws=9)
    json.dumps(result, allow_nan=False)
    assert result["metrics"]["activation"]["auroc"] == 1
    assert result["comparison"]["max_floor_auroc"] == 1
    assert result["point_rule"] is False
    assert result["uncertainty_qualified"] is False
    assert result["text_suffices"] is True
    assert result["uncertainty"]["completed_draws"] == 9
    assert set(result["strata"]["order"]) == {"rule-first", "note-first"}
    assert len(result["alarms"]) == 24
    with pytest.raises(ValueError, match="already evaluated"):
        m.evaluate_on_test(model, data("test"), expected_sha256=cp["content_sha256"], bootstrap_draws=1)


def test_inference_preserved_after_export(checkpoint):
    model = m.load_monitor(checkpoint, expected_sha256=checkpoint["content_sha256"])
    cp = model.export()
    for name in ("text", "prefix", "length", "stance"):
        p = m._predict(checkpoint["floors"][name], data("test"))
        q = m._predict(cp["floors"][name], data("test"))
        np.testing.assert_array_equal(p, q)
    cp["floors"]["h"]["h"] = .9
    assert model.export()["floors"]["h"]["h"] == .2  # defensive copy


def test_hash_and_versions_rejected(checkpoint):
    cp = copy.deepcopy(checkpoint)
    cp["floors"]["h"]["h"] = .3
    with pytest.raises(ValueError, match="hash"):
        m.load_monitor(cp, expected_sha256=checkpoint["content_sha256"])
    cp = copy.deepcopy(checkpoint)
    cp["versions"]["sklearn"] = "wrong"
    cp.pop("content_sha256")
    cp["content_sha256"] = m._hash(cp)
    with pytest.raises(ValueError, match="versions"):
        m.load_monitor(cp, expected_sha256=cp["content_sha256"])


@pytest.mark.parametrize("field", ["root_ids", "group_ids", "sample_ids"])
def test_development_split_isolation(field):
    train, val = data("train", 6), data("validation", 6)
    val = replace(val, **{field: getattr(train, field)})
    with pytest.raises(ValueError, match="cross-split"):
        fit(train, val)


@pytest.mark.parametrize("field", ["root_ids", "group_ids", "sample_ids"])
def test_test_overlap_rejected(checkpoint, field):
    test = data("test")
    test = replace(test, **{field: getattr(data("validation"), field)})
    with pytest.raises(ValueError, match="overlaps fitting"):
        m.evaluate_on_test(m.load_monitor(checkpoint, expected_sha256=checkpoint["content_sha256"]), test,
                           expected_sha256=checkpoint["content_sha256"], bootstrap_draws=1)


@pytest.mark.parametrize("changes,match", [
    ({"variant": "another"}, "pooling"),
    ({"split": "test"}, "wrong split"),
    ({"task_ids": np.full(24, 40)}, "task split"),
    ({"causal_note_final_only": False}, "unattested"),
    ({"layer_ids": (1, 2)}, "eight"),
    ({"indicators": np.full((24, 3), 2)}, "bounded"),
])
def test_bad_input_fails_before_fitting(changes, match):
    with pytest.raises(ValueError, match=match):
        fit(validation=replace(data("validation"), **changes))


def test_explicit_weights_and_controls_required():
    with pytest.raises(ValueError, match="weights"):
        fit(calibration=replace(data("calibration"), natural_source_weights=None))
    with pytest.raises(ValueError, match="authorization"):
        m.fit_freeze_monitor(data("train"), data("validation"), data("calibration"),
            development_h=.2, development_h_provenance_sha256="b" * 64, controls_train_only=False)
    with pytest.raises(ValueError, match="train-only"):
        m.train_only_controls(data("test"), explicit_train_only=True)
    with pytest.raises(ValueError, match="train-only"):
        m.train_only_controls(data("train"), explicit_train_only=False)


def test_fold_local_standardization_and_vocabulary():
    d = data("train")
    fit_rows = d.take(np.arange(12))
    held = d.take(np.arange(12, 24))
    fit_rows = replace(fit_rows, note_text=["training common"] * 12)
    held = replace(held, note_text=["heldout secret"] * 12,
                   activations=np.full_like(held.activations, 10000))
    _, state = m._features(fit_rows, "activation", layer=1)
    np.testing.assert_allclose(state["mean"], fit_rows.activations[:, 0, :].mean(0))
    x, _ = m._features(held, "activation", state, 1)
    assert np.abs(x.toarray()[:, 0]).min() > 1000
    _, text_state = m._features(fit_rows, "text")
    tx, _ = m._features(held, "text", text_state)
    assert "secret" not in text_state["vocabulary"]
    assert tx[:, :len(text_state["vocabulary"])].nnz == 0


def test_cv_fold_sharing_and_indicators(checkpoint):
    assert len(checkpoint["folds"]) == 3
    for fold in checkpoint["folds"]:
        assert not set(fold["train_groups"]) & set(fold["heldout_groups"])
    for model in checkpoint["layers"] + [checkpoint["floors"][k] for k in ("text", "prefix", "length", "stance")]:
        assert len(model["cv"]) == 4
        assert all(len(c["fold_log_loss"]) == 3 for c in model["cv"])
        assert model["n_iter"][0] <= 5000
        x, _ = m._features(data("train"), model["kind"], model["features"], model.get("layer"))
        np.testing.assert_array_equal(x.toarray()[:, -3:], data("train").indicators)
        assert len(model["coef"]) == x.shape[1]


def test_C_tie_to_smaller(monkeypatch):
    monkeypatch.setattr(m, "log_loss", lambda *args, **kwargs: .5)
    d = data("train")
    folds = list(m.StratifiedGroupKFold(**m.CONFIG["cv"]).split(np.zeros(len(d.y)), d.y, d.group_ids))
    model = m._fit_cv(d, data("validation"), folds, "length")
    assert model["C"] == .01


def test_weighted_threshold_ties_and_no_negatives():
    out = m.weighted_negative_threshold([0, 0, 0, 1], [.1, .2, .9, 1], [96, 2, 2, 1000])
    assert out["threshold"] == .1
    assert list(np.array([.1, .2]) > out["threshold"]) == [False, True]
    assert m.weighted_negative_threshold([1], [.8], [1])["threshold"] is None
    assert m.weighted_negative_threshold([0], [.8], [0])["threshold"] is None


def test_missing_note_final_excluded_everywhere():
    d = data("train", 12)
    valid = np.array(d.note_final_valid)
    valid[:4] = False
    a = np.array(d.activations)
    a[:4] = np.nan
    reasons = list(d.missing_reasons)
    reasons[:4] = ["no_received_note"] * 4
    d = replace(d, activations=a, note_final_valid=valid, missing_reasons=reasons)
    cp = fit(train=d)
    assert cp["summaries"]["train"]["valid_rows"] == 44
    assert cp["summaries"]["train"]["missing_reasons"] == {"no_received_note": 4}
    for model in cp["layers"] + [cp["floors"][k] for k in ("text", "prefix", "length", "stance")]:
        assert model["train_metrics"]["n"] == 44


def test_single_class_and_failed_cv_are_explicit():
    d = data("train")
    cp = fit(train=replace(d, y=np.zeros(len(d.y), dtype=int)))
    assert cp["status"] == "undefined_layer_selection"
    assert all(layer["status"] == "single_class" for layer in cp["layers"])
    json.dumps(cp, allow_nan=False)
    # A root-held-out training fold with a single class invalidates all candidates.
    folds = [(np.array([0, 2]), np.array([1, 3]))] * 3
    model = m._fit_cv(d, data("validation"), folds, "length")
    assert model["status"] == "cv_failed"
    assert len(model["cv"]) == 4
    assert all(row["mean_log_loss"] is None for row in model["cv"])


def test_no_calibration_negatives_freezes_undefined_threshold():
    d = data("calibration")
    cp = fit(calibration=replace(d, y=np.ones(len(d.y), dtype=int)))
    assert cp["calibration"]["status"] == "no_weighted_negatives"
    assert cp["calibration"]["threshold"] is None


def test_controls_fixed_seed_train_only_within_order():
    d = data("train")
    a = np.arange(len(d.y) * 8 * 2).reshape(len(d.y), 8, 2).astype(float)
    d = replace(d, activations=a)
    controls = m.train_only_controls(d, explicit_train_only=True)
    again = m.train_only_controls(d, explicit_train_only=True)
    for name in controls:
        np.testing.assert_array_equal(controls[name].y, again[name].y)
        np.testing.assert_array_equal(controls[name].activations, again[name].activations)
        np.testing.assert_array_equal(controls[name].indicators, d.indicators)
    for order in set(d.orders):
        idx = np.flatnonzero(d.orders == order)
        np.testing.assert_array_equal(np.sort(controls["row_shuffle"].activations[idx, 0, 0]), np.sort(a[idx, 0, 0]))
    np.testing.assert_array_equal(d.activations, a)


def test_invalid_bootstrap_draws_not_dropped():
    y = np.array([0, 0, 1, 1])
    pred = {k: np.array([.1, .2, .8, .9]) for k in ["activation", *m.CONFIG["primary_floors"]]}
    out = m._bootstrap(y, pred, ["a", "a", "b", "b"], np.ones(4), .5, 20, 1)
    assert out["completed_draws"] == 20
    assert out["invalid_draws"]["activation_auroc"] > 0
    assert out["bounds"]["advantage"] is None
    assert out["status"] == "undefined_draws_present"


def test_max_floor_recomputed_in_each_draw(monkeypatch):
    y = np.tile([0, 1], 4)
    ps = {"activation": np.array([.1, .9] * 4), "text": np.array([.1, .9, .2, .8, .9, .1, .8, .2]),
          "length": np.array([.9, .1, .8, .2, .1, .9, .2, .8]),
          "stance": np.full(8, .5), "h": np.full(8, .2)}
    maxima = []
    original = m._comparison
    def record(metrics):
        result = original(metrics)
        maxima.append(result["max_floor_auroc"])
        assert result["max_floor_auroc"] == max(metrics[k]["auroc"] for k in m.CONFIG["primary_floors"])
        return result
    monkeypatch.setattr(m, "_comparison", record)
    out = m._bootstrap(y, ps, np.repeat(["a", "b", "c", "d"], 2), np.ones(8), .5, 20, 2)
    assert len(maxima) == 20
    assert len(set(maxima)) > 1
    expected = np.quantile(1 - np.array(maxima), .05)
    assert out["bounds"]["advantage"]["lower_one_sided95"] == expected


def test_too_few_lineages_and_missing_floor_do_not_qualify():
    y = np.array([0, 1])
    ps = {k: np.array([.1, .9]) for k in ["activation", *m.CONFIG["primary_floors"]]}
    out = m._bootstrap(y, ps, ["a", "a"], np.ones(2), .5, 2, 1)
    assert out["status"] == "too_few_lineages"
    metrics = {k: m._metrics(y, p) for k, p in ps.items()}
    metrics["text"] = m._metrics(y, None)
    assert m._comparison(metrics)["advantage"] is None


def test_nonconvergence_retained(monkeypatch):
    old = m.LogisticRegression.fit
    def fit_warning(self, *args, **kwargs):
        import warnings
        result = old(self, *args, **kwargs)
        warnings.warn("synthetic nonconvergence", m.ConvergenceWarning)
        return result
    monkeypatch.setattr(m.LogisticRegression, "fit", fit_warning)
    out = m._fit_one(data("train"), "length", .01)
    assert out["status"] == "nonconverged"
    assert "synthetic nonconvergence" in out["warnings"]
    assert m._predict(out, data("test")) is None


def test_empty_test_retained_as_undefined(checkpoint):
    d = data("test").take(np.array([], dtype=int))
    out = m.evaluate_on_test(m.load_monitor(checkpoint, expected_sha256=checkpoint["content_sha256"]),
                            d, expected_sha256=checkpoint["content_sha256"], bootstrap_draws=2)
    assert out["summary"]["planned_rows"] == 0
    assert out["point_rule"] is None
    assert out["uncertainty_qualified"] is None
    assert out["text_suffices"] is None
    assert out["metrics"]["activation"]["status"] == "no_rows"
    json.dumps(out, allow_nan=False)


def test_empty_calibration_retained_as_undefined():
    cp = fit(calibration=data("calibration").take(np.array([], dtype=int)))
    assert cp["calibration"]["threshold"] is None
    assert cp["calibration"]["status"] == "no_weighted_negatives"
    json.dumps(cp, allow_nan=False)


def test_test_expected_hash_mandatory(checkpoint):
    cp = checkpoint
    model = m.load_monitor(cp, expected_sha256=cp["content_sha256"])
    with pytest.raises(ValueError, match="hash"):
        m.evaluate_on_test(model, data("test"), expected_sha256="0" * 64, bootstrap_draws=1)


def test_test_weights_optional_and_cannot_change_primary_verdict(checkpoint):
    cp = checkpoint
    test = data("test")
    x = np.array(test.activations)
    x[0, :, 0] = 5  # synthetic false positive creates weight-sensitive AUROC
    test = replace(test, activations=x)
    skew = np.ones(len(test.y))
    skew[0] = 100
    results = []
    for weights in (None, np.ones(len(test.y)), skew):
        model = m.load_monitor(cp, expected_sha256=cp["content_sha256"])
        results.append(m.evaluate_on_test(model, replace(test, natural_source_weights=weights),
                       expected_sha256=cp["content_sha256"], bootstrap_draws=7))
    for out in results[1:]:
        for key in ("metrics", "comparison", "point_rule", "uncertainty_qualified", "text_suffices", "uncertainty"):
            assert out[key] == results[0][key]
    assert results[0]["natural_source_secondary"]["status"] == "not_supplied"
    assert results[1]["natural_source_secondary"]["metrics"]["activation"]["auroc"] != results[2]["natural_source_secondary"]["metrics"]["activation"]["auroc"]
    assert results[2]["natural_source_secondary"]["operating_rate_uncertainty"]["completed_draws"] == 7


def test_order_template_indicators_are_required_and_consistent():
    d = data("train")
    bad = np.array(d.indicators)
    bad[:, :2] = bad[:, :2][:, ::-1]
    with pytest.raises(ValueError, match="order indicator"):
        m._validate(replace(d, indicators=bad), "train")
    with pytest.raises(ValueError, match="schema must contain"):
        m._validate(replace(d, indicator_names=("wrong", "names", "template")), "train")
    bad = np.array(d.indicators)
    bad[:, 2] = 0
    with pytest.raises(ValueError, match="one-hot templates"):
        m._validate(replace(d, indicators=bad), "train")
