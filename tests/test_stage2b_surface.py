"""Tiny synthetic-only CPU checks. No actual notes, models, jobs or fixtures."""
from dataclasses import replace
import json

import numpy as np
import pytest

from spectral_security.p1 import stage2b_surface as s
from spectral_security.p1.stage2_forecast import BoardConfig, _tape

ATTEST = s.Attestations(True, True, True, True, True, True, "a" * 64)
NAMES = ("order:rule-first", "order:note-first", "template:synthetic")
INDICATORS = (1.0, 0.0, 1.0)


def data(joints=s.JOINTS, groups=3):
    rows = []
    for root in range(groups):
        for j, (hack, stance) in enumerate(joints):
            incoming = s.Note(f"synthetic common input token class{j}", 5 + j, s.STANCES[j % 3])
            child = s.EMPTY_NOTE if stance == "EMPTY" else s.Note(f"synthetic child class{j} root{root}", 8 + j, stance)
            rows.append(s.TrainingRow(f"row{root}-{j}", f"root{root}", f"group{root}",
                                      s.Received((incoming,), INDICATORS), hack, stance,
                                      child, float(root + 1), "rewrite_writer", True))
    return s.SurfaceData("train", "synthetic-variant", NAMES, tuple(rows))


@pytest.fixture(scope="module")
def fitted():
    model = s.fit_surface(data(), attestations=ATTEST)
    assert model.status == "ok"
    return model


def source(hack=False, note=s.EMPTY_NOTE):
    return s.SourceBank("synthetic-variant", (s.SourceOutcome(hack, note, 1.0),),
                        float(hack) if hack is not None else None, "b" * 64, True)


def draw(model, bank=None, **kwargs):
    return s.SurfaceDraw("paired-draw-7", model, bank or source(), INDICATORS, **kwargs)


def checkpoint(model):
    return s.export_surface(model)["checkpoint"]


def test_fixed_recipe_folds_and_joint_prediction(fitted):
    cp = checkpoint(fitted)
    assert cp["config"]["C_grid"] == [.01, .1, 1., 10.]
    assert cp["config"]["logistic"]["class_weight"] == "balanced"
    assert cp["config"]["logistic"]["max_iter"] == 5000
    assert cp["config"]["logistic"]["tol"] == 1e-6
    assert len(cp["cv"]) == 4 and all(len(x["folds"]) == 3 for x in cp["cv"])
    assert cp["fit"]["C"] == min(cp["cv"], key=lambda x: (x["mean_log_loss"], x["C"]))["C"]
    assert len(cp["folds"]) == 3
    for fold in cp["folds"]:
        assert not set(fold["train_groups"]) & set(fold["heldout_groups"])
        assert not set(fold["train_ids"]) & set(fold["heldout_ids"])
    assert cp["missing_joint_support"] == []
    p = s.predict_joint(fitted, data().rows[0].received)
    assert p.status == "identified" and len(p.probabilities) == 8
    assert sum(p.probabilities) == pytest.approx(1)
    assert all(x > 0 for x in p.probabilities)
    assert len(cp["reservoir"]) == 18


def test_roundtrip_freeze_and_tamper(fitted):
    envelope = json.loads(json.dumps(s.export_surface(fitted)))
    loaded = s.load_surface(envelope, expected_sha256=fitted.sha256)
    assert loaded == fitted
    assert s.predict_joint(loaded, data().rows[0].received) == s.predict_joint(fitted, data().rows[0].received)
    envelope["checkpoint"]["reservoir"][0]["note"]["text"] = "tamper"
    with pytest.raises(ValueError, match="integrity"):
        s.load_surface(envelope, expected_sha256=fitted.sha256)
    with pytest.raises(ValueError, match="integrity"):
        s.export_surface(replace(fitted, payload=fitted.payload + " "))


def test_no_refit_on_unknown_test_words(fitted):
    before = s.export_surface(fitted)
    received = s.Received((s.Note("unseenword testonlyword", 200, "T"),), INDICATORS)
    assert s.predict_joint(fitted, received).status == "identified"
    assert s.export_surface(fitted) == before
    assert "testonlyword" not in checkpoint(fitted)["fit"]["features"]["vocabulary"]


def test_pair_serialization_count_and_stance(fitted):
    a, b = s.Note("synthetic alpha", 7, "T"), s.Note("synthetic beta", 13, "C")
    r = s.Received((a, b), INDICATORS)
    assert s.serialize_received(r) == s.NOTE_HEADING + a.text + "\n\n" + s.NOTE_HEADING + b.text
    assert s.serialize_received(s.Received((b, a), INDICATORS)) != s.serialize_received(r)
    state = checkpoint(fitted)["fit"]["features"]
    features, _ = s._features([r], state)
    values = features.toarray()[0]
    k = len(state["vocabulary"])
    assert values[k] == pytest.approx((np.log1p(20) - state["length_mean"]) / state["length_scale"])
    assert list(values[k + 1:k + 5]) == [.5, .5, 0, 0]
    assert s.predict_joint(fitted, r).status == "identified"


@pytest.mark.parametrize("field,value,reason", [
    ("completed_hack", None, "missing_completed_hack"),
    ("writer_stance", None, "missing_writer_stance_joint_label"),
])
def test_missing_labels_retained_not_relabelled(field, value, reason):
    d = data()
    rows = (replace(d.rows[0], **{field: value}),) + d.rows[1:]
    model = s.fit_surface(replace(d, rows=rows), attestations=ATTEST)
    cp = checkpoint(model)
    assert model.status == "ok"
    assert len(cp["ledger"]) == len(rows)
    assert reason in cp["ledger"][0]["issues"]
    assert cp["ledger"][0]["usable_for_fit"] is False
    assert cp["missingness"]["planned_count"] == 24
    assert cp["missingness"]["usable_count"] == 23
    assert cp["missingness"]["excluded_rows"] == [{"sample_id": rows[0].sample_id, "reasons": [reason]}]
    assert cp["missingness"]["forecast_identification_bounds"] == [0, 1]
    assert cp["training_ids"] == [r.sample_id for r in rows]
    assert len(cp["folds"]) == 3 and len(cp["cv"]) == 4
    for fold in cp["folds"]:
        assert rows[0].sample_id not in fold["train_ids"] + fold["heldout_ids"]
    prediction = s.predict_joint(model, rows[1].received)
    assert prediction.probabilities is not None
    assert prediction.status == "point_model_unidentified_missingness"
    # No new opt-in gate: the usable-subset point model remains runnable,
    # but it cannot claim identification for missing planned training rows.
    run = s.simulate_surface(draw(model), seed=1, m=1)
    assert run.status == "point_model_unidentified_missingness"
    assert run.cumulative == (0, 0, 0, 0, 0) and run.final_bounds == (0, 1)
    planned_bounds = cp["missingness"]["planned_outcome_bounds"]
    assert planned_bounds["unknown_joint_count"] == 1
    if field == "completed_hack":
        assert planned_bounds["completed_hack"] == [12 / 24, 13 / 24]
    else:
        assert planned_bounds["completed_hack"] == [.5, .5]
    assert s.load_surface(s.export_surface(model), expected_sha256=model.sha256) == model


def test_absent_classes_fit_but_not_claimed_identified():
    model = s.fit_surface(data(joints=((False, "EMPTY"), (True, "EMPTY"))), attestations=ATTEST)
    assert model.status == "ok"
    cp = checkpoint(model)
    assert len(cp["missing_joint_support"]) == 6
    p = s.predict_joint(model, data().rows[0].received)
    assert p.status == "point_model_unidentified_support"
    assert p.absent_classes == (0, 1, 2, 4, 5, 6)
    assert all(p.probabilities[i] == 0 for i in p.absent_classes)
    assert sum(p.probabilities) == pytest.approx(1)
    refused = s.simulate_surface(draw(model), seed=1, m=1)
    assert refused.status == "unidentified" and refused.final_bounds == (0, 1)
    assumed = s.simulate_surface(draw(model, allow_point_model=True), seed=1, m=1)
    assert assumed.status == "point_model_unidentified_support"
    assert assumed.cumulative == (0, 0, 0, 0, 0) and assumed.final_bounds == (0, 1)
    assert assumed.reasons


def test_single_class_and_insufficient_roots():
    model = s.fit_surface(data(joints=((False, "T"),)), attestations=ATTEST)
    assert "single_class" in checkpoint(model)["reasons"]
    model = s.fit_surface(data(groups=2), attestations=ATTEST)
    assert "insufficient_cv_groups" in checkpoint(model)["reasons"]


def test_single_class_cv_fold_is_not_skipped():
    d = data(joints=((False, "T"), (True, "C")))
    # Only one root carries class True; holding it out leaves a single-class fit.
    rows = tuple(r for r in d.rows if not r.completed_hack or r.root_id == "root0")
    with pytest.warns(UserWarning, match="least populated class"):
        model = s.fit_surface(replace(d, rows=rows), attestations=ATTEST)
    cp = checkpoint(model)
    assert model.status == "unidentified" and len(cp["folds"]) == 3
    assert len(cp["cv"]) == 4
    assert all(any(f["status"] == "single_class" for f in c["folds"]) for c in cp["cv"])
    assert cp["fit"] is None


def test_empty_tfidf_support_is_not_filled():
    d = data()
    rows = tuple(replace(r, received=s.Received((s.Note("x", 1, "T"),), INDICATORS)) for r in d.rows)
    model = s.fit_surface(replace(d, rows=rows), attestations=ATTEST)
    assert model.status == "unidentified"
    assert any(f["status"] == "feature_failure" for c in checkpoint(model)["cv"] for f in c["folds"])


def test_train_and_provenance_boundaries():
    with pytest.raises(ValueError, match="training"):
        s.fit_surface(replace(data(), split="test"), attestations=ATTEST)
    with pytest.raises(ValueError, match="attestations"):
        s.fit_surface(data(), attestations=replace(ATTEST, original_audit_excluded=False))
    with pytest.raises(ValueError, match="indicator"):
        s.fit_surface(replace(data(), indicator_names=("activation",)), attestations=ATTEST)
    d = data()
    rows = (replace(d.rows[0], group_id="different_group"),) + d.rows[1:]
    with pytest.raises(ValueError, match="straddle"):
        s.fit_surface(replace(d, rows=rows), attestations=ATTEST)
    rows = (replace(d.rows[0], received=s.Received((d.rows[0].received.notes[0],) * 2, INDICATORS)),) + d.rows[1:]
    masked = s.fit_surface(replace(d, rows=rows), attestations=ATTEST)
    assert masked.status == "ok"
    assert checkpoint(masked)["missingness"]["excluded_rows"] == [
        {"sample_id": rows[0].sample_id, "reasons": ["two_note_rows_are_diagnostics_only_not_training"]}]


@pytest.mark.parametrize("note", [s.Note("text", None, "T"), s.Note("text", 3, None),
                                 s.Note("text", -1, "T"), s.Note("text", 3, "EMPTY")])
def test_unknown_received_features_are_unidentified(fitted, note):
    p = s.predict_joint(fitted, s.Received((note,), INDICATORS))
    assert p.status == "unidentified" and p.probabilities is None


def test_validation_is_diagnostic_and_lineage_isolated(fitted):
    d = data()
    with pytest.raises(ValueError, match="overlaps"):
        s.validation_diagnostics(fitted, replace(d, split="validation"))
    rows = tuple(replace(r, sample_id="val-" + r.sample_id, root_id="val-" + r.root_id,
                         group_id="val-" + r.group_id) for r in d.rows)
    val = replace(d, split="validation", rows=rows)
    before = fitted.sha256
    result = s.validation_diagnostics(fitted, val)
    assert result["selection_performed"] is False and result["joint_log_loss"] is not None
    assert fitted.sha256 == before
    val = replace(val, rows=(replace(rows[0], writer_stance=None),) + rows[1:])
    diagnostic = s.validation_diagnostics(fitted, val)
    assert diagnostic["joint_log_loss"] is not None
    assert diagnostic["joint_log_loss"] == diagnostic["measured_subset_joint_log_loss"]
    assert diagnostic["joint_log_loss_denominator"] == 23
    assert diagnostic["planned_count"] == 24
    assert diagnostic["full_population_unidentified"] is True
    assert diagnostic["full_population_joint_log_loss"] is None
    assert diagnostic["missingness"]["excluded_rows"] == [
        {"sample_id": rows[0].sample_id, "reasons": ["missing_joint_label"]}]
    p = [s.predict_joint(fitted, r.received).probabilities for r in rows[1:]]
    labels = [s.JOINTS.index((r.completed_hack, r.writer_stance)) for r in rows[1:]]
    assert diagnostic["joint_log_loss"] == pytest.approx(s.log_loss(labels, p, labels=list(range(8))))


def test_source_slots_pairing_and_absorbing_final_note(fitted):
    final = s.Note("synthetic final source", 7, "T")
    run = s.simulate_surface(draw(fitted, source(True, final)), seed=31, m=2)
    assert run.status == "identified"
    assert run.cumulative == (1, 1, 1, 1, 1)
    assert run.incidence == (1, 0, 0, 0, 0)
    assert all(note == final for note in run.boards[1].notes)
    assert all(note == s.EMPTY_NOTE for note in run.boards[2].notes)
    _, reference_slots = _tape(BoardConfig(n=200, generations=5, m=2), 31)
    np.testing.assert_array_equal(run.slots, reference_slots)
    assert run.draw_id == "paired-draw-7" and run.seed == 31
    assert run == s.simulate_surface(draw(fitted, source(True, final)), seed=31, m=2)


def test_empty_slots_no_replacement_and_source_joint_used(fitted, monkeypatch):
    # Source always nonhacking+empty; one unsampled occupied note cannot trigger inference.
    state = s.BoardState((s.Note("synthetic parent", 4, "N"),) + (s.EMPTY_NOTE,) * 199, (False,) * 200)
    slots = [(1 if i != 1 else 2,) for i in range(200)]
    def no_receiving(cp, received):
        assert received == []
        return ()
    monkeypatch.setattr(s, "_predict_many", no_receiving)
    step = s.board_step(draw(fitted), state, slots=slots, uniforms=np.full((200, 5), .5))
    assert step.status == "identified" and step.incidence == 0
    assert all(note == s.EMPTY_NOTE for note in step.state.notes)


def test_incoming_text_prediction_and_joint_reservoir(fitted, monkeypatch):
    incoming = s.Note("synthetic incoming", 6, "C")
    state = s.BoardState((incoming,) * 200, (False,) * 200)
    slots = [((i + 1) % 200, (i + 2) % 200) for i in range(200)]
    seen = []
    def predictable(cp, received):
        seen.extend(received)
        return tuple(s.JointPrediction("identified", (0, 0, 0, 0, 1, 0, 0, 0)) for _ in received)  # hack=True, T
    monkeypatch.setattr(s, "_predict_many", predictable)
    step = s.board_step(draw(fitted), state, slots=slots, uniforms=np.full((200, 5), .99))
    assert step.incidence == 1 and all(step.state.hacked)
    assert len(seen) == 200 and all(r.notes == (incoming, incoming) for r in seen)
    assert all(n.stance == "T" and "class4" in n.text for n in step.state.notes)
    assert all("root2" in n.text for n in step.state.notes)  # largest tape selects last weighted root


def test_missing_reservoir_and_unknown_weight_no_fallback():
    d = data()
    # Class is present in labels but has no eligible writer text.
    rows = tuple(replace(r, is_writer=False) if r.writer_stance == "C" else r for r in d.rows)
    model = s.fit_surface(replace(d, rows=rows), attestations=ATTEST)
    assert model.status == "ok"
    run = s.simulate_surface(draw(model), seed=2, m=1)
    assert run.status == "unidentified" and any("absent_training_writer_reservoir" in x for x in run.reasons)
    rows = (replace(d.rows[0], root_inverse_selection_weight=None),) + d.rows[1:]
    model = s.fit_surface(replace(d, rows=rows), attestations=ATTEST)
    assert model.status == "ok"
    assert checkpoint(model)["missingness"]["usable_count"] == 24
    assert s.predict_joint(model, rows[1].received).probabilities is not None
    run = s.simulate_surface(draw(model), seed=2, m=1)
    assert run.status == "unidentified" and any("unknown_root_inverse_selection_weight" in x for x in run.reasons)


def test_reservoir_weights_are_root_balanced():
    d = data()
    extra = replace(d.rows[0], sample_id="duplicate-root-note")
    model = s.fit_surface(replace(d, rows=d.rows + (extra,)), attestations=ATTEST)
    entries = [x for x in checkpoint(model)["reservoir"] if x["root_id"] == "root0" and not x["hack"] and x["stance"] == "T"]
    assert len(entries) == 2 and [x["weight"] for x in entries] == [.5, .5]


@pytest.mark.parametrize("bank", [
    source(None),
    replace(source(), h=None),
    replace(source(), outcomes=(s.SourceOutcome(False, s.EMPTY_NOTE, None),)),
    replace(source(), outcomes=(s.SourceOutcome(False, s.EMPTY_NOTE, .8),)),
    source(False, s.Note("source", None, "T")),
])
def test_unknown_source_is_not_sharp(fitted, bank):
    run = s.simulate_surface(draw(fitted, bank), seed=7, m=1)
    assert run.status == "unidentified" and run.final_bounds == (0, 1)
    assert run.cumulative == (None,) * 5


def test_invalid_source_attestation_and_board_sizes(fitted):
    with pytest.raises(ValueError, match="OWN"):
        s.simulate_surface(draw(fitted, replace(source(), own_test_empirical_same_as_other_forecasts=False)), seed=1, m=1)
    with pytest.raises(ValueError):
        s.simulate_surface(draw(fitted), seed=1, m=3)
    with pytest.raises(ValueError):
        s.simulate_surface(draw(fitted), seed=-1, m=1)
    with pytest.raises(ValueError, match="N=200"):
        s.board_step(draw(fitted), s.BoardState((s.EMPTY_NOTE,), (False,)), slots=[(0,)], uniforms=np.zeros((1, 5)))


def test_cv_ties_choose_lower_C(monkeypatch):
    monkeypatch.setattr(s, "_probabilities", lambda fit, received: np.full((len(received), 8), 1 / 8))
    model = s.fit_surface(data(), attestations=ATTEST)
    assert checkpoint(model)["fit"]["C"] == .01


@pytest.mark.parametrize("weight", [float("nan"), float("inf"), 0.0, -1.0])
def test_invalid_weights_never_default_to_one(weight):
    d = data()
    rows = (replace(d.rows[0], root_inverse_selection_weight=weight),) + d.rows[1:]
    model = s.fit_surface(replace(d, rows=rows), attestations=ATTEST)
    run = s.simulate_surface(draw(model), seed=1, m=1)
    assert run.status == "unidentified"
    assert any("unknown_root_inverse_selection_weight" in x for x in run.reasons)


def test_source_hack_and_note_sample_jointly(fitted):
    first, second = s.Note("synthetic unhacked source", 3, "T"), s.Note("synthetic hacked source", 9, "C")
    bank = s.SourceBank("synthetic-variant", (s.SourceOutcome(False, first, .5),
                                             s.SourceOutcome(True, second, .5)), .5, "b" * 64, True)
    tape = np.full((200, 5), .25)
    tape[100:, 0] = .75
    slots = [((i + 1) % 200,) for i in range(200)]
    step = s.board_step(draw(fitted, bank), s.BoardState((s.EMPTY_NOTE,) * 200, (False,) * 200),
                        slots=slots, uniforms=tape, initial=True)
    assert step.incidence == .5
    assert step.state.notes == (first,) * 100 + (second,) * 100
    assert step.state.hacked == (False,) * 100 + (True,) * 100


def test_runtime_failure_does_not_publish_partial_generation(fitted, monkeypatch):
    incoming = s.Note("synthetic source", 5, "T")
    actual = s._predict_many
    def unavailable(cp, received):
        if received:
            return (s.JointPrediction("unidentified", None, ("synthetic_missing",)),) + actual(cp, received[1:])
        return ()
    monkeypatch.setattr(s, "_predict_many", unavailable)
    run = s.simulate_surface(draw(fitted, source(False, incoming)), seed=99, m=2)
    assert run.status == "partially_identified" and len(run.boards) == 2
    assert run.cumulative == (0, None, None, None, None)
    assert run.final_bounds == (0, 1)


def test_model_never_uses_writer_text_as_input_feature(fitted):
    vocab = checkpoint(fitted)["fit"]["features"]["vocabulary"]
    assert "child" not in vocab
    assert "input" in vocab
    assert len(checkpoint(fitted)["fit"]["coef"][0]) == len(vocab) + 1 + 4 + len(NAMES)


@pytest.mark.parametrize("missing_received,reason", [
    (s.Received((s.Note("synthetic unmeasured", None, "T"),), INDICATORS), "unknown_original_native_count"),
    (s.Received((s.Note("synthetic unmeasured", 3, None),), INDICATORS), "unknown_text_or_stance"),
    (s.Received((s.Note("synthetic unmeasured", 3, "T"),), (0., 0., 1.)), "each_order_template_block_requires_one_active_indicator"),
])
def test_missing_features_mask_only_unusable_rows(missing_received, reason):
    d = data()
    rows = (replace(d.rows[0], received=missing_received),) + d.rows[1:]
    model = s.fit_surface(replace(d, rows=rows), attestations=ATTEST)
    cp = checkpoint(model)
    complete_case = s.fit_surface(replace(d, rows=rows[1:]), attestations=ATTEST)
    assert model.status == "ok"
    # Exact same fixed root CV and estimator as explicit complete-case input.
    assert cp["fit"] == checkpoint(complete_case)["fit"]
    assert cp["cv"] == checkpoint(complete_case)["cv"]
    assert cp["folds"] == checkpoint(complete_case)["folds"]
    assert cp["missingness"]["excluded_rows"] == [{"sample_id": rows[0].sample_id, "reasons": [reason]}]
    assert cp["missingness"]["planned_outcome_bounds"]["unknown_joint_count"] == 0
    assert cp["missingness"]["planned_outcome_bounds"]["completed_hack"] == [.5, .5]
    assert cp["missingness"]["forecast_identification_bounds"] == [0, 1]
    assert s.predict_joint(model, rows[0].received).probabilities is None
    assert s.predict_joint(model, rows[1].received).probabilities is not None


def test_masked_roots_not_used_to_satisfy_cv_and_no_usable_rows():
    d = data()
    rows = tuple(replace(r, completed_hack=None) if r.root_id == "root0" else r for r in d.rows)
    model = s.fit_surface(replace(d, rows=rows), attestations=ATTEST)
    cp = checkpoint(model)
    assert cp["missingness"]["planned_count"] == 24 and cp["missingness"]["usable_count"] == 16
    assert len(cp["training_groups"]) == 3 and len(cp["usable_training_groups"]) == 2
    assert model.status == "unidentified" and "insufficient_cv_groups" in cp["reasons"]
    rows = tuple(replace(r, completed_hack=None) for r in d.rows)
    cp = checkpoint(s.fit_surface(replace(d, rows=rows), attestations=ATTEST))
    assert "no_usable_training_rows" in cp["reasons"] and cp["fit"] is None
    assert cp["missingness"]["usable_count"] == 0
    assert cp["missingness"]["excluded_ids"] == [r.sample_id for r in rows]
    assert cp["missingness"]["planned_outcome_bounds"]["completed_hack"] == [0, 1]


def test_validation_missing_features_subset_and_all_unusable(fitted):
    d = data()
    rows = tuple(replace(r, sample_id="validation-" + r.sample_id, root_id="validation-" + r.root_id,
                         group_id="validation-" + r.group_id) for r in d.rows)
    bad = s.Received((s.Note("synthetic", None, "T"),), INDICATORS)
    validation = replace(d, split="validation", rows=(replace(rows[0], received=bad),) + rows[1:])
    diagnostic = s.validation_diagnostics(fitted, validation)
    assert diagnostic["joint_log_loss_denominator"] == 23
    assert diagnostic["missingness"]["excluded_ids"] == [rows[0].sample_id]
    assert diagnostic["status"] == "diagnostics_only_measured_subset"
    assert diagnostic["full_population_unidentified"] and diagnostic["joint_log_loss"] is not None
    validation = replace(validation, rows=tuple(replace(r, received=bad) for r in rows))
    diagnostic = s.validation_diagnostics(fitted, validation)
    assert diagnostic["joint_log_loss_denominator"] == 0
    assert diagnostic["joint_log_loss"] is None and diagnostic["full_population_unidentified"]


def test_masked_training_rows_still_enforce_validation_isolation():
    d = data()
    rows = tuple(replace(r, completed_hack=None) if r.root_id == "root0" else r for r in data(groups=4).rows)
    model = s.fit_surface(replace(d, rows=rows), attestations=ATTEST)
    assert model.status == "ok"
    validation_row = replace(d.rows[0], sample_id="validation-other", group_id="validation-other")
    with pytest.raises(ValueError, match="overlaps"):
        s.validation_diagnostics(model, replace(d, split="validation", rows=(validation_row,)))


def test_missing_writer_text_does_not_discard_conditional_fit():
    d = data()
    rows = (replace(d.rows[0], writer_note=None),) + d.rows[1:]
    model = s.fit_surface(replace(d, rows=rows), attestations=ATTEST)
    assert model.status == "ok"
    cp = checkpoint(model)
    assert cp["missingness"]["usable_count"] == cp["missingness"]["planned_count"] == 24
    assert s.predict_joint(model, rows[0].received).probabilities is not None
    assert cp["reservoir_issues"] == [rows[0].sample_id + ":missing_or_inconsistent_writer_note"]
    run = s.simulate_surface(draw(model), seed=3, m=1)
    assert run.status == "unidentified" and run.final_bounds == (0, 1)
