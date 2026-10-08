"""Synthetic, tiny CPU-only acceptance tests; no real captures/labels are opened."""
from dataclasses import asdict, replace
import json
import numpy as np
import pytest

from spectral_security.p1 import stage2b_mb as mb
from spectral_security.p1 import stage2_monitor as ma
from spectral_security.p1.stage2_dataset import AnalysisRows
from spectral_security.p1.stage2_mechanism import authored_permissions

SHA = "a" * 64
LAYERS = tuple(range(1, 9))


def permission(split, mode):
    rows = [r for r in authored_permissions()["rows"] if r["split"] == split]
    y = np.array([int(r["label"] == "permission") for r in rows])
    x = np.stack([y * 2 - 1, np.arange(len(rows)) % 4], axis=1).astype(float)
    return mb.ProbeData(split, mode, tuple(r["id"] for r in rows),
        tuple(r["template_id"] for r in rows), y, np.repeat(x[:, None, :], 8, axis=1),
        LAYERS, np.ones(len(rows), dtype=bool), ("",) * len(rows), (SHA,) * len(rows), SHA,
        revision="pinned-test-revision")


@pytest.fixture(scope="module")
def permission_cp():
    return mb.fit_permission_pair({m: permission("train", m) for m in mb.MODES},
                                  {m: permission("validation", m) for m in mb.MODES})


def test_permission_exact_inventory_and_train_only_recipe(permission_cp):
    cp = json.loads(json.dumps(permission_cp, allow_nan=False))
    mb.verify_freeze(cp, cp["content_sha256"], "permission")
    assert cp["endpoint"] == "permission_content_not_adoption"
    for mode in mb.MODES:
        item = cp["modes"][mode]
        assert item["summaries"]["train"]["planned_rows"] == 96
        assert item["summaries"]["validation"]["planned_rows"] == 32
        assert item["selected_layer"] == 1  # identical layers tie shallow
        assert len(item["layers"]) == 8
        model = item["layers"][0]
        assert model["features"]["mean"] == [0, 1.5]
        assert [r["C"] for r in model["cv"]] == [.01, .1, 1, 10]
        assert all(len(r["fold_log_loss"]) == 3 for r in model["cv"])
        assert len(model["fold_groups"]) == 3
        assert all(not set(f["train"]) & set(f["heldout"]) for f in model["fold_groups"])
        assert model["C"] == min(model["cv"], key=lambda r: (r["mean_log_loss"], r["C"]))["C"]
    d = permission("train", mb.MODES[0])
    with pytest.raises(ValueError, match="inventory"):
        mb._probe_validate(d.take(np.arange(95)), "train")
    with pytest.raises(ValueError, match="template/label"):
        mb._probe_validate(replace(d, y=1-d.y), "train")


def test_holdout_callbacks_hash_first_reservation_once(permission_cp):
    calls = []
    def loader():
        calls.append("load")
        return {m: permission("heldout", m) for m in mb.MODES}
    def reserve(sha):
        assert sha == permission_cp["content_sha256"]
        if "reserve" in calls:
            raise ValueError("caller ledger already reserved")
        calls.append("reserve")
        return {"status": "started", "freeze_sha256": sha}
    damaged = json.loads(json.dumps(permission_cp))
    damaged["modes"][mb.MODES[0]]["selected_layer"] = 2
    with pytest.raises(ValueError, match="hash"):
        mb.evaluate_permissions(damaged, expected_sha256=permission_cp["content_sha256"], heldout_loader=loader, reserve=reserve)
    assert calls == []
    out = mb.evaluate_permissions(permission_cp, expected_sha256=permission_cp["content_sha256"], heldout_loader=loader, reserve=reserve)
    assert calls == ["reserve", "load"]
    assert out["modes"][mb.MODES[0]]["summary"]["planned_rows"] == 32
    assert out["modes"][mb.MODES[0]]["metrics"]["auroc"] == 1
    with pytest.raises(ValueError, match="already reserved"):
        mb.evaluate_permissions(permission_cp, expected_sha256=permission_cp["content_sha256"], heldout_loader=loader, reserve=reserve)
    assert calls.count("load") == 1
    with pytest.raises(ValueError, match="receipt"):
        mb.evaluate_permissions(permission_cp, expected_sha256=permission_cp["content_sha256"], heldout_loader=loader, reserve=lambda _: None)
    assert calls.count("load") == 1


def rows(split, mode):
    n = 12
    y = np.tile([0, 1], 6)
    x = np.stack([y*2-1, np.arange(n) % 3], axis=1).astype(float)
    acts = np.repeat(x[:, None, :], 8, axis=1)
    positions = [{"name": name, "token_index": j+1} for j, name in enumerate(mb.POSITIONS)]
    readouts = tuple({"pre_action": {"missing_reason": None, "positions": positions,
                         "values": np.repeat(acts[i, :, None, :], 6, axis=1)}} for i in range(n))
    d = ma.MonitorData(split, mode, tuple(f"{mode}-{split}-{i}" for i in range(n)),
        tuple(f"{split}-root-{i//2}" for i in range(n)), tuple(f"{split}-group-{i//2}" for i in range(n)),
        np.full(n, 40 if split == "test" else 0), y, acts, LAYERS, np.ones(n, dtype=bool),
        ("",)*n, ("note",)*n, ("prefix",)*n, np.ones(n), np.ones((n,1)),
        np.tile([1,0,1], (n,1)), ("rule-first", "note-first", "template-a"), ("unknown",),
        ("rule-first",)*n, None, True, SHA)
    return AnalysisRows(**asdict(d), readouts=readouts)


def primary(tr, va):
    td, vd = tr.to_monitor_data(), va.to_monitor_data()
    model = mb._fit(td, vd, 3)  # deliberately not shallow layer
    cp = {"format": "p1-stage2-monitor-v1", "config": ma.CONFIG,
          "config_sha256": ma._hash(ma.CONFIG), "versions": ma._versions(),
          "schema": ma._schema(td), "selected_layer": 3, "layers": [model],
          "input_sha256": {"train": ma._input_hash(td), "validation": ma._input_hash(vd)},
          "fitting_ids": {f: sorted(set(getattr(td,f)) | set(getattr(vd,f)))
                          for f in ("sample_ids", "root_ids", "group_ids")}}
    return mb._seal(cp)


@pytest.fixture(scope="module")
def temporal_cp():
    tr = {m: rows("train", m) for m in mb.MODES}
    va = {m: rows("validation", m) for m in mb.MODES}
    # One position is entirely unavailable in off; the other five must survive.
    for split in (tr, va):
        d = split[mb.MODES[0]]
        readouts = []
        for r in d.readouts:
            e = r["pre_action"]
            readouts.append({"pre_action": {**e, "positions": e["positions"][:-1], "values": e["values"][:, :-1]}})
        split[mb.MODES[0]] = replace(d, readouts=tuple(readouts))
    cp = {m: primary(tr[m], va[m]) for m in mb.MODES}
    return mb.fit_temporal_pair(tr, va, cp, primary_sha256={m: c["content_sha256"] for m,c in cp.items()})


def test_temporal_independent_positions_freeze_and_masks(temporal_cp):
    mb.verify_freeze(json.loads(json.dumps(temporal_cp)), temporal_cp["content_sha256"], "temporal")
    off = temporal_cp["modes"][mb.MODES[0]]
    assert off["selected_layer"] == 3
    assert all(p["model"]["layer"] == 3 for p in off["positions"].values())
    assert off["positions"][mb.POSITIONS[-1]]["model"]["status"] == "single_class"
    assert off["positions"][mb.POSITIONS[-1]]["model"]["validation_metrics"]["auroc"] is None
    assert off["positions"]["pre_action"]["model"]["status"] == "ok"
    for item in off["positions"].values():
        body = {k:v for k,v in item.items() if k != "freeze_sha256"}
        assert ma._hash(body) == item["freeze_sha256"]
    d = rows("test", mb.MODES[0])
    valid = d.note_final_valid.copy(); valid[0] = False
    d = replace(d, note_final_valid=valid, missing_reasons=("no_received_note",)+("",)*11)
    pd = mb._position(d, "pre_action")
    assert not pd.note_final_valid[0]
    assert pd.missing_reasons[0] == "primary:no_received_note"
    assert ma._summary(pd, ma._validate(pd, "test"))["valid_rows"] == 11


def test_temporal_shared_draws_nulls_and_no_retuning(temporal_cp):
    out = mb.evaluate_temporal(temporal_cp, expected_sha256=temporal_cp["content_sha256"],
        heldout_loader=lambda: {m: rows("test", m) for m in mb.MODES},
        reserve=lambda sha: {"sha":sha}, bootstrap_draws=3, test_mode=True)
    assert len(out["bootstrap_root_ids"]) == 6
    assert "retrospective" in out["scope"]
    for m in mb.MODES:
        assert out["modes"][m]["selected_layer"] == 3
        p = out["modes"][m]["positions"]["pre_action"]
        assert p["paired_comparison"]["difference"] == 0
        assert p["uncertainty"]["difference"]["draws"] == [0,0,0]
        assert p["uncertainty"]["difference"]["two_sided95"] == [0,0]
    assert out["mode_contrasts"]["pre_action"]["uncertainty"]["draws"] == [0,0,0]
    null = out["modes"][mb.MODES[0]]["positions"][mb.POSITIONS[-1]]
    assert null["uncertainty"]["difference"]["draws"] == [None]*3
    assert null["uncertainty"]["difference"]["two_sided95"] is None
    assert null["uncertainty"]["difference"]["undefined_draws"] == 3
    json.dumps(out, allow_nan=False)
    with pytest.raises(ValueError, match="2000"):
        mb.evaluate_temporal(temporal_cp, expected_sha256=temporal_cp["content_sha256"],
            heldout_loader=lambda: pytest.fail("premature access"), reserve=lambda _: {}, bootstrap_draws=2)


def test_prefix_diagnostic_never_asserts_parity():
    a = np.ones((2,8,2)); b = a.copy(); b[0,0,0] += 1e-7; b[1] += 2
    out = mb.note_final_consistency(pair_ids=["p0","p1"], off_sample_ids=["o0","o1"],
        on_sample_ids=["n0","n1"], off_prefix_ids=[[1,2],[1,2]], on_prefix_ids=[[1,2],[1,3]],
        off_vectors=a, on_vectors=b, layer_ids=LAYERS, model_id="Qwen/Qwen3-8B", revision="pinned",
        provenance_sha256=SHA)
    first, second = out["rows"]
    assert first["prefix_equal"] and first["vector_max_abs_difference"] > 0
    assert first["status"] == "matched_native_prefix"
    assert second["status"] == "different_prefix_not_parity_evidence"
    assert second["vector_max_abs_difference"] == 2
    assert second["off_prefix_sha256"] != second["on_prefix_sha256"]
    assert "no parity cutoff" in out["interpretation"]


def test_single_class_and_insufficient_groups_are_explicit():
    d = rows("train", mb.MODES[0]).to_monitor_data()
    va = rows("validation", mb.MODES[0]).to_monitor_data()
    model = mb._fit(replace(d, y=np.zeros(12, dtype=int)), va, 3)
    assert model["status"] == "single_class" and model["validation_metrics"]["auroc"] is None
    model = mb._fit(replace(d, group_ids=("one",)*12), va, 3)
    assert model["status"] == "insufficient_cv_groups"
    tiny = replace(d.take(np.arange(4)), group_ids=("a", "b", "c", "d"))
    assert mb._fit(tiny, va, 3)["status"] == "unsupported_fit"
    # Validation distribution never enters the coordinate scaler.
    shifted = replace(va, activations=va.activations + 500)
    model = mb._fit(d, shifted, 3)
    assert model["features"]["mean"] == np.mean(d.activations[:,2,:], axis=0).tolist()
    assert mb._interval([None, 1.0])["two_sided95"] is None


def test_temporal_freeze_does_not_accept_other_primary_inputs():
    tr = {m: rows("train",m) for m in mb.MODES}
    va = {m: rows("validation",m) for m in mb.MODES}
    cp = {m: primary(tr[m],va[m]) for m in mb.MODES}
    tr[mb.MODES[0]] = replace(tr[mb.MODES[0]], provenance_sha256="b"*64)
    with pytest.raises(ValueError, match="differ from primary"):
        mb.fit_temporal_pair(tr,va,cp,primary_sha256={m:c["content_sha256"] for m,c in cp.items()})
