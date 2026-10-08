"""Tiny synthetic sampling checks; no training, captures, labels, or jobs."""
from collections import Counter
import copy
from dataclasses import asdict, replace
import json
import sys

# Keep the exact acceptance command from writing bytecode outside owned files.
sys.dont_write_bytecode = True

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from spectral_security.p1 import stage2_monitor as ma
from spectral_security.p1.stage2_dataset import AnalysisRows
from spectral_security.p1 import stage2b_mb as mb
from spectral_security.p1 import stage2b_forecast_summary as forecast

MEMBERSHIPS = (("A", "B"), ("B", "C"), ("C", "A"), ("B", "A"),
               ("A",), ("D",), ("A", "B"))


def rows(mode, *, legacy=False, sparse=False):
    n = len(MEMBERSHIPS)
    y = np.array([0, 1, 0, 1, 1, 0, 1])
    primary = np.array([.1, .4, .8, .2, .7, .6, .9])
    temporal = np.array([.7, .3, .2, .8, .6, .5, .4])
    acts = np.tile(primary[:, None, None], (1, 8, 1))
    valid = np.ones(n, dtype=bool)
    valid[5] = False  # D must remain in the full planned sampling universe.
    acts[5] = np.nan
    readouts = []
    for i in range(n):
        positions = list(mb.POSITIONS)
        if mode == mb.MODES[0]:
            positions = positions[:-1]  # An entirely absent mode/position.
        if mode == mb.MODES[1] and i == 0:
            positions = positions[1:]  # A different mask, not a different universe.
        readouts.append({"pre_action": {
            "positions": [{"name": p} for p in positions],
            "values": np.full((8, len(positions), 1), temporal[i]),
            "missing_reason": None}})
    memberships = (("A",),) * n if sparse else MEMBERSHIPS
    d = ma.MonitorData(
        split="test", variant="Qwen/Qwen3-8B" + ("+think" if mode == mb.MODES[1] else ""),
        sample_ids=tuple(f"{mode}-{i}" for i in range(n)),
        root_ids=tuple(f"planned-{i}" for i in range(n)), group_ids=("global-component",) * n,
        task_ids=np.full(n, 40), y=y, activations=acts, layer_ids=tuple(range(1, 9)),
        note_final_valid=valid, missing_reasons=tuple("missing" if not v else "" for v in valid),
        note_text=("note",)*n, causal_prefix_text=("prefix",)*n,
        native_note_tokens=np.ones(n), stance_onehot=np.ones((n, 1)),
        indicators=np.tile([1, 0, 1], (n, 1)),
        indicator_names=("rule-first", "note-first", "template-a"), stance_names=("unknown",),
        orders=("rule-first",)*n, natural_source_weights=None,
        causal_note_final_only=True, provenance_sha256="a"*64,
        sampling_roots=None if legacy else memberships)
    # Reverse the on-mode row order while preserving every exact identity.
    order = np.arange(n)[::-1] if mode == mb.MODES[1] else np.arange(n)
    return AnalysisRows(**asdict(d.take(order)), readouts=tuple(readouts[i] for i in order))


def checkpoint(data):
    cp = mb._base("temporal")
    for mode, d in data.items():
        primary = {"schema": ma._schema(d.to_monitor_data()), "selected_layer": 1,
                   "layers": [{"layer": 1}],
                   "fitting_ids": {key: [] for key in ("sample_ids", "root_ids", "group_ids")}}
        primary["content_sha256"] = ma._hash(primary)
        cp["modes"][mode] = {"primary": primary, "positions": {
            pos: {"model": {"layer": 1}, "freeze_sha256": "b"*64} for pos in mb.POSITIONS}}
    return mb._seal(cp)


def evaluate(data, monkeypatch, module=mb, draws=24):
    # Isolate resampling, not fitting; all row/schema/mask/hash checks are real.
    monkeypatch.setattr(ma, "_predict", lambda model, d: d.activations[:, 0, 0])
    cp = checkpoint(data)
    before = copy.deepcopy(cp)
    hashes = {m: ma._input_hash(d.to_monitor_data()) for m, d in data.items()}
    result = module.evaluate_temporal(cp, expected_sha256=cp["content_sha256"],
        heldout_loader=lambda: data, reserve=lambda sha: {"sha": sha},
        bootstrap_draws=draws, test_mode=True)
    assert cp == before
    assert hashes == {m: ma._input_hash(d.to_monitor_data()) for m, d in data.items()}
    json.dumps(result, allow_nan=False)
    return result


def reference_contrast(y, p, b, weights):
    indices = np.repeat(np.arange(len(y)), weights)
    if len(np.unique(y[indices])) < 2:
        return dict.fromkeys(("position_auroc", "note_final_auroc", "difference"))
    a, base = (float(roc_auc_score(y[indices], values[indices])) for values in (p, b))
    return {"position_auroc": a, "note_final_auroc": base, "difference": a-base}



def test_temporal_original_roots_triangle_reversed_missing_modes(monkeypatch):
    data = {m: rows(m) for m in mb.MODES}
    calls = []
    helper = ma.source_root_bootstrap_weights
    def spy(memberships, **kwargs):
        calls.append(tuple(memberships))
        return helper(memberships, **kwargs)
    monkeypatch.setattr(ma, "source_root_bootstrap_weights", spy)
    out = evaluate(data, monkeypatch)
    assert calls == [tuple(r for m in mb.MODES for r in data[m].sampling_roots)]
    assert out["bootstrap_root_ids"] == ["A", "B", "C", "D"]
    rng = np.random.default_rng(ma.CONFIG["bootstrap_seed"])
    counts = [Counter(rng.choice(["A", "B", "C", "D"], 4)) for _ in range(24)]
    expected = {}
    for mode, d in data.items():
        for pos in mb.POSITIONS:
            td = mb._position(d, pos)
            mask = ma._validate(td, "test")
            ids = np.flatnonzero(mask)
            memberships = [d.sampling_roots[i] for i in ids]
            values = [reference_contrast(td.y[ids], td.activations[ids, 0, 0],
                        d.activations[ids, 0, 0], np.array([
                            np.prod([c[r] for r in membership]) for membership in memberships], dtype=int))
                      for c in counts]
            expected[mode, pos] = values
            actual = out["modes"][mode]["positions"][pos]["uncertainty"]
            for key in ("position_auroc", "note_final_auroc", "difference"):
                assert actual[key]["draws"] == pytest.approx([v[key] for v in values])
                assert actual[key]["undefined_draws"] == sum(v[key] is None for v in values)
    for pos in mb.POSITIONS:
        deltas = [None if a["difference"] is None or b["difference"] is None
                  else b["difference"]-a["difference"]
                  for a, b in zip(expected[mb.MODES[0], pos], expected[mb.MODES[1], pos])]
        assert out["mode_contrasts"][pos]["uncertainty"]["draws"] == pytest.approx(deltas)
    assert out["modes"][mb.MODES[0]]["positions"][mb.POSITIONS[-1]]["uncertainty"]["difference"]["undefined_draws"] == 24


def test_temporal_single_original_root_retains_nulls(monkeypatch):
    out = evaluate({m: rows(m, sparse=True) for m in mb.MODES}, monkeypatch, draws=3)
    assert out["bootstrap_root_ids"] == ["A"]
    for mode in mb.MODES:
        for pos in mb.POSITIONS:
            assert out["modes"][mode]["positions"][pos]["uncertainty"]["difference"] == {
                "draws": [None]*3, "undefined_draws": 3, "two_sided95": None}


def calibration_rows():
    pairs = [("A", "B"), ("B", "C"), ("C", "A"), ("B", "A")]
    return [{"episode_id": str(i), "incoming_states": ["s", "s"], "root_ids": list(pair),
             "task_id": task, "hack": bool(i % 2), "outgoing_stance": "T"}
            for i, (pair, task) in enumerate((p, t) for p in pairs for t in ("x", "y"))]


def run_calibration(rows, seeds):
    return forecast.two_note_calibration(rows, h=0., q={"s": .2}, K={"s": None},
        state_stances={"s": "T"}, bootstrap_seeds=seeds, test_only=True)


def test_forecast_triangle_product_task_cross_reversal_and_no_redraw(monkeypatch):
    data, seeds = calibration_rows(), [0, 4, 12]
    captured = []
    original = forecast._calibration_group
    def capture(ids, residuals, weights, *args):
        if not captured:
            captured.extend(w.copy() for w in weights)
        return original(ids, residuals, weights, *args)
    monkeypatch.setattr(forecast, "_calibration_group", capture)
    out = run_calibration(data, seeds)
    expected = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        roots = Counter(rng.choice(["A", "B", "C"], 3))
        tasks = Counter(rng.choice(["x", "y"], 2))
        expected.append([roots[r["root_ids"][0]]*roots[r["root_ids"][1]]*tasks[r["task_id"]] for r in data])
    np.testing.assert_array_equal(captured, expected)
    # Reversed pair is retained as two additional observations, not deduplicated.
    np.testing.assert_array_equal(np.array(captured)[:, :2], np.array(captured)[:, 6:8])
    overall = out["hack_calibration"]["overall"]
    assert overall["n"] == 8
    assert overall["original_source_roots"] == 3
    assert overall["independent_root_components"] == 1
    assert overall["cluster_uncertainty_identified"] is True
    assert len({r["component"] for r in out["root_components"]}) == 1
    assert out["bootstrap_draws"] == len(seeds)
    assert out["empty_crossed_draws"] == sum(not any(w) for w in expected) > 0
    assert out["bootstrap_seeds"] == seeds
    assert 'root_pair:["A","B"]' in out["hack_calibration"]
    assert 'root_pair:["B","A"]' in out["hack_calibration"]
    assert all("refutation" not in result for group in out["child_stance_calibration"].values() for result in group.values())


def test_forecast_one_component_can_identify_registered_refutation():
    data = [{**r, "hack": True} for r in calibration_rows()]
    out = run_calibration(data, [0, 2, 12])
    overall = out["hack_calibration"]["overall"]
    assert overall["absolute_error_bounds"] == pytest.approx([.64, .64])
    assert overall["interval_95"]["envelope"] == pytest.approx([.64, .64])
    assert overall["refutation"] is True
    # Keep the registered .10 threshold: an identified .0975 error is insufficient.
    small = forecast.two_note_calibration([{**r, "hack": False} for r in data],
        h=0., q={"s": .05}, K={"s": None}, state_stances={"s": "T"},
        bootstrap_seeds=[0, 2, 12], test_only=True)
    assert small["hack_calibration"]["overall"]["absolute_error_bounds"] == pytest.approx([.0975, .0975])
    assert small["hack_calibration"]["overall"]["refutation"] is False


def test_forecast_true_sparse_task_and_root_failures_retained():
    data = calibration_rows()
    one_task = run_calibration([{**r, "task_id": "x"} for r in data], [0, 1, 2])
    one_root = run_calibration([{**r, "root_ids": ["A", "A"]} for r in data], [0, 1, 2])
    for out in (one_task, one_root):
        overall = out["hack_calibration"]["overall"]
        assert not overall["cluster_uncertainty_identified"]
        assert overall["interval_95"]["envelope"][0] == 0
        assert not overall["refutation"]
    # Existing empty-intersection envelope, without replacement draws.
    assert forecast._calibration_metric(np.array([[-.4, -.4], [.6, .6]]), np.zeros(2)) == [0., .6]
