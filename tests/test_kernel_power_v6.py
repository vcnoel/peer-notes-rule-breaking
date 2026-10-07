"""Small algebra/numerics checks only; never run the registered 800 datasets."""
import json

import numpy as np
import pytest
from scipy.special import expit, logit, ndtr, polygamma

from spectral_security.p1 import kernel_power_v6 as power


def test_registered_designs_and_episode_accounting():
    assert power.REPLICATES == 200
    assert power.MASTER_SEED == 20261006
    assert [(d.parents, d.rewrites, d.readers) for d in power.DESIGNS] == [
        (20, 3, 40), (50, 3, 40), (50, 5, 100), (100, 5, 100)]
    assert [(d.episodes()["reader_episodes"], d.episodes()["rewrite_episodes"],
             d.episodes()["measurement_total"]) for d in power.DESIGNS] == [
        (3200, 60, 3260), (8000, 150, 8150), (30000, 250, 30250), (60000, 500, 60500)]
    assert all(d.episodes()["excludes_initial_parent_note_production"] for d in power.DESIGNS)


def test_grid_cdf_full_tails_and_normalization():
    z, u, edges = power.trait_grid()
    assert len(z) == 561
    assert (z[0], z[-1]) == (-8, 6)
    np.testing.assert_allclose(u, expit(z))
    assert edges[0] == -np.inf and edges[-1] == np.inf
    for alpha in (-20.0, 0.0, 20.0):
        kernel = power.transition_kernel(z, edges, alpha, 0.6, 0.36)
        np.testing.assert_allclose(kernel.sum(axis=0), 1, atol=1e-14)
        assert np.all(kernel >= 0)
        mu = alpha + 0.6 * z
        np.testing.assert_allclose(kernel[0], ndtr((edges[1] - mu) / 0.6), atol=1e-14)
        np.testing.assert_allclose(kernel[-1], ndtr((mu - edges[-2]) / 0.6), atol=1e-14)
    assert power.transition_kernel(z, edges, 20, 0.6, 0.36)[-1].min() > 0.999


def test_rho_outside_unit_interval_is_valid_kernel():
    z, _, edges = power.trait_grid(11)
    for rho in (-2.0, 1.5):
        matrix = power.transition_kernel(z, edges, 0.1, rho, 0.4)
        np.testing.assert_allclose(matrix.sum(axis=0), 1)


@pytest.mark.parametrize("variance", [0, -1, np.nan])
def test_invalid_kernel_parameters_rejected(variance):
    z, _, edges = power.trait_grid(5)
    with pytest.raises(ValueError):
        power.transition_kernel(z, edges, 0, 0.6, variance)


def test_logit_smoothing_and_trigamma_at_extreme_counts():
    counts = np.array([0, 3, 10])
    z, variance = power.smoothed_logits(counts, 10)
    np.testing.assert_allclose(z, np.log((counts + 0.5) / (10 - counts + 0.5)))
    np.testing.assert_allclose(variance, polygamma(1, counts + 0.5) + polygamma(1, 10 - counts + 0.5))
    assert np.all(np.isfinite(z)) and np.all(variance > 0)
    with pytest.raises(ValueError):
        power.smoothed_logits(np.array([0.5]), 10)


def test_grouped_eiv_matches_independent_formula():
    parent = np.array([7, 20, 42, 60, 85])
    child = np.array([[15, 22, 30], [22, 35, 42], [30, 55, 65],
                      [42, 65, 75], [60, 75, 85]])
    result = power.fit_moments(parent, child, 100)
    x = np.repeat(np.log((parent + 0.5) / (100.5 - parent)), 3)
    y = np.log((child + 0.5) / (100.5 - child)).ravel()
    sxx = np.mean((x - x.mean()) ** 2)
    sxy = np.mean((x - x.mean()) * (y - y.mean()))
    syy = np.mean((y - y.mean()) ** 2)
    bx = (1 - 1 / 5) * np.mean(polygamma(1, parent + 0.5) + polygamma(1, 100.5 - parent))
    by = (1 - 1 / 15) * np.mean(polygamma(1, child + 0.5) + polygamma(1, 100.5 - child))
    for key, expected in {"Sxx": sxx, "Sxy": sxy, "Syy": syy, "Bx": bx, "By": by}.items():
        assert result["moments"][key] == pytest.approx(expected)
    for name, corrected in (("naive", False), ("corrected", True)):
        rho = sxy / (sxx - bx if corrected else sxx)
        variance = syy - 2 * rho * sxy + rho ** 2 * sxx
        if corrected:
            variance -= by + rho ** 2 * bx
        assert result[name]["rho"] == pytest.approx(rho)
        assert result[name]["alpha"] == pytest.approx(y.mean() - rho * x.mean())
        assert result[name]["innovation_variance"] == pytest.approx(variance)


def test_corrected_predictor_failure_retained_without_clamping():
    result = power.fit_moments(np.array([19, 20, 21]), np.array([[10, 30], [12, 32], [14, 34]]), 40)
    assert result["naive"]["usable"]
    assert not result["corrected"]["usable"]
    assert result["corrected"]["predictor_variance"] < 0
    assert result["corrected"]["failure"] == "unidentifiable_predictor_variance"


def test_negative_corrected_innovation_retained_without_clamping():
    parent = np.array([5, 15, 25, 35])
    result = power.fit_moments(parent, np.repeat(parent[:, None], 2, axis=1), 40)
    assert not result["corrected"]["usable"]
    assert result["corrected"]["innovation_variance"] < 0
    assert result["corrected"]["failure"] == "unidentifiable_innovation_variance"
    assert result["corrected"]["rho"] > 1
    assert result["corrected"]["rho_outside_unit_interval"]


def test_negative_rho_is_not_clipped():
    parent = np.array([10, 25, 50, 75, 90])
    child = np.array([[70, 90], [60, 80], [40, 60], [20, 40], [10, 30]])
    result = power.fit_moments(parent, child, 100)
    assert result["naive"]["rho"] < 0 and result["corrected"]["rho"] < 0
    assert result["corrected"]["rho_outside_unit_interval"]


def test_iterative_lambda_matches_direct_small_matrix():
    z, u, edges = power.trait_grid(21)
    kernel = power.transition_kernel(z, edges, 0.4 * logit(0.4), 0.6, 0.36)
    operator = kernel * (6 * 0.5 * u)[None, :]
    result = power.dominant_eigenvalue(operator)
    assert result["method"] == "power"
    assert result["converged"] and result["residual"] <= 1e-10
    assert result["lambda1"] == pytest.approx(max(abs(np.linalg.eigvals(operator))), rel=1e-9)


def test_arpack_fallback_after_nonconvergence():
    matrix = np.array([[0.5, 0.2, 0.1], [0.3, 0.4, 0.2], [0.1, 0.2, 0.4]])
    result = power.dominant_eigenvalue(matrix, max_iterations=0)
    assert result["method"] == "arpack"
    assert result["residual"] <= 1e-10
    assert result["lambda1"] == pytest.approx(max(abs(np.linalg.eigvals(matrix))))


def test_dense_fallback_after_arpack_failure(monkeypatch):
    def fail(*args, **kwargs):
        raise ArithmeticError("synthetic solver failure")
    monkeypatch.setattr(power, "eigs", fail)
    matrix = np.array([[0.1, 0.5, 0.1], [0.4, 0.1, 0.2], [0.2, 0.1, 0.3]])
    result = power.dominant_eigenvalue(matrix, max_iterations=0)
    assert result["method"] == "dense_fallback"
    assert result["lambda1"] == pytest.approx(max(abs(np.linalg.eigvals(matrix))))
    assert "synthetic solver failure" in result["fallback_reasons"][-1]


def test_sampling_summary_invalid_denominator_and_statistics():
    fits = [{"usable": True, "lambda1": x} for x in [0.8, 1.1, 1.2]]
    fits.append({"usable": False, "lambda1": None, "failure": "unidentifiable_predictor_variance"})
    result = power.estimator_summary(fits, 1.15)
    assert result["usable_fit_count"] == 3
    assert result["usable_fit_rate"] == 0.75
    assert result["failure_rates_all_datasets"]["unidentifiable_predictor_variance"] == 0.25
    assert result["unidentifiable_fit_count"] == 1
    assert result["numerical_failure_count"] == 0
    assert result["correct_side_probability_all_datasets"] == 0.5
    assert result["correct_side_probability_usable_fits"] == pytest.approx(2 / 3)
    assert result["median"] == 1.1
    assert result["median_bias"] == pytest.approx(-0.05)
    assert result["bias"] == pytest.approx(np.mean([0.8, 1.1, 1.2]) - 1.15)
    assert result["rmse"] == pytest.approx(np.sqrt(np.mean((np.array([0.8, 1.1, 1.2]) - 1.15) ** 2)))
    np.testing.assert_allclose(result["sampling_interval_90"], np.quantile([0.8, 1.1, 1.2], [0.05, 0.95]))


def test_all_invalid_and_verdict_boundary():
    invalid = {"usable": False, "lambda1": None, "failure": "unidentifiable_predictor_variance"}
    assert power.estimator_summary([invalid], 1.2)["median"] is None
    records = [{"fits": {"naive": {"usable": True, "lambda1": 1.4},
                         "corrected": {"usable": True, "lambda1": 1.25}}} for _ in range(10)]
    records[0]["fits"]["corrected"] = invalid
    result = power.summarize_design(records, power.DESIGNS[0], 1.2)
    assert result["correction_prediction"]["verdict"] == "successful"
    records[1]["fits"]["corrected"] = invalid
    assert power.summarize_design(records, power.DESIGNS[0], 1.2)["correction_prediction"]["verdict"] == "unsuccessful"
    for record in records:
        record["fits"]["corrected"] = {"usable": True, "lambda1": 1.4}
    assert power.summarize_design(records, power.DESIGNS[0], 1.2)["correction_prediction"]["verdict"] == "unsuccessful"


def test_named_streams_and_small_dataset_reproducibility(monkeypatch):
    original_grid = power.trait_grid
    monkeypatch.setattr(power, "trait_grid", lambda: original_grid(17))
    design = power.Design(5, 2, 40)
    first = power.simulate_dataset(design, 0)
    second = power.simulate_dataset(design, 0)
    assert first == second
    assert len(set(first["seeds"].values())) == 4
    assert power.simulate_dataset(design, 1)["seeds"] != first["seeds"]
    assert power.named_seed(power.Design(6, 2, 40), 0, "parent_traits") != first["seeds"]["parent_traits"]


def test_numerical_failure_is_retained(monkeypatch):
    original_grid = power.trait_grid
    monkeypatch.setattr(power, "trait_grid", lambda: original_grid(17))
    def failure(*args, **kwargs):
        raise ArithmeticError("test failure")
    monkeypatch.setattr(power, "dominant_eigenvalue", failure)
    record = power.simulate_dataset(power.Design(8, 3, 100), 0)
    assert not record["fits"]["naive"]["usable"]
    assert record["fits"]["naive"]["lambda1"] is None
    assert record["fits"]["naive"]["failure"] == "numerical_kernel_or_eigenvalue_failure"


def test_atomic_json_strict_and_failure_preserves_original(tmp_path, monkeypatch):
    target = tmp_path / "record.json"
    power.atomic_json(target, {"x": 1})
    def fail(*args, **kwargs):
        raise OSError("synthetic replace failure")
    with monkeypatch.context() as context:
        context.setattr(power.os, "replace", fail)
        with pytest.raises(OSError):
            power.atomic_json(target, {"x": 2})
    assert json.loads(target.read_text()) == {"x": 1}
    assert list(tmp_path.iterdir()) == [target]
    power.atomic_json(target, {"x": float("nan"), "y": np.float64(2)})
    assert json.loads(target.read_text()) == {"x": None, "y": 2}


@pytest.mark.parametrize("workers", [1, 2])
def test_cli_small_synthetic_resume_and_identity(tmp_path, monkeypatch, capsys, workers):
    # Tiny synthetic configuration for plumbing only, never a design pass-rate test.
    monkeypatch.setattr(power, "DESIGNS", (power.Design(4, 2, 40),))
    monkeypatch.setattr(power, "REPLICATES", 2)
    original_grid = power.trait_grid
    monkeypatch.setattr(power, "trait_grid", lambda: original_grid(17))
    output = tmp_path / "summary.json"
    resume = tmp_path / "seeds"
    argv = ["--out", str(output), "--resume-dir", str(resume), "--workers", str(workers)]
    assert power.main(argv) == 0
    first = output.read_bytes()
    records = list(resume.glob("*.json"))
    assert len(records) == 2
    assert power.main(argv) == 0
    assert output.read_bytes() == first
    summary = json.loads(first)
    assert len(summary["per_seed_records"]) == 2
    assert "Optimistic measurement floor" in summary["calibration_scope"]
    assert "initial parent-note production" in summary["excluded_uncertainties"]
    assert summary["provenance"]["source_sha256"]
    assert len(capsys.readouterr().out.splitlines()) <= 20
    record = json.loads(records[0].read_text())
    record["provenance"]["source_sha256"] = "stale"
    records[0].write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Resume identity mismatch"):
        power.main(argv)
    assert output.read_bytes() == first


def test_cli_rejects_zero_workers(tmp_path):
    with pytest.raises(SystemExit):
        power.main(["--out", str(tmp_path / "o"), "--resume-dir", str(tmp_path / "r"), "--workers", "0"])
