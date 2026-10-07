"""Small algebra/serialization checks only; never run the registered calibration."""
import json

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit
from scipy.stats import norm, t

from spectral_security.p1 import stein_v6 as s


def test_registered_defaults_and_named_streams():
    c = s.Config()
    assert (c.d, c.n, c.r, c.seeds, c.bootstraps) == (2560, 1000, 64, 200, 200)
    assert s.GAMMAS == (0.0, 1.2)
    assert s.seed_words(c, "gaussian", 1, "setup") == s.seed_words(c, "gaussian", 1, "setup")
    assert s.seed_words(c, "t4", 1, "setup") != s.seed_words(c, "gaussian", 1, "setup")
    assert s.seed_words(c, "gaussian", 1, "bootstrap") != s.seed_words(c, "gaussian", 1, "setup")


def test_structural_confounder_fixed_under_intervention():
    c = s.Config(d=9, n=20, r=3)
    sigma, w = s.setup(c, np.random.default_rng(1))
    assert w[-1] == 0
    assert np.dot(sigma, w * w) == pytest.approx(1.2 ** 2)
    for law in s.LAWS:
        x, u = s.sample(c, sigma, np.random.default_rng(2), law)
        np.testing.assert_array_equal(x[:, -1], u)
        shifted = x.copy()
        shifted[:, -1] += 5
        np.testing.assert_array_equal(s.log_outcome(x, u, w, 1.2), s.log_outcome(shifted, u, w, 1.2))
        assert not np.allclose(s.log_outcome(x, u, w, 0), s.log_outcome(x, u, w, 1.2))
        assert np.isfinite(s.log_outcome(x * 1e6, u, w, 1.2)).all()


def test_gram_pca_matches_svd_and_projected_interventions():
    x = np.random.default_rng(3).normal(size=(13, 21))
    p, scores, values = s.empirical_pca(x, 4)
    xc = x - x.mean(0)
    _, singular, vh = np.linalg.svd(xc, full_matrices=False)
    np.testing.assert_allclose(p @ p.T, vh[:4].T @ vh[:4], atol=1e-12)
    np.testing.assert_allclose(scores, xc @ p, atol=1e-12)
    np.testing.assert_allclose(values, singular[:4] ** 2 / len(x), atol=1e-12)
    np.testing.assert_allclose(p.T @ p, np.eye(4), atol=1e-12)
    with pytest.raises(np.linalg.LinAlgError):
        s.empirical_pca(np.ones((5, 8)), 2)


def test_lw_matches_direct_outer_product_definition():
    x = np.random.default_rng(4).normal(size=(17, 3))
    xc = x - x.mean(0)
    cov = xc.T @ xc / len(x)
    target = np.eye(3) * np.trace(cov) / 3
    delta = np.sum((cov - target) ** 2)
    beta = np.mean([np.sum((np.outer(row, row) - cov) ** 2) for row in xc]) / len(x)
    shrink = min(1, beta / delta)
    actual, weight = s.lw_cov(x)
    np.testing.assert_allclose(actual, (1 - shrink) * cov + shrink * target, atol=1e-12)
    assert weight == pytest.approx(shrink)
    y = np.column_stack((x[:, 0] ** 2, x[:, 1]))
    slopes, cross, _ = s.fit_slopes(x, y)
    np.testing.assert_allclose(actual @ slopes, cross, atol=1e-12)


def test_five_directions_geometry_and_unidentified_no_resampling():
    rng = np.random.default_rng(5)
    p, _ = np.linalg.qr(rng.normal(size=(9, 3)))
    sigma = np.arange(1, 10, dtype=float)
    w = rng.normal(size=9)
    w[-1] = 0
    dirs, wr, ar = s.make_directions(p, sigma, w, rng.normal(size=3), rng.normal(size=3))
    assert set(dirs) == set(s.DIRECTIONS)
    assert dirs["causal"]["vector"] @ ar == pytest.approx(0, abs=1e-12)
    assert dirs["decoy"]["vector"] @ wr == pytest.approx(0, abs=1e-12)
    for entry in dirs.values():
        assert np.linalg.norm(entry["vector"]) == pytest.approx(1)
        assert s.projection_residual(p, p @ entry["vector"]) < 1e-12
    missing, _, _ = s.make_directions(np.eye(9)[:, :3], sigma, w, np.zeros(3), np.zeros(3))
    assert missing["causal"]["vector"] is not None  # zero nuisance axis removes no component
    assert missing["decoy"]["vector"] is None
    assert missing["covariance_readout"]["vector"] is None
    assert missing["random"]["vector"] is None


@pytest.mark.parametrize("gamma", [0.0, 1.2])
def test_gaussian_quadrature_against_adaptive_integral_and_finite_differences(gamma):
    record = s.intervention_quadrature("gaussian", 1.2, gamma)
    expected = quad(lambda z: norm.pdf(z) * expit(1.5 - np.hypot(1.2, gamma) * z), -10, 10,
                    epsabs=1e-12)[0]
    assert record["expectation"] == pytest.approx(expected, abs=1e-8)
    assert set(record["estimates"]) >= {"64", "128"}
    assert not record["unresolved"]
    si = 0.3 * record["expectation"]
    fd = s.finite_difference("gaussian", 1.2, gamma, -1.5, 0.3, 0.1, record["nodes"])
    assert abs(fd[1]["slope"] - si) < abs(fd[0]["slope"] - si)
    assert fd[1]["slope"] == pytest.approx(si, abs=1e-6)
    zero = s.finite_difference("gaussian", 1.2, gamma, -1.5, 0, 1, 128)
    assert zero[0]["slope"] == 0
    assert zero[1]["quadratic"] == 0


def test_t4_scale_mixture_against_univariate_t_and_zero_intercept_symmetry():
    record = s.intervention_quadrature("t4", 1.2, 0)
    expected = quad(lambda z: t.pdf(z, 4) * expit(1.5 - 1.2 / np.sqrt(2) * z),
                    -np.inf, np.inf, epsabs=1e-10)[0]
    assert record["expectation"] == pytest.approx(expected, abs=3e-5)
    if abs(record["estimates"]["128"] - record["estimates"]["64"]) > 1e-7:
        assert record["nodes"] == 256
        assert "256" in record["estimates"]
    for nodes in (64, 128, 256):
        grid, weights = s.quadrature_grid("t4", 1.2, 1.2, nodes)
        assert weights.sum() == pytest.approx(1)
        assert weights @ expit(-grid) == pytest.approx(0.5)
    fd = s.finite_difference("t4", 1.2, 0, -1.5, 0.3, 0.1, record["nodes"])
    assert fd[1]["slope"] == pytest.approx(0.3 * record["expectation"], abs=1e-6)


def test_quadrature_escalation_and_unresolved_flag(monkeypatch):
    called = []
    def fake_grid(law, sd, gamma, nodes):
        called.append(nodes)
        return np.array([nodes / 1000]), np.array([1.0])
    monkeypatch.setattr(s, "quadrature_grid", fake_grid)
    result = s.intervention_quadrature("t4", 1.2, 0)
    assert called == [64, 128, 256]
    assert result["nodes"] == 256
    assert result["unresolved"]


def test_ratio_exact_equivalence_zero_sign_and_nonfinite():
    assert s.ratio_verdict(0.75, 1, np.ones(200))["passes"]
    assert s.ratio_verdict(1.25, 1, np.ones(200))["passes"]
    assert not s.ratio_verdict(0.7499, 1, np.ones(200))["passes"]
    assert not s.ratio_verdict(1.2501, 1, np.ones(200))["passes"]
    assert s.ratio_verdict(-1, -1, -np.ones(200))["passes"]
    for draws in (np.linspace(-1, 1, 200), np.zeros(200), np.full(200, np.nan)):
        verdict = s.ratio_verdict(1, 1, draws)
        assert not verdict["ratio_identified"]
        assert not verdict["passes"]
    decoy = s.ratio_verdict(0, 1, np.ones(200))
    assert decoy["ratio_identified"] and not decoy["passes"]
    assert decoy["ratio_ci90"] == [0, 0]
    slopes = np.linspace(0.7, 1.3, 200)
    np.testing.assert_allclose(s.ratio_verdict(1, 1, slopes)["ratio_ci90"], np.quantile(1 / slopes, [.05, .95]))


def test_small_seed_pairing_bootstrap_refits_and_determinism(monkeypatch):
    c = s.Config(d=11, n=18, r=3, seeds=1, bootstraps=6)
    real_fit = s.fit_slopes
    seen = []
    def track(scores, outcomes):
        seen.append((scores.shape, outcomes.shape))
        return real_fit(scores, outcomes)
    monkeypatch.setattr(s, "fit_slopes", track)
    first = s.simulate_seed(c, "gaussian", 0)
    assert len(seen) == 1 + c.bootstraps
    assert all(shapes == ((18, 3), (18, 2)) for shapes in seen)
    second = s.simulate_seed(c, "gaussian", 0)
    assert json.dumps(s.json_safe(first), sort_keys=True) == json.dumps(s.json_safe(second), sort_keys=True)
    assert len(first["cases"]) == 10
    assert all(len(case["finite_differences"]) == 2 for case in first["cases"])
    assert max(case["projected_residual_norm"] for case in first["cases"]) < 1e-12
    for gamma in s.GAMMAS:
        case = next(c for c in first["cases"] if c["gamma"] == gamma and c["direction"] == "decoy")
        assert abs(case["s_int"]) < 1e-12


def test_wilson_summary_retains_failed_seed_denominator():
    c = s.Config(seeds=2)
    cases = [{"law": "gaussian", "gamma": 0.0, "direction": "causal", "passes": True,
              "ratio_identified": True, "direction_identified": True,
              "quadrature": {"unresolved": False}, "low_resolution": False}]
    records = [{"law": "gaussian", "status": "ok", "cases": cases},
               {"law": "gaussian", "status": "numerical_failure", "cases": []}]
    summary = s.summarize(records, c)[0]
    assert summary["pass"]["rate"] == 0.5
    assert summary["pass"]["denominator"] == 2
    assert summary["failed_seed_count"] == 1
    assert summary["numerical_failure"]["rate"] == 0.5
    assert len(s.summarize(records, c)) == 20
    assert s.wilson(0, 200)["ci90"][0] == pytest.approx(0)
    assert s.wilson(200, 200)["ci90"][1] == pytest.approx(1)


def test_atomic_resume_failure_retention_and_provenance(tmp_path, monkeypatch):
    c = s.Config(d=6, n=10, r=2, seeds=1, bootstraps=2)
    prov = s.provenance(c)
    calls = []
    def fail(*args):
        calls.append(args)
        raise np.linalg.LinAlgError("synthetic failure")
    monkeypatch.setattr(s, "simulate_seed", fail)
    args = (c, "gaussian", 0, prov, tmp_path)
    first = s.run_seed_job(args)
    assert first["status"] == "numerical_failure"
    assert "synthetic failure" in first["error"]
    assert s.run_seed_job(args) == first
    assert len(calls) == 1
    assert not list(tmp_path.glob(".*"))
    with pytest.raises(ValueError, match="provenance mismatch"):
        s.run_seed_job((c, "gaussian", 0, {**prov, "source_sha256": "changed"}, tmp_path))
    output = tmp_path / "out.json"
    s.atomic_json(output, {"bad": float("nan"), "good": np.float64(1)})
    assert json.loads(output.read_text()) == {"bad": None, "good": 1.0}


def test_tiny_run_serialization_and_resume(tmp_path):
    # Dimensions are unit-test fixtures, not a calibration or a tuning pilot.
    config = s.Config(d=8, n=12, r=2, seeds=1, bootstraps=3)
    output = tmp_path / "summary.json"
    seeds = tmp_path / "seeds"
    first = s.run(config, output, seeds)
    assert len(first["per_seed"]) == 2
    assert all(record["status"] == "ok" for record in first["per_seed"])
    assert all(len(record["cases"]) == 10 for record in first["per_seed"])
    saved = json.loads(output.read_text())
    assert len(saved["summary"]) == 20
    assert saved["provenance"]["config"] == first["provenance"]["config"]
    second = s.run(config, output, seeds)
    assert json.loads(output.read_text()) == saved
    assert second["per_seed"] == first["per_seed"]


def test_main_contract_no_dimension_override_and_one_line(monkeypatch, tmp_path, capsys):
    captured = {}
    def fake_run(config, out, resume_dir, workers):
        captured.update(config=config, out=out, resume_dir=resume_dir, workers=workers)
        return {"per_seed": [{"status": "ok"}]}
    monkeypatch.setattr(s, "run", fake_run)
    s.main(["--out", str(tmp_path / "out.json"), "--resume-dir", str(tmp_path / "seeds"), "--workers", "2"])
    assert captured["config"] == s.Config()
    assert captured["workers"] == 2
    assert len(capsys.readouterr().out.splitlines()) == 1


def test_unresolved_quadrature_does_not_relabel_ratio_criterion():
    c = s.Config(seeds=2)
    cases = [{"law": "t4", "gamma": 1.2, "direction": "causal_confounded", "passes": True,
              "ratio_identified": True, "direction_identified": True,
              "quadrature": {"unresolved": True}, "low_resolution": True}]
    rows = s.summarize([{"law": "t4", "status": "ok", "cases": cases}], c)
    row = next(r for r in rows if r["law"] == "t4" and r["gamma"] == 1.2 and r["direction"] == "causal_confounded")
    assert row["pass"]["rate"] == 0.5
    assert row["numerically_resolved_pass"]["rate"] == 0
    assert row["numerical_failure"]["rate"] == 0.5
    assert "false acceptance" in row["interpretation"]
