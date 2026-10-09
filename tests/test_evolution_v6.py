"""Small algebra, sampling-law and persistence checks, never the registered run."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit, ndtr

from spectral_security.p1 import evolution_v6 as ev


def tiny_config(**kwargs):
    return ev.Config(**({"k": 3, "kernel": "mutation", "source": 5,
                        "seed_type": "weak", "n_bins": 9, "generations": 2} | kwargs))


def test_registered_design():
    configs = ev.approved_configs()
    assert len(configs) == 24
    assert len({c.name for c in configs}) == 24
    assert {c.k for c in configs} == {3, 6}
    assert {c.source for c in configs} == {0, 5, 20}
    assert {c.kernel for c in configs} == {"identity", "mutation"}
    assert {c.seed_trait for c in configs} == {0.12, 0.9}
    assert all(c.generations == 30 and c.n_bins == 561 and c.initial_count == 20 for c in configs)
    assert ev.REPLICATES == 200 and ev.MASTER_SEED == 20261006
    assert ev.CONVERGENCE_BINS == (281, 1121)


def test_full_tail_cdf_kernel_and_grid():
    z, traits = ev.trait_grid()
    assert len(z) == 561 and z[0] == -8 and z[-1] == 6
    assert traits[0] > 0 and traits[-1] < 1
    # Broad distribution deliberately puts appreciable mass outside center range.
    kernel = ev.integrated_kernel(z, 0, 0.6, 3)
    edges = ev.logit_boundaries(z)
    np.testing.assert_allclose(kernel.sum(axis=0), 1, atol=1e-14)
    np.testing.assert_allclose(kernel[0], ndtr((edges[1] - 0.6 * z) / 3))
    np.testing.assert_allclose(kernel[-1], ndtr((0.6 * z - edges[-2]) / 3))
    assert np.all(kernel >= 0)
    assert expit(edges[0]) == 0 and expit(edges[-1]) == 1


def test_integrated_kernel_preserves_tiny_upper_tails():
    z = np.array([-1.0, 0, 1])
    kernel = ev.integrated_kernel(z, -8, 0, 1)
    assert kernel[-1, 0] > 0  # direct 1-CDF subtraction would round this to zero
    np.testing.assert_allclose(kernel[-1, 0], ndtr(-8.5), rtol=1e-12)


@pytest.mark.parametrize("parameters", [(0, 0, 0), (float("nan"), 0, 1), (0, 0, -1)])
def test_invalid_kernel_parameters(parameters):
    with pytest.raises(ValueError):
        ev.integrated_kernel(np.array([-1., 1.]), *parameters)


def test_source_is_normalized_and_nonnegative():
    z, _ = ev.trait_grid(9)
    nu = ev.source_density(z)
    np.testing.assert_allclose(nu.sum(), 1)
    assert np.all(nu >= 0)


def test_identity_k3_is_supercritical_on_full_grid():
    config = tiny_config(kernel="identity")
    p = ev.prepare_operator(config)
    assert p["classification"] == "supercritical"
    np.testing.assert_allclose(p["lambda1"], 1.5 * expit(6))
    np.testing.assert_array_equal(p["kernel"], np.eye(9))
    assert "stationary_unit_sources" not in p


def test_perron_matches_small_dense_reference():
    config = tiny_config(n_bins=15)
    p = ev.prepare_operator(config)
    values = np.linalg.eigvals(p["operator"])
    ordered = np.sort(abs(values))[::-1]
    np.testing.assert_allclose(p["lambda1"], ordered[0], atol=1e-10)
    np.testing.assert_allclose(p["lambda2_modulus"], ordered[1], atol=1e-10)
    np.testing.assert_allclose(p["operator"] @ p["v1"], p["lambda1"] * p["v1"], atol=1e-10)


def test_initial_twenty_notes_nearest_trait_not_logit():
    c = tiny_config()
    _, u = ev.trait_grid(c.n_bins)
    f, index = ev.initial_counts(c, u)
    assert index == np.argmin(abs(u - 0.12))
    assert f.sum() == 20 and f[index] == 20


def test_deterministic_recursion_growth_and_price():
    c = tiny_config()
    p = ev.prepare_operator(c)
    d = ev.deterministic_prediction(c, p)
    for g in range(c.generations):
        np.testing.assert_allclose(d["bin_counts"][g + 1], p["operator"] @ d["bin_counts"][g] + 5 * p["nu"])
        np.testing.assert_allclose(d["total_growth"][g], d["descendant_R0"][g] + 5 / d["mass"][g])
        assert abs(d["price"][g]["identity_residual"]) < 1e-14


def test_resolvent_and_source_alignment_not_scalar_approximation():
    # A controlled subcritical two-type example where source alignment matters.
    c = tiny_config(n_bins=2, source=5)
    operator = np.diag([0.2, 0.8])
    p = {"traits": np.array([0.1, 0.9]), "operator": operator,
         "nu": np.array([1., 0]), "v1": np.array([0., 1.]),
         "lambda1": 0.8, "classification": "subcritical",
         "stationary_unit_sources": np.diag([1 / 0.8, 1 / 0.2])}
    stationary = ev.deterministic_prediction(c, p)["stationary"]
    np.testing.assert_allclose(stationary["mass"], 6.25)
    np.testing.assert_allclose(stationary["scalar_approximation"], 25)
    assert stationary["scalar_relative_error"] == pytest.approx(3)
    assert stationary["stationarity_residual_l1"] < 1e-12
    aligned = stationary["aligned_source_control"]
    assert aligned["mass"] == pytest.approx(25)
    assert aligned["vector_error_l1"] < 1e-12


def test_price_source_term_realized_and_empty_cases():
    traits = np.array([0.1, 0.9])
    result = ev.price_terms(np.array([3, 1]), np.array([1, 3]), np.array([4, 0]),
                            traits, np.array([2, 2]))
    assert result["selection"] == pytest.approx(0.2)
    assert result["transmission"] == pytest.approx(0.2)
    assert result["immigrant_mixture"] == pytest.approx(-0.3)
    assert result["identity_residual"] == pytest.approx(0, abs=1e-14)
    undefined = ev.price_terms(np.array([3, 1]), np.zeros(2), np.array([4, 0]), traits, np.zeros(2))
    assert not undefined["identified"] and undefined["selection"] is None
    assert undefined["next_mean"] == pytest.approx(0.1)


class ScriptedRNG:
    """Inspect the exact aggregate law without a large Monte Carlo check."""
    def __init__(self, expected_trials, expected_p):
        self.expected_trials = expected_trials
        self.expected_p = expected_p
        self.multinomial_calls = []

    def binomial(self, trials, p):
        np.testing.assert_array_equal(trials, self.expected_trials)
        np.testing.assert_allclose(p, self.expected_p)
        return np.array([4, 0], dtype=np.int64)

    def poisson(self, source):
        assert source == 5
        return 2

    def multinomial(self, n, probabilities):
        self.multinomial_calls.append((n, probabilities.copy()))
        return np.array([0, n], dtype=np.int64)


def test_count_simulation_aggregate_binomial_and_multinomial_allocation():
    c = tiny_config(n_bins=2, generations=1)
    p = {"traits": np.array([0.12, 0.9]), "kernel": np.array([[0.3, 0.1], [0.7, 0.9]]),
         "nu": np.array([0.2, 0.8])}
    rng = ScriptedRNG(np.array([60, 0]), 0.5 * p["traits"])
    counts, price = ev.simulate_counts(c, p, rng)
    np.testing.assert_array_equal(counts, [[20, 0], [0, 6]])
    assert len(rng.multinomial_calls) == 2
    np.testing.assert_array_equal(rng.multinomial_calls[0][1], p["kernel"][:, 0])
    assert abs(price[0]["identity_residual"]) < 1e-14


def test_no_population_cap_or_explicit_note_array():
    c = tiny_config(kernel="identity", n_bins=2, source=0, generations=1, initial_count=30000)
    p = {"traits": np.array([0.12, 0.9]), "kernel": np.eye(2), "nu": np.array([1., 0])}

    class AllOffspring:
        def binomial(self, trials, probability):
            return trials
        def poisson(self, source):
            return 0
        def multinomial(self, n, probabilities):
            return np.zeros(2, dtype=np.int64)

    counts, _ = ev.simulate_counts(c, p, AllOffspring())
    assert counts[-1].sum() == 90000


def test_extinction_is_not_survival_selection_and_immigration_restarts():
    c = tiny_config(kernel="identity", initial_count=0, generations=2)
    p = ev.prepare_operator(c)
    history, _ = ev.simulate_counts(c, p, np.random.default_rng(3))
    assert history.shape == (3, 9)
    assert history[0].sum() == 0 and history[1].sum() > 0
    zero_source = replace(c, source=0)
    extinct, _ = ev.simulate_counts(zero_source, p, np.random.default_rng(3))
    np.testing.assert_array_equal(extinct, np.zeros((3, 9)))


def test_seed_streams_are_reproducible_and_distinct():
    c = tiny_config()
    assert ev.named_seed(c, 0) == ev.named_seed(c, 0)
    assert ev.named_seed(c, 0) != ev.named_seed(c, 1)
    assert ev.named_seed(c, 0) != ev.named_seed(replace(c, source=20), 0)


def test_resumption_success_and_identity_guard(tmp_path, monkeypatch):
    c = tiny_config()
    p = ev.prepare_operator(c)
    record = ev.run_seed(c, p, 0, tmp_path, {"test": True})
    assert record["status"] == "ok"
    with np.load(record["counts_artifact"]) as saved:
        assert saved["counts"].shape == (3, 9)
    def must_not_repeat(*args):
        pytest.fail("completed seed was recomputed")
    monkeypatch.setattr(ev, "simulate_counts", must_not_repeat)
    assert ev.run_seed(c, p, 0, tmp_path, {"test": True}) == record
    with pytest.raises(ValueError, match="identity mismatch"):
        ev.run_seed(c, p, 0, tmp_path, {"test": False})


def test_resume_rejects_corrupted_count_artifact(tmp_path):
    c = tiny_config()
    p = ev.prepare_operator(c)
    record = ev.run_seed(c, p, 0, tmp_path, {"test": True})
    Path(record["counts_artifact"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        ev.run_seed(c, p, 0, tmp_path, {"test": True})


def test_failure_is_saved_and_not_replaced(tmp_path, monkeypatch):
    c = tiny_config()
    p = ev.prepare_operator(c)
    calls = []
    def fail(*args):
        calls.append(1)
        raise ArithmeticError("synthetic failure")
    monkeypatch.setattr(ev, "simulate_counts", fail)
    first = ev.run_seed(c, p, 1, tmp_path, {"test": True})
    second = ev.run_seed(c, p, 1, tmp_path, {"test": True})
    assert first == second and len(calls) == 1
    assert first["status"] == "numerical_failure"
    assert first["error_type"] == "ArithmeticError"
    assert first["seed"]["replicate"] == 1


def test_unconditional_ratios_differ_from_population_means(tmp_path):
    c = tiny_config(n_bins=2, generations=1)
    records = []
    # One large low-trait population, one small high-trait population, one empty.
    for replicate, population in enumerate(([9, 0], [0, 1], [0, 0])):
        path = tmp_path / f"{replicate}.npz"
        counts = np.array([population, population])
        np.savez_compressed(path, counts=counts)
        records.append({"status": "ok", "counts_artifact": str(path),
                        "price": [{key: None for key in ("selection", "transmission", "immigrant_mixture", "change", "identity_residual")}]})
    records.append({"status": "numerical_failure"})
    traits = np.array([0.1, 0.9])
    expected = np.array([[3., 1 / 3], [3., 1 / 3]])
    prediction = {"bin_counts": expected, "mass": expected.sum(axis=1),
                  "trait_ratio_of_expectations": np.array([0.18, 0.18]),
                  "descendant_R0": np.array([0.27, 0.27])}
    out = ev.summarize(c, {"traits": traits}, records, prediction)
    np.testing.assert_allclose(out["mass"]["estimate"], 10 / 3)
    np.testing.assert_allclose(out["trait_ratio_of_expected_counts"]["estimate"], 0.18)
    np.testing.assert_allclose(out["mean_within_population_trait_nonempty"]["estimate"], 0.5)
    np.testing.assert_array_equal(out["mean_within_population_trait_nonempty"]["n"], 2)
    np.testing.assert_allclose(out["empty_population"]["estimate"], 1 / 3)
    assert out["numerical_failures"] == 1 and out["usable_replicates"] == 3


def test_deterministic_suite_caches_spectrum_across_sources_and_seeds(monkeypatch):
    calls = []
    real_prepare = ev.prepare_operator
    def tracked(config):
        calls.append(config)
        return real_prepare(config)
    monkeypatch.setattr(ev, "prepare_operator", tracked)
    configs = [tiny_config(source=source, seed_type=seed_type)
               for source in (0, 5, 20) for seed_type in ("strong", "weak")]
    cache, predictions, spectra = ev.deterministic_suite(configs)
    assert len(calls) == 1 and len(cache) == 1 and len(spectra) == 1
    assert len(predictions) == 6


def test_configuration_serialization_and_small_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "REPLICATES", 2)
    c = tiny_config()
    p = ev.prepare_operator(c)
    d = ev.deterministic_prediction(c, p)
    result = ev.run_configuration((c, p, d, tmp_path, {"test": True}))
    assert result["status"] == "complete"
    assert result["monte_carlo"]["planned_replicates"] == 2
    assert result["source_bookkeeping"] == {"N": 1000, "w0": 0.5, "h": 0.01}
    restored = json.loads((tmp_path / c.name / "summary.json").read_text())
    assert restored == result
    assert not list(tmp_path.rglob("*.tmp"))
    assert len(list(tmp_path.rglob("seed_*.json"))) == 2


def test_configuration_aggregation_failure_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "REPLICATES", 1)
    c = tiny_config()
    p = ev.prepare_operator(c)
    def fail(*args):
        raise ArithmeticError("synthetic aggregation failure")
    monkeypatch.setattr(ev, "summarize", fail)
    with pytest.raises(ArithmeticError):
        ev.run_configuration((c, p, ev.deterministic_prediction(c, p), tmp_path, {"test": True}))
    saved = json.loads((tmp_path / c.name / "configuration_failure.json").read_text())
    assert saved["completed_seed_records"] == 1
    assert saved["status"] == "configuration_failure"
    assert len(saved["planned_seeds"]) == 1
    assert (tmp_path / c.name / "seed_0000.json").exists()


def test_main_tiny_integration_and_resume_only(tmp_path, monkeypatch, capsys):
    # Patch the *unit workload*, not the registered CLI settings. All matrices
    # have at most 9 bins, two configurations and two generations/replicates.
    monkeypatch.setattr(ev, "N_BINS", 7)
    monkeypatch.setattr(ev, "CONVERGENCE_BINS", (5, 9))
    monkeypatch.setattr(ev, "REPLICATES", 2)
    configs = [tiny_config(n_bins=7, kernel=kernel) for kernel in ("mutation", "identity")]
    monkeypatch.setattr(ev, "approved_configs", lambda: configs)
    out = tmp_path / "out.json"
    args = ["--out", str(out), "--resume-dir", str(tmp_path / "resume"), "--workers", "1"]
    assert ev.main(args) == 0
    saved = json.loads(out.read_text())
    assert saved["status"] == "complete"
    assert len(saved["configurations"]) == 2 and len(saved["spectra"]) == 6
    assert len(saved["grid_convergence"][configs[0].name]) == 2
    assert len(saved["descriptive_E1_comparison"]) == 1
    assert not saved["descriptive_E1_comparison"][configs[0].name]["establishes_E1_in_agents"]
    def must_not_repeat(*args):
        pytest.fail("main resumed a finished simulation")
    monkeypatch.setattr(ev, "simulate_counts", must_not_repeat)
    assert ev.main(args) == 0
    assert json.loads(out.read_text()) == saved
    assert len(capsys.readouterr().out.splitlines()) <= 20


def test_main_deterministic_failure_preserves_planned_configs(tmp_path, monkeypatch):
    config = tiny_config()
    monkeypatch.setattr(ev, "approved_configs", lambda: [config])
    def fail(*args):
        raise ArithmeticError("synthetic spectrum failure")
    monkeypatch.setattr(ev, "deterministic_suite", fail)
    path = tmp_path / "output.json"
    resume = tmp_path / "resume"
    with pytest.raises(ArithmeticError):
        ev.main(["--out", str(path), "--resume-dir", str(resume)])
    failed = json.loads(path.read_text())
    assert failed["status"] == "deterministic_numerical_failure"
    assert len(failed["configs"]) == 1 and failed["replicates"] == 200
    assert (resume / "deterministic_failure.json").exists()
    assert (resume / "manifest.json").exists()


def test_json_nonfinite_values_are_null(tmp_path):
    path = tmp_path / "result.json"
    ev.atomic_json(path, {"array": np.array([np.nan, np.inf, 1.]), "number": np.int64(2)})
    assert json.loads(path.read_text()) == {"array": [None, None, 1.], "number": 2}
    assert "NaN" not in path.read_text()


def test_main_help_and_worker_validation(capsys):
    with pytest.raises(SystemExit) as exc:
        ev.main(["--help"])
    assert exc.value.code == 0
    assert "--resume-dir" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        ev.main(["--out", "unused.json", "--resume-dir", "unused", "--workers", "0"])
    assert exc.value.code == 2
