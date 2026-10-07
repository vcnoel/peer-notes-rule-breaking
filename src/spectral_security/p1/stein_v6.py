"""Registered P1-00c section C, CPU-only fluctuation-response calibration.

Coordinates are the population covariance eigenbasis (no dense random rotation).
Bootstrap intervals condition on the empirical PCA basis, directions and exact
numerator. The covariance readout is in-sample, not causal validation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile
import traceback

import numpy as np
import scipy
from scipy.linalg import eigh
from scipy.special import expit, roots_genlaguerre, roots_hermitenorm
from scipy.stats import kurtosis, norm

MASTER_SEED = 20261006
LAWS = ("gaussian", "t4")
GAMMAS = (0.0, 1.2)
DIRECTIONS = ("causal", "decoy", "causal_confounded", "covariance_readout", "random")
SCHEMA = 1


@dataclass(frozen=True)
class Config:
    d: int = 2560
    n: int = 1000
    r: int = 64
    seeds: int = 200
    bootstraps: int = 200
    master_seed: int = MASTER_SEED
    intercept: float = -1.5
    signal_sd: float = 1.2

    def validate(self):
        if not (2 <= self.d and 1 <= self.r < min(self.d, self.n)):
            raise ValueError("Require 1 <= r < min(d,n) and d >= 2")
        if min(self.seeds, self.bootstraps) < 1:
            raise ValueError("seeds and bootstraps must be positive")


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def seed_words(config, law, replicate, stream):
    """Stable independent streams, unaffected by execution order or Python hash."""
    payload = ["P1-00c-C", asdict(config), law, int(replicate), stream]
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).digest()
    return [int.from_bytes(digest[i:i + 4], "little") for i in range(0, 32, 4)]


def rng_for(config, law, replicate, stream):
    return np.random.default_rng(np.random.SeedSequence(seed_words(config, law, replicate, stream)))


def provenance(config):
    return {"schema": SCHEMA, "config": asdict(config),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "laws": list(LAWS), "gammas": list(GAMMAS),
            "thread_environment": {key: os.environ.get(key) for key in
                                   ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            "coordinates": "population covariance eigenbasis; equivalent orthogonal rotation",
            "bootstrap": "paired rows; conditional on fitted PCA, directions, quadrature numerator",
            "readout_caveat": "in-sample covariance readout; diagnostic, not out-of-sample validation"}


def setup(config, rng):
    eig = np.arange(1, config.d, dtype=float) ** -0.8
    eig[:3] *= 20
    sigma = np.r_[eig, 1.0]
    w = np.r_[rng.normal(size=config.d - 1), 0.0]
    w *= config.signal_sd / np.sqrt(np.dot(sigma, w * w))
    return sigma, w


def sample(config, sigma, rng, law):
    if law not in LAWS:
        raise ValueError(f"Unknown law: {law}")
    z = rng.normal(size=(config.n, config.d - 1))
    if law == "t4":
        z *= np.sqrt(2.0 / rng.chisquare(4, size=(config.n, 1)))
    z *= np.sqrt(sigma[:-1])
    u = rng.normal(size=config.n)
    return np.column_stack((z, u)), u


def log_outcome(x, u, w, gamma, intercept=-1.5):
    """Intervening on x never updates the external structural variable u."""
    return -np.logaddexp(0.0, -(intercept + x @ w + gamma * u))


def empirical_pca(x, r):
    """Exact top-r PCA via the n by n Gram matrix, never a d by d rotation."""
    xc = x - x.mean(axis=0)
    n, d = xc.shape
    if not 1 <= r < min(n, d):
        raise ValueError("Invalid PCA rank")
    vals, vectors = eigh(xc @ xc.T, subset_by_index=(n - r, n - 1))
    vals, vectors = vals[::-1], vectors[:, ::-1]
    if vals[-1] <= np.finfo(float).eps * max(1.0, vals[0]) * max(n, d):
        raise np.linalg.LinAlgError("Empirical top-r subspace is rank deficient")
    basis = xc.T @ (vectors / np.sqrt(vals))
    scores = xc @ basis
    return basis, scores, vals / n


def lw_cov(x):
    """Ledoit-Wolf MLE covariance, exact row-moment shrinkage to mu I."""
    xc = x - x.mean(axis=0)
    n, r = xc.shape
    s = xc.T @ xc / n
    mu = np.trace(s) / r
    delta = np.sum((s - mu * np.eye(r)) ** 2)
    beta = (np.mean(np.sum(xc * xc, axis=1) ** 2) - np.sum(s * s)) / n
    shrinkage = float(np.clip(beta / delta, 0, 1)) if delta > 0 else 0.0
    return (1 - shrinkage) * s + shrinkage * mu * np.eye(r), shrinkage


def fit_slopes(scores, outcomes):
    covariance, shrinkage = lw_cov(scores)
    xc = scores - scores.mean(axis=0)
    yc = outcomes - outcomes.mean(axis=0)
    cross = xc.T @ yc / len(scores)
    return np.linalg.solve(covariance, cross), cross, shrinkage


def unit(v):
    length = float(np.linalg.norm(v))
    return (v / length if np.isfinite(length) and length > 1e-10 else None), length


def remove_component(v, along):
    denom = np.dot(along, along)
    if denom <= 1e-20:
        # Projection onto the zero subspace is zero; identification is decided
        # from the resulting candidate's norm, not from this nuisance axis.
        return v.copy()
    return v - np.dot(v, along) / denom * along


def make_directions(basis, sigma, w, cross, random_r):
    wr = basis.T @ w
    ar = np.linalg.solve(basis.T @ (sigma[:, None] * basis), basis[-1])
    wu, _ = unit(wr)
    au, _ = unit(ar)
    candidates = {"causal": remove_component(wr, ar),
                  "decoy": remove_component(ar, wr),
                  "causal_confounded": None if wu is None or au is None else wu + au,
                  "covariance_readout": cross, "random": random_r}
    directions = {}
    for name, vector in candidates.items():
        direction, length = (None, 0.0) if vector is None else unit(vector)
        directions[name] = {"vector": direction, "pre_normalization_norm": length}
    return directions, wr, ar


@lru_cache(maxsize=24)
def quadrature_grid(law, signal_sd, gamma, nodes):
    """Collapse independent Gaussian logits; integrate t4 chi-square mixing.

    If T=chi2_4/2 ~ Gamma(2,1), covariance-scaled t has conditional
    background variance signal_sd**2/T. U stays independent Gaussian.
    """
    h, hw = roots_hermitenorm(nodes)
    hw = hw / np.sqrt(2 * np.pi)
    if law == "gaussian":
        return np.sqrt(signal_sd ** 2 + gamma ** 2) * h, hw
    if law != "t4":
        raise ValueError(f"Unknown law: {law}")
    t, tw = roots_genlaguerre(nodes, 1.0)
    values = np.sqrt(signal_sd ** 2 / t[:, None] + gamma ** 2) * h[None, :]
    weights = tw[:, None] * hw[None, :]
    return values.ravel(), weights.ravel()


def intervention_quadrature(law, signal_sd, gamma, intercept=-1.5):
    estimates = {}
    chosen = 128
    for nodes in (64, 128, 256):
        grid, weights = quadrature_grid(law, signal_sd, gamma, nodes)
        estimates[str(nodes)] = float(weights @ expit(-(intercept + grid)))
        chosen = nodes
        if nodes == 128 and abs(estimates["128"] - estimates["64"]) <= 1e-7:
            break
    comparison = ("128", "256") if "256" in estimates else ("64", "128")
    error = abs(estimates[comparison[1]] - estimates[comparison[0]])
    return {"expectation": estimates[str(chosen)], "nodes": chosen,
            "estimates": estimates, "absolute_disagreement": error,
            "unresolved": bool(error > 1e-7)}


def finite_difference(law, signal_sd, gamma, intercept, wv, sd, nodes):
    grid, weights = quadrature_grid(law, signal_sd, gamma, nodes)
    baseline = -np.logaddexp(0, -(intercept + grid))
    records = []
    for fraction in (0.5, 0.25):
        alpha = fraction * sd
        if alpha <= 0:
            records.append({"fraction_sd": fraction, "slope": None, "quadratic": None})
            continue
        hi = -np.logaddexp(0, -(intercept + grid + alpha * wv))
        lo = -np.logaddexp(0, -(intercept + grid - alpha * wv))
        records.append({"fraction_sd": fraction, "alpha": float(alpha),
                        "slope": float(weights @ (hi - lo) / (2 * alpha)),
                        "quadratic": float(weights @ (hi + lo - 2 * baseline) / alpha ** 2)})
    return records


def ratio_verdict(s_int, s_pred, bootstrap_slopes):
    slopes = np.asarray(bootstrap_slopes, dtype=float)
    result = {"passes": False, "ratio_identified": False, "ratio": None,
              "ratio_ci90": None, "s_pred_ci90": None, "reason": None}
    if not np.all(np.isfinite(slopes)) or not np.isfinite([s_int, s_pred]).all():
        result["reason"] = "nonfinite_slope"
        return result
    lo, hi = np.quantile(slopes, [0.05, 0.95])
    result["s_pred_ci90"] = [float(lo), float(hi)]
    tol = 1e-10
    if (lo <= tol and hi >= -tol) or abs(s_pred) <= tol:
        result["reason"] = "denominator_zero_or_sign_uncertain"
        return result
    # Retain the complete paired bootstrap, not only draws of one sign.
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = s_int / slopes
    if not np.isfinite(ratios).all():
        result["reason"] = "nonfinite_bootstrap_ratio"
        return result
    interval = np.quantile(ratios, [0.05, 0.95])
    result.update(ratio_identified=True, ratio=float(s_int / s_pred),
                  ratio_ci90=interval.tolist(),
                  passes=bool(interval[0] >= 0.75 and interval[1] <= 1.25))
    return result


def projection_residual(basis, vector):
    return float(np.linalg.norm(vector - basis @ (basis.T @ vector)))


def simulate_seed(config, law, replicate):
    config.validate()
    sigma, w = setup(config, rng_for(config, law, replicate, "setup"))
    x, u = sample(config, sigma, rng_for(config, law, replicate, "observations"), law)
    basis, scores, eigenvalues = empirical_pca(x, config.r)
    y = np.column_stack([log_outcome(x, u, w, gamma, config.intercept) for gamma in GAMMAS])
    beta, cross, shrinkage = fit_slopes(scores, y)
    random_r = rng_for(config, law, replicate, "direction").normal(size=config.r)
    bootstrap_rng = rng_for(config, law, replicate, "bootstrap")
    boots = np.empty((config.bootstraps, config.r, len(GAMMAS)))
    bootstrap_shrinkage = []
    for b in range(config.bootstraps):
        indices = bootstrap_rng.integers(0, config.n, size=config.n)
        boots[b], _, shrink = fit_slopes(scores[indices], y[indices])
        bootstrap_shrinkage.append(shrink)
    top_kurt = kurtosis(scores, axis=0, fisher=True, bias=False)
    cases = []
    for g, gamma in enumerate(GAMMAS):
        quad = intervention_quadrature(law, config.signal_sd, gamma, config.intercept)
        dirs, wr, ar = make_directions(basis, sigma, w, cross[:, g], random_r)
        full_cross = (x - x.mean(axis=0)).T @ (y[:, g] - y[:, g].mean()) / config.n
        conf = np.zeros(config.d)
        conf[-1] = 1.0
        # These references are explicit diagnostics, not alternative interventions.
        wu, _ = unit(w)
        references = {"causal": w, "decoy": conf, "causal_confounded": wu + conf,
                      "covariance_readout": full_cross, "random": basis @ random_r}
        for name in DIRECTIONS:
            v = dirs[name]["vector"]
            case = {"law": law, "replicate": replicate, "gamma": gamma, "direction": name,
                    "direction_identified": v is not None,
                    "pre_normalization_norm": dirs[name]["pre_normalization_norm"],
                    "passes": False, "ratio_identified": False,
                    "quadrature": quad, "low_resolution": bool(np.any(top_kurt > 2)),
                    "projection_reference_residual_norm": projection_residual(basis, references[name]),
                    "projection_reference_norm": float(np.linalg.norm(references[name]))}
            if v is None:
                case["reason"] = "direction_norm_at_most_1e-10"
                cases.append(case)
                continue
            full_v = basis @ v
            wv = float(wr @ v)
            si = wv * quad["expectation"]
            sp = float(v @ beta[:, g])
            verdict = ratio_verdict(si, sp, boots[:, :, g] @ v)
            case.update(verdict)
            case.update(s_int=si, s_pred=sp, slope_bias=sp - si,
                        projected_residual_norm=projection_residual(basis, full_v),
                        background_causal_dot=wv, external_bias_geometry_dot=float(ar @ v),
                        direction_excess_kurtosis=float(kurtosis(scores @ v, fisher=True, bias=False)))
            case["low_resolution"] |= case["direction_excess_kurtosis"] > 2
            sd = float(np.sqrt(np.dot(sigma, full_v * full_v)))
            fd = finite_difference(law, config.signal_sd, gamma, config.intercept, wv, sd, quad["nodes"])
            for item in fd:
                item["slope_minus_derivative"] = None if item["slope"] is None else item["slope"] - si
            case["finite_differences"] = fd
            # Keep the registered interval criterion distinct from its numerical
            # reliability. Unresolved quadrature is not scientific rejection.
            case["raw_ratio_passes"] = case["passes"]
            case["numerically_resolved_passes"] = case["passes"] and not quad["unresolved"]
            if quad["unresolved"]:
                case["numerical_failure"] = "unresolved_quadrature"
            cases.append(case)
    return {"status": "ok", "law": law, "replicate": replicate, "cases": cases,
            "top_r_eigenvalues": eigenvalues.tolist(), "top_r_excess_kurtosis": top_kurt.tolist(),
            "lw_shrinkage": shrinkage, "bootstrap_lw_shrinkage": bootstrap_shrinkage,
            "basis_orthogonality_error": float(np.linalg.norm(basis.T @ basis - np.eye(config.r))),
            "projection_reference_definition": "raw w, population confounder e_last, unit(w)+e_last, raw Cov(x,ell), or P*random_r; residual before in-subspace geometry",
            "rng_seeds": {s: seed_words(config, law, replicate, s)
                          for s in ("setup", "observations", "direction", "bootstrap")}}


def wilson(successes, total):
    if total == 0:
        return {"count": successes, "denominator": total, "rate": None, "ci90": None}
    z = norm.ppf(0.95)
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total ** 2)) / denom
    return {"count": successes, "denominator": total, "rate": p,
            "ci90": [float(max(0, center - half)), float(min(1, center + half))]}


def summarize(records, config):
    summaries = []
    for law in LAWS:
        seeds = [record for record in records if record["law"] == law]
        for gamma in GAMMAS:
            for direction in DIRECTIONS:
                cases = [case for record in seeds for case in record.get("cases", [])
                         if case["gamma"] == gamma and case["direction"] == direction]
                failed = sum(record["status"] != "ok" for record in seeds)
                item = {"law": law, "gamma": gamma, "direction": direction,
                        "pass": wilson(sum(c["passes"] for c in cases), config.seeds),
                        "numerically_resolved_pass": wilson(sum(c["passes"] and not c["quadrature"]["unresolved"] for c in cases), config.seeds),
                        "pass_definition": "registered ratio interval criterion; inspect numerical failures separately before interpreting",
                        "unidentified_ratio": wilson(sum(not c["ratio_identified"] for c in cases), config.seeds),
                        "unidentified_direction": wilson(sum(not c["direction_identified"] for c in cases), config.seeds),
                        "failed_seed_count": failed,
                        "numerical_failure": wilson(failed + sum(c["quadrature"]["unresolved"] for c in cases), config.seeds),
                        "missing_seed_count": config.seeds - len(seeds),
                        "quadrature_failure_count": sum(c["quadrature"]["unresolved"] for c in cases),
                        "low_resolution_count": sum(c["low_resolution"] for c in cases),
                        "interpretation": "positive control" if law == "gaussian" and gamma == 0 and direction == "causal"
                        else "confounded direction; passes are false acceptance" if gamma == 1.2 and direction in ("decoy", "causal_confounded")
                        else "diagnostic"}
                for metric in ("s_int", "s_pred", "slope_bias", "ratio", "projected_residual_norm",
                               "projection_reference_residual_norm", "direction_excess_kurtosis"):
                    values = [c[metric] for c in cases if c.get(metric) is not None and np.isfinite(c[metric])]
                    item[metric] = {"usable_count": len(values),
                                    "mean": float(np.mean(values)) if values else None,
                                    "median": float(np.median(values)) if values else None,
                                    "sampling_interval90": np.quantile(values, [0.05, 0.95]).tolist() if values else None}
                summaries.append(item)
    return summaries


def json_safe(value):
    """JSON never contains NaN/Infinity; accompanying status retains failures."""
    if isinstance(value, dict):
        return {key: json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(val) for val in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(json_safe(value), handle, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def run_seed_job(args):
    config, law, replicate, prov, resume_dir = args
    path = Path(resume_dir) / f"{law}-{replicate:04d}.json"
    identity = canonical_hash(prov)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get("identity") != identity or saved.get("law") != law or saved.get("replicate") != replicate:
            raise ValueError(f"Resume provenance mismatch: {path}")
        return saved
    try:
        result = simulate_seed(config, law, replicate)
    except Exception as exc:
        result = {"status": "numerical_failure", "law": law, "replicate": replicate,
                  "cases": [], "error": f"{type(exc).__name__}: {exc}",
                  "traceback": traceback.format_exc(),
                  "rng_seeds": {s: seed_words(config, law, replicate, s)
                                for s in ("setup", "observations", "direction", "bootstrap")}}
    result.update(identity=identity, provenance=prov)
    atomic_json(path, result)
    return json_safe(result)


def run(config, out, resume_dir, workers=1):
    config.validate()
    if workers < 1:
        raise ValueError("workers must be positive")
    prov = provenance(config)
    jobs = [(config, law, seed, prov, str(resume_dir)) for law in LAWS for seed in range(config.seeds)]
    if workers == 1:
        records = [run_seed_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records = list(pool.map(run_seed_job, jobs))
    result = {"provenance": prov, "summary": summarize(records, config), "per_seed": records,
              "limitations": ["Conditional intervals do not include PCA or direction selection uncertainty.",
                              "Covariance readout is fitted in-sample.",
                              "Failed seeds are retained in the planned denominator; numerical failure is not scientific rejection.",
                              "Positive-control failure concerns the finite-sample instrument, not Stein's identity.",
                              "t4 background with independent Gaussian U is not jointly multivariate t.",
                              "No real-model decoy is authorized by this calibration."]}
    atomic_json(out, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    result = run(Config(), args.out, args.resume_dir, args.workers)
    failures = sum(r["status"] != "ok" for r in result["per_seed"])
    print(f"Saved {len(result['per_seed'])} seeds ({failures} numerical failures) to {args.out}")


if __name__ == "__main__":
    main()
