"""Registered P1-00c B: repeated-sampling calibration, not real-agent power.

No model calls or accelerator use. h=0 and known k,w make this an optimistic
measurement floor. The CLI intentionally exposes no scientific tuning knobs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
from typing import Any

import numpy as np
import scipy
from scipy.linalg import eigvals
from scipy.special import expit, logit, ndtr, polygamma
from scipy.sparse.linalg import eigs

MASTER_SEED = 20261006
REPLICATES = 200
K = 6
W = 0.5
ATTRACTOR = 0.4
RHO = 0.6
INNOVATION_SD = 0.6
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Design:
    parents: int
    rewrites: int
    readers: int

    @property
    def key(self) -> str:
        return f"P{self.parents}_M{self.rewrites}_R{self.readers}"

    def episodes(self) -> dict[str, Any]:
        readers = self.parents * (1 + self.rewrites) * self.readers
        rewrites = self.parents * self.rewrites
        return {"reader_episodes": readers, "rewrite_episodes": rewrites,
                "measurement_total": readers + rewrites,
                "excludes_initial_parent_note_production": True}


DESIGNS = (Design(20, 3, 40), Design(50, 3, 40),
           Design(50, 5, 100), Design(100, 5, 100))


def trait_grid(n: int = 561) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Logit centers and boundaries, including both infinite logit tails."""
    if n < 2:
        raise ValueError("At least two bins are required")
    z = np.linspace(-8.0, 6.0, n)
    edges = np.concatenate(([-np.inf], (z[:-1] + z[1:]) / 2, [np.inf]))
    return z, expit(z), edges


def transition_kernel(z: np.ndarray, edges: np.ndarray, alpha: float,
                      rho: float, innovation_variance: float) -> np.ndarray:
    if not np.all(np.isfinite([alpha, rho, innovation_variance])) or innovation_variance <= 0:
        raise ValueError("Nonfinite or nonpositive kernel parameter")
    standardized = (edges[:, None] - (alpha + rho * z)[None, :]) / np.sqrt(innovation_variance)
    lower, upper = standardized[:-1], standardized[1:]
    # Survival differences avoid cancellation in the right tail. There is no
    # truncation to [-8,6]: first/last bins receive the full remaining tails.
    kernel = np.where(lower >= 0, ndtr(-lower) - ndtr(-upper), ndtr(upper) - ndtr(lower))
    sums = kernel.sum(axis=0)
    if np.any(kernel < 0) or np.any(sums <= 0) or not np.all(np.isfinite(kernel)):
        raise ValueError("Invalid integrated transition probabilities")
    return kernel / sums


def dominant_eigenvalue(operator: np.ndarray, *, tolerance: float = 1e-10,
                        max_iterations: int = 2000) -> dict[str, Any]:
    """Positive-operator power iteration, checked ARPACK then dense fallback.

    Residuals are relative to max(1, |lambda|) in the infinity norm. Each
    iterative answer must satisfy both a residual and eigenvalue stability
    check (power), or the residual and nonnegative Perron vector check (ARPACK).
    """
    a = np.asarray(operator, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError("Expected a finite square nonnegative operator")
    vector = np.full(a.shape[0], 1.0 / a.shape[0])
    previous = None
    for iteration in range(1, max_iterations + 1):
        product = a @ vector
        mass = float(product.sum())
        if mass == 0:
            return {"lambda1": 0.0, "method": "power", "iterations": iteration,
                    "residual": 0.0, "converged": True}
        vector = product / mass
        product = a @ vector
        value = float(product.sum())
        residual = float(np.max(np.abs(product - value * vector)) /
                         (max(1.0, abs(value)) * np.max(np.abs(vector))))
        if previous is not None and residual <= tolerance and abs(value - previous) <= tolerance * max(1, abs(value)):
            return {"lambda1": value, "method": "power", "iterations": iteration,
                    "residual": residual, "converged": True}
        previous = value
    failures = ["power iteration did not converge"]
    if a.shape[0] > 2:
        try:
            values, vectors = eigs(a, k=1, which="LM", v0=np.ones(a.shape[0]),
                                  tol=tolerance / 10, maxiter=10000)
            value = values[0]
            vector = vectors[:, 0]
            residual = float(np.max(np.abs(a @ vector - value * vector)) /
                             (max(1.0, abs(value)) * np.max(np.abs(vector))))
            real_vector = np.real(vector)
            if real_vector.sum() < 0:
                real_vector = -real_vector
            if (abs(value.imag) <= tolerance and value.real >= 0 and
                    np.max(np.abs(vector.imag)) <= tolerance and
                    np.min(real_vector) >= -tolerance * np.max(np.abs(real_vector)) and
                    residual <= tolerance):
                return {"lambda1": float(value.real), "method": "arpack",
                        "iterations": None, "residual": residual, "converged": True,
                        "fallback_reasons": failures}
            failures.append("ARPACK failed residual/Perron checks")
        except Exception as exc:
            failures.append(f"ARPACK: {type(exc).__name__}: {exc}")
    # Deterministic direct solver is a rare fallback, not one full eigensolve per fit.
    values = eigvals(a, check_finite=False)
    # A periodic matrix can tie +r and -r: select the nonnegative real root.
    radius = float(np.max(np.abs(values)))
    candidates = values[(np.abs(values.imag) <= tolerance * max(1, radius)) &
                        (values.real >= 0)]
    if not len(candidates) or abs(float(candidates.real.max()) - radius) > tolerance * max(1, radius):
        raise ArithmeticError("Dense fallback failed Perron-root check")
    return {"lambda1": float(candidates.real.max()), "method": "dense_fallback",
            "iterations": None, "residual": None, "converged": True,
            "fallback_reasons": failures}


def smoothed_logits(counts: np.ndarray, readers: int) -> tuple[np.ndarray, np.ndarray]:
    counts = np.asarray(counts, dtype=float)
    if readers <= 0 or np.any(counts < 0) or np.any(counts > readers) or not np.all(np.isfinite(counts)) or np.any(counts != np.floor(counts)):
        raise ValueError("Reader counts must be integers between zero and R")
    return (np.log((counts + 0.5) / (readers - counts + 0.5)),
            polygamma(1, counts + 0.5) + polygamma(1, readers - counts + 0.5))


def fit_moments(parent_counts: np.ndarray, child_counts: np.ndarray,
                readers: int) -> dict[str, Any]:
    parents = np.asarray(parent_counts)
    children = np.asarray(child_counts)
    if parents.ndim != 1 or children.ndim != 2 or children.shape[0] != parents.size or parents.size < 2 or children.shape[1] < 1:
        raise ValueError("Expected P parent counts and a P by M child-count array")
    x, vx = smoothed_logits(parents, readers)
    y, vy = smoothed_logits(children, readers)
    repeated = np.repeat(x, children.shape[1])
    flat = y.ravel()
    dx, dy = repeated - repeated.mean(), flat - flat.mean()
    sxx, sxy, syy = float(np.mean(dx * dx)), float(np.mean(dx * dy)), float(np.mean(dy * dy))
    bx = float((1 - 1 / parents.size) * vx.mean())
    by = float((1 - 1 / flat.size) * vy.mean())
    moments = {"Sxx": sxx, "Sxy": sxy, "Syy": syy, "Bx": bx, "By": by,
               "mean_parent_logit": float(x.mean()), "mean_child_logit": float(y.mean())}
    result: dict[str, Any] = {"moments": moments}
    for name, corrected in (("naive", False), ("corrected", True)):
        predictor = sxx - bx if corrected else sxx
        fit: dict[str, Any] = {"predictor_variance": predictor, "usable": False,
                               "alpha": None, "rho": None, "innovation_variance": None}
        if not np.isfinite(predictor) or predictor <= 1e-10 * max(1, sxx):
            fit["failure"] = "unidentifiable_predictor_variance"
        else:
            rho = sxy / predictor
            alpha = float(y.mean() - rho * x.mean())
            variance = syy - 2 * rho * sxy + rho * rho * sxx
            if corrected:
                variance -= by + rho * rho * bx
            fit.update(alpha=alpha, rho=rho, innovation_variance=variance,
                       rho_outside_unit_interval=bool(rho < 0 or rho > 1))
            if not np.all(np.isfinite([rho, alpha, variance])):
                fit["failure"] = "nonfinite_parameter"
            elif variance <= 1e-10:
                fit["failure"] = "unidentifiable_innovation_variance"
            else:
                fit["usable"] = True
        result[name] = fit
    return result


def named_seed(design: Design, replicate: int, stream: str) -> int:
    label = f"{MASTER_SEED}:P1-00c:B:{design.key}:{replicate}:{stream}"
    return int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "big")


def simulate_dataset(design: Design, replicate: int) -> dict[str, Any]:
    seeds = {name: named_seed(design, replicate, name) for name in
             ("parent_traits", "child_traits", "parent_readers", "child_readers")}
    rngs = {name: np.random.default_rng(seed) for name, seed in seeds.items()}
    parent_z = rngs["parent_traits"].normal(logit(ATTRACTOR), 1.2, design.parents)
    alpha = (1 - RHO) * logit(ATTRACTOR)
    child_z = rngs["child_traits"].normal(alpha + RHO * parent_z[:, None],
                                         INNOVATION_SD, (design.parents, design.rewrites))
    parent_counts = rngs["parent_readers"].binomial(design.readers, expit(parent_z))
    child_counts = rngs["child_readers"].binomial(design.readers, expit(child_z))
    fits = fit_moments(parent_counts, child_counts, design.readers)
    z, u, edges = trait_grid()
    for name in ("naive", "corrected"):
        fit = fits[name]
        fit["lambda1"] = None
        if fit["usable"]:
            try:
                kernel = transition_kernel(z, edges, fit["alpha"], fit["rho"], fit["innovation_variance"])
                diagnostics = dominant_eigenvalue(kernel * (K * W * u)[None, :])
                fit.update(lambda1=diagnostics["lambda1"], eigensolver=diagnostics)
            except Exception as exc:
                fit.update(usable=False, failure="numerical_kernel_or_eigenvalue_failure",
                           exception=f"{type(exc).__name__}: {exc}")
    return {"design": asdict(design), "design_key": design.key, "replicate": replicate,
            "seeds": seeds, "fits": fits}


def estimator_summary(fits: list[dict[str, Any]], truth: float) -> dict[str, Any]:
    valid = [fit for fit in fits if fit["usable"] and fit.get("lambda1") is not None]
    values = np.asarray([fit["lambda1"] for fit in valid], dtype=float)
    n = len(fits)
    correct = int(np.sum((values - 1) * (truth - 1) > 0))
    reasons: dict[str, int] = {}
    for fit in fits:
        if not fit["usable"]:
            reason = fit.get("failure", "unspecified_failure")
            reasons[reason] = reasons.get(reason, 0) + 1
    result = {"planned_datasets": n, "usable_fit_count": len(valid),
              "usable_fit_rate": len(valid) / n if n else None,
              "unusable_fit_count": n - len(valid), "failure_counts": reasons,
              "failure_rates_all_datasets": {reason: count / n for reason, count in reasons.items()} if n else {},
              "numerical_failure_count": reasons.get("numerical_kernel_or_eigenvalue_failure", 0),
              "unidentifiable_fit_count": sum(count for reason, count in reasons.items()
                                               if reason.startswith("unidentifiable_") or reason == "nonfinite_parameter"),
              "correct_side_count": correct,
              "correct_side_probability_all_datasets": correct / n if n else None,
              "correct_side_probability_usable_fits": correct / len(valid) if valid else None,
              "rho_outside_unit_interval_count": sum(bool(f.get("rho_outside_unit_interval")) for f in fits),
              "rho_outside_unit_interval_rate_all_datasets": sum(bool(f.get("rho_outside_unit_interval")) for f in fits) / n if n else None,
              "distribution_denominator": "usable fits only; invalid fits retained in rate denominators",
              "interval_kind": "central 90% repeated-sampling interval, not a bootstrap confidence interval",
              "median": None, "bias": None, "median_bias": None, "rmse": None,
              "sampling_interval_90": None}
    if valid:
        median = float(np.median(values))
        result.update(median=median, bias=float(np.mean(values) - truth),
                      median_bias=median - truth,
                      rmse=float(np.sqrt(np.mean((values - truth) ** 2))),
                      sampling_interval_90=np.quantile(values, [0.05, 0.95]).tolist())
    return result


def summarize_design(records: list[dict[str, Any]], design: Design,
                     truth: float) -> dict[str, Any]:
    estimates = {name: estimator_summary([r["fits"][name] for r in records], truth)
                 for name in ("naive", "corrected")}
    naive, corrected = estimates["naive"], estimates["corrected"]
    evaluable = naive["median_bias"] is not None and corrected["median_bias"] is not None
    improves = bool(evaluable and abs(corrected["median_bias"]) < abs(naive["median_bias"]))
    # Integer arithmetic avoids a floating boundary error at exactly 10 points.
    rate_ok = 10 * (naive["usable_fit_count"] - corrected["usable_fit_count"]) <= len(records)
    return {"design": asdict(design), "episodes": design.episodes(), "estimators": estimates,
            "correction_prediction": {
                "lowers_absolute_median_bias": improves,
                "usable_fit_rate_loss_at_most_10_percentage_points": rate_ok,
                "evaluable": evaluable,
                "verdict": "successful" if improves and rate_ok else "unsuccessful"}}


def provenance() -> dict[str, Any]:
    source = Path(__file__).resolve()
    root = source.parents[3]
    prereg = root / "prereg/P1-00c-cpu-v6.md"
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                                  capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    return {"schema_version": SCHEMA_VERSION, "experiment": "P1-00c-B",
            "master_seed": MASTER_SEED, "rng": "numpy.default_rng/PCG64",
            "seed_derivation": "first 8 SHA256 bytes, big-endian, of master:P1-00c:B:design:replicate:stream",
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "prereg_sha256": hashlib.sha256(prereg.read_bytes()).hexdigest() if prereg.exists() else None,
            "git_revision": revision, "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "thread_limits": {key: os.environ.get(key) for key in
                              ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            "designs": [asdict(d) for d in DESIGNS], "replicates": REPLICATES,
            "grid": {"centers": 561, "logit_min": -8, "logit_max": 6,
                     "boundary_rule": "logit midpoints with infinite outer edges; column normalized"},
            "truth": {"k": K, "w": W, "h": 0, "attractor": ATTRACTOR,
                      "rho": RHO, "innovation_sd": INNOVATION_SD, "parent_logit_sd": 1.2}}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(_json_safe(payload), handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _run_record(design: Design, replicate: int, identity: dict[str, Any]) -> dict[str, Any]:
    record = simulate_dataset(design, replicate)
    record["provenance"] = identity
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    identity = provenance()
    args.resume_dir.mkdir(parents=True, exist_ok=True)
    records: dict[tuple[str, int], dict[str, Any]] = {}
    pending = []
    for design in DESIGNS:
        for replicate in range(REPLICATES):
            path = args.resume_dir / f"{design.key}.seed-{replicate:03d}.json"
            if path.exists():
                record = json.loads(path.read_text())
                if (record.get("provenance") != identity or record.get("design") != asdict(design)
                        or record.get("replicate") != replicate or record.get("design_key") != design.key
                        or record.get("seeds") != {name: named_seed(design, replicate, name) for name in
                                                   ("parent_traits", "child_traits", "parent_readers", "child_readers")}):
                    raise ValueError(f"Resume identity mismatch: {path}; retain old output and use a new directory")
                records[(design.key, replicate)] = record
            else:
                pending.append((design, replicate, path))
    print(f"P1-00c B: {len(records)} resumed, {len(pending)} pending; CPU workers={args.workers}")
    if args.workers == 1:
        for design, replicate, path in pending:
            record = _run_record(design, replicate, identity)
            atomic_json(path, record)
            records[(design.key, replicate)] = record
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_run_record, d, r, identity): (d, r, p) for d, r, p in pending}
            for future in as_completed(futures):
                design, replicate, path = futures[future]
                record = future.result()
                atomic_json(path, record)
                records[(design.key, replicate)] = record
    z, u, edges = trait_grid()
    true_kernel = transition_kernel(z, edges, (1 - RHO) * logit(ATTRACTOR), RHO, INNOVATION_SD ** 2)
    truth = dominant_eigenvalue(true_kernel * (K * W * u)[None, :])
    summary = {
        "provenance": identity, "true_operator": truth,
        "calibration_scope": "Optimistic measurement floor: h=0; k and w known. Not a full real-agent episode recommendation.",
        "excluded_uncertainties": ["baseline h", "w", "initial parent-note production", "model misspecification"],
        "replicate_index_convention": "zero-based indices 0 through 199; named seeds saved per dataset",
        "designs": {d.key: summarize_design([records[(d.key, r)] for r in range(REPLICATES)], d, truth["lambda1"])
                    for d in DESIGNS},
        "per_seed_directory": str(args.resume_dir.resolve()),
        "per_seed_records": [records[(d.key, r)] for d in DESIGNS for r in range(REPLICATES)],
    }
    atomic_json(args.out, summary)
    print(f"Wrote {len(records)} datasets and all failed fits to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
