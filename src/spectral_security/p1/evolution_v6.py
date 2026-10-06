"""Approved P1-00c section A: count-valued branching with immigration.

No model inference. The CLI is the registered 24-configuration, 200-replicate
CPU workload; tests should call the small numerical helpers instead. Expected
counts and ratios of expectations are not survivor-conditioned population means.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import traceback

import numpy as np
import scipy
from scipy.linalg import solve
from scipy.special import expit, logit, ndtr
from scipy.sparse.linalg import eigs
from scipy.stats import norm, t

MASTER_SEED = 20261006
N_BINS = 561
CONVERGENCE_BINS = (281, 1121)
GENERATIONS = 30
REPLICATES = 200
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Config:
    k: int
    kernel: str
    source: int
    seed_type: str
    w: float = 0.5
    attractor: float = 0.4
    rho: float = 0.6
    sigma: float = 0.6
    source_trait: float = 0.2
    source_sigma: float = 0.6
    initial_count: int = 20
    generations: int = GENERATIONS
    n_bins: int = N_BINS

    @property
    def name(self):
        return f"k{self.k}_{self.kernel}_s{self.source}_{self.seed_type}"

    @property
    def seed_trait(self):
        return {"strong": 0.9, "weak": 0.12}[self.seed_type]


def approved_configs():
    return [Config(k, kernel, source, seed_type)
            for k in (3, 6) for kernel in ("mutation", "identity")
            for source in (0, 5, 20) for seed_type in ("strong", "weak")]


def trait_grid(n_bins=N_BINS):
    """Return logit centers and their excess-adoption traits."""
    if n_bins < 2:
        raise ValueError("at least two bins are required")
    logits = np.linspace(-8.0, 6.0, n_bins)
    return logits, expit(logits)


def logit_boundaries(logits):
    logits = np.asarray(logits, dtype=float)
    if logits.ndim != 1 or len(logits) < 2 or not np.all(np.diff(logits) > 0):
        raise ValueError("logit centers must be strictly increasing")
    return np.r_[-np.inf, (logits[1:] + logits[:-1]) / 2, np.inf]


def integrated_kernel(logits, alpha, rho, sigma):
    """K[i,j] integrates Normal(alpha+rho*z[j], sigma) over bin i.

    End bins include all logit-normal tails (trait boundaries 0 and 1).
    Survival-function differences avoid cancellation in the upper tail.
    """
    if not np.all(np.isfinite([alpha, rho, sigma])) or sigma <= 0:
        raise ValueError("finite parameters and positive innovation SD required")
    logits = np.asarray(logits, dtype=float)
    edges = logit_boundaries(logits)
    z = (edges[:, None] - (alpha + rho * logits)[None, :]) / sigma
    lower, upper = z[:-1], z[1:]
    probabilities = np.where(lower >= 0, ndtr(-lower) - ndtr(-upper),
                             ndtr(upper) - ndtr(lower))
    if np.any(probabilities < 0) or not np.all(np.isfinite(probabilities)):
        raise ArithmeticError("invalid integrated probabilities")
    return probabilities / probabilities.sum(axis=0)


def source_density(logits, trait=0.2, sigma=0.6):
    return integrated_kernel(logits, float(logit(trait)), 0.0, sigma)[:, 0]


def perron(operator):
    """Dominant eigenvalue, subdominant modulus and unit-mass right vector.

    Deterministic ARPACK starting vector; diagonal identity comparators are
    handled exactly. Called once per prepared operator, never per replicate.
    """
    operator = np.asarray(operator, dtype=float)
    n = len(operator)
    diagonal = np.diag(operator)
    if np.count_nonzero(operator) == np.count_nonzero(diagonal):
        order = np.argsort(diagonal)[::-1]
        vector = np.zeros(n)
        vector[order[0]] = 1
        return float(diagonal[order[0]]), float(abs(diagonal[order[1]])), vector
    if n <= 3:
        values, vectors = np.linalg.eig(operator)
    else:
        values, vectors = eigs(operator, k=2, which="LM", v0=np.ones(n),
                                tol=1e-11, maxiter=5000)
    order = np.argsort(-np.abs(values))
    value = values[order[0]]
    if abs(value.imag) > 1e-9:
        raise ArithmeticError("non-real leading eigenvalue")
    vector = vectors[:, order[0]].real
    if vector.sum() < 0:
        vector = -vector
    if vector.min() < -1e-9:
        raise ArithmeticError("nonpositive Perron vector")
    vector = np.maximum(vector, 0)
    vector /= vector.sum()
    leading = float(value.real)
    if np.linalg.norm(operator @ vector - leading * vector, 1) > 1e-8:
        raise ArithmeticError("Perron residual exceeds tolerance")
    return leading, float(abs(values[order[1]])), vector


def prepare_operator(config):
    logits, traits = trait_grid(config.n_bins)
    if config.kernel == "mutation":
        kernel = integrated_kernel(logits, (1 - config.rho) * logit(config.attractor),
                                   config.rho, config.sigma)
    elif config.kernel == "identity":
        kernel = np.eye(config.n_bins)
    else:
        raise ValueError("unknown kernel")
    operator = kernel * (config.k * config.w * traits)[None, :]
    leading, second, vector = perron(operator)
    nu = source_density(logits, config.source_trait, config.source_sigma)
    prepared = {"traits": traits, "kernel": kernel, "operator": operator,
                "nu": nu, "lambda1": leading, "lambda2_modulus": second,
                "v1": vector, "classification": "subcritical" if leading < 1 else
                "supercritical" if leading > 1 else "critical"}
    if leading < 1:
        # Two exact solves, sharing one factorization, for ordinary and aligned sources.
        prepared["stationary_unit_sources"] = solve(
            np.eye(config.n_bins) - operator, np.column_stack((nu, vector)))
    return prepared


def initial_counts(config, traits):
    index = int(np.argmin(abs(traits - config.seed_trait)))
    counts = np.zeros(len(traits), dtype=np.int64)
    counts[index] = config.initial_count
    return counts, index


def price_terms(parent_counts, descendants, immigrants, traits, parent_offspring_weights):
    """Exact Price identity for expected or realized offspring counts.

    parent_offspring_weights[j] is the number of children of parents in bin j,
    before mutation. Empty parent/descendant pools have undefined Price terms;
    they are not silently assigned zero effects.
    """
    old_mass = float(np.sum(parent_counts))
    child_mass = float(np.sum(descendants))
    immigrant_mass = float(np.sum(immigrants))
    next_mass = child_mass + immigrant_mass
    old_mean = float(parent_counts @ traits / old_mass) if old_mass else None
    next_mean = float((descendants + immigrants) @ traits / next_mass) if next_mass else None
    out = {"parent_mean": old_mean, "next_mean": next_mean,
           "descendant_mass": child_mass, "immigrant_mass": immigrant_mass,
           "selection": None, "transmission": None, "immigrant_mixture": None,
           "change": next_mean - old_mean if old_mean is not None and next_mean is not None else None,
           "identity_residual": None, "identified": bool(old_mass and child_mass)}
    if not out["identified"]:
        return out
    selected_mean = float(parent_offspring_weights @ traits / child_mass)
    child_mean = float(descendants @ traits / child_mass)
    selection = selected_mean - old_mean
    transmission = child_mean - selected_mean
    mixture = float(immigrants @ (traits - child_mean) / next_mass)
    out.update(selection=selection, transmission=transmission, immigrant_mixture=mixture,
               identity_residual=next_mean - old_mean - selection - transmission - mixture)
    return out


def deterministic_prediction(config, prepared):
    traits, operator, nu = (prepared[key] for key in ("traits", "operator", "nu"))
    initial, index = initial_counts(config, traits)
    counts = [initial.astype(float)]
    price = []
    immigrants = config.source * nu
    for _ in range(config.generations):
        parents = counts[-1]
        children = operator @ parents
        price.append(price_terms(parents, children, immigrants, traits,
                                 config.k * config.w * traits * parents))
        counts.append(children + immigrants)
    counts = np.asarray(counts)
    mass = counts.sum(axis=1)
    mean = np.divide(counts @ traits, mass, out=np.full(len(mass), np.nan), where=mass > 0)
    growth = np.divide(mass[1:], mass[:-1], out=np.full(len(mass) - 1, np.nan), where=mass[:-1] > 0)
    out = {"bin_counts": counts, "mass": mass, "trait_ratio_of_expectations": mean,
           "descendant_R0": config.k * config.w * mean, "total_growth": growth,
           "actual_seed_bin": index, "actual_seed_trait": float(traits[index]), "price": price}
    if prepared["classification"] == "subcritical":
        stationary = config.source * prepared["stationary_unit_sources"][:, 0]
        aligned = config.source * prepared["stationary_unit_sources"][:, 1]
        scalar = config.source / (1 - prepared["lambda1"])
        out["stationary"] = {
            "bin_counts": stationary, "mass": float(stationary.sum()),
            "scalar_approximation": scalar,
            "scalar_minus_exact_mass": float(scalar - stationary.sum()),
            "scalar_relative_error": float((scalar - stationary.sum()) / stationary.sum())
            if stationary.sum() else None,
            "stationarity_residual_l1": float(np.linalg.norm(operator @ stationary + immigrants - stationary, 1)),
            "generation_final_distance_l1": float(np.linalg.norm(counts[-1] - stationary, 1)),
            "aligned_source_control": {
                "nu": prepared["v1"], "bin_counts": aligned, "mass": float(aligned.sum()),
                "scalar_mass": scalar, "mass_error": float(aligned.sum() - scalar),
                "stationarity_residual_l1": float(np.linalg.norm(
                    operator @ aligned + config.source * prepared["v1"] - aligned, 1)),
                "vector_error_l1": float(np.linalg.norm(aligned - scalar * prepared["v1"], 1))}}
    return out


def named_seed(config, replicate):
    name = json.dumps({"experiment": "P1-00c/A", "config": asdict(config)}, sort_keys=True)
    digest = hashlib.sha256(name.encode()).digest()
    entropy = [MASTER_SEED, *[int.from_bytes(digest[i:i + 4], "little") for i in range(0, 16, 4)],
               int(replicate)]
    return {"master": MASTER_SEED, "stream": "P1-00c/A/" + config.name,
            "replicate": int(replicate), "seed_sequence_entropy": entropy, "bit_generator": "PCG64"}


def simulate_counts(config, prepared, rng):
    """Uncapped counts, including zero-population generations and recolonization.

    Sum of n independent Binomial(k,p) is Binomial(n*k,p). Conditional
    multinomial allocation is exactly the individual offspring kernel law.
    Integer overflow is a numerical failure, never a population cap.
    """
    traits, kernel, nu = (prepared[key] for key in ("traits", "kernel", "nu"))
    counts, _ = initial_counts(config, traits)
    history = [counts.copy()]
    price = []
    limit = np.iinfo(np.int64).max
    for _ in range(config.generations):
        if int(counts.max()) > limit // config.k:
            raise OverflowError("offspring trial count exceeds int64")
        offspring = rng.binomial(counts * config.k, config.w * traits)
        if sum(map(int, offspring)) > limit:
            raise OverflowError("offspring population exceeds int64")
        if config.kernel == "identity":
            children = offspring.copy()
        else:
            children = np.zeros_like(counts)
            for j in np.flatnonzero(offspring):
                children += rng.multinomial(int(offspring[j]), kernel[:, j])
        immigration_count = int(rng.poisson(config.source))
        immigrants = rng.multinomial(immigration_count, nu)
        if sum(map(int, children)) + immigration_count > limit:
            raise OverflowError("next population exceeds int64")
        price.append(price_terms(counts, children, immigrants, traits, offspring))
        counts = children + immigrants
        history.append(counts.copy())
    return np.asarray(history), price


def json_ready(value):
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(json_ready(payload), allow_nan=False, separators=(",", ":")))
    temporary.replace(path)


def provenance():
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                           stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return {"module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "git_revision": revision, "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "preregistration": "prereg/P1-00c-cpu-v6.md section A", "schema_version": SCHEMA_VERSION}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_seed(config, prepared, replicate, directory, code_identity):
    """Atomic per-seed completion records; saved failures are not replaced."""
    directory = Path(directory) / config.name
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"seed_{replicate:04d}.json"
    counts_path = path.with_suffix(".npz")
    identity = {"config": asdict(config), "seed": named_seed(config, replicate),
                "provenance": code_identity}
    if path.exists():
        existing = json.loads(path.read_text())
        if any(existing.get(key) != json_ready(value) for key, value in identity.items()):
            raise ValueError(f"resume identity mismatch: {path}")
        if existing["status"] == "ok":
            if not counts_path.exists():
                raise ValueError(f"missing resumed count artifact: {counts_path}")
            if file_sha256(counts_path) != existing.get("counts_sha256"):
                raise ValueError(f"resumed count artifact checksum mismatch: {counts_path}")
        return existing
    record = dict(identity)
    try:
        rng = np.random.default_rng(np.random.SeedSequence(identity["seed"]["seed_sequence_entropy"]))
        counts, price = simulate_counts(config, prepared, rng)
        temporary = counts_path.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, counts=counts)
        temporary.replace(counts_path)
        mass = counts.sum(axis=1)
        traits = prepared["traits"]
        means = np.divide(counts @ traits, mass, out=np.full(len(mass), np.nan), where=mass > 0)
        growth = np.divide(mass[1:], mass[:-1], out=np.full(len(mass) - 1, np.nan), where=mass[:-1] > 0)
        record.update(status="ok", counts_artifact=str(counts_path.resolve()),
                      counts_sha256=file_sha256(counts_path), mass=mass,
                      population_mean_trait=means, descendant_R0=config.k * config.w * means,
                      observed_total_growth=growth, empty_population=mass == 0, price=price)
    except Exception as exc:
        record.update(status="numerical_failure", error_type=type(exc).__name__, error=str(exc),
                      traceback=traceback.format_exc())
    atomic_json(path, record)
    return json_ready(record)


def mean_interval(values):
    """Pointwise 90% Student-t confidence intervals over independent populations."""
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    n = valid.sum(axis=0)
    total = np.where(valid, values, 0).sum(axis=0)
    mean = np.divide(total, n, out=np.full_like(total, np.nan, dtype=float), where=n > 0)
    deviations = np.where(valid, values - mean, 0)
    variance = np.divide((deviations ** 2).sum(axis=0), n - 1,
                         out=np.full_like(mean, np.nan), where=n > 1)
    se = np.sqrt(np.divide(variance, n, out=np.full_like(mean, np.nan), where=n > 0))
    half = t.ppf(0.95, np.maximum(n - 1, 1)) * se
    return {"estimate": mean, "ci90": np.stack((mean - half, mean + half), axis=-1), "n": n}


def ratio_interval(numerators, denominators):
    """Delta-method 90% CI for ratio of unconditional population expectations."""
    numerator, denominator = np.asarray(numerators, float), np.asarray(denominators, float)
    n = len(numerator)
    denominator_mean = denominator.mean(axis=0)
    ratio = np.divide(numerator.mean(axis=0), denominator_mean,
                      out=np.full_like(denominator_mean, np.nan), where=denominator_mean > 0)
    residual = numerator - denominator * ratio
    se = np.std(residual, axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.full_like(ratio, np.nan)
    se = np.divide(se, denominator_mean, out=np.full_like(ratio, np.nan), where=denominator_mean > 0)
    half = t.ppf(0.95, max(n - 1, 1)) * se
    return {"estimate": ratio, "ci90": np.stack((ratio - half, ratio + half), axis=-1), "n": n}


def wilson(successes, total):
    z = norm.ppf(0.95)
    p = np.asarray(successes, dtype=float) / total
    center = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total ** 2)) / (1 + z * z / total)
    return {"estimate": p, "ci90": np.stack((center - half, center + half), axis=-1), "n": total}


def summarize(config, prepared, records, prediction):
    successful = [record for record in records if record["status"] == "ok"]
    out = {"planned_replicates": len(records), "usable_replicates": len(successful),
           "numerical_failures": len(records) - len(successful),
           "intervals": "pointwise 90% confidence intervals over independent populations; Student-t means, delta-method ratios, Wilson empty-population rates",
           "missingness": "numerical failures reported, not replaced; estimates use completed runs only"}
    if not successful:
        return out
    arrays = []
    for record in successful:
        with np.load(record["counts_artifact"], allow_pickle=False) as artifact:
            arrays.append(artifact["counts"])
    counts = np.asarray(arrays, dtype=float)
    mass = counts.sum(axis=2)
    trait_total = counts @ prepared["traits"]
    within = np.divide(trait_total, mass, out=np.full_like(mass, np.nan), where=mass > 0)
    growth = np.divide(mass[:, 1:], mass[:, :-1], out=np.full_like(mass[:, 1:], np.nan), where=mass[:, :-1] > 0)
    bins = mean_interval(counts)
    ratio = ratio_interval(trait_total, mass)
    r0 = ratio_interval(config.k * config.w * trait_total, mass)
    out.update(bin_counts=bins, mass=mean_interval(mass),
               trait_ratio_of_expected_counts=ratio, descendant_R0_ratio_of_expected_counts=r0,
               mean_within_population_trait_nonempty=mean_interval(within),
               mean_within_population_R0_nonempty=mean_interval(config.k * config.w * within),
               mean_observed_total_growth_nonempty_parent=mean_interval(growth),
               total_growth_ratio_of_expected_counts=ratio_interval(mass[:, 1:], mass[:, :-1]),
               empty_population=wilson((mass == 0).sum(axis=0), len(successful)),
               ever_empty_through_generation=wilson(np.maximum.accumulate(mass == 0, axis=1).sum(axis=0), len(successful)))
    expected = prediction["bin_counts"]
    out["comparison"] = {
        "bin_mean_minus_prediction": bins["estimate"] - expected,
        "fraction_bins_prediction_inside_pointwise_ci90": np.mean(
            (expected >= bins["ci90"][..., 0]) & (expected <= bins["ci90"][..., 1]), axis=1),
        "mass_mean_minus_prediction": out["mass"]["estimate"] - prediction["mass"],
        "trait_ratio_minus_prediction": ratio["estimate"] - prediction["trait_ratio_of_expectations"],
        "R0_ratio_minus_prediction": r0["estimate"] - prediction["descendant_R0"]}
    out["price_conditional_on_identified_parent_and_descendant_pools"] = {
        key: mean_interval([[step[key] if step.get("identified", False) and step[key] is not None else np.nan
                             for step in record["price"]] for record in successful])
        for key in ("selection", "transmission", "immigrant_mixture", "change", "identity_residual")}
    out["interpretation"] = ("Price terms are bookkeeping, not new predictive evidence. Empty populations contribute zero mass and bin counts, "
                             "but no within-population trait. With immigration, empty is not absorbing. Numerical failures are not extinctions. "
                             "Intervals are approximate and pointwise, not simultaneous; rare-bin and near-extinction ratio coverage can be poor.")
    return out


def run_configuration(task):
    config, prepared, prediction, directory, identity = task
    records = []
    try:
        for replicate in range(REPLICATES):
            records.append(run_seed(config, prepared, replicate, directory, identity))
        result = {"config": asdict(config), "source_bookkeeping": {"N": 1000, "w0": 0.5, "h": config.source / 500},
                  "status": "complete" if all(r["status"] == "ok" for r in records) else "complete_with_numerical_failures",
                  "provenance": identity, "prediction": prediction, "seeds": records,
                  "monte_carlo": summarize(config, prepared, records, prediction)}
        atomic_json(Path(directory) / config.name / "summary.json", result)
        return json_ready(result)
    except Exception as exc:
        # Integrity/resume failures are blocking, not failed scientific seeds.
        atomic_json(Path(directory) / config.name / "configuration_failure.json", {
            "status": "configuration_failure", "config": asdict(config), "provenance": identity,
            "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc(),
            "completed_seed_records": len(records), "planned_replicates": REPLICATES,
            "planned_seeds": [named_seed(config, r) for r in range(REPLICATES)]})
        raise


def deterministic_suite(configs):
    """Prepare spectra once per grid/k/kernel, independent of Monte Carlo draws."""
    cache, predictions, spectra = {}, {}, {}
    for config in configs:
        key = (config.n_bins, config.k, config.kernel)
        if key not in cache:
            cache[key] = prepare_operator(config)
            prepared = cache[key]
            spectra[f"{config.n_bins}_k{config.k}_{config.kernel}"] = {
                "lambda1": prepared["lambda1"], "lambda2_modulus": prepared["lambda2_modulus"],
                "classification": prepared["classification"], "v1": prepared["v1"],
                "perron_residual_l1": float(np.linalg.norm(prepared["operator"] @ prepared["v1"] - prepared["lambda1"] * prepared["v1"], 1)),
                "underlying_mutation_density_positive_in_trait_interior": config.kernel != "identity",
                "positivity_caveat": "Identity has no strict positivity; finite floating-point CDF tails can underflow to zero, and no endpoint positivity theorem is claimed.",
                "column_sum_max_error": float(abs(prepared["kernel"].sum(axis=0) - 1).max())}
        predictions[(config.n_bins, config.name)] = deterministic_prediction(config, cache[key])
    return cache, predictions, spectra


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--resume-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    identity = provenance()
    configs = approved_configs()
    manifest = {"provenance": identity, "master_seed": MASTER_SEED,
                "replicates": REPLICATES, "configs": [asdict(c) for c in configs]}
    manifest_path = args.resume_dir / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("resume manifest differs; preserve old output and use a fresh directory")
    atomic_json(manifest_path, manifest)
    # Save deterministic work before simulation. Any failure is retained separately,
    # never interpreted as a scientific rejection or silently repaired.
    try:
        grids = [Config(**(asdict(c) | {"n_bins": n}))
                 for n in (CONVERGENCE_BINS[0], N_BINS, CONVERGENCE_BINS[1]) for c in configs]
        cache, predictions, spectra = deterministic_suite(grids)
        convergence = {}
        for c in configs:
            reference = predictions[(N_BINS, c.name)]
            convergence[c.name] = {}
            for n in CONVERGENCE_BINS:
                alternate = predictions[(n, c.name)]
                convergence[c.name][str(n)] = {
                    "actual_seed_trait": alternate["actual_seed_trait"],
                    "lambda1_minus_561": cache[(n, c.k, c.kernel)]["lambda1"] - cache[(N_BINS, c.k, c.kernel)]["lambda1"],
                    "stationary": alternate.get("stationary"),
                    **{key: alternate[key] for key in ("mass", "trait_ratio_of_expectations", "descendant_R0")},
                    **{key + "_minus_561": alternate[key] - reference[key]
                       for key in ("mass", "trait_ratio_of_expectations", "descendant_R0")}}
        contrasts = {}
        for c in configs:
            if c.kernel == "mutation":
                comparator = Config(**(asdict(c) | {"kernel": "identity"}))
                difference = predictions[(N_BINS, c.name)]["descendant_R0"] - predictions[(N_BINS, comparator.name)]["descendant_R0"]
                contrasts[c.name] = {"mutation_minus_identity_R0": difference,
                                     "absolute_difference_ge_descriptive_margin": abs(difference) >= 0.15,
                                     "margin": 0.15, "establishes_E1_in_agents": False}
        grid_metadata = {}
        for n in (CONVERGENCE_BINS[0], N_BINS, CONVERGENCE_BINS[1]):
            logits, traits = trait_grid(n)
            grid_metadata[str(n)] = {"logit_centers": logits, "trait_centers": traits,
                                     "trait_bin_boundaries": expit(logit_boundaries(logits)),
                                     "immigrant_bin_probabilities": source_density(logits)}
        deterministic = {"spectra": spectra, "grids": grid_metadata, "grid_convergence": convergence,
                         "descriptive_E1_comparison": contrasts, "provenance": identity}
        atomic_json(args.resume_dir / "deterministic.json", deterministic)
    except Exception as exc:
        failure = {**manifest, "status": "deterministic_numerical_failure", "error": str(exc),
                   "traceback": traceback.format_exc()}
        atomic_json(args.resume_dir / "deterministic_failure.json", failure)
        atomic_json(args.out, failure)
        raise
    tasks = [(c, cache[(N_BINS, c.k, c.kernel)], predictions[(N_BINS, c.name)],
              str(args.resume_dir), identity) for c in configs]
    # Each configuration has durable seed records before aggregate collection;
    # interruption resumes the original independent streams, including failures.
    try:
        if args.workers == 1:
            results = [run_configuration(task) for task in tasks]
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                results = list(executor.map(run_configuration, tasks))
    except Exception as exc:
        failure = {**manifest, "status": "configuration_failure", "error": str(exc),
                   "traceback": traceback.format_exc(),
                   "resume_directory": str(args.resume_dir.resolve()),
                   "completed_work": "Retained in per-configuration summary.json and per-seed records; do not replace failed seeds."}
        atomic_json(args.resume_dir / "run_failure.json", failure)
        atomic_json(args.out, failure)
        raise
    failures = sum(result["monte_carlo"]["numerical_failures"] for result in results)
    output = {**manifest, **deterministic, "status": "complete" if not failures else "complete_with_numerical_failures",
              "generations": GENERATIONS, "configurations": results,
              "scope": "Synthetic excess-adoption branching, no depletion or population cap; no real-agent E1 claim.",
              "grid_rule": "561 logit centers [-8,6], full-tail CDF bin integration; 281/1121 deterministic only",
              "identity_caveat": "Not a strictly positive kernel. k=3 is not subcritical on the full grid. Without immigration, only initially occupied identity bins reproduce."}
    atomic_json(args.out, output)
    print(f"Saved {len(results)} configurations, {REPLICATES} planned seeds each; numerical failures: {failures}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
