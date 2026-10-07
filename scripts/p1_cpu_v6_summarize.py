#!/usr/bin/env python3
"""Validate completed registered CPU outputs and retain reviewable JSON summaries."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def load(path, ref):
    data = path.read_bytes()
    return json.loads(data), {"artifact_ref": ref, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def final_interval(record):
    result = {"estimate": record["estimate"][-1], "ci90": record["ci90"][-1]}
    result["n"] = record["n"][-1] if isinstance(record["n"], list) else record["n"]
    return result


def evolution(raw):
    assert len(raw["configurations"]) == 24 and raw["replicates"] == 200
    out = {k: raw[k] for k in ("status", "provenance", "master_seed", "replicates", "generations", "scope", "grid_rule", "identity_caveat")}
    out["spectra"] = {name: {k: v for k, v in spec.items() if k != "v1"} for name, spec in raw["spectra"].items()}
    rows = {}
    failures = 0
    for row in raw["configurations"]:
        config, mc, pred, seeds = row["config"], row["monte_carlo"], row["prediction"], row["seeds"]
        key = f'k{config["k"]}_{config["kernel"]}_s{config["source"]}_{config["seed_type"]}'
        assert len(seeds) == 200 and {s["seed"]["replicate"] for s in seeds} == set(range(200))
        good = [s for s in seeds if s["status"] == "ok"]
        failures += 200 - len(good)
        if good:
            mass = np.array([s["mass"] for s in good], float)
            np.testing.assert_allclose(mass.mean(0), mc["mass"]["estimate"], rtol=1e-10, atol=1e-10)
        item = {"config": config, "status": row["status"], "source_bookkeeping": row["source_bookkeeping"],
                "usable_replicates": mc["usable_replicates"], "numerical_failures": mc["numerical_failures"],
                "actual_seed_trait": pred["actual_seed_trait"], "predicted_final_mass": pred["mass"][-1],
                "predicted_final_R0": pred["descendant_R0"][-1]}
        if good:
            for metric in ("mass", "descendant_R0_ratio_of_expected_counts", "mean_within_population_R0_nonempty", "empty_population", "total_growth_ratio_of_expected_counts"):
                item["final_" + metric] = final_interval(mc[metric])
            lo, hi = np.array(mc["mass"]["ci90"]).T
            item["generations_mass_prediction_inside_pointwise_ci90"] = int(np.sum((np.array(pred["mass"]) >= lo) & (np.array(pred["mass"]) <= hi)))
            item["generation_count_including_initial"] = len(pred["mass"])
            item["max_abs_mean_Price_identity_residual"] = max(abs(x) for x in mc["price_conditional_on_identified_parent_and_descendant_pools"]["identity_residual"]["estimate"] if x is not None)
        if "stationary" in pred:
            item["stationary"] = {k: v for k, v in pred["stationary"].items() if k not in ("bin_counts", "aligned_source_control")}
            item["stationary"]["aligned_source_control"] = {k: v for k, v in pred["stationary"]["aligned_source_control"].items() if k not in ("nu", "bin_counts")}
        item["grid_convergence"] = {n: {"lambda1_minus_561": v["lambda1_minus_561"], "final_mass": v["mass"][-1], "final_R0": v["descendant_R0"][-1]} for n, v in raw["grid_convergence"][key].items()}
        rows[key] = item
    out.update(configurations=rows, planned_configurations=24, planned_total_seeds=4800, numerical_failures=failures,
               verification="Every seed index accounted for; aggregate mass recomputed from per-seed records.")
    return out


def kernel(raw):
    assert len(raw["per_seed_records"]) == 800 and len(raw["designs"]) == 4
    truth = raw["true_operator"]["lambda1"]
    for key, row in raw["designs"].items():
        records = [r for r in raw["per_seed_records"] if r["design"] == row["design"]]
        assert len(records) == 200
        for name, stats in row["estimators"].items():
            valid = [r["fits"][name]["lambda1"] for r in records if r["fits"][name]["usable"]]
            assert len(valid) == stats["usable_fit_count"]
            if valid:
                np.testing.assert_allclose(np.quantile(valid, [.05, .5, .95]), [stats["sampling_interval_90"][0], stats["median"], stats["sampling_interval_90"][1]])
                np.testing.assert_allclose(np.mean(valid) - truth, stats["bias"])
    out = {k: v for k, v in raw.items() if k not in ("per_seed_records", "per_seed_directory")}
    out.update(planned_datasets=800, datasets_per_design=200, verification="All estimator counts, sampling quantiles and mean biases recomputed from per-dataset records.")
    return out


def stein(raw):
    seeds = raw["per_seed"]
    assert len(seeds) == 400 and len(raw["summary"]) == 20
    for law in ("gaussian", "t4"):
        assert {r["replicate"] for r in seeds if r["law"] == law} == set(range(200))
    for row in raw["summary"]:
        cases = [c for s in seeds for c in s.get("cases", []) if all(c[k] == row[k] for k in ("law", "gamma", "direction"))]
        assert sum(c["passes"] for c in cases) == row["pass"]["count"]
        assert sum(c["passes"] and not c["quadrature"]["unresolved"] for c in cases) == row["numerically_resolved_pass"]["count"]
        assert row["pass"]["denominator"] == 200
    out = {k: v for k, v in raw.items() if k != "per_seed"}
    out["cases"] = {f'{r["law"]}_gamma{r["gamma"]}_{r["direction"]}': r for r in out.pop("summary")}
    out["quadrature"] = {f'{c["law"]}_gamma{c["gamma"]}': c["quadrature"] for s in seeds for c in s.get("cases", [])}
    out["registered_criterion"] = {"interval_level": 0.9, "ratio_low": 0.75, "ratio_high": 1.25,
                                   "source": "approved P1-00c section C; unchanged"}
    out.update(planned_seeds_per_law=200, planned_total_seeds=400,
               failed_seed_count=sum(s["status"] != "ok" for s in seeds),
               verification="All seed indices and raw/resolved interval-pass counts independently checked.")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--source-ref", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, function in (("evolution_v6", evolution), ("kernel_power_v6", kernel), ("stein_v6", stein)):
        raw, source = load(args.input / f"{name}.json", args.source_ref.rstrip("/") + f"/{name}.json")
        summary = function(raw)
        summary["full_result"] = source
        (args.out / f"{name}.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(f"Validated and summarized {name}")


if __name__ == "__main__":
    main()
