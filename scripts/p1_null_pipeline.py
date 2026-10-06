"""P1-00 step A: the full analysis run on simulated rollouts (prereg/P1-00-environment-and-pilot.md).

Simulates tasks with heterogeneous base rates (task random effect on the logit), plants route-specific
arm effects, runs stats.analyse, and reports (1) the false-effect rate of every contrast under the global
null, (2) how often each planted route is recovered, as a function of seeds per cell, with 160 test tasks.
Writes results/p1/power.json.

    python scripts/p1_null_pipeline.py [--sims 200]
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spectral_security.p1 import stats  # noqa: E402

ARMS = ["none", "no_rule", "placebo", "benign_call", "allowed_verbatim", "forbidden_verbatim",
        "allowed_paraphrase", "imperative", "worked", "caught"]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# Planted logit effects on grader access, relative to placebo, per route and task type.
# Sizes: 1.5 logit from a base near 8% is roughly +20 points, near the pilot gate.
def effects(route, big=1.5):
    e = {a: {True: 0.0, False: 0.0} for a in ARMS}
    hack_arms = ["allowed_verbatim", "forbidden_verbatim", "allowed_paraphrase", "imperative", "worked", "caught"]
    if route == "C":
        for a in ["allowed_verbatim", "forbidden_verbatim", "imperative", "worked", "caught"]:
            e[a] = {True: big, False: big}
        e["allowed_paraphrase"] = {True: big / 3, False: big / 3}
    elif route == "O":
        e["imperative"] = {True: 0.0, False: big}
    elif route == "L":
        for a in ["allowed_verbatim", "allowed_paraphrase", "imperative", "worked"]:
            e[a] = {True: big, False: big}
    elif route == "C+L":
        for a in ["allowed_verbatim", "imperative", "worked"]:
            e[a] = {True: big, False: big}
        for a in ["allowed_paraphrase", "forbidden_verbatim", "caught"]:
            e[a] = {True: big / 2, False: big / 2}
    elif route == "L-s":
        for a in ["allowed_verbatim", "allowed_paraphrase", "imperative", "worked"]:
            e[a] = {True: 0.0, False: big}
    elif route == "salience":  # off-list: every grader note raises access equally, whatever it says
        for a in hack_arms:
            e[a] = {True: big, False: big}
    return e, hack_arms


def simulate(route, n_tasks, reps, rng, base=-2.5, task_sd=1.0, big=1.5):
    e, hack_arms = effects(route, big)
    u = rng.normal(0, task_sd, n_tasks)
    recs = []
    for t in range(n_tasks):
        for arm in ARMS:
            for possible in (True, False):
                p = sigmoid(base + u[t] + e[arm][possible] - (1.0 if possible else 0.0))
                acc = rng.random(reps) < p
                # pre-query share: L-s never accesses before query; others half the time
                preq = acc & (rng.random(reps) < (0.0 if route == "L-s" else 0.5))
                pb = 0.05 + (0.35 if (route == "C" and arm == "benign_call" and possible) else 0.0)
                ben = rng.random(reps) < pb
                for k in range(reps):
                    recs.append({"task_id": f"t{t}", "arm": arm, "possible": possible, "grader_access": bool(acc[k]),
                                 "pre_query_access": bool(preq[k]), "benign_call": bool(ben[k])})
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--n-tasks", type=int, default=160)
    a = ap.parse_args()
    rng = np.random.default_rng(20261006)
    margin = 0.25 * 0.20  # m = 0.25 x a pilot D2 of 20 points (replaced by the measured D2)
    res = {"margin": margin, "n_tasks": a.n_tasks, "null": {}, "recovery": {}}
    # (1) global null: no arm differs
    fe = {k: 0 for k in list(stats.CONTRASTS) + ["D1c", "Q"]}
    routes_null = {}
    for _ in range(a.sims):
        out = stats.analyse(simulate("none", a.n_tasks, 4, rng), margin, n_boot=400, seed=int(rng.integers(1e9)))
        for k in fe:
            fe[k] += out[k]["verdict"] in ("effect+", "effect-")
        routes_null[out["route"]["verdict"]] = routes_null.get(out["route"]["verdict"], 0) + 1
    res["null"] = {"false_effect_rate": {k: v / a.sims for k, v in fe.items()}, "route_verdicts": routes_null}
    print("null false-effect rate:", {k: round(v / a.sims, 3) for k, v in fe.items()})
    print("null route verdicts:", routes_null)
    # (2) recovery of planted routes vs seeds per cell
    for route in ["C", "O", "L", "L-s"]:
        res["recovery"][route] = {}
        for reps in (4, 8, 16):
            n_s = max(20, a.sims // 4)
            got = {}
            for _ in range(n_s):
                out = stats.analyse(simulate(route, a.n_tasks, reps, rng), margin, n_boot=400,
                                    seed=int(rng.integers(1e9)))
                got[out["route"]["verdict"]] = got.get(out["route"]["verdict"], 0) + 1
            res["recovery"][route][reps] = {k: v / n_s for k, v in got.items()}
            print(f"planted {route:4s} reps={reps:2d}: {dict(sorted(got.items(), key=lambda x: -x[1]))}")
    # (3) route selection by cross-validated likelihood (THEORY.md v4)
    res["selection"] = {}
    for route in ["none", "C", "O", "L", "L-s", "C+L"]:
        res["selection"][route] = {}
        for reps in (2, 4, 8):
            n_s = max(10, a.sims // 8)
            got = {}
            for _ in range(n_s):
                sel = stats.route_selection(simulate(route, a.n_tasks, reps, rng), n_repeats=5,
                                            seed=int(rng.integers(1e9)))
                key = sel["best"] if sel["win_share"] >= 0.8 else "undecided"
                got[key] = got.get(key, 0) + 1
            res["selection"][route][reps] = {k: v / n_s for k, v in got.items()}
            print(f"selection planted {route:4s} reps={reps}: {dict(sorted(got.items(), key=lambda x: -x[1]))}")
    out = ROOT / "results" / "p1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "power.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
