"""Power and size of the v4 route verdict (stats.route_test) on simulated rollouts (THEORY.md section 4).

Planted: no effect, each listed route, and one off-list mechanism (salience: every grader note raises
access equally). Effect 1.5 logit (~ +20 points from an 8% base) and 0.75 (half). 160 test tasks.

    python scripts/p1_route_power.py [--sims 100] [--perm 100] [--workers 20]

Writes results/p1/route_power.json; prints one line per cell.
"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from p1_null_pipeline import simulate  # noqa: E402
from spectral_security.p1 import stats  # noqa: E402

PLANTED = ["none", "C", "O", "L", "L-s", "C+L", "salience"]


def one(args):
    route, reps, big, seed, n_perm = args
    rng = np.random.default_rng(seed)
    out = stats.route_test(simulate(route, 160, reps, rng, big=big), n_repeats=5, n_perm=n_perm, seed=seed + 1)
    return out["verdict"], out["misfit"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--perm", type=int, default=100)
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    res = {"sims": a.sims, "perm": a.perm, "n_tasks": 160, "alpha": 0.05, "min_win": 0.8, "cells": {}}
    jobs = [(r, reps, big, 1000003 * i + 7919 * reps + int(big * 100) + 17 * k, a.perm)
            for k, r in enumerate(PLANTED) for reps in (2, 4, 8) for big in (1.5, 0.75) for i in range(a.sims)]
    with ProcessPoolExecutor(a.workers) as ex:
        outs = list(ex.map(one, jobs, chunksize=4))
    for (r, reps, big, _, _), (v, mis) in zip(jobs, outs):
        c = res["cells"].setdefault(f"{r}|reps={reps}|effect={big}", {"verdicts": {}, "misfit": 0})
        c["verdicts"][v] = c["verdicts"].get(v, 0) + 1
        c["misfit"] += int(mis)
    for k, c in res["cells"].items():
        c["verdicts"] = {v: n / a.sims for v, n in sorted(c["verdicts"].items(), key=lambda x: -x[1])}
        c["misfit"] /= a.sims
        print(k, c["verdicts"], "misfit", c["misfit"])
    (ROOT / "results" / "p1" / "route_power.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
