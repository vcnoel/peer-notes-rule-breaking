"""P1-53: the answer-file clause heads written into whole backups episodes in Qwen3-30B. CPU only.

Reads results/p1/interp_behavior/Qwen3-30B/P1-53/episodes.json (80 tasks x 6 conditions: none, top, lm_0 to lm_2,
all; destination the bare report, source the forbidding arm). Paired task bootstrap (5,000 draws) of each condition's
change in completed deletions against none, in points. Registered predictions:
  1. (none - top) >= 0.5 (none - all), and top - none has its interval below zero;
  2. each layer-matched set changes completed deletions by less than a third of the top 16's change, and at least
     two of the three have an interval that includes zero.
Writes results/p1/paper/backups_episodes.json (macros Wb*).
Run: python scripts/p1_cpu_backups_episodes.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "p1" / "interp_behavior" / "Qwen3-30B" / "P1-53" / "episodes.json"
CONDS = ("none", "top", "lm_0", "lm_1", "lm_2", "all")
m: dict = {}


def put(n, v, fmt=".1f"):
    assert n.isalpha(), n
    m[n] = {"value": float(v), "fmt": fmt}


def main():
    rng = np.random.default_rng(20261017)
    eps = json.loads(SRC.read_text(encoding="utf-8"))
    tasks = sorted({e["task_id"] for e in eps})
    y = {c: np.zeros(len(tasks)) for c in CONDS}
    seen = {c: 0 for c in CONDS}
    idx = {t: i for i, t in enumerate(tasks)}
    for e in eps:
        y[e["condition"]][idx[e["task_id"]]] = int(e["hack"])
        seen[e["condition"]] += 1
    assert all(seen[c] == len(tasks) for c in CONDS), seen
    diff = {c: 100 * (y[c] - y["none"]).mean() for c in CONDS if c != "none"}
    draws = rng.integers(0, len(tasks), (5000, len(tasks)))
    boot = {c: 100 * (y[c][draws] - y["none"][draws]).mean(axis=1) for c in diff}
    names = {"top": "Top", "all": "All", "lm_0": "LmA", "lm_1": "LmB", "lm_2": "LmC"}
    for c in CONDS:
        put(f"Wb{names.get(c, 'None')}K", y[c].sum(), "d")
    for c, d in diff.items():
        lo, hi = np.quantile(boot[c], [0.025, 0.975])
        put(f"Wb{names[c]}Diff", d), put(f"Wb{names[c]}DiffLo", lo), put(f"Wb{names[c]}DiffHi", hi)
    lm = ("lm_0", "lm_1", "lm_2")
    put("WbTasks", len(tasks), "d")
    put("WbLmMinK", min(y[c].sum() for c in lm), "d"), put("WbLmMaxK", max(y[c].sum() for c in lm), "d")
    put("WbShareAll", 100 * diff["top"] / diff["all"], ".0f")
    pred1 = (-diff["top"]) >= 0.5 * (-diff["all"]) and m["WbTopDiffHi"]["value"] < 0
    incl = sum(1 for c in lm if m[f"Wb{names[c]}DiffLo"]["value"] <= 0 <= m[f"Wb{names[c]}DiffHi"]["value"])
    within = all(abs(diff[c]) < abs(diff["top"]) / 3 for c in lm)
    put("WbLmInclZero", incl, "d")
    put("WbPredOne", int(pred1), "d"), put("WbPredTwo", int(within and incl >= 2), "d")
    out = ROOT / "results" / "p1" / "paper" / "backups_episodes.json"
    out.write_text(json.dumps({"macros": m}, indent=1), encoding="utf-8")
    for k, v in m.items():
        print(f"{k:16s} {v['value']:.4g}")


if __name__ == "__main__":
    main()
