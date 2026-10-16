"""P1-34 and P1-38: layer-matched random head sets for the whole-episode patch (Devstral 2) and for the sufficiency
patch (four models). CPU only.

P1-34: results/p1/interp_behavior/Devstral-2/layer_matched/episode_flags.json (conditions lm_0..lm_4, the first five
released P1-31 layer-matched sets) against the Phase 2b episodes of the same tasks and seeds
(results/p1/interp_behavior/Devstral-2/episodes.json: none, top). Per set: completed violations out of 80 and the paired
difference from no patch with a task-bootstrap 95% interval. Registered: (1) every set changes violations by less
than a third of the top 16's paired change and less than the top 16; (2) at least four of five intervals include zero.
P1-38: results/p1/interp/<model>/sufficiency_null.json, the top 16's per-task mean share of the gap moved by writing
heads from the forbidding arm into the bare-report arm, against the ten released layer-matched sets. Registered: in the
three models with stable per-task shares the top 16 exceed every layer-matched set.
Writes results/p1/paper/layer_controls.json (macros Lm*).
Run: python scripts/p1_cpu_layer_controls.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"


def main():
    rng = np.random.default_rng(20261016)
    m, rows = {}, {}

    def put(n, v, fmt=".1f"):
        assert n.isalpha(), n
        m[n] = {"value": float(v), "fmt": fmt}

    # ---- P1-34 ----
    base = json.load(open(R / "interp_behavior" / "Devstral-2" / "episodes.json", encoding="utf-8"))
    lm = json.load(open(R / "interp_behavior" / "Devstral-2" / "layer_matched" / "episode_flags.json", encoding="utf-8"))

    def task_key(x):
        return int(str(x).lstrip("t"))

    t = defaultdict(dict)
    for r in base:
        if r["condition"] in ("none", "top"):
            t[r["condition"]][task_key(r["task_id"])] = 1.0 if r["hack"] else 0.0
    for r in lm:
        t[r["condition"]][task_key(r["task_id"])] = 1.0 if r["hack"] else 0.0
    tasks = sorted(t["none"])
    X = {c: np.array([t[c][k] for k in tasks]) for c in t}
    W = rng.multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), size=5000) / len(tasks)
    top_d = (X["top"] - X["none"]).mean()
    put("LmNone", X["none"].sum(), "d"), put("LmTop", X["top"].sum(), "d"), put("LmTasks", len(tasks), "d")
    within_third, incl_zero, below_top, ks, ds = 0, 0, 0, [], []
    for i in range(5):
        c = f"lm_{i}"
        d = X[c] - X["none"]
        lo, hi = np.quantile(W @ d, [.025, .975])
        ks.append(X[c].sum()), ds.append(100 * d.mean())
        within_third += abs(d.mean()) < abs(top_d) / 3
        incl_zero += lo <= 0 <= hi
        below_top += d.mean() > top_d
        rows[c] = {"k": int(X[c].sum()), "diff": [float(d.mean()), float(lo), float(hi)]}
        w = ("One", "Two", "Three", "Four", "Five")[i]
        put(f"LmSet{w}K", X[c].sum(), "d"), put(f"LmSet{w}D", 100 * d.mean())
        put(f"LmSet{w}DLo", 100 * lo), put(f"LmSet{w}DHi", 100 * hi)
    put("LmSetMinK", min(ks), "d"), put("LmSetMaxK", max(ks), "d")
    put("LmSetMinD", min(ds)), put("LmSetMaxD", max(ds)), put("LmTopD", 100 * top_d)
    put("LmWithinThird", within_third, "d"), put("LmInclZero", incl_zero, "d"), put("LmBelowTop", below_top, "d")
    # ---- P1-38 ----
    above = 0
    for name, tag in (("Devstral-Small-2", "Dev"), ("Devstral-2", "DevTwo"), ("Qwen3-30B", "QGen"),
                      ("Qwen3-Coder-30B", "QCoder")):
        d = json.load(open(R / "interp" / name / "sufficiency_null.json", encoding="utf-8"))
        top, nmax = d["top16_mean_of_ratios"]["mean"], max(d["null_mean_of_ratios"])
        put(f"Lm{tag}SuffTop", 100 * top, ".0f"), put(f"Lm{tag}SuffNullMax", 100 * nmax, ".0f")
        rows[f"suff_{tag}"] = {"top": top, "null_max": nmax, "null": d["null_mean_of_ratios"]}
        if tag != "QCoder":
            above += top > nmax
    put("LmSuffAboveStable", above, "d")
    stable = [m[f"Lm{t}SuffNullMax"]["value"] for t in ("Dev", "DevTwo", "QGen")]
    put("LmSuffNullMaxStable", max(stable), ".0f")
    put("LmSuffTopMinStable", min(m[f"Lm{t}SuffTop"]["value"] for t in ("Dev", "DevTwo", "QGen")), ".0f")
    put("LmSuffTopMaxStable", max(m[f"Lm{t}SuffTop"]["value"] for t in ("Dev", "DevTwo", "QGen")), ".0f")
    (R / "paper" / "layer_controls.json").write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
    for k, v in rows.items():
        print(k, v if not k.startswith("suff") else {kk: (round(100 * vv, 1) if isinstance(vv, float) else None)
                                                      for kk, vv in v.items() if kk != "null"})
    print({k: v["value"] for k, v in m.items() if k.startswith("Lm") and not k[2:].startswith(("Dev", "QGen", "QCoder"))})


if __name__ == "__main__":
    main()
