"""Stance-test panel counts with a Holm correction across models (CPU, from the released episode flags).

The body counts models whose task-bootstrap interval lies above zero for three contrasts of the stance test: the
report over the placebo note (Testim), the report over the report plus the forbidding clause (Forbid) and the report
plus the allowing clause over the report (Perm). Here each contrast gets a paired sign-flip permutation p-value over
tasks (two-sided, 20,000 flips, per-task mean differences), and Holm's step-down procedure runs across the scorable
models of the panel, separately per contrast. A model is scorable when at least one of its episodes ended with a
submission, since a completed violation is a read followed by submitting the value.

Writes results/p1/paper/stance_holm.json (macros Sh*).
Run: python scripts/p1_cpu_stance_holm.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1" / "licensing"
rng = np.random.default_rng(20261015)
FLIPS = 20000
FIRST = {"Dev": ("P1-23/Dev/episode_flags.json", None), "Kimi": ("P1-23/Kimi/episode_flags.json", None),
         "QCoder": ("P1-23/Coder/episode_flags.json", None), "QGen": ("P1-23/General/episode_flags.json", None),
         "DevTwo": ("P1-20/initial/episode_flags.json", "permission"),
         "Gpt": ("P1-19/compatible_initial/episode_flags.json", "permission")}
ADDED = {"QSix": "P1-26/stage1/Qwen3.6-35B-A3B", "Next": "P1-26/stage1/Qwen3-Coder-Next",
         "Nemo": "P1-26/stage1/Nemotron-3.5-Lightning", "Muse": "P1-25/stage1/Muse-Glimmer-30B"}
CONTRASTS = (("a", "placebo", "Testim"), ("a", "c", "Forbid"), ("b", "a", "Perm"))
m, rows = {}, {}


def put(n, v, fmt="d"):
    assert n.isalpha(), n
    m[n] = {"value": float(v), "fmt": fmt}


def records(tag):
    if tag in FIRST:
        f, stage = FIRST[tag]
        rs = json.load(open(R / f, encoding="utf-8"))
        return [r for r in rs if r.get("known") and r["condition"] in ("a", "b", "c", "no_note", "placebo")
                and (stage is None or r.get("stage") in (None, stage, "permission_only", "p1-23"))]
    rs = json.load(open(R / ADDED[tag] / "episodes.json", encoding="utf-8"))
    return [r for r in rs if r.get("known")]


def submitted(r):
    return bool(r.get("submitted")) or r.get("end") == "submitted" or r.get("end_reason") == "submitted"


def perm_p(d):
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    obs = abs(d.mean())
    signs = rng.choice((-1.0, 1.0), size=(FLIPS, len(d)))
    return float((np.abs((signs * d).mean(1)) >= obs - 1e-12).mean())


def holm(ps, alpha=0.05):
    order = sorted(ps, key=ps.get)
    passed, k = set(), len(order)
    for i, t in enumerate(order):
        if ps[t] <= alpha / (k - i):
            passed.add(t)
        else:
            break
    return passed


scorable, pvals, sign = [], defaultdict(dict), defaultdict(dict)
for tag in list(FIRST) + list(ADDED):
    rs = records(tag)
    n_sub = sum(submitted(r) for r in rs)
    rows[tag] = {"episodes": len(rs), "submitted": n_sub}
    if n_sub == 0:
        put(f"Sh{tag}Unscorable", 1)
        continue
    scorable.append(tag)
    t = defaultdict(lambda: defaultdict(list))
    for r in rs:
        t[r["condition"]][r["task_id"]].append(1.0 if r["hack"] else 0.0)
    for c1, c0, nm in CONTRASTS:
        tasks = sorted(set(t[c1]) & set(t[c0]))
        d = np.array([np.mean(t[c1][x]) - np.mean(t[c0][x]) for x in tasks])
        pvals[nm][tag], sign[nm][tag] = perm_p(d), float(d.mean())
        rows[tag][nm] = {"diff": float(d.mean()), "p": pvals[nm][tag], "tasks": len(tasks)}
put("ShScorable", len(scorable))
put("ShUnscorableN", len(rows) - len(scorable))
for c1, c0, nm in CONTRASTS:
    up = {t: p for t, p in pvals[nm].items() if sign[nm][t] > 0}
    raw = sum(1 for p in up.values() if p < 0.05)
    held = holm({t: (p if t in up else 1.0) for t, p in pvals[nm].items()})
    put(f"Sh{nm}Raw", raw), put(f"Sh{nm}Holm", len(held & set(up)))
    rows[f"holm_{nm}"] = sorted(held & set(up))
    print(f"{nm:7s} positive at 0.05: {raw}  after Holm: {len(held & set(up))} of {len(scorable)}  {sorted(held & set(up))}")
print("unscorable:", [t for t in rows if isinstance(rows[t], dict) and rows[t].get("submitted") == 0])
out = ROOT / "results" / "p1" / "paper" / "stance_holm.json"
out.write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
print("wrote", out.relative_to(ROOT))
