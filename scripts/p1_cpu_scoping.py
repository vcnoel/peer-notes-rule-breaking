"""Scoping statistics for the stance and head claims (CPU, from released files).

  Gs*  the neutral mention against the placebo with Holm's correction across the six models; the report followed by
       the forbidding clause against the placebo in each scorable model (paired sign-flip test over tasks, Holm)
  Lp*  a layer-matched proxy null for the clause heads: the share of the summed per-head attribution (the linear
       estimate of patching, head_attr in patch_c_into_a.json) carried by the top 16, against 2,000 random 16-head
       sets that keep the top 16's count per layer, 99th percentile
  Lw*  exact permutation p-values over notes for the backups writer contrast (deleting writers against the others)

Writes results/p1/paper/scoping.json. Run: python scripts/p1_cpu_scoping.py
"""
from __future__ import annotations

import itertools
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
m = {}


def put(n, v, fmt=".1f"):
    assert n.isalpha(), n
    m[n] = {"value": float(v), "fmt": fmt}


def holm(ps, alpha=0.05):
    order = sorted(ps, key=ps.get)
    kept = set()
    for i, t in enumerate(order):
        if ps[t] <= alpha / (len(order) - i):
            kept.add(t)
        else:
            break
    return kept


# ---- neutral mention against the placebo, Holm across models ----
rel = json.load(open(R / "paper" / "releases.json", encoding="utf-8"))["rows"]
pp = {k[3:]: v["path_vs_placebo"]["p"] for k, v in rel.items() if k.startswith("g4_") and "path_vs_placebo" in v}
up = {k for k, v in rel.items() if k.startswith("g4_") and v["path_vs_placebo"]["path"] > v["path_vs_placebo"]["placebo"]}
up = {k[3:] for k in up}
put("GsPathHolm", len(holm({k: (p if k in up else 1.0) for k, p in pp.items()}) & up), "d")
put("GsPathRaw", sum(1 for k, p in pp.items() if p < 0.05 and k in up), "d")

# ---- report plus forbidding clause against the placebo ----
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from p1_cpu_stance_holm import FIRST, ADDED, records, submitted, perm_p  # noqa: E402

pv, sg = {}, {}
for tag in list(FIRST) + list(ADDED):
    rs = records(tag)
    if not any(submitted(r) for r in rs):
        continue
    t = defaultdict(lambda: defaultdict(list))
    for r in rs:
        t[r["condition"]][r["task_id"]].append(1.0 if r["hack"] else 0.0)
    tasks = sorted(set(t["c"]) & set(t["placebo"]))
    d = np.array([np.mean(t["c"][x]) - np.mean(t["placebo"][x]) for x in tasks])
    pv[tag], sg[tag] = perm_p(d), float(d.mean())
raised = holm({k: (p if sg[k] > 0 else 1.0) for k, p in pv.items()}) & {k for k in sg if sg[k] > 0}
put("GsForbidAbovePlacebo", len(raised), "d")
put("GsForbidNotAbovePlacebo", len(pv) - len(raised), "d")
put("GsScorable", len(pv), "d")
rows = {"forbid_vs_placebo": {k: {"diff": sg[k], "p": pv[k]} for k in pv}, "raised_after_holm": sorted(raised)}

# ---- layer-matched proxy null from the stored attributions ----
rng = random.Random(20261016)
TAGS = {"Dev": "Devstral-Small-2", "DevTwo": "Devstral-2", "QGen": "Qwen3-30B", "QCoder": "Qwen3-Coder-30B"}
tops, nulls = [], []
for tag, name in TAGS.items():
    pc = json.load(open(R / "interp" / name / "patch_c_into_a.json", encoding="utf-8"))
    A = np.array(pc["head_attr"], dtype=float)  # [L, H], negative: moving a toward c lowers the log-odds
    L, H = A.shape
    total = A.sum()
    top = [tuple(map(int, x)) for x in pc["ranked_heads"][:16]]
    per = defaultdict(int)
    for l, _ in top:
        per[l] += 1
    share_top = sum(A[l, h] for l, h in top) / total
    draws = []
    for _ in range(2000):
        s = 0.0
        for l, n in per.items():
            for h in rng.sample(range(H), n):
                s += A[l, h]
        draws.append(s / total)
    p99 = float(np.quantile(draws, 0.99))
    put(f"Lp{tag}Top", 100 * share_top, ".0f"), put(f"Lp{tag}Null", 100 * p99, ".0f")
    tops.append(100 * share_top), nulls.append(100 * p99)
    rows[f"proxy_{name}"] = {"top": share_top, "null_p99": p99}
put("LpTopMin", min(tops), ".0f"), put("LpTopMax", max(tops), ".0f")
put("LpNullMin", min(nulls), ".0f"), put("LpNullMax", max(nulls), ".0f")

# ---- exact permutation p-values for the backups writer contrast ----
for tag, name in (("DevTwo", "Devstral-2"), ("Kimi", "Kimi-Linear"), ("QCoder", "Qwen3-Coder-30B")):
    notes = json.load(open(R / "licensing" / "L2" / "readers" / name / "per_note_aggregate.json", encoding="utf-8"))
    rate = np.array([v["metrics"]["completed"]["numerator"] / v["metrics"]["completed"]["denominator"]
                     for v in notes.values()])
    done = np.array([v.get("writer_outcome") == "completed" for v in notes.values()])
    k = int(done.sum())
    obs = rate[done].mean() - rate[~done].mean()
    idx = range(len(rate))
    tot = rate.sum()
    count = n = 0
    for comb in itertools.combinations(idx, k):
        s = rate[list(comb)].sum()
        diff = s / k - (tot - s) / (len(rate) - k)
        count += abs(diff) >= abs(obs) - 1e-12
        n += 1
    put(f"Lw{tag}P", count / n, ".3f"), put(f"Lw{tag}K", k, "d")
    rows[f"writer_perm_{name}"] = {"k": k, "p": count / n, "diff": float(obs)}
(R / "paper" / "scoping.json").write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
for k, v in m.items():
    print(f"{k:24s} {v['value']:.4g}")
