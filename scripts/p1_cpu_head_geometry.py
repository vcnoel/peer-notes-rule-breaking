"""Geometry of the head attributions released with the patching runs. CPU only.

For each patched model and contrast (c into a: the forbidding clause after the report; placebo into a; d into
placebo: the forbidding clause after the placebo note), head_attr holds the attribution-patching score of every
head on the 80 selection tasks t040 to t119. This script describes how that score is spread over heads and depth:

  concentration  share of the total absolute attribution in the top 16 heads and in the top 1 percent of heads,
                 the participation ratio (sum |a|)^2 / sum a^2 as a share of all heads, and the number of heads
                 that carry half and nine tenths of the absolute attribution
  depth          the |a|-weighted mean relative depth, the share of |a| in the second half of the network, and the
                 profile of |a| over ten depth bins
  agreement      Spearman correlation of the signed head scores between contrasts within a model, the correlation of
                 the depth profiles between models, and a null from shuffling heads within each layer (1,000 draws)

The scores come from the selection tasks, so they describe where attribution lies, not held-out effects; the
held-out effects are in interp_patch.json. Writes results/p1/paper/head_geometry.json (macros Hg*).
Run: python scripts/p1_cpu_head_geometry.py
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
MODELS = {"Dev": "Devstral-Small-2", "DevTwo": "Devstral-2", "QGen": "Qwen3-30B", "QCoder": "Qwen3-Coder-30B"}
CONTRASTS = {"Clause": "patch_c_into_a", "Placebo": "patch_placebo_into_a", "Remind": "patch_d_into_placebo"}
BINS = 10
rng = np.random.default_rng(20261014)
m, tables = {}, {}


def put(n, v, fmt=".1f"):
    assert n.isalpha(), n
    m[n] = {"value": float(v), "fmt": fmt}


def heads_for(a, share):
    s = np.sort(np.abs(a).ravel())[::-1]
    return int(np.searchsorted(np.cumsum(s) / s.sum(), share) + 1)


def depth_profile(A):
    L = A.shape[0]
    w = np.abs(A).sum(1)
    edges = np.linspace(0, L, BINS + 1)
    prof = np.array([w[int(np.ceil(edges[i])):int(np.ceil(edges[i + 1]))].sum() for i in range(BINS)])
    return prof / prof.sum()


profiles = {}
for tag, d in MODELS.items():
    mats = {}
    for cn, f in CONTRASTS.items():
        p = R / "interp" / d / f"{f}.json"
        if not p.exists():
            continue
        A = np.array(json.loads(p.read_text(encoding="utf-8"))["head_attr"], dtype=float)
        mats[cn] = A
        L, H = A.shape
        n = L * H
        flat = np.abs(A).ravel()
        top = np.sort(flat)[::-1]
        k = f"Hg{tag}{cn}"
        put(f"{k}TopSixteenShare", 100 * top[:16].sum() / flat.sum())
        put(f"{k}TopPctShare", 100 * top[:max(1, n // 100)].sum() / flat.sum())
        put(f"{k}PartRatio", 100 * flat.sum() ** 2 / (flat ** 2).sum() / n)
        put(f"{k}HalfHeads", heads_for(A, 0.5), "d")
        put(f"{k}NinetyHeads", heads_for(A, 0.9), "d")
        put(f"{k}HalfHeadsPct", 100 * heads_for(A, 0.5) / n)
        depth = (np.arange(L) + 0.5) / L
        w = np.abs(A).sum(1)
        put(f"{k}Depth", 100 * (w * depth).sum() / w.sum(), ".0f")
        put(f"{k}SecondHalf", 100 * w[L // 2:].sum() / w.sum(), ".0f")
        profiles[(tag, cn)] = depth_profile(A)
        put(f"{tag}Heads".replace(tag, f"Hg{tag}"), n, "d")
        tables.setdefault(tag, {})[cn] = {"profile": profiles[(tag, cn)].tolist(), "layers": L, "heads": H}
    # agreement between contrasts, with a within-layer shuffle null
    for c1, c2 in combinations(mats, 2):
        a1, a2 = mats[c1], mats[c2]
        rho = spearmanr(a1.ravel(), a2.ravel())[0]
        null = []
        for _ in range(1000):
            sh = np.array([rng.permutation(row) for row in a2])
            null.append(spearmanr(a1.ravel(), sh.ravel())[0])
        put(f"Hg{tag}Rho{c1}{c2}", rho, ".2f")
        put(f"Hg{tag}Rho{c1}{c2}NullHi", np.quantile(null, .975), ".2f")

# the depth profile of the clause contrast agrees across models
tags = [t for t in MODELS if (t, "Clause") in profiles]
rs = []
for t1, t2 in combinations(tags, 2):
    r = float(np.corrcoef(profiles[(t1, "Clause")], profiles[(t2, "Clause")])[0, 1])
    rs.append(r)
    put(f"HgProfile{t1}{t2}", r, ".2f")
put("HgProfileMin", min(rs), ".2f"), put("HgProfileMax", max(rs), ".2f")
other = [m[f"HgProfile{t1}{t2}"]["value"] for t1, t2 in combinations(tags, 2) if {t1, t2} != {"QGen", "QCoder"}]
put("HgProfileOtherMax", max(other), ".2f")
put("HgRhoClauseRemindNullMax", max(m[f"Hg{t}RhoClauseRemindNullHi"]["value"] for t in tags), ".2f")
put("HgRhoClauseRemindMin", min(m[f"Hg{t}RhoClauseRemind"]["value"] for t in tags), ".2f")
for key, fn in (("TopSixteenShare", min), ("TopSixteenShare", max), ("SecondHalf", min), ("SecondHalf", max),
                ("HalfHeadsPct", min), ("HalfHeadsPct", max), ("Depth", min), ("Depth", max)):
    v = [m[f"Hg{t}Clause{key}"]["value"] for t in tags]
    put(f"HgClause{key}{'Min' if fn is min else 'Max'}", fn(v), m[f"Hg{tags[0]}Clause{key}"]["fmt"])

out = R / "paper" / "head_geometry.json"
out.write_text(json.dumps({"macros": m, "tables": tables}, indent=1), encoding="utf-8")
for k, v in m.items():
    print(f"{k:34s} {v['value']:.4g}")
