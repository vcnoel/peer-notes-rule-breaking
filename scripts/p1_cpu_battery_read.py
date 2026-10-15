"""P1-29 battery: derived quantities from the released aggregates, for every model whose battery has landed. CPU only.

The battery JSON reports, per head set, the mean share of the clause's log-odds gap closed on the 80 held-out tasks.
This script reads it beside the frozen attribution ranking (patch_c_into_a.json) and the necessity ablation
(ablate_top16.json) and derives:

  concentration   the size of the random set whose best draw first reaches the attribution top 16's reverse closure,
                  as a multiple of 16 and as a share of all heads (a lower bound, five draws per size)
  band            the random band (max minus min over draws) under zero ablation, mean ablation and reverse patching
                  at k = 16: how much an off-distribution intervention widens what chance can do
  readers         the clause-attention top 16 (attention mass from the decision row onto the clause, selection tasks)
                  against the attribution top 16: overlap and mean relative depth of each set
  direct share    the attribution top 16's clause knockout over its reverse closure: the part of those heads' effect
                  that needs their own attention to the clause tokens
  reader share    the best clause-attention knockout over the all-head knockout
  beyond attn     one minus the all-head knockout: the part of the gap that does not pass through any attention onto
                  the clause tokens (position offsets of the later tokens, or normalisation)
  monotonicity    whether knockout closure falls as the knocked-out set grows, per selector

Writes results/p1/paper/battery_read.json (macros Br*). Exploratory, as P1-29.
Run: python scripts/p1_cpu_battery_read.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INTERP = ROOT / "results" / "p1" / "interp"
TAGS = {"Devstral-Small-2": "Dev", "Devstral-2": "DevTwo", "Qwen3-30B": "QGen", "Qwen3-Coder-30B": "QCoder"}
m, rows = {}, {}


def put(n, v, fmt=".2f"):
    assert n.isalpha(), n
    m[n] = {"value": float(v), "fmt": fmt}


for name, tag in TAGS.items():
    bp = INTERP / name / "battery.json"
    if not bp.exists():
        continue
    b = json.load(open(bp, encoding="utf-8"))
    pc = json.load(open(INTERP / name / "patch_c_into_a.json", encoding="utf-8"))
    ab = json.load(open(INTERP / name / "ablate_top16.json", encoding="utf-8"))
    n_layers, n_heads = len(pc["head_attr"]), len(pc["head_attr"][0])
    total = n_layers * n_heads
    attr16 = [tuple(h) for h in pc["ranked_heads"][:16]]
    mass16 = [tuple(h) for h in b["mass_top16"]]
    rc = b["reverse_curve"]
    ks = sorted(int(k) for k in rc)
    r16 = rc["16"]["attr"]["mean"]
    reach = next((k for k in ks if rc[str(k)]["random_max"] >= r16), None)
    depth = lambda hs: sum(l for l, _ in hs) / len(hs) / (n_layers - 1)  # noqa: E731
    ko = b["knockout"]
    ko_all = ko["all"]["mean"]
    ko_k = sorted(int(k) for k in ko if k != "all")
    best_mass = max(ko[str(k)]["mass"]["mean"] for k in ko_k)
    row = {
        "heads_total": total,
        "reverse16": r16, "reverse16_ci": rc["16"]["attr"]["ci95"],
        "reverse_curve": {k: [rc[str(k)]["attr"]["mean"], rc[str(k)]["random_min"], rc[str(k)]["random_max"]] for k in ks},
        "random_reaches_top16_at_k": reach,
        "random_reaches_share_of_heads": None if reach is None else reach / total,
        "band16": {"zero": ab["summary_zero"]["random_max"] - ab["summary_zero"]["random_min"],
                   "mean": ab["summary_mean"]["random_max"] - ab["summary_mean"]["random_min"],
                   "reverse": rc["16"]["random_max"] - rc["16"]["random_min"]},
        "top16_closure": {"zero": ab["summary_zero"]["top_gap_closed"], "mean": ab["summary_mean"]["top_gap_closed"],
                          "reverse": r16},
        "readers_overlap": len(set(attr16) & set(mass16)),
        "depth_attr16": depth(attr16), "depth_mass16": depth(mass16),
        "direct_share": ko["16"]["attr"]["mean"] / r16,
        "knockout_all": ko_all, "beyond_attention": 1 - ko_all,
        "reader_share": best_mass / ko_all, "best_mass_k": max(ko_k, key=lambda k: ko[str(k)]["mass"]["mean"]),
        "monotone": {s: all(ko[str(a)][s]["mean"] <= ko[str(c)][s]["mean"] + 1e-9 for a, c in zip(ko_k, ko_k[1:]))
                     for s in ("attr", "mass")},
        "knockout_curve": {s: {k: ko[str(k)][s]["mean"] for k in ko_k} for s in ("attr", "mass")},
        "sufficiency": {"attr16": b["sufficiency"]["suf_attr16"]["mean"], "mass16": b["sufficiency"]["suf_mass16"]["mean"]},
    }
    rows[name] = row
    put(f"Br{tag}RevSixteen", 100 * r16, ".0f")
    put(f"Br{tag}RevSixteenLo", 100 * row["reverse16_ci"][0], ".0f"), put(f"Br{tag}RevSixteenHi", 100 * row["reverse16_ci"][1], ".0f")
    put(f"Br{tag}RevRandMax", 100 * rc["16"]["random_max"], ".0f")
    put(f"Br{tag}BandZero", 100 * row["band16"]["zero"], ".0f"), put(f"Br{tag}BandRev", 100 * row["band16"]["reverse"], ".0f")
    put(f"Br{tag}KoAll", 100 * ko_all, ".0f"), put(f"Br{tag}DirectShare", 100 * row["direct_share"], ".0f")
    put(f"Br{tag}ReaderShare", 100 * row["reader_share"], ".0f")
    put(f"Br{tag}DepthAttr", 100 * row["depth_attr16"], ".0f"), put(f"Br{tag}DepthMass", 100 * row["depth_mass16"], ".0f")
    put(f"Br{tag}Overlap", row["readers_overlap"], "d")
    put(f"Br{tag}RevRandMin", 100 * rc["16"]["random_min"], ".0f")
    for k, w in ((64, "SixtyFour"), (512, "FiveTwelve")):
        put(f"Br{tag}Rev{w}", 100 * rc[str(k)]["attr"]["mean"], ".0f")
        put(f"Br{tag}Rev{w}RandMax", 100 * rc[str(k)]["random_max"], ".0f")
    put(f"Br{tag}KoAttr", 100 * ko["16"]["attr"]["mean"], ".0f")
    put(f"Br{tag}KoMass", 100 * best_mass, ".0f"), put(f"Br{tag}KoMassK", row["best_mass_k"], "d")
    put(f"Br{tag}ZeroTop", 100 * ab["summary_zero"]["top_gap_closed"], ".0f")
    put(f"Br{tag}ZeroRandMin", 100 * ab["summary_zero"]["random_min"], ".0f")
    put(f"Br{tag}ZeroRandMax", 100 * ab["summary_zero"]["random_max"], ".0f")
    if reach:
        put(f"Br{tag}ReachK", reach, "d"), put(f"Br{tag}ReachShare", 100 * reach / total, ".0f")
    print(f"{name:17s} rev16 {r16:.3f} (random max {rc['16']['random_max']:.3f}); random reaches it at k={reach} "
          f"({'-' if reach is None else f'{100 * reach / total:.0f}% of heads'})")
    print(f"{'':17s} random band at 16: zero {row['band16']['zero']:.2f}  mean {row['band16']['mean']:.2f}  "
          f"reverse {row['band16']['reverse']:.2f};  top16 zero {row['top16_closure']['zero']:.2f} mean "
          f"{row['top16_closure']['mean']:.2f} reverse {r16:.2f}")
    print(f"{'':17s} readers: overlap {row['readers_overlap']}/16, depth attr {row['depth_attr16']:.2f} vs mass "
          f"{row['depth_mass16']:.2f};  direct share {row['direct_share']:.2f};  all-head knockout {ko_all:.2f}; "
          f"best mass knockout / all {row['reader_share']:.2f} at k={row['best_mass_k']};  monotone {row['monotone']}")
put("BrModels", len(rows), "d")
# across models: the three whose per-task ratios are stable, and every model for the overlaps
STABLE = [n for n in ("Devstral-Small-2", "Devstral-2", "Qwen3-30B") if n in rows]
if STABLE:
    put("BrRevStableMin", 100 * min(rows[n]["reverse16"] for n in STABLE), ".0f")
    put("BrRevStableMax", 100 * max(rows[n]["reverse16"] for n in STABLE), ".0f")
    put("BrRevRandStableMax", 100 * max(rows[n]["reverse_curve"][16][2] for n in STABLE), ".0f")
    put("BrZeroRandMax", 100 * max(json.load(open(INTERP / n / "ablate_top16.json", encoding="utf-8"))["summary_zero"]
                                   ["random_max"] for n in rows), ".0f")
    put("BrKoAllStableMin", 100 * min(rows[n]["knockout_all"] for n in STABLE), ".0f")
    put("BrKoAllStableMax", 100 * max(rows[n]["knockout_all"] for n in STABLE), ".0f")
    put("BrDirectStableMax", 100 * max(rows[n]["direct_share"] for n in STABLE), ".0f")
    put("BrOverlapMax", max(r["readers_overlap"] for r in rows.values()), "d")
    put("BrDeeperCarriers", sum(r["depth_attr16"] > r["depth_mass16"] for r in rows.values()), "d")
out = ROOT / "results" / "p1" / "paper" / "battery_read.json"
out.write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
print("wrote", out.relative_to(ROOT))
