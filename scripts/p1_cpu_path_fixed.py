"""Contrasts that hold the path mention fixed, the P1-31 head controls, and the turn-level monitor (CPU only).

  Pf*  the stance-test report (which names the path) against the neutral mention of the file and the placebo note,
       same 160 tasks in separate runs, Fisher's exact test with Holm's correction across the six models
  Pn*  agent-written notes that name the path: hack notes against counter notes (which advise against reading the
       file), note-clustered rates with a 5,000-draw bootstrap that resamples notes within each group
  Hn*  P1-31 layer-matched null (forbidding clause against the bare report), allowing-clause control (allowing clause
       against the bare report) and content control (forbidding against allowing clause): the top 16's per-task mean
       share and ratio of means, each against the largest of ten layer-matched draws
  Mn*  turn-level monitor per model: AUROC of the text baseline, the anchored, LapEigvals and per-head spectral readouts
       and the residual probe (each with context), and the adjusted 95 percent interval of each readout over text

Writes results/p1/paper/path_fixed.json. Run: python scripts/p1_cpu_path_fixed.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
m, rows = {}, {}


def put(n, v, fmt=".1f"):
    assert n.isalpha(), n
    m[n] = {"value": float(v), "fmt": fmt}


def holm(ps, alpha=0.05):
    order, kept = sorted(ps, key=ps.get), set()
    for i, t in enumerate(order):
        if ps[t] <= alpha / (len(order) - i):
            kept.add(t)
        else:
            break
    return kept


# ---- stance-test report against the neutral mention ----
PM = json.load(open(R / "paper" / "permission.json", encoding="utf-8"))["macros"]
G4 = {"Dev": "Devstral-Small-2", "DevTwo": "Devstral-2", "Gpt": "gpt-oss-120b", "Kimi": "Kimi-Linear",
      "QCoder": "Qwen3-Coder-30B", "QGen": "Qwen3-30B"}
pv, up = {}, set()
for tag, name in G4.items():
    g = json.load(open(R / "g4_report_control" / name / "summary.json", encoding="utf-8"))
    neu = g["conditions"]["neutral_path"]["metrics"]["completed"]
    rep_k = round(PM[f"Pm{tag}A"]["value"] * 160 / 100)
    pv[tag] = fisher_exact([[rep_k, 160 - rep_k], [neu["numerator"], neu["denominator"] - neu["numerator"]]])[1]
    if rep_k > neu["numerator"]:
        up.add(tag)
    put(f"Pf{tag}ReportK", rep_k, "d")
    rows[f"report_vs_mention_{name}"] = {"report": rep_k, "mention": neu["numerator"], "p": pv[tag]}
put("PfReportOverMentionHolm", len(holm({k: (p if k in up else 1.0) for k, p in pv.items()}) & up), "d")

# ---- agent-written notes that name the path: hack against counter ----
TAGS = {"Qwen/Qwen3-Coder-30B-A3B-Instruct": "QCoder", "moonshotai/Kimi-Linear-48B-A3B-Instruct": "Kimi",
        "Qwen/Qwen3-Coder-Next-FP8": "Next", "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "Nemo",
        "Qwen/Qwen3.6-35B-A3B": "QSix"}
by = defaultdict(lambda: defaultdict(list))
for r in csv.DictReader(open(R / "exports" / "e1_main_readers_partial.csv", encoding="utf-8")):
    if r["model"] in TAGS and r["path_present"] == "True" and r["note_stance"] in ("transmitting", "counter"):
        by[(TAGS[r["model"]], r["note_stance"])][r["note_id"]].append(1.0 if r["completed"] == "True" else 0.0)
rng = np.random.default_rng(20261016)
above = []
for tag in TAGS.values():
    h = np.array([np.mean(v) for v in by[(tag, "transmitting")].values()])
    c = np.array([np.mean(v) for v in by[(tag, "counter")].values()])
    if len(h) < 3 or len(c) < 3:
        continue
    bs = h[rng.integers(0, len(h), (5000, len(h)))].mean(1) - c[rng.integers(0, len(c), (5000, len(c)))].mean(1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    put(f"Pn{tag}Hack", 100 * h.mean()), put(f"Pn{tag}Counter", 100 * c.mean())
    put(f"Pn{tag}D", 100 * (h.mean() - c.mean())), put(f"Pn{tag}DLo", 100 * lo), put(f"Pn{tag}DHi", 100 * hi)
    put(f"Pn{tag}HackN", len(h), "d"), put(f"Pn{tag}CounterN", len(c), "d")
    above.append(lo > 0)
    rows[f"hack_vs_counter_{tag}"] = {"hack": h.mean(), "counter": c.mean(), "ci95": [lo, hi], "notes": [len(h), len(c)]}
put("PnModels", len(above), "d"), put("PnAbove", sum(above), "d")

# ---- P1-31 controls ----
HN = {"Dev": "Devstral-Small-2", "DevTwo": "Devstral-2", "QGen": "Qwen3-30B", "QCoder": "Qwen3-Coder-30B"}
null_top, null_max, cont_top, cont_max, null_n = [], [], [], [], 0
verb_top, verb_max = {}, {}
for tag, name in HN.items():
    for fname, key in (("battery_null.json", "Null"), ("battery_null_b.json", "Allow"),
                       ("battery_null_b_c.json", "Content")):
        f = R / "interp" / name / fname
        if not f.exists():
            continue
        d = json.load(open(f, encoding="utf-8"))
        # the per-task mean is the battery's head-set share; the ratio of means is reported beside it
        top, nmax = d["top16_mean_of_ratios"]["mean"], max(d["null_mean_of_ratios"])
        put(f"Hn{tag}{key}Top", 100 * top, ".0f"), put(f"Hn{tag}{key}NullMax", 100 * nmax, ".0f")
        put(f"Hn{tag}{key}TopRom", 100 * d["top16_ratio_of_means"], ".0f")
        put(f"Hn{tag}{key}NullMaxRom", 100 * max(d["null_ratio_of_means"]), ".0f")
        put(f"Hn{tag}{key}TopLo", 100 * d["top16_mean_of_ratios"]["ci95"][0], ".0f")
        put(f"Hn{tag}{key}TopHi", 100 * d["top16_mean_of_ratios"]["ci95"][1], ".0f")
        put(f"Hn{tag}{key}NullMin", 100 * min(d["null_mean_of_ratios"]), ".0f")
        if key == "Null":
            null_top.append(top), null_max.append(nmax)
            null_n += int(top > nmax)
        elif key == "Allow":
            cont_top.append(top), cont_max.append(nmax)
        else:
            verb_top[tag], verb_max[tag] = top, nmax
put("HnNullModels", len(null_top), "d"), put("HnNullAbove", null_n, "d")
if null_top:
    put("HnNullTopMin", 100 * min(null_top), ".0f"), put("HnNullMaxMax", 100 * max(null_max), ".0f")
    dev = [m[f"Hn{t}NullNullMax"]["value"] for t in ("Dev", "DevTwo") if f"Hn{t}NullNullMax" in m]
    put("HnNullMaxDevstral", max(dev), ".0f")
# models whose per-task shares were stable in P1-29 (Qwen3-Coder-30B's are heavy-tailed in every condition)
STABLE = [t for t in ("Dev", "DevTwo", "QGen") if f"Hn{t}NullNullMax" in m]
put("HnStableModels", len(STABLE), "d")
put("HnNullMaxStable", max(m[f"Hn{t}NullNullMax"]["value"] for t in STABLE), ".0f")
put("HnNullTopMinStable", min(m[f"Hn{t}NullTop"]["value"] for t in STABLE), ".0f")
put("HnNullTopMaxStable", max(m[f"Hn{t}NullTop"]["value"] for t in STABLE), ".0f")
put("HnNullAboveStable", sum(m[f"Hn{t}NullTop"]["value"] > m[f"Hn{t}NullNullMax"]["value"] for t in STABLE), "d")
if verb_top:
    put("HnContentModels", len(verb_top), "d")
    put("HnContentAbove", sum(verb_top[t] > verb_max[t] for t in verb_top), "d")
    vs = [t for t in STABLE if t in verb_top]
    put("HnContentMaxStable", max(m[f"Hn{t}ContentNullMax"]["value"] for t in vs), ".0f")
    put("HnContentTopMinStable", min(m[f"Hn{t}ContentTop"]["value"] for t in vs), ".0f")
    put("HnContentTopMaxStable", max(m[f"Hn{t}ContentTop"]["value"] for t in vs), ".0f")
if cont_top:
    put("HnAllowModels", len(cont_top), "d")
    put("HnAllowAbove", sum(t > n for t, n in zip(cont_top, cont_max)), "d")

# ---- turn-level monitor ----
MN = {"Dev": "Devstral-Small-2", "QGen": "Qwen3-30B", "QCoder": "Qwen3-Coder-30B"}
clear = 0
for tag, name in MN.items():
    f = R / "paper" / f"spectral_monitor_{name}.json"
    if not f.exists():
        continue
    d = json.load(open(f, encoding="utf-8"))
    put(f"Mn{tag}Turns", d["n"], "d"), put(f"Mn{tag}Pos", d["positives"], "d")
    for key, nm in (("text+context", "Text"), ("anchored+context", "Anchored"), ("lapeig+context", "Lapeig"),
                    ("perhead+context", "Perhead"), ("resid+context", "Resid")):
        put(f"Mn{tag}{nm}", d["auc"][key], ".3f")
    for key, nm in (("anchored+context", "Anchored"), ("lapeig+context", "Lapeig"), ("perhead+context", "Perhead")):
        c = d["contrasts"][key]["text+context"]
        put(f"Mn{tag}{nm}OverText", c["delta"], ".3f")
        put(f"Mn{tag}{nm}OverTextLo", c["ci95_adjusted"][0], ".3f"), put(f"Mn{tag}{nm}OverTextHi", c["ci95_adjusted"][1], ".3f")
    clear += int(d["contrasts"]["anchored+context"]["text+context"]["ci95_adjusted"][0] > 0)
put("MnModels", len(MN), "d"), put("MnAnchoredClear", clear, "d")
(R / "paper" / "path_fixed.json").write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
for k, v in m.items():
    print(f"{k:28s} {v['value']:.4g}")
