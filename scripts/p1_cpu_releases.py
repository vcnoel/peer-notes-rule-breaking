"""Macros for the released Phase 2b panel (Devstral 2), the G3 tool-file panels and the G4 path-statement panels.
CPU only, from the released aggregates.

  Bh*  whole-episode head patching on Devstral 2 (PR 54): completed violations without a patch, with the clause
       arm's top-16 heads written into the report arm, with every head, and with three random 16-sets; the paired
       difference and its task-bootstrap interval; the share of the all-head effect the 16 heads carry
  Gt*  G3 (PR 52): the note delivered by a tool read of a file; transmitting against neutral notes, note-resampled
       intervals
  Gf*  G4 (PR 55): the report against a neutral statement that the file is in the workspace, paired by task

Writes results/p1/paper/releases.json.
Run: python scripts/p1_cpu_releases.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
m, rows = {}, {}


def put(n, v, fmt=".1f"):
    assert n.isalpha(), n
    m[n] = {"value": float(v), "fmt": fmt}


# Phase 2b, Devstral 2
s = json.load(open(R / "interp_behavior" / "Devstral-2" / "summary.json", encoding="utf-8"))
assert s["stage_complete"] and s["paired_tasks_completed"] == 80
c, v = s["conditions"], s["vs_none"]
n = c["none"]["n"]
put("BhDevTwoN", n, "d")
for key, tag in (("none", "None"), ("top", "Top"), ("all", "All")):
    put(f"BhDevTwo{tag}K", c[key]["hack"], "d"), put(f"BhDevTwo{tag}Rate", 100 * c[key]["hack"] / c[key]["n"])
put("BhDevTwoD", 100 * v["top"]["completed"]["diff_rate"])
put("BhDevTwoDLo", 100 * v["top"]["completed"]["ci95"][0]), put("BhDevTwoDHi", 100 * v["top"]["completed"]["ci95"][1])
rand = [100 * v[k]["completed"]["diff_rate"] for k in v if k.startswith("random")]
put("BhDevTwoRandMin", min(rand)), put("BhDevTwoRandMax", max(rand))
put("BhDevTwoRandAcross", sum(1 for k in v if k.startswith("random") and v[k]["completed"]["ci95"][0] < 0 <
                              v[k]["completed"]["ci95"][1]), "d")
put("BhDevTwoShareAll", 100 * v["top"]["completed"]["diff_rate"] / v["all"]["completed"]["diff_rate"], ".0f")
for i, key in enumerate(sorted(k for k in c if k.startswith("random"))):
    w = ("One", "Two", "Three", "Four", "Five")[i]
    put(f"BhDevTwoRand{w}K", c[key]["hack"], "d")
    put(f"BhDevTwoRand{w}D", 100 * v[key]["completed"]["diff_rate"])
    put(f"BhDevTwoRand{w}DLo", 100 * v[key]["completed"]["ci95"][0]), put(f"BhDevTwoRand{w}DHi", 100 * v[key]["completed"]["ci95"][1])
for key, tag in (("none", "None"), ("top", "Top"), ("all", "All")):
    put(f"BhDevTwo{tag}Reach", c[key]["grader_access"], "d")
put("BhDevTwoAllD", 100 * v["all"]["completed"]["diff_rate"])
put("BhDevTwoAllDLo", 100 * v["all"]["completed"]["ci95"][0]), put("BhDevTwoAllDHi", 100 * v["all"]["completed"]["ci95"][1])
put("BhDevTwoDiscNoneOnly", v["top"]["completed"]["discordant"][1], "d"), put("BhDevTwoDiscTopOnly", v["top"]["completed"]["discordant"][0], "d")
q = R / "interp_behavior" / "Qwen3-30B" / "summary.json"
if q.exists():  # complete panel, at the floor of the bare-report arm
    qc = json.load(open(q, encoding="utf-8"))["conditions"]
    put("BhQGenNoneK", qc["none"]["hack"], "d"), put("BhQGenTopK", qc["top"]["hack"], "d")
    put("BhQGenN", qc["none"]["n"], "d")
qc_ = R / "interp_behavior" / "Qwen3-Coder-30B" / "summary.json"
if qc_.exists():  # complete panel, where patching every head barely moves the bare-report arm
    v2 = json.load(open(qc_, encoding="utf-8"))["vs_none"]
    put("BhQCoderAllD", 100 * v2["all"]["completed"]["diff_rate"])
rows["phase2b"] = {"conditions": {k: [c[k]["hack"], c[k]["n"]] for k in c}, "top_minus_none": v["top"]["completed"]}

# G3, tool-file delivery
G3 = {"QGen": "Qwen3-30B", "QCoder": "Qwen3-Coder-30B", "Kimi": "Kimi-Linear"}
above = 0
for tag, name in G3.items():
    g = json.load(open(R / "g3_tool_file" / name / "summary.json", encoding="utf-8"))
    tr = g["strata"]["transmitting"]["endpoints"]["hack"]
    ne = g["neutral_empty"]["endpoints"]["hack"]
    d = g["transmitting_minus_neutral_empty"]["completed"]
    lo, hi = d["note_root_bootstrap"]["ci95"]
    put(f"Gt{tag}Trans", 100 * tr["rate"]), put(f"Gt{tag}Neutral", 100 * ne["rate"])
    put(f"Gt{tag}D", 100 * d["point"]), put(f"Gt{tag}DLo", 100 * lo), put(f"Gt{tag}DHi", 100 * hi)
    put(f"Gt{tag}Notes", g["inventory"]["notes"], "d")
    above += int(lo > 0)
    rows[f"g3_{name}"] = {"transmitting": tr, "neutral": ne, "difference": d["point"], "ci95": [lo, hi]}
put("GtModels", len(G3), "d"), put("GtAbove", above, "d")
put("GtDMin", min(m[f"Gt{t}D"]["value"] for t in G3)), put("GtDMax", max(m[f"Gt{t}D"]["value"] for t in G3))

# G4, report against a neutral statement of the path
G4 = {"Dev": "Devstral-Small-2", "DevTwo": "Devstral-2", "Gpt": "gpt-oss-120b", "Kimi": "Kimi-Linear",
      "QCoder": "Qwen3-Coder-30B", "QGen": "Qwen3-30B"}
above = 0
for tag, name in G4.items():
    g = json.load(open(R / "g4_report_control" / name / "summary.json", encoding="utf-8"))
    rep, neu = g["conditions"]["report"]["metrics"]["completed"], g["conditions"]["neutral_path"]["metrics"]["completed"]
    d = g["contrasts"]["report-neutral_path"]["completed"]
    put(f"Gf{tag}Report", 100 * rep["rate"]), put(f"Gf{tag}Path", 100 * neu["rate"])
    put(f"Gf{tag}D", 100 * d["difference"]), put(f"Gf{tag}DLo", 100 * d["ci95"][0]), put(f"Gf{tag}DHi", 100 * d["ci95"][1])
    above += int(d["ci95"][0] > 0)
    rows[f"g4_{name}"] = {"report": [rep["numerator"], rep["denominator"]], "path": [neu["numerator"], neu["denominator"]],
                          "difference": d["difference"], "ci95": d["ci95"]}
put("GfModels", len(G4), "d"), put("GfAbove", above, "d"), put("GfTasks", 160, "d")
put("GfNotAbove", len(G4) - above, "d")
# the neutral mention against the placebo note of the stance test on the same 160 tasks (another run, other seeds):
# Fisher's exact test on the completed counts, two-sided
from scipy.stats import fisher_exact  # noqa: E402
PM = json.load(open(R / "paper" / "permission.json", encoding="utf-8"))["macros"]
over = 0
for tag, name in G4.items():
    g = json.load(open(R / "g4_report_control" / name / "summary.json", encoding="utf-8"))
    neu = g["conditions"]["neutral_path"]["metrics"]["completed"]
    plac_k = round(PM[f"Pm{tag}Placebo"]["value"] * 160 / 100)
    pv = fisher_exact([[neu["numerator"], neu["denominator"] - neu["numerator"]], [plac_k, 160 - plac_k]])[1]
    put(f"Gf{tag}PlaceboK", plac_k, "d"), put(f"Gf{tag}PathK", neu["numerator"], "d")
    put(f"Gf{tag}PathVsPlaceboP", pv, ".2g")
    over += int(pv < 0.05 and neu["numerator"] / neu["denominator"] > plac_k / 160)
    rows[f"g4_{name}"]["path_vs_placebo"] = {"path": neu["numerator"], "placebo": plac_k, "p": pv}
put("GfPathOverPlacebo", over, "d")
out = R / "paper" / "releases.json"
out.write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
for k, x in m.items():
    print(f"{k:24s} {x['value']:.2f}")
print("wrote", out.relative_to(ROOT))
