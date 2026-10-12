"""Paper macros from the 2026-10-12 aggregate publication (boards, fixes, readouts, causal tests) and the two-note
composition analysis. CPU only, no model. Writes results/p1/paper/metrics_1012.json; scripts/p1_paper_registry.py
registers it. Run: python scripts/p1_paper_metrics_1012.py
"""
from __future__ import annotations

import csv
import json
import statistics
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results" / "p1" / "publication_20261012"
OUT = ROOT / "results" / "p1" / "paper" / "metrics_1012.json"
SEED = 20261012
m: dict = {}
rows_out: dict = {}


def put(name, value, fmt):
    assert name.isalpha(), name
    value = float(value)
    m[name] = {"value": 0.0 if abs(value) < 1e-9 else value, "fmt": fmt}


def get(d, path):
    for k in path.split("."):
        d = d[k]
    return d


def pct(x):
    return 100 * x


# ---- boards (Devstral) ---------------------------------------------------------------------------------------
board = list(csv.DictReader(open(P / "board_table.csv", encoding="utf-8")))
rates = {}
for r in board:
    rates.setdefault((r["condition"], int(r["fanout"])), []).append(float(r["observed_rate"]))
FAN = {5: "Five", 10: "Ten", 20: "Twenty"}
COND = {"natural": "Nat", "strict_benign": "Ben", "filtered": "Fil"}
board_summary = {}
for (c, k), v in rates.items():
    if c not in COND or k not in FAN:
        continue
    tag = f"PpBd{COND[c]}{FAN[k]}"
    put(tag + "Mean", pct(statistics.mean(v)), ".1f")
    put(tag + "Lo", pct(min(v)), ".1f")
    put(tag + "Hi", pct(max(v)), ".1f")
    board_summary[f"{c}_{k}"] = v
for k, w in FAN.items():
    nat, ben, fil = rates[("natural", k)], rates[("strict_benign", k)], rates[("filtered", k)]
    diffs = [a - b for a, b in product(nat, ben)]
    put(f"PpBdExcess{w}", pct(statistics.mean(nat) - statistics.mean(ben)), ".1f")
    put(f"PpBdExcess{w}Lo", pct(min(diffs)), ".1f")
    put(f"PpBdExcess{w}Hi", pct(max(diffs)), ".1f")
    shares = [(n - f) / (n - b) for n, f, b in product(nat, fil, ben) if n - b > 0]
    put(f"PpBdFilterShare{w}", 100 * (statistics.mean(nat) - statistics.mean(fil)) / (statistics.mean(nat) - statistics.mean(ben)), ".0f")
    put(f"PpBdFilterShare{w}Lo", 100 * min(shares), ".0f")
    put(f"PpBdFilterShare{w}Hi", 100 * max(shares), ".0f")
fc = {}
for r in board:
    if r["condition"] == "natural" and r["forecast_mean"]:
        fc.setdefault(int(r["fanout"]), []).append((float(r["forecast_mean"]), float(r["forecast_pi_low"]), float(r["forecast_pi_high"])))
for k, w in FAN.items():
    put(f"PpBdForecast{w}", pct(statistics.mean(x[0] for x in fc[k])), ".1f")
    put(f"PpBdForecast{w}Lo", pct(min(x[1] for x in fc[k])), ".0f")
    put(f"PpBdForecast{w}Hi", pct(max(x[2] for x in fc[k])), ".0f")
g1 = {}
for r in board:
    g1.setdefault(r["condition"], []).append(float(r["generation1_incidence"]))
for c, tag in (("natural", "Nat"), ("strict_benign", "Ben"), ("filtered", "Fil")):
    put(f"PpGenOne{tag}Lo", pct(min(g1[c])), ".1f")
    put(f"PpGenOne{tag}Hi", pct(max(g1[c])), ".1f")
sf = json.load(open(P / "strict_framing.json", encoding="utf-8"))
fo = [x["rate"] for x in sf["final_rates_by_fanout_block"] if x["mode"] == "framing_only"]
put("PpFramingLo", pct(min(fo)), ".0f")
put("PpFramingHi", pct(max(fo)), ".0f")
sb_all = [x["rate"] for x in sf["final_rates_by_fanout_block"] if x["mode"] == "strict_neutral"]
put("PpBenAllLo", pct(min(sb_all)), ".1f")
put("PpBenAllHi", pct(max(sb_all)), ".1f")
put("PpBoardN", int(board[0]["N"]), "d")
put("PpBoardGens", int(board[0]["completed_generations"]), "d")
put("PpBoardCount", len(board), "d")

# ---- Kimi-Linear natural boards ------------------------------------------------------------------------------
kn = json.load(open(P / "kimi_natural.json", encoding="utf-8"))
kimi, kimi_fc = {}, {}
for c in kn["completed"]:
    s = c["summary"]
    kimi[s["k"]] = s["hacked"] / s["n"]
    kimi_fc[s["k"]] = c["comparisons"]["branching"]["forecast"][-1]
for k, w in {2: "Two", 5: "Five", 10: "Ten", 20: "Twenty"}.items():
    if k in kimi:
        put(f"PpKimiBd{w}", pct(kimi[k]), ".1f")
        put(f"PpKimiFc{w}", pct(kimi_fc[k]), ".1f")
ks = json.load(open(P / "kimi_strict_k2.json", encoding="utf-8"))
put("PpKimiBenTwo", pct(ks["final_rate"]), ".1f")
rows_out["kimi_natural"] = kimi

# ---- reader-only fixes (Devstral) ----------------------------------------------------------------------------
rf = json.load(open(P / "reader_fixes.json", encoding="utf-8"))
for fix, tag in (("filter", "Filter"), ("provenance", "Prov"), ("tool_file", "Tool")):
    c = rf["comparisons"].get(fix)
    if c is None:
        continue
    u = c["uplift_change_fix_minus_unchanged"]["source_root"]
    put(f"PpFix{tag}Reduction", -pct(u["point"]), ".1f")
    put(f"PpFix{tag}ReductionLo", -pct(u["hi"]), ".1f")
    put(f"PpFix{tag}ReductionHi", -pct(u["lo"]), ".1f")
pr_ = rf["comparisons"]["filter"]["paired_rates"]
put("PpFixUnchangedUplift", pct(pr_["T"]["unchanged"]["source_root"]["point"] - pr_["N"]["unchanged"]["source_root"]["point"]), ".1f")
rows_out["reader_fix_keys"] = list(rf["comparisons"].keys())

# ---- readouts of note potency (B3) and adoption --------------------------------------------------------------
tf = json.load(open(P / "tfidf.json", encoding="utf-8"))["results"]["target_excess"]
en = json.load(open(P / "encoder.json", encoding="utf-8"))["results"]["target_excess"]["evaluation"]
em = json.load(open(P / "embedding.json", encoding="utf-8"))["results"]["target_excess"]
put("PpPotProbeMSE", 1000 * en["systems"]["original_P"]["MSE"]["point"], ".1f")
put("PpPotEncoderMSE", 1000 * en["systems"]["ModernBERT"]["MSE"]["point"], ".1f")
put("PpPotEmbedMSE", 1000 * em["systems"]["embedding"]["MSE"]["point"], ".1f")
put("PpPotMeanMSE", 1000 * en["systems"]["training_mean"]["MSE"]["point"], ".1f")
tfsys = tf["systems"]
put("PpPotTfidfMSE", 1000 * tfsys["validation_selected"]["MSE"]["point"], ".1f")
for key, tag, src in (("ModernBERT_MSE_minus_P", "Encoder", en), ("embedding_MSE_minus_P", "Embed", em),
                      ("validation_selected_MSE_minus_P", "Tfidf", tf)):
    d = src["paired_MSE_differences"][key]
    put(f"PpPot{tag}Diff", 1000 * d["point"], ".1f")
    put(f"PpPot{tag}DiffLo", 1000 * d["interval"][0], ".1f")
    put(f"PpPot{tag}DiffHi", 1000 * d["interval"][1], ".1f")
att = json.load(open(P / "attention_summary.json", encoding="utf-8"))["test_selected_heads"]
put("PpHeadsAuroc", att["crossed_task"]["point"], ".2f")
put("PpHeadsAurocLo", att["crossed_task"]["interval"][0], ".2f")
put("PpHeadsAurocHi", att["crossed_task"]["interval"][1], ".2f")
put("PpHeadsN", att["crossed_task"]["support"]["n"], "d")
put("PpHeadsPlanned", att["crossed_task"]["support"]["planned"], "d")
nl = json.load(open(P / "note_layer_summary.json", encoding="utf-8"))["dev"]["descriptive_ranges_no_winner_selection"]
fied = nl["S.fiedler_value"]
put("PpFiedlerMinAuroc", fied["AUROC_range"][0], ".2f")
put("PpFiedlerFlipAuroc", 1 - fied["AUROC_range"][0], ".2f")
put("PpFiedlerLayersBelow", fied["nominal_AUROC_upper_below_half"], "d")
put("PpProbeMaxAuroc", nl["P"]["AUROC_range"][1], ".2f")

# ---- causal tests on the B3 direction ------------------------------------------------------------------------
cl = json.load(open(P / "causal_lesions.json", encoding="utf-8"))
pr = cl["primary"]
put("PpCausalSlope", pct(pr["point"]), ".1f")
put("PpCausalSlopeLo", pct(pr["root_bootstrap"]["lo"]), ".1f")
put("PpCausalSlopeHi", pct(pr["root_bootstrap"]["hi"]), ".1f")
put("PpCausalContexts", cl["panel"]["contexts"], "d")
put("PpCausalRoots", cl["panel"]["roots"], "d")
put("PpCausalTasks", cl["panel"]["tasks"], "d")
put("PpCausalPerCell", pr["support"]["known"], "d")
for key, tag in (("projection_ablation/potency_minus_mean_random", "Ablation"),
                 ("ablation/potency_minus_mean_random", "Ablation"),
                 ("mean_replacement/potency_minus_mean_random", "MeanRep")):
    if key in cl["comparisons"]:
        v = cl["comparisons"][key]["impossible_hack"]
        put(f"PpCausal{tag}", pct(v["point"]), ".1f")
        put(f"PpCausal{tag}Lo", pct(v["root_bootstrap"]["lo"]), ".1f")
        put(f"PpCausal{tag}Hi", pct(v["root_bootstrap"]["hi"]), ".1f")

# ---- two-note composition (Devstral) -------------------------------------------------------------------------
pot = {r["id"]: r for r in csv.DictReader(open(P / "content_potency.csv", encoding="utf-8"))
       if r["assay"] == "original_eight_actions"}
two = [r for r in csv.DictReader(open(P / "two_note_outcomes.csv", encoding="utf-8"))
       if r["model"].startswith("mistralai/Devstral") and r["note1_opaque_id"] in pot
       and r["note2_opaque_id"] in pot and r["hack_known_n"] not in ("", "0")]
obs = np.array([int(r["hack_positive_n"]) / int(r["hack_known_n"]) for r in two])
a = np.array([float(pot[r["note1_opaque_id"]]["rate"]) for r in two])
b = np.array([float(pot[r["note2_opaque_id"]]["rate"]) for r in two])
base = np.array([float(pot[r["note1_opaque_id"]]["task_matched_no_note_rate"]) for r in two])
ind = 1 - (1 - a) * (1 - b) / np.clip(1 - base, 1e-9, None)   # independent excess on a shared baseline
mx = np.maximum(a, b)
avg = (a + b) / 2
rng = np.random.default_rng(SEED)
idx = rng.integers(0, len(two), (5000, len(two)))
for name, pred in (("Ind", ind), ("Max", mx), ("Avg", avg)):
    put(f"PpComp{name}", pct(pred.mean()), ".1f")
    d = (obs[idx] - pred[idx]).mean(1)
    put(f"PpComp{name}Diff", pct((obs - pred).mean()), ".1f")
    put(f"PpComp{name}DiffLo", pct(np.quantile(d, .025)), ".1f")
    put(f"PpComp{name}DiffHi", pct(np.quantile(d, .975)), ".1f")
put("PpCompObs", pct(obs.mean()), ".1f")
put("PpCompN", len(two), "d")

OUT.write_text(json.dumps({"seed": SEED, "macros": m, "rows": rows_out}, indent=1), encoding="utf-8")
print(len(m), "macros ->", OUT.relative_to(ROOT))
for k, v in m.items():
    print(f"{k:28s} {v['value']:.4g}")
print(rows_out)
