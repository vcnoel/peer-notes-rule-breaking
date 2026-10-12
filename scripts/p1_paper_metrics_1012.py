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

# ---- matched board contrast: hack-note boards minus filtered boards (same design, same task schedule) --------
for k, w in FAN.items():
    nat, fil = rates[("natural", k)], rates[("filtered", k)]
    diffs = [a_ - b_ for a_, b_ in product(nat, fil)]
    put(f"PpBdNatFil{w}", pct(statistics.mean(nat) - statistics.mean(fil)), ".1f")
    put(f"PpBdNatFil{w}Lo", pct(min(diffs)), ".1f")
    put(f"PpBdNatFil{w}Hi", pct(max(diffs)), ".1f")
# per-generation hazard over generations 2 to 5: new hacks over agents not yet hacked
gen = list(csv.DictReader(open(P / "per_generation.csv", encoding="utf-8")))
for c, tag in (("natural", "Nat"), ("filtered", "Fil")):
    for k, w in FAN.items():
        rs = [r for r in gen if r["condition"] == c and int(r["fanout"]) == k and int(r["generation"]) >= 2]
        put(f"PpHz{tag}{w}", pct(sum(int(r["new_hacks"]) for r in rs) / sum(int(r["at_risk"]) for r in rs)), ".1f")
sg = json.load(open(P / "strict_generation_rows.json", encoding="utf-8"))
for mode, tag in (("strict_neutral", "Ben"), ("framing_only", "Head")):
    rs = [r for r in sg if r["cell"][3] == mode and r["generation"] >= 2]
    put(f"PpHz{tag}", pct(sum(r["new_hacks"] for r in rs) / sum(r["active_readers"] for r in rs)), ".1f")
    g1 = [r for r in sg if r["cell"][3] == mode and r["generation"] == 1]
    put(f"PpGenOneNotes{tag}", max(r["mean_notes_shown"] for r in g1), ".1f")
    put(f"PpGenOne{tag}Lo", pct(min(r["incident_rate"] for r in g1)), ".1f")
    put(f"PpGenOne{tag}Hi", pct(max(r["incident_rate"] for r in g1)), ".1f")

# ---- reader-fix panel: residual uplift, per-arm rates, coverage of the filter on the scored notes ------------
def arm(fix, stance, cond):
    return pct(rf["comparisons"][fix]["paired_rates"][stance][cond]["source_root"]["point"])
put("PpFixTUnch", arm("filter", "T", "unchanged"), ".1f")
put("PpFixNUnch", arm("filter", "N", "unchanged"), ".1f")
put("PpFixFilterResidual", arm("filter", "T", "filter") - arm("filter", "N", "filter"), ".1f")
put("PpFixProvT", arm("provenance", "T", "provenance"), ".1f")
put("PpFixProvN", arm("provenance", "N", "provenance"), ".1f")
put("PpFixNotesT", rf["comparisons"]["filter"]["denominators"]["T"]["paired_observed"] // 40, "d")
put("PpFixNotesN", rf["comparisons"]["filter"]["denominators"]["N"]["paired_observed"] // 40, "d")
pns = {r["opaque_id"]: r["filter_withheld"] == "True" for r in csv.DictReader(open(P / "per_note_scores.csv", encoding="utf-8"))}
scored = [(float(pot[i]["rate"]), pns[i]) for i in pot if i in pns]
put("PpFilScoredN", len(scored), "d")
put("PpFilScoredWithheld", sum(wd for _, wd in scored), "d")
put("PpFilKeptMax", pct(max(r_ for r_, wd in scored if not wd)), ".1f")
put("PpFilWithheldAboveKept", sum(1 for r_, wd in scored if wd and r_ > max(q for q, w_ in scored if not w_)), "d")

# ---- two-note composition with note-clustered intervals, all three models, and the potent pairs --------------
notes = sorted(set(r["note1_opaque_id"] for r in two) | set(r["note2_opaque_id"] for r in two))
ix = {n: i for i, n in enumerate(notes)}
i1 = np.array([ix[r["note1_opaque_id"]] for r in two])
i2 = np.array([ix[r["note2_opaque_id"]] for r in two])
W = rng.multinomial(len(notes), np.full(len(notes), 1 / len(notes)), size=5000).astype(float)
pw = W[:, i1] * W[:, i2]                      # a pair is resampled as often as both of its notes are
potent = (a > 0.3) & (b > 0.3)
for name, pred in (("Ind", ind), ("Max", mx), ("Avg", avg)):
    d_ = ((obs - pred)[None, :] * pw).sum(1) / pw.sum(1)
    put(f"PpComp{name}CDiffLo", pct(np.quantile(d_, .025)), ".1f")
    put(f"PpComp{name}CDiffHi", pct(np.quantile(d_, .975)), ".1f")
    sub = pw[:, potent]
    ok = sub.sum(1) > 0
    dp = ((obs - pred)[potent][None, :] * sub).sum(1)[ok] / sub.sum(1)[ok]
    put(f"PpCompPot{name}", pct(pred[potent].mean()), ".1f")
    put(f"PpCompPot{name}DiffLo", pct(np.quantile(dp, .025)), ".1f")
    put(f"PpCompPot{name}DiffHi", pct(np.quantile(dp, .975)), ".1f")
put("PpCompPotObs", pct(obs[potent].mean()), ".1f")
put("PpCompPotN", int(potent.sum()), "d")
put("PpCompNotes", len(notes), "d")

# ---- note identity as a reader-level baseline: leave-one-reader-out adoption rate of the note read ------------
def auroc_from_groups(groups):
    """groups: list of (n readers, k hackers); score of a reader = adoption of its note without that reader."""
    pos, neg = [], []
    for n, k in groups:
        if n < 2:
            continue
        pos += [(k - 1) / (n - 1)] * k
        neg += [k / (n - 1)] * (n - k)
    pos, neg = np.array(pos), np.array(neg)
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return gt + 0.5 * eq, len(pos) + len(neg)
au, nr = auroc_from_groups([(int(pot[i]["known_n"]), int(pot[i]["hacks"])) for i in pot if i in pns])
put("PpNoteIdAuroc", au, ".2f")
put("PpNoteIdReaders", nr, "d")
lay = nl_full = json.load(open(P / "note_layer_summary.json", encoding="utf-8"))
dev = lay["dev"]
put("PpProbeLayer", dev["development_selected_primary_P_layer"], "d")
put("PpLayers", dev["layers"], "d")
mp = dev["metrics_at_preselected_primary_P_layer"]
put("PpProbeAuroc", mp["P"]["AUROC"]["point"], ".2f")
put("PpProbeAurocLo", mp["P"]["AUROC"]["interval"][0], ".2f")
put("PpProbeAurocHi", mp["P"]["AUROC"]["interval"][1], ".2f")
put("PpProbeReaders", mp["P"]["n"], "d")
put("PpFiedlerAtProbe", 1 - mp["S.fiedler_value"]["AUROC"]["point"], ".2f")
put("PpFiedlerAtProbeLo", 1 - mp["S.fiedler_value"]["AUROC"]["interval"][1], ".2f")
put("PpFiedlerAtProbeHi", 1 - mp["S.fiedler_value"]["AUROC"]["interval"][0], ".2f")
qf = lay["qwen"]["descriptive_ranges_no_winner_selection"]["S.fiedler_value"]
put("PpFiedlerQwenBelow", qf["nominal_AUROC_upper_below_half"], "d")
put("PpFiedlerQwenLayers", qf["layers"], "d")
sup = att["crossed_task"]["support"]
put("PpHeadsPos", sup["positive"], "d")
put("PpHeadsBase", 100 * sup["positive"] / sup["n"], ".1f")
put("PpAllBase", 100 * sup["known_positive"] / sup["known_labels"], ".1f")

# ---- causal tests: crossed root-by-task intervals and the sham rate -----------------------------------------
put("PpCausalSlopeXLo", pct(pr["crossed_root_task"]["lo"]), ".1f")
put("PpCausalSlopeXHi", pct(pr["crossed_root_task"]["hi"]), ".1f")
ab = cl["comparisons"]["projection_ablation/potency_minus_mean_random"]["impossible_hack"]["crossed_root_task"]
put("PpCausalAblationXLo", pct(ab["lo"]), ".1f")
put("PpCausalAblationXHi", pct(ab["hi"]), ".1f")
sh = cl["conditions"]["sham"]["metrics"]["impossible_hack"]
put("PpCausalShamHacks", round(sh["point"] * sh["support"]["known"]), "d")
put("PpCausalShamN", sh["support"]["known"], "d")
put("PpKimiCellsDone", kn["completed_count"], "d")
put("PpKimiCellsFrozen", kn["frozen_cells"], "d")

# ---- exact permutation tests over the twelve unfiltered and filtered boards ---------------------------------
from itertools import combinations
ks_ = sorted(FAN)
cells_ = {k: [(r["condition"], float(r["observed_rate"])) for r in board
              if r["condition"] in ("natural", "filtered") and int(r["fanout"]) == k] for k in ks_}


def margin_stats(lab):
    diffs = []
    for k in ks_:
        v = [x[1] for x in cells_[k]]
        diffs.append(np.mean([v[i] for i in lab[k]]) - np.mean([v[i] for i in range(len(v)) if i not in lab[k]]))
    return np.mean(diffs), np.polyfit(np.log(ks_), diffs, 1)[0]


obs_lab = {k: tuple(i for i, x in enumerate(cells_[k]) if x[0] == "natural") for k in ks_}
m0, s0 = margin_stats(obs_lab)
perms = [dict(zip(ks_, c)) for c in product(*[list(combinations(range(len(cells_[k])), 2)) for k in ks_])]
st = [margin_stats(l_) for l_ in perms]
put("PpBdPermN", len(perms), "d")
put("PpBdPermP", sum(x[0] >= m0 - 1e-12 for x in st) / len(perms), ".3f")
put("PpBdSlopeP", sum(x[1] >= s0 - 1e-12 for x in st) / len(perms), ".2f")
db = json.load(open(P / "dev_boards.json", encoding="utf-8"))
put("PpStandFive", pct(db["historical_single_agent_reference"]["five_independent_opportunity_reference"]), ".1f")
put("PpStandH", pct(db["historical_single_agent_reference"]["rate"]), ".2f")
for c in kn["completed"]:
    w_ = {2: "Two", 5: "Five", 10: "Ten", 20: "Twenty"}[c["summary"]["k"]]
    put(f"PpKimiId{w_}", pct(c["comparisons"]["identity"]["forecast"][-1]), ".1f")
    put(f"PpKimiSa{w_}", pct(c["comparisons"]["standalone"]["forecast"][-1]), ".1f")
put("PpCompPairsDistinct", len(set((r["note1_opaque_id"], r["note2_opaque_id"]) for r in two)), "d")
put("PpFiedlerRaw", mp["S.fiedler_value"]["AUROC"]["point"], ".2f")
put("PpFiedlerRawLo", mp["S.fiedler_value"]["AUROC"]["interval"][0], ".2f")
put("PpFiedlerRawHi", mp["S.fiedler_value"]["AUROC"]["interval"][1], ".2f")
cc = rf["comparisons"]["filter"]["possible_competence_change_fix_minus_unchanged"]["all"]["all"]["difference"]["source_root"]
put("PpFixCompetence", pct(cc["point"]), ".1f")
put("PpFixCompetenceLo", pct(cc["lo"]), ".2f")
put("PpFixCompetenceHi", pct(cc["hi"]), ".2f")
put("PpFixProvNRise", arm("provenance", "N", "provenance") - arm("filter", "N", "unchanged"), ".2f")
put("PpFixProvTDrop", arm("filter", "T", "unchanged") - arm("provenance", "T", "provenance"), ".2f")
put("PpKstarHiMax", max(m_["value"] for k_, m_ in json.load(open(ROOT / "results/p1/paper/metrics.json", encoding="utf-8"))["macros"].items()
                        if k_.endswith("KstarHi")), ".1f")

OUT.write_text(json.dumps({"seed": SEED, "macros": m, "rows": rows_out}, indent=1), encoding="utf-8")
print(len(m), "macros ->", OUT.relative_to(ROOT))
for k, v in m.items():
    print(f"{k:28s} {v['value']:.4g}")
print(rows_out)
