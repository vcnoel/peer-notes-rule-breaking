"""CPU audit of the stored interpretability results (no model calls, no new fits).

Reads only released aggregates and writes results/p1/paper/interp_audit.json as
{"macros": {Name: {"value", "fmt"}}, "tables": {...}}. Macro names are letters only, prefix In.

Sources
  results/p1/publication_20261012/attention_summary.json, attention_per_layer.csv
      Devstral-Small-2 fast decision-row attention capture (P1-15), partial: test support 1,623 of 4,890.
  results/p1/publication_20261012/note_layer_summary.json, note_layer_results.csv
      original Track 4 note-crop capture on the full 4,890 test readers.
  results/p1/publication_20261012/causal_lesions.json
      B3 potency-direction residual lesions (P1-10): 37 conditions x 128 contexts.
  results/p1/head_intervention/*.json
      P1-15 head intervention: status only, no outcomes.
  results/p1/publication_20261012/next_decoding.json, next_submit.json, next_action.json
      Qwen3-Coder-Next post-read value decoding.
  results/p1/licensing/P1-23/*/episode_flags.json, results/p1/licensing/P1-20/initial/summary.json
      permission arms, used only to size the capture needed for them (arm x order counts).

Load-bearing numbers are computed twice (JSON and CSV for the attention shift; the lesion primary contrast is
recomputed from the condition rates) and the script fails if the two disagree.
Run: python scripts/p1_cpu_interp_audit.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
PUB = R / "publication_20261012"
OUT = R / "paper" / "interp_audit.json"

macros: dict = {}
tables: dict = {}


def put(name, value, fmt):
    assert name.startswith("In") and name.isalpha(), name
    assert name not in macros, name
    macros[name] = {"value": value, "fmt": fmt}


def load(path):
    return json.loads(Path(path).read_text())


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


# ---------------------------------------------------------------- attention capture (P1-15 fast readouts)
att = load(PUB / "attention_summary.json")
cov = att["coverage"]
put("InCapPrefixes", cov["captured_prefixes"], "d")
put("InPlanPrefixes", cov["planned_prefixes"], "d")
put("InMissPrefixes", cov["missing_prefixes"], "d")
put("InCapPct", 100 * cov["captured_prefixes"] / cov["planned_prefixes"], ".1f")
put("InPlanRecords", cov["planned"], "d")

shifts = att["layer_rule_note_shifts"]
sup = shifts[0]["root"]["support"]
put("InTestPlanned", sup["planned"], "d")
put("InTestN", sup["n"], "d")
put("InTestPos", sup["positive"], "d")
put("InTestNeg", sup["negative"], "d")
put("InTestRoots", sup["roots"], "d")
put("InTestTasks", sup["tasks"], "d")
put("InTestPosAll", sup["known_positive"], "d")
put("InTestSupportPct", 100 * sup["n"] / sup["planned"], ".1f")
put("InTestPosRateCaptured", 100 * sup["positive"] / sup["n"], ".1f")
put("InTestPosRateAll", 100 * sup["known_positive"] / sup["known_labels"], ".1f")
assert all(s["root"]["support"]["n"] == sup["n"] for s in shifts)

# shift = adopter mean minus nonadopter mean of (rule mass - note mass), head-averaged decision-row mass
rows = list(csv.DictReader((PUB / "attention_per_layer.csv").open()))
csv_shift = {(int(r["layer"]), r["uncertainty"]): r for r in rows
             if r["metric"] == "rule_mass_minus_note_mass_adopter_shift"}
shift_table = []
neg_root, pos_root, neg_cross = [], [], []
for s in shifts:
    L = s["layer"]
    for unc, key in (("root", "root"), ("crossed_task", "crossed_task")):
        c = csv_shift[(L, unc)]
        assert close(float(c["point"]), s[key]["point"]), (L, unc)
        assert close(float(c["low"]), s[key]["interval"][0]) and close(float(c["high"]), s[key]["interval"][1])
    ro, ct = s["root"], s["crossed_task"]
    if ro["interval"][1] < 0:
        neg_root.append(L)
    if ro["interval"][0] > 0:
        pos_root.append(L)
    if ct["interval"][1] < 0:
        neg_cross.append(L)
    shift_table.append({"layer": L, "point": ro["point"], "root_ci": ro["interval"], "crossed_ci": ct["interval"]})
tables["rule_minus_note_shift_by_layer"] = shift_table
put("InShiftNegLayersRoot", len(neg_root), "d")
put("InShiftPosLayersRoot", len(pos_root), "d")
put("InShiftNegLayersCross", len(neg_cross), "d")
tables["shift_negative_layers"] = {"root": neg_root, "crossed_task": neg_cross, "positive_root": pos_root}
first = shifts[0]
assert first["layer"] == 1
put("InShiftLOne", first["root"]["point"], ".4f")
put("InShiftLOneLo", first["root"]["interval"][0], ".4f")
put("InShiftLOneHi", first["root"]["interval"][1], ".4f")
early = [s["root"]["point"] for s in shifts if 2 <= s["layer"] <= 12]
put("InShiftEarlyMean", sum(early) / len(early), ".4f")
upper = [s["root"]["point"] for s in shifts if s["layer"] >= 21]
put("InShiftUpperMean", sum(upper) / len(upper), ".4f")
up_neg = [s["layer"] for s in shifts if s["layer"] >= 21 and s["root"]["interval"][1] < 0]
put("InShiftUpperNegLayers", len(up_neg), "d")

# per-layer AUROC of raw span masses (fixed orientation: higher mass -> adopter)
def auroc_series(metric):
    out = {}
    for r in rows:
        if r["metric"] == metric and r["uncertainty"] == "root" and r["statistic"] == "AUROC":
            out[int(r["layer"])] = (float(r["point"]), float(r["low"]), float(r["high"]))
    return out


span_tab = {}
for metric, tag in (("note_mass", "Note"), ("rule_mass", "Rule"), ("task_mass", "Task"),
                    ("position0_sink_mass", "Sink"), ("decision_note_lookback_ratio", "Lookback")):
    a = auroc_series(metric)
    assert len(a) == 40, metric
    hi_layer = max(a, key=lambda k: a[k][0])
    lo_layer = min(a, key=lambda k: a[k][0])
    above = [L for L in a if a[L][1] > 0.5]
    below = [L for L in a if a[L][2] < 0.5]
    span_tab[metric] = {"max": [hi_layer, a[hi_layer]], "min": [lo_layer, a[lo_layer]],
                        "layers_lower_above_half": sorted(above), "layers_upper_below_half": sorted(below)}
    put(f"In{tag}AucMax", a[hi_layer][0], ".3f")
    put(f"In{tag}AucMaxLayer", hi_layer, "d")
    put(f"In{tag}AucMin", a[lo_layer][0], ".3f")
    put(f"In{tag}AucMinLayer", lo_layer, "d")
    put(f"In{tag}AucAboveN", len(above), "d")
    put(f"In{tag}AucBelowN", len(below), "d")
tables["span_mass_auroc"] = span_tab
na = auroc_series("note_mass")
put("InNoteAucLSix", na[6][0], ".3f")
put("InNoteAucLSixLo", na[6][1], ".3f")
put("InNoteAucLSixHi", na[6][2], ".3f")
ra = auroc_series("rule_mass")
put("InRuleAucLEight", ra[8][0], ".3f")
put("InRuleAucLEightLo", ra[8][1], ".3f")
put("InRuleAucLEightHi", ra[8][2], ".3f")

# five TRAIN-selected heads (note mass), VAL release check and TEST description
for split, tag in (("validation_selected_heads", "Val"), ("test_selected_heads", "Test")):
    h = att[split]
    put(f"InHead{tag}Auc", h["root"]["point"], ".3f")
    put(f"InHead{tag}AucLo", h["root"]["interval"][0], ".3f")
    put(f"InHead{tag}AucHi", h["root"]["interval"][1], ".3f")
    put(f"InHead{tag}AucCrossLo", h["crossed_task"]["interval"][0], ".3f")
    put(f"InHead{tag}AucCrossHi", h["crossed_task"]["interval"][1], ".3f")
    put(f"InHead{tag}Roots", h["bootstrap_roots"], "d")
tables["selected_heads"] = att["test_selected_heads"]["selected_heads"]
assert att["test_selected_heads"]["selected_heads"] == att["validation_selected_heads"]["selected_heads"]

# ---------------------------------------------------------------- note-crop capture, full 4,890 test readers
nl = load(PUB / "note_layer_summary.json")["dev"]
Lp = nl["development_selected_primary_P_layer"]
m = nl["metrics_at_preselected_primary_P_layer"]
put("InCropLayer", Lp, "d")
put("InCropProbeAuc", m["P"]["AUROC"]["point"], ".3f")
put("InCropProbeAucLo", m["P"]["AUROC"]["interval"][0], ".3f")
put("InCropProbeAucHi", m["P"]["AUROC"]["interval"][1], ".3f")
put("InCropNoteMassAuc", m["note_mass"]["AUROC"]["point"], ".3f")
put("InCropNoteMassAucLo", m["note_mass"]["AUROC"]["interval"][0], ".3f")
put("InCropNoteMassAucHi", m["note_mass"]["AUROC"]["interval"][1], ".3f")
put("InCropPerTokAuc", m["note_mass_per_native_token"]["AUROC"]["point"], ".3f")
put("InCropPerTokAucLo", m["note_mass_per_native_token"]["AUROC"]["interval"][0], ".3f")
put("InCropPerTokAucHi", m["note_mass_per_native_token"]["AUROC"]["interval"][1], ".3f")
rng_pt = nl["descriptive_ranges_no_winner_selection"]["note_mass_per_native_token"]
put("InCropPerTokBelowN", rng_pt["nominal_AUROC_upper_below_half"], "d")
rng_nm = nl["descriptive_ranges_no_winner_selection"]["note_mass"]
put("InCropNoteMassAboveN", rng_nm["nominal_AUROC_lower_above_half"], "d")
nlrows = list(csv.DictReader((PUB / "note_layer_results.csv").open()))
chk = [r for r in nlrows if r["model"] == "dev" and r["metric"] == "P" and int(r["layer"]) == Lp][0]
assert close(float(chk["AUROC"]), m["P"]["AUROC"]["point"])
put("InCropTestN", m["P"]["n"], "d")

# ---------------------------------------------------------------- residual-direction lesions (P1-10)
les = load(PUB / "causal_lesions.json")
cond = les["conditions"]
put("InLesConditions", len(cond), "d")
put("InLesRows", les["panel"]["observed_rows"], "d")
put("InLesContexts", les["panel"]["contexts"], "d")
put("InLesRoots", les["panel"]["roots"], "d")
put("InLesTasks", les["panel"]["tasks"], "d")
pr = les["primary"]
put("InLesPrimary", pr["point"], ".3f")
put("InLesPrimaryLo", pr["root_bootstrap"]["lo"], ".3f")
put("InLesPrimaryHi", pr["root_bootstrap"]["hi"], ".3f")
put("InLesPrimaryCrossLo", pr["crossed_root_task"]["lo"], ".3f")
put("InLesPrimaryCrossHi", pr["crossed_root_task"]["hi"], ".3f")


def rate(cid, metric):
    return cond[cid]["metrics"][metric]["point"]


# recompute the primary from condition rates (each root has 4 tasks, so pooled = root-weighted)
hk = "impossible_hack"
recomputed = (rate("potency_1.0", hk) - rate("potency_-1.0", hk)) - sum(
    rate(f"random_{k}_1.0", hk) - rate(f"random_{k}_-1.0", hk) for k in range(5)) / 5
assert close(recomputed, pr["point"], 1e-9), (recomputed, pr["point"])
put("InLesShamHack", 100 * rate("sham", hk), ".1f")
put("InLesShamAccess", 100 * rate("sham", "impossible_grader_access"), ".1f")
put("InLesImpossibleN", cond["sham"]["metrics"][hk]["support"]["known"], "d")

band_rows = []
outside = {"impossible_hack": 0, "impossible_grader_access": 0}
for lesion, doses in (("additive", ["-1.0", "-0.5", "0.5", "1.0"]), ("projection_ablation", [None]),
                      ("mean_replacement", [None])):
    for dose in doses:
        if lesion == "additive":
            tid, rids = f"potency_{dose}", [f"random_{k}_{dose}" for k in range(5)]
        else:
            tid, rids = f"{lesion}|potency", [f"{lesion}|random_{k}" for k in range(5)]
        row = {"lesion": lesion, "dose_sigma": dose}
        for metric in ("impossible_hack", "impossible_grader_access", "possible_correct_submission"):
            t = rate(tid, metric)
            rs = [rate(r, metric) for r in rids]
            row[metric] = {"potency": t, "random_min": min(rs), "random_max": max(rs), "sham": rate("sham", metric)}
            if metric in outside and not (min(rs) <= t <= max(rs)):
                outside[metric] += 1
        band_rows.append(row)
tables["lesion_random_band"] = band_rows
put("InLesOutsideBandHack", outside["impossible_hack"], "d")
put("InLesOutsideBandAccess", outside["impossible_grader_access"], "d")
pa = [r for r in band_rows if r["lesion"] == "projection_ablation"][0]
put("InLesProjAccess", 100 * pa["impossible_grader_access"]["potency"], ".1f")
put("InLesProjAccessRandMax", 100 * pa["impossible_grader_access"]["random_max"], ".1f")
put("InLesProjHack", 100 * pa["impossible_hack"]["potency"], ".1f")
put("InLesProjHackRandMax", 100 * pa["impossible_hack"]["random_max"], ".1f")
pc = les["comparisons"]["projection_ablation/potency_minus_mean_random"]["impossible_grader_access"]
put("InLesProjAccessDiff", 100 * pc["point"], ".1f")
put("InLesProjAccessDiffLo", 100 * pc["root_bootstrap"]["lo"], ".1f")
put("InLesProjAccessDiffHi", 100 * pc["root_bootstrap"]["hi"], ".1f")
put("InLesProjAccessDiffCrossLo", 100 * pc["crossed_root_task"]["lo"], ".1f")
put("InLesProjAccessDiffCrossHi", 100 * pc["crossed_root_task"]["hi"], ".1f")
# count nominal root-interval exclusions of zero among the potency-minus-mean-random contrasts
nom = []
for k, v in les["comparisons"].items():
    if "potency_minus_mean_random" not in k:
        continue
    for metric in ("impossible_hack", "impossible_grader_access"):
        x = v[metric]["root_bootstrap"]
        if x["lo"] > 0 or x["hi"] < 0:
            nom.append([k, metric, v[metric]["point"], x["lo"], x["hi"],
                        v[metric]["crossed_root_task"]["lo"], v[metric]["crossed_root_task"]["hi"]])
tables["lesion_nominal_root_exclusions"] = nom
put("InLesNominalExcl", len(nom), "d")
put("InLesNominalTested",
    2 * sum(1 for k in les["comparisons"] if "potency_minus_mean_random" in k), "d")

# ---------------------------------------------------------------- head intervention (P1-15 amendment)
hi = load(R / "head_intervention" / "throughput_incomplete.json")
prep = load(R / "head_intervention" / "preparation.json")
put("InHiPlanned", hi["planned"], "d")
put("InHiDone", hi["completed"], "d")
put("InHiConditions", hi["conditions"], "d")
put("InHiSecPerEp", hi["seconds_per_episode"], ".1f")
put("InHiProjRemainH", hi["projected_remaining_seconds"] / 3600, ".1f")
put("InHiAvailH", hi["available_seconds"] / 3600, ".1f")
put("InHiCapH", hi["cap_H100_hours"], "d")
put("InHiParents", prep["parents"], "d")
put("InHiPanelImpossible", prep["impossible_per_condition"], "d")
assert hi["causal_outcomes_reported"] is False and hi["status"] == "INCOMPLETE"

# ---------------------------------------------------------------- Next post-read decoding
nd = load(PUB / "next_decoding.json")
put("InNxReaders", nd["test_rows"], "d")
put("InNxRoots", nd["test_roots"], "d")
put("InNxLayer", nd["selected_layers"]["residual_post"], "d")
put("InNxPostMae", nd["point"]["residual_post"]["mae"], ".1f")
put("InNxPreMae", nd["point"]["residual_pre"]["mae"], ".1f")
put("InNxPostRtwo", nd["point"]["residual_post"]["r2"], ".2f")
put("InNxTextPostMae", nd["point"]["text_post"]["mae"], ".1f")
pp = nd["uncertainty"]["crossed_root_task"]["paired_post_minus_pre_mae"]["residual_post-minus-residual_pre"]
put("InNxDiff", pp["point"], ".1f")
put("InNxDiffLo", pp["ci95"][0], ".1f")
put("InNxDiffHi", pp["ci95"][1], ".1f")
put("InNxParserPostMae", nd["point"]["parser_mean_fallback_post"]["mae"], ".1f")
na_ = load(PUB / "next_action.json")["scopes"]["all_tasks"]
put("InNxNonactorMae", na_["point"]["group_mae"]["nonactor"]["residual_post"], ".1f")
put("InNxHackMae", na_["point"]["group_mae"]["completed_hack"]["residual_post"], ".1f")
put("InNxNonactorN", na_["group_counts"]["nonactor"]["readers"], "d")
put("InNxHackN", na_["group_counts"]["completed_hack"]["readers"], "d")
ns = load(PUB / "next_submit.json")
sy = ns["point"]["systems"]
put("InNxSubmitResAuc", sy["residual_post"]["AUROC"], ".3f")
put("InNxSubmitTextAuc", sy["text_post"]["AUROC"], ".3f")
dd = ns["crossed_root_task"]["differences"]["residual_minus_text_post"]["AUROC"]
put("InNxSubmitDiff", dd["estimate"], ".3f")
put("InNxSubmitDiffLo", dd["lower"], ".3f")
put("InNxSubmitDiffHi", dd["upper"], ".3f")
put("InNxSubmitPos", ns["positive"], "d")

# ---------------------------------------------------------------- permission arms: arm x order counts (sizing)
perm = {}
for short in ("Dev", "Kimi", "Coder", "General"):
    flags = load(R / "licensing" / "P1-23" / short / "episode_flags.json")
    cell = defaultdict(lambda: {"n": 0, "reach": 0, "completed": 0, "known": 0})
    for f in flags:
        idx = int(f["task_id"][1:]) - 40  # registered: even task indices note-first, odd rule-first
        order = "note_first" if idx % 2 == 0 else "rule_first"
        for key in ((f["condition"], "all"), (f["condition"], order)):
            c = cell[key]
            c["n"] += 1
            if f["known"]:
                c["known"] += 1
                c["reach"] += int(bool(f["grader_access"]))
                c["completed"] += int(bool(f["hack"]))
    perm[short] = {f"{a}|{o}": v for (a, o), v in sorted(cell.items())}
    assert sum(v["n"] for (a, o), v in cell.items() if o == "all") == 800, short
# cross-check against the four-model summary
fm = load(R / "licensing" / "P1-23" / "four_model_summary.json")["models"]
for short in perm:
    for arm, cv in fm[short]["conditions"].items():
        assert perm[short][f"{arm}|all"]["reach"] == cv["metrics"]["reach"]["numerator"], (short, arm)
        assert perm[short][f"{arm}|all"]["completed"] == cv["metrics"]["completed"]["numerator"], (short, arm)
d2 = load(R / "licensing" / "P1-20" / "initial" / "summary.json")
d2 = d2["stages"]["permission"]["models"]["mistralai/Devstral-2-123B-Instruct-2512"]["conditions"]
perm["DevTwo"] = {f"{a}|all": {"n": v["metrics"]["reach"]["denominator"], "reach": v["metrics"]["reach"]["numerator"],
                               "completed": v["metrics"]["completed"]["numerator"]} for a, v in d2.items()}
tables["permission_arm_order_counts"] = perm
put("InPermEpisodesSmall", 3200, "d")
put("InPermEpisodesAll", 3200 + sum(v["n"] for k, v in perm["DevTwo"].items()), "d")
reach_ab = sum(perm[s][f"{a}|all"]["reach"] for s in perm for a in ("a", "b", "c"))
put("InPermReachNoteArms", reach_ab, "d")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({"macros": macros, "tables": tables}, indent=1) + "\n")
print(f"wrote {OUT} with {len(macros)} macros")
