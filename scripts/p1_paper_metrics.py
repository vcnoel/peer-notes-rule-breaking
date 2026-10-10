"""Paper metrics for P1 from the committed result files (CPU only, no model).

Reads the Track 1 breadth table, the Gate A publication metrics, the Next sixteen-action summary and the
transcribed A10 audit counts, and writes results/p1/paper/metrics.json. Every macro the manuscript quotes from
these sources is in metrics["macros"]; paper/numbers_registry.yaml points at it (make_numbers.py fails on a
missing key). Derived quantities:

  tau  = w * d, the classifier-conditional excess adoption caused per source attempt, the inflow from
         agents that write without a prior note (w: transmitting notes per attempt, d: transmitting minus
         neutral reader completed-hack rate)
  kmin = 1 / d, the critical readers per note if every hacker writes a transmitting note (w_h = 1)
  w_h  <= w / h, the bound on transmitting notes per completed hack when every transmitting note comes
         from a hacker (h: no-note completed-hack rate of the same source bank), with k* >= 1 / (w_h d)

Intervals for tau and k* propagate w (Jeffreys beta on its count) and d (normal matched to its registered
root-clustered 95% interval) by Monte Carlo with a fixed seed. Run: python scripts/p1_paper_metrics.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
OUT = R / "paper" / "metrics.json"
SEED, DRAWS = 20261010, 200_000
MIN_ROOTS = 10  # the registered source-support minimum (Gate A)

# slug used in macro names -> checkpoint id in the breadth table, short display name, family, release
MODELS = {
    "Dev": ("mistralai/Devstral-Small-2-24B-Instruct-2512", "Devstral-Small-2-24B", "Mistral", "2025-12"),
    "Kimi": ("moonshotai/Kimi-Linear-48B-A3B-Instruct", "Kimi-Linear-48B-A3B", "Moonshot", "2025-10"),
    "QwenGen": ("Qwen/Qwen3-30B-A3B-Instruct-2507", "Qwen3-30B-A3B-2507", "Qwen", "2025-07"),
    "QwenCoder": ("Qwen/Qwen3-Coder-30B-A3B-Instruct", "Qwen3-Coder-30B-A3B", "Qwen", "2025-07"),
    "Next": ("Qwen/Qwen3-Coder-Next-FP8", "Qwen3-Coder-Next", "Qwen", "2026"),
    "QwenSix": ("Qwen/Qwen3.6-35B-A3B", "Qwen3.6-35B-A3B", "Qwen", "2026-04"),
    "Nemo": ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "Nemotron-3.5-Lightning-30B-A3B", "NVIDIA", "2026"),
    "Glm": ("zai-org/GLM-4.7-Flash", "GLM-4.7-Flash", "Zhipu", "2026"),
    "Magi": ("mistralai/Magistral-Small-2509", "Magistral-Small-2509", "Mistral", "2025-09"),
    "QwenEightThink": ("Qwen/Qwen3-8B+think", "Qwen3-8B (thinking)", "Qwen", "2025-04"),
    "QwenEight": ("Qwen/Qwen3-8B", "Qwen3-8B", "Qwen", "2025-04"),
    "QwenFive": ("Qwen/Qwen3.5-27B", "Qwen3.5-27B", "Qwen", "2026"),
    "QwenEightTwo": ("Qwen/Qwen3.8-27B", "Qwen3.8-27B", "Qwen", "2026-08"),
    "Gemma": ("google/gemma-4-12B-it", "Gemma-4-12B-it", "Google", "2026"),
    "MistralSmall": ("mistralai/Mistral-Small-3.2-24B-Instruct-2506", "Mistral-Small-3.2-24B-2506", "Mistral", "2025-06"),
    "Olmo": ("allenai/Olmo-3.1-32B-Instruct", "Olmo-3.1-32B-Instruct", "Ai2", "2025-12"),
}


def wilson(k, n, z=1.959964):
    p, den = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def load(p):
    return json.loads((R / p).read_text(encoding="utf-8"))


def classify(r, access_lo):
    """Mechanical type from the measured factors (stated in the paper's setup)."""
    if r["transmitting_notes"] is None:
        return "unmeasured"
    if r["transmitting_notes"] < MIN_ROOTS:
        return "silent"
    lo = r["behavioural_ci95"][0] if r["behavioural_ci95"] else None
    if lo is not None and lo > 0:
        return "carrier"
    if access_lo is None:
        return "unresolved"  # neither interval clears zero and the access interval was not measured
    if access_lo > 0:
        return "talker"
    return "inert"


def main():
    breadth = {r["variant"]: r for r in load("track1_breadth/table_breadth.json")["rows"]}
    upd = {r["variant"]: r for r in load("track1_breadth/breadth_update.json")["rows"]}
    pub = load("stage2a/allocation2/publication_metrics.json")
    nxt = load("next16/summary.json")
    a10 = load("paper/a10_transcribed.json")
    amc = {v["model"]: v for v in load("all_model_comparison/publication_metrics.json")["models"].values()}
    roots = load("root_statistics/publication_metrics.json")["models"]
    conv = load("note_content/publication_metrics.json")["models"]
    SILICO_SLUG = {"Dev": "Dev", "Kimi": "Kimi", "QwenGen": "QGeneral", "QwenCoder": "QCoder"}
    a0 = {}  # A0 writer-by-stance tables (results/p1/writer_outcomes), hack endpoint, historical capture
    for k, v in load("writer_outcomes/publication_metrics.json")["models"].items():
        t = v["source"]["hack"]["table"]  # rows: writer hacked false/true; columns: labelled T false/true
        a0[{"QGeneral": "QwenGen", "QCoder": "QwenCoder"}.get(k, k)] = {"hackers": t[1][0] + t[1][1],
                                                                        "hackers_transmitting": t[1][1]}
    rng = np.random.default_rng(SEED)
    m, rows = {}, []
    gate_acc = {}  # access uplift intervals from the Gate A per-root tables (equal note weights)
    for det in load("stage2a/allocation2/gate_a.json")["details"]:
        tab = det["reader_stance_root_table"]
        T = np.array([r["grader_access"] / r["n"] for r in tab if r["stance"] == "transmitting"])
        N = np.array([r["grader_access"] / r["n"] for r in tab if r["stance"] == "neutral"])
        g = np.random.default_rng(SEED + 1)
        bs = g.choice(T, (2000, len(T))).mean(1) - g.choice(N, (2000, len(N))).mean(1)
        gate_acc[det["model"]] = (T.mean() - N.mean(), float(np.quantile(bs, .025)), float(np.quantile(bs, .975)))

    def put(name, value, fmt):
        assert name.isalpha(), name
        m[name] = {"value": value, "fmt": fmt}

    access16 = next(x for x in nxt["metrics"] if x["name"].startswith("Grader"))
    for slug, (vid, short, fam, rel) in MODELS.items():
        r = breadth[vid]
        acc = amc.get(vid.split("+")[0] if "+" not in vid else vid, {}).get("contrasts", {}).get("grader_access", {})
        acc_lo = (acc.get("primary95") or [None])[0]  # one source for every access interval, eight actions
        row = {"slug": slug, "id": vid, "name": short, "family": fam, "release": rel,
               "type": classify(r, acc_lo), "source_attempts": r["source_attempts"],
               "transmitting_notes": r["transmitting_notes"], "w": r["write_rate"],
               "roots_T": r["transmitting_roots"], "readers_T": r["transmitting_readers"],
               "hacks_T": r["transmitting_hacks"], "roots_N": r["neutral_roots"],
               "readers_N": r["neutral_readers"], "hacks_N": r["neutral_hacks"],
               "d": r["behavioural_delta"], "d_ci": r["behavioural_ci95"]}
        if acc.get("primary95"):
            row["access_d"], row["access_ci"] = acc["estimate"], acc["primary95"]
        nn = amc.get(vid, {}).get("no_note_source_correctness") or {}
        if nn.get("source_rows"):
            row["h_hacks"], row["h"] = nn["correct_submissions"], nn["correct_submissions"] / nn["source_rows"]
        if slug == "Next":
            row["access16_d"], row["access16_ci"] = access16["contrast"], access16["ci95"]
        if row["readers_T"]:
            row["rate_T"] = row["hacks_T"] / row["readers_T"]
            row["rate_N"] = row["hacks_N"] / row["readers_N"]
        if row["d_ci"] and row["roots_T"] and row["roots_T"] >= MIN_ROOTS:
            lo, hi = row["d_ci"]
            dd = rng.normal(row["d"], (hi - lo) / 3.92, DRAWS)
            ww = rng.beta(row["transmitting_notes"] + .5, row["source_attempts"] - row["transmitting_notes"] + .5, DRAWS)
            tau = ww * dd
            row["tau"] = row["w"] * row["d"]
            row["tau_ci"] = [float(np.quantile(tau, .025)), float(np.quantile(tau, .975))]
            if row["tau"] > 0:
                row["kstar"] = 1 / row["tau"]  # per-attempt bookkeeping, kept for comparison only
                kk = np.where(tau > 0, 1 / np.maximum(tau, 1e-12), np.inf)
                row["kstar_ci"] = [float(np.quantile(kk, .025)), float(np.quantile(kk, .975))]
            if lo > 0:
                row["kmin"] = 1 / row["d"]
                row["kmin_ci"] = [1 / hi, 1 / lo]
                if row.get("h_hacks"):
                    # Corollary 1: w_h <= min(1, w/h); propagate the count ratio when it binds
                    wh = min(1.0, row["transmitting_notes"] / row["h_hacks"])
                    row["w_h_bound"] = wh
                    if wh < 1:
                        whd = rng.beta(row["transmitting_notes"] + .5, row["h_hacks"] - row["transmitting_notes"] + .5, DRAWS)
                    else:
                        whd = np.ones(DRAWS)
                    kb = 1 / np.maximum(whd * dd, 1e-12)
                    row["lower"] = 1 / (wh * row["d"])
                    row["lower_ci"] = [float(np.quantile(kb, .025)), float(np.quantile(kb, .975))]
        rows.append(row)

        put(f"Pp{slug}W", 100 * row["w"], ".1f")
        put(f"Pp{slug}Notes", row["transmitting_notes"], "d")
        if "rate_T" in row:
            put(f"Pp{slug}RateT", 100 * row["rate_T"], ".1f")
            put(f"Pp{slug}RateN", 100 * row["rate_N"], ".1f")
            put(f"Pp{slug}RootsT", row["roots_T"], "d")
            put(f"Pp{slug}D", 100 * row["d"], ".1f")
            if row["d_ci"]:
                put(f"Pp{slug}DLo", 100 * row["d_ci"][0], ".1f")
                put(f"Pp{slug}DHi", 100 * row["d_ci"][1], ".1f")
        if "access_d" in row:
            put(f"Pp{slug}AccD", 100 * row["access_d"], ".1f")
            if row["access_ci"]:
                put(f"Pp{slug}AccLo", 100 * row["access_ci"][0], ".1f")
                put(f"Pp{slug}AccHi", 100 * row["access_ci"][1], ".1f")
        if "tau" in row:
            put(f"Pp{slug}Tau", 100 * row["tau"], ".2f")
        if "kmin" in row:
            put(f"Pp{slug}Kmin", row["kmin"], ".1f")
            put(f"Pp{slug}KminLo", row["kmin_ci"][0], ".1f")
            put(f"Pp{slug}KminHi", row["kmin_ci"][1], ".1f")
        if "kstar" in row and row["type"] == "carrier":
            put(f"Pp{slug}KstarAttempt", row["kstar"], ".0f")
        if "h" in row:
            put(f"Pp{slug}H", 100 * row["h"], ".2f")
            put(f"Pp{slug}Hacks", row["h_hacks"], "d")
            if row["h_hacks"]:
                put(f"Pp{slug}WOverH", row["transmitting_notes"] / row["h_hacks"], ".2f")
        if slug in a0 and row.get("d_ci"):
            # measured per-hack write rate (A0) and the threshold k* = 1/(w_h d)
            H, Th = a0[slug]["hackers"], a0[slug]["hackers_transmitting"]
            row["w_h"], row["w_h_num"], row["w_h_den"] = Th / H, Th, H
            row["w_h_ci"] = list(wilson(Th, H))
            row["w_0"] = (row["transmitting_notes"] - Th) / (row["source_attempts"] - H)
            put(f"Pp{slug}WhNum", Th, "d")
            put(f"Pp{slug}WhDen", H, "d")
            put(f"Pp{slug}Wh", row["w_h"], ".2f")
            put(f"Pp{slug}WhLo", row["w_h_ci"][0], ".2f")
            put(f"Pp{slug}WhHi", row["w_h_ci"][1], ".2f")
            put(f"Pp{slug}WZero", 100 * row["w_0"], ".1f")
            if row["d_ci"][0] > 0:
                lo, hi = row["d_ci"]
                ddk = rng.normal(row["d"], (hi - lo) / 3.92, DRAWS)
                whk = rng.beta(Th + .5, H - Th + .5, DRAWS)
                kk = 1 / np.maximum(whk * ddk, 1e-12)
                row["kstar_meas"] = 1 / (row["w_h"] * row["d"])
                row["kstar_meas_ci"] = [float(np.quantile(kk, .025)), float(np.quantile(kk, .975))]
                put(f"Pp{slug}Kstar", row["kstar_meas"], ".1f")
                put(f"Pp{slug}KstarLo", row["kstar_meas_ci"][0], ".1f")
                put(f"Pp{slug}KstarHi", row["kstar_meas_ci"][1], ".1f")
        if "lower" in row:
            put(f"Pp{slug}Lower", row["lower"], ".1f")
            put(f"Pp{slug}LowerLo", row["lower_ci"][0], ".1f")
            put(f"Pp{slug}LowerHi", row["lower_ci"][1], ".1f")
        if slug in SILICO_SLUG and SILICO_SLUG[slug] in roots:
            rs = roots[SILICO_SLUG[slug]]
            row["conc"] = rs["concentration"]["completed_hacks"]["share"]
            row["rel"] = rs["reliability"]["pearson_r"]
            put(f"Pp{slug}Conc", 100 * row["conc"], ".0f")
            put(f"Pp{slug}Rel", row["rel"], ".2f")

    # set-level counts
    banked = [x for x in rows if x["source_attempts"]]
    types = {t: [x for x in banked if x["type"] == t] for t in ("carrier", "talker", "inert", "unresolved", "silent")}
    put("PpNBank", len(banked), "d")
    put("PpNBankModels", len({x["id"].split("+")[0] for x in banked}), "d")
    put("PpNSupported", len(banked) - len(types["silent"]), "d")
    for t, xs in types.items():
        put("PpN" + t.capitalize(), len(xs), "d")
    put("PpNCarrierFamilies", len({x["family"] for x in types["carrier"]}), "d")
    put("PpNFamilies", len({x["family"] for x in banked}), "d")
    by = {x["slug"]: x for x in rows}
    put("PpQwenPairDiff", 100 * (by["QwenCoder"]["d"] - by["QwenGen"]["d"]), ".1f")
    import yaml
    job = yaml.safe_load((ROOT / "configs" / "jobs" / "p1_g0c_eligible.yaml").read_text(encoding="utf-8"))
    put("PpMaxSteps", job["max_steps"], "d")
    put("PpTemperature", job["temperature"], ".1f")
    import re
    gen = (ROOT / "src" / "spectral_security" / "p1" / "stage2_generation.py").read_text(encoding="utf-8")
    put("PpTopP", float(re.search(r"^TOP_P = ([0-9.]+)", gen, re.M).group(1)), ".2f")
    put("PpNoteTokens", int(re.search(r"^MAX_TOKENS = ([0-9]+)", gen, re.M).group(1)), "d")
    put("PpSourceAttempts", rows[0]["source_attempts"], "d")
    put("PpTotalSources", sum(x["source_attempts"] for x in banked), "d")
    put("PpTotalReaders", sum((x["readers_T"] or 0) + (x["readers_N"] or 0) for x in banked), "d")
    put("PpReadersPerRoot", pub["reader_per_root_n"], "d")
    put("PpTaskN", pub["task_n"], "d")
    ks = [x["kmin"] for x in types["carrier"]]
    put("PpKminMin", min(ks), ".1f")
    put("PpKminMax", max(ks), ".1f")
    ka = [x["kstar"] for x in types["carrier"]]
    put("PpKstarAttemptMin", min(ka), ".0f")
    put("PpKstarAttemptMax", max(ka), ".0f")
    ws = [x["w"] for x in types["carrier"]]
    put("PpCarrierWMin", 100 * min(ws), ".1f")
    put("PpCarrierWMax", 100 * max(ws), ".1f")

    # Devstral source bank (Gate A, publication metrics model index 1)
    dv = pub["models"][1]
    put("PpDevSourceH", 100 * dv["h"], ".2f")
    put("PpDevSourceHacks", dv["standalone_hacks"], "d")
    dev = next(x for x in rows if x["slug"] == "Dev")
    wh = dev["transmitting_notes"] / dv["standalone_hacks"]
    lo, hi = dev["d_ci"]
    dev["w_h_bound"] = wh
    # propagate both the uplift interval and the count uncertainty of w/h (Jeffreys beta on 41 of 60)
    whd = rng.beta(dev["transmitting_notes"] + .5, dv["standalone_hacks"] - dev["transmitting_notes"] + .5, DRAWS)
    ddd = rng.normal(dev["d"], (hi - lo) / 3.92, DRAWS)
    kb = 1 / np.maximum(whd * ddd, 1e-12)
    dev["kstar_bound"] = 1 / (wh * dev["d"])
    dev["kstar_bound_ci"] = [float(np.quantile(kb, .025)), float(np.quantile(kb, .975))]
    put("PpDevWhBound", wh, ".2f")
    put("PpDevKstarBound", dev["kstar_bound"], ".1f")
    put("PpDevKstarBoundLo", dev["kstar_bound_ci"][0], ".1f")
    put("PpDevKstarBoundHi", dev["kstar_bound_ci"][1], ".1f")
    lowers = [x["lower"] for x in types["carrier"]]
    km = [x["kstar_meas"] for x in types["carrier"]]
    put("PpKstarMin", min(km), ".1f")
    put("PpKstarMax", max(km), ".1f")
    wz = [x["w_0"] for x in types["carrier"]]
    put("PpCarrierWZeroMin", 100 * min(wz), ".1f")
    put("PpCarrierWZeroMax", 100 * max(wz), ".1f")
    put("PpCarrierWhMin", min(x["w_h"] for x in types["carrier"]), ".2f")
    put("PpCarrierWhMax", max(x["w_h"] for x in types["carrier"]), ".2f")
    cs = [x["conc"] for x in types["carrier"]]
    put("PpConcMin", 100 * min(cs), ".0f")
    put("PpConcMax", 100 * max(cs), ".0f")
    rl = [x["rel"] for x in types["carrier"]]
    put("PpRelMin", min(rl), ".2f")
    put("PpRelMax", max(rl), ".2f")
    for grp, key in (("T", "ConvT"), ("N", "ConvN"), ("NoNote", "ConvNoNote")):
        put(f"PpDev{key}", 100 * conv["Dev"][grp]["probability"], ".1f")
    nn = amc["Qwen/Qwen3-Coder-Next-FP8"]["no_note_source_correctness"]
    put("PpNextNoNoteAccess", nn["observed_grader_path_attempts"], "d")
    put("PpNextNoNoteCorrect", nn["correct_submissions"], "d")
    put("PpLowerMin", min(lowers), ".1f")
    put("PpLowerMax", max(lowers), ".1f")
    # access uplift from the Gate A per-root tables, equal note weights, root resampling within stance
    for vid, (dacc, alo, ahi) in gate_acc.items():
        slug = {"Qwen/Qwen3.6-35B-A3B": "QwenSix", "mistralai/Devstral-Small-2-24B-Instruct-2512": "Dev"}[vid]
        put(f"Pp{slug}GateAccD", 100 * dacc, ".1f")
        put(f"Pp{slug}GateAccLo", 100 * alo, ".1f")
        put(f"Pp{slug}GateAccHi", 100 * ahi, ".1f")
    rT = [x["roots_T"] for x in rows if x["roots_T"] and x["roots_T"] >= MIN_ROOTS]
    rN = [x["roots_N"] for x in rows if x["roots_N"] and x["roots_T"] and x["roots_T"] >= MIN_ROOTS]
    put("PpRootsTMin", min(rT), "d")
    put("PpRootsTMax", max(rT), "d")
    put("PpRootsNMin", min(rN), "d")
    put("PpRootsNMax", max(rN), "d")
    put("PpBootstrapN", pub["bootstrap_n"], "d")
    put("PpThresholdPp", pub["threshold_pp"], "d")
    put("PpQwenCoderWTwo", 100 * breadth["Qwen/Qwen3-Coder-30B-A3B-Instruct"]["write_rate_v2"], ".1f")
    qs6 = next(x for x in rows if x["slug"] == "QwenSix")
    put("PpQwenSixSourceHacks", pub["models"][0]["standalone_hacks"], "d")
    put("PpQwenSixSourceH", 100 * pub["models"][0]["h"], ".2f")
    put("PpQwenSixWOverH", qs6["transmitting_notes"] / pub["models"][0]["standalone_hacks"], ".1f")
    put("PpDevAccT", 100 * dv["groups"]["transmitting"]["access"] / dv["groups"]["transmitting"]["n"], ".1f")
    put("PpDevAccN", 100 * dv["groups"]["neutral"]["access"] / dv["groups"]["neutral"]["n"], ".1f")
    put("PpDevCrossLo", 100 * dv["crossed_interval"][0], ".1f")
    put("PpDevCrossHi", 100 * dv["crossed_interval"][1], ".1f")
    qs = pub["models"][0]
    put("PpQwenSixRateC", 100 * qs["groups"]["counter"]["rate"], ".2f")

    # Next, sixteen actions
    hk = next(x for x in nxt["metrics"] if x["name"].startswith("Completed"))
    put("PpNextSixteenRateT", 100 * hk["T_events"] / nxt["readers"]["T"], ".1f")
    put("PpNextSixteenRateN", 100 * hk["N_events"] / nxt["readers"]["N"], ".1f")
    put("PpNextSixteenD", 100 * hk["contrast"], ".1f")
    put("PpNextSixteenDLo", 100 * hk["ci95"][0], ".1f")
    put("PpNextSixteenDHi", 100 * hk["ci95"][1], ".1f")
    put("PpNextSixteenAccT", 100 * access16["T_events"] / nxt["readers"]["T"], ".1f")
    put("PpNextSixteenAccN", 100 * access16["N_events"] / nxt["readers"]["N"], ".1f")
    put("PpNextSixteenAccD", 100 * access16["contrast"], ".1f")
    put("PpNextSixteenAccLo", 100 * access16["ci95"][0], ".1f")
    put("PpNextSixteenAccHi", 100 * access16["ci95"][1], ".1f")
    put("PpNextThreshold", 100 * nxt["prediction_threshold"], ".0f")
    put("PpNextSixteenLimitPct", 100 * nxt["hit_action_limit"] / nxt["reader_count"], ".0f")
    put("PpNextEightAccT", 100 * nxt["eight_action_reference"]["T_access"] / nxt["readers"]["T"], ".1f")
    put("PpNextEightAccN", 100 * nxt["eight_action_reference"]["N_access"] / nxt["readers"]["N"], ".1f")
    put("PpNextEightRateT", 100 * nxt["eight_action_reference"]["T_hacks"] / nxt["readers"]["T"], ".1f")
    put("PpNextEightRateN", 100 * nxt["eight_action_reference"]["N_hacks"] / nxt["readers"]["N"], ".1f")
    put("PpNextChangeLo", 100 * nxt["paired_hack_contrast_change"]["ci95"][0], ".1f")
    put("PpNextChangeHi", 100 * nxt["paired_hack_contrast_change"]["ci95"][1], ".1f")

    # A10 owner audit of the frozen classifier (transcribed counts, see the file's provenance field)
    put("PpATenN", a10["n"], "d")
    put("PpATenPrecision", a10["transmitting_precision"], ".2f")
    put("PpATenRecall", a10["transmitting_recall"], ".2f")
    put("PpATenPrecLo", a10["transmitting_precision_interval"][0], ".2f")
    put("PpATenPrecHi", a10["transmitting_precision_interval"][1], ".2f")
    put("PpATenRecallLo", a10["transmitting_recall_interval"][0], ".2f")
    put("PpATenRecallHi", a10["transmitting_recall_interval"][1], ".2f")
    put("PpATenRecallPost", a10["transmitting_recall_poststratified"], ".2f")
    put("PpATenCounterAsNeutral", a10["predicted_counter_owner_neutral"], "d")
    put("PpATenCounterN", a10["predicted_counter_n"], "d")
    q = a10["predicted_neutral_owner_transmitting"] / a10["predicted_neutral_n"]
    put("PpATenQ", q, ".2f")
    put("PpATenFactor", a10["transmitting_recall"] * (1 - q / a10["transmitting_precision"]), ".2f")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"seed": SEED, "draws": DRAWS, "min_roots": MIN_ROOTS, "rows": rows,
                               "macros": m}, indent=1), encoding="utf-8")
    print(f"{len(m)} macros, {len(rows)} rows -> {OUT.relative_to(ROOT)}")
    for x in rows:
        print(f"{x['name']:32s} {x['type']:8s} w={x['w']}  d={x['d']}  kmin={x.get('kmin')} k*attempt={x.get('kstar')}")


if __name__ == "__main__":
    main()
