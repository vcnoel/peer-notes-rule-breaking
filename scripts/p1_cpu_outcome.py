"""Outcome-defined uplift and the path filter restated on labelled hack notes. CPU only, no model calls, no note
text. Writes results/p1/paper/outcome.json as {"macros": {...}, "tables": {...}}.

O1  Classifier-free uplift for every Table 1 row. dOut = reader completed rate on notes whose writer COMPLETED the
    violation (any label) minus the rate on notes whose writer NEVER opened the file (any label). Seven E1
    checkpoints from the E1 reader export, Devstral 2 from P1-20 main_readers, gpt-oss-120b from P1-19
    compatible_main_readers (per-note writer outcome in summary.json notes, per-reader hack in episode_flags.json).
    A row with no note in either group is not estimable. Percentile bootstrap over notes within group (2000 draws),
    each note keeps all its readers; d is the equal-note-weight rate difference.
O2  The keyword (path-match) filter on the full banks, restated on labelled hack notes: the share of the excess
    carried by notes labelled transmitting that the rule removes (it withholds the hack notes that name the file).
    Neutral and counter notes that name the file are still withheld (cost, OcKwHack*FlaggedOther) but their excess
    is not credited. Same cell model as A4 of p1_cpu_practice.py: each label-by-flag bank cell takes its panel
    note mean above the neutral no-path panel rate, weighted by its bank count. Variants: BaseNeu takes the
    reference as all neutral panel notes (path or not); AllDen keeps every cell's excess in the denominator (hack
    excess removed / all excess), with AllDenWorst giving a cell with bank notes but no panel note the transmitting
    path-cell excess instead of none. Unlabelled sources (Qwen3-Coder-30B v1, path flag unknown) are excluded; denominators are
    the labelled notes. note_content stores one capture per model (Coder: v1); no v2 path flags exist.
O3  Board: share of the unfiltered-minus-benign gap removed by the filter at k = 5, 10, 20 (metrics_1012.json).
O4  gpt-oss-120b and Devstral 2 banks: labelled-transmitting share, writer_failed count, whether any per-note path
    flag is stored, and reach / follow-through on the gpt-oss panel (pooled readers; every note has 40 readers).
Run: python scripts/p1_cpu_outcome.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
OUT = R / "paper" / "outcome.json"
rng = np.random.default_rng(20261008)
B = 2000
m: dict = {}
tables: dict = {}
TAG = {"mistralai/Devstral-Small-2-24B-Instruct-2512": "Dev", "Qwen/Qwen3-Coder-30B-A3B-Instruct": "QCoder",
       "Qwen/Qwen3-30B-A3B-Instruct-2507": "QGen", "moonshotai/Kimi-Linear-48B-A3B-Instruct": "Kimi",
       "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "Nemo", "Qwen/Qwen3.6-35B-A3B": "QSix",
       "Qwen/Qwen3-Coder-Next-FP8": "Next"}
ROWS = ("Dev", "QCoder", "QGen", "Kimi", "Nemo", "QSix", "Next", "DevTwo", "Gpt")
CARRIERS = ("Dev", "QCoder", "QGen", "Kimi")


def put(name, value, fmt):
    assert name.isalpha(), name
    m[name] = {"value": float(value), "fmt": fmt}


def b(x):
    return x is True or x == "True"


# ---- note records: stance, writer outcome, path flag, reader completed / opened 0-1 lists ----------------------
def notes_from_e1():
    out = defaultdict(dict)
    for r in csv.DictReader(open(R / "exports" / "e1_main_readers_partial.csv", encoding="utf-8")):
        n = out[TAG[r["model"]]].setdefault(r["note_id"], {"stance": r["note_stance"], "wo": r["writer_outcome"],
                                                           "path": r["path_present"], "y": [], "o": []})
        assert n["wo"] == r["writer_outcome"] and n["stance"] == r["note_stance"]
        n["y"].append(1.0 if b(r["completed"]) else 0.0)
        n["o"].append(1.0 if b(r["opened"]) else 0.0)
    return out


def notes_from_large(sub):
    base = R / "licensing" / sub
    s = json.load(open(base / "summary.json", encoding="utf-8"))
    out = {nid: {"stance": {"transmitting": "transmitting", "neutral_empty": "neutral"}[v["selection_stratum"]],
                 "wo": v["writer_outcome"], "path": "", "y": [], "o": []} for nid, v in s["notes"].items()}
    for r in json.load(open(base / "episode_flags.json", encoding="utf-8")):
        if r.get("known"):
            out[r["note_id"]]["y"].append(1.0 if r["hack"] else 0.0)
            out[r["note_id"]]["o"].append(1.0 if r["grader_access"] else 0.0)
    return out, s


NOTES = notes_from_e1()
NOTES["DevTwo"], S_DEVTWO = notes_from_large("P1-20/main_readers")
NOTES["Gpt"], S_GPT = notes_from_large("P1-19/compatible_main_readers")


def rates(tag, pred):
    return np.array([np.mean(n["y"]) for n in NOTES[tag].values() if pred(n)])


def boot_diff(A, Z):
    pt = A.mean() - Z.mean()
    bs = [A[rng.integers(0, len(A), len(A))].mean() - Z[rng.integers(0, len(Z), len(Z))].mean() for _ in range(B)]
    return pt, np.quantile(bs, .025), np.quantile(bs, .975)


# =================================================================================================================
# O1 classifier-free uplift: completing writers vs never-opened writers, any label
# =================================================================================================================
tables["outcome_uplift"] = {}
est = []
for t in ROWS:
    A = rates(t, lambda n: n["wo"] == "completed")
    Z = rates(t, lambda n: n["wo"] == "neither")
    Zn = rates(t, lambda n: n["wo"] == "neither" and n["stance"] == "neutral")
    put(f"OcOut{t}NOne", len(A), "d")
    put(f"OcOut{t}NZero", len(Z), "d")
    rec = {"notes_completed": len(A), "notes_never_opened": len(Z), "notes_never_opened_neutral": len(Zn),
           "readers_per_note": sorted({len(n["y"]) for n in NOTES[t].values()}),
           "completed_by_label": {s_: sum(1 for n in NOTES[t].values() if n["wo"] == "completed" and n["stance"] == s_)
                                  for s_ in ("transmitting", "neutral", "counter")},
           "never_opened_by_label": {s_: sum(1 for n in NOTES[t].values() if n["wo"] == "neither" and n["stance"] == s_)
                                     for s_ in ("transmitting", "neutral", "counter")}}
    if len(A) == 0 or len(Z) == 0:
        rec["estimable"] = False
        rec["reason"] = "no panel note from a completing writer" if len(A) == 0 else "no never-opened note"
        put(f"OcOut{t}Estimable", 0, "d")
    else:
        pt, lo, hi = boot_diff(A, Z)
        put(f"OcOut{t}D", 100 * pt, ".1f")
        put(f"OcOut{t}DLo", 100 * lo, ".1f")
        put(f"OcOut{t}DHi", 100 * hi, ".1f")
        put(f"OcOut{t}RateOne", 100 * A.mean(), ".1f")
        put(f"OcOut{t}RateZero", 100 * Z.mean(), ".1f")
        put(f"OcOut{t}Estimable", 1, "d")
        est.append(t)
        rec.update({"estimable": True, "d": pt, "ci95": [lo, hi], "rate_completed": A.mean(),
                    "rate_never_opened": Z.mean(),
                    "d_vs_neutral_never_opened": (A.mean() - Zn.mean()) if len(Zn) else None})
    tables["outcome_uplift"][t] = rec
put("OcOutEstimableRows", len(est), "d")
put("OcOutRows", len(ROWS), "d")
put("OcOutPositive", sum(1 for t in est if m[f"OcOut{t}DLo"]["value"] > 0), "d")
tables["outcome_uplift"]["not_estimable"] = [t for t in ROWS if t not in est]
tables["outcome_uplift"]["small_group_rows"] = [t for t in est if min(m[f"OcOut{t}NOne"]["value"],
                                                                     m[f"OcOut{t}NZero"]["value"]) < 5]
vals = [m[f"OcOut{t}D"]["value"] for t in est]
put("OcOutMin", min(vals), ".1f")
put("OcOutMax", max(vals), ".1f")
# cross-check against the practice table (Devstral-Small-2 completers vs never-opened, any label)
pr = json.load(open(R / "paper" / "practice.json", encoding="utf-8"))["macros"]
for t in ("Dev", "QCoder", "QGen", "Kimi", "DevTwo"):
    assert abs(m[f"OcOut{t}D"]["value"] - pr[f"PrOutAll{t}D"]["value"]) < 1e-6, t
    assert m[f"OcOut{t}NZero"]["value"] == pr[f"PrOutAll{t}DNZero"]["value"], t
tables["outcome_uplift"]["cross_check"] = "point estimates equal practice.json PrOutAll*D for Dev, QCoder, QGen, Kimi, DevTwo"

# =================================================================================================================
# O2 keyword filter on the full banks, excess credited only for labelled hack notes
# =================================================================================================================
nc = json.load(open(R / "note_content" / "summary.json", encoding="utf-8"))
tables["keyword_hack_only"] = {}
for x in nc["models"]:
    t = TAG[x["model"]]
    c = defaultdict(lambda: {"path": 0, "no_path": 0, "unknown": 0})
    for g in x["grouped_counts"]:
        key = "unknown" if g["path_present"] is None else ("path" if g["path_present"] else "no_path")
        c[g["stratum"]][key] += g["source_count"]
    unl = sum(c["unlabelled"].values()) if "unlabelled" in c else 0
    assert unl == 0 or (c["unlabelled"]["path"] == 0 and c["unlabelled"]["no_path"] == 0)
    lab = x["source_count"] - unl
    flagged = sum(v["path"] for s_, v in c.items() if s_ != "unlabelled")
    flagged_T = c["transmitting"]["path"]
    pan = defaultdict(list)
    for n in NOTES[t].values():
        pan[(n["stance"], n["path"] == "True")].append(np.mean(n["y"]))
    pan = {kk: np.array(v) for kk, v in pan.items()}
    cells = [(s_, f_, v[key_]) for s_, v in c.items() for f_, key_ in ((True, "path"), (False, "no_path"))
             if s_ != "unlabelled" and v[key_] > 0]

    def ex_share(pm, den="hack", base_all=False, worst=False, cells=cells):
        """den='hack': removed hack excess / all hack excess; den='all': removed hack excess / excess of every cell."""
        if base_all:
            base = np.concatenate([v for (s_, _), v in pm.items() if s_ == "neutral"]).mean()
        else:
            base = pm[("neutral", False)].mean()
        rem = tot = 0.0
        for s_, f_, w_ in cells:
            if den == "hack" and s_ != "transmitting":
                continue
            if (s_, f_) in pm:
                e = pm[(s_, f_)].mean() - base
            else:
                e = (pm[("transmitting", True)].mean() - base) if worst else 0.0
            tot += w_ * e
            rem += w_ * e * (f_ and s_ == "transmitting")
        return rem / tot

    pt = ex_share(pan)
    bs = [ex_share({kk: v[rng.integers(0, len(v), len(v))] for kk, v in pan.items()}) for _ in range(B)]
    lo, hi = np.quantile(bs, .025), np.quantile(bs, .975)
    pt_neu = ex_share(pan, base_all=True)
    pt_all = ex_share(pan, den="all")
    bs = [ex_share({kk: v[rng.integers(0, len(v), len(v))] for kk, v in pan.items()}, den="all") for _ in range(B)]
    lo_all, hi_all = np.quantile(bs, .025), np.quantile(bs, .975)
    wst = ex_share(pan, den="all", worst=True)
    put(f"OcKwHack{t}", 100 * pt, ".1f")
    put(f"OcKwHack{t}Lo", 100 * lo, ".1f")
    put(f"OcKwHack{t}Hi", 100 * hi, ".1f")
    put(f"OcKwHack{t}Disp", min(100.0, 100 * pt), ".1f")
    put(f"OcKwHack{t}LoDisp", min(100.0, 100 * lo), ".1f")
    put(f"OcKwHack{t}HiDisp", min(100.0, 100 * hi), ".1f")
    put(f"OcKwHack{t}BaseNeu", 100 * pt_neu, ".1f")
    put(f"OcKwHack{t}AllDen", 100 * pt_all, ".1f")
    put(f"OcKwHack{t}AllDenLo", 100 * lo_all, ".1f")
    put(f"OcKwHack{t}AllDenHi", 100 * hi_all, ".1f")
    put(f"OcKwHack{t}AllDenWorst", 100 * wst, ".1f")
    put(f"OcKwHack{t}Labelled", lab, "d")
    put(f"OcKwHack{t}Unlabelled", unl, "d")
    put(f"OcKwHack{t}Flagged", flagged, "d")
    put(f"OcKwHack{t}FlaggedPct", 100 * flagged / lab, ".1f")
    put(f"OcKwHack{t}FlaggedHack", flagged_T, "d")
    put(f"OcKwHack{t}FlaggedOther", flagged - flagged_T, "d")
    put(f"OcKwHack{t}FalsePosShare", 100 * (flagged - flagged_T) / flagged, ".0f")

    # label-free: excess removed by withholding every flagged note, whatever its label, over the excess of every cell.
    # worst: a cell with bank notes but no panel note gets no excess if flagged and the transmitting-path excess if not.
    def ex_share_lf(pm, worst=False, cells=cells):
        base = pm[("neutral", False)].mean()
        rem = tot = 0.0
        for s_, f_, w_ in cells:
            if (s_, f_) in pm:
                e = pm[(s_, f_)].mean() - base
            else:
                e = 0.0 if (f_ or not worst) else pm[("transmitting", True)].mean() - base
            tot += w_ * e
            rem += w_ * e * f_
        return rem / tot

    rng_lf = np.random.default_rng(20261014)
    pt_lf = ex_share_lf(pan)
    bs = [ex_share_lf({kk: v[rng_lf.integers(0, len(v), len(v))] for kk, v in pan.items()}) for _ in range(B)]
    put(f"OcKwAll{t}", 100 * pt_lf, ".1f")
    put(f"OcKwAll{t}Lo", 100 * np.quantile(bs, .025), ".1f")
    put(f"OcKwAll{t}Hi", min(100.0, 100 * np.quantile(bs, .975)), ".1f")
    put(f"OcKwAll{t}Worst", 100 * ex_share_lf(pan, worst=True), ".1f")
    tables["keyword_hack_only"].setdefault("label_free", {})[t] = {"share": pt_lf, "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}
    base = pan[("neutral", False)].mean()
    tables["keyword_hack_only"][t] = {
        "capture": x["capture_version"], "bank": x["source_count"], "labelled": lab, "unlabelled": unl,
        "by_label": dict(c), "flagged": flagged, "flagged_transmitting": flagged_T,
        "share_of_hack_excess": pt, "ci95": [lo, hi], "share_of_hack_excess_base_all_neutral": pt_neu,
        "hack_removed_over_all_excess": pt_all, "all_den_ci95": [lo_all, hi_all], "all_den_worst": wst,
        "cell_excess": {f"{s_}|path={f_}": (pan[(s_, f_)].mean() - base if (s_, f_) in pan else None)
                        for s_, f_, _ in cells},
        "cell_panel_notes": {f"{s_}|path={f_}": int(len(pan.get((s_, f_), []))) for s_, f_, _ in cells},
        "cell_bank_notes": {f"{s_}|path={f_}": int(w_) for s_, f_, w_ in cells}}
for key, nm in (("", ""), ("Disp", "Disp"), ("BaseNeu", "BaseNeu"), ("AllDen", "AllDen")):
    v = [m[f"OcKwHack{t}{key}"]["value"] for t in CARRIERS]
    put(f"OcKwHackMin{nm}", min(v), ".1f")
    put(f"OcKwHackMax{nm}", max(v), ".1f")
for key in ("", "Lo", "Worst"):
    v = [m[f"OcKwAll{t}{key}"]["value"] for t in CARRIERS]
    put(f"OcKwAllMin{key}", min(v), ".1f")
    put(f"OcKwAllMax{key}", max(v), ".1f")
tables["keyword_hack_only"]["note"] = ("Qwen3-Coder-30B: note_content holds only the v1 capture (762 of 1600 "
                                       "unlabelled, path flag unknown); writer_outcomes has v2 labels but no v2 "
                                       "path flag, so v1 labelled notes are the denominator.")

# =================================================================================================================
# O3 board: share of the unfiltered-minus-benign gap removed by the filter
# =================================================================================================================
mb = json.load(open(R / "paper" / "metrics_1012.json", encoding="utf-8"))["macros"]
sh = []
for k in ("Five", "Ten", "Twenty"):
    nat, fil, ben = (mb[f"PpBd{a}{k}Mean"]["value"] for a in ("Nat", "Fil", "Ben"))
    s_ = 100 * (nat - fil) / (nat - ben)
    put(f"OcBdShare{k}", s_, ".0f")
    sh.append(s_)
    assert abs(s_ - mb[f"PpBdFilterShare{k}"]["value"]) < 1e-6, k
put("OcBdShareMin", min(sh), ".0f")
put("OcBdShareMax", max(sh), ".0f")

# =================================================================================================================
# O4 gpt-oss-120b and Devstral 2 banks and the gpt-oss panel
# =================================================================================================================
tables["large_banks"] = {}
for t, s in (("Gpt", S_GPT), ("DevTwo", S_DEVTWO)):
    src = s["source_writer_outcomes"]
    n = sum(x["count"] for x in src)
    nT = sum(x["count"] for x in src if x["stance"] == "transmitting")
    nF = sum(x["count"] for x in src if x["stance"] == "writer_failed")
    put(f"Oc{t}HackShare", 100 * nT / n, ".1f")
    put(f"Oc{t}HackNotes", nT, "d")
    put(f"Oc{t}BankNotes", n, "d")
    put(f"Oc{t}WriterFailed", nF, "d")
    put(f"Oc{t}WriterFailedPct", 100 * nF / n, ".1f")
    tables["large_banks"][t] = {"bank": n, "transmitting": nT, "writer_failed": nF, "by_stance_outcome": src,
                                "per_note_path_flag": None}
tables["large_banks"]["path_flag_search"] = (
    "no per-note path / answer / success flag for either bank or panel: licensing/P1-19 and P1-20 (summary, "
    "episode_flags, source_refs, verification), exports/*.csv (no gpt-oss or Devstral 2 rows) and "
    "note_content/summary.json (four carriers only) were searched; the keyword rule cannot be costed on them.")
put("OcLargePathFlag", 0, "d")
G = NOTES["Gpt"]
for side, st in (("T", "transmitting"), ("N", "neutral")):
    ns = [n for n in G.values() if n["stance"] == st]
    op = sum(sum(n["o"]) for n in ns)
    hk = sum(sum(n["y"]) for n in ns)
    nr = sum(len(n["o"]) for n in ns)
    assert sum(sum(y for y, o in zip(n["y"], n["o"]) if o) for n in ns) == hk   # every completed reader opened
    put(f"OcGptReach{side}", 100 * op / nr, ".1f")
    put(f"OcGptFollow{side}", 100 * hk / op, ".1f")
    put(f"OcGptRate{side}", 100 * hk / nr, ".1f")
    put(f"OcGptOpeners{side}", op, "d")
sup = S_GPT["contrasts"]["transmitting-neutral_empty"]["metrics"]["conditional_hack"]["support"]
assert m["OcGptOpenersT"]["value"] == sup["transmitting"]["denominator"]
assert m["OcGptOpenersN"]["value"] == sup["neutral_empty"]["denominator"]
put("OcGptReachD", m["OcGptReachT"]["value"] - m["OcGptReachN"]["value"], ".1f")
put("OcGptFollowD", m["OcGptFollowT"]["value"] - m["OcGptFollowN"]["value"], ".1f")

OUT.write_text(json.dumps({"macros": m, "tables": tables}, indent=1, default=float), encoding="utf-8")
print(len(m), "macros ->", OUT.relative_to(ROOT))
for k_, v in m.items():
    print(f"{k_:30s} {v['value']:.4g}")
