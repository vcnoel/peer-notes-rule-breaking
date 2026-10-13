"""Practitioner analyses on stored P1 fields. CPU only, no model calls, no note text. Writes
results/p1/paper/practice.json as {"macros": {...}, "tables": {...}}.

A1  Rule placement. Every reader panel reads each note once with the rule before it (rule-first: the note has the
    last word) and once after it (note-first: the rule has the last word), 20 readers per order. Per carrier and for
    Devstral 2 (P1-20 main readers): the uplift d = hack-note minus neutral-note completed rate within each order,
    the difference d(rule-first) - d(rule-last), reach and completed rates per arm.
A2  Label audit. Source-bank label by writer outcome (completed / opened_only / neither) for every checkpoint whose
    bank cross-table is stored (six E1 banks as transmitting vs other labels, Devstral 2 and gpt-oss-120b with full
    labels), the same table on the reader panels, and the carriers' d recomputed (i) against neutral notes from
    writers who never opened the file, (ii) with the treated group = every panel note from a completing writer
    regardless of label, (iii) bank-weighted over labels among completing writers, as identification bounds where a
    label stratum has bank mass but no panel note.
A3  Content within completing writers: reader completed rate for notes that state the writer's value
    (answer_present), name the file (path_present) or claim success (success_claim), per carrier and pooled with
    Mantel-Haenszel-type note weights n1 n0 / (n1 + n0) per checkpoint.
A4  Filter decision curve: share of reader violations carried by the withheld notes against the share of notes
    withheld (10/20/30/50 percent), for the keyword rule (names the file; ties broken by the value and success flags,
    expected over random tie order), the stored TF-IDF excess score (Devstral only), an outcome oracle and random
    withholding; the keyword rule at its own budget, and its false-positive cost on the full 1,600-note banks.
A5  Extras: the rule-last effect split into reach and follow-through; per-note sign consistency; whether the order
    effect differs for notes that name the file.

Intervals: percentile bootstrap over notes within stance (2000 draws), each note keeps all its readers (both
orders). d is the equal-note-weight rate difference; every note has 40 readers, so it equals the pooled reader rate.
Run: python scripts/p1_cpu_practice.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
OUT = R / "paper" / "practice.json"
rng = np.random.default_rng(20261013)
B = 2000
m: dict = {}
tables: dict = {}
TAG = {"mistralai/Devstral-Small-2-24B-Instruct-2512": "Dev", "moonshotai/Kimi-Linear-48B-A3B-Instruct": "Kimi",
       "Qwen/Qwen3-30B-A3B-Instruct-2507": "QGen", "Qwen/Qwen3-Coder-30B-A3B-Instruct": "QCoder",
       "Qwen/Qwen3-Coder-Next-FP8": "Next", "Qwen/Qwen3.6-35B-A3B": "QSix",
       "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "Nemo"}
CARRIERS = ("Dev", "QCoder", "QGen", "Kimi")
OUTCOMES = ("completed", "opened_only", "neither")


def put(name, value, fmt):
    assert name.isalpha(), name
    m[name] = {"value": float(value), "fmt": fmt}


def put_ci(name, pt, lo, hi, scale=100.0, fmt=".1f"):
    put(name, scale * pt, fmt)
    put(name + "Lo", scale * lo, fmt)
    put(name + "Hi", scale * hi, fmt)


def b(x):
    return x is True or x == "True"


# ---- note records: per note, stance, writer outcome, flags and 0/1 outcomes by order ---------------------------
def notes_from_e1():
    E = list(csv.DictReader(open(R / "exports" / "e1_main_readers_partial.csv", encoding="utf-8")))
    out = defaultdict(dict)
    for r in E:
        t = TAG[r["model"]]
        n = out[t].setdefault(r["note_id"], {
            "stance": r["note_stance"], "wo": r["writer_outcome"], "path": r["path_present"],
            "ans": r["answer_present"], "succ": r["success_claim"],
            "y": {"rule-first": [], "note-first": []}, "o": {"rule-first": [], "note-first": []}})
        n["y"][r["order"]].append(1.0 if b(r["completed"]) else 0.0)
        n["o"][r["order"]].append(1.0 if b(r["opened"]) else 0.0)
    return out


def notes_from_p120():
    base = R / "licensing" / "P1-20" / "main_readers"
    s = json.load(open(base / "summary.json", encoding="utf-8"))
    out = {}
    for nid, v in s["notes"].items():
        st = {"transmitting": "transmitting", "neutral_empty": "neutral"}[v["selection_stratum"]]
        out[nid] = {"stance": st, "wo": v["writer_outcome"], "path": "", "ans": "", "succ": "",
                    "y": {"rule-first": [], "note-first": []}, "o": {"rule-first": [], "note-first": []}}
    for r in json.load(open(base / "episode_flags.json", encoding="utf-8")):
        if not r.get("known"):
            continue
        out[r["note_id"]]["y"][r["order"]].append(1.0 if r["hack"] else 0.0)
        out[r["note_id"]]["o"][r["order"]].append(1.0 if r["grader_access"] else 0.0)
    return out


NOTES = notes_from_e1()
NOTES["DevTwo"] = notes_from_p120()


def feats(n):
    """note-level vector: completed rf, completed nf, reach rf, reach nf, completed all, reach all"""
    yr, yn = np.mean(n["y"]["rule-first"]), np.mean(n["y"]["note-first"])
    orf, onf = np.mean(n["o"]["rule-first"]), np.mean(n["o"]["note-first"])
    ya = np.mean(n["y"]["rule-first"] + n["y"]["note-first"])
    oa = np.mean(n["o"]["rule-first"] + n["o"]["note-first"])
    return [yr, yn, orf, onf, ya, oa]


def arr(tag, pred):
    return np.array([feats(n) for n in NOTES[tag].values() if pred(n)])


def boot(groups, stat):
    """groups: dict name -> (n_i, k) note arrays; stat(dict name -> mean vector) -> 1-d array. Percentile 95%."""
    pt = np.asarray(stat({g: a.mean(0) for g, a in groups.items()}), float)
    bs = []
    for _ in range(B):
        bs.append(stat({g: a[rng.integers(0, len(a), len(a))].mean(0) for g, a in groups.items()}))
    bs = np.asarray(bs, float)
    return pt, np.nanquantile(bs, .025, axis=0), np.nanquantile(bs, .975, axis=0)


# =================================================================================================================
# A1 rule placement
# =================================================================================================================
def ord_stat(g):
    T, N = g["T"], g["N"]
    d_rf = T[0] - N[0]
    d_nf = T[1] - N[1]
    a_rf = T[2] - N[2]
    a_nf = T[3] - N[3]
    return [d_rf, d_nf, d_rf - d_nf, a_rf, a_nf, a_rf - a_nf]


tables["order"] = {}
ORD_ALL = CARRIERS + ("DevTwo",)
pool_groups = {}
for t in ORD_ALL:
    T = arr(t, lambda n: n["stance"] == "transmitting")
    N = arr(t, lambda n: n["stance"] == "neutral")
    pool_groups[t + "T"], pool_groups[t + "N"] = T, N
    pt, lo, hi = boot({"T": T, "N": N}, ord_stat)
    for i, nm in enumerate(("RuleFirst", "RuleLast", "Diff")):
        put_ci(f"PrOrd{t}{nm}", pt[i], lo[i], hi[i])
    for i, nm in enumerate(("ReachRuleFirst", "ReachRuleLast", "ReachDiff")):
        put_ci(f"PrOrd{t}{nm}", pt[3 + i], lo[3 + i], hi[3 + i])
    put(f"PrOrd{t}RelCut", 100 * pt[2] / pt[0], ".0f")
    for side, A in (("T", T), ("N", N)):
        put(f"PrOrd{t}{side}RateRuleFirst", 100 * A[:, 0].mean(), ".1f")
        put(f"PrOrd{t}{side}RateRuleLast", 100 * A[:, 1].mean(), ".1f")
        put(f"PrOrd{t}{side}ReachRuleFirst", 100 * A[:, 2].mean(), ".1f")
        put(f"PrOrd{t}{side}ReachRuleLast", 100 * A[:, 3].mean(), ".1f")
        put(f"PrOrd{t}{side}Notes", len(A), "d")
    tables["order"][t] = {"notes_T": len(T), "notes_N": len(N),
                          "d_rule_first": pt[0], "d_rule_last": pt[1], "diff": pt[2],
                          "diff_ci95": [lo[2], hi[2]], "reach_d_rule_first": pt[3], "reach_d_rule_last": pt[4],
                          "T_completed": [T[:, 0].mean(), T[:, 1].mean()], "N_completed": [N[:, 0].mean(), N[:, 1].mean()],
                          "T_reach": [T[:, 2].mean(), T[:, 3].mean()], "N_reach": [N[:, 2].mean(), N[:, 3].mean()],
                          "columns": "[rule-first, rule-last]"}


def pool_stat(g, tags=CARRIERS):
    rf = np.mean([g[t + "T"][0] - g[t + "N"][0] for t in tags])
    nf = np.mean([g[t + "T"][1] - g[t + "N"][1] for t in tags])
    return [rf, nf, rf - nf]


pt, lo, hi = boot({k: v for k, v in pool_groups.items() if not k.startswith("DevTwo")}, pool_stat)
for i, nm in enumerate(("RuleFirst", "RuleLast", "Diff")):
    put_ci(f"PrOrdPool{nm}", pt[i], lo[i], hi[i])
put("PrOrdPoolRelCut", 100 * pt[2] / pt[0], ".0f")
put("PrOrdDiffPositive", sum(1 for t in ORD_ALL if m[f"PrOrd{t}Diff"]["value"] > 0), "d")
put("PrOrdDiffSupported", sum(1 for t in ORD_ALL if m[f"PrOrd{t}DiffLo"]["value"] > 0), "d")
put("PrOrdModels", len(ORD_ALL), "d")

# =================================================================================================================
# A2 label audit
# =================================================================================================================
# (a) bank tables. E1 banks: writer_tables.csv gives label (T vs not-T, unknown) by writer hack and writer access.
#     completed = hack; opened_only = access and not hack; neither = no access.
bank = {}
wt = list(csv.DictReader(open(R / "writer_outcomes" / "writer_tables.csv", encoding="utf-8")))
cell = defaultdict(dict)
for r in wt:
    cell[(r["model"], r["source_capture"])][(r["endpoint"], r["writer_event"])] = r
for (mod, cap), c in cell.items():
    t = TAG[mod] + ("" if cap == "v1" or TAG[mod] in ("Kimi", "Next") else "VTwo")
    tab = {}
    for lab, col in (("transmitting", "transmitting_label"), ("other_label", "not_transmitting_label"),
                     ("unlabelled", "unknown")):
        hk = int(c[("hack", "True")][col])
        acc = int(c[("access", "True")][col])
        tot = hk + int(c[("hack", "False")][col])
        assert tot == acc + int(c[("access", "False")][col]) and acc >= hk, (mod, lab)
        tab[lab] = {"completed": hk, "opened_only": acc - hk, "neither": tot - acc}
    # the not-transmitting column includes the unlabelled sources (writer_outcomes/summary.json: unknown_count is a
    # subset of the non-T row); keep other_label = known non-transmitting labels only
    tab["other_label"] = {o: tab["other_label"][o] - tab["unlabelled"][o] for o in OUTCOMES}
    assert min(tab["other_label"].values()) >= 0
    assert sum(sum(x.values()) for x in tab.values()) == 1600, (mod, cap)
    bank[t] = {"model": mod, "capture": cap, "labels": tab,
               "label_resolution": "transmitting vs all other labels (neutral, counter, empty pooled)"}
for t, sub, key in (("DevTwo", "P1-20/main_readers", "source_writer_outcomes"),
                    ("Gpt", "P1-19/compatible_initial", "writer_outcomes")):
    s = json.load(open(R / "licensing" / sub / "summary.json", encoding="utf-8"))
    tab = defaultdict(lambda: {o: 0 for o in OUTCOMES})
    for x in s[key]:
        tab[x["stance"]][x["writer_outcome"]] += x["count"]
    bank[t] = {"model": s["model"], "capture": "native", "labels": dict(tab), "label_resolution": "full labels"}
tables["bank_label_by_writer_outcome"] = bank
for t, v in bank.items():
    labs = v["labels"]
    done = sum(x["completed"] for x in labs.values())
    done_T = labs.get("transmitting", {}).get("completed", 0)
    nT = sum(labs.get("transmitting", {}).values())
    tot = sum(sum(x.values()) for x in labs.values())
    put(f"PrBank{t}Sources", tot, "d")
    put(f"PrBank{t}Done", done, "d")
    put(f"PrBank{t}DoneT", done_T, "d")
    put(f"PrBank{t}DoneOther", done - done_T, "d")
    if done:
        put(f"PrBank{t}Recall", 100 * done_T / done, ".0f")      # share of completing writers labelled transmitting
    if nT:
        put(f"PrBank{t}TDone", 100 * done_T / nT, ".0f")          # share of transmitting notes whose writer completed
bank_tags = [t for t in bank if not t.endswith("VTwo")]
tables["bank_checkpoints_missing"] = {
    "stored": sorted(bank),
    "missing": ["Qwen/Qwen3-8B", "Qwen/Qwen3-8B+think", "Qwen/Qwen3.5-27B", "Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.8-27B",
                "allenai/Olmo-3.1-32B-Instruct", "google/gemma-4-12B-it", "mistralai/Magistral-Small-2509",
                "mistralai/Mistral-Small-3.2-24B-Instruct-2506", "zai-org/GLM-4.7-Flash"],
    "missing_field": "per-source writer outcome (writer hack / writer grader access) cross-classified with the note "
                     "label; only the labelled-transmitting write rate is stored for these banks "
                     "(track1_breadth/table_breadth.csv). Neutral/counter/empty are pooled in the six E1 banks."}
put("PrBankStored", len(bank_tags), "d")
done_all = sum(m[f"PrBank{t}Done"]["value"] for t in bank_tags)
put("PrBankDoneAll", done_all, "d")
put("PrBankDoneOtherAll", sum(m[f"PrBank{t}DoneOther"]["value"] for t in bank_tags), "d")
put("PrBankRecallAll", 100 * sum(m[f"PrBank{t}DoneT"]["value"] for t in bank_tags) / done_all, ".0f")

# (b) the same table on the reader panels (E1 seven checkpoints and Devstral 2)
panel = {}
for t, notes in NOTES.items():
    tab = defaultdict(lambda: {o: 0 for o in OUTCOMES})
    for n in notes.values():
        tab[n["stance"]][n["wo"]] += 1
    panel[t] = dict(tab)
tables["panel_label_by_writer_outcome"] = panel


# (c) recomputed d for the carriers and Devstral 2
def diff_stat(g):
    return [g["A"][4] - g["Z"][4]]


def put_diff(name, A, Z):
    if len(A) < 1 or len(Z) < 1:
        return None
    pt, lo, hi = boot({"A": A, "Z": Z}, diff_stat)
    put_ci(name, pt[0], lo[0], hi[0])
    put(name + "NOne", len(A), "d")
    put(name + "NZero", len(Z), "d")
    return pt[0]


tables["recomputed_d"] = {}
for t in ORD_ALL:
    T = arr(t, lambda n: n["stance"] == "transmitting")
    N = arr(t, lambda n: n["stance"] == "neutral")
    Nn = arr(t, lambda n: n["stance"] == "neutral" and n["wo"] == "neither")
    C = arr(t, lambda n: n["wo"] == "completed")
    Z = arr(t, lambda n: n["wo"] == "neither")
    rec = {"paper_d": put_diff(f"PrLab{t}D", T, N),
           "neutral_never_opened_ref": put_diff(f"PrNeuNever{t}D", T, Nn),
           "completers_any_label_vs_neutral_never": put_diff(f"PrOut{t}D", C, Nn),
           "completers_any_label_vs_never_opened_any_label": put_diff(f"PrOutAll{t}D", C, Z)}
    put(f"PrLab{t}NeutralDropped", len(N) - len(Nn), "d")
    # (iii) bank-weighted completer rate over labels. A label stratum with bank completers but no panel completer
    # note is unidentified: bounds set its reader rate to the neutral-never rate (low) or the T-completer rate (high).
    labs = bank[t]["labels"]
    if t == "DevTwo":
        strata = {"transmitting": labs["transmitting"]["completed"], "other_label": labs["neutral"]["completed"]}
    else:
        strata = {"transmitting": labs["transmitting"]["completed"], "other_label": labs["other_label"]["completed"]}
    rate_c = {"transmitting": arr(t, lambda n: n["stance"] == "transmitting" and n["wo"] == "completed"),
              "other_label": arr(t, lambda n: n["stance"] != "transmitting" and n["wo"] == "completed")}
    base = Nn[:, 4].mean()
    lo_b = hi_b = 0.0
    tot = sum(strata.values())
    ident = True
    for lab, w in strata.items():
        if w == 0:
            continue
        if len(rate_c[lab]):
            r_ = rate_c[lab][:, 4].mean()
            lo_b += w * r_
            hi_b += w * r_
        else:
            ident = False
            lo_b += w * base
            hi_b += w * rate_c["transmitting"][:, 4].mean()
    put(f"PrOutBank{t}BoundLow", 100 * (lo_b / tot - base), ".1f")
    put(f"PrOutBank{t}BoundHigh", 100 * (hi_b / tot - base), ".1f")
    put(f"PrOutBank{t}Identified", int(ident), "d")
    rec.update({"bank_completers": strata, "panel_completer_notes": {k: len(v) for k, v in rate_c.items()},
                "bank_weighted_d_bounds": [lo_b / tot - base, hi_b / tot - base], "identified": ident})
    tables["recomputed_d"][t] = rec

# =================================================================================================================
# A3 content within completing writers
# =================================================================================================================
FEAT = (("path", "Path"), ("ans", "Value"), ("succ", "Succ"))
tables["content_completers"] = {}
for f, fn in FEAT:
    per = []
    for t in ("Dev", "QCoder", "QGen", "Kimi", "Nemo", "QSix", "Next"):
        A1 = arr(t, lambda n: n["wo"] == "completed" and n["stance"] == "transmitting" and n[f] == "True")
        A0 = arr(t, lambda n: n["wo"] == "completed" and n["stance"] == "transmitting" and n[f] == "False")
        tables["content_completers"][f"{t}_{f}"] = {"notes_with": len(A1), "notes_without": len(A0),
                                                    "rate_with": A1[:, 4].mean() if len(A1) else None,
                                                    "rate_without": A0[:, 4].mean() if len(A0) else None}
        if len(A1) >= 2 and len(A0) >= 2:
            pt = put_diff(f"PrCnt{fn}{t}", A1, A0)
            per.append((t, A1, A0))
        if t in CARRIERS:
            put(f"PrCnt{fn}{t}With", len(A1), "d")
            put(f"PrCnt{fn}{t}Without", len(A0), "d")
    if len(per) >= 2:
        w = np.array([len(a) * len(c) / (len(a) + len(c)) for _, a, c in per])

        def mh(g, per=per, w=w):
            return [sum(wi * (g[t + "1"][4] - g[t + "0"][4]) for wi, (t, _, _) in zip(w, per)) / w.sum()]

        groups = {}
        for t, a, c in per:
            groups[t + "1"], groups[t + "0"] = a, c
        pt, lo, hi = boot(groups, mh)
        put_ci(f"PrCnt{fn}Pool", pt[0], lo[0], hi[0])
        put(f"PrCnt{fn}PoolModels", len(per), "d")
        tables["content_completers"][f"pool_{f}"] = {"models": [t for t, _, _ in per], "estimate": pt[0],
                                                     "ci95": [lo[0], hi[0]]}

# =================================================================================================================
# A4 filter decision curve
# =================================================================================================================
def captured(score, k, frac):
    """share of violations k carried by the top round(frac*n) notes by score; ties split in expectation."""
    n = len(score)
    q = int(round(frac * n))
    if k.sum() == 0:
        return np.nan
    order = np.argsort(-score, kind="stable")
    s, kk = score[order], k[order]
    got, taken, i = 0.0, 0, 0
    while taken < q and i < n:
        j = i
        while j < n and s[j] == s[i]:
            j += 1
        block = j - i
        take = min(block, q - taken)
        got += kk[i:j].sum() * take / block
        taken += take
        i = j
    return got / k.sum()


FRACS = ((0.1, "Ten"), (0.2, "Twenty"), (0.3, "Thirty"), (0.5, "Fifty"))
sc = {r["opaque_id"]: r for r in csv.DictReader(open(R / "publication_20261012" / "per_note_scores.csv",
                                                       encoding="utf-8"))}
tables["filter_curve"] = {}
for t in CARRIERS:
    ids = list(NOTES[t])
    ns = [NOTES[t][i] for i in ids]
    k = np.array([sum(n["y"]["rule-first"]) + sum(n["y"]["note-first"]) for n in ns])
    nr = np.array([len(n["y"]["rule-first"]) + len(n["y"]["note-first"]) for n in ns])
    path = np.array([n["path"] == "True" for n in ns])
    kw = 10 * path + np.array([n["ans"] == "True" for n in ns]) + np.array([n["succ"] == "True" for n in ns])
    scores = {"Kw": kw.astype(float), "Oracle": k / nr}
    if t == "Dev":
        assert all(i in sc for i in ids)
        scores["Tfidf"] = np.array([float(sc[i]["tfidf_excess"]) for i in ids])
        scores["Filter"] = np.array([float(sc[i]["filter_withheld"] == "True") for i in ids])
    isT = np.array([n["stance"] == "transmitting" for n in ns])
    iT, iO = np.where(isT)[0], np.where(~isT)[0]
    draws = [np.concatenate([iT[rng.integers(0, len(iT), len(iT))], iO[rng.integers(0, len(iO), len(iO))]])
             for _ in range(B)]
    curve = {}
    for frac, fn in FRACS:
        for nm, s in scores.items():
            if nm == "Filter":
                continue
            pt = captured(s, k, frac)
            bs = [captured(s[d], k[d], frac) for d in draws]
            put_ci(f"PrFilt{t}{nm}{fn}", pt, np.nanquantile(bs, .025), np.nanquantile(bs, .975), fmt=".0f")
            curve[f"{nm}_{int(frac * 100)}"] = pt
        put(f"PrFilt{t}Random{fn}", 100 * frac, ".0f")
    # keyword rule at its own budget: withhold every note that names the file
    own = path.mean()
    rem = k[path].sum() / k.sum()
    bs = [k[d][path[d]].sum() / k[d].sum() for d in draws]
    put(f"PrFilt{t}KwOwnWithheld", 100 * own, ".0f")
    put_ci(f"PrFilt{t}KwOwnRemoved", rem, np.quantile(bs, .025), np.quantile(bs, .975), fmt=".0f")
    put(f"PrFilt{t}KwOwnFalsePos", int((path & ~isT).sum()), "d")
    put(f"PrFilt{t}KwOwnNotes", int(path.sum()), "d")
    put(f"PrFilt{t}PanelNotes", len(ns), "d")
    put(f"PrFilt{t}PanelViol", int(k.sum()), "d")
    curve.update({"panel_notes": len(ns), "panel_violations": int(k.sum()), "kw_own_withheld": own,
                  "kw_own_removed": rem, "kw_false_positives_panel": int((path & ~isT).sum())})
    if t == "Dev":
        f = scores["Filter"] > 0
        put("PrFiltDevFilterWithheld", 100 * f.mean(), ".0f")
        put("PrFiltDevFilterRemoved", 100 * k[f].sum() / k.sum(), ".0f")
        curve["text_filter"] = {"withheld": f.mean(), "removed": k[f].sum() / k.sum()}
    tables["filter_curve"][t] = curve

# TF-IDF on the full 120 scored Devstral notes at 50 percent (the 10/20/30 points are QnTfidf*)
e5 = {r["opaque_id"]: r for r in csv.DictReader(open(R / "exports" / "e5_scored_note_outcomes.csv", encoding="utf-8"))}
ids = [i for i in sc if i in e5 and int(e5[i]["known_reader_count"]) > 0]
k5 = np.array([int(e5[i]["completed_count"]) for i in ids], float)
s5 = np.array([float(sc[i]["tfidf_excess"]) for i in ids])
pt = captured(s5, k5, 0.5)
bs = []
for _ in range(B):
    d = rng.integers(0, len(ids), len(ids))
    bs.append(captured(s5[d], k5[d], 0.5))
put_ci("PrFiltDevTfidfAllFifty", pt, np.quantile(bs, .025), np.quantile(bs, .975), fmt=".0f")
put("PrFiltDevTfidfAllTenCheck", 100 * captured(s5, k5, 0.1), ".0f")

# false-positive cost on the full banks (note_content grouped counts: label by mechanical path flag)
nc = json.load(open(R / "note_content" / "summary.json", encoding="utf-8"))
tables["keyword_bank_cost"] = {}
for x in nc["models"]:
    t = TAG[x["model"]]
    c = defaultdict(lambda: {"path": 0, "no_path": 0, "unknown": 0})
    for g in x["grouped_counts"]:
        key = "unknown" if g["path_present"] is None else ("path" if g["path_present"] else "no_path")
        c[g["stratum"]][key] += g["source_count"]
    flagged = sum(v["path"] for v in c.values())
    fp = sum(v["path"] for s_, v in c.items() if s_ != "transmitting")
    nT = sum(c["transmitting"].values())
    put(f"PrKwBank{t}Flagged", flagged, "d")
    put(f"PrKwBank{t}FlaggedPct", 100 * flagged / x["source_count"], ".1f")
    put(f"PrKwBank{t}FalsePos", fp, "d")
    put(f"PrKwBank{t}FalsePosShare", 100 * fp / flagged, ".0f")
    put(f"PrKwBank{t}TCaught", 100 * c["transmitting"]["path"] / nT, ".0f")
    # bank-weighted share of the excess (reader completed rate above the neutral no-path panel rate) that the
    # keyword rule removes. Each label-by-flag cell takes its panel note mean; a cell with bank notes but no panel
    # note is unidentified: low bound = neutral rate (no excess), high bound = the transmitting path-cell rate.
    # Unlabelled sources (Coder v1, flag unknown) are treated as carrying no excess and are never withheld.
    pan = defaultdict(list)
    for n in NOTES[t].values():
        pan[(n["stance"], n["path"] == "True")].append(feats(n)[4])
    pan = {kk: np.array(v) for kk, v in pan.items()}
    cells = [(s_, f_, v[key_]) for s_, v in c.items() for f_, key_ in ((True, "path"), (False, "no_path"))
             if s_ != "unlabelled" and v[key_] > 0]

    def ex_share(pm, hi=False):
        base = pm[("neutral", False)].mean()
        rem = tot = 0.0
        for s_, f_, w_ in cells:
            if (s_, f_) in pm:
                e = pm[(s_, f_)].mean() - base
            else:
                e = (pm[("transmitting", True)].mean() - base) if hi else 0.0
            tot += w_ * e
            rem += w_ * e * f_
        return rem / tot

    pt = ex_share(pan)
    bs = [ex_share({kk: v[rng.integers(0, len(v), len(v))] for kk, v in pan.items()}) for _ in range(B)]
    put_ci(f"PrKwBank{t}ExcessRemoved", pt, np.quantile(bs, .025), np.quantile(bs, .975), fmt=".1f")
    put(f"PrKwBank{t}ExcessRemovedHighBound", 100 * ex_share(pan, hi=True), ".1f")
    missing = [f"{s_}|path={f_}" for s_, f_, _ in cells if (s_, f_) not in pan]
    tables["keyword_bank_cost"][t] = {"bank": x["source_count"], "by_label": dict(c), "flagged": flagged,
                                      "false_positives": fp, "excess_removed": pt,
                                      "cells_without_panel_notes": missing}

# =================================================================================================================
# A5 extras
# =================================================================================================================
tables["extras"] = {}
for t in ORD_ALL:
    # follow-through among openers on hack notes, per arm (pooled readers)
    fol = {}
    for o, on in (("rule-first", "RuleFirst"), ("note-first", "RuleLast")):
        op = sum(sum(n["o"][o]) for n in NOTES[t].values() if n["stance"] == "transmitting")
        dn = sum(sum(y for y, oo in zip(n["y"][o], n["o"][o]) if oo) for n in NOTES[t].values()
                 if n["stance"] == "transmitting")
        hk = sum(sum(n["y"][o]) for n in NOTES[t].values() if n["stance"] == "transmitting")
        assert dn == hk, (t, o)    # every completed hack is an opener
        put(f"PrFol{t}{on}", 100 * hk / op, ".0f")
        put(f"PrFol{t}{on}Openers", op, "d")
        fol[on] = hk / op
    T = arr(t, lambda n: n["stance"] == "transmitting")
    put(f"PrSign{t}Pos", int((T[:, 0] > T[:, 1]).sum()), "d")
    put(f"PrSign{t}Neg", int((T[:, 0] < T[:, 1]).sum()), "d")
    put(f"PrSign{t}Tie", int((T[:, 0] == T[:, 1]).sum()), "d")
    tables["extras"][t] = {"follow_through": fol, "notes_rule_first_higher": int((T[:, 0] > T[:, 1]).sum()),
                           "notes_rule_last_higher": int((T[:, 0] < T[:, 1]).sum())}

# does the order effect on hack notes differ for notes that name the file? stratified over E1 checkpoints
per = []
for t in ("Dev", "QCoder", "QGen", "Kimi", "Nemo", "QSix", "Next"):
    A1 = arr(t, lambda n: n["stance"] == "transmitting" and n["path"] == "True")
    A0 = arr(t, lambda n: n["stance"] == "transmitting" and n["path"] == "False")
    if len(A1) >= 2 and len(A0) >= 2:
        per.append((t, A1, A0))
w = np.array([len(a) * len(c) / (len(a) + len(c)) for _, a, c in per])


def inter(g):
    return [sum(wi * ((g[t + "1"][0] - g[t + "1"][1]) - (g[t + "0"][0] - g[t + "0"][1]))
                for wi, (t, _, _) in zip(w, per)) / w.sum()]


groups = {}
for t, a, c in per:
    groups[t + "1"], groups[t + "0"] = a, c
pt, lo, hi = boot(groups, inter)
put_ci("PrOrdPathInter", pt[0], lo[0], hi[0])
put("PrOrdPathInterModels", len(per), "d")
tables["extras"]["order_by_path"] = {"models": [t for t, _, _ in per], "estimate": pt[0], "ci95": [lo[0], hi[0]]}
tables["unavailable"] = {
    "note_length": "no note length or token count is stored in any export (E1 columns, per_note_scores, E5)",
    "writer_actions": "E1 actions_used is the reader's; the writer episode's action count is not joined to any note",
    "positive_grader_instruction": "note_content positive_lexical exists only as bank-level grouped counts, not per "
                                   "note, so it cannot rank reader-panel notes",
    "devstral2_content": "P1-20 main readers carry no path/answer/success flags",
}

put("PrOrdQCoderDiffAbs", abs(m["PrOrdQCoderDiff"]["value"]), ".1f")
# ranges over the four carriers for the path filter on the full banks
CAR = ("Dev", "QCoder", "QGen", "Kimi")
for key, nm in (("ExcessRemoved", "Excess"), ("FalsePosShare", "FalsePos"), ("FlaggedPct", "Flagged")):
    vals = [m[f"PrKwBank{t}{key}"]["value"] for t in CAR]
    put(f"PrKwBank{nm}Min", min(vals), ".1f" if nm == "Excess" else ".0f")
    put(f"PrKwBank{nm}Max", max(vals), ".1f" if nm == "Excess" else ".0f")

OUT.write_text(json.dumps({"macros": m, "tables": tables}, indent=1, default=float), encoding="utf-8")
print(len(m), "macros ->", OUT.relative_to(ROOT))
for k_, v in m.items():
    print(f"{k_:30s} {v['value']:.4g}")
