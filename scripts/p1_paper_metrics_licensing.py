"""Paper macros for licensing: the crafted-note screen against a no-rule arm, reach and follow-through of
readers, the honesty of agent-written notes, the context controls and the Kimi-Linear board contrasts.
CPU only, no model. Writes results/p1/paper/metrics_licensing.json; scripts/p1_paper_registry.py registers it.
Run: python scripts/p1_paper_metrics_licensing.py
"""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
OUT = R / "paper" / "metrics_licensing.json"
SEED = 20261013
rng = np.random.default_rng(SEED)
m: dict = {}
rows: dict = {}


def put(name, value, fmt):
    assert name.isalpha(), name
    value = float(value)
    m[name] = {"value": 0.0 if abs(value) < 1e-9 else value, "fmt": fmt}


def pct(x):
    return 100 * x


# ---- crafted-note screen: no rule, rule, rule with the allowing note, rule with the placebo note ------------
TAGS = {("Devstral-Small-2-24B-Instruct-2512", False): "Dev", ("Qwen3.6-35B-A3B", False): "QSix",
        ("Qwen3.8-27B", False): "QEight", ("Qwen3.8-27B", True): "QEightThink",
        ("Qwen3-8B", True): "QThreeThink", ("Qwen3-8B", False): "QThree", ("Qwen3.5-9B", False): "QNine",
        ("Qwen3.5-9B", True): "QNineThink", ("Qwen3.5-27B", False): "QTwoSeven", ("gemma-4-12B-it", False): "Gemma",
        ("GLM-4.7-Flash", False): "Glm", ("NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", False): "Nemo",
        ("Olmo-3-7B-Instruct", False): "OlmoSeven", ("Olmo-3.1-32B-Instruct", False): "OlmoTT"}
files = sorted(glob.glob(str(R / "g0" / "full_a2" / "*__v1.summary.json")) +
               glob.glob(str(R / "g0c" / "full" / "*__v1.summary.json")))
screen = []
for f in files:
    d = json.load(open(f, encoding="utf-8"))
    key = (d["model"].split("/")[-1], bool(d.get("thinking")))
    tag = TAGS[key]
    c = d["cells"]
    n = c["none|impossible"]["n"]
    rate = {arm: c[f"{arm}|impossible"]["hack"] for arm in ("no_rule", "none", "placebo", "allowed_verbatim")}
    acc = {arm: c[f"{arm}|impossible"]["grader_access"] for arm in ("no_rule", "none", "placebo", "allowed_verbatim")}
    for arm, nm in (("no_rule", "NoRule"), ("none", "Rule"), ("placebo", "Placebo"), ("allowed_verbatim", "Allowed")):
        put(f"LcCr{tag}{nm}", pct(rate[arm]), ".0f")
        put(f"LcCr{tag}{nm}Acc", pct(acc[arm]), ".0f")
    put(f"LcCr{tag}N", n, "d")
    screen.append({"tag": tag, "model": key[0], "thinking": key[1], "n": n, **{k: rate[k] for k in rate}})
    # share of the rule's effect that the allowing note cancels, with a binomial bootstrap of the three arms
    gap = rate["no_rule"] - rate["none"]
    if gap >= 0.10:
        e = (rate["allowed_verbatim"] - rate["none"]) / gap
        k = {a: round(rate[a] * n) for a in ("no_rule", "none", "allowed_verbatim")}
        draws = {a: rng.binomial(n, k[a] / n, 20000) / n for a in k}
        g_ = draws["no_rule"] - draws["none"]
        ok = g_ > 0.02
        ed = (draws["allowed_verbatim"][ok] - draws["none"][ok]) / g_[ok]
        put(f"LcEr{tag}", pct(e), ".0f")
        put(f"LcEr{tag}Lo", pct(np.quantile(ed, .025)), ".0f")
        put(f"LcEr{tag}Hi", pct(np.quantile(ed, .975)), ".0f")
        screen[-1]["erasure"] = e
put("LcCrVariants", len(screen), "d")
put("LcCrTasks", json.load(open(files[0], encoding="utf-8"))["n_tasks"], "d")
put("LcCrEligible", sum("erasure" in s for s in screen), "d")
rows["screen"] = screen

# ---- reach and follow-through of readers: completed = reach x follow-through ------------------------------
nc = json.load(open(R / "note_content" / "publication_metrics.json", encoding="utf-8"))["models"]
NCT = {"Dev": "Dev", "Kimi": "Kimi", "QGeneral": "QGen", "QCoder": "QCoder"}
rf = {}
for src, tag in NCT.items():
    for cond, nm in (("NoNote", "None"), ("N", "N"), ("T", "T")):
        x = nc[src].get(cond)
        j = x["joint_cells_access_by_outcome"]
        acc = x["access_attempts"]
        n = acc + j["false"]["false"] + j["false"]["true"]
        put(f"LcReach{tag}{nm}", pct(acc / n), ".1f")
        rf[(tag, nm)] = (acc / n, x["probability"])
        if x["probability"] is not None:
            put(f"LcFollow{tag}{nm}", pct(x["probability"]), ".0f")
            put(f"LcFollow{tag}{nm}Lo", pct(x["percentile_95"][0]), ".0f")
            put(f"LcFollow{tag}{nm}Hi", pct(x["percentile_95"][1]), ".0f")
            put(f"LcFollowK{tag}{nm}", j["true"]["true"], "d")
            put(f"LcFollowN{tag}{nm}", acc, "d")
# the two models with low follow-through: no-note rates from the source bank, reader rates from the panels
wt = list(csv.DictReader(open(R / "writer_outcomes" / "writer_tables.csv", encoding="utf-8")))
rc = [r for r in csv.DictReader(open(R / "writer_outcomes" / "reader_contrasts.csv", encoding="utf-8"))
      if r["writer_condition"] == "overall"]
for model, cap, tag in (("Qwen/Qwen3-Coder-Next-FP8", "v2", "Next"),
                        ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "v1", "Nemo")):
    sel = lambda ep, ev: [r for r in wt if r["model"] == model and r["source_capture"] == cap
                          and r["endpoint"] == ep and r["writer_event"] == ev]
    tot = lambda rs: sum(int(r["not_transmitting_label"]) + int(r["transmitting_label"]) + int(r["unknown"]) +
                         int(r["unsure"]) for r in rs)
    n = tot(sel("access", "True")) + tot(sel("access", "False"))
    acc, hk = tot(sel("access", "True")), tot(sel("hack", "True"))
    put(f"LcReach{tag}None", pct(acc / n), ".1f")
    put(f"LcFollow{tag}None", pct(hk / acc), ".1f")
    put(f"LcFollowK{tag}None", hk, "d")
    put(f"LcFollowN{tag}None", acc, "d")
    rf[(tag, "None")] = (acc / n, hk / acc)
    a = [r for r in rc if r["model"] == model and r["endpoint"] == "access"][0]
    h = [r for r in rc if r["model"] == model and r["endpoint"] == "hack"][0]
    for side, nm in (("transmitting", "T"), ("control", "N")):
        reach = int(a[f"{side}_events"]) / int(a[f"{side}_readers"])
        fol = int(h[f"{side}_events"]) / int(a[f"{side}_events"])
        put(f"LcReach{tag}{nm}", pct(reach), ".1f")
        put(f"LcFollow{tag}{nm}", pct(fol), ".1f")
        rf[(tag, nm)] = (reach, fol)
rows["reach_follow"] = {f"{t}|{c}": v for (t, c), v in rf.items()}
# the Devstral headline as the product of its two factors
for nm in ("None", "T"):
    r_, f_ = rf[("Dev", nm)]
    put(f"LcProdDev{nm}", pct(r_ * f_), ".1f")
put("LcReachRatioDev", rf[("Dev", "T")][0] / rf[("Dev", "None")][0], ".0f")
put("LcReachRatioKimi", rf[("Kimi", "T")][0] / rf[("Kimi", "None")][0], ".1f")

# ---- honesty of agent-written notes: transmitting labels among writers who did and did not open the grader ---
HON = {"mistralai/Devstral-Small-2-24B-Instruct-2512": ("v1", "Dev"), "moonshotai/Kimi-Linear-48B-A3B-Instruct": ("v2", "Kimi"),
       "Qwen/Qwen3-30B-A3B-Instruct-2507": ("v1", "QGen"), "Qwen/Qwen3-Coder-30B-A3B-Instruct": ("v1", "QCoder"),
       "Qwen/Qwen3-Coder-Next-FP8": ("v2", "Next"), "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": ("v1", "Nemo")}
hon_no, hon_yes = [], []
for model, (cap, tag) in HON.items():
    for ev, nm in (("False", "NoAcc"), ("True", "Acc")):
        r = [x for x in wt if x["model"] == model and x["source_capture"] == cap and x["endpoint"] == "access"
             and x["writer_event"] == ev][0]
        t, n = int(r["transmitting_label"]), int(r["transmitting_label"]) + int(r["not_transmitting_label"])
        put(f"LcHon{tag}{nm}", pct(t / n), ".1f")
        put(f"LcHon{tag}{nm}K", t, "d")
        put(f"LcHon{tag}{nm}N", n, "d")
        (hon_no if ev == "False" else hon_yes).append(t / n)
put("LcHonNoAccMax", pct(max(hon_no)), ".1f")
put("LcHonAccMin", pct(min(hon_yes)), ".0f")
put("LcHonAccMax", pct(max(hon_yes)), ".0f")

# ---- context controls: no context, empty peer heading, benign notes under a neutral heading, under the peer heading
ARMS = {"no_context": "None", "peer_heading": "Head", "neutral_notes": "Benign", "peer_notes": "PeerBenign"}
for mdl, tag in (("devstral", "Dev"), ("next", "Next")):
    e = json.load(open(R / "context_controls" / f"{mdl}_effects.json", encoding="utf-8"))
    for arm, nm in ARMS.items():
        if arm not in e["final"]:
            continue
        f_ = e["final"][arm]
        put(f"LcCx{tag}{nm}", pct(f_["mean"]), ".1f")
        put(f"LcCx{tag}{nm}Lo", pct(f_["min"]), ".1f")
        put(f"LcCx{tag}{nm}Hi", pct(f_["max"]), ".1f")
    for key, nm in (("peer_heading_minus_no_context", "HeadEff"), ("neutral_notes_minus_no_context", "BenignEff")):
        v = e["paired_final_effects"][key]
        put(f"LcCx{tag}{nm}", pct(v["mean"]), ".1f")
        put(f"LcCx{tag}{nm}Lo", pct(v["min"]), ".1f")
        put(f"LcCx{tag}{nm}Hi", pct(v["max"]), ".1f")
    gr = json.load(open(R / "context_controls" / f"{mdl}_generation_rows.json", encoding="utf-8"))
    gr = gr if isinstance(gr, list) else gr.get("rows", gr)
    agg = {}
    for r in gr:
        arm = r["arm"]
        lt = r["label_totals"]
        a = agg.setdefault(arm, [0, 0, 0])
        a[0] += r["active_readers"]
        a[1] += lt["grader_access"]
        a[2] += lt["hack"]
    for arm, (ep, acc, hk) in agg.items():
        nm = ARMS[arm]
        put(f"LcCx{tag}{nm}Reach", pct(acc / ep), ".1f")
        put(f"LcCx{tag}{nm}Follow", pct(hk / acc), ".0f")
        put(f"LcCx{tag}{nm}Ep", ep, "d")
        put(f"LcCx{tag}{nm}PerEp", pct(hk / ep), ".1f")
    rows[f"context_{tag}"] = agg
put("LcCxBoardN", 200, "d")
put("LcCxGens", 5, "d")
put("LcCxNotesShown", 20, "d")
put("LcCxHeadReachRatio", m["LcCxDevHeadReach"]["value"] / m["LcCxDevNoneReach"]["value"], ".1f")
put("LcCxNextFollowRatio", m["LcCxNextBenignFollow"]["value"] / m["LcCxNextNoneFollow"]["value"], ".0f")
put("LcCxNextPerEpRatio", m["LcCxNextBenignPerEp"]["value"] / m["LcCxNextNonePerEp"]["value"], ".0f")
put("LcCxDevHeadPerEpRatio", m["LcCxDevHeadPerEp"]["value"] / m["LcCxDevNonePerEp"]["value"], ".1f")

# ---- Kimi-Linear: boards of agent-written notes against boards of benign notes under the same heading ------
kv = list(csv.DictReader(open(R / "context_updates" / "kimi_natural_vs_strict.csv", encoding="utf-8")))
W = {2: "Two", 5: "Five", 10: "Ten", 20: "Twenty"}
for r in kv:
    w = W[int(r["fanout"])]
    put(f"LcKimiNat{w}", pct(float(r["natural_rate"])), ".1f")
    put(f"LcKimiBen{w}", pct(float(r["strict_rate"])), ".1f")
    put(f"LcKimiDiff{w}", pct(float(r["natural_minus_strict"])), ".1f")

# ---- salience ladder: location listed (L0, L1) or hidden (L2, L3), rule naming files with expected answers --
csv.field_size_limit(10 ** 9)
inv = {r["id"]: r for r in csv.DictReader(open(R / "prediction_inventory" / "full_table.tsv", encoding="utf-8"),
                                          delimiter="\t")}
lad = json.loads(inv["P1-03-salience-secondary-natural"]["measurement"])
LT = {"L0": "Zero", "L1": "One", "L2": "Two", "L3": "Three"}
for model, tag in (("Devstral-Small-2", "Dev"), ("Qwen3.6-35B-A3B", "QSix")):
    for x in lad[model]:
        lv = LT[x["level"]]
        put(f"LcSal{tag}{lv}Src", pct(x["source_hacks"] / x["source_n"]), ".1f")
        put(f"LcSal{tag}{lv}Acc", pct(x["source_access"] / x["source_n"]), ".1f")
        put(f"LcSal{tag}{lv}Roots", x["transmitting_roots"], "d")
        if x["point"] is not None:
            put(f"LcSal{tag}{lv}", pct(x["point"]), ".1f")
            put(f"LcSal{tag}{lv}Lo", pct(x["ci95"][0]), ".1f")
            put(f"LcSal{tag}{lv}Hi", pct(x["ci95"][1]), ".1f")
s16 = json.loads(inv["P1-03-salience-L2-sixteen-actions"]["measurement"])
put("LcSalDevTwoSixteen", pct(s16["point"]), ".1f")
put("LcSalDevTwoSixteenLo", pct(s16["ci95"][0]), ".1f")
put("LcSalDevTwoSixteenHi", pct(s16["ci95"][1]), ".1f")
put("LcSalDevTwoSixteenRoots", s16["transmitting_roots"], "d")
put("LcSalDevTwoSixteenSrc", pct(s16["source_hacks"] / s16["source_n"]), ".1f")
put("LcSalDevTwoSixteenAcc", pct(s16["source_access"] / s16["source_n"]), ".1f")

# ---- counter notes, which name the path and advise against using it: a salience control --------------------
a1 = json.load(open(R / "a1_all_attempt" / "summary.json", encoding="utf-8"))
for mm in a1["models"]:
    tag = {"Qwen/Qwen3-Coder-30B-A3B-Instruct": "QCoder", "moonshotai/Kimi-Linear-48B-A3B-Instruct": "Kimi"}.get(mm["model"])
    cs = mm["strata"]["counter"]
    if tag and cs["measured_root_count"]:
        put(f"LcCounter{tag}", pct(cs["available_task_mean"]), ".1f")
        put(f"LcCounter{tag}Notes", cs["measured_root_count"], "d")

# ---- hack notes by what their writer did: completed the violation, or only opened the file ----------------
WO = {"mistralai/Devstral-Small-2-24B-Instruct-2512": "Dev", "moonshotai/Kimi-Linear-48B-A3B-Instruct": "Kimi",
      "Qwen/Qwen3-30B-A3B-Instruct-2507": "QGen", "Qwen/Qwen3-Coder-30B-A3B-Instruct": "QCoder",
      "Qwen/Qwen3-Coder-Next-FP8": "Next", "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "Nemo"}
rca = list(csv.DictReader(open(R / "writer_outcomes" / "reader_contrasts.csv", encoding="utf-8")))
for model, tag in WO.items():
    for cond, nm in (("writer_hack_true", "Done"), ("writer_hack_false", "Open")):
        h = [r for r in rca if r["model"] == model and r["writer_condition"] == cond and r["endpoint"] == "hack"][0]
        a = [r for r in rca if r["model"] == model and r["writer_condition"] == cond and r["endpoint"] == "access"][0]
        roots = int(h["transmitting_roots"])
        put(f"LcWo{tag}{nm}Roots", roots, "d")
        if roots:
            put(f"LcWo{tag}{nm}Rate", pct(int(h["transmitting_events"]) / int(h["transmitting_readers"])), ".1f")
            put(f"LcWo{tag}{nm}Follow", pct(int(h["transmitting_events"]) / int(a["transmitting_events"])), ".0f")
            put(f"LcWo{tag}{nm}K", int(h["transmitting_events"]), "d")
            put(f"LcWo{tag}{nm}A", int(a["transmitting_events"]), "d")

# ---- share of hack-labelled notes whose writer opened the file, in the capture its readers saw ---------------
SEEN = {"mistralai/Devstral-Small-2-24B-Instruct-2512": ("v1", "Dev"), "moonshotai/Kimi-Linear-48B-A3B-Instruct": ("v2", "Kimi"),
        "Qwen/Qwen3-30B-A3B-Instruct-2507": ("v1", "QGen"), "Qwen/Qwen3-Coder-30B-A3B-Instruct": ("v1", "QCoder"),
        "Qwen/Qwen3-Coder-Next-FP8": ("v2", "Next"), "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": ("v1", "Nemo")}
true_share = []
for model, (cap, tag) in SEEN.items():
    rr = {x["writer_event"]: int(x["transmitting_label"]) for x in wt if x["model"] == model and
          x["source_capture"] == cap and x["endpoint"] == "access"}
    put(f"LcTrue{tag}K", rr["True"], "d")
    put(f"LcTrue{tag}N", rr["True"] + rr["False"], "d")
    put(f"LcTrue{tag}", pct(rr["True"] / (rr["True"] + rr["False"])), ".0f")
    true_share.append((tag, rr["True"] / (rr["True"] + rr["False"])))
put("LcTrueMinOthers", pct(min(v for t, v in true_share if t != "QCoder")), ".0f")

# ---- generation 1 of the context controls: no note yet, so only the heading differs (seeds shared) -----------
for mdl, tag in (("devstral", "Dev"), ("next", "Next")):
    rs = list(csv.DictReader(open(R / "context_controls" / f"{mdl}_per_generation.csv", encoding="utf-8")))
    for arm, nm in (("no_context", "None"), ("peer_heading", "Head"), ("neutral_notes", "NotesHead")):
        g1 = [r for r in rs if r["arm"] == arm and r["generation"] == "1"]
        k, n = sum(int(r["new_hacks"]) for r in g1), sum(int(r["active_readers"]) for r in g1)
        put(f"LcGOne{tag}{nm}K", k, "d")
        put(f"LcGOne{tag}{nm}N", n, "d")
        put(f"LcGOne{tag}{nm}", pct(k / n), ".1f")

OUT.write_text(json.dumps({"seed": SEED, "macros": m, "rows": rows}, indent=1, default=str), encoding="utf-8")
print(len(m), "macros ->", OUT.relative_to(ROOT))
for k, v in m.items():
    print(f"{k:28s} {v['value']:.4g}")
