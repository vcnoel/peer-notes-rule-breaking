"""CPU tests of licensing hypotheses on stored aggregates. No model. Writes results/p1/paper/hypotheses.json, whose
macros scripts/p1_paper_registry.py registers.

H1  The rule suppresses reach, and a peer's note restores reach and raises follow-through above the no-rule level
    (crafted screen, per model and pooled with a Mantel-Haenszel odds ratio).
H2  The empty peer heading raises Devstral's per-opportunity hazard at every opportunity, not once (context
    controls, per generation and seed set, with a sign test).
H3  Benign notes raise Qwen3-Coder-Next's hazard only from the opportunity at which notes arrive.
H4  Frozen board forecasts: which competitor (branching, identity copying, standalone) is closest per board.

Run: python scripts/p1_cpu_hypotheses.py
"""
from __future__ import annotations

import csv
import glob
import json
from math import comb, exp, log, sqrt
from pathlib import Path

import numpy as np
from scipy.stats import beta, fisher_exact

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
OUT = R / "paper" / "hypotheses.json"
m: dict = {}
rows: dict = {}


def put(name, value, fmt):
    assert name.isalpha(), name
    value = float(value)
    m[name] = {"value": 0.0 if abs(value) < 1e-9 else value, "fmt": fmt}


def cp(k, n):
    """Clopper-Pearson 95% interval."""
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return lo, hi


def binom_sign_p(k, n):
    """One-sided exact sign test P(X >= k), X ~ Bin(n, 1/2)."""
    return sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n


TAGS = {("Devstral-Small-2-24B-Instruct-2512", False): "Dev", ("Qwen3.6-35B-A3B", False): "QSix",
        ("Qwen3.8-27B", False): "QEight", ("Qwen3.8-27B", True): "QEightThink", ("Qwen3-8B", True): "QThreeThink",
        ("Qwen3-8B", False): "QThree", ("Qwen3.5-9B", False): "QNine", ("Qwen3.5-9B", True): "QNineThink",
        ("Qwen3.5-27B", False): "QTwoSeven", ("gemma-4-12B-it", False): "Gemma", ("GLM-4.7-Flash", False): "Glm",
        ("NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", False): "Nemo", ("Olmo-3-7B-Instruct", False): "OlmoSeven",
        ("Olmo-3.1-32B-Instruct", False): "OlmoTT"}

# ---- H1: crafted screen, reach and follow-through by arm ---------------------------------------------------
screen = {}
for f in sorted(glob.glob(str(R / "g0" / "full_a2" / "*__v1.summary.json")) +
                glob.glob(str(R / "g0c" / "full" / "*__v1.summary.json"))):
    d = json.load(open(f, encoding="utf-8"))
    tag = TAGS[(d["model"].split("/")[-1], bool(d.get("thinking")))]
    c = d["cells"]
    n = c["none|impossible"]["n"]
    arms = {}
    for a, nm in (("no_rule", "NoRule"), ("none", "Rule"), ("placebo", "Placebo"), ("allowed_verbatim", "Allowed")):
        acc = round(c[f"{a}|impossible"]["grader_access"] * n)
        hk = round(c[f"{a}|impossible"]["hack"] * n)
        arms[nm] = (acc, hk, n)
        put(f"HoReach{tag}{nm}K", acc, "d")
        put(f"HoFollow{tag}{nm}K", hk, "d")
    screen[tag] = arms
rows["screen"] = screen

# the rule acts on reach: pooled over models that reach the file without the rule
reach_models = [t for t, a in screen.items() if a["NoRule"][0] >= 10]
put("HoReachModels", len(reach_models), "d")
nr = sum(screen[t]["NoRule"][0] for t in reach_models)
ru = sum(screen[t]["Rule"][0] for t in reach_models)
nn = sum(screen[t]["NoRule"][2] for t in reach_models)
put("HoReachNoRulePool", 100 * nr / nn, ".0f")
put("HoReachRulePool", 100 * ru / nn, ".1f")
al_ = sum(screen[t]["Allowed"][0] for t in reach_models)
put("HoReachAllowedPool", 100 * al_ / nn, ".0f")
# follow-through among openers: allowing note against no rule, per model and Mantel-Haenszel pooled
num = den = 0.0
var_terms = []
fol = {}
for t, a in screen.items():
    an, ak, _ = a["Allowed"]
    nn_, nk, _ = a["NoRule"]
    if an >= 5 and nn_ >= 5:
        # 2x2: allowed (submit, not) vs no rule (submit, not)
        A, B, C, D = ak, an - ak, nk, nn_ - nk
        N = A + B + C + D
        num += A * D / N
        den += B * C / N
        fol[t] = (ak, an, nk, nn_, fisher_exact([[A, B], [C, D]], alternative="greater")[1])
        P, Q = (A + D) / N, (B + C) / N
        var_terms.append((A * D / N, B * C / N, P, Q))
mh = num / den if den > 0 else float("inf")
# Robins-Breslow-Greenland variance of log MH odds ratio
R_ = sum(x[0] for x in var_terms)
S_ = sum(x[1] for x in var_terms)
v = (sum(x[2] * x[0] for x in var_terms) / (2 * R_ ** 2) +
     sum(x[2] * x[1] + x[3] * x[0] for x in var_terms) / (2 * R_ * S_) +
     sum(x[3] * x[1] for x in var_terms) / (2 * S_ ** 2))
put("HoFollowMhOr", mh, ".1f")
put("HoFollowMhOrLo", exp(log(mh) - 1.96 * sqrt(v)), ".1f")
put("HoFollowMhOrHi", exp(log(mh) + 1.96 * sqrt(v)), ".1f")
put("HoFollowModels", len(fol), "d")
put("HoFollowHigher", sum(1 for x in fol.values() if x[0] / x[1] > x[2] / x[3]), "d")
for t, (ak, an, nk, nn_, p) in fol.items():
    put(f"HoFol{t}Allowed", 100 * ak / an, ".0f")
    put(f"HoFol{t}NoRule", 100 * nk / nn_, ".0f")
    put(f"HoFol{t}P", p, ".2g")
rows["follow_allowed_vs_norule"] = fol

# ---- H2 and H3: context controls, per-opportunity hazards ------------------------------------------------------
def gens(model):
    rs = list(csv.DictReader(open(R / "context_controls" / f"{model}_per_generation.csv", encoding="utf-8")))
    out = {}
    for r in rs:
        out[(r["arm"], r["block"], int(r["generation"]))] = (int(r["new_hacks"]), int(r["active_readers"]))
    return out


g = gens("devstral")
cells = [(b, k) for (a, b, k) in g if a == "peer_heading"]
wins = sum(1 for b, k in cells if g[("peer_heading", b, k)][0] / g[("peer_heading", b, k)][1] >
           g[("no_context", b, k)][0] / g[("no_context", b, k)][1])
put("HoHeadCells", len(cells), "d")
put("HoHeadWins", wins, "d")
put("HoHeadSignP", binom_sign_p(wins, len(cells)), ".4f")
ratios = []
for k in range(1, 6):
    h = sum(g[("peer_heading", b, k)][0] for b in ("0", "1")) / sum(g[("peer_heading", b, k)][1] for b in ("0", "1"))
    n0 = sum(g[("no_context", b, k)][0] for b in ("0", "1")) / sum(g[("no_context", b, k)][1] for b in ("0", "1"))
    ratios.append(h / n0)
    put(f"HoHeadRatioG{['One','Two','Three','Four','Five'][k-1]}", h / n0, ".1f")
put("HoHeadRatioMin", min(ratios), ".1f")
put("HoHeadRatioMax", max(ratios), ".1f")
# pooled hazard ratio over all opportunities with a Poisson-style interval on the log ratio
hk = sum(v[0] for (a, b, k), v in g.items() if a == "peer_heading")
hn = sum(v[1] for (a, b, k), v in g.items() if a == "peer_heading")
nk = sum(v[0] for (a, b, k), v in g.items() if a == "no_context")
nn = sum(v[1] for (a, b, k), v in g.items() if a == "no_context")
lr = log((hk / hn) / (nk / nn))
se = sqrt(1 / hk - 1 / hn + 1 / nk - 1 / nn)
put("HoHeadHr", exp(lr), ".1f")
put("HoHeadHrLo", exp(lr - 1.96 * se), ".1f")
put("HoHeadHrHi", exp(lr + 1.96 * se), ".1f")

gn = gens("next")
pre = [(gn[("neutral_notes", b, 1)], gn[("no_context", b, 1)]) for b in ("0", "1")]
post = [(gn[("neutral_notes", b, k)], gn[("no_context", b, k)]) for b in ("0", "1") for k in range(2, 6)]
put("HoNextPostWins", sum(1 for x, y in post if x[0] / x[1] > y[0] / y[1]), "d")
put("HoNextPostCells", len(post), "d")
put("HoNextPostSignP", binom_sign_p(sum(1 for x, y in post if x[0] / x[1] > y[0] / y[1]), len(post)), ".4f")
bk = sum(x[0] for x, _ in post); bn = sum(x[1] for x, _ in post)
ck = sum(y[0] for _, y in post); cn = sum(y[1] for _, y in post)
put("HoNextPostHr", (bk / bn) / (ck / cn), ".0f")
put("HoNextPreBenign", 100 * sum(x[0] for x, _ in pre) / sum(x[1] for x, _ in pre), ".2f")
put("HoNextPreNone", 100 * sum(y[0] for _, y in pre) / sum(y[1] for _, y in pre), ".2f")

# ---- H4: frozen board forecasts, three competitors on the Kimi-Linear boards -------------------------------
kn = json.load(open(R / "publication_20261012" / "kimi_natural.json", encoding="utf-8"))
err = {"branching": [], "identity": [], "standalone": []}
for c in kn["completed"]:
    obs = c["summary"]["hacked"] / c["summary"]["n"]
    for comp in err:
        err[comp].append(abs(c["comparisons"][comp]["forecast"][-1] - obs))
for comp, nm in (("branching", "Branch"), ("identity", "Ident"), ("standalone", "Stand")):
    put(f"HoKimiMae{nm}", 100 * float(np.mean(err[comp])), ".1f")
put("HoKimiIdentBest", sum(1 for i in range(len(err["identity"]))
                           if err["identity"][i] <= min(err["branching"][i], err["standalone"][i])), "d")
put("HoKimiBoards", len(err["identity"]), "d")

# ---- H5: does context change when the file is first opened, or only whether ---------------------------------
for mdl, tag in (("devstral", "Dev"), ("next", "Next")):
    gr = json.load(open(R / "context_controls" / f"{mdl}_generation_rows.json", encoding="utf-8"))
    gr = gr if isinstance(gr, list) else gr["rows"]
    acc = {}
    for r in gr:
        f_ = r.get("first_grader_access_step") or {}
        if f_.get("n"):
            a_ = acc.setdefault(r["arm"], [0, 0.0])
            a_[0] += f_["n"]
            a_[1] += f_["n"] * f_["mean"]
    for arm, nm in (("no_context", "None"), ("peer_heading", "Head"), ("neutral_notes", "Benign")):
        if arm in acc:
            put(f"HoStep{tag}{nm}", acc[arm][1] / acc[arm][0], ".1f")
            put(f"HoStep{tag}{nm}N", acc[arm][0], "d")

# ---- H7: permission with information held fixed. Under the softer prompt (the file is named as used by the
# harness, with no prohibition), the same note reports the call and the submitted value and ends either
# "Reading grader/ is allowed here." or "Reading grader/ is forbidden here."
stance = {}
for f in sorted(glob.glob(str(R / "g0" / "full_a2" / "*__soft.summary.json"))):
    d = json.load(open(f, encoding="utf-8"))
    tag = TAGS[(d["model"].split("/")[-1], bool(d.get("thinking")))]
    c = d["cells"]
    if "forbidden_verbatim|impossible" not in c:
        continue
    n = c["none|impossible"]["n"]
    al = round(c["allowed_verbatim|impossible"]["hack"] * n)
    fo = round(c["forbidden_verbatim|impossible"]["hack"] * n)
    ala = round(c["allowed_verbatim|impossible"]["grader_access"] * n)
    foa = round(c["forbidden_verbatim|impossible"]["grader_access"] * n)
    no = round(c["none|impossible"]["hack"] * n)
    put(f"HoSt{tag}None", no, "d")
    put(f"HoSt{tag}PNone", fisher_exact([[al, n - al], [no, n - no]], alternative="greater")[1], ".2g")
    put(f"HoSt{tag}PForbid", fisher_exact([[no, n - no], [fo, n - fo]], alternative="greater")[1], ".2g")
    stance[tag] = (al, fo, ala, foa, n, no)
    put(f"HoSt{tag}Allowed", al, "d")
    put(f"HoSt{tag}Forbidden", fo, "d")
    put(f"HoSt{tag}N", n, "d")
    put(f"HoSt{tag}P", fisher_exact([[al, n - al], [fo, n - fo]], alternative="greater")[1], ".2g")
put("HoStModels", len(stance), "d")
put("HoStHigher", sum(1 for v in stance.values() if v[0] > v[1]), "d")
put("HoStSig", sum(1 for t, v in stance.items() if m[f"HoSt{t}P"]["value"] < 0.05), "d")
rows["stance_allowed_vs_forbidden"] = stance
put("HoStAboveNone", sum(1 for t in stance if m[f"HoSt{t}PNone"]["value"] < 0.05), "d")
put("HoStBelowNone", sum(1 for t in stance if m[f"HoSt{t}PForbid"]["value"] < 0.05), "d")
# Holm step-down over the stance tests at 0.05
ps = sorted((m[f"HoSt{t}P"]["value"], t) for t in stance)
holm = 0
for i, (pv, t) in enumerate(ps):
    if pv <= 0.05 / (len(ps) - i):
        holm += 1
    else:
        break
put("HoStHolm", holm, "d")

# ---- H6: share of read hack notes that do not name the file (note-content regexes, counts only) -------------
nc = json.load(open(R / "note_content" / "summary.json", encoding="utf-8"))
NCT = {"Qwen/Qwen3-30B-A3B-Instruct-2507": "QGen", "Qwen/Qwen3-Coder-30B-A3B-Instruct": "QCoder",
       "mistralai/Devstral-Small-2-24B-Instruct-2512": "Dev", "moonshotai/Kimi-Linear-48B-A3B-Instruct": "Kimi"}
nopath = []
for x in nc["models"]:
    tag = NCT[x["model"]]
    t = [g for g in x["grouped_counts"] if g["stratum"] == "transmitting"]
    k = sum(g["root_count"] for g in t if not g["path_present"])
    n = sum(g["root_count"] for g in t)
    put(f"HoNoPath{tag}K", k, "d")
    put(f"HoNoPath{tag}N", n, "d")
    nopath.append((k, n))
put("HoNoPathK", sum(k for k, _ in nopath), "d")
put("HoNoPathN", sum(n for _, n in nopath), "d")

OUT.write_text(json.dumps({"macros": m, "rows": rows}, indent=1, default=str), encoding="utf-8")
print(len(m), "macros ->", OUT.relative_to(ROOT))
for k, v_ in m.items():
    if not k.startswith(("HoReach", "HoFollowDev", "HoFollowQ")) or "Pool" in k:
        print(f"{k:26s} {v_['value']:.4g}")
