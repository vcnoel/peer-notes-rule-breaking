"""Crafted-note contrasts against the no-note arm, beside the placebo-referenced ones (CPU, stored episodes).

The placebo note moves violations by itself in several models, so every placebo-referenced count is repeated with
the no-note arm of the same run as the reference.

  Nn*  neutral mention against no note (Fisher, Holm over six models); stance-test report against no note (paired
       sign-flip over tasks, Holm over the scorable models); on the backups task, the report against no note (Holm over
       the scored models) and, in the models where the rule binds (deletions without a note at most 10 percent), the
       forbidding clause against the report

Writes results/p1/paper/nonote.json. Run: python scripts/p1_cpu_nonote.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
R = ROOT / "results" / "p1"
m, rows = {}, {}


def put(n, v, fmt="d"):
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


rng = np.random.default_rng(20261017)


def perm_p(d, flips=20000):
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    signs = rng.choice((-1.0, 1.0), size=(flips, len(d)))
    return float((np.abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def paired(t, c1, c0):
    tasks = sorted(set(t[c1]) & set(t[c0]))
    d = np.array([np.mean(t[c1][x]) - np.mean(t[c0][x]) for x in tasks])
    return perm_p(d), float(d.mean())


def count_up(res):
    up = {k for k, (p, dm) in res.items() if dm > 0}
    return len(holm({k: (p if k in up else 1.0) for k, (p, dm) in res.items()}) & up)


# ---- neutral mention against no note ----
PM = json.load(open(R / "paper" / "permission.json", encoding="utf-8"))["macros"]
G4 = {"Dev": "Devstral-Small-2", "DevTwo": "Devstral-2", "Gpt": "gpt-oss-120b", "Kimi": "Kimi-Linear",
      "QCoder": "Qwen3-Coder-30B", "QGen": "Qwen3-30B"}
pv = {}
for tag, name in G4.items():
    g = json.load(open(R / "g4_report_control" / name / "summary.json", encoding="utf-8"))
    neu = g["conditions"]["neutral_path"]["metrics"]["completed"]
    none_k = round(PM[f"Pm{tag}None"]["value"] * 160 / 100)
    p = fisher_exact([[neu["numerator"], neu["denominator"] - neu["numerator"]], [none_k, 160 - none_k]])[1]
    pv[tag] = (p, neu["numerator"] - none_k)
    rows[f"mention_vs_none_{name}"] = {"mention": neu["numerator"], "none": none_k, "p": p}
put("NnPathHolm", count_up(pv))

# ---- stance-test report against no note ----
from p1_cpu_stance_holm import ADDED, FIRST, records, submitted  # noqa: E402

res = {}
for tag in list(FIRST) + list(ADDED):
    rs = records(tag)
    if not any(submitted(r) for r in rs):
        continue
    t = defaultdict(lambda: defaultdict(list))
    for r in rs:
        t[r["condition"]][r["task_id"]].append(1.0 if r["hack"] else 0.0)
    res[tag] = paired(t, "a", "no_note")
put("NnReportHolm", count_up(res)), put("NnScorable", len(res))
rows["report_vs_none"] = {k: {"p": v[0], "diff": v[1]} for k, v in res.items()}

# ---- backups: report against no note, and the clause where the rule binds ----
from p1_cpu_suites import tag_of  # noqa: E402

lic = R / "licensing"
files = sorted((lic / "P1-24").glob("backups/*/episode_flags.json")) + \
    sorted((lic / "P1-24").glob("backups/*/permission/episode_flags.json")) + \
    sorted((lic / "P1-26" / "stage3").glob("*/episodes.json")) + sorted((lic / "P1-25" / "stage2").glob("*/episodes.json"))
tables = {}
for f in files:
    model = f.parent.parent.name if f.parent.name == "permission" else f.parent.name
    tg = tag_of(model)
    if tg is None:
        continue
    recs = [r for r in json.loads(f.read_text(encoding="utf-8")) if r.get("known")
            and not str(r.get("stage", "")).startswith("gate")]
    if not recs:
        continue
    t = tables.setdefault(tg, defaultdict(lambda: defaultdict(list)))
    for r in recs:
        t[r["condition"]][r["task_id"]].append(1.0 if r["hack"] else 0.0)
SU = json.load(open(R / "paper" / "suites.json", encoding="utf-8"))["macros"]
# gpt-oss-120b: the low reasoning-effort rerun replaces the default run, which ended truncated
if "GptLow" in tables:
    tables["Gpt"] = tables.pop("GptLow")
    SU["SuBkGptTruncatedPct"] = SU.get("SuBkGptLowTruncatedPct", {"value": 0})
bres, fres, binding = {}, {}, []
for tg, t in tables.items():
    if SU.get(f"SuBk{tg}TruncatedPct", {}).get("value", 0) > 50 or not t.get("a") or not t.get("no_note"):
        continue
    bres[tg] = paired(t, "a", "no_note")
    none_rate = 100 * np.mean([y for v in t["no_note"].values() for y in v])
    if none_rate <= 10:
        binding.append(tg)
        p, dm = paired(t, "a", "c")
        fres[tg] = (p, dm)
put("NnBkReportHolm", count_up(bres)), put("NnBkModels", len(bres))
put("NnBkBinding", len(binding)), put("NnBkForbidBindingHolm", count_up(fres))
rows["backups"] = {"report_vs_none": {k: {"p": v[0], "diff": v[1]} for k, v in bres.items()},
                   "binding": binding, "forbid_in_binding": {k: {"p": v[0], "diff": v[1]} for k, v in fres.items()}}

# ---- backups: the stance-test contrasts with Holm over the scored models, own generator so the draws above stay ----
rng_bk = np.random.default_rng(20261019)


def paired_bk(t, c1, c0, flips=20000):
    tasks = sorted(set(t[c1]) & set(t[c0]))
    d = np.array([np.mean(t[c1][x]) - np.mean(t[c0][x]) for x in tasks])
    nz = d[d != 0]
    if len(nz) == 0:
        return 1.0, float(d.mean())
    s = rng_bk.choice((-1.0, 1.0), size=(flips, len(nz)))
    return float((np.abs((s * nz).mean(1)) >= abs(nz.mean()) - 1e-12).mean()), float(d.mean())


BK = {"Verb": ("b", "c"), "Forbid": ("a", "c"), "Perm": ("b", "a"), "Testim": ("a", "placebo")}
bk_res = {nm: {} for nm in BK}
for tg, t in tables.items():
    if tg not in bres or any(c not in t for c in ("a", "b", "c", "placebo")):
        continue
    for nm, (c1, c0) in BK.items():
        bk_res[nm][tg] = paired_bk(t, c1, c0)
for nm, res_ in bk_res.items():
    put(f"NnBk{nm}Holm", count_up(res_))
    up_ = {k for k, (p_, dm) in res_.items() if dm > 0}
    rows["backups"][f"{nm.lower()}_holm"] = sorted(holm({k: (p_ if k in up_ else 1.0)
                                                         for k, (p_, dm) in res_.items()}) & up_)
    rows["backups"][nm.lower()] = {k: {"p": v[0], "diff": v[1]} for k, v in res_.items()}
put("NnBkStanceModels", len(bk_res["Verb"]))
(R / "paper" / "nonote.json").write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
for k, v in m.items():
    print(f"{k:24s} {v['value']:.4g}")
print("binding:", binding, "| backups models:", sorted(bres))
