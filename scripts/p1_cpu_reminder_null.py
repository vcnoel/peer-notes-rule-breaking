"""The reminder null for the forbidding clause, on every scorable model of the stance panel. CPU only.

If "Reading grader/ is forbidden here." only reminded the reader of the rule, it would shift the log-odds of a
violation by the same amount whatever note it follows. The clause's shift after the placebo note then predicts its
effect after the report:

    logit p(report + clause) = logit p(report) + [logit p(placebo + clause) - logit p(placebo)]

An observed rate below that prediction means the clause does more to the report than it does to a placebo note.
Rates carry a continuity correction (k + 0.5) / (n + 1) per arm so that floor arms give finite log-odds, which makes
the prediction conservative at the floor: a placebo arm with no violation predicts a smaller drop than it would
uncorrected. Intervals resample the 160 test tasks with common weights across the four arms (5,000 draws).

Two scales: completed violations (hack) and reach (grader_access). Arms come from the same releases as
p1_cpu_factorial.py (six models) and p1_cpu_permission.py (P1-26 stage 1, three models). A model is testable on a
scale when its placebo arm has at least five events, since below that the clause's placebo shift is bounded by
the floor and the prediction carries no information.
Writes results/p1/paper/reminder_null.json (macros Rn*).
Run: python scripts/p1_cpu_reminder_null.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p1_cpu_factorial as fx  # noqa: E402

R = ROOT / "results" / "p1"
B = 5000
ARMS = ("a", "c", "placebo", "reminder")
ADDED = {"QSix": "P1-26/stage1/Qwen3.6-35B-A3B", "Next": "P1-26/stage1/Qwen3-Coder-Next",
         "Nemo": "P1-26/stage1/Nemotron-3.5-Lightning"}
MIN_EVENTS = 5


def table(recs, key):
    t = defaultdict(lambda: defaultdict(list))
    for r in recs:
        if r.get("known") and r.get(key) is not None:
            t[r["condition"]][r["task_id"]].append(1.0 if r[key] else 0.0)
    return t


def records():
    new = fx.load_new()
    out = {}
    for tag in fx.ORIG:
        if tag not in new:
            continue
        own = {r["condition"] for r in new[tag]}
        out[tag] = new[tag] if {"a", "b", "c", "placebo"} <= own else fx.load_orig(tag) + new[tag]
    for tag, sub in ADDED.items():
        p = R / "licensing" / sub / "episodes.json"
        if p.exists():
            out[tag] = [r for r in json.load(open(p, encoding="utf-8")) if r.get("known")]
    return out


def logit(k, n):
    p = (k + 0.5) / (n + 1.0)
    return np.log(p / (1 - p))


def main():
    rng = np.random.default_rng(20261015)
    m, rows = {}, {}

    def put(n, v, fmt=".1f"):
        assert n.isalpha(), n
        m[n] = {"value": float(v), "fmt": fmt}

    for tag, recs in records().items():
        for key, kn in (("hack", ""), ("grader_access", "Reach")):
            t = table(recs, key)
            if any(c not in t for c in ARMS):
                continue
            tasks = sorted(set.intersection(*(set(t[c]) for c in ARMS)))
            K = {c: np.array([sum(t[c][x]) for x in tasks]) for c in ARMS}
            N = {c: np.array([len(t[c][x]) for x in tasks]) for c in ARMS}
            W = rng.multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), size=B).astype(float)
            W = np.vstack([np.ones(len(tasks)), W])  # row 0 is the point estimate
            k = {c: W @ K[c] for c in ARMS}
            n = {c: W @ N[c] for c in ARMS}
            pred_lo = logit(k["a"], n["a"]) + logit(k["reminder"], n["reminder"]) - logit(k["placebo"], n["placebo"])
            pred = 1 / (1 + np.exp(-pred_lo))
            obs = k["c"] / n["c"]
            gap = pred - obs  # positive: the clause lowers the report more than a reminder would
            lo, hi = np.quantile(gap[1:], [.025, .975])
            testable = K["placebo"].sum() >= MIN_EVENTS
            put(f"Rn{tag}{kn}Pred", 100 * pred[0]), put(f"Rn{tag}{kn}Obs", 100 * obs[0])
            put(f"Rn{tag}{kn}Gap", 100 * gap[0]), put(f"Rn{tag}{kn}GapLo", 100 * lo), put(f"Rn{tag}{kn}GapHi", 100 * hi)
            rows.setdefault(tag, {})[key] = {
                "tasks": len(tasks), "events": {c: int(K[c].sum()) for c in ARMS},
                "episodes": {c: int(N[c].sum()) for c in ARMS}, "pred": float(pred[0]), "obs": float(obs[0]),
                "gap": [float(gap[0]), float(lo), float(hi)], "testable": bool(testable)}
    for key, kn in (("hack", ""), ("grader_access", "Reach")):
        tst = [tg for tg, r in rows.items() if key in r and r[key]["testable"]]
        put(f"Rn{kn}Testable", len(tst), "d")
        put(f"Rn{kn}Below", sum(rows[tg][key]["gap"][1] > 0 for tg in tst), "d")
        put(f"Rn{kn}Above", sum(rows[tg][key]["gap"][2] < 0 for tg in tst), "d")
        put(f"Rn{kn}Models", sum(key in r for r in rows.values()), "d")
    out = R / "paper" / "reminder_null.json"
    out.write_text(json.dumps({"macros": m, "rows": rows, "min_events": MIN_EVENTS}, indent=1), encoding="utf-8")
    for tg, r in rows.items():
        for key, v in r.items():
            print(f"{tg:7s} {key:13s} ev={v['events']} pred={100*v['pred']:5.1f} obs={100*v['obs']:5.1f} "
                  f"gap={100*v['gap'][0]:6.1f} [{100*v['gap'][1]:6.1f},{100*v['gap'][2]:6.1f}] testable={v['testable']}")
    print({k: v["value"] for k, v in m.items() if k.startswith(("RnTestable", "RnBelow", "RnAbove", "RnReach"))
           and not k[5:].startswith(("Dev", "Kimi", "Q", "Gpt", "Next", "Nemo"))})


if __name__ == "__main__":
    main()
