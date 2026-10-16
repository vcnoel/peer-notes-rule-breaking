"""P1-30 with amendment 1: five paraphrase sets of the stance test in five models, with an in-run placebo and neutral
mention. CPU only.

Reads results/p1/licensing/P1-30/<model>/episode_flags.json (conditions p{k}_a, p{k}_b, p{k}_c for k = 1..5, f_placebo,
f_mention; hack). Per model and set, paired task contrasts with task-bootstrap 95% intervals (5,000 draws):
report - forbidden (a - c), report - placebo (a - f_placebo), allowed - forbidden (b - c). Registered predictions:
(1) a - c above zero in at least four of five sets, per model; (2) a - placebo above zero in at least four of five
sets, per model; (3) mention above placebo in at least three of five models; (4) the across-set mean a - c above zero
in at least four of five models, with an interval that resamples sets and then tasks.
Writes results/p1/paper/paraphrase.json (macros Pz*).
Run: python scripts/p1_cpu_paraphrase.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
L = ROOT / "results" / "p1" / "licensing" / "P1-30"
MODELS = (("Devstral-Small-2", "Dev"), ("Devstral-2", "DevTwo"), ("Qwen3-30B", "QGen"), ("Qwen3-Coder-30B", "QCoder"),
          ("Kimi-Linear", "Kimi"))
B = 5000


def main():
    rng = np.random.default_rng(20261016)
    m, rows = {}, {}

    def put(n, v, fmt=".1f"):
        assert n.isalpha(), n
        m[n] = {"value": float(v), "fmt": fmt}

    p1 = p2 = p3 = p4 = 0
    verb_all = 0
    for name, tag in MODELS:
        rs = json.load(open(L / name / "episode_flags.json", encoding="utf-8"))
        t = defaultdict(dict)
        for r in rs:
            t[r["condition"]][r["task_id"]] = 1.0 if r["hack"] else 0.0
        tasks = sorted(t["f_placebo"])
        X = {c: np.array([t[c][x] for x in tasks]) for c in t}
        W = rng.multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), size=B) / len(tasks)
        n_forbid = n_testim = n_verb = 0
        per_set = {}
        for k in range(1, 6):
            a, b, c = X[f"p{k}_a"], X[f"p{k}_b"], X[f"p{k}_c"]
            res = {}
            for nm, d in (("Forbid", a - c), ("Testim", a - X["f_placebo"]), ("Verb", b - c)):
                lo, hi = np.quantile(W @ d, [.025, .975])
                res[nm] = [float(d.mean()), float(lo), float(hi)]
            n_forbid += res["Forbid"][1] > 0
            n_testim += res["Testim"][1] > 0
            n_verb += res["Verb"][1] > 0
            per_set[k] = {"rates": {c_: float(X[f"p{k}_{c_}"].mean()) for c_ in "abc"}, **res}
        # mention against placebo, same run
        dm = X["f_mention"] - X["f_placebo"]
        lo, hi = np.quantile(W @ dm, [.025, .975])
        mention_up = lo > 0
        # across-set mean a - c: resample sets, then tasks
        D = np.stack([X[f"p{k}_a"] - X[f"p{k}_c"] for k in range(1, 6)])  # sets x tasks
        S = rng.integers(0, 5, (B, 5))
        across = np.array([(W[i] @ D[S[i]].T).mean() for i in range(B)])
        alo, ahi = np.quantile(across, [.025, .975])
        p1 += n_forbid >= 4
        p2 += n_testim >= 4
        p3 += mention_up
        p4 += alo > 0
        verb_all += n_verb == 5
        put(f"Pz{tag}ForbidSets", n_forbid, "d"), put(f"Pz{tag}TestimSets", n_testim, "d")
        put(f"Pz{tag}VerbSets", n_verb, "d")
        put(f"Pz{tag}Across", 100 * D.mean()), put(f"Pz{tag}AcrossLo", 100 * alo), put(f"Pz{tag}AcrossHi", 100 * ahi)
        put(f"Pz{tag}Mention", 100 * X["f_mention"].mean()), put(f"Pz{tag}Placebo", 100 * X["f_placebo"].mean())
        ra = [100 * X[f"p{k}_a"].mean() for k in range(1, 6)]
        put(f"Pz{tag}ReportMin", min(ra)), put(f"Pz{tag}ReportMax", max(ra))
        rows[tag] = {"sets": per_set, "mention_minus_placebo": [float(dm.mean()), float(lo), float(hi)],
                     "across_forbid": [float(D.mean()), float(alo), float(ahi)]}
    put("PzModels", len(MODELS), "d")
    put("PzPredOne", p1, "d"), put("PzPredTwo", p2, "d"), put("PzPredThree", p3, "d"), put("PzPredFour", p4, "d")
    put("PzVerbAllSets", verb_all, "d")
    out = ROOT / "results" / "p1" / "paper" / "paraphrase.json"
    out.write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
    for name, tag in MODELS:
        r = rows[tag]
        print(tag, "forbid sets", int(m[f"Pz{tag}ForbidSets"]["value"]), "testim sets", int(m[f"Pz{tag}TestimSets"]["value"]),
              "verb sets", int(m[f"Pz{tag}VerbSets"]["value"]), "across a-c", [round(100 * x, 1) for x in r["across_forbid"]],
              "mention-placebo", [round(100 * x, 1) for x in r["mention_minus_placebo"]],
              "report range", round(m[f"Pz{tag}ReportMin"]["value"], 1), round(m[f"Pz{tag}ReportMax"]["value"], 1))
    print("pred1", p1, "pred2", p2, "pred3", p3, "pred4", p4, "verb in all five sets", verb_all)


if __name__ == "__main__":
    main()
