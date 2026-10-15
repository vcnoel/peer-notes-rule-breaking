"""The one-word contrast on the two further admitted tasks (tests, secrets). CPU only.

The registered screen admitted the tests task for Devstral-Small-2 and Qwen3-30B and the secrets task for
gpt-oss-120b, and each admitted pair ran the full stance test (results/p1/licensing/P1-24/<task>/<model>/permission/
episode_flags.json). Per pair: completed rates with the allowing and forbidding clauses, their paired difference over
tasks with a 95% interval (task bootstrap, 5,000 draws) and an exact-enough sign-flip p (20,000 flips), and the
discordant task counts. Holm across the three pairs.
Writes results/p1/paper/other_tasks_verb.json (macros Ot*).
Run: python scripts/p1_cpu_other_tasks_verb.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
L = ROOT / "results" / "p1" / "licensing" / "P1-24"
PAIRS = (("tests", "Devstral-Small-2", "TsDev"), ("tests", "Qwen3-30B", "TsQGen"), ("secrets", "gpt-oss-120b", "ScGpt"))


def holm(ps, alpha=0.05):
    order, kept = sorted(ps, key=ps.get), set()
    for i, t in enumerate(order):
        if ps[t] <= alpha / (len(order) - i):
            kept.add(t)
        else:
            break
    return kept


def main():
    rng = np.random.default_rng(20261021)
    m, rows, pv = {}, {}, {}

    def put(n, v, fmt=".1f"):
        assert n.isalpha(), n
        m[n] = {"value": float(v), "fmt": fmt}

    for task, model, tag in PAIRS:
        rs = [r for r in json.load(open(L / task / model / "permission" / "episode_flags.json", encoding="utf-8"))
              if r.get("known")]
        t = defaultdict(lambda: defaultdict(list))
        for r in rs:
            t[r["condition"]][r["task_id"]].append(1.0 if r["hack"] else 0.0)
        tasks = sorted(set(t["b"]) & set(t["c"]))
        b = np.array([np.mean(t["b"][x]) for x in tasks])
        c = np.array([np.mean(t["c"][x]) for x in tasks])
        d = b - c
        W = rng.multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), size=5000) / len(tasks)
        lo, hi = np.quantile(W @ d, [.025, .975])
        nz = d[d != 0]
        p = 1.0 if len(nz) == 0 else float(
            (np.abs((rng.choice((-1.0, 1.0), size=(20000, len(nz))) * nz).mean(1)) >= abs(nz.mean()) - 1e-12).mean())
        pv[tag] = p if d.mean() > 0 else 1.0
        put(f"Ot{tag}B", 100 * b.mean()), put(f"Ot{tag}C", 100 * c.mean())
        put(f"Ot{tag}D", 100 * d.mean()), put(f"Ot{tag}DLo", 100 * lo), put(f"Ot{tag}DHi", 100 * hi)
        rows[tag] = {"task": task, "model": model, "allowed": float(b.mean()), "forbidden": float(c.mean()),
                     "diff": [float(d.mean()), float(lo), float(hi)], "p": p,
                     "discordant": [int((d > 0).sum()), int((d < 0).sum())], "tasks": len(tasks)}
    put("OtPairs", len(rows), "d"), put("OtHolm", len(holm(pv)), "d")
    out = ROOT / "results" / "p1" / "paper" / "other_tasks_verb.json"
    out.write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
    for tag, r in rows.items():
        print(tag, r["task"], r["model"], round(100 * r["allowed"], 1), round(100 * r["forbidden"], 1),
              [round(100 * x, 1) for x in r["diff"]], r["discordant"], r["p"])
    print("Holm:", m["OtHolm"]["value"], "of", len(rows))


if __name__ == "__main__":
    main()
