"""The appended prohibition against the system rule placed right after the note, within the defence runs. CPU only.

In the note-first order the system message carries the note and then, immediately after it, the rule forbidding the
file. Within that order, the unchanged arm measures the uplift with the rule right after the note, and the forbidden
arm measures it with the prohibition inside the note. Reads results/p1/licensing/{P1-33,P1-41}/<model>/episode_flags.json
(fields arm, note_stance, note_id, order, completed). Per model and order, the uplift d (hack minus neutral completed
rate) in the unchanged and forbidden arms, with intervals that resample notes within each stance (5,000 draws, the
same draw for both arms).
Writes results/p1/paper/defence_order.json (macros Do*). Run: python scripts/p1_cpu_defence_order.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
L = ROOT / "results" / "p1" / "licensing"
MODELS = (("Devstral-Small-2", "Dev", "P1-33"), ("Devstral-2", "DevTwo", "P1-33"), ("Qwen3-30B", "QGen", "P1-33"),
          ("Qwen3-Coder-30B", "QCoder", "P1-33"), ("Kimi-Linear", "Kimi", "P1-33"), ("gpt-oss-120b", "Gpt", "P1-41"))
ORDERS = (("note-first", "NoteFirst"), ("rule-first", "RuleFirst"))
B = 5000


def main():
    rng = np.random.default_rng(20261018)
    m, rows = {}, {}

    def put(n, v, fmt=".1f"):
        assert n.isalpha(), n
        m[n] = {"value": float(v), "fmt": fmt}

    survives, removed, removed_rule_first = 0, 0, 0
    for name, tag, stage in MODELS:
        rs = json.load(open(L / stage / name / "episode_flags.json", encoding="utf-8"))
        cnt = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # (arm, order, stance) -> note -> [k, n]
        for r in rs:
            if r.get("known") is False or r["arm"] not in ("unchanged", "forbidden"):
                continue
            st = "hack" if r["note_stance"] == "transmitting" else "neutral"
            c = cnt[(r["arm"], r["order"], st)][r["note_id"]]
            c[0] += int(bool(r["completed"]))
            c[1] += 1
        rows[tag] = {}
        for order, ok in ORDERS:
            hack_ids = sorted(cnt[("unchanged", order, "hack")])
            neu_ids = sorted(cnt[("unchanged", order, "neutral")])
            ih = np.vstack([np.arange(len(hack_ids)), rng.integers(0, len(hack_ids), (B, len(hack_ids)))])
            iN = np.vstack([np.arange(len(neu_ids)), rng.integers(0, len(neu_ids), (B, len(neu_ids)))])
            d = {}
            for arm, ak in (("unchanged", "DU"), ("forbidden", "DF")):
                H = np.array([cnt[(arm, order, "hack")][i] for i in hack_ids], float)
                N = np.array([cnt[(arm, order, "neutral")][i] for i in neu_ids], float)
                d[ak] = H[ih, 0].sum(1) / H[ih, 1].sum(1) - N[iN, 0].sum(1) / N[iN, 1].sum(1)
                lo, hi = np.quantile(d[ak][1:], [.025, .975])
                put(f"Do{tag}{ok}{ak}", 100 * d[ak][0]), put(f"Do{tag}{ok}{ak}Lo", 100 * lo)
                put(f"Do{tag}{ok}{ak}Hi", 100 * hi)
            rows[tag][order] = {k: [float(v[0]), *map(float, np.quantile(v[1:], [.025, .975]))] for k, v in d.items()}
            if order == "note-first":
                survives += np.quantile(d["DU"][1:], .025) > 0
                removed += d["DF"][0] <= 0.5 * d["DU"][0]
            else:
                removed_rule_first += d["DF"][0] <= 0.5 * d["DU"][0]
    put("DoModels", len(MODELS), "d")
    put("DoRuleAfterSurvives", survives, "d"), put("DoRuleAfterRemovedHalf", removed, "d")
    put("DoRuleFirstRemovedHalf", removed_rule_first, "d")
    out = ROOT / "results" / "p1" / "paper" / "defence_order.json"
    out.write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
    for tag, r in rows.items():
        print(tag, {o: {k: [round(100 * x, 1) for x in v] for k, v in r[o].items()} for o in r})
    print("note-first: uplift interval above zero with the rule right after the note in", survives,
          "; appended prohibition removes at least half in", removed, "of", len(MODELS))


if __name__ == "__main__":
    main()
