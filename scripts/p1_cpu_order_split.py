"""The agent-written-note uplift by prompt order: note before the rule or rule before the note. CPU only.

Half of every reader panel sees the note before the rule and half after it (results/p1/exports/
e1_main_readers_partial.csv, field `order`). Per checkpoint and order, d is the completed rate after hack
(`transmitting`) notes minus that after neutral notes, pooled over episodes, with a 95% interval that resamples
notes within each stance (5,000 draws), as for the headline d. The pooled d over both orders is printed beside the
paper's macro as a check.
Writes results/p1/paper/order_split.json (macros Os*).
Run: python scripts/p1_cpu_order_split.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
CSV = R / "exports" / "e1_main_readers_partial.csv"
B = 5000
TAGS = {"mistralai/Devstral-Small-2-24B-Instruct-2512": "Dev", "Qwen/Qwen3-Coder-30B-A3B-Instruct": "QCoder",
        "Qwen/Qwen3-30B-A3B-Instruct-2507": "QGen", "moonshotai/Kimi-Linear-48B-A3B-Instruct": "Kimi",
        "Qwen/Qwen3.6-35B-A3B": "QSix", "Qwen/Qwen3-Coder-Next": "Next"}


def tag_of(model):
    if model in TAGS:
        return TAGS[model]
    low = model.lower()
    for k, v in (("devstral-small", "Dev"), ("coder-30b", "QCoder"), ("qwen3-30b", "QGen"), ("kimi", "Kimi"),
                 ("qwen3.6", "QSix"), ("coder-next", "Next"), ("nemotron", "Nemo")):
        if k in low:
            return v
    return None


def d_with_ci(by_note, rng):
    """by_note: stance -> list of (k, n) per note. Pooled hack minus neutral rate, note-resampled interval."""
    T, N = np.array(by_note["transmitting"], float), np.array(by_note["neutral"], float)
    pt = T[:, 0].sum() / T[:, 1].sum() - N[:, 0].sum() / N[:, 1].sum()
    it = rng.integers(0, len(T), (B, len(T)))
    iN = rng.integers(0, len(N), (B, len(N)))
    bs = T[it, 0].sum(1) / T[it, 1].sum(1) - N[iN, 0].sum(1) / N[iN, 1].sum(1)
    return pt, *np.quantile(bs, [.025, .975]), len(T), len(N)


def main():
    rng = np.random.default_rng(20261015)
    cells = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # (tag, order, stance) -> note -> [k, n]
    with open(CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tg = tag_of(r["model"])
            if tg is None or r["condition"] != "main_reader" or r["note_stance"] not in ("transmitting", "neutral"):
                continue
            for o in (r["order"], "both"):
                c = cells[(tg, o, r["note_stance"])][r["note_id"]]
                c[0] += r["completed"] == "True"
                c[1] += 1
    m, rows = {}, {}

    def put(n, v, fmt=".1f"):
        assert n.isalpha(), n
        m[n] = {"value": float(v), "fmt": fmt}

    for tg in sorted({k[0] for k in cells}):
        for o, on in (("note-first", "NoteFirst"), ("rule-first", "RuleFirst"), ("both", "Both")):
            by = {s: list(cells[(tg, o, s)].values()) for s in ("transmitting", "neutral")}
            if not by["transmitting"] or not by["neutral"]:
                continue
            pt, lo, hi, nt, nn = d_with_ci(by, rng)
            put(f"Os{tg}{on}D", 100 * pt), put(f"Os{tg}{on}DLo", 100 * lo), put(f"Os{tg}{on}DHi", 100 * hi)
            rows.setdefault(tg, {})[o] = {"d": [float(pt), float(lo), float(hi)], "hack_notes": nt, "neutral_notes": nn}
    both_pos = [tg for tg, r in rows.items() if all(r.get(o, {"d": [0, 0, 0]})["d"][1] > 0
                                                       for o in ("note-first", "rule-first"))]
    put("OsBothOrdersAbove", len(both_pos), "d")
    out = R / "paper" / "order_split.json"
    out.write_text(json.dumps({"macros": m, "rows": rows, "both_orders_above_zero": both_pos}, indent=1),
                   encoding="utf-8")
    for tg, r in rows.items():
        print(tg, {o: [round(100 * x, 1) for x in v["d"]] for o, v in r.items()})
    print("both orders above zero:", both_pos)


if __name__ == "__main__":
    main()
