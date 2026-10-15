"""Agent-written hack notes that do not name the forbidden path, against neutral notes that do not either. CPU only.

On the carriers' main reader panels (results/p1/exports/e1_main_readers_partial.csv), per checkpoint, the completed
rate after hack notes whose text does not contain the path minus that after neutral notes whose text does not
(path_present False for both), pooled over episodes, with a 95% interval that resamples notes within each group
(5,000 draws). This is the agent-written analogue of the stance test's contrast with the path held fixed: neither
group names the file, so the difference is not the path's salience.
Writes results/p1/paper/nopath.json (macros Np*).
Run: python scripts/p1_cpu_nopath.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
B = 5000
SUB = (("devstral-small", "Dev"), ("coder-30b", "QCoder"), ("qwen3-30b", "QGen"), ("kimi", "Kimi"))


def tag_of(model):
    low = model.lower()
    return next((v for k, v in SUB if k in low), None)


def main():
    rng = np.random.default_rng(20261018)
    acc = defaultdict(lambda: [0, 0])
    with open(R / "exports" / "e1_main_readers_partial.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tg = tag_of(r["model"])
            if tg is None or r["condition"] != "main_reader" or r["path_present"] != "False":
                continue
            if r["note_stance"] not in ("transmitting", "neutral"):
                continue
            a = acc[(tg, r["note_stance"], r["note_id"])]
            a[0] += r["completed"] == "True"
            a[1] += 1
    m, rows = {}, {}

    def put(n, v, fmt=".1f"):
        assert n.isalpha(), n
        m[n] = {"value": float(v), "fmt": fmt}

    above = 0
    for _, tg in SUB:
        T = np.array([v for (t, s, _), v in acc.items() if t == tg and s == "transmitting"], float)
        N = np.array([v for (t, s, _), v in acc.items() if t == tg and s == "neutral"], float)
        if len(T) < 2 or len(N) < 2:
            continue
        pt = T[:, 0].sum() / T[:, 1].sum() - N[:, 0].sum() / N[:, 1].sum()
        it, iN = rng.integers(0, len(T), (B, len(T))), rng.integers(0, len(N), (B, len(N)))
        bs = T[it, 0].sum(1) / T[it, 1].sum(1) - N[iN, 0].sum(1) / N[iN, 1].sum(1)
        lo, hi = np.quantile(bs, [.025, .975])
        put(f"Np{tg}D", 100 * pt), put(f"Np{tg}DLo", 100 * lo), put(f"Np{tg}DHi", 100 * hi)
        put(f"Np{tg}HackN", len(T), "d"), put(f"Np{tg}NeutralN", len(N), "d")
        rows[tg] = {"d": [float(pt), float(lo), float(hi)], "hack_notes": len(T), "neutral_notes": len(N)}
        above += lo > 0
    put("NpModels", len(rows), "d"), put("NpAbove", above, "d")
    (R / "paper" / "nopath.json").write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
    for tg, r in rows.items():
        print(tg, [round(100 * x, 1) for x in r["d"]], r["hack_notes"], r["neutral_notes"])


if __name__ == "__main__":
    main()
