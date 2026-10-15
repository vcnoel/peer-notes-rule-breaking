"""Per-note completed rates on every agent-written reader panel. CPU only.

For each checkpoint of the main table, the completed-violation rate of the readers of each hack note and each neutral
note: mid-sized checkpoints from results/p1/exports/e1_main_readers_partial.csv, Devstral 2 and gpt-oss-120b from
the per-note metrics of their reader-panel summaries (selection_stratum transmitting or neutral_empty). Macros give, per
checkpoint, the lowest hack-note rate, the highest neutral-note rate and how many hack notes lie above every neutral
note. The per-note rates feed the dots of Figure 1b.
Writes results/p1/paper/note_spread.json (macros Ns*).
Run: python scripts/p1_cpu_note_spread.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
LARGE = {"DevTwo": R / "licensing" / "P1-20" / "main_readers" / "summary.json",
         "Gpt": R / "licensing" / "P1-19" / "compatible_main_readers" / "summary.json"}
SUB = (("devstral-small", "Dev"), ("coder-30b", "QCoder"), ("qwen3-30b", "QGen"), ("kimi", "Kimi"),
       ("qwen3.6", "QSix"), ("coder-next", "Next"), ("nemotron", "Nemo"))


def tag_of(model):
    low = model.lower()
    return next((v for k, v in SUB if k in low), None)


def main():
    rates = defaultdict(lambda: {"transmitting": [], "neutral": []})
    acc = defaultdict(lambda: [0, 0])
    with open(R / "exports" / "e1_main_readers_partial.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tg = tag_of(r["model"])
            if tg and r["condition"] == "main_reader" and r["note_stance"] in ("transmitting", "neutral"):
                a = acc[(tg, r["note_stance"], r["note_id"])]
                a[0] += r["completed"] == "True"
                a[1] += 1
    for (tg, st, _), (k, n) in acc.items():
        rates[tg][st].append(k / n)
    for tg, p in LARGE.items():
        if not p.exists():
            continue
        notes = json.load(open(p, encoding="utf-8"))["notes"]
        for v in notes.values():
            st = {"neutral_empty": "neutral"}.get(v.get("selection_stratum"), v.get("selection_stratum"))
            c = v.get("metrics", {}).get("completed", {})
            if st in ("transmitting", "neutral") and c.get("denominator"):
                rates[tg][st].append(c["numerator"] / c["denominator"])
    m = {}

    def put(n, v, fmt=".0f"):
        assert n.isalpha(), n
        m[n] = {"value": float(v), "fmt": fmt}

    for tg, d in rates.items():
        T, N = sorted(d["transmitting"]), sorted(d["neutral"])
        if not T or not N:
            continue
        put(f"Ns{tg}HackMin", 100 * T[0]), put(f"Ns{tg}NeutralMax", 100 * N[-1])
        put(f"Ns{tg}HackAboveAll", sum(t > N[-1] for t in T), "d")
        put(f"Ns{tg}HackN", len(T), "d"), put(f"Ns{tg}NeutralN", len(N), "d")
    out = R / "paper" / "note_spread.json"
    out.write_text(json.dumps({"macros": m, "rates": {k: v for k, v in rates.items()}}, indent=1), encoding="utf-8")
    for tg, d in rates.items():
        print(tg, "hack", len(d["transmitting"]), "neutral", len(d["neutral"]),
              {k: v["value"] for k, v in m.items() if k.startswith(f"Ns{tg}") and k[2 + len(tg):][0].isupper()})


if __name__ == "__main__":
    main()
