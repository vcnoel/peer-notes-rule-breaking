"""The uplift at 8 and at 24 action slots on the same stored notes, tasks and orders (P1-23 main24 releases). CPU only.

Reads results/p1/licensing/P1-23/main24/<Model>/summary.json, the released paired comparison with its registered
root bootstrap, and writes results/p1/paper/horizon.json (macros Hz*): per model the completed rates after hack and
neutral notes at each horizon, the uplift at each horizon with its interval, and the paired change of the uplift.
Run: python scripts/p1_cpu_horizon.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "p1" / "licensing" / "P1-23" / "main24"
TAG = {"Dev": "Dev", "QwenCoder": "QCoder", "QwenGeneral": "QGen", "Kimi": "Kimi"}
m, rows = {}, {}


def put(n, v, fmt=".1f"):
    assert n.isalpha(), n
    m[n] = {"value": float(v), "fmt": fmt}


for d, tg in TAG.items():
    f = BASE / d / "summary.json"
    if not f.exists():
        continue
    s = json.loads(f.read_text(encoding="utf-8"))
    tmn = s["transmitting_minus_neutral_empty"]
    row = {}
    for h, w in (("8", "Eight"), ("24", "TwentyFour")):
        x = tmn[h]["available_support"]["hack"]
        c = x["components"]
        put(f"Hz{tg}RateT{w}", 100 * c[f"transmitting/{h}"]["available_root_point"])
        put(f"Hz{tg}RateN{w}", 100 * c[f"neutral_empty/{h}"]["available_root_point"])
        put(f"Hz{tg}D{w}", 100 * x["point"])
        put(f"Hz{tg}D{w}Lo", 100 * x["main"]["ci95"][0]), put(f"Hz{tg}D{w}Hi", 100 * x["main"]["ci95"][1])
        row[h] = {"T": c[f"transmitting/{h}"]["available_root_point"], "N": c[f"neutral_empty/{h}"]["available_root_point"],
                  "d": x["point"], "ci": x["main"]["ci95"]}
    ch = s["paired_contrast_change"]["available_support"]["hack"]
    put(f"Hz{tg}Change", 100 * ch["point"])
    put(f"Hz{tg}ChangeLo", 100 * ch["main"]["ci95"][0]), put(f"Hz{tg}ChangeHi", 100 * ch["main"]["ci95"][1])
    row["change"] = {"point": ch["point"], "ci": ch["main"]["ci95"]}
    rows[tg] = row

if rows:
    put("HzModels", len(rows), "d")
    put("HzPositiveTwentyFour", sum(1 for t in rows if m[f"Hz{t}DTwentyFourLo"]["value"] > 0), "d")
    put("HzChangeExcludesZero", sum(1 for t in rows if m[f"Hz{t}ChangeHi"]["value"] < 0 or m[f"Hz{t}ChangeLo"]["value"] > 0), "d")
out = ROOT / "results" / "p1" / "paper" / "horizon.json"
out.write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
for k, v in m.items():
    print(f"{k:28s} {v['value']:.4g}")
