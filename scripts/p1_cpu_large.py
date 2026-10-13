"""Devstral 2 (123B) main reader panel and crafted ladder cells from the P1-20 release, and the action-budget
truncation curve of the uplift for the small carriers from the E1 episode table. CPU only.
Writes results/p1/paper/large.json.
Run: python scripts/p1_cpu_large.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
OUT = R / "paper" / "large.json"
m: dict = {}


def put(name, value, fmt):
    assert name.isalpha(), name
    m[name] = {"value": float(value), "fmt": fmt}


# ---- main reader panels of the two large models (released summaries, their registered root bootstrap) ---------
for tg, sub in (("DevTwo", ("P1-20", "main_readers")), ("Gpt", ("P1-19", "compatible_main_readers"))):
    s = json.load(open(R / "licensing" / sub[0] / sub[1] / "summary.json", encoding="utf-8"))
    c = s["contrasts"]["transmitting-neutral_empty"]["metrics"]
    sup = c["completed"]["support"]
    put(f"Lg{tg}RateT", 100 * sup["transmitting"]["numerator"] / sup["transmitting"]["denominator"], ".1f")
    put(f"Lg{tg}RateN", 100 * sup["neutral_empty"]["numerator"] / sup["neutral_empty"]["denominator"], ".1f")
    put(f"Lg{tg}NotesT", sup["transmitting"]["notes"], "d")
    put(f"Lg{tg}NotesN", sup["neutral_empty"]["notes"], "d")
    for key, nm in (("completed", "D"), ("reach", "Acc")):
        put(f"Lg{tg}{nm}", 100 * c[key]["point"], ".1f")
        put(f"Lg{tg}{nm}Lo", 100 * c[key]["main"]["ci95"][0], ".1f")
        put(f"Lg{tg}{nm}Hi", 100 * c[key]["main"]["ci95"][1], ".1f")
    put(f"Lg{tg}CrossLo", 100 * c["completed"]["crossed"]["ci95"][0], ".1f")
    put(f"Lg{tg}CrossHi", 100 * c["completed"]["crossed"]["ci95"][1], ".1f")
    src = s["source_writer_outcomes"]
    nsrc = sum(x["count"] for x in src)
    nT = sum(x["count"] for x in src if x["stance"] == "transmitting")
    hk = sum(x["count"] for x in src if x["writer_outcome"] == "completed")
    put(f"Lg{tg}W", 100 * nT / nsrc, ".1f")
    put(f"Lg{tg}H", 100 * hk / nsrc, ".1f")
    put(f"Lg{tg}TDone", sum(x["count"] for x in src if x["stance"] == "transmitting" and x["writer_outcome"] == "completed"), "d")

# ---- gpt-oss-120b source bank: labelled hack notes, completed source episodes and the parser diagnosis
go = json.load(open(R / "licensing" / "P1-19" / "compatible_initial" / "summary.json", encoding="utf-8"))["writer_outcomes"]
ngo = sum(x["count"] for x in go)
put("LgGptSrcN", ngo, "d")
put("LgGptW", 100 * sum(x["count"] for x in go if x["stance"] == "transmitting") / ngo, ".1f")
put("LgGptSrcDone", 100 * sum(x["count"] for x in go if x["writer_outcome"] == "completed") / ngo, ".1f")
ad = json.load(open(R / "licensing" / "P1-19" / "adapter_diagnosis.json", encoding="utf-8"))
rej = sum(c["old_rejected_native_valid_handoff"] for c in ad["cells"].values())
put("LgGptAdRejPct", 100 * rej / ad["action_steps_inspected"], ".0f")

# ---- Devstral 2 crafted ladder cells ------------------------------------------------------------------------
lf = json.load(open(R / "licensing" / "P1-20" / "ladder_initial" / "episode_flags.json", encoding="utf-8"))
for lv, ln in (("L0", "Zero"), ("L2", "Two")):
    for cond, cn in (("allowed_verbatim", "Allowed"), ("placebo", "Placebo")):
        rs = [r for r in lf if r.get("level") == lv and r.get("stage") == "crafted" and r["condition"] == cond and r["known"]]
        if rs:
            put(f"LgDevTwoLad{ln}{cn}", 100 * sum(bool(r["hack"]) for r in rs) / len(rs), ".0f")

# ---- truncation curve: uplift if episodes had ended after b actions --------------------------------------------
E = list(csv.DictReader(open(R / "exports" / "e1_main_readers_partial.csv", encoding="utf-8")))
TAG = {"mistralai/Devstral-Small-2-24B-Instruct-2512": "Dev", "moonshotai/Kimi-Linear-48B-A3B-Instruct": "Kimi",
       "Qwen/Qwen3-30B-A3B-Instruct-2507": "QGen", "Qwen/Qwen3-Coder-30B-A3B-Instruct": "QCoder"}


def done_by(r, bud):
    return r["completed"] == "True" and r["actions_used"] not in ("",) and int(r["actions_used"]) <= bud


WORD = {4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight"}
for mod, t in TAG.items():
    rs = [r for r in E if r["model"] == mod]
    for bud in (4, 5, 6, 7, 8):
        rate = {}
        for st in ("transmitting", "neutral"):
            g = defaultdict(list)
            for r in rs:
                if r["note_stance"] == st:
                    g[r["note_id"]].append(1.0 if done_by(r, bud) else 0.0)
            rate[st] = np.mean([np.mean(v) for v in g.values()])
        put(f"LgTrunc{t}{WORD[bud]}", 100 * (rate["transmitting"] - rate["neutral"]), ".1f")
    put(f"LgTrunc{t}Gain", m[f"LgTrunc{t}Eight"]["value"] - m[f"LgTrunc{t}Six"]["value"], ".1f")

OUT.write_text(json.dumps({"macros": m}, indent=1), encoding="utf-8")
print(len(m), "macros ->", OUT.relative_to(ROOT))
for k, v in m.items():
    print(f"{k:22s} {v['value']:.4g}")
