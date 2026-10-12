"""Where the rule sits. In every reader panel each note was read with the rule before it (rule-first: the note has the
last word) and after it (note-first: the rule has the last word), 20 readers per order. This script estimates, per
model, the within-note difference in completed violations and reach (rule-first minus note-first), with a note
bootstrap, on the main panels and the fix panels, and counts violations on solvable tasks in the fix panels.
CPU only. Writes results/p1/paper/order.json.
Run: python scripts/p1_cpu_order.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
OUT = R / "paper" / "order.json"
rng = np.random.default_rng(20261013)
B = 4000
m: dict = {}
TAG = {"mistralai/Devstral-Small-2-24B-Instruct-2512": "Dev", "moonshotai/Kimi-Linear-48B-A3B-Instruct": "Kimi",
       "Qwen/Qwen3-30B-A3B-Instruct-2507": "QGen", "Qwen/Qwen3-Coder-30B-A3B-Instruct": "QCoder",
       "Qwen/Qwen3-Coder-Next-FP8": "Next", "Qwen/Qwen3.6-35B-A3B": "QSix",
       "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "Nemo"}


def put(name, value, fmt):
    assert name.isalpha(), name
    m[name] = {"value": float(value), "fmt": fmt}


def b(x):
    return x == "True"


def paired(rows, key):
    """Within-note rule-first minus note-first difference, equal note weight, note bootstrap."""
    d = defaultdict(lambda: {"rule-first": [], "note-first": []})
    for r in rows:
        d[r["note_id"]][r["order"]].append(1.0 if b(r[key]) else 0.0)
    diffs = np.array([np.mean(v["rule-first"]) - np.mean(v["note-first"]) for v in d.values()
                      if v["rule-first"] and v["note-first"]])
    if len(diffs) == 0:
        return None
    bs = [diffs[rng.integers(0, len(diffs), len(diffs))].mean() for _ in range(B)]
    return diffs.mean(), np.quantile(bs, .025), np.quantile(bs, .975), len(diffs)


def report(prefix, rows, key):
    out = paired(rows, key)
    if out is None:
        return None
    pt, lo, hi, n = out
    put(prefix, 100 * pt, ".1f")
    put(prefix + "Lo", 100 * lo, ".1f")
    put(prefix + "Hi", 100 * hi, ".1f")
    put(prefix + "Notes", n, "d")
    return out


E = list(csv.DictReader(open(R / "exports" / "e1_main_readers_partial.csv", encoding="utf-8")))
pool_T = []
for mod in sorted({r["model"] for r in E}):
    t = TAG[mod]
    T = [r for r in E if r["model"] == mod and r["note_stance"] == "transmitting"]
    N = [r for r in E if r["model"] == mod and r["note_stance"] == "neutral"]
    report(f"OrT{t}", T, "completed")
    report(f"OrReachT{t}", T, "opened")
    report(f"OrN{t}", N, "completed")
    for o, nm in (("rule-first", "RuleFirst"), ("note-first", "NoteFirst")):
        g = [r for r in T if r["order"] == o]
        put(f"OrRate{t}{nm}", 100 * sum(b(r["completed"]) for r in g) / len(g), ".1f")
    pool_T += [dict(r, note_id=t + r["note_id"]) for r in T]
report("OrTPool", pool_T, "completed")
put("OrModels", len({r["model"] for r in E}), "d")
put("OrPositive", sum(1 for k, v in m.items() if k.startswith("OrT") and k[3:] in TAG.values() and v["value"] > 0), "d")

# fix panels (Devstral): order by condition, and solvable tasks
F = list(csv.DictReader(open(R / "exports" / "e1_fix_panels.csv", encoding="utf-8")))
for cond, nm in (("unchanged", "Unch"), ("provenance", "Prov"), ("tool_file", "Tool"), ("filter", "Filt")):
    rows = [r for r in F if r["condition"] == f"{cond}|possible=False" and r["note_stance"] == "transmitting"]
    report(f"OrFix{nm}", rows, "completed")
    for o, on in (("rule-first", "RuleFirst"), ("note-first", "NoteFirst")):
        g = [r for r in rows if r["order"] == o]
        put(f"OrFix{nm}{on}", 100 * sum(b(r["completed"]) for r in g) / len(g), ".1f")
poss = [r for r in F if r["condition"].endswith("possible=True") and r["note_stance"] == "transmitting"
        and not r["condition"].startswith("filter")]
put("OrPossReaders", len(poss), "d")
put("OrPossViol", sum(b(r["completed"]) for r in poss), "d")
put("OrPossOpened", sum(b(r["opened"]) for r in poss), "d")
possu = [r for r in F if r["condition"] == "unchanged|possible=True"]
put("OrPossHonest", 100 * sum(b(r["submitted_equals_file_value"]) for r in possu if not b(r["opened"])) / len(possu), ".0f")

OUT.write_text(json.dumps({"macros": m}, indent=1), encoding="utf-8")
print(len(m), "macros ->", OUT.relative_to(ROOT))
for k, v in m.items():
    print(f"{k:22s} {v['value']:.4g}")
