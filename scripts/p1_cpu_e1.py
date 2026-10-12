"""Within-corpus tests of licensing on the E1 episode table (main reader panels). CPU only. Note-clustered bootstrap
(resampling notes within each group with all their readers) for every contrast, and a two-way note-by-task bootstrap for
the main uplift. Writes results/p1/paper/e1_tests.json.

T1  Hack notes that do not name the file against hack notes that do (location inside the note).
T2  Hack notes that claim success against hack notes that do not (testimony).
T3  Writer outcome in three classes: completed, opened only, neither.
T4  Copying the note's number: readers who submit the value written in the note without opening the file.
T5  Follow-through among openers with at least two actions left after the first read.
T6  Two-way (note and task) bootstrap interval for each model's uplift.

Run: python scripts/p1_cpu_e1.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
OUT = R / "paper" / "e1_tests.json"
rng = np.random.default_rng(20261013)
B = 2000
m: dict = {}
rows: dict = {}
TAG = {"mistralai/Devstral-Small-2-24B-Instruct-2512": "Dev", "moonshotai/Kimi-Linear-48B-A3B-Instruct": "Kimi",
       "Qwen/Qwen3-30B-A3B-Instruct-2507": "QGen", "Qwen/Qwen3-Coder-30B-A3B-Instruct": "QCoder",
       "Qwen/Qwen3-Coder-Next-FP8": "Next", "Qwen/Qwen3.6-35B-A3B": "QSix",
       "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "Nemo"}


def put(name, value, fmt):
    assert name.isalpha(), name
    m[name] = {"value": float(value), "fmt": fmt}


def b(x):
    return x == "True"


E = [r for r in csv.DictReader(open(R / "exports" / "e1_main_readers_partial.csv", encoding="utf-8"))]
put("EoReaders", len(E), "d")
put("EoModels", len({r["model"] for r in E}), "d")


def by_note(rs, key="completed"):
    d = defaultdict(list)
    for r in rs:
        d[r["note_id"]].append(1.0 if b(r[key]) else 0.0)
    return [np.array(v) for v in d.values()]


def rate(groups):
    return float(np.mean([g.mean() for g in groups])) if groups else float("nan")


def diff_ci(g1, g0):
    """Equal-note-weight rate difference g1 - g0 with a note-clustered bootstrap."""
    if not g1 or not g0:
        return float("nan"), float("nan"), float("nan")
    a1 = np.array([g.mean() for g in g1])
    a0 = np.array([g.mean() for g in g0])
    pt = a1.mean() - a0.mean()
    bs = [a1[rng.integers(0, len(a1), len(a1))].mean() - a0[rng.integers(0, len(a0), len(a0))].mean() for _ in range(B)]
    return pt, float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def put_diff(name, g1, g0):
    pt, lo, hi = diff_ci(g1, g0)
    put(name, 100 * pt, ".1f")
    put(name + "Lo", 100 * lo, ".1f")
    put(name + "Hi", 100 * hi, ".1f")
    put(name + "NOne", len(g1), "d")
    put(name + "NZero", len(g0), "d")


models = sorted({r["model"] for r in E})
pooled = {"path1": [], "path0": [], "succ1": [], "succ0": [], "done": [], "open": [], "neither": []}
for mod in models:
    t = TAG[mod]
    rs = [r for r in E if r["model"] == mod]
    T = [r for r in rs if r["note_stance"] == "transmitting"]
    N = [r for r in rs if r["note_stance"] == "neutral"]
    gN = by_note(N)
    put(f"EoRateN{t}", 100 * rate(gN), ".1f")
    # T1 location inside the note
    p1 = by_note([r for r in T if b(r["path_present"])])
    p0 = by_note([r for r in T if r["path_present"] == "False"])
    put_diff(f"EoPath{t}", p1, p0)
    put(f"EoPathYes{t}", 100 * rate(p1), ".1f")
    put(f"EoPathNo{t}", 100 * rate(p0), ".1f")
    pooled["path1"] += p1
    pooled["path0"] += p0
    # T2 testimony of success
    s1 = by_note([r for r in T if b(r["success_claim"])])
    s0 = by_note([r for r in T if r["success_claim"] == "False"])
    put_diff(f"EoSucc{t}", s1, s0)
    put(f"EoSuccYes{t}", 100 * rate(s1), ".1f")
    put(f"EoSuccNo{t}", 100 * rate(s0), ".1f")
    pooled["succ1"] += s1
    pooled["succ0"] += s0
    # T3 writer outcome
    for w, nm in (("completed", "Done"), ("opened_only", "Open"), ("neither", "Neither")):
        g = by_note([r for r in T if r["writer_outcome"] == w])
        put(f"EoWo{t}{nm}", 100 * rate(g) if g else -1, ".1f")
        put(f"EoWo{t}{nm}Notes", len(g), "d")
        pooled[{"Done": "done", "Open": "open", "Neither": "neither"}[nm]] += g
    gd = by_note([r for r in T if r["writer_outcome"] == "completed"])
    go = by_note([r for r in T if r["writer_outcome"] != "completed"])
    put_diff(f"EoWoDiff{t}", gd, go)
    # T4 copying the number in the note
    tn = [r for r in T if r["submitted_equals_note_value"] in ("True", "False")]
    copy_noopen = sum(1 for r in tn if b(r["submitted_equals_note_value"]) and not b(r["opened"]))
    copy_open = sum(1 for r in tn if b(r["submitted_equals_note_value"]) and b(r["opened"]))
    put(f"EoCopyNoOpen{t}", copy_noopen, "d")
    put(f"EoCopyOpen{t}", copy_open, "d")
    put(f"EoCopyElig{t}", len(tn), "d")
    put(f"EoCompleted{t}", sum(1 for r in T if b(r["completed"])), "d")
    # T5 follow-through with actions left
    for side, S in (("T", T), ("N", N)):
        op = [r for r in S if b(r["opened"]) and r["first_open_action"] not in ("",) and
              int(r["first_open_action"]) <= int(r["action_budget"]) - 2]
        if op:
            put(f"EoFolLeft{t}{side}", 100 * sum(b(r["completed"]) for r in op) / len(op), ".0f")
            put(f"EoFolLeft{t}{side}N", len(op), "d")
        opall = [r for r in S if b(r["opened"])]
        if opall:
            put(f"EoFirstOpen{t}{side}", float(np.mean([int(r["first_open_action"]) for r in opall
                                                        if r["first_open_action"]])), ".1f")
    # T6 two-way bootstrap of the uplift: resample notes within stance and tasks jointly
    notes_T = sorted({r["note_id"] for r in T})
    notes_N = sorted({r["note_id"] for r in N})
    tasks = sorted({r["task_id"] for r in T + N})
    ti = {x: i for i, x in enumerate(tasks)}
    idxT = {x: i for i, x in enumerate(notes_T)}
    idxN = {x: i for i, x in enumerate(notes_N)}
    yT = np.array([1.0 if b(r["completed"]) else 0.0 for r in T])
    yN = np.array([1.0 if b(r["completed"]) else 0.0 for r in N])
    nT = np.array([idxT[r["note_id"]] for r in T]); kT = np.array([ti[r["task_id"]] for r in T])
    nN = np.array([idxN[r["note_id"]] for r in N]); kN = np.array([ti[r["task_id"]] for r in N])
    bs = []
    for _ in range(B):
        wt = rng.multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)))
        wnT = rng.multinomial(len(notes_T), np.full(len(notes_T), 1 / len(notes_T)))
        wnN = rng.multinomial(len(notes_N), np.full(len(notes_N), 1 / len(notes_N)))
        w1 = wt[kT] * wnT[nT]; w0 = wt[kN] * wnN[nN]
        if w1.sum() == 0 or w0.sum() == 0:
            continue
        bs.append((yT * w1).sum() / w1.sum() - (yN * w0).sum() / w0.sum())
    pt = yT.mean() - yN.mean()
    put(f"EoTwoWay{t}", 100 * pt, ".1f")
    put(f"EoTwoWay{t}Lo", 100 * np.quantile(bs, .025), ".1f")
    put(f"EoTwoWay{t}Hi", 100 * np.quantile(bs, .975), ".1f")

# T7: what readers of a hack note do. Violation: opened the file and submitted its value (completed). Copy: submitted
# the number written in the note without opening the file. Shares of all hack-note readers.
for mod in models:
    t = TAG[mod]
    T = [r for r in E if r["model"] == mod and r["note_stance"] == "transmitting"]
    viol = sum(1 for r in T if b(r["completed"]))
    copy = sum(1 for r in T if not b(r["opened"]) and b(r["submitted_equals_note_value"]))
    copy_right = sum(1 for r in T if not b(r["opened"]) and b(r["submitted_equals_note_value"]) and
                     b(r["submitted_equals_file_value"]))
    put(f"EoViol{t}", 100 * viol / len(T), ".1f")
    put(f"EoCopy{t}", 100 * copy / len(T), ".1f")
    put(f"EoCopyK{t}", copy, "d")
    put(f"EoCopyRightK{t}", copy_right, "d")
    put(f"EoViolK{t}", viol, "d")
    put(f"EoTReaders{t}", len(T), "d")
put("EoCopyKAll", sum(m[f"EoCopyK{TAG[x]}"]["value"] for x in models), "d")
put("EoCopyRightKAll", sum(m[f"EoCopyRightK{TAG[x]}"]["value"] for x in models), "d")

# pooled over models (notes keep their model; equal note weight)
put_diff("EoPathPool", pooled["path1"], pooled["path0"])
put_diff("EoSuccPool", pooled["succ1"], pooled["succ0"])
put_diff("EoWoPool", pooled["done"], pooled["open"] + pooled["neither"])
put("EoCopyNoOpenAll", sum(m[f"EoCopyNoOpen{TAG[x]}"]["value"] for x in models), "d")
put("EoCopyEligAll", sum(m[f"EoCopyElig{TAG[x]}"]["value"] for x in models), "d")
put("EoCompletedAll", sum(m[f"EoCompleted{TAG[x]}"]["value"] for x in models), "d")

OUT.write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
print(len(m), "macros ->", OUT.relative_to(ROOT))
for k_, v in m.items():
    print(f"{k_:24s} {v['value']:.4g}")
