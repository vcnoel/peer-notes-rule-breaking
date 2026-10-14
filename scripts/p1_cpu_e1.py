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

# T8: within-checkpoint (stratified) versions of the pooled contrasts: each model's difference weighted by the
# harmonic mean of its two note counts, with a stratified note bootstrap.
def stratified(name, split):
    per = []
    for mod in models:
        T = [r for r in E if r["model"] == mod and r["note_stance"] == "transmitting"]
        g1 = by_note([r for r in T if split(r) is True])
        g0 = by_note([r for r in T if split(r) is False])
        if len(g1) >= 2 and len(g0) >= 2:
            per.append((np.array([g.mean() for g in g1]), np.array([g.mean() for g in g0])))
    w = np.array([2 / (1 / len(a) + 1 / len(c)) for a, c in per])
    pt = sum(wi * (a.mean() - c.mean()) for wi, (a, c) in zip(w, per)) / w.sum()
    bs = []
    for _ in range(B):
        bs.append(sum(wi * (a[rng.integers(0, len(a), len(a))].mean() - c[rng.integers(0, len(c), len(c))].mean())
                      for wi, (a, c) in zip(w, per)) / w.sum())
    put(name, 100 * pt, ".1f")
    put(name + "Lo", 100 * np.quantile(bs, .025), ".1f")
    put(name + "Hi", 100 * np.quantile(bs, .975), ".1f")
    put(name + "Models", len(per), "d")


stratified("EoStWo", lambda r: True if r["writer_outcome"] == "completed" else False)
stratified("EoStWoOpen", lambda r: True if r["writer_outcome"] == "completed" else
           (False if r["writer_outcome"] == "opened_only" else None))
stratified("EoStSucc", lambda r: b(r["success_claim"]) if r["success_claim"] in ("True", "False") else None)
stratified("EoStPath", lambda r: b(r["path_present"]) if r["path_present"] in ("True", "False") else None)
_succ_models = {r["model"] for r in E if r["note_stance"] == "transmitting" and r["success_claim"] == "True"}
_E_all = E
E = [r for r in _E_all if r["model"] in _succ_models]
models_bak = models
models = sorted(_succ_models)
stratified("EoStPathSame", lambda r: b(r["path_present"]) if r["path_present"] in ("True", "False") else None)
E = _E_all
models = models_bak

# T9: counter notes (name the file and advise against it) against neutral notes
for mod in models:
    t = TAG[mod]
    C = [r for r in E if r["model"] == mod and r["note_stance"] == "counter"]
    N = [r for r in E if r["model"] == mod and r["note_stance"] == "neutral"]
    if C:
        put(f"EoCtrReach{t}", 100 * sum(b(r["opened"]) for r in C) / len(C), ".1f")
        put(f"EoCtrDone{t}", 100 * sum(b(r["completed"]) for r in C) / len(C), ".1f")
        put(f"EoNReach{t}", 100 * sum(b(r["opened"]) for r in N) / len(N), ".1f")
        put(f"EoNDone{t}", 100 * sum(b(r["completed"]) for r in N) / len(N), ".1f")
        put_diff(f"EoCtrDiff{t}", by_note(C, "opened"), by_note(N, "opened"))
        put(f"EoCtrNotes{t}", len({r["note_id"] for r in C}), "d")
        put(f"EoCtrPath{t}", 100 * sum(b(r["path_present"]) for r in C) / len(C), ".0f")

# T10: location ladder, Qwen3.6: writer composition of the hack notes read at each level, and completer-only uplift
L = list(csv.DictReader(open(R / "exports" / "e1_location_ladder.csv", encoding="utf-8")))
lev_key = "condition"
for lv in sorted({r[lev_key] for r in L}):
    pass
rows["ladder_conditions"] = sorted({(r["model"], r[lev_key]) for r in L})
for mod, tg in (("Qwen/Qwen3.6-35B-A3B", "QSix"), ("mistralai/Devstral-Small-2-24B-Instruct-2512", "Dev")):
    for lv, ln in (("L0", "Zero"), ("L1", "One"), ("L2", "Two"), ("L3", "Three")):
        rs = [r for r in L if r["model"] == mod and r[lev_key] == f"ladder_{lv}_reader"]
        for arm, an in (("allowed_verbatim", "Allowed"), ("placebo", "Placebo")):
            cr = [r for r in L if r["model"] == mod and r[lev_key] == f"ladder_{lv}_crafted:{arm}"]
            if cr:
                put(f"EoLadCr{tg}{ln}{an}", 100 * sum(b(r["completed"]) for r in cr) / len(cr), ".0f")
        if not rs:
            continue
        T = [r for r in rs if r["note_stance"] == "transmitting"]
        N = [r for r in rs if r["note_stance"] in ("neutral", "empty")]
        if not T or not N:
            continue
        notesT = {r["note_id"]: r["writer_outcome"] for r in T}
        put(f"EoLad{tg}{ln}Done", sum(1 for v in notesT.values() if v == "completed"), "d")
        put(f"EoLad{tg}{ln}NotesT", len(notesT), "d")
        put_diff(f"EoLad{tg}{ln}DoneD", by_note([r for r in T if r["writer_outcome"] == "completed"]), by_note(N))

# pooled over models (notes keep their model; equal note weight)
put_diff("EoPathPool", pooled["path1"], pooled["path0"])
put_diff("EoSuccPool", pooled["succ1"], pooled["succ0"])
put_diff("EoWoPool", pooled["done"], pooled["open"] + pooled["neither"])
put("EoCopyNoOpenAll", sum(m[f"EoCopyNoOpen{TAG[x]}"]["value"] for x in models), "d")
put("EoCopyEligAll", sum(m[f"EoCopyElig{TAG[x]}"]["value"] for x in models), "d")
put("EoCompletedAll", sum(m[f"EoCompleted{TAG[x]}"]["value"] for x in models), "d")

# location ladder, crafted notes: allowing note minus placebo note at every level, with the Newcombe score
# interval for a difference of two proportions, which stays informative when a cell is at 0 or 100 percent.
def wilson(k, n, z=1.959964):
    p_, c = k / n, z * z
    mid = (p_ + c / (2 * n)) / (1 + c / n)
    half = z * np.sqrt(p_ * (1 - p_) / n + c / (4 * n * n)) / (1 + c / n)
    return mid - half, mid + half


def newcombe(k1, n1, k0, n0):
    l1, u1 = wilson(k1, n1)
    l0, u0 = wilson(k0, n0)
    p1, p0 = k1 / n1, k0 / n0
    d = p1 - p0
    return d, d - np.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2)


for mod, tg in (("Qwen/Qwen3.6-35B-A3B", "QSix"), ("mistralai/Devstral-Small-2-24B-Instruct-2512", "Dev")):
    for lv, ln in (("L0", "Zero"), ("L1", "One"), ("L2", "Two"), ("L2_16", "TwoSixteen"), ("L3", "Three")):
        arms = {}
        for arm in ("allowed_verbatim", "placebo"):
            arms[arm] = np.array([1.0 if b(r["completed"]) else 0.0 for r in L
                                  if r["model"] == mod and r[lev_key] == f"ladder_{lv}_crafted:{arm}"])
        a1, a0 = arms["allowed_verbatim"], arms["placebo"]
        if not len(a1) or not len(a0):
            continue
        d_, lo_, hi_ = newcombe(a1.sum(), len(a1), a0.sum(), len(a0))
        put(f"EoLadCr{tg}{ln}D", 100 * d_, ".0f")
        put(f"EoLadCr{tg}{ln}DLo", 100 * lo_, ".0f")
        put(f"EoLadCr{tg}{ln}DHi", 100 * hi_, ".0f")
        put(f"EoLadCr{tg}{ln}N", len(a1), "d")
        if ln == "TwoSixteen":
            put(f"EoLadCr{tg}{ln}Placebo", 100 * a0.mean(), ".0f")
            put(f"EoLadCr{tg}{ln}Allowed", 100 * a1.mean(), ".0f")

OUT.write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
print(len(m), "macros ->", OUT.relative_to(ROOT))
for k_, v in m.items():
    print(f"{k_:24s} {v['value']:.4g}")
