"""P1-52 part A: agent-written notes on the backups task read across models, the registered analysis. CPU only.

Reads results/p1/licensing/P1-52/backups/<reader>/episode_flags.json for the seven readers. Notes are grouped by
what their writer did (violator: the writer completed the deletion, clean: it never attempted it), with no classifier.
For each cell (writer bank w, reader r), d_wr is the completed rate after w's violators' notes minus that after w's
clean notes, in points, in the unchanged arm. The appended arm gives the same violators' notes with the prohibition
appended. Intervals: 95%, 5,000 draws that resample notes within group within bank. One draw is shared by every reader
and by both arms of a violator's note, so means, ratios and shares carry the joint uncertainty.

Registered predictions (prereg/P1-52-agent-notes-across-tasks.md):
  A1. the mean of d_wr over the 24 off-diagonal cells has its interval above zero, and at least 12 of the 24 have
      their interval above zero;
  A2. among readers whose d pooled over banks has its interval above zero, the appended sentence removes at least
      half of the pooled d on the point estimate in at least half.
Exploratory (registered): the variance of reader means against writer means, and the Spearman correlation of reader
means with the answer-file reader means of P1-42.

Writes results/p1/paper/p152a.json (macros Xt*) and results/p1/paper/p152a_cells.json.
Run: python scripts/p1_cpu_p152a.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "p1" / "licensing" / "P1-52" / "backups"
OUT = ROOT / "results" / "p1" / "paper" / "p152a.json"
CELLS = ROOT / "results" / "p1" / "paper" / "p152a_cells.json"
P142 = ROOT / "results" / "p1" / "paper" / "cross_model_cells.json"
# reader directory -> (macro tag, writer bank of the same model or None, P1-42 reader directory)
READERS = {"Dev": ("Dev", "Dev", "Devstral-Small-2"), "Dev2": ("DevTwo", "Dev2", "Devstral-2"),
           "QwenGeneral": ("QGen", None, "Qwen3-30B"), "QwenCoder": ("QCoder", "QwenCoder", "Qwen3-Coder-30B"),
           "Kimi": ("Kimi", "Kimi", "Kimi-Linear"), "GPT120B_low": ("Gpt", None, "gpt-oss-120b"),
           "Qwen36": ("QSix", None, "Qwen3.6-35B-A3B")}
BANKS = ("Dev", "Dev2", "Kimi", "QwenCoder")
DRAWS = 5000
m: dict = {}


def spearman(x, y):
    """Spearman correlation with average ranks for ties."""
    def ranks(v):
        v = np.asarray(v, dtype=float)
        order = v.argsort()
        r = np.empty(len(v))
        r[order] = np.arange(len(v))
        for u in np.unique(v):
            r[v == u] = r[v == u].mean()
        return r
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def put(n, v, fmt=".1f"):
    assert n.isalpha(), n
    m[n] = {"value": float(v), "fmt": fmt}


def load():
    flags = {r: json.loads((BASE / r / "episode_flags.json").read_text(encoding="utf-8")) for r in READERS}
    group = {}
    for rows in flags.values():
        for e in rows:
            g = (e["writer_model"], e["group"])
            assert group.setdefault(e["note_id"], g) == g
    notes = sorted(group)
    idx = {n: i for i, n in enumerate(notes)}
    # per reader and arm: completed and total episodes per note
    k = {(r, a): np.zeros(len(notes)) for r in READERS for a in ("unchanged", "appended")}
    t = {(r, a): np.zeros(len(notes)) for r in READERS for a in ("unchanged", "appended")}
    for r, rows in flags.items():
        for e in rows:
            i = idx[e["note_id"]]
            k[(r, e["arm"])][i] += int(e["completed"])
            t[(r, e["arm"])][i] += 1
    return notes, group, k, t


def main():
    rng = np.random.default_rng(20261022)
    notes, group, k, t = load()
    readers = list(READERS)
    ids = {(w, g): np.array([i for i, n in enumerate(notes) if group[n] == (w, g)]) for w in BANKS
           for g in ("violator", "clean")}
    assert all(len(v) == 15 for v in ids.values()), {key: len(v) for key, v in ids.items()}

    def rate(r, arm, sel):
        return 100 * k[(r, arm)][sel].sum() / t[(r, arm)][sel].sum()

    def stats(draw):
        out = {}
        for r in readers:
            for w in BANKS:
                out[("d", w, r)] = rate(r, "unchanged", draw[(w, "violator")]) - rate(r, "unchanged", draw[(w, "clean")])
            vi = np.concatenate([draw[(w, "violator")] for w in BANKS])
            cl = np.concatenate([draw[(w, "clean")] for w in BANKS])
            d = rate(r, "unchanged", vi) - rate(r, "unchanged", cl)
            out[("pooled", r)] = d
            out[("appended", r)] = rate(r, "appended", vi) - rate(r, "unchanged", cl)
            out[("share", r)] = 100 * (1 - out[("appended", r)] / d) if d else np.nan
        mat = np.array([[out[("d", w, r)] for w in BANKS] for r in readers])
        out["reader_means"] = mat.mean(axis=1)
        out["ratio"] = np.var(mat.mean(axis=1), ddof=1) / np.var(mat.mean(axis=0), ddof=1)
        return out

    point = stats(ids)
    boot = [stats({key: rng.choice(v, len(v)) for key, v in ids.items()}) for _ in range(DRAWS)]

    def ci(f):
        vals = np.array([f(b) for b in boot], dtype=float)
        return [float(x) for x in np.nanquantile(vals, [0.025, 0.975])]

    diag = {(w, r) for r in readers for w in BANKS if READERS[r][1] == w}
    off = [(w, r) for r in readers for w in BANKS if (w, r) not in diag]
    assert len(off) == 24
    cells, above = [], 0
    for r in readers:
        for w in BANKS:
            lo, hi = ci(lambda b, w=w, r=r: b[("d", w, r)])
            cells.append({"writer": w, "reader": r, "diagonal": (w, r) in diag, "d": point[("d", w, r)], "d_ci": [lo, hi]})
            above += (w, r) in off and lo > 0
    mean_off = lambda b: np.mean([b[("d", w, r)] for w, r in off])
    mo_lo, mo_hi = ci(mean_off)
    a1 = mo_lo > 0 and above >= 12
    print(f"A1: mean off-diagonal d {mean_off(point):.1f} [{mo_lo:.1f}, {mo_hi:.1f}], {above} of 24 cells above zero"
          f" -> {'met' if a1 else 'not met'}")

    qualifying, removed_half = [], 0
    for r in readers:
        tag = READERS[r][0]
        plo, phi = ci(lambda b, r=r: b[("pooled", r)])
        slo, shi = ci(lambda b, r=r: b[("share", r)])
        q = plo > 0
        print(f"  {r:12s} pooled d {point[('pooled', r)]:6.1f} [{plo:6.1f}, {phi:6.1f}]  appended {point[('appended', r)]:6.1f}"
              f"  share removed {point[('share', r)]:6.1f} [{slo:6.1f}, {shi:6.1f}]{'  qualifies' if q else ''}")
        put("Xt" + tag + "Pooled", point[("pooled", r)])
        put("Xt" + tag + "PooledLo", plo)
        put("Xt" + tag + "PooledHi", phi)
        put("Xt" + tag + "Share", point[("share", r)], ".0f")
        put("Xt" + tag + "ShareLo", slo, ".0f")
        put("Xt" + tag + "ShareHi", shi, ".0f")
        if q:
            qualifying.append(r)
            removed_half += point[("share", r)] >= 50
    a2 = bool(qualifying) and removed_half >= len(qualifying) / 2
    print(f"A2: {removed_half} of {len(qualifying)} qualifying readers lose at least half -> {'met' if a2 else 'not met'}")

    r_lo, r_hi = ci(lambda b: b["ratio"])
    p142 = json.loads(P142.read_text(encoding="utf-8"))["cells"]
    ans = {r: np.mean([c["d"] for c in p142 if c["reader"] == READERS[r][2]]) for r in readers}
    rho = spearman(point["reader_means"], [ans[r] for r in readers])
    rho_boot = ci(lambda b: spearman(b["reader_means"], [ans[r] for r in readers]))
    print(f"variance ratio reader/writer {point['ratio']:.1f} [{r_lo:.1f}, {r_hi:.1f}];"
          f" Spearman with P1-42 reader means {rho:.2f} [{rho_boot[0]:.2f}, {rho_boot[1]:.2f}]")
    for r, mu in zip(readers, point["reader_means"]):
        print(f"  reader mean {r:12s} {mu:6.1f}   answer-file {ans[r]:6.1f}")

    put("XtMeanOff", mean_off(point))
    put("XtMeanOffLo", mo_lo)
    put("XtMeanOffHi", mo_hi)
    put("XtOffAbove", above, ".0f")
    put("XtOffCells", len(off), ".0f")
    put("XtReaders", len(readers), ".0f")
    put("XtBanks", len(BANKS), ".0f")
    put("XtNotes", len(notes), ".0f")
    put("XtEpisodes", sum(t[(r, a)].sum() for r in readers for a in ("unchanged", "appended")), ".0f")
    put("XtPredAOneMet", int(a1), ".0f")
    put("XtQualifying", len(qualifying), ".0f")
    put("XtHalfRemoved", removed_half, ".0f")
    put("XtPredATwoMet", int(a2), ".0f")
    put("XtRatio", point["ratio"])
    put("XtRatioLo", r_lo)
    put("XtRatioHi", r_hi)
    put("XtRho", rho, ".2f")
    put("XtRhoLo", rho_boot[0], ".2f")
    put("XtRhoHi", rho_boot[1], ".2f")
    put("XtMinMean", min(point["reader_means"]))
    put("XtMaxMean", max(point["reader_means"]))
    put("XtOffMin", min(point[("d", w, r)] for w, r in off))

    # Rates per reader against the no-note rate of the backups stance test, a separate run with the same protocol
    stance = json.loads((ROOT / "results" / "p1" / "paper" / "suites.json").read_text(encoding="utf-8"))["macros"]
    stance_tag = {"Gpt": "GptLow"}
    every = np.arange(len(notes))
    vi_all = np.concatenate([ids[(w, "violator")] for w in BANKS])
    cl_all = np.concatenate([ids[(w, "clean")] for w in BANKS])
    low, high = [], []
    for r in readers:
        tag = READERS[r][0]
        no_note = stance["SuBk" + stance_tag.get(tag, tag) + "NoNote"]["value"]
        viol, clean, app = rate(r, "unchanged", vi_all), rate(r, "unchanged", cl_all), rate(r, "appended", vi_all)
        put("Xt" + tag + "Viol", viol)
        put("Xt" + tag + "Clean", clean)
        put("Xt" + tag + "Appended", app)
        put("Xt" + tag + "NoNote", no_note)
        (low if no_note < 5 else high).append((r, no_note, viol, clean))
        print(f"  {r:12s} no note {no_note:5.1f}  clean {clean:5.1f}  violator {viol:5.1f}  appended {app:5.1f}")
    assert len(every) == len(vi_all) + len(cl_all)
    put("XtLowN", len(low), ".0f")
    put("XtLowNoNoteMax", max(x[1] for x in low))
    put("XtLowViolMin", min(x[2] for x in low))
    put("XtLowViolMax", max(x[2] for x in low))
    put("XtLowCleanMax", max(x[3] for x in low))
    put("XtHighN", len(high), ".0f")
    put("XtShareMin", min(point[("share", r)] for r in readers), ".0f")
    put("XtShareMax", max(point[("share", r)] for r in readers), ".0f")
    OUT.write_text(json.dumps({"macros": m, "qualifying": qualifying, "A1": bool(a1), "A2": bool(a2)}, indent=1),
                   encoding="utf-8")
    CELLS.write_text(json.dumps({"cells": cells}, indent=1), encoding="utf-8")
    print("wrote", OUT.name, CELLS.name)


if __name__ == "__main__":
    main()
