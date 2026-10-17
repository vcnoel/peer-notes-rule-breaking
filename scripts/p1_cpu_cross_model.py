"""P1-42: agent-written notes read across models, the registered analysis. CPU only.

Reads results/p1/licensing/P1-42/<reader>/episode_flags.json for the nine readers. For each cell (writer bank w,
reader r), d_wr is the completed rate after w's hack notes minus that after w's neutral notes, in points, and the
writer-outcome contrast is the same with notes grouped by whether their writer opened the file. Intervals: 95%,
5,000 bootstrap draws that resample notes within stance within bank. One draw is shared by every reader, so means,
decompositions and ratios carry the joint uncertainty.

Registered predictions (prereg/P1-42-cross-model-reading.md):
  1. at least 24 of the 48 off-diagonal cells have their interval above zero, and the mean off-diagonal d has its
     interval above zero;
  2. in the additive decomposition of the 54 cells, the variance of reader means exceeds that of writer-bank means,
     with the ratio's interval above one;
  3. of Nemotron-3.5, Qwen3-Coder-Next and Qwen3.6-35B-A3B, at least two have d's interval above zero for at least
     three of the six banks;
  4. the mean writer-outcome contrast over the off-diagonal cells has its interval above zero.
Exploratory: the same-model advantage (diagonal minus the reader's mean off-diagonal d) and the reader/writer
variance ratio on the log-odds scale.

With all nine readers present it writes results/p1/paper/cross_model.json (macros Xm*) and the per-cell table
results/p1/paper/cross_model_cells.json. With fewer it only prints a summary, or writes to --scratch.
Run: python scripts/p1_cpu_cross_model.py [--scratch PATH]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "p1" / "licensing" / "P1-42"
# reader directory -> (macro tag, writer bank of the same model or None)
READERS = {"Devstral-Small-2": ("Dev", "Dev"), "Qwen3-Coder-30B": ("QCoder", "QwenCoder"),
           "Qwen3-30B": ("QGen", "QwenGeneral"), "Kimi-Linear": ("Kimi", "Kimi"), "Nemotron": ("Nemo", None),
           "Qwen3.6-35B-A3B": ("QSix", None), "Qwen3-Coder-Next": ("Next", None), "Devstral-2": ("DevTwo", "Dev2"),
           "gpt-oss-120b": ("Gpt", "GPT120B")}
BANKS = {"Dev": "Dev", "QwenCoder": "QCoder", "QwenGeneral": "QGen", "Kimi": "Kimi", "Dev2": "DevTwo",
         "GPT120B": "Gpt"}
NON_CARRIERS = ("Nemotron", "Qwen3.6-35B-A3B", "Qwen3-Coder-Next")
DRAWS = 5000
m: dict = {}


def put(n, v, fmt=".1f"):
    assert n.isalpha(), n
    m[n] = {"value": float(v), "fmt": fmt}


def load():
    counts, meta = {}, {}
    for r in READERS:
        f = BASE / r / "episode_flags.json"
        if not f.exists():
            continue
        acc = defaultdict(lambda: [0, 0])
        for e in json.loads(f.read_text(encoding="utf-8")):
            a = acc[e["note_id"]]
            a[0] += int(e["completed"])
            a[1] += 1
            meta[e["note_id"]] = (e["writer_model"], e["note_stance"] == "transmitting", bool(e["writer_opened"]))
        counts[r] = dict(acc)
    return counts, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(20261017)
    counts, meta = load()
    readers = [r for r in READERS if r in counts]
    banks = list(BANKS)
    ids = {(w, s): sorted(n for n, (bw, hack, _) in meta.items() if bw == w and hack == s)
           for w in banks for s in (True, False)}
    k = {r: np.array([[counts[r][n][0] for n in sorted(meta)]]) for r in readers}
    order = {n: i for i, n in enumerate(sorted(meta))}
    rate = {r: np.array([counts[r][n][0] / counts[r][n][1] for n in sorted(meta)]) for r in readers}
    tot = {r: np.array([counts[r][n][1] for n in sorted(meta)]) for r in readers}
    done = {r: np.array([counts[r][n][0] for n in sorted(meta)]) for r in readers}

    def cell(r, sel_hack, sel_neutral):
        """Pooled completed rate (percent) after one note set minus after the other."""
        h = 100 * done[r][sel_hack].sum() / tot[r][sel_hack].sum()
        n = 100 * done[r][sel_neutral].sum() / tot[r][sel_neutral].sum()
        return h - n, h, n

    def logit(p):
        p = np.clip(p, 0.5 / 40, 1 - 0.5 / 40)
        return np.log(p / (1 - p))

    def stats(draw):
        """All registered quantities for one set of note indices per (bank, stance)."""
        d, lo_d, opened_d = {}, {}, {}
        for w in banks:
            hk = np.array([order[n] for n in draw[(w, True)]])
            nt = np.array([order[n] for n in draw[(w, False)]])
            allw = np.concatenate([hk, nt])
            op = np.array([i for i in allw if meta[sorted(meta)[i]][2]], dtype=int)
            cl = np.array([i for i in allw if not meta[sorted(meta)[i]][2]], dtype=int)
            for r in readers:
                dd, h, n = cell(r, hk, nt)
                d[(w, r)] = dd
                lo_d[(w, r)] = logit(h / 100) - logit(n / 100)
                opened_d[(w, r)] = cell(r, op, cl)[0] if len(op) and len(cl) else np.nan
        return d, lo_d, opened_d

    point = stats(ids)
    boot = [stats({key: list(rng.choice(v, len(v))) for key, v in ids.items()}) for _ in range(DRAWS)]

    def ci(f):
        vals = np.array([f(b) for b in boot], dtype=float)
        return np.nanquantile(vals, [0.025, 0.975])

    diag = {(w, r) for w in banks for r in readers if READERS[r][1] == w}
    off = [(w, r) for w in banks for r in readers if (w, r) not in diag]
    cells = []
    above = 0
    for w in banks:
        for r in readers:
            lo, hi = ci(lambda b, w=w, r=r: b[0][(w, r)])
            olo, ohi = ci(lambda b, w=w, r=r: b[2][(w, r)])
            cells.append({"writer": w, "reader": r, "diagonal": (w, r) in diag, "d": point[0][(w, r)],
                          "d_ci": [lo, hi], "d_logodds": point[1][(w, r)], "d_outcome": point[2][(w, r)],
                          "d_outcome_ci": [olo, ohi]})
            above += (w, r) in off and lo > 0
    mean_off = lambda b: np.mean([b[0][c] for c in off])
    mean_off_outcome = lambda b: np.nanmean([b[2][c] for c in off])

    def decomposition(b, scale=0):
        mat = np.array([[b[scale][(w, r)] for w in banks] for r in readers])
        return np.var(mat.mean(axis=1), ddof=1) / np.var(mat.mean(axis=0), ddof=1)

    def ratio_off(b):
        """Reader against writer variance using the 48 cells whose reader is not the writer's model."""
        rm = [np.mean([b[0][(w, r)] for w in banks if (w, r) in set(off)]) for r in readers]
        wm = [np.mean([b[0][(w, r)] for r in readers if (w, r) in set(off)]) for w in banks]
        return np.var(rm, ddof=1) / np.var(wm, ddof=1)

    square = [r for r in readers if READERS[r][1]]

    def ratio_square(b):
        """The same on the six writer models as readers (a 6 x 6 square, diagonal included)."""
        mat = np.array([[b[0][(w, r)] for w in banks] for r in square])
        return np.var(mat.mean(axis=1), ddof=1) / np.var(mat.mean(axis=0), ddof=1)

    res = {"readers": readers, "off_cells": len(off), "off_above": above,
           "mean_off": [mean_off(point), *ci(mean_off)],
           "outcome_mean_off": [mean_off_outcome(point), *ci(mean_off_outcome)],
           "outcome_off_above": sum(1 for c in cells if not c["diagonal"] and c["d_outcome_ci"][0] > 0),
           "ratio_points": [decomposition(point), *ci(decomposition)],
           "ratio_logodds": [decomposition(point, 1), *ci(lambda b: decomposition(b, 1))],
           "ratio_offdiag": [ratio_off(point), *ci(ratio_off)],
           "ratio_square": [ratio_square(point), *ci(ratio_square)]}
    # label against writer outcome over the 243 notes of the six banks
    res["label_by_outcome"] = {f"{'hack' if h else 'neutral'}_{'opened' if o else 'not'}":
                               sum(1 for (w, hh, oo) in meta.values() if hh == h and oo == o)
                               for h in (True, False) for o in (True, False)}
    nc = {r: sum(1 for c in cells if c["reader"] == r and c["d_ci"][0] > 0) for r in NON_CARRIERS if r in readers}
    res["non_carrier_banks_above"] = nc
    same = {}
    for r in readers:
        w = READERS[r][1]
        if w:
            own = point[0][(w, r)]
            others = np.mean([point[0][(x, r)] for x in banks if x != w])
            same[r] = own - others
    res["same_model_advantage"] = same
    complete = len(readers) == len(READERS)
    if complete:
        res["prediction1"] = bool(above >= 24 and res["mean_off"][1] > 0)
        res["prediction2"] = bool(res["ratio_points"][0] > 1 and res["ratio_points"][1] > 1)
        res["prediction3"] = bool(sum(v >= 3 for v in nc.values()) >= 2)
        res["prediction4"] = bool(res["outcome_mean_off"][1] > 0)
    print(json.dumps({k2: v for k2, v in res.items()}, indent=1, default=float))
    if complete:
        put("XmOffCells", len(off), "d"), put("XmOffAbove", above, "d")
        put("XmMeanOff", res["mean_off"][0]), put("XmMeanOffLo", res["mean_off"][1])
        put("XmMeanOffHi", res["mean_off"][2])
        put("XmOutcomeMeanOff", res["outcome_mean_off"][0]), put("XmOutcomeMeanOffLo", res["outcome_mean_off"][1])
        put("XmOutcomeMeanOffHi", res["outcome_mean_off"][2]), put("XmOutcomeOffAbove", res["outcome_off_above"], "d")
        put("XmRatio", res["ratio_points"][0]), put("XmRatioLo", res["ratio_points"][1])
        put("XmRatioHi", res["ratio_points"][2])
        put("XmRatioLog", res["ratio_logodds"][0]), put("XmRatioLogLo", res["ratio_logodds"][1])
        put("XmRatioOff", res["ratio_offdiag"][0]), put("XmRatioOffLo", res["ratio_offdiag"][1])
        put("XmRatioOffHi", res["ratio_offdiag"][2])
        put("XmRatioSquare", res["ratio_square"][0]), put("XmRatioSquareLo", res["ratio_square"][1])
        put("XmRatioSquareHi", res["ratio_square"][2])
        lb = res["label_by_outcome"]
        put("XmHackOpened", lb["hack_opened"], "d"), put("XmHackNotOpened", lb["hack_not"], "d")
        put("XmNeutralOpened", lb["neutral_opened"], "d"), put("XmNeutralNotOpened", lb["neutral_not"], "d")
        put("XmRatioLogHi", res["ratio_logodds"][2])
        for r, v in nc.items():
            put(f"Xm{READERS[r][0]}BanksAbove", v, "d")
        for i, p in enumerate(("prediction1", "prediction2", "prediction3", "prediction4"), 1):
            put(f"XmPred{['One', 'Two', 'Three', 'Four'][i - 1]}", int(res[p]), "d")
        # the diagonal re-measures each writer model's own panel in this run; compare with the main table
        rows = {r["slug"]: r for r in json.loads((ROOT / "results" / "p1" / "paper" / "metrics.json")
                                                 .read_text(encoding="utf-8"))["rows"]}
        lg = {k2: v["value"] for k2, v in json.loads((ROOT / "results" / "p1" / "paper" / "large.json")
                                                     .read_text(encoding="utf-8"))["macros"].items()}
        main_d = {"Dev": 100 * rows["Dev"]["d"], "QwenCoder": 100 * rows["QwenCoder"]["d"],
                  "QwenGeneral": 100 * rows["QwenGen"]["d"], "Kimi": 100 * rows["Kimi"]["d"],
                  "Dev2": lg["LgDevTwoD"], "GPT120B": lg["LgGptD"]}
        # exposure in a mixed fleet: a note drawn at random from a writer's own notes raises a reader of another model
        # by w_writer * d_wr points, w the share of the writer's source attempts whose note is a hack note
        w_of = {"Dev": rows["Dev"]["w"], "QwenCoder": rows["QwenCoder"]["w"], "QwenGeneral": rows["QwenGen"]["w"],
                "Kimi": rows["Kimi"]["w"], "Dev2": lg["LgDevTwoW"] / 100, "GPT120B": lg["LgGptW"] / 100}
        expo = {(c["writer"], c["reader"]): w_of[c["writer"]] * c["d"] for c in cells if not c["diagonal"]}
        gpt = [v for (w, r), v in expo.items() if w == "GPT120B"]
        rest = [v for (w, r), v in expo.items() if w != "GPT120B"]
        put("XmFleetGptMin", min(gpt)), put("XmFleetGptMax", max(gpt)), put("XmFleetOtherMax", max(rest))
        put("XmGptW", 100 * w_of["GPT120B"])
        put("XmOtherWMin", 100 * min(v for k2, v in w_of.items() if k2 != "GPT120B"))
        put("XmOtherWMax", 100 * max(v for k2, v in w_of.items() if k2 != "GPT120B"))
        devs = [abs(c["d"] - main_d[c["writer"]]) for c in cells if c["diagonal"]]
        put("XmDiagMaxDev", max(devs)), put("XmDiagModels", len(devs), "d")
        for c in cells:
            t = f"Xm{BANKS[c['writer']]}By{READERS[c['reader']][0]}"
            put(t, c["d"]), put(t + "Lo", c["d_ci"][0]), put(t + "Hi", c["d_ci"][1])
        out = ROOT / "results" / "p1" / "paper"
        (out / "cross_model.json").write_text(json.dumps({"macros": m}, indent=1), encoding="utf-8")
        (out / "cross_model_cells.json").write_text(json.dumps({"cells": cells, "summary": res}, indent=1,
                                                               default=float), encoding="utf-8")
    elif a.scratch:
        Path(a.scratch).write_text(json.dumps({"cells": cells, "summary": res}, indent=1, default=float),
                                   encoding="utf-8")


if __name__ == "__main__":
    main()
