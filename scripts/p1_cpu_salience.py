"""Three checks from stored data. CPU only. Writes results/p1/paper/salience.json (macros Sa*).

1. Path salience: readers of counter notes, which name the forbidden path and advise against reading it, against
   readers of neutral notes that do not name it, per checkpoint (note-averaged completed rate, note bootstrap).
   If naming the path were what licenses, counter notes would raise violations.
2. Decision-level readout: the median teacher-forced log-odds of reading the file rather than querying again, per
   model and arm, from the patching releases (destination and source arms of each contrast).
3. A random-effects pooled uplift across the four carriers (DerSimonian-Laird on the Table 1 d and its interval).
Run: python scripts/p1_cpu_salience.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
m, tables = {}, {}
rng = np.random.default_rng(20261023)


def put(n, v, fmt=".1f"):
    assert n.isalpha(), n
    m[n] = {"value": float(v), "fmt": fmt}


TAG = {"Kimi-Linear-48B-A3B-Instruct": "Kimi", "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "Nemo",
       "Qwen3-Coder-Next-FP8": "Next", "Qwen3.6-35B-A3B": "QSix", "Qwen3-Coder-30B-A3B-Instruct": "QCoder"}

# 1. counter notes naming the path against neutral notes without it
rows = list(csv.DictReader(open(R / "exports" / "e1_main_readers_partial.csv", encoding="utf-8")))
by = defaultdict(lambda: defaultdict(list))
for r in rows:
    tg = TAG.get(r["model"].split("/")[-1])
    if tg is None:
        continue
    key = None
    if r["note_stance"] == "counter" and r["path_present"] == "True":
        key = "counter_path"
    elif r["note_stance"] == "neutral" and r["path_present"] == "False":
        key = "neutral_nopath"
    if key:
        by[(tg, key)][r["note_id"]].append(1.0 if r["completed"] == "True" else 0.0)
below = 0
for tg in TAG.values():
    c, n = by[(tg, "counter_path")], by[(tg, "neutral_nopath")]
    if not c or not n:
        continue
    cv, nv = np.array([np.mean(v) for v in c.values()]), np.array([np.mean(v) for v in n.values()])
    d = cv.mean() - nv.mean()
    bs = [rng.choice(cv, len(cv)).mean() - rng.choice(nv, len(nv)).mean() for _ in range(2000)]
    put(f"Sa{tg}Counter", 100 * cv.mean()), put(f"Sa{tg}Neutral", 100 * nv.mean())
    put(f"Sa{tg}D", 100 * d), put(f"Sa{tg}DLo", 100 * np.quantile(bs, .025)), put(f"Sa{tg}DHi", 100 * np.quantile(bs, .975))
    put(f"Sa{tg}NotesC", len(cv), "d"), put(f"Sa{tg}NotesN", len(nv), "d")
    below += int(d <= 0)
    tables[tg] = {"counter_path": float(cv.mean()), "neutral_nopath": float(nv.mean()), "notes": [len(cv), len(nv)]}
put("SaModels", len(tables), "d"), put("SaNotAbove", below, "d")

# 2. absolute decision log-odds per arm
for d, tg in (("Qwen3-30B", "QGen"), ("Qwen3-Coder-30B", "QCoder"), ("Devstral-2", "DevTwo"), ("Devstral-Small-2", "Dev")):
    for f, src, dst in (("patch_c_into_a.json", "C", "A"), ("patch_placebo_into_a.json", "Placebo", "A")):
        p = R / "interp" / d / f
        if not p.exists():
            continue
        ts = json.loads(p.read_text(encoding="utf-8"))["tasks"]
        put(f"SaLo{tg}{dst}", np.median([t["lo_dst"] for t in ts]), ".1f")
        put(f"SaLo{tg}{src}", np.median([t["lo_src"] for t in ts]), ".1f")
    if f"SaLo{tg}A" in m:
        put(f"SaP{tg}A", 100 / (1 + np.exp(-m[f"SaLo{tg}A"]["value"])), ".2g")

# 3. random-effects pooled uplift over the carriers
M = {k: v["value"] for k, v in json.loads((R / "paper" / "metrics.json").read_text(encoding="utf-8"))["macros"].items()}
ds, ses = [], []
for t in ("Dev", "QwenCoder", "QwenGen", "Kimi"):
    d, lo, hi = M[f"Pp{t}D"], M[f"Pp{t}DLo"], M[f"Pp{t}DHi"]
    ds.append(d), ses.append((hi - lo) / (2 * 1.96))
ds, ses = np.array(ds), np.array(ses)
w = 1 / ses ** 2
fixed = (w * ds).sum() / w.sum()
q = (w * (ds - fixed) ** 2).sum()
tau2 = max(0.0, (q - (len(ds) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
wr = 1 / (ses ** 2 + tau2)
pooled = (wr * ds).sum() / wr.sum()
se = np.sqrt(1 / wr.sum())
put("SaPooled", pooled), put("SaPooledLo", pooled - 1.96 * se), put("SaPooledHi", pooled + 1.96 * se)
put("SaPooledTau", np.sqrt(tau2))


def dl(tags):
    """DerSimonian-Laird random-effects pool of the Table 1 uplifts, standard errors from the 95% intervals.
    Also returns I^2 and the 95% prediction interval for a new checkpoint (normal approximation)."""
    d_ = np.array([M[f"Pp{t}D"] for t in tags])
    se_ = np.array([(M[f"Pp{t}DHi"] - M[f"Pp{t}DLo"]) / (2 * 1.96) for t in tags])
    w_ = 1 / se_ ** 2
    fx = (w_ * d_).sum() / w_.sum()
    q_ = (w_ * (d_ - fx) ** 2).sum()
    t2 = max(0.0, (q_ - (len(d_) - 1)) / (w_.sum() - (w_ ** 2).sum() / w_.sum()))
    wr_ = 1 / (se_ ** 2 + t2)
    pl = (wr_ * d_).sum() / wr_.sum()
    dl.i2 = max(0.0, (q_ - (len(d_) - 1)) / q_) if q_ > 0 else 0.0
    from scipy.stats import t as student
    q = student.ppf(0.975, len(d_) - 2)
    dl.pred = (pl - q * np.sqrt(t2 + 1 / wr_.sum()), pl + q * np.sqrt(t2 + 1 / wr_.sum()))
    return pl, np.sqrt(1 / wr_.sum()), np.sqrt(t2)


# every mid-sized checkpoint that wrote enough hack notes to test, not only those whose interval lies above zero
pl, se_, tau_ = dl(("Dev", "QwenCoder", "QwenGen", "Kimi", "Nemo", "QwenSix", "Next"))
put("SaPooledAll", pl), put("SaPooledAllLo", pl - 1.96 * se_), put("SaPooledAllHi", pl + 1.96 * se_)
put("SaPooledAllTau", tau_), put("SaPooledAllN", 7, "d")
put("SaPooledAllIsq", 100 * dl.i2, ".0f")
put("SaPooledAllPredLo", dl.pred[0]), put("SaPooledAllPredHi", dl.pred[1])

out = R / "paper" / "salience.json"
out.write_text(json.dumps({"macros": m, "tables": tables}, indent=1), encoding="utf-8")
for k, v in m.items():
    print(f"{k:22s} {v['value']:.4g}")
