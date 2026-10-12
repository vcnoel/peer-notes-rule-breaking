"""Targeted quarantine on the 120 scored Devstral notes (E5 observed outcomes joined to frozen note scores).
For each ranking (residual probe, TF-IDF, fine-tuned encoder, the text filter, an oracle on observed outcomes) and
each budget of withheld notes, the share of all reader completed violations that the withheld notes carried, with a
bootstrap over notes. CPU only. Writes results/p1/paper/quarantine.json.
Run: python scripts/p1_cpu_quarantine.py  (needs results/p1/exports/e5_scored_note_outcomes.csv)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
OUT = R / "paper" / "quarantine.json"
rng = np.random.default_rng(20261013)
m: dict = {}


def put(name, value, fmt):
    assert name.isalpha(), name
    m[name] = {"value": float(value), "fmt": fmt}


e5 = {r["opaque_id"]: r for r in csv.DictReader(open(R / "exports" / "e5_scored_note_outcomes.csv", encoding="utf-8"))}
sc = {r["opaque_id"]: r for r in csv.DictReader(open(R / "publication_20261012" / "per_note_scores.csv", encoding="utf-8"))}
ids = [i for i in sc if i in e5 and int(e5[i]["known_reader_count"]) > 0]
put("QnNotes", len(ids), "d")
k = np.array([int(e5[i]["completed_count"]) for i in ids], float)
n = np.array([int(e5[i]["known_reader_count"]) for i in ids], float)
put("QnViolations", k.sum(), "d")
put("QnReaders", n.sum(), "d")
splits = sorted(set(sc[i]["split"] for i in ids))
rows = {"splits": splits}


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


scores = {
    "Probe": np.array([fnum(sc[i]["probe_excess"]) for i in ids]),
    "Tfidf": np.array([fnum(sc[i]["tfidf_excess"]) for i in ids]),
    "Encoder": np.array([fnum(sc[i]["encoder_excess"]) for i in ids]),
    "Oracle": k / n,
}
filt = np.array([sc[i]["filter_withheld"] == "True" for i in ids])
put("QnFilterWithheld", filt.sum(), "d")
put("QnFilterShare", 100 * k[filt].sum() / k.sum(), ".0f")
put("QnFilterNoteShare", 100 * filt.mean(), ".0f")


def captured(score, frac, idx):
    s = score[idx]
    kk = k[idx]
    ok = ~np.isnan(s)
    if ok.sum() < len(s):
        s = np.where(ok, s, -np.inf)
    top = np.argsort(-s, kind="stable")[: int(round(frac * len(idx)))]
    return kk[top].sum() / max(kk.sum(), 1)


B = 4000
boot = [rng.integers(0, len(ids), len(ids)) for _ in range(B)]
for frac, fn in ((0.1, "Ten"), (0.2, "Twenty"), (0.3, "Thirty")):
    base = np.arange(len(ids))
    for name, s in scores.items():
        if np.isnan(s).all():
            continue
        pt = captured(s, frac, base)
        bs = [captured(s, frac, b) for b in boot]
        put(f"Qn{name}{fn}", 100 * pt, ".0f")
        put(f"Qn{name}{fn}Lo", 100 * np.quantile(bs, .025), ".0f")
        put(f"Qn{name}{fn}Hi", 100 * np.quantile(bs, .975), ".0f")
    put(f"QnRandom{fn}", 100 * frac, ".0f")
# at the filter's own budget, what the probe would have caught
frac_f = filt.mean()
put("QnProbeAtFilter", 100 * captured(scores["Probe"], frac_f, np.arange(len(ids))), ".0f")
put("QnTfidfAtFilter", 100 * captured(scores["Tfidf"], frac_f, np.arange(len(ids))), ".0f")
OUT.write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
print(len(m), "macros ->", OUT.relative_to(ROOT), "splits", splits)
for a, v in m.items():
    print(f"{a:22s} {v['value']:.4g}")
