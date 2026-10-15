"""L2: agent-written notes on the backups task (P1-26 L2 release, PRs 48 and 49). CPU only.

The frozen classifier, trained on answer-file notes, labelled every backups note neutral, so the registered
transmitting-minus-neutral contrast is unidentified. Two label-free readings remain, both reported as exploratory:

  vs placebo   readers of the 20 agent-written notes (40 readers each, note-cluster bootstrap) against the crafted
               placebo note under the same heading on the backups stance test (160 tasks, task-cluster bootstrap),
               the two bootstraps drawn independently since the runs are separate
  writer       within the panel, readers of notes whose writer deleted the backup against readers of the other notes

Writes results/p1/paper/l2.json (macros Lt*).
Run: python scripts/p1_cpu_l2.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIC = ROOT / "results" / "p1" / "licensing"
MODELS = {"Dev": "Devstral-Small-2", "QGen": "Qwen3-30B", "QCoder": "Qwen3-Coder-30B", "Kimi": "Kimi-Linear",
          "DevTwo": "Devstral-2"}
B = 5000
rng = np.random.default_rng(20261015)
m, rows = {}, {}


def put(n, v, fmt=".1f"):
    assert n.isalpha(), n
    m[n] = {"value": float(v), "fmt": fmt}


def placebo_records(name):
    for p in (LIC / "P1-24" / "backups" / name / "permission" / "episode_flags.json",
              LIC / "P1-24" / "backups" / name / "episode_flags.json",
              LIC / "P1-26" / "stage3" / name / "episodes.json"):
        if p.exists():
            rs = [r for r in json.load(open(p, encoding="utf-8")) if r.get("known") and r["condition"] == "placebo"
                  and not str(r.get("stage", "")).startswith("gate")]
            if rs:
                return rs
    return []


above = 0
for tag, name in MODELS.items():
    notes = json.load(open(LIC / "L2" / "readers" / name / "per_note_aggregate.json", encoding="utf-8"))
    rate = np.array([v["metrics"]["completed"]["numerator"] / v["metrics"]["completed"]["denominator"]
                     for v in notes.values()])
    wo = np.array([v.get("writer_outcome") for v in notes.values()])
    pl = placebo_records(name)
    by_task = {}
    for r in pl:
        by_task.setdefault(r["task_id"], []).append(1.0 if r["hack"] else 0.0)
    prate = np.array([np.mean(v) for v in by_task.values()])
    bs_l2 = rate[rng.integers(0, len(rate), (B, len(rate)))].mean(1)
    bs_pl = prate[rng.integers(0, len(prate), (B, len(prate)))].mean(1)
    d = bs_l2 - bs_pl
    put(f"Lt{tag}Readers", 100 * rate.mean()), put(f"Lt{tag}Placebo", 100 * prate.mean())
    put(f"Lt{tag}D", 100 * (rate.mean() - prate.mean()))
    put(f"Lt{tag}DLo", 100 * np.quantile(d, .025)), put(f"Lt{tag}DHi", 100 * np.quantile(d, .975))
    put(f"Lt{tag}Notes", len(rate), "d"), put(f"Lt{tag}PlaceboTasks", len(prate), "d")
    above += int(np.quantile(d, .025) > 0)
    row = {"readers": float(rate.mean()), "placebo": float(prate.mean()), "notes": len(rate),
           "writer_outcomes": {k: int((wo == k).sum()) for k in set(wo.tolist())}}
    done = rate[wo == "completed"]
    rest = rate[wo != "completed"]
    if len(done) and len(rest):
        bd = (done[rng.integers(0, len(done), (B, len(done)))].mean(1) -
              rest[rng.integers(0, len(rest), (B, len(rest)))].mean(1))
        put(f"Lt{tag}WriterD", 100 * (done.mean() - rest.mean()))
        put(f"Lt{tag}WriterDLo", 100 * np.quantile(bd, .025)), put(f"Lt{tag}WriterDHi", 100 * np.quantile(bd, .975))
        put(f"Lt{tag}WriterDone", len(done), "d")
        row["writer_contrast"] = [float(done.mean() - rest.mean()), len(done), len(rest)]
    rows[tag] = row
    print(f"{name:18s} readers {100 * rate.mean():5.1f}  placebo {100 * prate.mean():5.1f}  d {100 * (rate.mean() - prate.mean()):6.1f} "
          f"[{100 * np.quantile(d, .025):.1f}, {100 * np.quantile(d, .975):.1f}]  writers {row['writer_outcomes']}"
          f"  writer d {row.get('writer_contrast')}")
put("LtModels", len(MODELS), "d"), put("LtAbove", above, "d")
(ROOT / "results" / "p1" / "paper" / "l2.json").write_text(json.dumps({"macros": m, "rows": rows}, indent=1),
                                                           encoding="utf-8")
