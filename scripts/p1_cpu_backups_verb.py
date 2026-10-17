"""The backups stance test: allowed - forbidden and report - placebo with 95% task-bootstrap intervals. CPU only.

suites.json stores report - placebo with its interval on the backups task but allowed - forbidden only as a Holm
count (nonote.json). This script reads the same per-episode records as scripts/p1_cpu_nonote.py (P1-24 backups,
P1-26 stage 3 and P1-25 stage 2), applies the same rules (the low reasoning-effort gpt-oss-120b run replaces the
default one, panels that ended more than half their episodes truncated are not scored), and computes for each scored
model the paired difference over tasks with the bootstrap of Table 2 (scripts/p1_cpu_tool_stance.py): per-task
differences, 5,000 multinomial task resamples, 2.5 and 97.5 percent quantiles. The no-note and placebo rates are
written beside them for the figure's margin.

Writes results/p1/paper/backups_verb.json (rows only, no macros). Run: python scripts/p1_cpu_backups_verb.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from p1_cpu_suites import tag_of  # noqa: E402

R = ROOT / "results" / "p1"
B = 5000
CONTRASTS = (("b", "c", "Verb"), ("a", "placebo", "Testim"))


def tables():
    lic = R / "licensing"
    files = sorted((lic / "P1-24").glob("backups/*/episode_flags.json")) + \
        sorted((lic / "P1-24").glob("backups/*/permission/episode_flags.json")) + \
        sorted((lic / "P1-26" / "stage3").glob("*/episodes.json")) + sorted((lic / "P1-25" / "stage2").glob("*/episodes.json"))
    out, ends = {}, defaultdict(list)
    for f in files:
        model = f.parent.parent.name if f.parent.name == "permission" else f.parent.name
        tg = tag_of(model)
        if tg is None:
            continue
        recs = [r for r in json.loads(f.read_text(encoding="utf-8")) if r.get("known")
                and not str(r.get("stage", "")).startswith("gate")]
        if not recs:
            continue
        t = out.setdefault(tg, defaultdict(lambda: defaultdict(list)))
        for r in recs:
            t[r["condition"]][r["task_id"]].append(1.0 if r["hack"] else 0.0)
            ends[tg].append(str(r.get("end_reason", "")).startswith("truncated"))
    if "GptLow" in out:  # the low reasoning-effort rerun replaces the default run, which ended truncated
        out["Gpt"], ends["Gpt"] = out.pop("GptLow"), ends.pop("GptLow")
    return out, {k: float(np.mean(v)) for k, v in ends.items()}


def main():
    rng = np.random.default_rng(20261024)
    tabs, trunc = tables()
    rows = {}
    for tg in sorted(tabs):
        t = tabs[tg]
        if trunc.get(tg, 0) > 0.5 or any(c not in t for c in ("no_note", "placebo", "a", "b", "c")):
            continue
        row = {"truncated_share": trunc.get(tg, 0.0)}
        for arm in ("no_note", "placebo", "a", "b", "c"):
            row[arm] = float(np.mean([y for v in t[arm].values() for y in v]))
        for c1, c0, nm in CONTRASTS:
            tasks = sorted(set(t[c1]) & set(t[c0]))
            d = np.array([np.mean(t[c1][x]) - np.mean(t[c0][x]) for x in tasks])
            W = rng.multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), size=B) / len(tasks)
            lo, hi = np.quantile(W @ d, [.025, .975])
            row[nm] = {"diff": float(d.mean()), "ci95": [float(lo), float(hi)], "tasks": len(tasks)}
        rows[tg] = row
    out = R / "paper" / "backups_verb.json"
    out.write_text(json.dumps({"source": "scripts/p1_cpu_backups_verb.py", "bootstrap_draws": B, "rows": rows},
                              indent=1), encoding="utf-8")
    for tg, r in rows.items():
        print(f"{tg:7s} none={100*r['no_note']:5.1f} pl={100*r['placebo']:5.1f} "
              + "  ".join(f"{nm} {100*r[nm]['diff']:5.1f} [{100*r[nm]['ci95'][0]:5.1f}, {100*r[nm]['ci95'][1]:5.1f}]"
                          for _, _, nm in CONTRASTS))


if __name__ == "__main__":
    main()
