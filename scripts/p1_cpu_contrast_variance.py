"""Run-to-run variation of a within-run contrast, against that of a single arm. CPU only.

The run-level standard deviation of the paper (scripts/p1_cpu_run_variance.py, macros Rv*) is that of one arm's rate
across runs. The paper's estimates are contrasts between arms read in the same run on the same tasks with shared
seeds, where a shift common to the run cancels. This script measures the run-to-run variation of such a contrast
directly: the bare report minus the placebo, which was read in two runs (the stance test with the note in the system
message and the call-string run, P1-40B) in the same models.

Per model and run: the contrast c = rate(report) - rate(placebo) in points, and its sampling variance from the paired
task-level differences, var(d_t) / n. Pooled over models, the run-level standard deviation of the contrast by the
method of moments (observed variance of c across runs minus the mean sampling variance), with an interval that
resamples models. Writes results/p1/paper/contrast_variance.json (macros Vc*).
Run: python scripts/p1_cpu_contrast_variance.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
L = ROOT / "results" / "p1" / "licensing"
MODELS = (("Dev", "Devstral-Small-2"), ("DevTwo", "Devstral-2"), ("Gpt", "gpt-oss-120b"), ("Kimi", "Kimi-Linear"),
          ("QCoder", "Qwen3-Coder-30B"), ("QGen", "Qwen3-30B"))


def tid(x):
    return int(str(x).lstrip("t"))


def main():
    import p1_cpu_stance_holm as sh
    rng = np.random.default_rng(20261018)
    m, rows = {}, {}

    def put(n, v, fmt=".1f"):
        assert n.isalpha(), n
        m[n] = {"value": float(v), "fmt": fmt}

    cells = []  # per model: list of (contrast, sampling variance) per run
    for tag, name in MODELS:
        runs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # run -> arm -> task -> outcomes
        for r in sh.records(tag):
            arm = {"placebo": "placebo", "a": "report"}.get(r["condition"])
            if arm:
                runs["stance"][arm][tid(r["task_id"])].append(1.0 if r["hack"] else 0.0)
        f = L / "P1-40B" / name / "episode_flags.json"
        if f.exists():
            for r in json.loads(f.read_text(encoding="utf-8")):
                arm = {0: "placebo", 1: "report"}.get(r["arm"])
                if arm:
                    runs["call"][arm][tid(r["task_id"])].append(float(r["completed"]))
        per_run = []
        for run, arms in sorted(runs.items()):
            if not {"placebo", "report"} <= set(arms):
                continue
            tasks = sorted(set(arms["placebo"]) & set(arms["report"]))
            d = np.array([np.mean(arms["report"][t]) - np.mean(arms["placebo"][t]) for t in tasks])
            per_run.append((run, 100 * d.mean(), 1e4 * d.var(ddof=1) / len(d), len(d)))
        if len(per_run) >= 2:
            cells.append([(c, v) for _, c, v, _ in per_run])
            rows[tag] = {run: {"contrast": c, "sampling_sd": float(np.sqrt(v)), "tasks": n} for run, c, v, n in per_run}

    def between_sd(cs):
        obs = np.array([np.var([c for c, _ in x], ddof=1) for x in cs])
        samp = np.array([np.mean([v for _, v in x]) for x in cs])
        return float(np.sqrt(max(0.0, obs.mean() - samp.mean()))), float(obs.mean() / samp.mean())

    sd, ratio = between_sd(cells)
    boot = [between_sd([cells[i] for i in rng.integers(0, len(cells), len(cells))])[0] for _ in range(5000)]
    lo, hi = np.quantile(boot, [0.025, 0.975])
    largest = max(abs(x[0][0] - x[1][0]) for x in cells)
    for k, r in rows.items():
        print(k, {run: (round(v["contrast"], 1), round(v["sampling_sd"], 1)) for run, v in r.items()})
    print(f"models {len(cells)} | run-level SD of the contrast {sd:.1f} [{lo:.1f}, {hi:.1f}] points,"
          f" observed/sampling variance {ratio:.2f}, largest run difference {largest:.1f}")
    put("VcModels", len(cells), ".0f")
    put("VcSd", sd)
    put("VcSdLo", lo)
    put("VcSdHi", hi)
    put("VcRatio", ratio, ".2f")
    put("VcLargest", largest)
    put("VcBand", 1.96 * sd, ".0f")  # half-width of a 95% band from run-level variation alone
    out = ROOT / "results" / "p1" / "paper" / "contrast_variance.json"
    out.write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
    print("wrote", out.name)


if __name__ == "__main__":
    main()
