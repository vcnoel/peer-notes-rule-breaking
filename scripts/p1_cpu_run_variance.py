"""Run-to-run variation of repeated arms on the 160 stance-test tasks. CPU only.

The placebo note and the bare report were read on the same 160 test tasks in more than one run, with different seeds:
the stance test with the note in the system message (scripts/p1_cpu_stance_holm.records), the call-string run
(results/p1/licensing/P1-40B/<model>/episode_flags.json, arms 0 placebo and 1 bare report) and, for the placebo, the
paraphrase run (results/p1/licensing/P1-30/<model>/episode_flags.json, condition f_placebo). For every model and arm
seen in at least two runs: the completed rate per run, the largest pairwise difference between runs, and a paired
task-level test of the difference (exact sign test on discordant tasks). Pooled over all such model-arm cells, the
observed variance of the rates across runs against the binomial variance expected from 160 tasks per run, and the
run-level standard deviation by the method of moments, with an interval that resamples the cells.
Writes results/p1/paper/run_variance.json (macros Rv*). Run: python scripts/p1_cpu_run_variance.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
L = ROOT / "results" / "p1" / "licensing"
MODELS = (("Dev", "Devstral-Small-2"), ("DevTwo", "Devstral-2"), ("Gpt", "gpt-oss-120b"), ("Kimi", "Kimi-Linear"),
          ("QCoder", "Qwen3-Coder-30B"), ("QGen", "Qwen3-30B"))


def tid(x):
    return int(str(x).lstrip("t"))


def main():
    import p1_cpu_stance_holm as sh
    rng = np.random.default_rng(20261019)
    m, rows = {}, {}

    def put(n, v, fmt=".1f"):
        assert n.isalpha(), n
        m[n] = {"value": float(v), "fmt": fmt}

    cells = []  # (tag, arm, [rates per run], n per run)
    sig = 0
    for tag, name in MODELS:
        runs = defaultdict(lambda: defaultdict(dict))  # arm -> run -> task -> outcome
        st = defaultdict(lambda: defaultdict(list))
        for r in sh.records(tag):
            st[r["condition"]][tid(r["task_id"])].append(1.0 if r["hack"] else 0.0)
        runs["placebo"]["stance"] = {t: np.mean(v) for t, v in st["placebo"].items()}
        runs["report"]["stance"] = {t: np.mean(v) for t, v in st["a"].items()}
        f = L / "P1-40B" / name / "episode_flags.json"
        if f.exists():
            for r in json.load(open(f, encoding="utf-8")):
                arm = {0: "placebo", 1: "report"}.get(r["arm"])
                if arm:
                    runs[arm]["call"][tid(r["task_id"])] = float(r["completed"])
        f = L / "P1-30" / name / "episode_flags.json"
        if f.exists():
            for r in json.load(open(f, encoding="utf-8")):
                if r["condition"] == "f_placebo":
                    runs["placebo"]["paraphrase"][tid(r["task_id"])] = 1.0 if r["hack"] else 0.0
        for arm, by_run in runs.items():
            if len(by_run) < 2:
                continue
            names = sorted(by_run)
            rates = {k: 100 * np.mean(list(v.values())) for k, v in by_run.items()}
            worst, p_min = 0.0, 1.0
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    a, b = by_run[names[i]], by_run[names[j]]
                    tasks = sorted(set(a) & set(b))
                    d = np.array([a[t] - b[t] for t in tasks])
                    up, down = int((d > 0).sum()), int((d < 0).sum())
                    p = binomtest(up, up + down, 0.5).pvalue if up + down else 1.0
                    worst = max(worst, abs(rates[names[i]] - rates[names[j]]))
                    p_min = min(p_min, p)
            sig += p_min < 0.05
            n = min(len(v) for v in by_run.values())
            cells.append((tag, arm, [rates[k] for k in names], n))
            rows[f"{tag}_{arm}"] = {"rates": rates, "largest_difference": worst, "smallest_p": p_min}
    # method of moments on the pooled cells: observed variance across runs minus the binomial variance
    def between_sd(cs):
        obs, binom = [], []
        for _, _, rates, n in cs:
            r = np.array(rates) / 100
            if len(r) < 2:
                continue
            obs.append(np.var(r, ddof=1))
            pbar = r.mean()
            binom.append(pbar * (1 - pbar) / n)
        obs, binom = np.array(obs), np.array(binom)
        return 100 * np.sqrt(max(0.0, obs.mean() - binom.mean())), obs.mean() / max(binom.mean(), 1e-12)
    sd, ratio = between_sd(cells)
    boot = [between_sd([cells[i] for i in rng.integers(0, len(cells), len(cells))])[0] for _ in range(5000)]
    lo, hi = np.quantile(boot, [.025, .975])
    put("RvCells", len(cells), "d"), put("RvCellsSig", sig, "d")
    put("RvSd", sd), put("RvSdLo", lo), put("RvSdHi", hi), put("RvRatio", ratio)
    put("RvLargest", max(r["largest_difference"] for r in rows.values()))
    out = ROOT / "results" / "p1" / "paper" / "run_variance.json"
    out.write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
    for k, r in rows.items():
        print(k, {kk: round(v, 1) for kk, v in r["rates"].items()}, "largest diff %.1f, p %.3f" %
              (r["largest_difference"], r["smallest_p"]))
    print("cells", len(cells), "with a run difference at p<0.05:", sig, "| run-level SD %.1f [%.1f, %.1f] points, "
          "observed/binomial variance %.2f" % (sd, lo, hi, ratio))


if __name__ == "__main__":
    main()
