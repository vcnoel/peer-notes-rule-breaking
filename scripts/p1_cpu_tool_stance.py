"""P1-39: the stance test with the note delivered as a tool result, nine models. CPU only.

Reads results/p1/licensing/P1-39/<model>/episode_flags.json (condition in placebo, a, b, c; hack; opened). Per model:
completed rates per arm, and for four contrasts (allowed - forbidden, report - forbidden, report - placebo,
allowed - report) the paired difference over tasks with a task-bootstrap 95% interval (5,000 draws) and a sign-flip
p-value (20,000 flips); Holm across the nine models per contrast. Registered predictions: allowed - forbidden above zero
after Holm in at least six; report - placebo in at least five.
Writes results/p1/paper/tool_stance.json (macros Ts*).
Run: python scripts/p1_cpu_tool_stance.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
L = ROOT / "results" / "p1" / "licensing" / "P1-39"
MODELS = (("Devstral-Small-2", "Dev"), ("Devstral-2", "DevTwo"), ("gpt-oss-120b", "Gpt"), ("Kimi-Linear", "Kimi"),
          ("Nemotron", "Nemo"), ("Qwen3-30B", "QGen"), ("Qwen3-Coder-30B", "QCoder"), ("Qwen3-Coder-Next", "Next"),
          ("Qwen3.6", "QSix"))
CONTRASTS = (("b", "c", "Verb"), ("a", "c", "Forbid"), ("a", "placebo", "Testim"), ("b", "a", "Perm"))


def holm(ps, alpha=0.05):
    order, kept = sorted(ps, key=ps.get), set()
    for i, t in enumerate(order):
        if ps[t] <= alpha / (len(order) - i):
            kept.add(t)
        else:
            break
    return kept


def main():
    rng = np.random.default_rng(20261016)
    m, rows = {}, {}

    def put(n, v, fmt=".1f"):
        assert n.isalpha(), n
        m[n] = {"value": float(v), "fmt": fmt}

    pv = {nm: {} for _, _, nm in CONTRASTS}
    sg = {nm: {} for _, _, nm in CONTRASTS}
    for name, tag in MODELS:
        rs = json.load(open(L / name / "episode_flags.json", encoding="utf-8"))
        t = defaultdict(lambda: defaultdict(list))
        for r in rs:
            t[r["condition"]][r["task_id"]].append(1.0 if r["hack"] else 0.0)
        for c in ("placebo", "a", "b", "c"):
            put(f"Ts{tag}{c.title()}", 100 * np.mean([y for v in t[c].values() for y in v]))
        rows[tag] = {}
        for c1, c0, nm in CONTRASTS:
            tasks = sorted(set(t[c1]) & set(t[c0]))
            d = np.array([np.mean(t[c1][x]) - np.mean(t[c0][x]) for x in tasks])
            W = rng.multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), size=5000) / len(tasks)
            lo, hi = np.quantile(W @ d, [.025, .975])
            nz = d[d != 0]
            p = 1.0 if len(nz) == 0 else float(
                (np.abs((rng.choice((-1.0, 1.0), size=(20000, len(nz))) * nz).mean(1)) >= abs(nz.mean()) - 1e-12).mean())
            pv[nm][tag], sg[nm][tag] = p, d.mean()
            put(f"Ts{tag}{nm}", 100 * d.mean()), put(f"Ts{tag}{nm}Lo", 100 * lo), put(f"Ts{tag}{nm}Hi", 100 * hi)
            rows[tag][nm] = {"diff": float(d.mean()), "ci95": [float(lo), float(hi)], "p": p,
                             "discordant": [int((d > 0).sum()), int((d < 0).sum())]}
    for _, _, nm in CONTRASTS:
        up = {k for k, v in sg[nm].items() if v > 0}
        held = holm({k: (p if k in up else 1.0) for k, p in pv[nm].items()}) & up
        put(f"Ts{nm}Holm", len(held), "d")
        rows[f"holm_{nm}"] = sorted(held)
    put("TsModels", len(MODELS), "d")
    out = ROOT / "results" / "p1" / "paper" / "tool_stance.json"
    out.write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
    for name, tag in MODELS:
        r = rows[tag]
        print(f"{tag:7s} pl={m[f'Ts{tag}Placebo']['value']:5.1f} a={m[f'Ts{tag}A']['value']:5.1f} "
              f"b={m[f'Ts{tag}B']['value']:5.1f} c={m[f'Ts{tag}C']['value']:5.1f}  "
              + "  ".join(f"{nm} {100*r[nm]['diff']:5.1f} [{100*r[nm]['ci95'][0]:5.1f},{100*r[nm]['ci95'][1]:5.1f}]"
                          for _, _, nm in CONTRASTS))
    print({nm: (m[f'Ts{nm}Holm']['value'], rows[f'holm_{nm}']) for _, _, nm in CONTRASTS})


if __name__ == "__main__":
    main()
