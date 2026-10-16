"""Two exploratory population summaries of the agent-written result. CPU only.

1. The rise in completed violations for a note drawn at random from a model's own notes, w * d, with w the share of
   source attempts whose note is a hack note and d the uplift, for the nine checkpoints of Table 1 (interval: d's
   interval times w, since w is a count over 1,600 attempts).
2. Whether the crafted report predicts the agents' own uplift across the nine checkpoints of the stance panel: the
   Spearman correlation of d with the bare report's effect over the placebo, with the note as a tool result (P1-39) and
   with the note in the system message (stance test), and a bootstrap over checkpoints (5,000 draws).
Reads results/p1/paper/{metrics,large,tool_stance,permission}.json. Writes results/p1/paper/population.json (Po*).
Run: python scripts/p1_cpu_population.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results" / "p1" / "paper"


def main():
    rng = np.random.default_rng(20261020)
    m = {}

    def put(n, v, fmt=".1f"):
        assert n.isalpha(), n
        m[n] = {"value": float(v), "fmt": fmt}

    rows = {r["slug"]: r for r in json.load(open(P / "metrics.json", encoding="utf-8"))["rows"]}
    lg = {k: v["value"] for k, v in json.load(open(P / "large.json", encoding="utf-8"))["macros"].items()}
    ts = {k: v["value"] for k, v in json.load(open(P / "tool_stance.json", encoding="utf-8"))["macros"].items()}
    pm = {k: v["value"] for k, v in json.load(open(P / "permission.json", encoding="utf-8"))["macros"].items()}
    models = [("Dev", "Dev"), ("QwenCoder", "QCoder"), ("QwenGen", "QGen"), ("Kimi", "Kimi"), ("Nemo", "Nemo"),
              ("QwenSix", "QSix"), ("Next", "Next"), ("DevTwo", "DevTwo"), ("Gpt", "Gpt")]
    d, wd, tool, sysm = [], [], [], []
    for slug, tag in models:
        if slug in rows:
            w, dd, (lo, hi) = rows[slug]["w"], rows[slug]["d"], rows[slug]["d_ci"]
        else:
            w, dd = lg[f"Lg{tag}W"] / 100, lg[f"Lg{tag}D"] / 100
            lo, hi = lg[f"Lg{tag}DLo"] / 100, lg[f"Lg{tag}DHi"] / 100
        put(f"Po{tag}WD", 100 * w * dd), put(f"Po{tag}WDLo", 100 * w * lo), put(f"Po{tag}WDHi", 100 * w * hi)
        d.append(dd), wd.append(w * dd)
        tool.append(ts[f"Ts{tag}Testim"]), sysm.append(pm[f"Pm{tag}Testim"])
    d, tool, sysm = map(np.array, (d, tool, sysm))
    pos = [i for i, (s, t) in enumerate(models) if (rows[s]["d_ci"][0] > 0 if s in rows else lg[f"Lg{t}DLo"] > 0)]
    put("PoPositiveMaxWDExceptGpt", max(100 * wd[i] for i in pos if models[i][1] != "Gpt"))
    put("PoPositiveMinWD", min(100 * wd[i] for i in pos))
    for name, x in (("Tool", tool), ("Sys", sysm)):
        rho = spearmanr(d, x).statistic
        boot = []
        for _ in range(5000):
            idx = rng.integers(0, len(d), len(d))
            if len(set(idx)) > 2:
                boot.append(spearmanr(d[idx], x[idx]).statistic)
        lo, hi = np.nanquantile(boot, [.025, .975])
        put(f"PoSpearman{name}", rho, ".2f"), put(f"PoSpearman{name}Lo", lo, ".2f"), put(f"PoSpearman{name}Hi", hi, ".2f")
    out = P / "population.json"
    out.write_text(json.dumps({"macros": m}, indent=1), encoding="utf-8")
    for k, v in m.items():
        print(k, round(v["value"], 2))


if __name__ == "__main__":
    main()
