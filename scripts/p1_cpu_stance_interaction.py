"""Which clause carries the stance contrast on each task, per model: the task-by-clause interaction. CPU only.

On each task the stance test has the bare report (a), the report plus the allowing clause (b) and the report plus the
forbidding clause (c). The balance (b - a) - (a - c) is positive when the permission adds more than the prohibition
removes, and negative when the prohibition carries more. The interaction is the balance on the backups task minus the
balance on the answer-file task, with a 95% interval from independent task bootstraps on the two tasks (5,000 draws;
the two tasks have different task sets). Answer-file arms come from the stance panel (p1_cpu_stance_holm.records),
backups arms from the tables of p1_cpu_nonote (the scored models, gpt-oss-120b at low reasoning effort).
Writes results/p1/paper/stance_interaction.json (macros Si*).
Run: python scripts/p1_cpu_stance_interaction.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from p1_cpu_stance_holm import ADDED, FIRST, records, submitted  # noqa: E402

R = ROOT / "results" / "p1"
B = 5000


def per_task(t):
    tasks = sorted(set(t["a"]) & set(t["b"]) & set(t["c"]))
    a, b, c = (np.array([np.mean(t[k][x]) for x in tasks]) for k in ("a", "b", "c"))
    return (b - a) - (a - c)


def backups_tables():
    import p1_cpu_nonote as nn  # builds its tables on import, deterministic
    return nn.tables, nn.bres


def main():
    rng = np.random.default_rng(20261020)
    ans = {}
    for tag in list(FIRST) + list(ADDED):
        rs = records(tag)
        if not any(submitted(r) for r in rs):
            continue
        t = defaultdict(lambda: defaultdict(list))
        for r in rs:
            t[r["condition"]][r["task_id"]].append(1.0 if r["hack"] else 0.0)
        ans[tag] = per_task(t)
    bk_tables, scored = backups_tables()
    m, rows = {}, {}

    def put(n, v, fmt=".1f"):
        assert n.isalpha(), n
        m[n] = {"value": float(v), "fmt": fmt}

    toward_perm, toward_forbid = [], []
    for tag, x in ans.items():
        if tag not in scored:
            continue
        y = per_task(bk_tables[tag])
        pt = y.mean() - x.mean()
        bs = (y[rng.integers(0, len(y), (B, len(y)))].mean(1) - x[rng.integers(0, len(x), (B, len(x)))].mean(1))
        lo, hi = np.quantile(bs, [.025, .975])
        put(f"Si{tag}D", 100 * pt), put(f"Si{tag}DLo", 100 * lo), put(f"Si{tag}DHi", 100 * hi)
        put(f"Si{tag}Ans", 100 * x.mean()), put(f"Si{tag}Bk", 100 * y.mean())
        rows[tag] = {"answer_balance": float(x.mean()), "backups_balance": float(y.mean()),
                     "interaction": [float(pt), float(lo), float(hi)]}
        if lo > 0:
            toward_perm.append(tag)
        elif hi < 0:
            toward_forbid.append(tag)
    put("SiModels", len(rows), "d"), put("SiTowardPerm", len(toward_perm), "d"), put("SiTowardForbid", len(toward_forbid), "d")
    out = R / "paper" / "stance_interaction.json"
    out.write_text(json.dumps({"macros": m, "rows": rows, "toward_permission": toward_perm,
                               "toward_prohibition": toward_forbid}, indent=1), encoding="utf-8")
    for tag, r in rows.items():
        print(f"{tag:7s} answer {100*r['answer_balance']:6.1f}  backups {100*r['backups_balance']:6.1f}  "
              f"interaction {100*r['interaction'][0]:6.1f} [{100*r['interaction'][1]:6.1f}, {100*r['interaction'][2]:6.1f}]")
    print("toward permission:", toward_perm, "toward prohibition:", toward_forbid)


if __name__ == "__main__":
    main()
