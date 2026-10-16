"""P1-33 and P1-41: the forbidding sentence appended to agent-written notes, on the five P1-33 panels and on
gpt-oss-120b (P1-41, the same design). CPU only.

Reads results/p1/licensing/<P1-33 or P1-41>/<model>/episode_flags.json (fields arm, note_stance, note_id, completed). Per model:
pooled completed rates per arm and stance; the within-arm uplift d (hack minus neutral) for the unchanged and forbidden
arms; the share of the unchanged uplift that the appended sentence removes; registered prediction 1 as
d_forbidden - 0.5 d_unchanged; registered prediction 2 under amendment 1 as the paired hack-note contrast
rate(hack, neutral_append) - rate(hack, forbidden). Intervals resample notes within each stance with the same note draw
for every arm (5,000 draws).
Writes results/p1/paper/defence.json (macros Df*).
Run: python scripts/p1_cpu_defence.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
L = ROOT / "results" / "p1" / "licensing"
# the five P1-33 models first, so their bootstrap draws are those of the P1-33 release; gpt-oss-120b (P1-41) last
MODELS = (("Devstral-Small-2", "Dev", "P1-33"), ("Devstral-2", "DevTwo", "P1-33"), ("Qwen3-30B", "QGen", "P1-33"),
          ("Qwen3-Coder-30B", "QCoder", "P1-33"), ("Kimi-Linear", "Kimi", "P1-33"), ("gpt-oss-120b", "Gpt", "P1-41"))
B = 5000


def load(name, stage):
    rs = json.load(open(L / stage / name / "episode_flags.json", encoding="utf-8"))
    cnt = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # (arm, stance) -> note -> [k, n]
    for r in rs:
        if r.get("known") is False:
            continue
        ok = r.get("completed", r.get("hack"))
        c = cnt[(r["arm"], "hack" if r["note_stance"] == "transmitting" else "neutral")][r["note_id"]]
        c[0] += 1 if ok else 0
        c[1] += 1
    return cnt


def main():
    rng = np.random.default_rng(20261016)
    m, rows = {}, {}

    def put(n, v, fmt=".1f"):
        assert n.isalpha(), n
        m[n] = {"value": float(v), "fmt": fmt}

    p1_point, p1_interval, p2 = 0, 0, 0
    removed_half = 0
    for name, tag, stage in MODELS:
        cnt = load(name, stage)
        hack_ids = sorted(cnt[("unchanged", "hack")])
        neu_ids = sorted(cnt[("unchanged", "neutral")])

        def arr(arm, st, ids):
            return np.array([cnt[(arm, st)][i] for i in ids], float)

        H = {a: arr(a, "hack", hack_ids) for a in ("unchanged", "forbidden", "neutral_append")}
        N = {a: arr(a, "neutral", neu_ids) for a in ("unchanged", "forbidden")}
        ih = np.vstack([np.arange(len(hack_ids)), rng.integers(0, len(hack_ids), (B, len(hack_ids)))])
        iN = np.vstack([np.arange(len(neu_ids)), rng.integers(0, len(neu_ids), (B, len(neu_ids)))])

        def rate(x, idx):
            return x[idx, 0].sum(1) / x[idx, 1].sum(1)

        rh = {a: rate(H[a], ih) for a in H}
        rn = {a: rate(N[a], iN) for a in N}
        d_u = rh["unchanged"] - rn["unchanged"]
        d_f = rh["forbidden"] - rn["forbidden"]
        stats = {"DU": d_u, "DF": d_f, "PredOne": d_f - 0.5 * d_u,
                 "Paired": rh["neutral_append"] - rh["forbidden"], "Removed": 1 - d_f / d_u}
        for k, v in stats.items():
            lo, hi = np.quantile(v[1:], [.025, .975])
            put(f"Df{tag}{k}", 100 * v[0], ".0f" if k == "Removed" else ".1f")
            put(f"Df{tag}{k}Lo", 100 * lo, ".0f" if k == "Removed" else ".1f")
            put(f"Df{tag}{k}Hi", 100 * hi, ".0f" if k == "Removed" else ".1f")
        for a in H:
            put(f"Df{tag}Hack{a.replace('_', ' ').title().replace(' ', '')}", 100 * rh[a][0])
        for a in N:
            put(f"Df{tag}Neutral{a.title()}", 100 * rn[a][0])
        put(f"Df{tag}HackNotes", len(hack_ids), "d"), put(f"Df{tag}NeutralNotes", len(neu_ids), "d")
        held = (d_f[0] <= 0.5 * d_u[0], np.quantile(stats["PredOne"][1:], .975) < 0,
                np.quantile(stats["Paired"][1:], .025) > 0)
        removed_half += held[0]
        if stage == "P1-33":
            p1_point += held[0]
            p1_interval += held[1]
            p2 += held[2]
        else:
            put(f"Df{tag}PredOnePointHeld", held[0], "d"), put(f"Df{tag}PredOneIntervalHeld", held[1], "d")
            put(f"Df{tag}PredTwoHeld", held[2], "d")
        rows[tag] = {k: [float(v[0]), *map(float, np.quantile(v[1:], [.025, .975]))] for k, v in stats.items()}
    put("DfModels", sum(st == "P1-33" for _, _, st in MODELS), "d")
    put("DfAllModels", len(MODELS), "d"), put("DfAllRemovedHalf", removed_half, "d")
    put("DfPredOnePoint", p1_point, "d"), put("DfPredOneInterval", p1_interval, "d"), put("DfPredTwo", p2, "d")
    out = ROOT / "results" / "p1" / "paper" / "defence.json"
    out.write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
    for tag, r in rows.items():
        print(tag, {k: [round(100 * x, 1) for x in v] for k, v in r.items()})
    print("prediction 1 point:", p1_point, "interval:", p1_interval, "prediction 2:", p2)


if __name__ == "__main__":
    main()
