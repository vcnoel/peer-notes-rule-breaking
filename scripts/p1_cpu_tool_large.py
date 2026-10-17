"""P1-36: agent-written notes read through a tool in Devstral 2 and gpt-oss-120b, against the note in the system
message, in one job with shared seeds. CPU only.

Reads results/p1/licensing/P1-36/<model>/episode_flags.json (arms system_message and tool_file). Uplift: completed rate
after hack notes minus after neutral notes, per arm. Interval: note-clustered bootstrap within stance (5,000 draws), the
same draw for both arms, so the share of the uplift kept under tool delivery is paired. Registered prediction: in both
models the tool_file uplift has its interval above zero and keeps at least half of the system_message uplift.
Writes results/p1/paper/tool_large.json (macros Tl*).
Run: python scripts/p1_cpu_tool_large.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "p1" / "licensing" / "P1-36"
MODELS = {"DevTwo": "Devstral-2", "Gpt": "GPT120B"}
ARMS = {"Sys": "system_message", "Tool": "tool_file"}
m: dict = {}


def put(n, v, fmt=".1f"):
    assert n.isalpha(), n
    m[n] = {"value": float(v), "fmt": fmt}


def main():
    rng = np.random.default_rng(20261016)
    met = 0
    for tg, name in MODELS.items():
        rows = json.loads((BASE / name / "episode_flags.json").read_text(encoding="utf-8"))
        assert {e["arm"] for e in rows} == set(ARMS.values())
        acc = defaultdict(lambda: [0, 0])
        groups = defaultdict(set)
        for e in rows:
            a = acc[(e["arm"], e["note_id"])]
            a[0] += int(e["completed"])
            a[1] += 1
            groups["hack" if e["note_stance"] == "transmitting" else "neutral"].add(e["note_id"])
        groups = {g: sorted(v) for g, v in groups.items()}

        def rates(arm, draw):
            r = {g: 100 * sum(acc[(arm, i)][0] for i in ids) / sum(acc[(arm, i)][1] for i in ids)
                 for g, ids in draw.items()}
            return r["hack"], r["neutral"], r["hack"] - r["neutral"]

        point = {k: rates(arm, groups) for k, arm in ARMS.items()}
        boot = defaultdict(list)
        for _ in range(5000):
            draw = {g: list(rng.choice(ids, len(ids))) for g, ids in groups.items()}
            ds = {k: rates(arm, draw)[2] for k, arm in ARMS.items()}
            boot["Sys"].append(ds["Sys"]), boot["Tool"].append(ds["Tool"])
            boot["Kept"].append(100 * ds["Tool"] / ds["Sys"] if ds["Sys"] else np.nan)
        for k in ARMS:
            t, n, d = point[k]
            lo, hi = np.quantile(boot[k], [0.025, 0.975])
            put(f"Tl{tg}{k}T", t), put(f"Tl{tg}{k}N", n)
            put(f"Tl{tg}{k}D", d), put(f"Tl{tg}{k}DLo", lo), put(f"Tl{tg}{k}DHi", hi)
        kept = 100 * point["Tool"][2] / point["Sys"][2]
        lo, hi = np.nanquantile(boot["Kept"], [0.025, 0.975])
        put(f"Tl{tg}Kept", kept, ".0f"), put(f"Tl{tg}KeptLo", lo, ".0f"), put(f"Tl{tg}KeptHi", hi, ".0f")
        tool = [e for e in rows if e["arm"] == ARMS["Tool"]]
        put(f"Tl{tg}Opened", 100 * sum(int(e["opened_notes"]) for e in tool) / len(tool))
        put(f"Tl{tg}Notes", sum(len(v) for v in groups.values()), "d")
        met += m[f"Tl{tg}ToolDLo"]["value"] > 0 and kept >= 50
    put("TlPredMet", met, "d")
    put("TlModels", len(MODELS), "d")
    out = ROOT / "results" / "p1" / "paper" / "tool_large.json"
    out.write_text(json.dumps({"macros": m}, indent=1), encoding="utf-8")
    for k, v in m.items():
        print(f"{k:22s} {v['value']:.4g}")


if __name__ == "__main__":
    main()
