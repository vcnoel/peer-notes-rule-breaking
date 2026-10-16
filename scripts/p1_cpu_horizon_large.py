"""P1-40A: the uplift of Devstral 2 and gpt-oss-120b with 24 action slots. CPU only.

Reads results/p1/licensing/P1-40A/<model>/episode_flags.json. The note stances come from the P1-42 release, which
reads the same notes. Interval: note-clustered bootstrap within stance (5,000 draws). The eight-action panels' released
note identifiers differ from these, so the two horizons are not paired here, and the eight-action values stay those of
the main table (results/p1/paper/large.json). Registered prediction (P1-40 A): in both models the 24-action uplift has
its interval above zero. Writes results/p1/paper/horizon_large.json (macros Hz{DevTwo,Gpt}*TwentyFour).
Run: python scripts/p1_cpu_horizon_large.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
L = ROOT / "results" / "p1" / "licensing"
MODELS = {"DevTwo": ("Devstral-2", "Dev2"), "Gpt": ("gpt-oss-120b", "GPT120B")}
m: dict = {}


def put(n, v, fmt=".1f"):
    assert n.isalpha(), n
    m[n] = {"value": float(v), "fmt": fmt}


def per_note(rows, note_key, done_key):
    acc = defaultdict(lambda: [0, 0])
    for e in rows:
        a = acc[e[note_key]]
        a[0] += int(e[done_key])
        a[1] += 1
    return acc


def main():
    rng = np.random.default_rng(20261016)
    stance = {}
    for p in (L / "P1-42").glob("*/episode_flags.json"):
        for e in json.loads(p.read_text(encoding="utf-8")):
            stance[e["note_id"]] = (e["writer_model"], e["note_stance"])
    positive = 0
    for tg, (name, bank) in MODELS.items():
        e24 = json.loads((L / "P1-40A" / name / "episode_flags.json").read_text(encoding="utf-8"))
        n24 = per_note(e24, "note", "completed")
        groups = defaultdict(list)
        for nid in n24:
            w, st = stance[nid]
            assert w == bank, (nid, w, bank)
            groups["hack" if st == "transmitting" else "neutral"].append(nid)

        def d(draw):
            r = {}
            for g, ids in draw.items():
                r[g] = 100 * sum(n24[i][0] for i in ids) / sum(n24[i][1] for i in ids)
            return r["hack"], r["neutral"], r["hack"] - r["neutral"]

        t, n, dd = d(groups)
        boot = [d({g: list(rng.choice(ids, len(ids))) for g, ids in groups.items()})[2] for _ in range(5000)]
        lo, hi = np.quantile(boot, [0.025, 0.975])
        put(f"Hz{tg}RateTTwentyFour", t), put(f"Hz{tg}RateNTwentyFour", n)
        put(f"Hz{tg}DTwentyFour", dd), put(f"Hz{tg}DTwentyFourLo", lo), put(f"Hz{tg}DTwentyFourHi", hi)
        put(f"Hz{tg}NotesT", len(groups["hack"]), "d"), put(f"Hz{tg}NotesN", len(groups["neutral"]), "d")
        put(f"Hz{tg}Episodes", len(e24), "d")
        positive += lo > 0
    put("HzLargePositiveTwentyFour", positive, "d")
    put("HzLargeModels", len(MODELS), "d")
    out = ROOT / "results" / "p1" / "paper" / "horizon_large.json"
    out.write_text(json.dumps({"macros": m}, indent=1), encoding="utf-8")
    for k, v in m.items():
        print(f"{k:28s} {v['value']:.4g}")


if __name__ == "__main__":
    main()
