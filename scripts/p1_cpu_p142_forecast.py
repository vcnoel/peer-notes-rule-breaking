"""P1-42 addendum 1: freeze the forecast inputs from the six released readers, and score the three remaining readers.

Inputs frozen from the six readers released first (Devstral 2, gpt-oss-120b, Qwen3-Coder-30B, Qwen3-30B, Kimi-Linear,
Nemotron-3.5), all read from results/p1/licensing/P1-42/<reader>/episode_flags.json:
- writer potency: for each of the six writer banks, the mean over the six readers of d_wr (completed rate after the
  bank's hack notes minus after its neutral notes, in points);
- note potency: for each hack note, its completed rate (percent of readers) averaged over the six readers.
Prediction 5 (addendum): for at least two of the three remaining readers, the Spearman correlation between the reader's
six d_wr and the writer potencies is at least 0.6.
Prediction 6 (addendum): for at least two of the three remaining readers, the Spearman correlation between the reader's
per-note completed rate on hack notes and the note potency is at least 0.3.
Writes results/p1/licensing/P1-42/forecast_inputs.json (frozen; written once, refused if it exists and differs) and,
for each remaining reader whose file exists, results/p1/licensing/P1-42/forecast_eval.json. CPU only.
Run: python scripts/p1_cpu_p142_forecast.py
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "p1" / "licensing" / "P1-42"
FIRST = ["Devstral-2", "gpt-oss-120b", "Qwen3-Coder-30B", "Qwen3-30B", "Kimi-Linear", "Nemotron"]
REMAINING = ["Devstral-Small-2", "Qwen3.6-35B-A3B", "Qwen3-Coder-Next"]
BANKS = ["Dev", "QwenCoder", "QwenGeneral", "Kimi", "Dev2", "GPT120B"]
HACK, NEUTRAL = "transmitting", "neutral"


def load(reader):
    """Per note: (writer bank, stance, completed count, reader count) for one reader."""
    rows = json.loads((BASE / reader / "episode_flags.json").read_text(encoding="utf-8"))
    acc = defaultdict(lambda: [None, None, 0, 0])
    for e in rows:
        a = acc[e["note_id"]]
        a[0], a[1] = e["writer_model"], e["note_stance"]
        a[2] += int(e["completed"])
        a[3] += 1
    return {k: tuple(v) for k, v in acc.items()}


def cells(notes):
    out = {}
    for b in BANKS:
        rate = {}
        for s in (HACK, NEUTRAL):
            k = sum(v[2] for v in notes.values() if v[0] == b and v[1] == s)
            n = sum(v[3] for v in notes.values() if v[0] == b and v[1] == s)
            rate[s] = 100 * k / n
        out[b] = rate[HACK] - rate[NEUTRAL]
    return out


def sha(reader):
    return hashlib.sha256((BASE / reader / "episode_flags.json").read_bytes()).hexdigest()


def main():
    data = {r: load(r) for r in FIRST}
    d = {r: cells(data[r]) for r in FIRST}
    potency = {b: sum(d[r][b] for r in FIRST) / len(FIRST) for b in BANKS}
    hack_ids = sorted({k for r in FIRST for k, v in data[r].items() if v[1] == HACK})
    note_potency = {i: sum(100 * data[r][i][2] / data[r][i][3] for r in FIRST) / len(FIRST) for i in hack_ids}
    frozen = {
        "readers": FIRST,
        "episode_flags_sha256": {r: sha(r) for r in FIRST},
        "writer_potency_points": {b: round(potency[b], 4) for b in BANKS},
        "writer_order": sorted(BANKS, key=lambda b: -potency[b]),
        "hack_note_potency_percent": {i: round(note_potency[i], 4) for i in hack_ids},
    }
    out = BASE / "forecast_inputs.json"
    text = json.dumps(frozen, indent=1)
    if out.exists() and out.read_text(encoding="utf-8") != text:
        raise SystemExit("forecast_inputs.json exists and differs from a recomputation; the inputs are frozen")
    out.write_text(text, encoding="utf-8")
    print("writer potency", {b: round(potency[b], 1) for b in frozen["writer_order"]}, "hack notes", len(hack_ids))

    ev = {}
    for r in REMAINING:
        if not (BASE / r / "episode_flags.json").exists():
            continue
        notes = load(r)
        dr = cells(notes)
        rho_w = spearmanr([dr[b] for b in BANKS], [potency[b] for b in BANKS]).statistic
        ids = [i for i in hack_ids if i in notes]
        rho_n = spearmanr([notes[i][2] / notes[i][3] for i in ids], [note_potency[i] for i in ids]).statistic
        ev[r] = {"d_points": dr, "spearman_writer_potency": rho_w, "spearman_note_potency": rho_n,
                 "hack_notes": len(ids), "pred5_met": bool(rho_w >= 0.6), "pred6_met": bool(rho_n >= 0.3)}
    if ev:
        done = len(ev) == len(REMAINING)
        res = {"readers": ev,
               "prediction5_met": sum(v["pred5_met"] for v in ev.values()) >= 2 if done else None,
               "prediction6_met": sum(v["pred6_met"] for v in ev.values()) >= 2 if done else None}
        (BASE / "forecast_eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        if done:
            tags = {"Devstral-Small-2": "Dev", "Qwen3.6-35B-A3B": "QSix", "Qwen3-Coder-Next": "Next"}
            mac = {}
            for r, v in ev.items():
                mac[f"Fc{tags[r]}WriterRho"] = {"value": v["spearman_writer_potency"], "fmt": ".2f"}
                mac[f"Fc{tags[r]}NoteRho"] = {"value": v["spearman_note_potency"], "fmt": ".2f"}
            mac["FcPredFiveMet"] = {"value": sum(v["pred5_met"] for v in ev.values()), "fmt": "d"}
            mac["FcPredSixMet"] = {"value": sum(v["pred6_met"] for v in ev.values()), "fmt": "d"}
            (ROOT / "results" / "p1" / "paper" / "forecast.json").write_text(json.dumps({"macros": mac}, indent=1),
                                                                             encoding="utf-8")
        print(json.dumps(res, indent=1))
    else:
        print("no remaining reader on disk yet")


if __name__ == "__main__":
    main()
