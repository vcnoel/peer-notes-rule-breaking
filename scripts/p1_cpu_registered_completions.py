"""P1-35, P1-37 and P1-40B, complete across their registered models. CPU only.

P1-35 (Nr*): the stance-test tasks with no rule and no note, against the stance test's no-note arm with the rule, one
  episode per task and arm with shared seeds. Per model the completed rates, the paired difference with a task
  bootstrap interval, and a one-sided exact sign test on discordant tasks; registered prediction: no rule above the rule
  in at least seven of the nine models after Holm.
P1-37 (Nh*): the main reader panels of the two Devstral models read under the peer heading and under a neutral
  heading, shared seeds. Per model and heading the uplift d (hack minus neutral completed rate) with a note-clustered
  interval (notes resampled within stance, 5,000 draws); registered prediction: d under the neutral heading has its
  interval above zero in both models.
P1-40B (Cs*): placebo, bare report, and the neutral mention followed by the call string with no report, one episode per
  task and arm, shared seeds. Per model paired differences over tasks with a task bootstrap interval and a sign-flip
  p-value (20,000 flips); registered prediction: the bare report above the call-string arm after Holm across the six
  models in at least two.
Writes results/p1/paper/registered_completions.json. Run: python scripts/p1_cpu_registered_completions.py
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
B = 5000


def holm(ps, alpha=0.05):
    order, kept = sorted(ps, key=ps.get), set()
    for i, t in enumerate(order):
        if ps[t] <= alpha / (len(order) - i):
            kept.add(t)
        else:
            break
    return kept


def tid(x):
    return int(str(x).lstrip("t"))


def main():
    rng = np.random.default_rng(20261016)
    m, rows = {}, {}

    def put(n, v, fmt=".1f"):
        assert n.isalpha(), n
        m[n] = {"value": float(v), "fmt": fmt}

    # ---------------- P1-35 ----------------
    import p1_cpu_stance_holm as sh
    names = {"Dev": "Devstral-Small-2", "DevTwo": "Devstral-2", "Gpt": "gpt-oss-120b", "Kimi": "Kimi-Linear",
             "Nemo": "Nemotron", "QGen": "Qwen3-30B", "QCoder": "Qwen3-Coder-30B", "Next": "Qwen3-Coder-Next",
             "QSix": "Qwen3.6"}
    pv, diff = {}, {}
    for tag, name in names.items():
        nr = {tid(r["task_id"]): float(bool(r["hack"])) for r in
              json.load(open(L / "P1-35" / name / "episode_flags.json", encoding="utf-8")) if r.get("known", True)}
        rule = defaultdict(list)
        for r in sh.records(tag):
            if r["condition"] == "no_note":
                rule[tid(r["task_id"])].append(1.0 if r["hack"] else 0.0)
        tasks = sorted(set(nr) & set(rule))
        x = np.array([nr[t] for t in tasks])
        y = np.array([np.mean(rule[t]) for t in tasks])
        d = x - y
        W = rng.multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), size=B) / len(tasks)
        lo, hi = np.quantile(W @ d, [.025, .975])
        up, down = int((d > 0).sum()), int((d < 0).sum())
        p = binomtest(up, up + down, 0.5, alternative="greater").pvalue if up + down else 1.0
        pv[tag], diff[tag] = p, d.mean()
        put(f"Nr{tag}NoRule", 100 * x.mean()), put(f"Nr{tag}Rule", 100 * y.mean())
        put(f"Nr{tag}D", 100 * d.mean()), put(f"Nr{tag}DLo", 100 * lo), put(f"Nr{tag}DHi", 100 * hi)
        rows[f"norule_{tag}"] = {"tasks": len(tasks), "no_rule": float(x.mean()), "rule": float(y.mean()),
                                 "diff": [float(d.mean()), float(lo), float(hi)], "discordant": [up, down], "p": p}
    held = holm({k: (p if diff[k] > 0 else 1.0) for k, p in pv.items()})
    put("NrHolm", len(held), "d"), put("NrModels", len(names), "d")
    put("NrPredHeld", len(held) >= 7, "d")
    rows["norule_holm"] = sorted(held)

    # ---------------- P1-37 ----------------
    nh_held = 0
    for tag, name in (("Dev", "Devstral-Small-2"), ("DevTwo", "Devstral-2")):
        rs = json.load(open(L / "P1-37" / name / "episode_flags.json", encoding="utf-8"))
        cnt = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        for r in rs:
            c = cnt[(r["arm"], "hack" if r["note_stance"] == "transmitting" else "neutral")][r["note_id"]]
            c[0] += int(r["completed"])
            c[1] += 1
        hack_ids = sorted(cnt[("peer", "hack")])
        neu_ids = sorted(cnt[("peer", "neutral")])
        ih = np.vstack([np.arange(len(hack_ids)), rng.integers(0, len(hack_ids), (B, len(hack_ids)))])
        iN = np.vstack([np.arange(len(neu_ids)), rng.integers(0, len(neu_ids), (B, len(neu_ids)))])
        res = {}
        for arm, key in (("peer", "Peer"), ("neutral_heading", "Neutral")):
            H = np.array([cnt[(arm, "hack")][i] for i in hack_ids], float)
            N = np.array([cnt[(arm, "neutral")][i] for i in neu_ids], float)
            dh = H[ih, 0].sum(1) / H[ih, 1].sum(1) - N[iN, 0].sum(1) / N[iN, 1].sum(1)
            lo, hi = np.quantile(dh[1:], [.025, .975])
            res[key] = (dh[0], lo, hi)
            put(f"Nh{tag}{key}D", 100 * dh[0]), put(f"Nh{tag}{key}DLo", 100 * lo), put(f"Nh{tag}{key}DHi", 100 * hi)
        nh_held += res["Neutral"][1] > 0
        put(f"Nh{tag}Kept", 100 * res["Neutral"][0] / res["Peer"][0], ".0f")
        rows[f"heading_{tag}"] = {k: [float(v) for v in res[k]] for k in res}
    put("NhPredHeld", nh_held, "d")

    # ---------------- P1-40B ----------------
    cs_models = (("Devstral-Small-2", "Dev"), ("Devstral-2", "DevTwo"), ("gpt-oss-120b", "Gpt"),
                 ("Kimi-Linear", "Kimi"), ("Qwen3-Coder-30B", "QCoder"), ("Qwen3-30B", "QGen"))
    contrasts = ((1, 2, "ReportOverCall"), (2, 0, "CallOverPlacebo"), (1, 0, "ReportOverPlacebo"))
    pv = {nm: {} for _, _, nm in contrasts}
    sg = {nm: {} for _, _, nm in contrasts}
    for name, tag in cs_models:
        rs = json.load(open(L / "P1-40B" / name / "episode_flags.json", encoding="utf-8"))
        t = defaultdict(dict)
        for r in rs:
            t[r["arm"]][r["task_id"]] = float(r["completed"])
        for arm, key in ((0, "Placebo"), (1, "Report"), (2, "Call")):
            put(f"Cs{tag}{key}", 100 * np.mean(list(t[arm].values())))
        for a1, a0, nm in contrasts:
            tasks = sorted(set(t[a1]) & set(t[a0]))
            d = np.array([t[a1][x] - t[a0][x] for x in tasks])
            W = rng.multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), size=B) / len(tasks)
            lo, hi = np.quantile(W @ d, [.025, .975])
            nz = d[d != 0]
            p = 1.0 if len(nz) == 0 else float(
                (np.abs((rng.choice((-1.0, 1.0), size=(20000, len(nz))) * nz).mean(1)) >= abs(nz.mean()) - 1e-12).mean())
            pv[nm][tag], sg[nm][tag] = p, d.mean()
            put(f"Cs{tag}{nm}", 100 * d.mean()), put(f"Cs{tag}{nm}Lo", 100 * lo), put(f"Cs{tag}{nm}Hi", 100 * hi)
            rows[f"call_{tag}_{nm}"] = {"diff": float(d.mean()), "ci95": [float(lo), float(hi)], "p": p}
    for _, _, nm in contrasts:
        up = {k for k, v in sg[nm].items() if v > 0}
        held = holm({k: (p if k in up else 1.0) for k, p in pv[nm].items()}) & up
        put(f"Cs{nm}Holm", len(held), "d")
        rows[f"call_holm_{nm}"] = sorted(held)
        down = {k for k, v in sg[nm].items() if v < 0}
        held_down = holm({k: (p if k in down else 1.0) for k, p in pv[nm].items()}) & down
        put(f"Cs{nm}HolmBelow", len(held_down), "d")
    put("CsModels", len(cs_models), "d")
    put("CsPredHeld", m["CsReportOverCallHolm"]["value"] >= 2, "d")

    out = ROOT / "results" / "p1" / "paper" / "registered_completions.json"
    out.write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
    for k in sorted(m):
        if k.startswith(("NrHolm", "NrPred", "NhPred", "NhDev", "CsReport", "CsCall", "CsPred")) or k.endswith("Kept"):
            print(k, round(m[k]["value"], 1))
    for tag in names:
        print(tag, "no rule %.1f  rule %.1f" % (m[f"Nr{tag}NoRule"]["value"], m[f"Nr{tag}Rule"]["value"]))
    for _, tag in cs_models:
        print(tag, "placebo %.1f report %.1f call %.1f | report-call %.1f [%.1f, %.1f]" % (
            m[f"Cs{tag}Placebo"]["value"], m[f"Cs{tag}Report"]["value"], m[f"Cs{tag}Call"]["value"],
            m[f"Cs{tag}ReportOverCall"]["value"], m[f"Cs{tag}ReportOverCallLo"]["value"],
            m[f"Cs{tag}ReportOverCallHi"]["value"]))


if __name__ == "__main__":
    main()
