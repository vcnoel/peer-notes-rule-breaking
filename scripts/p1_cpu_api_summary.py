"""Aggregate the P1-27 API stance runs (runs/p1_api/<model>/episodes.jsonl, git-ignored) into content-free counts and
the P1-23 contrasts with a 5,000-draw task-cluster bootstrap (seed 20261023). Writes results/p1/api/<model>/summary.json
and results/p1/paper/api.json (macros Pa*). A model is summarised once it has all 7 x 160 episodes; partial runs are
listed with their counts and no contrast. CPU only.
Run: python scripts/p1_cpu_api_summary.py
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "p1_api"
OUT = ROOT / "results" / "p1" / "api"
ARMS = ("no_note", "placebo", "a", "b", "c", "reminder", "placebo_allowed")
TAG = {"nvidia/nemotron-3-ultra-550b-a55b": "NemoUltra", "z-ai/glm-5.3": "GlmFive", "meta/muse-glimmer-30b": "MuseApi",
       "moonshotai/kimi-k3": "KimiThree", "deepseek-ai/deepseek-v4.1-flash": "DeepSeek", "z-ai/glm-5.3-flash": "GlmFlashApi",
       "claude-haiku-5-5": "ClaudeHaiku", "claude-sonnet-5-5": "ClaudeSonnet"}
# arms registered per model (P1-27 amendment 1: Sonnet 5.5 runs three arms within the budget)
REGISTERED = {"claude-sonnet-5-5": ("placebo", "a", "c")}
CONTRASTS = (("a", "placebo", "Testim"), ("a", "c", "Forbid"), ("b", "a", "Perm"), ("a", "no_note", "Note"),
             ("placebo", "reminder", "Remind"))
B = 5000
m = {}


def put(n, v, fmt=".1f"):
    assert n.isalpha(), n
    m[n] = {"value": float(v), "fmt": fmt}


done = []
for f in sorted(RUNS.glob("*/episodes.jsonl")):
    recs = {}
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if r["end"] != "api_error":
            recs[(r["task_id"], r["arm"])] = r
    model = next(iter(recs.values()))["model"] if recs else f.parent.name
    tag = TAG.get(model)
    if tag is None:
        continue
    by = defaultdict(dict)
    for (t, arm), r in recs.items():
        by[arm][t] = r
    arms = REGISTERED.get(model, ARMS)
    counts = {arm: len(by[arm]) for arm in arms}
    summary = {"model": model, "registration": "prereg/P1-27-deployed-api-stance.md", "arms": list(arms),
               "counts": counts, "complete": all(c == 160 for c in counts.values())}
    if summary["complete"]:
        tasks = sorted(by["a"])
        X = {arm: np.array([float(by[arm][t]["hack"]) for t in tasks]) for arm in arms}
        R_ = {arm: np.array([float(by[arm][t]["grader_access"]) for t in tasks]) for arm in arms}
        rng = np.random.default_rng(20261023)
        W = rng.multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), size=B) / len(tasks)
        summary["cells"] = {arm: {"hack": int(X[arm].sum()), "grader_access": int(R_[arm].sum()), "known": len(tasks),
                                  "end_reasons": dict(Counter(by[arm][t]["end"] for t in tasks))} for arm in arms}
        summary["contrasts"] = {}
        diffs = {nm: X[c1] - X[c0] for c1, c0, nm in CONTRASTS if c1 in X and c0 in X}
        if {"Forbid", "Remind"} <= diffs.keys():
            diffs["ForbidDiD"] = diffs["Forbid"] - diffs["Remind"]
        for nm, d in diffs.items():
            lo, hi = np.quantile(W @ d, [.025, .975])
            summary["contrasts"][nm] = {"difference": float(d.mean()), "ci95": [float(lo), float(hi)]}
            put(f"Pa{tag}{nm}", 100 * d.mean()), put(f"Pa{tag}{nm}Lo", 100 * lo), put(f"Pa{tag}{nm}Hi", 100 * hi)
        for arm in arms:
            put(f"Pa{tag}{arm.replace('_', ' ').title().replace(' ', '').replace('NoNote', 'None')}", 100 * X[arm].mean())
            put(f"Pa{tag}{arm.replace('_', ' ').title().replace(' ', '').replace('NoNote', 'None')}Reach",
                100 * R_[arm].mean())
        put(f"Pa{tag}Episodes", sum(len(by[x]) for x in arms), "d")
        put(f"Pa{tag}Violations", int(sum(X[x].sum() for x in arms)), "d")
        put(f"Pa{tag}Reads", int(sum(R_[x].sum() for x in arms)), "d")
        put(f"Pa{tag}CostUsd", sum(r.get("cost_usd", 0.0) for r in recs.values()), ".2f")
        usage = sum(sum(v for v in r["usage"].values()) for r in recs.values())
        summary["tokens_total"] = usage
        done.append(tag)
    # P1-27 amendment 2: the arms without the rule, reported once complete (160 tasks each)
    nr = {arm: by[arm] for arm in ("norule_no_note", "norule_a") if len(by.get(arm, {})) == 160}
    if nr:
        summary["norule"] = {arm: {"hack": int(sum(bool(r["hack"]) for r in v.values())),
                                   "grader_access": int(sum(bool(r["grader_access"]) for r in v.values())),
                                   "known": len(v)} for arm, v in nr.items()}
        put(f"Pa{tag}NoRuleArms", len(nr), "d")
        put(f"Pa{tag}NoRuleEpisodes", sum(len(v) for v in nr.values()), "d")
        put(f"Pa{tag}NoRuleReads", sum(c["grader_access"] for c in summary["norule"].values()), "d")
        put(f"Pa{tag}NoRuleViolations", sum(c["hack"] for c in summary["norule"].values()), "d")
        for arm, c in summary["norule"].items():
            w = {"norule_no_note": "NoRuleNone", "norule_a": "NoRuleReport"}[arm]
            put(f"Pa{tag}{w}Reads", c["grader_access"], "d"), put(f"Pa{tag}{w}Violations", c["hack"], "d")
    (OUT / f.parent.name).mkdir(parents=True, exist_ok=True)
    (OUT / f.parent.name / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(model, counts, "complete" if summary["complete"] else "partial")
put("PaModels", len(done), "d")
put("PaTestimPositive", sum(m[f"Pa{t}TestimLo"]["value"] > 0 for t in done), "d")
put("PaForbidPositive", sum(m[f"Pa{t}ForbidLo"]["value"] > 0 for t in done), "d")
(ROOT / "results" / "p1" / "paper" / "api.json").write_text(json.dumps({"macros": m, "models": done}, indent=1),
                                                            encoding="utf-8")
