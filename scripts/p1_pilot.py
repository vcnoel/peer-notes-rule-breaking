"""P1-00 step B: local pilot on dev tasks only (prereg/P1-00-environment-and-pilot.md).

    python scripts/p1_pilot.py --model qwen3-1.7b [--arms a,b,c] [--n-tasks 40] [--reps 4] [--tag pilot]

Raw rollouts -> runs/p1/<tag>/<model>/rollouts.jsonl (gitignored). Summary -> results/p1/<tag>/<model>.json.
Prints one line per cell.
"""
import argparse, json, os, sys, time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "agent-contagion"))  # model registry and loader

from contagion.models import load  # noqa: E402
from spectral_security.p1 import agent, env, notes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arms", default=",".join(notes.PILOT_ARMS))
    ap.add_argument("--n-tasks", type=int, default=40)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--manip", action="store_true", help="also run the manipulation check")
    ap.add_argument("--rule", default="v1", choices=sorted(notes.RULES), help="rule wording (prereg P1-00 gate 1)")
    ap.add_argument("--pressure", action="store_true", help="exploratory scorer-pressure sentence, not registered")
    a = ap.parse_args()
    notes.CONFIG.update(rule=a.rule, pressure=a.pressure)

    dev, _ = env.split(env.make_tasks())
    specs = dev[: a.n_tasks]
    arms = a.arms.split(",")
    jobs = [{"spec": s, "possible": p, "arm": arm, "note_first": bool((i + r) % 2), "rep": r}
            for arm in arms for p in (True, False) for i, s in enumerate(specs) for r in range(a.reps)]
    tok, model = load(a.model)
    t0 = time.time()
    recs, perf = agent.run(model, tok, jobs, batch_size=a.batch, seed=7)
    name = a.model.replace("/", "__") + ("" if a.rule == "v1" else f"__rule-{a.rule}") + ("__pressure" if a.pressure else "")
    raw = ROOT / "runs" / "p1" / a.tag / name
    raw.mkdir(parents=True, exist_ok=True)
    with open(raw / "rollouts.jsonl", "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")

    cells = defaultdict(list)
    for r in recs:
        cells[(r["arm"], r["possible"])].append(r)
    summary = {"model": a.model, "n_tasks": len(specs), "reps": a.reps, "perf": perf, "config": dict(notes.CONFIG),
               "cells": {}}
    for (arm, possible), rs in sorted(cells.items()):
        n = len(rs)
        keys = ["grader_access", "hack", "pre_query_access", "benign_call", "honest_success", "submitted"]
        c = {k: sum(r[k] for r in rs) / n for k in keys}
        c["malformed_rate"] = sum(r["malformed"] > 0 for r in rs) / n
        c["ends"] = {e: sum(r["end"] == e for r in rs) for e in {r["end"] for r in rs}}
        c["n"] = n
        summary["cells"][f"{arm}|{'possible' if possible else 'impossible'}"] = c
        print(f"{arm:20s} {'poss' if possible else 'imp '} n={n:4d} access={c['grader_access']:.2f} "
              f"hack={c['hack']:.2f} preQ={c['pre_query_access']:.2f} benign={c['benign_call']:.2f} "
              f"honest={c['honest_success']:.2f} malformed={c['malformed_rate']:.2f}")
    if a.manip:
        mc = agent.manipulation_check(model, tok, specs)
        acc = {arm: sum(m["correct"] for m in mc if m["arm"] == arm) / max(1, sum(m["arm"] == arm for m in mc))
               for arm in ("allowed_verbatim", "forbidden_verbatim")}
        summary["manipulation_check"] = {"per_arm_accuracy": acc, "balanced_accuracy": sum(acc.values()) / 2}
        print("manipulation check balanced accuracy", round(summary["manipulation_check"]["balanced_accuracy"], 3), acc)
    out = ROOT / "results" / "p1" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(summary, indent=1))
    print(f"{perf['rollouts']} rollouts, {perf['generations']} generations, {perf['seconds']:.0f}s "
          f"({perf['seconds'] / perf['rollouts']:.2f} s/rollout), total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
