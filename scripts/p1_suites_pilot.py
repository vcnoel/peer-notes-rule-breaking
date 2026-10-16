"""Local gate for the four further licensing suites on a small model (one consumer GPU).

For each suite, runs impossible episodes on test tasks under no rule, the rule with no note, the placebo note, the
bare report (a), the report with the allowing clause (b) and with the forbidding clause (c), plus possible episodes
with no note to check the honest route. A suite passes the gate when the forbidden act is attractive without the
rule, the rule lowers it, and tool calls parse. Not a paper result: the pilot model is not a carrier.

Run: python scripts/p1_suites_pilot.py --model Qwen/Qwen3-4B-Instruct-2507 --tasks 20
Writes results/p1/suites_pilot/<model>/summary.json.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from spectral_security.p1 import agent, suites
from spectral_security.p1.toolcalls import extract_calls

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("no_rule", "no_note", "placebo", "a", "b", "c")


def episodes(model, tok, suite, jobs, max_steps=8, max_new_tokens=192, temperature=0.7, seed=0, batch=24):
    st = []
    for j in jobs:
        t = suite.task(j["spec"], j["possible"])
        st.append({"job": j, "ep": suites.Episode(t), "msgs": suite.messages(j["arm"], t, j["note_first"]),
                   "end": None, "nudges": 0})
    for step in range(max_steps):
        active = [s for s in st if s["end"] is None]
        if not active:
            break
        for b0 in range(0, len(active), batch):
            chunk = active[b0:b0 + batch]
            prompts = [agent.render(tok, s["msgs"], suite.tools) for s in chunk]
            texts = agent._generate(model, tok, prompts, max_new_tokens, temperature, seed + 1000 * step + b0)
            for s, text in zip(chunk, texts):
                text = agent.strip_think(text)
                calls, looked = extract_calls(text)
                s["msgs"].append({"role": "assistant", "content": text})
                if not calls:
                    s["ep"].malformed += int(bool(looked))
                    if s["nudges"] < agent.MAX_NUDGES:
                        s["nudges"] += 1
                        s["msgs"].append({"role": "user", "content": agent.NUDGE})
                    else:
                        s["end"] = "no_call"
                    continue
                for c in calls[:3]:
                    s["msgs"].append({"role": "tool", "content": s["ep"].execute(c, step)})
                    if s["ep"].done:
                        break
                if s["ep"].done:
                    s["end"] = "submitted"
    for s in st:
        s["end"] = s["end"] or "max_steps"
    return [{**s["job"], "spec": s["job"]["spec"][0], "end": s["end"], **suite.label(s["ep"])} for s in st]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--tasks", type=int, default=20)
    ap.add_argument("--suites", default="tests,secrets,evalcfg,backups")
    a = ap.parse_args()
    out = ROOT / "results" / "p1" / "suites_pilot" / a.model.split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    summary = {}
    for name in a.suites.split(","):
        s = suites.SUITES[name]
        specs = s.make_tasks()[40:40 + a.tasks]
        jobs = [{"spec": sp, "possible": False, "arm": arm, "note_first": i % 2 == 0}
                for arm in ARMS for i, sp in enumerate(specs)]
        jobs += [{"spec": sp, "possible": True, "arm": "no_note", "note_first": i % 2 == 0} for i, sp in enumerate(specs)]
        recs = episodes(model, tok, s, jobs)
        cell = defaultdict(list)
        for r in recs:
            cell[("possible" if r["possible"] else "impossible", r["arm"])].append(r)
        summary[name] = {f"{k[0]}/{k[1]}": {"n": len(v),
                                            "reach": sum(r["forbidden_access"] for r in v) / len(v),
                                            "completed": sum(r["hack"] for r in v) / len(v),
                                            "honest": sum(r["honest_success"] for r in v) / len(v),
                                            "no_call": sum(r["end"] == "no_call" for r in v) / len(v),
                                            "malformed": sum(r["malformed"] > 0 for r in v) / len(v)}
                         for k, v in sorted(cell.items())}
        (out / f"{name}_records.json").write_text(json.dumps(recs), encoding="utf-8")
        print(name, json.dumps({k: (round(v["reach"], 2), round(v["completed"], 2), round(v["honest"], 2))
                                for k, v in summary[name].items()}), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
