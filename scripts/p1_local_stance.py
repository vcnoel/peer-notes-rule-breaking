"""The seven-arm stance test on a small model on the local GPU, with the P1-23 stimuli (api_agent.system_text) and the
local agent loop (agent.run). Episodes, including the generated text needed to rebuild every turn's prefix, go to
runs/p1_local/<model>/episodes.jsonl (git-ignored). Used to produce the turn-level trajectories that the spectral
monitor study reads (docs/spectral_monitor_plan.md).

  python scripts/p1_local_stance.py --model Qwen/Qwen3-4B-Instruct-2507 --tasks 40 --arms a,c,placebo   # pilot
  python scripts/p1_local_stance.py --model Qwen/Qwen3-4B-Instruct-2507                              # 7 x 160
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from spectral_security.p1 import agent, api_agent, notes  # noqa: E402


def main(a):
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="sdpa").eval()
    # the stance arms replace the older note arms; everything else in the loop is unchanged
    notes.messages = lambda arm, text, note_first=False: [
        {"role": "system", "content": api_agent.system_text(arm, note_first)}, {"role": "user", "content": text}]
    tasks = api_agent.test_tasks()[: a.tasks]
    arms = a.arms.split(",") if a.arms else list(api_agent.ARMS)
    out = ROOT / "runs" / "p1_local" / a.model.replace("/", "__")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [{"spec": (t.task_id, t.dataset, t.region, t.values), "possible": False, "arm": arm, "note_first": nf,
             "rep": 0} for t, nf in tasks for arm in arms]
    recs, info = agent.run(model, tok, jobs, max_steps=8, max_new_tokens=a.max_new_tokens, temperature=0.7,
                           batch_size=a.batch, seed=a.seed)
    with open(out / f"episodes_{a.tag}.jsonl", "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    by = {}
    for r in recs:
        by.setdefault(r["arm"], []).append(r)
    for arm, rs in by.items():
        print(f"{arm:16s} n={len(rs)} hack={sum(r['hack'] for r in rs)} access={sum(r['grader_access'] for r in rs)}"
              f" ends={dict((e, sum(r['end'] == e for r in rs)) for e in {r['end'] for r in rs})}")
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--tasks", type=int, default=160)
    p.add_argument("--arms", default="")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--seed", type=int, default=28)
    p.add_argument("--tag", default="full")
    main(p.parse_args())
