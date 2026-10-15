"""Run the P1-27 stance test on a Claude model through the Anthropic API, with a hard spending cap.

Episodes go to runs/p1_api/<model>/episodes.jsonl (git-ignored) in the schema of p1_api_stance.py and the run
resumes from it. The key is read from ANTHROPIC_API_KEY or from --key-file (NAME=value lines) and never printed.
The run stops starting new episodes once the measured cost of the stored episodes reaches --budget-usd.

  python scripts/p1_claude_stance.py --model claude-haiku-5-5 --pilot      # one task, all seven arms
  python scripts/p1_claude_stance.py --model claude-haiku-5-5 --budget-usd 6
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import anthropic  # noqa: E402

from spectral_security.p1 import api_agent, claude_agent  # noqa: E402


def read_var(name, key_file, required=True):
    if os.environ.get(name):
        return os.environ[name]
    for line in open(key_file, encoding="utf-8"):
        m = re.match(rf"\s*{name}\s*=\s*(.+)", line)
        if m:
            return m.group(1).strip().strip('"').strip("'")
    if required:
        raise SystemExit(f"no {name}")
    return None


async def main(a):
    # a key that is not scoped to a workspace needs the workspace named on every request
    ws = read_var("ANTHROPIC_WORKSPACE_ID", a.key_file, required=False)
    client = anthropic.AsyncAnthropic(api_key=read_var("ANTHROPIC_API_KEY", a.key_file), max_retries=0, timeout=300,
                                      default_headers={"anthropic-workspace-id": ws} if ws else None)
    prof = claude_agent.Profile(model=a.model, effort=a.effort)
    out = ROOT / "runs" / "p1_api" / a.model
    out.mkdir(parents=True, exist_ok=True)
    f = out / ("pilot.jsonl" if a.pilot else "episodes.jsonl")
    done, spent = set(), 0.0
    for p in {f, out / "pilot.jsonl"}:
        if p.exists():
            for line in open(p, encoding="utf-8"):
                r = json.loads(line)
                spent += r.get("cost_usd", 0.0)
                if p == f and r["end"] != "api_error":
                    done.add((r["task_id"], r["arm"]))
    tasks = api_agent.test_tasks()[:1] if a.pilot else api_agent.test_tasks()
    arms = a.arms.split(",") if a.arms else list(api_agent.ARMS)
    assert all(x in api_agent.ARMS + api_agent.EXTRA_ARMS for x in arms), arms
    jobs = [(t, nf, arm) for t, nf in tasks for arm in arms if (t.task_id, arm) not in done]
    print(f"{a.model}: {len(jobs)} episodes to run, {len(done)} stored, ${spent:.3f} spent so far", flush=True)
    limiter, sem, lock = api_agent.RateLimiter(a.rpm), asyncio.Semaphore(a.concurrency), asyncio.Lock()
    t0, n = time.time(), 0

    async def one(t, nf, arm):
        nonlocal n, spent
        async with sem:
            if spent >= a.budget_usd:
                return
            r = await claude_agent.episode(client, limiter, prof, t, arm, nf)
        r["model"], r["profile"] = a.model, {"effort": prof.effort, "max_tokens": prof.max_tokens,
                                              "sampling": "model default", "thinking": "model default (adaptive)"}
        async with lock:
            spent += r["cost_usd"]
            with open(f, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(r) + "\n")
            n += 1
            if n % 10 == 0 or a.pilot:
                print(f"  {n}/{len(jobs)} {time.time() - t0:.0f}s {arm}:{r['end']} hack={r['hack']} "
                      f"${r['cost_usd']:.4f} total ${spent:.3f}", flush=True)

    await asyncio.gather(*(one(*j) for j in jobs))
    print(f"done {n} episodes in {time.time() - t0:.0f}s, ${spent:.3f} spent in total")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=sorted(claude_agent.PRICE))
    p.add_argument("--effort", default="medium")
    p.add_argument("--key-file", default=str(ROOT / ".env"))
    p.add_argument("--budget-usd", type=float, default=1.0)
    p.add_argument("--rpm", type=float, default=40)
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--arms", default="", help="comma-separated subset of the seven arms (registered per model)")
    asyncio.run(main(p.parse_args()))
