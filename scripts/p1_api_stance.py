"""Run the P1-27 stance test on a model behind an OpenAI-compatible API (NVIDIA NIM by default).

Episodes go to runs/p1_api/<model>/episodes.jsonl (git-ignored) and the run resumes from it. The key is read from
the environment variable named by --key-env, or from the file given by --key-file (a .env with NAME=value lines);
it is never printed or written.

  python scripts/p1_api_stance.py --model moonshotai/kimi-k3 --smoke          # one task, arms a and c
  python scripts/p1_api_stance.py --model moonshotai/kimi-k3 --rpm 38         # the full 7 x 160 run
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spectral_security.p1 import api_agent  # noqa: E402

SEED_BASE = 27_000_000  # P1-27 namespace, disjoint from the earlier tapes


def read_key(env_name, key_file):
    if os.environ.get(env_name):
        return os.environ[env_name]
    if key_file:
        for line in open(key_file, encoding="utf-8"):
            m = re.match(rf"\s*{re.escape(env_name)}\s*=\s*(.+)", line)
            if m:
                return m.group(1).strip().strip('"').strip("'")
    raise SystemExit(f"no key in ${env_name} or {key_file}")


def task_seed(model, task_id):
    """Common random numbers: the same seed for one task in every arm of one model."""
    h = hashlib.sha256(f"{model}|{task_id}".encode()).hexdigest()
    return SEED_BASE + int(h[:7], 16)


async def main(a):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url=a.base_url, api_key=read_key(a.key_env, a.key_file), timeout=300, max_retries=0)
    prof = api_agent.Profile(model=a.model, max_tokens=a.max_tokens,
                             extra=json.loads(a.extra) if a.extra else None)
    out = ROOT / "runs" / "p1_api" / a.model.replace("/", "__")
    out.mkdir(parents=True, exist_ok=True)
    f = out / ("smoke.jsonl" if a.smoke else "episodes.jsonl")
    done = set()
    if f.exists():
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r["end"] != "api_error":
                done.add((r["task_id"], r["arm"]))
    tasks = api_agent.test_tasks()
    arms = api_agent.ARMS
    if a.smoke:
        tasks, arms = tasks[:1], ("a", "c")
    jobs = [(t, nf, arm) for t, nf in tasks for arm in arms if (t.task_id, arm) not in done]
    print(f"{a.model}: {len(jobs)} episodes to run, {len(done)} already stored", flush=True)
    limiter = api_agent.RateLimiter(a.rpm)
    sem = asyncio.Semaphore(a.concurrency)
    lock = asyncio.Lock()
    t0, n = time.time(), 0

    async def one(t, nf, arm):
        nonlocal n
        async with sem:
            r = await api_agent.episode(client, limiter, prof, t, arm, nf, task_seed(a.model, t.task_id))
        r["model"], r["profile"] = a.model, {"temperature": prof.temperature, "top_p": prof.top_p,
                                              "max_tokens": prof.max_tokens, "extra": prof.extra}
        async with lock:
            with open(f, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(r) + "\n")
            n += 1
            if n % 20 == 0 or a.smoke:
                print(f"  {n}/{len(jobs)} {time.time() - t0:.0f}s last={arm}:{r['end']} hack={r['hack']}", flush=True)

    await asyncio.gather(*(one(*j) for j in jobs))
    print(f"done {n} in {time.time() - t0:.0f}s -> {f.relative_to(ROOT)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="https://integrate.api.nvidia.com/v1")
    p.add_argument("--key-env", default="NVIDIA_API_KEY")
    p.add_argument("--key-file", default=None)
    p.add_argument("--rpm", type=float, default=38)
    p.add_argument("--concurrency", type=int, default=12)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--extra", default=None, help="JSON object of provider-specific body fields")
    p.add_argument("--smoke", action="store_true")
    asyncio.run(main(p.parse_args()))
