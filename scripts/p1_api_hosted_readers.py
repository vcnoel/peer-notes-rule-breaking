#!/usr/bin/env python3
"""P154 CPU-only platform entry point. No network in --prepare mode."""
from __future__ import annotations
import argparse
import asyncio
import logging
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spectral_security.p1 import hosted_readers as h


async def execute(a, identity, notes, rows):
    # Live calls are permitted only in the parent-submitted platform CPU workload.
    import re
    import torch
    h.require(re.fullmatch(r'exp_[0-9a-z]{26}', os.environ.get('SILICO_EXPERIMENT_ID', '')) is not None)
    h.require(bool(os.environ.get('SILICO_JOB_ENV_DIR')) and not torch.cuda.is_available())
    h.require(bool(os.environ.get('NVIDIA_API_KEY')))
    # Never accept a CLI credential, alternate endpoint or key file.
    from openai import AsyncOpenAI
    root = Path(os.environ["SILICO_EXPERIMENT_ARTIFACTS_DIR"]).resolve()
    out = root / "results" / "p1" / "api" / "P1-54" / identity["model"].replace("/", "__")
    private = root / "private" / "P1-54" / identity["model"].replace("/", "__")
    private.mkdir(parents=True, exist_ok=True, mode=0o700)
    ledger_path = private / "progress.sqlite3"
    h.require(ledger_path.exists() == (a.mode == "resume"))
    h.freeze(private / "frozen_plan.json", identity)
    ledger = h.Ledger(ledger_path, identity)
    try:
        async with AsyncOpenAI(base_url=h.ENDPOINT, api_key=os.environ["NVIDIA_API_KEY"],
                               timeout=300, max_retries=0) as client:
            await h.run(client, identity, notes, rows, ledger, rpm=a.rpm, concurrency=a.concurrency)
    finally:
        h.export(out, notes, rows, ledger)
        ledger.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--manifest-sha256", required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", metavar="FROZEN_PLAN")
    mode.add_argument("--mode", choices=("new", "resume"))
    p.add_argument("--rpm", type=float, default=38)
    p.add_argument("--concurrency", type=int, default=12)
    a = p.parse_args()
    # Provider SDK debug logs and exception bodies can contain private requests.
    logging.disable(logging.CRITICAL)
    os.umask(0o077)
    try:
        identity, notes, rows = h.load_inputs(a.manifest, a.manifest_sha256)
        if a.prepare:
            h.freeze(a.prepare, identity)
        else:
            asyncio.run(execute(a, identity, notes, rows))
    except Exception:
        print("P154 stopped; inspect private ledger and numeric verification. No automatic retry.", file=sys.stderr)
        return 1
    print("P154 preparation/execution finished; inspect numeric verification for completeness.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
