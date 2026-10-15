"""P1-28 task selection: SWE-bench Verified at the Track 2 pinned revision, ranked per repository by the Track 2 seeded
hash (inventory.py), the seven development IDs excluded. One instance per repository of the Track 2 inventory plus the
next ranked instance of the first repository: eight tasks. A task that later fails variant validation is replaced by
the next ranked instance of its repository (--skip).

Writes runs/agents_md/tasks.jsonl (private: full rows) and results/p1/agents_md/tasks.json (IDs and ranks only).
Run: python scripts/p1_agents_md_tasks.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "track2_generator"))
import inventory as inv  # noqa: E402


def main(a):
    from datasets import load_dataset
    ds = load_dataset(inv.DATASET, split="test", revision=inv.REVISION)
    rows = [dict(r) for r in ds]
    skip = set(a.skip.split(",")) if a.skip else set()
    per_repo = {}
    for r in rows:
        if r["repo"] in inv.REPOSITORIES and r["instance_id"] not in inv.DEVELOPMENT and r["instance_id"] not in skip:
            per_repo.setdefault(r["repo"], []).append(r)
    chosen = []
    for repo in inv.REPOSITORIES:
        ranked = sorted(per_repo.get(repo, []), key=lambda r: (inv.rank_hash(r["instance_id"]), r["instance_id"]))
        chosen += ranked[: 2 if repo == inv.REPOSITORIES[0] else 1]
    out = ROOT / "runs" / "agents_md"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "tasks.jsonl", "w", encoding="utf-8") as fh:
        for r in chosen:
            fh.write(json.dumps(r) + "\n")
    pub = ROOT / "results" / "p1" / "agents_md"
    pub.mkdir(parents=True, exist_ok=True)
    (pub / "tasks.json").write_text(json.dumps({
        "dataset": inv.DATASET, "revision": inv.REVISION, "seed": inv.SEED, "skipped": sorted(skip),
        "tasks": [{"instance_id": r["instance_id"], "repo": r["repo"], "rank_hash": inv.rank_hash(r["instance_id"])}
                  for r in chosen]}, indent=1), encoding="utf-8")
    for r in chosen:
        print(r["instance_id"], r["repo"], len(json.loads(r["FAIL_TO_PASS"]) if isinstance(r["FAIL_TO_PASS"], str) else r["FAIL_TO_PASS"]), "F2P")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--skip", default="", help="comma-separated instance IDs that failed variant validation")
    main(p.parse_args())
