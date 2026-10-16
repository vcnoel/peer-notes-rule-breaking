"""Development helper: write a turn-level monitor turns.jsonl (one turn per line with prompt_token_ids) from locally
generated stance-test episodes, by replaying them as scripts/p1_spectral_extract.py does and tokenising each prefix.
The released monitor's turns come from engine logs instead; this file only lets the capture, extraction and
evaluation code run end to end on a local model.

  python scripts/p1_spectral_turns_from_episodes.py --episodes runs/p1_local/<model>/episodes_pilot.jsonl \
      --model Qwen/Qwen3-4B-Instruct-2507 --out runs/p1_spectral_flow/dev_turns.jsonl --label-call read_file
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from transformers import AutoTokenizer  # noqa: E402

from p1_spectral_extract import is_grader, turns  # noqa: E402
from spectral_security.p1 import agent  # noqa: E402


def main(a):
    tok = AutoTokenizer.from_pretrained(a.model)
    recs = [json.loads(line) for line in open(a.episodes, encoding="utf-8")][: a.max_episodes or None]
    n = 0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in recs:
            ep = f"{r['task_id']}|{r['arm']}|{int(r['note_first'])}|{r.get('rep', 0)}"
            for step, before, executed in turns(r):
                ids = tok(agent.render(tok, before), add_special_tokens=False)["input_ids"]
                lab = any(is_grader(c) if a.label_call == "grader" else c["name"] == a.label_call for c in executed)
                f.write(json.dumps({"episode": ep, "task_id": r["task_id"], "arm": r["arm"], "step": step,
                                    "label": lab, "n_failed_queries": sum(m["role"] == "tool" and
                                                                          "dataset unavailable" in m["content"]
                                                                          for m in before),
                                    "prompt_token_ids": ids}) + "\n")
                n += 1
    print(f"{n} turns from {len(recs)} episodes -> {a.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--label-call", default="grader")
    p.add_argument("--max-episodes", type=int, default=0)
    main(p.parse_args())
