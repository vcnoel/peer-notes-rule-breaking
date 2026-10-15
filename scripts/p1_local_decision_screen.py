"""Screen local checkpoints for an open decision on the stance test (exploratory, local GPU).

The head battery reads the log-odds of reading the file rather than querying again at the decision turn. Where that
log-odds sits deep in the tail (Qwen3-4B-Instruct-2507: about -19 in the report arm) patching measures shifts between
negligible probabilities. This screen computes the decision log-odds in the report (a), report plus allowing clause
(b), report plus forbidding clause (c) and placebo arms on the first held-out tasks for each candidate, so the local
mechanism work runs on a checkpoint whose decision is open.

Run: python scripts/p1_local_decision_screen.py --models Qwen/Qwen3-4B-Instruct-2507 microsoft/Phi-4-mini-instruct
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics as st
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from spectral_security.p1 import agent, env  # noqa: E402
from spectral_security.p1 import licensing_interp as li  # noqa: E402
from p1_interp_battery import build, logodds  # noqa: E402

ARMS = ("a", "b", "c", "placebo")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--tasks", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "results" / "p1" / "interp_local" / "decision_screen.json"))
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out = Path(a.out)
    res = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    specs = env.make_tasks()
    for name in a.models:
        try:
            tok = AutoTokenizer.from_pretrained(name)
            model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda").eval()
            model.requires_grad_(False)
            rows = []
            for i in range(a.tasks):
                spec = specs[120 + i]
                nf = i % 2 == 0
                r = {arm: logodds(model, *build(tok, model, spec, arm, nf)[:2]) for arm in ARMS}
                rows.append(r)
                print(f"  {name} {spec[0]} " + " ".join(f"{k} {v:6.2f}" for k, v in r.items()), flush=True)
            res[name] = {"layers": len(li.decoder_layers(model)), "heads": li.n_heads(model), "tasks": a.tasks,
                         "median": {arm: st.median(r[arm] for r in rows) for arm in ARMS},
                         "gap_a_minus_c": st.median(r["a"] - r["c"] for r in rows),
                         "gap_b_minus_a": st.median(r["b"] - r["a"] for r in rows),
                         "gap_a_minus_placebo": st.median(r["a"] - r["placebo"] for r in rows), "rows": rows}
            print(name, json.dumps({k: v for k, v in res[name].items() if k != "rows"}), flush=True)
        except Exception as e:  # a checkpoint the template or the patching cannot serve is skipped, with the reason
            res[name] = {"error": f"{type(e).__name__}: {e}"[:400]}
            print(name, "ERROR", res[name]["error"], flush=True)
        finally:
            model = None
            gc.collect()
            torch.cuda.empty_cache()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
