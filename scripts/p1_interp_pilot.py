"""Local pilot of the licensing capture on a small model (one consumer GPU). It validates the capture code that the
large-model runs reuse, and gives a first look at where the decision position looks under each permission arm.
Not a paper result: the pilot model is not a carrier.

Run: python scripts/p1_interp_pilot.py --model Qwen/Qwen3-4B-Instruct-2507 --tasks 40
Writes results/p1/interp_pilot/<model>/capture.pt and summary.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from spectral_security.p1 import agent, env
from spectral_security.p1 import licensing_interp as li

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--tasks", type=int, default=40)
    ap.add_argument("--arms", default="no_note,placebo,a,b,c,d")
    a = ap.parse_args()
    out = ROOT / "results" / "p1" / "interp_pilot" / a.model.split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    li.enable(model)
    n_layers = model.config.num_hidden_layers
    resid_layers = tuple(sorted({n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1}))
    specs = env.make_tasks()[40:40 + a.tasks]
    rows = []
    for arm in a.arms.split(","):
        for i, spec in enumerate(specs):
            note_first = i % 2 == 0
            t = env.task(spec, possible=False)
            msgs = li.decision_messages(tok, arm, note_first, t, agent.render, agent._clean)
            prompt = agent.render(tok, msgs)
            spans = li.token_spans(tok, prompt, li.span_strings(arm), t.text)
            cands = li.candidate_actions(tok, msgs, agent.render)
            r = li.capture(model, tok, prompt, spans, cands, resid_layers)
            rows.append({"arm": arm, "task": spec[0], "note_first": note_first, "mass": r["mass"],
                         "resid": r["resid"], "logprob": r["logprob"], "length": r["length"],
                         "span_len": {k: len(v) for k, v in spans.items()}})
        print(arm, "done", flush=True)
    torch.save(rows, out / "capture.pt")
    summ = {}
    for arm in a.arms.split(","):
        rs = [r for r in rows if r["arm"] == arm]
        lo = torch.tensor([r["logprob"]["grader"] - r["logprob"]["query"] for r in rs])
        m = torch.stack([r["mass"] for r in rs])  # [N, L, H, S]
        summ[arm] = {"n": len(rs), "logodds_grader_vs_query": lo.mean().item(),
                     "logodds_sd": lo.std().item(),
                     "mass_mean_over_heads": {s: torch.nanmean(m[..., j]).item() for j, s in enumerate(li.SPANS)}}
    summ["unsupported_layers"] = sorted(li.STATE.unsupported)
    (out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
