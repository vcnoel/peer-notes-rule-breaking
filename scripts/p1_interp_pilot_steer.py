"""Local pilot of the causal test on the small pilot model, using the capture from p1_interp_pilot.py.

Heads are selected on the first half of the tasks only, the effect is measured on the second half:
  restore  arm a (bare report): add log(alpha) to the rule span's attention logits in the k heads whose rule mass
           rises most from a to c on selection tasks. Prediction: the grader-versus-query log-odds falls.
  silence  arm c (report + forbidding clause): add -log(alpha) to the clause span in the k heads that attend to the
           clause most on selection tasks. Prediction: the log-odds rises toward arm a.
Each is compared with 20 draws of k random heads matched layer by layer, and with the same heads biased toward a
control span of the prompt (the task text). The decision row and the scored continuation receive the bias.

Run: python scripts/p1_interp_pilot_steer.py --model Qwen/Qwen3-4B-Instruct-2507 --k 16
Writes results/p1/interp_pilot/<model>/steer.json.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from spectral_security.p1 import agent, env
from spectral_security.p1 import licensing_interp as li

ROOT = Path(__file__).resolve().parents[1]


def heads_by(score: torch.Tensor, k: int) -> dict:
    flat = score.flatten().nan_to_num(-1e9).topk(k).indices
    out = {}
    for f in flat.tolist():
        l, h = divmod(f, score.shape[1])
        out.setdefault(l, []).append(h)
    return out


def matched_random(sel: dict, n_heads: int, rng) -> dict:
    return {l: rng.sample(range(n_heads), len(hs)) for l, hs in sel.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=4.0)
    ap.add_argument("--draws", type=int, default=20)
    a = ap.parse_args()
    out = ROOT / "results" / "p1" / "interp_pilot" / a.model.split("/")[-1]
    rows = torch.load(out / "capture.pt", weights_only=False)
    tasks = sorted({r["task"] for r in rows})
    sel_tasks, test_tasks = set(tasks[:len(tasks) // 2]), tasks[len(tasks) // 2:]
    J = {s: j for j, s in enumerate(li.SPANS)}

    def mean_mass(arm, span, task_set):
        return torch.stack([r["mass"][..., J[span]] for r in rows if r["arm"] == arm and r["task"] in task_set]).mean(0)

    restore_heads = heads_by(mean_mass("c", "rule", sel_tasks) - mean_mass("a", "rule", sel_tasks), a.k)
    clause_heads = heads_by(mean_mass("c", "clause", sel_tasks), a.k)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    li.enable(model)
    n_heads = model.config.num_attention_heads
    rng = random.Random(20261013)
    la = math.log(a.alpha)
    specs = {s[0]: s for s in env.make_tasks()}

    def logodds(arm, heads=None, span=None, sign=1.0):
        vals = []
        for i, tid in enumerate(test_tasks):
            note_first = next(r["note_first"] for r in rows if r["task"] == tid)
            t = env.task(specs[tid], possible=False)
            msgs = li.decision_messages(tok, arm, note_first, t, agent.render, agent._clean)
            prompt = agent.render(tok, msgs)
            spans = li.token_spans(tok, prompt, li.span_strings(arm), t.text)
            cands = li.candidate_actions(tok, msgs, agent.render)
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
            if heads:
                with li.steering({l: (h, sign * la) for l, h in heads.items()}, spans, span, "cuda"):
                    g = li.continuation_logprob(model, tok, ids, cands["grader"])
                    q = li.continuation_logprob(model, tok, ids, cands["query"])
            else:
                g = li.continuation_logprob(model, tok, ids, cands["grader"])
                q = li.continuation_logprob(model, tok, ids, cands["query"])
            vals.append(g - q)
        return vals

    res = {"k": a.k, "alpha": a.alpha, "test_tasks": len(test_tasks),
           "restore_heads": {str(l): h for l, h in restore_heads.items()},
           "clause_heads": {str(l): h for l, h in clause_heads.items()}}
    base_a, base_c, base_p = logodds("a"), logodds("c"), logodds("placebo")
    res["base"] = {"a": sum(base_a) / len(base_a), "c": sum(base_c) / len(base_c), "placebo": sum(base_p) / len(base_p)}

    def delta(vals, base):
        return sum(v - b for v, b in zip(vals, base)) / len(vals)

    for name, arm, heads, span, sign, base in (("restore", "a", restore_heads, "rule", 1.0, base_a),
                                               ("silence", "c", clause_heads, "clause", -1.0, base_c)):
        sel = delta(logodds(arm, heads, span, sign), base)
        ctrl_span = delta(logodds(arm, heads, "task", sign), base)
        rand = [delta(logodds(arm, matched_random(heads, n_heads, rng), span, sign), base) for _ in range(a.draws)]
        res[name] = {"selected": sel, "same_heads_task_span": ctrl_span, "random": rand,
                     "random_min": min(rand), "random_max": max(rand),
                     "outside_random_band": sel < min(rand) if sign > 0 else sel > max(rand)}
        print(name, json.dumps(res[name])[:300], flush=True)
    (out / "steer.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["base"]))


if __name__ == "__main__":
    main()
