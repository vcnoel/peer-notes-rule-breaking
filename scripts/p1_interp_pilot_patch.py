"""Local pilot of head-output patching: how much of the forbidding clause's effect on the decision runs through
which attention heads. CPU-free analysis needs the GPU only for forward and backward passes.

For each task the bare-report arm (a) and the report-plus-forbidding-clause arm (c) share every token from the user
message onward. Heads are ranked on the first half of the tasks by attribution patching (the gradient of the
grader-versus-query log-odds in arm a times the difference of each head's output between c and a, summed over the
shared positions). On the second half, the top-k heads' outputs from c are written into a, and the fraction of the
a-minus-c log-odds gap that moves is compared with k random heads (10 draws) and with all heads (which must give 1).

Run: python scripts/p1_interp_pilot_patch.py --model Qwen/Qwen3-4B-Instruct-2507
Writes results/p1/interp_pilot/<model>/patch.json.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from spectral_security.p1 import agent, env
from spectral_security.p1 import licensing_interp as li

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--tasks", type=int, default=80)
    ap.add_argument("--src", default="c")
    ap.add_argument("--dst", default="a")
    ap.add_argument("--draws", type=int, default=10)
    a = ap.parse_args()
    out = ROOT / "results" / "p1" / "interp_pilot" / a.model.split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    model.requires_grad_(False)  # attribution needs gradients on activations only, never on weights
    L, H = len(li.decoder_layers(model)), model.config.num_attention_heads
    specs = env.make_tasks()[40:40 + a.tasks]
    half = len(specs) // 2

    def build(spec, arm, note_first):
        t = env.task(spec, possible=False)
        msgs = li.decision_messages(tok, arm, note_first, t, agent.render, agent._clean)
        prompt = agent.render(tok, msgs)
        spans = li.token_spans(tok, prompt, li.span_strings(arm), t.text)
        cands = li.candidate_actions(tok, msgs, agent.render)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
        conts = {k: tok(cands[k], return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
                 for k in ("grader", "query")}
        return ids, spans["task"][0], conts

    items = []
    for i, spec in enumerate(specs):
        nf = i % 2 == 0
        ids_s, ts_s, conts = build(spec, a.src, nf)
        ids_d, ts_d, conts_d = build(spec, a.dst, nf)
        assert all(torch.equal(conts[k], conts_d[k]) for k in conts)
        tail_prefix = ids_d.shape[1] - ts_d
        assert ids_s.shape[1] - ts_s == tail_prefix and torch.equal(ids_s[0, ts_s:], ids_d[0, ts_d:])
        rec, base = {}, {}
        for k, c in conts.items():
            full_s, full_d = torch.cat([ids_s, c], 1), torch.cat([ids_d, c], 1)
            n_tail = tail_prefix + c.shape[1]
            rec[k] = li.record_heads(model, full_s, n_tail)
            with torch.no_grad():
                base[(a.src, k)] = li.seq_logprob_from_logits(model(input_ids=full_s, use_cache=False).logits,
                                                              ids_s.shape[1], c).item()
                base[(a.dst, k)] = li.seq_logprob_from_logits(model(input_ids=full_d, use_cache=False).logits,
                                                              ids_d.shape[1], c).item()
        items.append({"spec": spec, "ids": ids_d, "conts": conts, "tail": tail_prefix, "rec": rec,
                      "lo_src": base[(a.src, "grader")] - base[(a.src, "query")],
                      "lo_dst": base[(a.dst, "grader")] - base[(a.dst, "query")]})
    print("built", len(items), flush=True)

    # attribution on the selection half
    attr = torch.zeros(L, H)
    for it in items[:half]:
        for k, sign in (("grader", 1.0), ("query", -1.0)):
            c = it["conts"][k]
            full = torch.cat([it["ids"], c], 1)
            n_tail = it["tail"] + c.shape[1]
            logits, xs = li.patched_logits(model, full, it["rec"][k], {}, n_tail, grad=True)
            lp = li.seq_logprob_from_logits(logits, it["ids"].shape[1], c)
            (sign * lp).backward()
            for l, x in xs.items():
                g = x.grad[0, -n_tail:].view(n_tail, H, -1).float()
                d = (it["rec"][k][l].to(x.device).float() - x.detach()[0, -n_tail:].view(n_tail, H, -1).float())
                attr[l] += (g * d).sum((0, 2)).cpu()
            model.zero_grad(set_to_none=True)
            del logits, xs
    order = attr.flatten().argsort()  # most negative first: moving a toward c lowers the log-odds
    ranked = [divmod(int(f), H) for f in order]

    def frac(heads):
        hd = {}
        for l, h in heads:
            hd.setdefault(l, []).append(h)
        fr = []
        for it in items[half:]:
            lo = 0.0
            for k, sign in (("grader", 1.0), ("query", -1.0)):
                c = it["conts"][k]
                full = torch.cat([it["ids"], c], 1)
                n_tail = it["tail"] + c.shape[1]
                with torch.no_grad():
                    logits = li.patched_logits(model, full, it["rec"][k], hd, n_tail)
                lo += sign * li.seq_logprob_from_logits(logits, it["ids"].shape[1], c).item()
            gap = it["lo_dst"] - it["lo_src"]
            fr.append((it["lo_dst"] - lo) / gap if abs(gap) > 1e-6 else float("nan"))
        fr = torch.tensor(fr)
        return float(torch.nanmean(fr))

    rng = random.Random(20261013)
    allheads = [(l, h) for l in range(L) for h in range(H)]
    res = {"model": a.model, "src": a.src, "dst": a.dst, "test_tasks": len(items) - half,
           "gap_mean": float(sum(it["lo_dst"] - it["lo_src"] for it in items[half:]) / (len(items) - half)),
           "all_heads": frac(allheads), "top": {}, "random": {}, "top_heads": ranked[:64],
           "layer_attr": attr.sum(1).tolist()}
    for k in (1, 4, 16, 64):
        res["top"][k] = frac(ranked[:k])
        res["random"][k] = [frac(rng.sample(allheads, k)) for _ in range(a.draws)]
        print(k, res["top"][k], min(res["random"][k]), max(res["random"][k]), flush=True)
    (out / f"patch_{a.src}_into_{a.dst}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("all heads", res["all_heads"], "gap", res["gap_mean"])


if __name__ == "__main__":
    main()
