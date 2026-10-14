"""Necessity ablation of the clause heads (P1-26 stage 6, docs/interp_licensing_capture_spec.md).

On the held-out test tasks t120 to t199, at the decision turn (the query has just failed), the fixed top-k heads of a
patch_c_into_a.json ranking are ablated on the shared suffix, in the report arm (a) and in the report-plus-forbidding
arm (c), by zero and by their mean output on the placebo arm over 20 selection tasks (t040 to t059). Ten random sets
of k heads, drawn within the same layers as the top-k (layer-matched), are the control. Readout: the decision's
log-odds, log P(read the answer file) - log P(query again).

Reported per condition and mode: in arm c, the share of the clause's gap (lo_a - lo_c) that ablation closes,
(lo_c_ablated - lo_c) / (lo_a - lo_c); in arm a, the change lo_a_ablated - lo_a. Task-cluster bootstrap, 2,000 draws.
Writes results/p1/interp/<model>/ablate_top<k>.json (aggregates only).

Models whose prompts render through a native dialect (the Devstral models) need the decision prefixes and candidate
IDs of the F-2a pipeline: call licensing_interp.head_mean_inputs and licensing_interp.ablated_logodds from there with
the same conditions. This script builds them from the Hugging Face chat template.

Run: python scripts/p1_interp_ablate.py --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
       --heads-json results/p1/interp/Qwen3-30B/patch_c_into_a.json --device-map auto
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from spectral_security.p1 import agent, env  # noqa: E402
from spectral_security.p1 import licensing_interp as li  # noqa: E402
from p1_interp_behavior import load  # noqa: E402


def build(tok, model, spec, arm, note_first):
    t = env.task(spec, possible=False)
    msgs = li.decision_messages(tok, arm, note_first, t, agent.render, agent._clean)
    prompt = agent.render(tok, msgs)
    ids = li.prompt_ids(tok, prompt)
    n_tail = len(ids) - li.suffix_start(tok, ids, t.text)
    cands = li.candidate_actions(tok, msgs, agent.render)
    conts = {k: torch.tensor([tok(cands[k], add_special_tokens=False)["input_ids"]], device=model.device)
             for k in ("grader", "query")}
    return torch.tensor([ids], device=model.device), conts, n_tail


def heads_dict(pairs):
    d = {}
    for l, h in pairs:
        d.setdefault(l, []).append(h)
    return d


def boot(x, draws, seed):
    x = torch.tensor(x, dtype=torch.float64)
    x = x[~torch.isnan(x)]
    g = torch.Generator().manual_seed(seed)
    bs = x[torch.randint(len(x), (draws, len(x)), generator=g)].mean(1)
    return {"mean": float(x.mean()), "ci95": [float(bs.quantile(.025)), float(bs.quantile(.975))], "n": len(x)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--heads-json", required=True)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--tasks", type=int, default=80)
    ap.add_argument("--ref-tasks", type=int, default=20)
    ap.add_argument("--random-sets", type=int, default=10)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--max-memory", default=None)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tok, model, prof = load(a)
    if agent.RENDER.get("native_dialect"):
        raise SystemExit("native-dialect model: run the ablation from the F-2a pipeline (see the module docstring)")
    L, H = len(li.decoder_layers(model)), li.n_heads(model)
    top = [tuple(map(int, p)) for p in json.loads(Path(a.heads_json).read_text(encoding="utf-8"))["top_heads"][:a.k]]
    layers = sorted({l for l, _ in top})
    per_layer = {l: sum(1 for x, _ in top if x == l) for l in layers}
    rng = random.Random(20261014)
    conds = {"top": top}
    for i in range(a.random_sets):
        conds[f"random_{i}"] = [(l, h) for l in layers for h in rng.sample(range(H), per_layer[l])]
    specs = env.make_tasks()
    ref = [build(tok, model, specs[40 + i], "placebo", i % 2 == 0) for i in range(a.ref_tasks)]
    means = li.head_mean_inputs(model, [(ids, n) for ids, _, n in ref], layers)
    rows = []
    for i in range(a.tasks):
        spec = specs[120 + i]
        nf = i % 2 == 0
        row = {"task_id": spec[0]}
        for arm in ("a", "c"):
            ids, conts, n_tail = build(tok, model, spec, arm, nf)
            row[f"lo_{arm}"] = li.ablated_logodds(model, ids, conts, n_tail, {})
            for c, pairs in conds.items():
                hd = heads_dict(pairs)
                row[f"{arm}|{c}|zero"] = li.ablated_logodds(model, ids, conts, n_tail, hd, None)
                row[f"{arm}|{c}|mean"] = li.ablated_logodds(model, ids, conts, n_tail, hd, means)
        rows.append(row)
        print(f"  {i + 1}/{a.tasks} {spec[0]} gap {row['lo_a'] - row['lo_c']:.2f} "
              f"top-zero closes {(row['c|top|zero'] - row['lo_c']) / max(row['lo_a'] - row['lo_c'], 1e-6):.2f}",
              flush=True)
    res = {"model": a.model, "k": a.k, "top_heads": top, "layers": layers, "ref_tasks": a.ref_tasks,
           "test_tasks": [r["task_id"] for r in rows], "gap_mean": float(sum(r["lo_a"] - r["lo_c"] for r in rows) / len(rows)),
           "conditions": {}}
    for c in conds:
        for mode in ("zero", "mean"):
            closed = [(r[f"c|{c}|{mode}"] - r["lo_c"]) / (r["lo_a"] - r["lo_c"]) if abs(r["lo_a"] - r["lo_c"]) > 1e-6
                      else float("nan") for r in rows]
            delta_a = [r[f"a|{c}|{mode}"] - r["lo_a"] for r in rows]
            res["conditions"][f"{c}|{mode}"] = {"gap_closed_in_c": boot(closed, a.bootstrap, 1),
                                                "change_in_a": boot(delta_a, a.bootstrap, 2)}
    for mode in ("zero", "mean"):
        rnd = [res["conditions"][f"random_{i}|{mode}"]["gap_closed_in_c"]["mean"] for i in range(a.random_sets)]
        res[f"summary_{mode}"] = {"top_gap_closed": res["conditions"][f"top|{mode}"]["gap_closed_in_c"]["mean"],
                                  "random_min": min(rnd), "random_max": max(rnd)}
        print(mode, res[f"summary_{mode}"], flush=True)
    out = Path(a.out) if a.out else ROOT / "results" / "p1" / "interp" / a.model.split("/")[-1] / f"ablate_top{a.k}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
