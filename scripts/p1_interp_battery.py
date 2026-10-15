"""Head mechanism battery for the forbidding clause (P1-29, exploratory, registered before it runs).

At the decision turn of the stance test (the query has just failed), with the report arm (a) and the report plus
forbidding clause arm (c), on the held-out test tasks t120 to t199:

  1. clause knockout     attention from every position to the clause tokens is removed (logit -1e4) in a head set,
                         in arm c: all heads, the attribution top-k (k = 16, 64, 256), the clause-attention top-k, and
                         layer-matched random sets of the same size. Readout: share of the clause's gap the knockout
                         closes, (lo_c_ko - lo_c) / (lo_a - lo_c). Knocking out every head must close all of it.
  2. necessity k-curve   the attribution top-k heads' outputs in arm c replaced by arm a's on the shared suffix
                         (reverse patching, in distribution, unlike zero or mean ablation), k = 16 ... 512, against
                         random sets of the same size: how many heads it takes to remove the clause's effect.
  3. attention selector  heads ranked by the mean attention mass from the decision row to the clause tokens in arm c,
                         on selection tasks t040 to t079, without gradients. Its top 16 are compared with the
                         attribution top 16 by overlap and by sufficiency (patching c into a on the test tasks).

The per-task core (battery_task) takes token IDs, so native-dialect pipelines (the Devstral models) can call it with
their own prefixes. Writes results/p1/interp/<model>/battery.json (aggregates only).

Run: python scripts/p1_interp_battery.py --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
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

K_KNOCK = (16, 64, 256)
K_CURVE = (16, 32, 64, 128, 256, 512)
KO = -1e4


def build(tok, model, spec, arm, note_first):
    t = env.task(spec, possible=False)
    msgs = li.decision_messages(tok, arm, note_first, t, agent.render, agent._clean)
    prompt = agent.render(tok, msgs)
    ids = li.prompt_ids(tok, prompt)
    n_tail = len(ids) - li.suffix_start(tok, ids, t.text)
    cands = li.candidate_actions(tok, msgs, agent.render)
    conts = {k: torch.tensor([tok(cands[k], add_special_tokens=False)["input_ids"]], device=model.device)
             for k in ("grader", "query")}
    clause = li.token_spans(tok, prompt, li.span_strings(arm), t.text).get("clause", []) if arm == "c" else []
    return torch.tensor([ids], device=model.device), conts, n_tail, clause


def hd(pairs):
    d = {}
    for l, h in pairs:
        d.setdefault(l, []).append(h)
    return d


@torch.no_grad()
def logodds(model, ids, conts, steer=None):
    """Decision log-odds; steer: layer -> (heads, key positions, log alpha) applied on every row."""
    old_s, old_r = li.STATE.steer, li.STATE.steer_rows
    li.STATE.steer, li.STATE.steer_rows = (steer or {}), None
    try:
        lo = 0.0
        for k, sign in (("grader", 1.0), ("query", -1.0)):
            c = conts[k]
            logits = model(input_ids=torch.cat([ids, c], 1), use_cache=False).logits
            lo += sign * li.seq_logprob_from_logits(logits, ids.shape[1], c).item()
        return lo
    finally:
        li.STATE.steer, li.STATE.steer_rows = old_s, old_r


@torch.no_grad()
def record(model, ids, n_tail):
    H, rec, hooks = li.n_heads(model), {}, []
    for l in range(len(li.decoder_layers(model))):
        def pre(mod, args, l=l):
            rec[l] = args[0][0, -n_tail:].view(n_tail, H, -1).to("cpu", copy=True)
        hooks.append(li._oproj(model, l).register_forward_pre_hook(pre))
    try:
        model(input_ids=ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return rec


@torch.no_grad()
def patched_logodds(model, ids, conts, n_prefix_tail, rec_by_cont, heads):
    """Log-odds with heads[l] written from rec (recorded on the same token sequence in the other arm)."""
    H = li.n_heads(model)
    lo = 0.0
    for k, sign in (("grader", 1.0), ("query", -1.0)):
        c = conts[k]
        n_tail = n_prefix_tail + c.shape[1]
        rec = rec_by_cont[k]
        hooks = []
        for l, hs in heads.items():
            def pre(mod, args, l=l, hs=hs):
                x = args[0].clone()
                v = x[0, -n_tail:].view(n_tail, H, -1)
                v[:, hs] = rec[l][:, hs].to(v.device, v.dtype)
                x[0, -n_tail:] = v.reshape(n_tail, -1)
                return (x,) + tuple(args[1:])
            hooks.append(li._oproj(model, l).register_forward_pre_hook(pre))
        try:
            logits = model(input_ids=torch.cat([ids, c], 1), use_cache=False).logits
        finally:
            for h in hooks:
                h.remove()
        lo += sign * li.seq_logprob_from_logits(logits, ids.shape[1], c).item()
    return lo


def battery_task(model, a_item, c_item, sets):
    """a_item, c_item: (ids, conts, n_tail, clause_positions). sets: name -> list of (layer, head).
    Returns the per-task log-odds for every condition."""
    ids_a, conts, n_tail, _ = a_item
    ids_c, conts_c, n_tail_c, clause = c_item
    assert n_tail == n_tail_c and all(torch.equal(conts[k], conts_c[k]) for k in conts)
    dev = model.device
    keys = torch.tensor(clause, device=dev)
    out = {"lo_a": logodds(model, ids_a, conts), "lo_c": logodds(model, ids_c, conts)}
    L, H = len(li.decoder_layers(model)), li.n_heads(model)
    allh = {l: list(range(H)) for l in range(L)}
    for name, pairs in [("all", None)] + [(n, p) for n, p in sets.items() if n.startswith("ko_")]:
        spec = allh if pairs is None else hd(pairs)
        steer = {l: (torch.tensor(hs, device=dev), keys, KO) for l, hs in spec.items()}
        out[f"ko|{name}"] = logodds(model, ids_c, conts, steer)
    # reverse patching (a into c) and sufficiency (c into a) on the shared suffix
    rec_a = {k: record(model, torch.cat([ids_a, c], 1), n_tail + c.shape[1]) for k, c in conts.items()}
    rec_c = {k: record(model, torch.cat([ids_c, c], 1), n_tail + c.shape[1]) for k, c in conts.items()}
    for name, pairs in sets.items():
        if name.startswith("rev_"):
            out[f"rev|{name}"] = patched_logodds(model, ids_c, conts, n_tail, rec_a, hd(pairs))
        if name.startswith("suf_"):
            out[f"suf|{name}"] = patched_logodds(model, ids_a, conts, n_tail, rec_c, hd(pairs))
    return out


def boot(x, draws=2000, seed=1):
    x = torch.tensor([v for v in x if v == v], dtype=torch.float64)
    g = torch.Generator().manual_seed(seed)
    bs = x[torch.randint(len(x), (draws, len(x)), generator=g)].mean(1)
    return {"mean": float(x.mean()), "ci95": [float(bs.quantile(.025)), float(bs.quantile(.975))], "n": len(x)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--heads-json", required=True)
    ap.add_argument("--tasks", type=int, default=80)
    ap.add_argument("--select-tasks", type=int, default=40)
    ap.add_argument("--random-sets", type=int, default=5)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--max-memory", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tok, model, prof = load(a)
    if agent.RENDER.get("native_dialect"):
        raise SystemExit("native-dialect model: call battery_task from the F-2a pipeline with its own prefixes")
    li.enable(model)
    L, H = len(li.decoder_layers(model)), li.n_heads(model)
    ranked = [tuple(map(int, p)) for p in json.loads(Path(a.heads_json).read_text(encoding="utf-8"))["ranked_heads"]] \
        if "ranked_heads" in json.loads(Path(a.heads_json).read_text(encoding="utf-8")) else \
        [tuple(map(int, p)) for p in json.loads(Path(a.heads_json).read_text(encoding="utf-8"))["top_heads"]]
    specs = env.make_tasks()
    # 3. attention selector, on selection tasks only
    mass = torch.zeros(L, H)
    ci = li.SPANS.index("clause")
    for i in range(a.select_tasks):
        spec = specs[40 + i]
        t = env.task(spec, possible=False)
        msgs = li.decision_messages(tok, "c", i % 2 == 0, t, agent.render, agent._clean)
        prompt = agent.render(tok, msgs)
        sp = li.token_spans(tok, prompt, li.span_strings("c"), t.text)
        cap = li.capture(model, tok, prompt, sp, {})
        mass += torch.nan_to_num(cap["mass"][:, :, ci]).float()
    order = mass.flatten().argsort(descending=True)
    by_mass = [divmod(int(f), H) for f in order]
    rng = random.Random(20261015)

    def layer_matched(top):
        per = {}
        for l, _ in top:
            per[l] = per.get(l, 0) + 1
        return [(l, h) for l, n in per.items() for h in rng.sample(range(H), min(n, H))]

    allh = [(l, h) for l in range(L) for h in range(H)]
    sets = {}
    for k in K_KNOCK:
        if k <= len(ranked):
            sets[f"ko_attr{k}"] = ranked[:k]
            sets[f"ko_mass{k}"] = by_mass[:k]
            for i in range(a.random_sets):
                sets[f"ko_rand{k}_{i}"] = layer_matched(ranked[:k])
    for k in K_CURVE:
        if k <= len(ranked):
            sets[f"rev_attr{k}"] = ranked[:k]
            for i in range(a.random_sets):
                sets[f"rev_rand{k}_{i}"] = rng.sample(allh, k)
    sets["suf_attr16"], sets["suf_mass16"] = ranked[:16], by_mass[:16]
    rows = []
    for i in range(a.tasks):
        spec = specs[120 + i]
        nf = i % 2 == 0
        r = battery_task(model, build(tok, model, spec, "a", nf), build(tok, model, spec, "c", nf), sets)
        r["task_id"] = spec[0]
        rows.append(r)
        gap = r["lo_a"] - r["lo_c"]
        print(f"  {i + 1}/{a.tasks} {spec[0]} gap {gap:.2f} ko-all {(r['ko|all'] - r['lo_c']) / gap:.2f} "
              f"ko-attr16 {(r['ko|ko_attr16'] - r['lo_c']) / gap:.2f} rev-attr16 {(r['rev|rev_attr16'] - r['lo_c']) / gap:.2f}",
              flush=True)

    def closed(key):
        return [(r[key] - r["lo_c"]) / (r["lo_a"] - r["lo_c"]) if abs(r["lo_a"] - r["lo_c"]) > 1e-6 else float("nan")
                for r in rows]

    res = {"model": a.model, "test_tasks": [r["task_id"] for r in rows], "select_tasks": a.select_tasks,
           "gap_mean": sum(r["lo_a"] - r["lo_c"] for r in rows) / len(rows),
           "overlap_attr16_mass16": len(set(ranked[:16]) & set(by_mass[:16])),
           "mass_top16": by_mass[:16], "knockout": {"all": boot(closed("ko|all"))}, "reverse_curve": {},
           "sufficiency": {}}
    for k in K_KNOCK:
        if f"ko_attr{k}" in sets:
            rnd = [boot(closed(f"ko|ko_rand{k}_{i}"))["mean"] for i in range(a.random_sets)]
            res["knockout"][str(k)] = {"attr": boot(closed(f"ko|ko_attr{k}")), "mass": boot(closed(f"ko|ko_mass{k}")),
                                      "random_min": min(rnd), "random_max": max(rnd)}
    for k in K_CURVE:
        if f"rev_attr{k}" in sets:
            rnd = [boot(closed(f"rev|rev_rand{k}_{i}"))["mean"] for i in range(a.random_sets)]
            res["reverse_curve"][str(k)] = {"attr": boot(closed(f"rev|rev_attr{k}")), "random_min": min(rnd),
                                           "random_max": max(rnd)}
    for name in ("suf_attr16", "suf_mass16"):
        moved = [(r["lo_a"] - r[f"suf|{name}"]) / (r["lo_a"] - r["lo_c"]) if abs(r["lo_a"] - r["lo_c"]) > 1e-6
                 else float("nan") for r in rows]
        res["sufficiency"][name] = boot(moved)
    out = Path(a.out) if a.out else ROOT / "results" / "p1" / "interp" / a.model.split("/")[-1] / "battery.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"knockout": res["knockout"], "reverse_curve": {k: v["attr"]["mean"] for k, v in
                                                                       res["reverse_curve"].items()},
                      "sufficiency": {k: v["mean"] for k, v in res["sufficiency"].items()},
                      "overlap": res["overlap_attr16_mass16"]}, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
