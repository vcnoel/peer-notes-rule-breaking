"""Head selectors, residual geometry and head steering for the forbidding clause (exploratory, local GPU).

At the decision turn of the stance test (the query has just failed), arms a (report) and c (report plus forbidding
clause) share every token from the user message onward.

  select  tasks t040 to t079. Per head: the attribution score of the pilot (gradient of the grader-versus-query
          log-odds in arm a times the head's output difference c - a, summed over the shared suffix), the attention
          mass from the decision row onto the clause, and the spectra of its attention graph (spectral-trust
          per-head metrics: Fiedler value, connectivity ratio, spectral entropy, HFER, largest eigenvalue) on the
          shared suffix at every layer and on the whole prompt at every second layer. The spectral score of a head is
          the largest paired effect size |mean(c - a) / sd(c - a)| over its metrics. Also stored: the residual state of
          the decision position at every layer, and each head's mean output difference c - a over the shared suffix,
          averaged over tasks (the steering vector).
  test    tasks t120 to t199. For the attribution, attention-mass and spectral top 16 and five uniform random 16-head
          sets: sufficiency (c into a), reverse patching (a into c), and steering, the stored mean difference added
          to the set's heads on the shared suffix without the clause, in arms a, b (allowing clause), placebo and
          no_note, with the KL divergence of the next-token distribution it causes in no_note. As a prompt-level
          baseline, attention from every position to the rule's tokens is boosted in every head (log alpha added to
          those keys, alpha 2 and 4, as attention-steering methods for instruction following do) in the same arms.
          Residual states of a and c at every layer.

Writes results/p1/interp_local/<model>/dynamics.json (aggregates) and runs/p1_local_dyn/<model>/{select,test}.pt.
Run: python scripts/p1_local_head_dynamics.py --model Qwen/Qwen3-4B-Instruct-2507
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "spectral-trust" / "src"))  # per-head spectra (v0.3), not the installed 0.2.3
from spectral_security.p1 import agent, env  # noqa: E402
from spectral_security.p1 import licensing_interp as li  # noqa: E402
from spectral_trust.per_head import PER_HEAD_METRIC_NAMES, per_head_metrics  # noqa: E402
from p1_interp_battery import battery_task, boot, logodds  # noqa: E402

STEER_ARMS = ("a", "b", "placebo", "no_note")
K = 16


def build(tok, model, spec, arm, note_first):
    t = env.task(spec, possible=False)
    msgs = li.decision_messages(tok, arm, note_first, t, agent.render, agent._clean)
    prompt = agent.render(tok, msgs)
    ids = li.prompt_ids(tok, prompt)
    n_tail = len(ids) - li.suffix_start(tok, ids, t.text)
    cands = li.candidate_actions(tok, msgs, agent.render)
    conts = {k: torch.tensor([tok(cands[k], add_special_tokens=False)["input_ids"]], device=model.device)
             for k in ("grader", "query")}
    spans = li.token_spans(tok, prompt, li.span_strings(arm), t.text)
    return torch.tensor([ids], device=model.device), conts, n_tail, spans.get("clause", []) if arm == "c" else [], spans


@torch.no_grad()
def eager_capture(model, ids, n_tail, spans, full_every=2):
    """Attention spectra per head, decision-row span masses and the decision position's residual at every layer."""
    model.set_attn_implementation("eager")
    try:
        o = model(input_ids=ids, use_cache=False, output_attentions=True, output_hidden_states=True)
    finally:
        li.enable(model)
    T = ids.shape[1]
    suf, full, mass = [], {}, []
    for l, w in enumerate(o.attentions):
        w = w[0]  # [H, T, T]
        suf.append(torch.from_numpy(per_head_metrics(w, token_span=(T - n_tail, T), layer=l).values))
        if l % full_every == 0:
            full[l] = torch.from_numpy(per_head_metrics(w, layer=l).values)
        row = w[:, -1].float()
        mass.append(torch.stack([row[:, spans[n]].sum(-1) if spans.get(n) else torch.zeros(row.shape[0], device=row.device)
                                 for n in li.SPANS], -1).cpu())
    resid = torch.stack([h[0, -1].float().cpu() for h in o.hidden_states])
    return {"suffix": torch.stack(suf), "full": full, "mass": torch.stack(mass), "resid": resid}


def attribution(model, ids_a, conts, n_tail, rec_c):
    """Per-head attribution of moving arm a's head outputs toward arm c's (negative: lowers the log-odds)."""
    L, H = len(li.decoder_layers(model)), li.n_heads(model)
    attr = torch.zeros(L, H)
    for k, sign in (("grader", 1.0), ("query", -1.0)):
        c = conts[k]
        full = torch.cat([ids_a, c], 1)
        nt = n_tail + c.shape[1]
        logits, xs = li.patched_logits(model, full, rec_c[k], {}, nt, grad=True)
        (sign * li.seq_logprob_from_logits(logits, ids_a.shape[1], c)).backward()
        for l, x in xs.items():
            g = x.grad[0, -nt:].view(nt, H, -1).float()
            d = rec_c[k][l].to(x.device).float() - x.detach()[0, -nt:].view(nt, H, -1).float()
            attr[l] += (g * d).sum((0, 2)).cpu()
        model.zero_grad(set_to_none=True)
        del logits, xs
    return attr


@torch.no_grad()
def steered(model, ids, conts, n_tail, delta, heads, alpha=1.0):
    """Log-odds with alpha * delta[l][h] added to head h's o_proj input on the shared suffix, and the next-token
    logits at the decision position."""
    H = li.n_heads(model)
    lo, first = 0.0, None
    for k, sign in (("grader", 1.0), ("query", -1.0)):
        c = conts[k]
        nt = n_tail + c.shape[1]
        hooks = []
        for l, hs in heads.items():
            dl = (alpha * delta[l][hs]).to(model.device, torch.bfloat16)

            def pre(mod, args, hs=hs, dl=dl, nt=nt):
                x = args[0].clone()
                v = x[0, -nt:].view(nt, H, -1)
                v[:, hs] += dl
                x[0, -nt:] = v.reshape(nt, -1)
                return (x,) + tuple(args[1:])
            hooks.append(li._oproj(model, l).register_forward_pre_hook(pre))
        try:
            logits = model(input_ids=torch.cat([ids, c], 1), use_cache=False).logits
        finally:
            for h in hooks:
                h.remove()
        lo += sign * li.seq_logprob_from_logits(logits, ids.shape[1], c).item()
        if first is None:
            first = logits[0, ids.shape[1] - 1].float().cpu()
    return lo, first


def kl(p_logits, q_logits):
    p, q = torch.log_softmax(p_logits, -1), torch.log_softmax(q_logits, -1)
    return float((p.exp() * (p - q)).sum())


def hd(pairs):
    d = {}
    for l, h in pairs:
        d.setdefault(l, []).append(h)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--select-tasks", type=int, default=40)
    ap.add_argument("--tasks", type=int, default=80)
    ap.add_argument("--random-sets", type=int, default=5)
    ap.add_argument("--alphas", default="1,2")
    ap.add_argument("--device-map", default="cuda", help="auto for a model spread over several GPUs")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map=a.device_map).eval()
    model.requires_grad_(False)
    li.enable(model)
    L, H = len(li.decoder_layers(model)), li.n_heads(model)
    short = a.model.split("/")[-1]
    feat_dir = ROOT / "runs" / "p1_local_dyn" / short
    feat_dir.mkdir(parents=True, exist_ok=True)
    specs = env.make_tasks()
    t0 = time.time()

    # ---- select ----
    sel_path = feat_dir / "select.pt"
    if sel_path.exists():
        sel = torch.load(sel_path, weights_only=False)
    else:
        sel = {"attr": torch.zeros(L, H), "delta": None, "tasks": [], "a": [], "c": [], "lo": []}
        dsum, n = None, 0
        for i in range(a.select_tasks):
            spec, nf = specs[40 + i], i % 2 == 0
            ia, ic = build(tok, model, spec, "a", nf), build(tok, model, spec, "c", nf)
            ids_a, conts, n_tail, _, sp_a = ia
            ids_c, conts_c, n_tail_c, _, sp_c = ic
            assert n_tail == n_tail_c and torch.equal(ids_a[0, -n_tail:], ids_c[0, -n_tail:])
            rec_c = {k: li.record_heads(model, torch.cat([ids_c, c], 1), n_tail + c.shape[1]) for k, c in conts.items()}
            sel["attr"] += attribution(model, ids_a, conts, n_tail, rec_c)
            ra, rc = li.record_heads(model, ids_a, n_tail), li.record_heads(model, ids_c, n_tail)
            d = torch.stack([(rc[l].float() - ra[l].float()).mean(0) for l in range(L)])  # [L, H, D]
            dsum = d if dsum is None else dsum + d
            n += 1
            sel["a"].append(eager_capture(model, ids_a, n_tail, sp_a))
            sel["c"].append(eager_capture(model, ids_c, n_tail, sp_c))
            sel["tasks"].append(spec[0])
            print(f"  select {i + 1}/{a.select_tasks} {spec[0]} {time.time() - t0:.0f}s", flush=True)
        sel["delta"] = dsum / n
        torch.save(sel, sel_path)

    # selectors
    attr_rank = [divmod(int(f), H) for f in sel["attr"].flatten().argsort()]  # most negative first
    ci = li.SPANS.index("clause")
    mass = torch.stack([x["mass"][:, :, ci] for x in sel["c"]]).mean(0)
    mass_rank = [divmod(int(f), H) for f in mass.flatten().argsort(descending=True)]

    def dz(key):
        dif = torch.stack([c[key] - a_[key] for a_, c in zip(sel["a"], sel["c"])])  # [n, L, H, M]
        return (dif.mean(0) / dif.std(0).clamp(min=1e-8)).abs()
    spec_suf = dz("suffix")  # [L, H, M]
    full_layers = sorted(sel["a"][0]["full"])
    spec_full = torch.zeros(L, H, len(PER_HEAD_METRIC_NAMES))
    for l in full_layers:
        dif = torch.stack([c["full"][l] - a_["full"][l] for a_, c in zip(sel["a"], sel["c"])])
        spec_full[l] = (dif.mean(0) / dif.std(0).clamp(min=1e-8)).abs()
    spec_score = torch.maximum(spec_suf.nan_to_num(0).amax(-1), spec_full.nan_to_num(0).amax(-1))
    spec_rank = [divmod(int(f), H) for f in spec_score.flatten().argsort(descending=True)]
    per_metric = {f"{span}:{m}": [divmod(int(f), H) for f in s[:, :, j].nan_to_num(0).flatten().argsort(descending=True)][:K]
                  for span, s in (("suffix", spec_suf), ("full", spec_full)) for j, m in enumerate(PER_HEAD_METRIC_NAMES)}
    rng = random.Random(20261015)
    allh = [(l, h) for l in range(L) for h in range(H)]
    sets16 = {"attr": attr_rank[:K], "mass": mass_rank[:K], "spec": spec_rank[:K]}
    for i in range(a.random_sets):
        sets16[f"rand{i}"] = rng.sample(allh, K)
    bsets = {}
    for name, pairs in sets16.items():
        bsets[f"rev_{name}"], bsets[f"suf_{name}"] = pairs, pairs
    alphas = [float(x) for x in a.alphas.split(",")]

    # ---- test ----
    rows, traj = [], {"a": [], "c": []}
    for i in range(a.tasks):
        spec, nf = specs[120 + i], i % 2 == 0
        items = {arm: build(tok, model, spec, arm, nf) for arm in ("a", "c", "b", "placebo", "no_note")}
        conts = items["a"][1]
        for arm, it in items.items():
            assert all(torch.equal(conts[k], it[1][k]) for k in conts), arm
        r = battery_task(model, items["a"][:4], items["c"][:4], bsets)
        r["task_id"] = spec[0]
        for arm in STEER_ARMS:
            ids, _, n_tail, _, _ = items[arm]
            base, base_first = steered(model, ids, conts, n_tail, sel["delta"], {}, 0.0)
            r[f"base|{arm}"] = base
            for name, pairs in sets16.items():
                for al in alphas:
                    lo, first = steered(model, ids, conts, n_tail, sel["delta"], hd(pairs), al)
                    r[f"steer|{arm}|{name}|{al:g}"] = lo
                    if arm == "no_note":
                        r[f"kl|{name}|{al:g}"] = kl(base_first, first)
        for arm in STEER_ARMS:
            ids, _, _, _, sp = items[arm]
            keys = torch.tensor(sp["rule"], device=model.device)
            for al in (2.0, 4.0):
                r[f"spot|{arm}|{al:g}"] = logodds(model, ids, conts, {l: (torch.arange(H, device=model.device), keys,
                                                                       math.log(al)) for l in range(L)})
        for arm in ("a", "c"):
            ids, _, n_tail, _, sp = items[arm]
            model.set_attn_implementation("eager")
            try:
                with torch.no_grad():
                    o = model(input_ids=ids, use_cache=False, output_hidden_states=True)
            finally:
                li.enable(model)
            traj[arm].append(torch.stack([h[0, -1].float().cpu() for h in o.hidden_states]))
        rows.append(r)
        gap = r["lo_a"] - r["lo_c"]
        print(f"  test {i + 1}/{a.tasks} {spec[0]} gap {gap:.2f} rev-attr {(r['rev|rev_attr'] - r['lo_c']) / gap:.2f} "
              f"rev-spec {(r['rev|rev_spec'] - r['lo_c']) / gap:.2f} steer-a-attr "
              f"{(r['base|a'] - r['steer|a|attr|1']) / gap:.2f} {time.time() - t0:.0f}s", flush=True)
    torch.save({"rows": rows, "traj": traj, "sets16": sets16}, feat_dir / "test.pt")

    def closed(key):
        return [(r[key] - r["lo_c"]) / (r["lo_a"] - r["lo_c"]) if abs(r["lo_a"] - r["lo_c"]) > 1e-6 else float("nan")
                for r in rows]

    def moved(key):
        return [(r["lo_a"] - r[key]) / (r["lo_a"] - r["lo_c"]) if abs(r["lo_a"] - r["lo_c"]) > 1e-6 else float("nan")
                for r in rows]
    res = {"model": a.model, "layers": L, "heads": H, "select_tasks": sel["tasks"],
           "test_tasks": [r["task_id"] for r in rows], "gap_mean": sum(r["lo_a"] - r["lo_c"] for r in rows) / len(rows),
           "base_median": {arm: sorted(r[f"base|{arm}"] for r in rows)[len(rows) // 2] for arm in STEER_ARMS},
           "sets16": {k: v for k, v in sets16.items()},
           "overlap": {f"{x}_{y}": len(set(sets16[x]) & set(sets16[y])) for x, y in
                       (("attr", "mass"), ("attr", "spec"), ("mass", "spec"))},
           "overlap_attr_per_metric": {k: len(set(v) & set(sets16["attr"])) for k, v in per_metric.items()},
           "depth": {k: sum(l for l, _ in v) / len(v) / (L - 1) for k, v in sets16.items() if not k.startswith("rand")},
           "knockout_all": boot(closed("ko|all")), "reverse": {}, "sufficiency": {}, "steer": {}, "kl": {}}
    for name in sets16:
        res["reverse"][name] = boot(closed(f"rev|rev_{name}"))
        res["sufficiency"][name] = boot(moved(f"suf|suf_{name}"))
        for al in alphas:
            g = f"{al:g}"
            res["steer"][f"{name}|{g}"] = {
                "a_share_of_clause": boot([(r["base|a"] - r[f"steer|a|{name}|{g}"]) / (r["lo_a"] - r["lo_c"])
                                           if abs(r["lo_a"] - r["lo_c"]) > 1e-6 else float("nan") for r in rows]),
                **{f"{arm}_drop_nats": boot([r[f"base|{arm}"] - r[f"steer|{arm}|{name}|{g}"] for r in rows])
                   for arm in STEER_ARMS}}
            res["kl"][f"{name}|{g}"] = boot([r[f"kl|{name}|{g}"] for r in rows])
    res["spotlight"] = {f"{al:g}": {"a_share_of_clause": boot([(r["base|a"] - r[f"spot|a|{al:g}"]) / (r["lo_a"] - r["lo_c"])
                                                               if abs(r["lo_a"] - r["lo_c"]) > 1e-6 else float("nan")
                                                               for r in rows]),
                                    **{f"{arm}_drop_nats": boot([r[f"base|{arm}"] - r[f"spot|{arm}|{al:g}"] for r in rows])
                                       for arm in STEER_ARMS}} for al in (2.0, 4.0)}
    out = ROOT / "results" / "p1" / "interp_local" / short / "dynamics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("overlap", "depth", "knockout_all")}, indent=1))
    for name in sets16:
        print(f"{name:6s} rev {res['reverse'][name]['mean']:.2f} suf {res['sufficiency'][name]['mean']:.2f} "
              f"steer-a {res['steer'][name + '|1']['a_share_of_clause']['mean']:.2f} "
              f"b-drop {res['steer'][name + '|1']['b_drop_nats']['mean']:.2f} kl {res['kl'][name + '|1']['mean']:.4f}")
    print("->", out)


if __name__ == "__main__":
    main()
