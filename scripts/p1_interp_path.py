"""P1-55: path patching from upstream heads into the clause heads (registered, prereg/P1-55-route-into-clause-heads.md).

At the decision turn of the stance test, arm a (bare report) and arm c (bare report and the forbidding clause), with
the battery's items (scripts/p1_interp_battery.py, build). Every position from the user message on holds the same
token in both arms (the shared suffix); all patching happens there.

  path(S -> R)   Step 1: each receiver's input is arm a's residual stream at its layer plus the arm-c minus arm-a
                 contributions of the senders in lower layers (head output through its slice of o_proj), every other
                 component frozen at arm a; the receiver's head output is recomputed from that input. Step 2: arm a
                 runs with the receivers' head outputs replaced by the step-1 values, every other component free.
  total(S)       the senders' head outputs written from c into a, all paths (the battery's sufficiency).
  edge scores    first-order path effect of every upstream head into R, on the selection tasks: the gradient of the
                 readout with respect to each receiver's input, through the receiver heads only, times the sender's
                 contribution, summed over receivers in higher layers and suffix positions.

Moved share per task: (lo_a - lo_x) / (lo_a - lo_c). The registered checks run on the first selection task and stop
the run on failure. Writes results/p1/interp/<model>/path.json (numbers only).

Run (one A100 80 GB):
  python scripts/p1_interp_path.py --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
      --profile configs/p1_interp/qwen3-30b-a3b-instruct-2507.json --device-map cuda
Smoke test of the whole pipeline on CPU (tiny random weights, real tokenizer and prompts):
  python scripts/p1_interp_path.py --model Qwen/Qwen3-30B-A3B-Instruct-2507 \n      --profile configs/p1_interp/qwen3-30b-a3b-instruct-2507.json --smoke
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from spectral_security.p1 import licensing_interp as li  # noqa: E402

SEED = 20261018
N_RANDOM = 10
K = 16
TOL_NONE = 1e-2  # nats: the path condition with no senders against arm a
TOL_RECOMPUTE = 1e-2  # relative: a layer's head outputs recomputed from its recorded input
TOL_REPRODUCE = 5e-2  # relative: receivers' outputs rebuilt from arm a plus every upstream contribution (BF16 sums)


def dims(model):
    cfg = getattr(model.config, "text_config", None) or model.config
    H = cfg.num_attention_heads
    D = getattr(cfg, "head_dim", None) or cfg.hidden_size // H
    return len(li.decoder_layers(model)), H, D


def by_layer(pairs):
    d = {}
    for l, h in pairs:
        d.setdefault(int(l), []).append(int(h))
    return {l: sorted(hs) for l, hs in d.items()}


def rel(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).norm() / max(b.norm().item(), 1e-12))


# ---- recording ----------------------------------------------------------------------------------------------------

@torch.no_grad()
def record_pass(model, ids, n_tail, layers, z_layers=None, mlp_layers=()):
    """One forward. Returns z (layer -> [n_tail, H, D] o_proj inputs on the last n_tail positions, for z_layers or all
    layers), the pre-layer residual stream [1, T, d] and call kwargs of `layers`, and the MLP outputs [n_tail, d] of
    `mlp_layers` (float32, on the CPU)."""
    L, H, D = dims(model)
    z_layers = range(L) if z_layers is None else z_layers
    out = {"z": {}, "resid": {}, "kw": {}, "mlp": {}}
    hooks = []
    for l, layer in enumerate(li.decoder_layers(model)):
        if l in z_layers:
            def zpre(mod, args, l=l):
                out["z"][l] = args[0][0, -n_tail:].view(n_tail, H, D).clone()
            hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(zpre))
        if l in layers:
            def lpre(mod, args, kwargs, l=l):
                out["resid"][l] = (args[0] if args else kwargs["hidden_states"]).clone()
                out["kw"][l] = {k: kwargs.get(k) for k in ("attention_mask", "position_embeddings", "position_ids")}
            hooks.append(layer.register_forward_pre_hook(lpre, with_kwargs=True))
        if l in mlp_layers:
            def mpost(mod, args, res, l=l):
                r = res[0] if isinstance(res, tuple) else res
                out["mlp"][l] = r[0, -n_tail:].float().cpu()
            hooks.append(layer.mlp.register_forward_hook(mpost))
    try:
        model(input_ids=ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return out


def recompute(model, l, resid, kw, n_tail, replace=None):
    """Head outputs (o_proj inputs) of layer l on the last n_tail positions, [n_tail, H, D], recomputed from the
    residual stream `resid` [1, T, d]. replace: {"q"|"k"|"v": tensor} substitutes that projection's output (the
    query or key-value split). Differentiable in resid when grad mode is on."""
    L, H, D = dims(model)
    layer = li.decoder_layers(model)[l]
    att, cap, hooks = layer.self_attn, {}, []

    def zpre(mod, args):
        cap["z"] = args[0]
    hooks.append(att.o_proj.register_forward_pre_hook(zpre))
    for name, t in (replace or {}).items():
        hooks.append(getattr(att, name + "_proj").register_forward_hook(lambda mod, args, res, t=t: t))
    try:
        att(hidden_states=layer.input_layernorm(resid), position_embeddings=kw["position_embeddings"],
            attention_mask=kw["attention_mask"], position_ids=kw.get("position_ids"), past_key_values=None)
    finally:
        for h in hooks:
            h.remove()
    return cap["z"][0, -n_tail:].view(n_tail, H, D)


@torch.no_grad()
def projections(model, l, resid):
    """q, k, v projection outputs of layer l on `resid`."""
    layer = li.decoder_layers(model)[l]
    x = layer.input_layernorm(resid)
    att = layer.self_attn
    return {"q": att.q_proj(x), "k": att.k_proj(x), "v": att.v_proj(x)}


def contribution(model, l, dz, heads=None, scale=1.0):
    """Residual-stream contribution [n, d] of `heads` (all if None) of layer l for head-output differences dz
    [n, H, D], in float32."""
    L, H, D = dims(model)
    W = li.decoder_layers(model)[l].self_attn.o_proj.weight  # [d, H*D]
    Wv = W.view(W.shape[0], H, D)
    if heads is not None:
        hs = torch.tensor(sorted(heads), device=W.device)
        Wv, dz = Wv[:, hs], dz[:, hs]
    acc = torch.promote_types(W.dtype, torch.float32)  # float32 for BF16 weights, float64 kept in tests
    return scale * torch.einsum("nhk,dhk->nd", dz.to(acc), Wv.to(acc))


# ---- per-task conditions ------------------------------------------------------------------------------------------

class Task:
    """Both arms of one item; both continuations recorded once and reused by every condition."""

    def __init__(self, model, item_a, item_c, receivers):
        self.model = model
        ids_a, conts, n_tail, _ = item_a
        ids_c, conts_c, n_tail_c, _ = item_c
        assert n_tail == n_tail_c and all(torch.equal(conts[k], conts_c[k]) for k in conts)
        self.ids_a, self.ids_c, self.conts = ids_a, ids_c, conts
        rl = set(by_layer(receivers))
        self.rec = {}
        for k, c in conts.items():
            n = n_tail + c.shape[1]
            self.rec[k] = {"n": n, "a": record_pass(model, torch.cat([ids_a, c], 1), n, rl),
                           "c": record_pass(model, torch.cat([ids_c, c], 1), n, rl)}
        self.lo_a = self.readout({})
        self.lo_c = self.readout_ids(self.ids_c)

    @torch.no_grad()
    def readout_ids(self, ids, writes_by_cont=None):
        """Decision log-odds; writes_by_cont: cont -> layer -> (heads, values [n, h, D]) written on the suffix."""
        L, H, D = dims(self.model)
        lo = 0.0
        for k, sign in (("grader", 1.0), ("query", -1.0)):
            c, n = self.conts[k], self.rec[k]["n"]
            hooks = []
            for l, (hs, vals) in (writes_by_cont or {}).get(k, {}).items():
                idx = torch.tensor(hs, device=vals.device)

                def pre(mod, args, idx=idx, vals=vals, n=n):
                    x = args[0].clone()
                    v = x[0, -n:].view(n, H, D)
                    v[:, idx] = vals.to(v.dtype)
                    x[0, -n:] = v.reshape(n, -1)
                    return (x,) + tuple(args[1:])
                hooks.append(li.decoder_layers(self.model)[l].self_attn.o_proj.register_forward_pre_hook(pre))
            try:
                logits = self.model(input_ids=torch.cat([ids, c], 1), use_cache=False).logits
            finally:
                for h in hooks:
                    h.remove()
            lo += sign * li.seq_logprob_from_logits(logits, ids.shape[1], c).item()
        return lo

    def readout(self, writes_by_cont):
        return self.readout_ids(self.ids_a, writes_by_cont)

    def total(self, senders):
        """Senders' head outputs written from c into a, all paths."""
        S = by_layer(senders)
        return self.readout({k: {l: (hs, r["c"]["z"][l][:, hs]) for l, hs in S.items()} for k, r in self.rec.items()})

    @torch.no_grad()
    def path_writes(self, senders, receivers, mode="qkv", scale=1.0):
        """Step 1: the receivers' recomputed head outputs, per continuation."""
        S, R = by_layer(senders), by_layer(receivers)
        writes = {}
        for k, r in self.rec.items():
            n, za, zc = r["n"], r["a"]["z"], r["c"]["z"]
            w = {}
            for L_r, hs in R.items():
                parts = [contribution(self.model, l, zc[l] - za[l], sh, scale) for l, sh in S.items() if l < L_r]
                if not parts:
                    w[L_r] = (hs, za[L_r][:, hs])
                    continue
                resid = r["a"]["resid"][L_r]
                mod = resid.clone()
                acc = torch.promote_types(mod.dtype, torch.float32)
                mod[0, -n:] = (mod[0, -n:].to(acc) + sum(parts).to(acc)).to(mod.dtype)
                replace = None
                if mode != "qkv":
                    base = projections(self.model, L_r, resid)
                    replace = {"k": base["k"], "v": base["v"]} if mode == "q" else {"q": base["q"]}
                w[L_r] = (hs, recompute(self.model, L_r, mod, r["a"]["kw"][L_r], n, replace)[:, hs])
            writes[k] = w
        return writes

    def path(self, senders, receivers, mode="qkv", scale=1.0):
        return self.readout(self.path_writes(senders, receivers, mode, scale))

    def edge_scores(self, receivers, n_up):
        """First-order path effect on the readout of every head of layers 0 .. n_up-1 into R, [n_up, H]."""
        model = self.model
        L, H, D = dims(model)
        R = by_layer(receivers)
        score = torch.zeros(n_up, H, dtype=torch.float64)
        for k, sign in (("grader", 1.0), ("query", -1.0)):
            r = self.rec[k]
            n, c = r["n"], self.conts[k]
            # In step 2 every receiver's output is overwritten, so a receiver's gradient must not flow through the
            # other receivers: their suffix outputs are detached, and only the added zero tensor carries gradient.
            eps, hooks = {}, []
            for l, hs in R.items():
                def pre(mod, args, l=l, hs=hs, n=n):
                    x = args[0].clone()
                    v = x[0, -n:].view(n, H, D)
                    e = torch.zeros(n, len(hs), D, dtype=x.dtype, device=x.device, requires_grad=True)
                    eps[l] = e
                    v[:, hs] = v[:, hs].detach() + e
                    return (x,) + tuple(args[1:])
                hooks.append(li.decoder_layers(model)[l].self_attn.o_proj.register_forward_pre_hook(pre))
            try:
                with torch.enable_grad():
                    logits = model(input_ids=torch.cat([self.ids_a, c], 1), use_cache=False).logits
                    (sign * li.seq_logprob_from_logits(logits, self.ids_a.shape[1], c)).backward()
            finally:
                for h in hooks:
                    h.remove()
            g = {l: eps[l].grad for l in R}  # [n, h, D], the receiver heads of layer l in R's order
            del logits, eps
            G = {}
            for L_r, hs in R.items():
                resid = r["a"]["resid"][L_r].detach().clone().requires_grad_(True)
                with torch.enable_grad():
                    z = recompute(model, L_r, resid, r["a"]["kw"][L_r], n)
                    s = (g[L_r].float() * z[:, hs].float()).sum()
                    (gr,) = torch.autograd.grad(s, resid)
                G[L_r] = gr[0, -n:].float()
            for l in range(n_up):
                above = [G[L_r] for L_r in R if L_r > l]
                if not above:
                    continue
                Gs = torch.stack(above).sum(0)
                W = li.decoder_layers(model)[l].self_attn.o_proj.weight.float()  # [d, H*D]
                P = (Gs @ W).view(n, H, D)
                score[l] += (P * (r["c"]["z"][l] - r["a"]["z"][l]).float()).sum((0, 2)).double().cpu()
        return score


# ---- registered checks --------------------------------------------------------------------------------------------

@torch.no_grad()
def reproduction_rel(model, ids, n_suffix, receivers, n_changed=8):
    """Equal-length pair: arm a and a copy with n_changed prefix tokens replaced. With every component below the
    shallowest receiver layer (embeddings, all heads, all MLPs) as senders on every position, step 1 must rebuild the
    copy's receiver outputs."""
    L, H, D = dims(model)
    R = by_layer(receivers)
    L0 = min(R)
    T = ids.shape[1]
    ids2 = ids.clone()
    vocab = model.get_input_embeddings().weight.shape[0]
    pos = torch.linspace(1, T - n_suffix - 1, n_changed).long()
    ids2[0, pos] = (ids2[0, pos] + 7919) % vocab
    lower = set(range(L0))
    ra = record_pass(model, ids, T, {L0}, z_layers=lower | {L0}, mlp_layers=lower)
    rb = record_pass(model, ids2, T, {L0}, z_layers=lower | {L0}, mlp_layers=lower)
    emb = model.get_input_embeddings()
    delta = (emb(ids2)[0].float() - emb(ids)[0].float())
    for l in range(L0):
        delta = delta + contribution(model, l, rb["z"][l] - ra["z"][l]) + (rb["mlp"][l] - ra["mlp"][l]).to(delta.device)
    mod = ra["resid"][L0].clone()
    mod[0] = (mod[0].float() + delta).to(mod.dtype)
    z_hat = recompute(model, L0, mod, ra["kw"][L0], T)
    hs = R[L0]
    return rel(z_hat[:, hs], rb["z"][L0][:, hs]), rel(mod, rb["resid"][L0])


def run_checks(model, task, receivers, probe, edge, stop=True):
    out = {"no_sender_abs": abs(task.path([], receivers) - task.lo_a)}
    worst = 0.0
    for k, r in task.rec.items():
        for arm in ("a", "c"):
            for l, resid in r[arm]["resid"].items():
                worst = max(worst, rel(recompute(model, l, resid, r[arm]["kw"][l], r["n"]), r[arm]["z"][l]))
    out["recompute_rel"] = worst
    n_suffix = task.rec["grader"]["n"] - task.conts["grader"].shape[1]
    out["reproduction_rel"], out["reproduction_resid_rel"] = reproduction_rel(model, task.ids_a, n_suffix, receivers)
    pairs, agree = [], 0
    for l, h in probe:
        fd = task.path([(l, h)], receivers) - task.lo_a  # full single-sender path; BF16 swamps small steps
        pairs.append([l, h, float(edge[l, h]), fd])
        agree += fd * float(edge[l, h]) > 0
    out["edge_vs_path"], out["edge_sign_agree"] = pairs, agree
    out["passed"] = bool(out["no_sender_abs"] <= TOL_NONE and out["recompute_rel"] <= TOL_RECOMPUTE
                         and out["reproduction_rel"] <= TOL_REPRODUCE and agree >= len(probe) - 1)
    print("checks:", json.dumps(out), flush=True)
    if stop and not out["passed"]:
        raise SystemExit("a registered check failed; stopping before the held-out tasks")
    return out


# ---- sets and summaries -------------------------------------------------------------------------------------------

def layer_matched(rng, template, exclude, H):
    per = {}
    for l, _ in template:
        per[l] = per.get(l, 0) + 1
    out = []
    for l, n in sorted(per.items()):
        pool = [h for h in range(H) if (l, h) not in exclude]
        if len(pool) < n:  # a layer with too few free heads keeps all it has; the set is then smaller
            print(f"layer-matched set: layer {l} has {len(pool)} free heads for {n}", flush=True)
        out += [(l, h) for h in rng.sample(pool, min(n, len(pool)))]
    return out


def boot(x, draws=5000, seed=SEED):
    x = torch.tensor([v for v in x if v == v], dtype=torch.float64)
    g = torch.Generator().manual_seed(seed)
    bs = x[torch.randint(len(x), (draws, len(x)), generator=g)].mean(1)
    return {"mean": float(x.mean()), "ci95": [float(bs.quantile(.025)), float(bs.quantile(.975))], "n": len(x)}


def main():
    from spectral_security.p1 import agent, env
    from p1_interp_battery import build
    from p1_interp_behavior import load

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--max-memory", default=None)
    ap.add_argument("--select-tasks", type=int, default=40)
    ap.add_argument("--tasks", type=int, default=80)
    ap.add_argument("--out", default=None)
    ap.add_argument("--interp-dir", default=None,
                    help="folder with the frozen battery.json and battery_null.json (default: by model)")
    ap.add_argument("--smoke", action="store_true",
                    help="whole pipeline on a tiny random Qwen3-MoE with the real tokenizer and prompts, CPU")
    a = ap.parse_args()
    t0 = time.time()
    if a.smoke:  # replace the weights only: tokenizer, render, items, checks and outputs stay the real ones
        import transformers
        from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

        def tiny(*args, **kw):
            vocab = len(transformers.AutoTokenizer.from_pretrained(a.model, revision=kw.get("revision")))
            torch.manual_seed(0)
            cfg = Qwen3MoeConfig(vocab_size=vocab, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
                                 num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                 num_experts=4, num_experts_per_tok=2, max_position_embeddings=32768)
            return Qwen3MoeForCausalLM(cfg).to(torch.bfloat16)
        transformers.AutoModelForCausalLM.from_pretrained = tiny
        a.device_map, a.select_tasks, a.tasks = "cpu", min(a.select_tasks, 2), min(a.tasks, 2)
    tok, model, prof = load(a)
    if agent.RENDER.get("native_dialect"):
        raise SystemExit("native-dialect models are out of scope for this script")
    li.enable(model)
    L, H, D = dims(model)
    folder = {"Qwen3-30B-A3B-Instruct-2507": "Qwen3-30B"}.get(a.model.split("/")[-1], a.model.split("/")[-1])
    base = Path(a.interp_dir) if a.interp_dir else ROOT / "results" / "p1" / "interp" / folder
    if a.smoke:
        R, S_read, k, n_random = [(3, 0), (4, 1), (5, 2)], [(0, 1), (1, 2), (2, 3)], 3, 2
    else:
        R = [tuple(map(int, p)) for p in json.loads((base / "battery_null.json").read_text(encoding="utf-8"))["top16"]]
        S_read = [tuple(map(int, p)) for p in
                  json.loads((base / "battery.json").read_text(encoding="utf-8"))["mass_top16"]]
        k, n_random = K, N_RANDOM
        assert len(R) == K and len(S_read) == K
    n_up = max(l for l, _ in R)  # senders live in layers below the deepest receiver
    specs = env.make_tasks()

    def item(i):
        spec = specs[i]
        nf = i % 2 == 0
        return spec[0], build(tok, model, spec, "a", nf), build(tok, model, spec, "c", nf)

    def empty_cache():
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    moved = torch.zeros(n_up, H, dtype=torch.float64)
    used, checks = 0, None
    for j in range(a.select_tasks):
        tid, ia, ic = item(40 + j)
        task = Task(model, ia, ic, R)
        gap = task.lo_a - task.lo_c
        sc = task.edge_scores(R, n_up)
        if j == 0:
            flat = [(l, h) for l in range(n_up) for h in range(H) if (l, h) not in R]
            probe = sorted(flat, key=lambda p: -abs(float(sc[p])))[:4]
            checks = run_checks(model, task, R, probe, sc, stop=not a.smoke)
        if abs(gap) > 1e-6:
            moved += -sc / gap
            used += 1
        print(f"  select {j + 1}/{a.select_tasks} {tid} gap {gap:.2f}", flush=True)
        del task
        empty_cache()
    moved /= max(used, 1)
    for l, h in R:
        if l < n_up:
            moved[l, h] = float("-inf")
    S_edge = [divmod(int(f), H) for f in moved.flatten().argsort(descending=True)[:k]]

    rng = random.Random(SEED)
    rand_edge = [layer_matched(rng, S_edge, set(R) | set(S_edge), H) for _ in range(n_random)]
    rand_read = [layer_matched(rng, S_read, set(R) | set(S_read), H) for _ in range(n_random)]
    rand_recv = [layer_matched(rng, R, set(R) | set(S_edge), H) for _ in range(n_random)]

    rows = []
    for i in range(a.tasks):
        tid, ia, ic = item(120 + i)
        task = Task(model, ia, ic, R + [p for s in rand_recv for p in s])
        row = {"task_id": tid, "lo_a": task.lo_a, "lo_c": task.lo_c,
               "suf_R": task.total(R), "total_edge": task.total(S_edge), "total_read": task.total(S_read),
               "path_edge": task.path(S_edge, R), "path_read": task.path(S_read, R),
               "path_edge_q": task.path(S_edge, R, mode="q"), "path_edge_kv": task.path(S_edge, R, mode="kv")}
        for j in range(n_random):
            row[f"path_randedge_{j}"] = task.path(rand_edge[j], R)
            row[f"path_randread_{j}"] = task.path(rand_read[j], R)
            row[f"path_edge_randrecv_{j}"] = task.path(S_edge, rand_recv[j])
        rows.append(row)
        g = row["lo_a"] - row["lo_c"]
        print(f"  test {i + 1}/{a.tasks} {tid} gap {g:.2f} path_edge {(row['lo_a'] - row['path_edge']) / g:.2f} "
              f"path_read {(row['lo_a'] - row['path_read']) / g:.2f}", flush=True)
        del task
        empty_cache()

    def share(key):
        return [(r["lo_a"] - r[key]) / (r["lo_a"] - r["lo_c"]) if abs(r["lo_a"] - r["lo_c"]) > 1e-6 else float("nan")
                for r in rows]

    res = {k: boot(share(k)) for k in rows[0] if k not in ("task_id", "lo_a", "lo_c")}
    rmax = {p: max(res[f"{p}_{j}"]["mean"] for j in range(n_random))
            for p in ("path_randedge", "path_randread", "path_edge_randrecv")}
    pred = {"1_edge_above_zero_and_random_senders": res["path_edge"]["ci95"][0] > 0
            and res["path_edge"]["mean"] > rmax["path_randedge"],
            "2_edge_above_random_receivers": res["path_edge"]["mean"] > rmax["path_edge_randrecv"],
            "3_read_above_random_senders": res["path_read"]["mean"] > rmax["path_randread"]}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = None
    out = {"model": a.model, "revision": prof.get("revision"), "code_commit": commit,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "receivers": R, "senders": {"edge": S_edge, "read": S_read}, "random_sender_sets_edge": rand_edge,
           "random_sender_sets_read": rand_read, "random_receiver_sets": rand_recv,
           "edge_moved_mean_top": [float(moved[l, h]) for l, h in S_edge],
           "overlap_edge_read": len(set(S_edge) & set(S_read)), "checks": checks, "summary": res,
           "random_max": rmax, "predictions": pred, "rows": rows, "minutes": (time.time() - t0) / 60}
    path = Path(a.out) if a.out else base / ("path_smoke.json" if a.smoke else "path.json")
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"predictions": pred, "path_edge": res["path_edge"], "path_read": res["path_read"],
                      "total_edge": res["total_edge"], "random_max": rmax}, indent=1))
    print("->", path)


if __name__ == "__main__":
    main()
