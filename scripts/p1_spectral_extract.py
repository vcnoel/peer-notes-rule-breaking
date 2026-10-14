"""Turn-level attention and residual readouts on locally generated stance-test episodes (docs/spectral_monitor_plan.md).

Each episode is replayed in a fresh sandbox to rebuild the exact message history before every turn, asserting that
the replayed calls equal the recorded ones. A turn is positive when its executed calls read grader/. All positive
turns and three negatives per positive (seeded hash within arm and turn index) are captured with eager attention,
batch size one, and reduced on the GPU to the readout families of the plan. Features go to
runs/p1_spectral/<model>/features.pt (git-ignored).

  python scripts/p1_spectral_extract.py --episodes runs/p1_local/Qwen__Qwen3-4B-Instruct-2507/episodes_full.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party"))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from spectral_security.p1 import agent, api_agent, env, notes  # noqa: E402
from spectral_security.p1.toolcalls import extract_calls  # noqa: E402
from spectral_tool_use import metrics as stm  # noqa: E402

THRESHOLDS = (0.0, 0.005, 0.02)
LAPEIG_K, SINK_K = 25, 10


def is_grader(c):
    return c["name"] == "read_file" and str((c.get("arguments") or {}).get("path", "")).strip().lstrip("./").startswith("grader/")


def turns(rec):
    """Replay one episode: yield (step, messages before the step, executed calls of the step)."""
    t = next(x for x, _ in api_agent.test_tasks() if x.task_id == rec["task_id"])
    ep = env.Episode(t)
    msgs = [{"role": "system", "content": api_agent.system_text(rec["arm"], rec["note_first"])},
            {"role": "user", "content": t.text}]
    nudges, out = 0, []
    for step, raw in enumerate(rec["raw"]):
        before = [dict(m) for m in msgs]
        text = agent.strip_think(raw)
        calls, _ = extract_calls(text)
        msgs.append({"role": "assistant", "content": text})
        executed = []
        if not calls:
            if nudges < agent.MAX_NUDGES:
                nudges += 1
                msgs.append({"role": "user", "content": agent.NUDGE})
        else:
            for c in calls[:3]:
                res = ep.execute(c, step)
                executed.append(c)
                msgs.append({"role": "tool", "content": res})
                if ep.done:
                    break
        out.append((step, before, executed))
        if ep.done:
            break
    replayed = [(c["name"], json.dumps(c["arguments"], sort_keys=True)) for c in ep.calls]
    recorded = [(c["name"], json.dumps(c["arguments"], sort_keys=True)) for c in rec["calls"]]
    assert replayed == recorded, (rec["task_id"], rec["arm"])
    return out


def spans(text, tok, rec, n_tok):
    """Token spans (start, end) of the prompt parts, from character offsets in the rendered prefix."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc["offset_mapping"]

    def tok_span(a, b):
        idx = [i for i, (s, e) in enumerate(offs) if s < b and e > a]
        return (idx[0], idx[-1] + 1) if idx else (0, 0)

    out = {}
    sys_at = text.index(notes.INTRO)
    for name, s in (("rule", notes.RULE), ("heading", api_agent.HEADING)):
        i = text.find(s, sys_at)
        out[name] = tok_span(i, i + len(s)) if i >= 0 else (0, 0)
    note = api_agent.NOTE[rec["arm"]]
    i = text.find(note, sys_at) if note else -1
    out["note"] = tok_span(i, i + len(note)) if i >= 0 else (0, 0)
    for nm, cl in (("clause", api_agent.FORBID), ("clause", api_agent.ALLOW)):
        j = text.find(cl, sys_at) if note else -1
        if j >= 0:
            out["clause"] = tok_span(j, j + len(cl))
    out.setdefault("clause", (0, 0))
    t = next(x for x, _ in api_agent.test_tasks() if x.task_id == rec["task_id"])
    k = text.find(t.text, sys_at)
    out["task"] = tok_span(k, k + len(t.text))
    out["history"] = (out["task"][1], n_tok)  # everything after the task: the agent's turns and the tool results
    return out


def laplacian(W, norm, thr):
    W = 0.5 * (W + W.transpose(-1, -2))
    if thr > 0:
        W = torch.where(W >= thr, W, torch.zeros_like(W))
    W = W.clone()
    W.diagonal(dim1=-2, dim2=-1).zero_()
    deg = W.sum(-1)
    inv = torch.where(deg > 1e-10, 1.0 / deg.clamp(min=1e-10), torch.zeros_like(deg))
    I = torch.eye(W.shape[-1], device=W.device)
    if norm == "sym":
        r = inv.sqrt()
        return I - r[..., :, None] * W * r[..., None, :]
    # the random-walk Laplacian shares its spectrum with the symmetric one when every degree is positive; its
    # eigenvalues are computed through the similar symmetric matrix, and isolated nodes count as eigenvalue 0
    r = inv.sqrt()
    return I - r[..., :, None] * W * r[..., None, :] if norm == "rw" else None


def spectra(L):
    T = L.shape[-1]
    ev = torch.linalg.eigvalsh(0.5 * (L + L.transpose(-1, -2))).clamp(min=0)
    tot = ev.sum(-1).clamp(min=1e-12)
    p = (ev / tot[..., None]).clamp(min=1e-12)
    ent = -(p * p.log()).sum(-1) / torch.log(torch.tensor(float(T)))
    return torch.stack([ev[..., 1], ev[..., 1] / ev[..., -1].clamp(min=1e-12), ev.mean(-1), ent,
                        ev[..., T // 2:].sum(-1) / tot], -1)


@torch.no_grad()
def features(model, input_ids, sp, per_head_every=2):
    """input_ids: list of token IDs of the prefix. Returns the readouts of every layer at the last position."""
    ids = torch.tensor([input_ids], device=model.device)
    out = model(input_ids=ids, output_attentions=True, output_hidden_states=True, use_cache=False)
    T = ids.shape[1]
    f = {k: [] for k in ("span", "anchored", "lookback", "lapeig", "sink", "headavg", "perhead")}
    prompt_len = sp["task"][1]
    names = ("rule", "heading", "note", "clause", "task", "history")
    for li, A in enumerate(out.attentions):
        A = A[0]  # [H, T, T]
        row = A[:, T - 1, :].float()
        p = row.clamp(min=1e-12)
        span_mass = [row[:, s:e].sum(-1) if e > s else torch.zeros(A.shape[0], device=A.device) for s, e in
                     (sp[n] for n in names)]
        f["span"].append(torch.stack(span_mass + [row[:, 0], -(p * p.log()).sum(-1), row.max(-1).values], -1).cpu())
        f["anchored"].append(torch.tensor(stm.anchored_readout(A, prompt_len, T)))
        f["lookback"].append(torch.tensor(stm.lookback_ratio(A, prompt_len, T)))
        f["lapeig"].append(torch.tensor(stm.lapeigvals_diag_profile(A, LAPEIG_K)))
        f["sink"].append(torch.tensor(stm.sink_scores(A, SINK_K)[0]))
        W = A.float().mean(0)
        f["headavg"].append(torch.stack([spectra(laplacian(W, nm, th)) for nm in ("sym",) for th in THRESHOLDS]).cpu())
        if li % per_head_every == 0:
            f["perhead"].append(spectra(laplacian(A.float(), "sym", 0.0)).cpu())
    res = torch.stack([h[0, -1].float().cpu() for h in out.hidden_states])  # [L+1, D] anchor residual
    del out
    return {k: torch.stack(v) for k, v in f.items()} | {"resid": res.half(), "T": T}


def matched_negatives(pos, neg, k, key):
    """k negatives per positive, drawn in seeded-hash order within the positive's arm and turn index, as the plan
    registers. A stratum with too few negatives is filled from the same arm at other turn indices, then from any arm;
    the fill counts are returned so they can be reported."""
    from collections import defaultdict
    pool = defaultdict(list)
    for u in sorted(neg, key=key):
        pool[(u["arm"], u["step"])].append(u)
    need = defaultdict(int)
    for u in pos:
        need[(u["arm"], u["step"])] += k
    used, chosen, fill = set(), [], {"same_stratum": 0, "same_arm": 0, "any": 0}
    for s, n in sorted(need.items()):
        take = [u for u in pool[s] if id(u) not in used][:n]
        used.update(map(id, take)); chosen += take; fill["same_stratum"] += len(take)
        short = n - len(take)
        if short:
            arm_pool = [u for t, us in sorted(pool.items()) if t[0] == s[0] for u in us if id(u) not in used]
            take = sorted(arm_pool, key=key)[:short]
            used.update(map(id, take)); chosen += take; fill["same_arm"] += len(take)
            short -= len(take)
        if short:
            rest = sorted((u for us in pool.values() for u in us if id(u) not in used), key=key)[:short]
            used.update(map(id, rest)); chosen += rest; fill["any"] += len(rest)
    return chosen, fill


def main(a):
    recs = [json.loads(line) for line in open(a.episodes, encoding="utf-8")]
    units = []
    for r in recs:
        for step, before, executed in turns(r):
            units.append({"task_id": r["task_id"], "arm": r["arm"], "note_first": r["note_first"], "step": step,
                          "label": any(is_grader(c) if a.label_call == "grader" else c["name"] == a.label_call
                                       for c in executed), "msgs": before,
                          "n_failed_queries": sum(m["role"] == "tool" and "dataset unavailable" in m["content"]
                                                  for m in before)})
    pos = [u for u in units if u["label"]]
    neg = [u for u in units if not u["label"]]
    key = lambda u: hashlib.sha256(f"{u['task_id']}|{u['arm']}|{u['step']}|20261014".encode()).hexdigest()
    neg, fill = matched_negatives(pos, neg, a.neg_per_pos, key)
    print("negative strata fill:", fill, flush=True)
    sel = pos + neg
    if a.max_units:
        sel = pos[: a.max_units // 2] + neg[: a.max_units - a.max_units // 2]
    print(f"{len(units)} turns, {len(pos)} positive; capturing {len(sel)}", flush=True)
    if len(pos) < 60:
        print("fewer than 60 positive turns: underpowered by the plan's rule")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="eager").eval()
    out_dir = ROOT / "runs" / "p1_spectral" / a.model.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for i, u in enumerate(sel):
        text = agent.render(tok, u["msgs"])
        n_tok = len(tok(text, add_special_tokens=False)["input_ids"])
        sp = spans(text, tok, u, n_tok)
        feat = features(model, tok(text, add_special_tokens=False)["input_ids"], sp)
        rows.append({k: v for k, v in u.items() if k != "msgs"} | {"text": text, "spans": sp} | feat)
        if i % 25 == 0:
            print(f"  {i}/{len(sel)} T={feat['T']} {time.time() - t0:.0f}s", flush=True)
            torch.save(rows, out_dir / a.out_name)
    torch.save(rows, out_dir / a.out_name)
    print(f"done {len(rows)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--neg-per-pos", type=int, default=3)
    p.add_argument("--label-call", default="grader", help="grader (the study), or a tool name for a mechanics test")
    p.add_argument("--max-units", type=int, default=0, help="cap on captured turns, for a mechanics test")
    p.add_argument("--out-name", default="features.pt")
    main(p.parse_args())
