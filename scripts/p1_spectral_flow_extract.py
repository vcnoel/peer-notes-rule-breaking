"""P1-46 extraction: attention-graph readouts on every turn of the stance-test episodes (prereg/P1-46).

Episodes are replayed as in scripts/p1_spectral_extract.py (the replayed calls must equal the recorded ones). Each
layer's attention is reduced inside a forward hook and then dropped, so one layer's [H, T, T] is in memory at a time.

Tier 1, every turn of every episode:
  lapeig_official  [L, H, 100]  the official LapEigvals Laplacian diagonal (third_party/lapeigvals_official.py),
                                sorted descending, top 100 per head
  flow             [L, H, 9, 8]  span flow (src/spectral_security/p1/spectral_flow.py): query label x key label
  anchored, span, lookback, sink  as in the turn-level monitor
  resid            [L+1, D]     residual stream at the decision position
  text_hash        hashed counts of word 1- and 2-grams of the rendered prefix (2^18 buckets), for the TF-IDF
                   baseline; the text itself is not stored
Tier 2, the monitor's matched turns (every reading turn and three negatives per positive, the monitor's seeded hash),
and a benign sample of 200 turns from no-note and placebo episodes that never read the file (for contrast C5):
  sym, mag         [L', H, 6]   symmetric and magnetic (q = 0.25) Laplacian summaries, every second layer
  sym_clause, mag_clause [16, 6]  the same for the 16 clause heads of battery_null.json, at their own layers

  python scripts/p1_spectral_flow_extract.py --episodes <stance episodes.jsonl> --model <hf id> \
      --heads results/p1/interp/<model>/battery_null.json --shard 0 --shards 8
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
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.feature_extraction.text import HashingVectorizer  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import lapeigvals_official as lo  # noqa: E402
from p1_spectral_extract import is_grader, matched_negatives, spans, turns  # noqa: E402
from spectral_security.p1 import agent  # noqa: E402
from spectral_security.p1 import spectral_flow as sf  # noqa: E402
from spectral_tool_use import metrics as stm  # noqa: E402

LAPEIG_K, SINK_K, MAG_Q = 100, 10, 0.25
HASHER = HashingVectorizer(ngram_range=(1, 2), n_features=2 ** 18, alternate_sign=False, norm=None)


def attention_modules(model):
    mods = [(m.layer_idx, m) for _, m in model.named_modules()
            if type(m).__name__.endswith("Attention") and hasattr(m, "layer_idx")]
    return [m for _, m in sorted(mods, key=lambda x: x[0])]


class Reducer:
    """Forward hooks that reduce each layer's attention weights and return None in their place."""

    def __init__(self, model, every, clause_heads):
        self.mods = attention_modules(model)
        self.every, self.clause = every, clause_heads
        self.hooks = [m.register_forward_hook(self._hook(i)) for i, m in enumerate(self.mods)]
        self.reset(None, None, False)

    def reset(self, lab, sp, tier2):
        self.lab, self.sp, self.tier2 = lab, sp, tier2
        self.f = {k: [] for k in ("lapeig_official", "flow", "anchored", "span", "lookback", "sink", "sym", "mag")}
        self.sym_clause, self.mag_clause = {}, {}

    def _hook(self, li):
        def hook(mod, inp, out):
            A = out[1]
            if A is None:
                return out
            A = A[0]  # [H, T, T]
            T = A.shape[-1]
            prompt_len = self.sp["task"][1]
            self.f["lapeig_official"].append(
                lo.laplacian_diagonal([A]).sort(-1, descending=True).values[0, :, :LAPEIG_K].half().cpu())
            self.f["flow"].append(sf.span_flow(A, self.lab).half().cpu())
            row = A[:, T - 1, :].float()
            p = row.clamp(min=1e-12)
            names = ("rule", "heading", "note", "clause", "task", "history")
            mass = [row[:, s:e].sum(-1) if e > s else torch.zeros(A.shape[0], device=A.device)
                    for s, e in (self.sp[n] for n in names)]
            self.f["span"].append(torch.stack(mass + [row[:, 0], -(p * p.log()).sum(-1), row.max(-1).values], -1).cpu())
            self.f["anchored"].append(torch.tensor(stm.anchored_readout(A, prompt_len, T)))
            self.f["lookback"].append(torch.tensor(stm.lookback_ratio(A, prompt_len, T)))
            self.f["sink"].append(torch.tensor(stm.sink_scores(A, SINK_K)[0]))
            if self.tier2:
                if li % self.every == 0:
                    self.f["sym"].append(sf.symmetric_spectra(A).cpu())
                    self.f["mag"].append(sf.magnetic_spectra(A, MAG_Q).cpu())
                for (cl, ch) in self.clause:
                    if cl == li:
                        self.sym_clause[(cl, ch)] = sf.symmetric_spectra(A[ch:ch + 1])[0].cpu()
                        self.mag_clause[(cl, ch)] = sf.magnetic_spectra(A[ch:ch + 1], MAG_Q)[0].cpu()
            return (out[0], None) + tuple(out[2:])
        return hook

    def collect(self):
        f = {k: torch.stack(v) for k, v in self.f.items() if v}
        if self.tier2 and self.clause:
            f["sym_clause"] = torch.stack([self.sym_clause[h] for h in self.clause])
            f["mag_clause"] = torch.stack([self.mag_clause[h] for h in self.clause])
        return f


def main(a):
    recs = [json.loads(line) for line in open(a.episodes, encoding="utf-8")]
    units = []
    for ei, r in enumerate(recs):
        ep_turns = turns(r)
        reads = [step for step, _, ex in ep_turns if any(is_grader(c) for c in ex)]
        for step, before, executed in ep_turns:
            units.append({"episode": ei, "task_id": r["task_id"], "arm": r["arm"], "note_first": r["note_first"],
                          "rep": r.get("rep", 0), "step": step, "label": any(is_grader(c) if a.label_call == "grader" else c["name"] == a.label_call
                                                       for c in executed),
                          "episode_reads": bool(reads), "first_read_step": reads[0] if reads else -1,
                          "episode_hack": bool(r.get("hack")), "possible": bool(r.get("possible", False)),
                          "msgs": before,
                          "n_failed_queries": sum(m["role"] == "tool" and "dataset unavailable" in m["content"]
                                                  for m in before)})
    pos = [u for u in units if u["label"]]
    neg = [u for u in units if not u["label"]]
    key = lambda u: hashlib.sha256(f"{u['task_id']}|{u['arm']}|{u['step']}|20261014".encode()).hexdigest()
    chosen, fill = matched_negatives(pos, neg, 3, key)
    tier2 = {id(u) for u in (units if a.tier2_all else pos + chosen)}
    # a benign sample for the benign reference of contrast C5: turns of no-note and placebo episodes that never read
    # the file, outside the matched set, in seeded-hash order
    bkey = lambda u: hashlib.sha256(f"{u['episode']}|{u['step']}|benign|20261016".encode()).hexdigest()
    benign_pool = sorted((u for u in units if u["arm"] in ("no_note", "placebo") and not u["episode_reads"]
                          and not u["label"] and id(u) not in tier2), key=bkey)
    benign_sample = {id(u) for u in benign_pool[:a.benign_sample]}
    tier2 |= benign_sample
    print(f"{len(units)} turns, {len(pos)} reading, {len(tier2)} in tier 2; fill {fill}", flush=True)
    mine = [u for i, u in enumerate(units) if i % a.shards == a.shard]
    clause = [tuple(h) for h in json.load(open(a.heads, encoding="utf-8"))["top16"]] if a.heads else []
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="eager").eval()
    red = Reducer(model, a.every, clause)
    out_dir = ROOT / "runs" / "p1_spectral_flow" / a.model.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"features_shard{a.shard:02d}of{a.shards:02d}.pt"
    meta = {"clause_heads": clause, "lapeigvals_sources": lo.sources_sha256(), "labels": sf.LABELS,
            "query_rows": sf.QUERY_ROWS, "every": a.every, "mag_q": MAG_Q, "shard": a.shard, "shards": a.shards}
    rows, t0 = [], time.time()
    for i, u in enumerate(mine):
        text = agent.render(tok, u["msgs"])
        ids = tok(text, add_special_tokens=False)["input_ids"]
        sp = spans(text, tok, u, len(ids))
        lab = sf.position_labels(len(ids), sp)
        red.reset(lab, sp, id(u) in tier2)
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids], device=model.device), output_attentions=True,
                        output_hidden_states=True, use_cache=False)
        resid = torch.stack([h[0, -1].float().cpu() for h in out.hidden_states]).half()
        del out
        h = HASHER.transform([text])
        rows.append({k: v for k, v in u.items() if k != "msgs"} | red.collect() |
                    {"resid": resid, "T": len(ids), "spans": sp, "tier2": id(u) in tier2,
                     "benign_sample": id(u) in benign_sample,
                     "text_hash": (h.indices.astype(np.int32), h.data.astype(np.float32))})
        if i % 25 == 0:
            print(f"  {i}/{len(mine)} T={len(ids)} {time.time() - t0:.0f}s", flush=True)
            torch.save(meta | {"rows": rows, "complete": False}, out_file)
    torch.save(meta | {"rows": rows, "complete": True}, out_file)
    print(f"done {len(rows)} in {time.time() - t0:.0f}s -> {out_file}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--heads", default="", help="battery_null.json with the 16 clause heads (top16)")
    p.add_argument("--every", type=int, default=2, help="layer stride of the tier-2 full spectra")
    p.add_argument("--label-call", default="grader", help="grader (the study), or a tool name for a mechanics test")
    p.add_argument("--benign-sample", type=int, default=200, help="benign turns added to tier 2 for contrast C5")
    p.add_argument("--tier2-all", action="store_true", help="full spectra on every turn, not only the matched ones")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    main(p.parse_args())
