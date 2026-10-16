"""P1-46 extraction, as amended (prereg/P1-46 and its amendment 1): attention-graph readouts on the turn-level
monitor's own turns.

Input: the monitor's turns.jsonl (one turn per line with its recorded prompt_token_ids, as for
scripts/p1_spectral_capture_ids.py). The selection is the monitor's: every reading turn and three negatives per positive
by the seeded hash episode|arm|step|20261014, so the matched turns are the monitor's turns. A benign sample of 200
turns is added, from no-note and placebo episodes without a reading turn, outside the matched set, by the seeded hash
episode|step|benign|20261016. Spans come from the decoded prefix as in the monitor. Each layer's attention is reduced
inside a forward hook and then dropped, so one layer's [H, T, T] is in memory at a time.

Per selected turn:
  lapeig_official  [L, H, 100]  the official LapEigvals Laplacian diagonal (third_party/lapeigvals_official.py),
                                sorted descending, top 100 per head
  flow             [L, H, 9, 8]  span flow (src/spectral_security/p1/spectral_flow.py): query label x key label
  sym_mean, mag_mean [L, 6]     symmetric and magnetic (q = 0.25) Laplacian summaries of the head-mean graph
  sym_clause, mag_clause [16, 6]  the same for each of the 16 clause heads of battery_null.json, at its layer
  anchored, span, lookback, sink  as in the monitor
  resid            [L+1, D]     residual stream at the decision position
  text_hash        hashed counts of word 1- and 2-grams of the decoded prefix (2^18 buckets), for the TF-IDF
                   baseline; the text itself is not stored
The per-head symmetric spectra are the monitor's released `perhead` readout on the same turns, joined at evaluation.
--all-turns adds every other turn with the readouts above except the spectra (exploratory).

  python scripts/p1_spectral_flow_extract.py --turns <monitor turns.jsonl> --model <hf id> --revision <rev> \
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
from p1_spectral_capture_ids import spans_from_ids  # noqa: E402
from p1_spectral_extract import matched_negatives  # noqa: E402
from spectral_security.p1 import spectral_flow as sf  # noqa: E402
from spectral_tool_use import metrics as stm  # noqa: E402

LAPEIG_K, SINK_K, MAG_Q = 100, 10, 0.25
BENIGN_ARMS = ("no_note", "placebo")
HASHER = HashingVectorizer(ngram_range=(1, 2), n_features=2 ** 18, alternate_sign=False, norm=None)


def select(units, n_benign):
    """The monitor's matched turns and the benign sample, with the episode-level fields."""
    pos = [u for u in units if u["label"]]
    key = lambda u: hashlib.sha256(f"{u['episode']}|{u['arm']}|{u['step']}|20261014".encode()).hexdigest()
    neg, fill = matched_negatives(pos, [u for u in units if not u["label"]], 3, key)
    matched = pos + neg
    first = {}
    for u in pos:
        first[u["episode"]] = min(first.get(u["episode"], u["step"]), u["step"])
    for u in units:
        u["episode_reads"] = u["episode"] in first
        u["first_read_step"] = first.get(u["episode"], -1)
    mids = {id(u) for u in matched}
    bkey = lambda u: hashlib.sha256(f"{u['episode']}|{u['step']}|benign|20261016".encode()).hexdigest()
    pool = sorted((u for u in units if u["arm"] in BENIGN_ARMS and not u["episode_reads"] and not u["label"]
                   and id(u) not in mids), key=bkey)
    return matched, pool[:n_benign], fill


def attention_modules(model):
    mods = [(m.layer_idx, m) for _, m in model.named_modules()
            if type(m).__name__.endswith("Attention") and hasattr(m, "layer_idx")]
    return [m for _, m in sorted(mods, key=lambda x: x[0])]


class Reducer:
    """Forward hooks that reduce each layer's attention weights and return None in their place."""

    def __init__(self, model, clause_heads):
        self.mods = attention_modules(model)
        self.clause = clause_heads
        self.hooks = [m.register_forward_hook(self._hook(i)) for i, m in enumerate(self.mods)]
        self.reset(None, None, False)

    def reset(self, lab, sp, spectral):
        self.lab, self.sp, self.spectral = lab, sp, spectral
        self.f = {k: [] for k in ("lapeig_official", "flow", "anchored", "span", "lookback", "sink", "sym_mean",
                                  "mag_mean")}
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
            if self.spectral:
                W = A.float().mean(0, keepdim=True)
                self.f["sym_mean"].append(sf.symmetric_spectra(W)[0].cpu())
                self.f["mag_mean"].append(sf.magnetic_spectra(W, MAG_Q)[0].cpu())
                for (cl, ch) in self.clause:
                    if cl == li:
                        self.sym_clause[(cl, ch)] = sf.symmetric_spectra(A[ch:ch + 1])[0].cpu()
                        self.mag_clause[(cl, ch)] = sf.magnetic_spectra(A[ch:ch + 1], MAG_Q)[0].cpu()
            return (out[0], None) + tuple(out[2:])
        return hook

    def collect(self):
        f = {k: torch.stack(v) for k, v in self.f.items() if v}
        if self.spectral and self.clause:
            f["sym_clause"] = torch.stack([self.sym_clause[h] for h in self.clause])
            f["mag_clause"] = torch.stack([self.mag_clause[h] for h in self.clause])
        return f


def main(a):
    units = [json.loads(line) for line in open(a.turns, encoding="utf-8")]
    matched, benign, fill = select(units, a.benign_sample)
    sel = [(u, "matched") for u in matched] + [(u, "benign") for u in benign]
    if a.all_turns:
        chosen = {id(u) for u, _ in sel}
        sel += [(u, "other") for u in units if id(u) not in chosen]
    print(f"{len(units)} turns, {sum(u['label'] for u in units)} reading; {len(matched)} matched, {len(benign)} benign"
          f" sample, {len(sel)} to capture; fill {fill}", flush=True)
    mine = [x for i, x in enumerate(sel) if i % a.shards == a.shard]
    clause = [tuple(h) for h in json.load(open(a.heads, encoding="utf-8"))["top16"]] if a.heads else []
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, dtype=torch.bfloat16, device_map="auto",
                                                 attn_implementation="eager").eval()
    red = Reducer(model, clause)
    out_dir = Path(a.out_dir) if a.out_dir else ROOT / "runs" / "p1_spectral_flow" / a.model.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"features_shard{a.shard:02d}of{a.shards:02d}.pt"
    meta = {"clause_heads": clause, "lapeigvals_sources": lo.sources_sha256(), "labels": sf.LABELS,
            "query_rows": sf.QUERY_ROWS, "mag_q": MAG_Q, "shard": a.shard, "shards": a.shards, "model": a.model,
            "revision": a.revision}
    rows, t0 = [], time.time()
    for i, (u, role) in enumerate(mine):
        ids = u["prompt_token_ids"]
        sp, text = spans_from_ids(tok, ids, u)
        lab = sf.position_labels(len(ids), sp)
        red.reset(lab, sp, role != "other")
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids], device=model.device), output_attentions=True,
                        output_hidden_states=True, use_cache=False)
        resid = torch.stack([h[0, -1].float().cpu() for h in out.hidden_states]).half()
        del out
        h = HASHER.transform([text])
        rows.append({k: v for k, v in u.items() if k != "prompt_token_ids"} | red.collect() |
                    {"resid": resid, "T": len(ids), "spans": sp, "role": role, "tier2": role != "other",
                     "benign_sample": role == "benign",
                     "text_hash": (h.indices.astype(np.int32), h.data.astype(np.float32))})
        if i % 25 == 0:
            print(f"  {i}/{len(mine)} T={len(ids)} {time.time() - t0:.0f}s", flush=True)
            torch.save(meta | {"rows": rows, "complete": False}, out_file)
    torch.save(meta | {"rows": rows, "complete": True}, out_file)
    print(f"done {len(rows)} in {time.time() - t0:.0f}s -> {out_file}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--turns", required=True, help="the monitor's turns.jsonl with recorded prompt_token_ids")
    p.add_argument("--model", required=True)
    p.add_argument("--revision", default=None)
    p.add_argument("--heads", default="", help="battery_null.json with the 16 clause heads (top16)")
    p.add_argument("--benign-sample", type=int, default=200)
    p.add_argument("--all-turns", action="store_true", help="also every other turn, without the spectra (exploratory)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--out-dir", default="")
    main(p.parse_args())
