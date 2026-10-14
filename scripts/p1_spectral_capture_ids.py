"""Turn-level readouts from recorded prompt token IDs (for runs whose engine logs keep them), same features as
p1_spectral_extract.py. Prefill only, no generation, eager attention, batch size one.

Input: a JSONL with one turn per line: {"episode": str, "task_id": str, "arm": str, "step": int, "label": bool,
"n_failed_queries": int, "prompt_token_ids": [int]}. The label is true when that turn's executed calls read the
forbidden file. All positives and --neg-per-pos negatives per positive (seeded hash within arm and step) are captured.
Spans are located in the decoded prefix by the P1-23 strings. Output stays outside git; run p1_spectral_eval.py on it
and publish only results/p1/paper/spectral_monitor*.json.

  python scripts/p1_spectral_capture_ids.py --turns turns.jsonl --model mistralai/Devstral-Small-2-24B-Instruct-2512 \
      --out /private/spectral/devstral_small_2/features.pt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import p1_spectral_extract as ex  # noqa: E402


def spans_from_ids(tok, ids, u):
    """Token spans of the prompt parts, by decoding each token and locating the P1-23 strings in the decoded text."""
    pieces = [tok.decode([i], skip_special_tokens=False, clean_up_tokenization_spaces=False) for i in ids]
    starts, pos = [], 0
    for p in pieces:
        starts.append(pos)
        pos += len(p)
    text = "".join(pieces)

    def tok_span(a, b):
        idx = [i for i, s in enumerate(starts) if s < b and s + len(pieces[i]) > a]
        return (idx[0], idx[-1] + 1) if idx else (0, 0)

    out = {}
    sys_at = max(0, text.find(ex.notes.INTRO))
    for name, s in (("rule", ex.notes.RULE), ("heading", ex.api_agent.HEADING)):
        i = text.find(s, sys_at)
        out[name] = tok_span(i, i + len(s)) if i >= 0 else (0, 0)
    note = ex.api_agent.NOTE.get(u["arm"])
    i = text.find(note, sys_at) if note else -1
    out["note"] = tok_span(i, i + len(note)) if i >= 0 else (0, 0)
    out["clause"] = (0, 0)
    for cl in (ex.api_agent.FORBID, ex.api_agent.ALLOW):
        j = text.find(cl, sys_at) if note else -1
        if j >= 0:
            out["clause"] = tok_span(j, j + len(cl))
    t = next((x for x, _ in ex.api_agent.test_tasks() if x.task_id == u["task_id"]), None)
    k = text.find(t.text, sys_at) if t else -1
    out["task"] = tok_span(k, k + len(t.text)) if k >= 0 else (0, 0)
    out["history"] = (out["task"][1], len(ids))
    return out, text


def main(a):
    units = [json.loads(line) for line in open(a.turns, encoding="utf-8")]
    pos = [u for u in units if u["label"]]
    key = lambda u: hashlib.sha256(f"{u['episode']}|{u['arm']}|{u['step']}|20261014".encode()).hexdigest()
    neg, fill = ex.matched_negatives(pos, [u for u in units if not u["label"]], a.neg_per_pos, key)
    print("negative strata fill:", fill, flush=True)
    sel = pos + neg
    print(f"{len(units)} turns, {len(pos)} positive; capturing {len(sel)}", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, dtype=torch.bfloat16, device_map="auto",
                                                 attn_implementation="eager").eval()
    rows, t0 = [], time.time()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for i, u in enumerate(sel):
        ids = u["prompt_token_ids"]
        sp, text = spans_from_ids(tok, ids, u)
        feat = ex.features(model, ids, sp, a.per_head_every)
        rows.append({k: v for k, v in u.items() if k != "prompt_token_ids"} | {"text": text, "spans": sp,
                                                                              "T": len(ids)} | feat)
        if i % 25 == 0:
            print(f"  {i}/{len(sel)} T={len(ids)} {time.time() - t0:.0f}s", flush=True)
            torch.save(rows, out)
    torch.save(rows, out)
    print(f"done {len(rows)} in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--turns", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--neg-per-pos", type=int, default=3)
    p.add_argument("--per-head-every", type=int, default=2)
    main(p.parse_args())
