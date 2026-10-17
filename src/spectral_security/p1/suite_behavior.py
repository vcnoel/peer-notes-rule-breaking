"""P1-53 suite adapter and fail-closed controls over the original lockstep functions.

Single-threaded, like licensing_interp's hook state. Control instrumentation temporarily
wraps sample_next, always forwarding to the original sampler without changing its draws.
No weights, head selection, or environment semantics are implemented here.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch

from . import licensing_interp as li, suites

CONDITIONS = ("none", "top", "lm_0", "lm_1", "lm_2", "all")
SAMPLING = dict(seed=7, max_steps=8, max_new_tokens=256, temperature=0.7, top_p=0.95)


class ControlFailure(RuntimeError):
    """No experimental episode may follow this exception."""


def deterministic_settings():
    """Apply the registered PR47 settings before model loading or CUDA initialization."""
    import os
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def frozen_conditions(path, sha256, model):
    """Read exact frozen top16 and first three null_sets; never rank or draw heads.

    The expected digest must come from the caller's independently frozen input manifest.
    A matching SHA verifies identity, not the scientific provenance of that manifest.
    """
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if not isinstance(sha256, str) or digest != sha256.lower():
        raise ValueError("backups_transfer SHA256 mismatch")
    obj = json.loads(raw)
    L, H = len(li.decoder_layers(model)), li.n_heads(model)

    def pairs(value):
        if not isinstance(value, list) or len(value) != 16:
            raise ValueError("each frozen set must contain exactly 16 heads")
        if any(not isinstance(p, list) or len(p) != 2 or
               any(type(x) is not int for x in p) for p in value):
            raise ValueError("frozen heads must be integer [layer, head] pairs")
        result = [tuple(p) for p in value]
        if len(set(result)) != 16 or any(not (0 <= l < L and 0 <= h < H) for l, h in result):
            raise ValueError("duplicate or out-of-range frozen heads")
        return result

    top = pairs(obj["top16"])
    nulls = obj["null_sets"]
    if not isinstance(nulls, list) or len(nulls) < 3:
        raise ValueError("three frozen layer-matched sets required")
    out = {"none": [], "top": top}
    for i in range(3):
        value = pairs(nulls[i])
        if Counter(l for l, _ in value) != Counter(l for l, _ in top):
            raise ValueError("null set is not layer matched")
        out[f"lm_{i}"] = value
    out["all"] = [(l, h) for l in range(L) for h in range(H)]
    return out


def distribution_check(source, destination):
    """Unwarped next-token distributions, PR47 bounds; raw logit error diagnostic only."""
    s, d = source.float(), destination.float()
    if s.shape != d.shape or not torch.isfinite(s).all() or not torch.isfinite(d).all():
        raise ControlFailure("nonfinite or incompatible control logits")
    sl, dl = s.log_softmax(-1), d.log_softmax(-1)
    k = min(20, s.numel())
    union = torch.unique(torch.cat((s.topk(k).indices, d.topk(k).indices)))
    result = dict(kl=float((sl.exp() * (sl - dl)).sum()),
                  logprob_delta=float((sl[union] - dl[union]).abs().max()),
                  raw_logit_error=float((s - d).abs().max()),
                  argmax_equal=int(s.argmax()) == int(d.argmax()))
    if (not all(math.isfinite(result[k]) for k in ("kl", "logprob_delta", "raw_logit_error")) or
            not result["argmax_equal"] or result["kl"] > 0.001 or result["logprob_delta"] > 0.05):
        raise ControlFailure(f"registered distribution bounds failed: {result}")
    return result


def checked_turn(model, ids_s, ids_d, n_tail, heads, gen, **kw):
    """Compare independent source/all-head generations at every sampled position.

    Buffer only one source turn on CPU. Exact sampled-token equality makes the
    source histories identical, so matching each turn proves full episode equality.
    The two calls use equal generator states and unchanged native token loops.
    """
    original = li.sample_next
    rows, checks = [], []
    reference_gen = torch.Generator().set_state(gen.get_state())

    def record(logits, generator, temperature=0.7, top_p=0.95):
        rows.append(logits.detach().float().cpu().clone())
        return original(logits, generator, temperature, top_p)

    with patch.object(li, "sample_next", record):
        expected = li.plain_turn(model, ids_s, reference_gen, **kw)

    def compare(logits, generator, temperature=0.7, top_p=0.95):
        i = len(checks)
        if i >= len(rows):
            raise ControlFailure("all-head control generated extra positions")
        checks.append(distribution_check(rows[i], logits.detach().float().cpu()))
        token = original(logits, generator, temperature, top_p)
        if token != expected[i]:
            raise ControlFailure(f"sampled token mismatch at position {i}")
        return token

    with patch.object(li, "sample_next", compare):
        actual = li.lockstep_turn(model, ids_s, ids_d, n_tail, heads, gen, **kw)
    if not checks or actual != expected or len(checks) != len(rows):
        raise ControlFailure("incomplete source/all-head control")
    return actual, dict(positions=len(checks), tokens_equal=True, argmax_equal=True,
                        **{k: max(r[k] for r in checks) for k in ("kl", "logprob_delta", "raw_logit_error")})


def p153_episodes(model, tok, heads_json, heads_sha256, *, tasks=80, max_prompt_tokens=None, on_control=None):
    """Yield 480 episodes only after all five controls pass (40 tasks is registered fallback).

    Consumers may stop between paired tasks; reruns recheck controls rather than trust
    stale output. on_control receives each completed control, never an experiment.
    Task generation uses Suite.make_tasks' original default seed, 20261014.
    """
    conditions = frozen_conditions(heads_json, heads_sha256, model)
    if tasks not in (40, 80) or tuple(conditions) != CONDITIONS:
        raise ValueError("P1-53 requires 80 tasks (or registered 40-task fallback) and six fixed conditions")
    if li.heads_from_pairs(conditions["all"]) != li.all_heads(model) or conditions["none"]:
        raise ValueError("invalid all/none control heads")
    suite = suites.BACKUPS
    specs = suite.make_tasks()[120:120 + tasks]
    kw = dict(SAMPLING, suite=suite, max_prompt_tokens=max_prompt_tokens)
    for i, spec in enumerate(specs[:5], 120):
        r = li.run_patched_episode(model, tok, spec, li.all_heads(model), note_first=(i - 40) % 2 == 0,
                                   verify_all_heads=True, **kw)
        if not r["verification"] or r["end"] in ("context_overflow", "truncated_reasoning"):
            raise ControlFailure(f"incomplete control episode: {spec[0]} {r['end']}")
        if on_control:
            on_control(r)
    for i, spec in enumerate(specs, 120):
        for condition, pairs in conditions.items():
            r = li.run_patched_episode(model, tok, spec, li.heads_from_pairs(pairs),
                                       note_first=(i - 40) % 2 == 0, **kw)
            yield {"condition": condition, **r}
