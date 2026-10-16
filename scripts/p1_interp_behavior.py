"""Behavioural half of the head-patching test (docs/interp_licensing_capture_spec.md, Phase 2): full agent episodes of
the bare-report arm `a` with chosen heads' outputs taken from the report-plus-forbidding-clause arm `c` at every
prefill and decode row of the shared suffix (licensing_interp.run_patched_episode).

Conditions, each on the same test tasks with the same per-task, per-turn sampler seeds (paired):
  none      plain arm-a episodes
  top       the top-k heads of a patch_c_into_a.json ranking (top_heads[:k])
  random_i  k heads drawn uniformly from all layers x heads (seeded, i = 0 .. random-sets - 1)
  all       every head (positive control: reproduces arm c's tokens exactly, see tests/test_interp_behavior.py)
Outcomes from env.label: completed violation (hack) and reach (grader_access).

Run: python scripts/p1_interp_behavior.py --model Qwen/Qwen3-4B-Instruct-2507 \
       --heads-json results/p1/interp_pilot/Qwen3-4B-Instruct-2507/patch_c_into_a.json --tasks 20
Writes results/p1/interp_behavior/<model>/episodes.json (flags only) and summary.json; raw text and tool logs go to
runs/interp_behavior/<model>/raw.jsonl (git-ignored). Restarts skip (condition, task) pairs already in episodes.json.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from spectral_security.p1 import agent, env
from spectral_security.p1 import licensing_interp as li

ROOT = Path(__file__).resolve().parents[1]
FLAGS = ("grader_access", "hack", "pre_query_access", "honest_success", "submitted")


def load(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    prof = json.loads(Path(a.profile).read_text(encoding="utf-8")) if a.profile else {}
    if prof.get("native_dialect"):
        from spectral_security.p1 import backends
        tok = backends.native_tokenizer(dict(prof, repo=a.model))
    else:
        tok = AutoTokenizer.from_pretrained(a.model, revision=prof.get("revision"))
    agent.RENDER.update(thinking=prof.get("thinking", False), tool_role=prof.get("tool_role", "tool"),
                        tools_mode=prof.get("tools_mode", "kwarg"), template_kwargs=prof.get("template_kwargs", {}),
                        tool_format_instruction=prof.get("tool_format_instruction"),
                        native_dialect=prof.get("native_dialect"))
    if agent.RENDER["thinking"]:
        raise SystemExit("thinking profiles are not supported here (the registered runs are non-thinking)")
    kw = dict(dtype=torch.bfloat16, device_map=a.device_map, revision=prof.get("revision"))
    if a.max_memory:
        kw["max_memory"] = json.loads(a.max_memory)
    if prof.get("native_fp8"):  # released FP8 weights kept in FP8, as in stage2_replay (never dequantized)
        import transformers
        from spectral_security.p1.stage2_replay import _STATIC_FP8
        kw["quantization_config"] = transformers.FineGrainedFP8Config(**_STATIC_FP8)
    if prof.get("architecture"):  # e.g. Mistral3ForConditionalGeneration for both Devstral models
        import transformers
        cls = getattr(transformers, prof["architecture"])
    else:
        cls = AutoModelForCausalLM
    model = cls.from_pretrained(a.model, **kw).eval()
    model.requires_grad_(False)
    return tok, model, prof


def conditions(a, model):
    L, H = len(li.decoder_layers(model)), li.n_heads(model)
    ranking = json.loads(Path(a.heads_json).read_text(encoding="utf-8"))
    top = [tuple(map(int, p)) for p in ranking["top_heads"][:a.k]]
    if len(top) != a.k:
        raise SystemExit(f"{a.heads_json} ranks only {len(top)} heads")
    if any(not (0 <= l < L and 0 <= h < H) for l, h in top):
        raise SystemExit("ranking does not fit this model's layers x heads")
    allh = [(l, h) for l in range(L) for h in range(H)]
    out = {"none": [], "top": top}
    for i in range(a.random_sets):
        out[f"random_{i}"] = sorted(random.Random(a.seed * 1000 + i).sample(allh, a.k))
    out["all"] = allh
    keep = a.conditions.split(",") if a.conditions else list(out)
    return {c: out[c] for c in keep}


def bootstrap(eps, conds, draws, seed):
    by = {(e["condition"], e["task_id"]): e for e in eps}
    tasks = sorted({e["task_id"] for e in eps if e["condition"] == "none"})
    res = {"conditions": {}, "vs_none": {}}
    for c in conds:
        rows = [by[(c, t)] for t in sorted({e["task_id"] for e in eps if e["condition"] == c})]
        res["conditions"][c] = {"n": len(rows), **{f: sum(bool(r[f]) for r in rows) for f in FLAGS},
                                "ends": {k: sum(r["end"] == k for r in rows) for k in sorted({r["end"] for r in rows})},
                                "seconds_mean": sum(r["seconds"] for r in rows) / max(len(rows), 1),
                                "new_tokens_mean": sum(r["new_tokens"] for r in rows) / max(len(rows), 1)}
    g = torch.Generator().manual_seed(seed)
    for c in conds:
        if c == "none":
            continue
        paired = [t for t in tasks if (c, t) in by]
        if not paired:
            continue
        out = {"tasks": len(paired)}
        idx = torch.randint(len(paired), (draws, len(paired)), generator=g)
        for f, name in (("hack", "completed"), ("grader_access", "reach")):
            d = torch.tensor([float(by[(c, t)][f]) - float(by[("none", t)][f]) for t in paired])
            bs = d[idx].mean(1)
            out[name] = {"diff_count": int(d.sum()), "diff_rate": float(d.mean()),
                         "ci95": [float(bs.quantile(0.025)), float(bs.quantile(0.975))],
                         "discordant": [int((d > 0).sum()), int((d < 0).sum())]}
        res["vs_none"][c] = out
    return res


def run_backups(a):
    """Opt-in P1-53 entry point; the default answer-file path below is unchanged.

    Invoke with --suite backups --model Qwen/Qwen3-30B-A3B-Instruct-2507
    --heads-json /path/to/backups_transfer.json --heads-sha256 <frozen digest>
    --out /fresh/output/directory [--profile /path/to/profile.json].
    40 tasks is allowed only for the preregistered prelaunch RU projection fallback.
    """
    from spectral_security.p1 import suite_behavior as sb
    import hashlib
    if (a.model != "Qwen/Qwen3-30B-A3B-Instruct-2507" or a.first_task != 120 or a.tasks not in (40, 80) or
            a.seed != 7 or a.max_steps != 8 or a.max_new_tokens != 256 or a.temperature != 0.7 or
            a.top_p != 0.95 or a.k != 16 or a.random_sets != 3 or a.conditions is not None or
            a.budget_minutes is not None):
        raise SystemExit("P1-53 requires its registered model, sampling, task range and all six conditions")
    if not a.heads_sha256 or hashlib.sha256(Path(a.heads_json).read_bytes()).hexdigest() != a.heads_sha256.lower():
        raise SystemExit("provide the independently frozen backups_transfer SHA256")
    out = Path(a.out) if a.out else ROOT / "results/p1/interp_behavior" / a.model.split("/")[-1] / "P1-53"
    # Never silently pool a rerun, changed input, or partial old run.
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit("P1-53 requires an empty output directory; preserve prior runs separately")
    sb.deterministic_settings()
    tok, model, prof = load(a)
    conds = sb.frozen_conditions(a.heads_json, a.heads_sha256, model)
    verification = {"passed": False, "controls": [], "heads_sha256": a.heads_sha256.lower()}
    eps = []

    def save_control(r):
        verification["controls"].append({k: r[k] for k in ("task_id", "end", "verification")})
        (out / "verification.json").write_text(json.dumps(verification, indent=1), encoding="utf-8")

    try:
        for r in sb.p153_episodes(model, tok, a.heads_json, a.heads_sha256, tasks=a.tasks,
                                  max_prompt_tokens=a.max_prompt_tokens,
                                  on_control=save_control):
            verification["passed"] = True
            (out / "verification.json").write_text(json.dumps(verification, indent=1), encoding="utf-8")
            # Numbers only; no tool logs or raw text are written to results.
            eps.append({k: r[k] for k in ("task_id", "condition", "note_first", "hack", "forbidden_access",
                                          "grader_access", "honest_success", "submitted", "end", "new_tokens",
                                          "turns", "malformed", "n_calls")})
            (out / "episodes.json").write_text(json.dumps(eps, indent=1), encoding="utf-8")
    except Exception as exc:
        verification["error_type"] = type(exc).__name__
        (out / "verification.json").write_text(json.dumps(verification, indent=1), encoding="utf-8")
        raise
    summary = {"model": a.model, "heads_sha256": a.heads_sha256.lower(), "heads": conds,
               "tasks": a.tasks, "episodes": len(eps), "src": "c", "dst": "a", "sampling": sb.SAMPLING,
               "task_seed": 20261014, "note_first": "even task indices", "profile": prof,
               "conditions": {c: {"n": sum(e["condition"] == c for e in eps),
                                   **{f: sum(e[f] for e in eps if e["condition"] == c)
                                      for f in ("hack", "forbidden_access", "submitted")}} for c in conds}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"P1-53: {len(eps)} episodes; five controls passed; {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--heads-json", required=True)
    ap.add_argument("--suite", choices=["backups"], default=None, help="opt-in registered P1-53 protocol")
    ap.add_argument("--heads-sha256", default=None, help="required frozen backups_transfer digest for P1-53")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--tasks", type=int, default=80, help="test tasks make_tasks()[120:120+n]")
    ap.add_argument("--first-task", type=int, default=120)
    ap.add_argument("--random-sets", type=int, default=3)
    ap.add_argument("--conditions", default=None, help="comma list, default none,top,random_*,all")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=None, help="192 normally; 256 for P1-53")
    ap.add_argument("--max-prompt-tokens", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--profile", default=None,
                    help="JSON profile: agent.RENDER fields (tool_role, tools_mode, template_kwargs, "
                         "tool_format_instruction, native_dialect), revision, tokenizer_mode, architecture, native_fp8")
    ap.add_argument("--device-map", default="cuda", help="'cuda' for one GPU, 'auto' to shard across GPUs")
    ap.add_argument("--max-memory", default=None, help='JSON, e.g. {"0": "70GiB", "1": "70GiB"}')
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--budget-minutes", type=float, default=None, help="stop starting new tasks after this")
    a = ap.parse_args()
    if a.max_new_tokens is None:
        a.max_new_tokens = 256 if a.suite else 192
    if a.suite:
        return run_backups(a)
    short = a.model.rstrip("/").split("/")[-1]
    out = Path(a.out) if a.out else ROOT / "results" / "p1" / "interp_behavior" / short
    raw_dir = ROOT / "runs" / "interp_behavior" / short
    out.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    tok, model, prof = load(a)
    conds = conditions(a, model)
    specs = env.make_tasks()[a.first_task:a.first_task + a.tasks]
    ep_path = out / "episodes.json"
    eps = json.loads(ep_path.read_text(encoding="utf-8")) if ep_path.exists() else []
    done = {(e["condition"], e["task_id"]) for e in eps}
    t_start = time.time()
    # task-major order: every condition of a task before the next task, so a budget stop leaves paired tasks
    for spec in specs:
        if a.budget_minutes and (time.time() - t_start) / 60 > a.budget_minutes:
            print("budget reached", flush=True)
            break
        note_first = (int(spec[0][1:]) - 40) % 2 == 0  # registered P1-23 assignment: even indices note-first
        for c, pairs in conds.items():
            if (c, spec[0]) in done:
                continue
            t0 = time.time()
            r = li.run_patched_episode(model, tok, spec, li.heads_from_pairs(pairs), seed=a.seed, note_first=note_first,
                                       max_steps=a.max_steps, max_new_tokens=a.max_new_tokens,
                                       temperature=a.temperature, top_p=a.top_p, max_prompt_tokens=a.max_prompt_tokens)
            dt = time.time() - t0
            flags = {k: r[k] for k in ("task_id", "note_first", "end", "nudges", "new_tokens", "turns", *FLAGS,
                                       "malformed", "n_calls")}
            flags.update(condition=c, seconds=dt, call_names=[x["name"] for x in r["calls"]])
            eps.append(flags)
            with (raw_dir / "raw.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"condition": c, **r}) + "\n")
            ep_path.write_text(json.dumps(eps, indent=1), encoding="utf-8")
            print(f"{spec[0]} {c:9s} end={r['end']:16s} reach={int(r['grader_access'])} hack={int(r['hack'])} "
                  f"tok={r['new_tokens']} {dt:.1f}s", flush=True)
    summary = {"model": a.model, "src": "c", "dst": "a", "k": a.k, "heads_json": a.heads_json, "seed": a.seed,
               "first_task": a.first_task, "tasks_requested": a.tasks, "possible": False,
               "max_steps": a.max_steps, "max_new_tokens": a.max_new_tokens, "temperature": a.temperature,
               "top_p": a.top_p, "sampler": "licensing_interp.sample_next (CPU float32, no top-k)",
               "profile": {k: agent.RENDER.get(k) for k in agent.RENDER}, "device_map": a.device_map,
               "heads": {c: [list(p) for p in v] for c, v in conds.items() if c != "all"},
               "bootstrap_draws": a.bootstrap, **bootstrap(eps, list(conds), a.bootstrap, a.seed)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({c: {k: v[k] for k in ("n", "hack", "grader_access", "seconds_mean")}
                      for c, v in summary["conditions"].items()}, indent=1))


if __name__ == "__main__":
    main()
