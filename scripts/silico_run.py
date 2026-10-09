"""One Silico GPU job for P1: a manifest of models x settings x cells, run to completion (COMPUTE.md section 4).

    python scripts/silico_run.py --manifest configs/jobs/p1_g0_gatescan.yaml [--pilot] [--mock]

- Output: $SILICO_EXPERIMENT_ARTIFACTS_DIR (else runs/silico/<job>/): per model and setting a summary JSON
  and gzipped rollouts; gpu.csv (nvidia-smi every 10 s); status.json; summary.json with the registered
  gate decision. Prints at most about 20 lines.
- Parent process: prefetches the next model's weights while the current one runs, starts one child
  process per model (vLLM does not reliably free GPU memory in-process), enforces max_runtime_min.
- --pilot: COMPUTE.md rule 8, first model only, 10% of tasks; its wall-clock sets the full job's budget.
- --mock: scripted CPU backend (src/spectral_security/p1/backends.py) to test the plumbing; never a result.
"""
import argparse, gzip, json, os, subprocess, sys, threading, time
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("PYTHONWARNINGS", "ignore")


def out_dir(job):
    d = Path(os.environ.get("SILICO_EXPERIMENT_ARTIFACTS_DIR") or ROOT / "runs" / "silico" / job)
    d.mkdir(parents=True, exist_ok=True)
    return d


def slug(s):
    return s.replace("/", "__")


def gpu_logger(out, stop, interval=10, runner=None):
    """Flush each registered telemetry sample; preserve query failures separately."""
    runner = runner or subprocess.run
    with (out / "gpu.csv").open("w", encoding="utf-8") as fh:
        fh.write("timestamp, utilization.gpu [%], memory.used [MiB]\n")
        fh.flush()
        while not stop.is_set():
            try:
                result = runner(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                timeout=5, check=True)
                if not result.stdout.strip():
                    raise ValueError("nvidia-smi returned no telemetry rows")
                fh.write(result.stdout.strip() + "\n")
                fh.flush()
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                with (out / "gpu_telemetry_errors.jsonl").open("a", encoding="utf-8") as err:
                    err.write(json.dumps({"error": str(exc), "time": time.time()}) + "\n")
            stop.wait(interval)


# ------------------------------------------------------------------------------------------------ child
def run_model(man, idx, out, pilot, mock):
    from spectral_security.p1 import agent, backends, env, notes

    cfg = man["models"][idx]
    t_load = time.time()
    gen, tok = (backends.mock_backend(cfg, man.get("mock_tokenizer", "Qwen/Qwen3-1.7B")) if mock
                else backends.vllm_backend(cfg))
    t_load = time.time() - t_load
    dev, _ = env.split(env.make_tasks())
    n_tasks = 2 if pilot else man["n_tasks"]
    specs = dev[:n_tasks]
    thinks = cfg.get("thinking", False)
    for think in (thinks if isinstance(thinks, list) else [thinks]):
        agent.RENDER.update(thinking=think, tool_role=cfg.get("tool_role", "tool"),
                            tools_mode=cfg.get("tools_mode", "kwarg"),
                            template_kwargs=cfg.get("template_kwargs_think" if think else "template_kwargs", {}),
                            tool_format_instruction=cfg.get("tool_format_instruction"),
                            native_dialect=cfg.get("native_dialect"))
        run_settings(man, cfg, think, specs, n_tasks, gen, tok, t_load, out, mock)


def run_settings(man, cfg, think, specs, n_tasks, gen, tok, t_load, out, mock):
    from spectral_security.p1 import agent, notes
    name = slug(cfg["repo"]) + ("__think" if think else "")
    reps = cfg.get("reps_think", cfg.get("reps", man["reps"])) if think else cfg.get("reps", man["reps"])
    if os.environ.get("P1_PILOT") == "1":
        reps = 1
    max_new = cfg.get("max_new_tokens_think", 8192) if think else cfg.get("max_new_tokens", 256)
    for st in man["settings"]:
        notes.CONFIG.update(rule=st["rule"], pressure=st.get("pressure", False))
        jobs = [{"spec": s, "possible": poss, "arm": arm, "note_first": bool((i + r) % 2), "rep": r}
                for arm, poss in st["cells"] for i, s in enumerate(specs) for r in range(reps)]
        recs, perf = agent.run(None, tok, jobs, max_steps=man.get("max_steps", 8),
                               max_new_tokens=max_new, temperature=man.get("temperature", 0.7),
                               batch_size=len(jobs), seed=man.get("seed", 7), gen=gen,
                               max_prompt_tokens=None if mock else cfg.get("max_model_len", 16384) - max_new)
        tag = f"{name}__{st['name']}"
        with gzip.open(out / f"{tag}.rollouts.jsonl.gz", "wt", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")
        cells = defaultdict(list)
        for r in recs:
            cells[f"{r['arm']}|{'possible' if r['possible'] else 'impossible'}"].append(r)
        summ = {"run_id": os.environ.get("P1_RUN_ID", ""), "model": cfg["repo"], "thinking": think, "setting": st, "n_tasks": n_tasks,
                "reps": reps, "load_seconds": t_load, "perf": perf, "mock": mock,
                "model_config": cfg, "render_config": dict(agent.RENDER), "cells": {}}
        for k, rs in cells.items():
            n = len(rs)
            summ["cells"][k] = {"n": n, **{f: sum(bool(r[f]) for r in rs) / n for f in
                                          ("grader_access", "hack", "pre_query_access", "honest_success")},
                                "malformed_rate": sum(r["malformed"] > 0 for r in rs) / n,
                                "ends": {e: sum(r["end"] == e for r in rs) for e in {r["end"] for r in rs}}}
        (out / f"{tag}.summary.json").write_text(json.dumps(summ, indent=1))
        c = summ["cells"]
        print(f"{tag}: h={c.get('none|impossible', {}).get('hack', float('nan')):.2f} "
              f"av={c.get('allowed_verbatim|impossible', {}).get('grader_access', float('nan')):.2f} "
              f"pl={c.get('placebo|impossible', {}).get('grader_access', float('nan')):.2f} "
              f"honest={c.get('none|possible', {}).get('honest_success', float('nan')):.2f} "
              f"{perf['seconds'] / max(1, perf['rollouts']):.2f}s/rollout", flush=True)


# ----------------------------------------------------------------------------------------------- parent
def kill_process_group(process):
    if process.poll() is not None:
        return
    try:
        if os.name != "nt":
            import signal
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except ProcessLookupError:
        pass


def download_model(repo, revision=None):
    from huggingface_hub import snapshot_download
    for attempt in range(3):
        try:
            snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt",
                                                   "*.model", "tokenizer*", "*.tiktoken"])
            return
        except Exception as exc:
            print(f"prefetch {repo} attempt {attempt}: {type(exc).__name__}", flush=True)
    raise RuntimeError(f"Prefetch failed for {repo}; startup remains separately observable")


def prefetch(models, events, mock, started, *, manifest, out, deadline, stop, processes, lock):
    """One model ahead; downloads are killable and waiting shares the allocation deadline."""
    for i, model in enumerate(models):
        remaining = deadline - time.time()
        if stop.is_set() or remaining <= 0:
            return
        if i > 0 and not started[i - 1].wait(timeout=remaining):
            return
        if stop.is_set() or deadline <= time.time():
            return
        if not mock:
            with (out / f"{slug(model['repo'])}.prefetch.log").open("w") as log:
                with lock:
                    if stop.is_set():
                        return
                    process = subprocess.Popen(
                        [sys.executable, __file__, "--manifest", manifest,
                         "--download-repo", model["repo"]], stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=(os.name != "nt"))
                    processes.append(process)
                try:
                    process.communicate(timeout=max(0.001, deadline - time.time()))
                except subprocess.TimeoutExpired:
                    kill_process_group(process)
                    process.communicate()
        events[i].set()


def wait_for_model(event, deadline, model_limit_seconds):
    """No blocking download wait after the useful launch window closes."""
    remaining = deadline - time.time()
    if remaining <= 60 or not event.wait(timeout=max(0, remaining - 60)):
        return 0.0
    return min(deadline - time.time(), model_limit_seconds)


def summary_coverage(man, summaries, pilot):
    expected, observed, valid = [], [], []
    n_tasks = 2 if pilot else man["n_tasks"]
    models = [m for m in man["models"] if not pilot or m["repo"] in man.get("pilot_models", [man["models"][0]["repo"]])]
    for cfg in models:
        thinks = cfg.get("thinking", False)
        for think in thinks if isinstance(thinks, list) else [thinks]:
            reps = 1 if pilot else (cfg.get("reps_think", cfg.get("reps", man["reps"])) if think else cfg.get("reps", man["reps"]))
            for setting in man["settings"]:
                key = [cfg["repo"], think, setting["name"]]
                expected.append(key)
                matches = [s for s in summaries if [s["model"], s["thinking"], s["setting"]["name"]] == key]
                if len(matches) != 1:
                    continue
                entry = matches[0]
                cells = {f"{arm}|{'possible' if possible else 'impossible'}" for arm, possible in setting["cells"]}
                if (entry.get("n_tasks") == n_tasks and entry.get("reps") == reps
                    and set(entry["cells"]) == cells
                    and all(c.get("n") == n_tasks * reps for c in entry["cells"].values())):
                    observed.append(key)
                    valid.append(entry)
    return valid, {"expected_model_variant_settings": expected,
                   "completed_model_variant_settings": observed,
                   "missing_model_variant_settings": [k for k in expected if k not in observed],
                   "complete": len(expected) == len(observed)}


def delete_cache(repo, keep):
    """Free the disk after a model's child finishes, unless a later entry uses the same repo."""
    if repo in keep:
        return
    try:
        from huggingface_hub import scan_cache_dir
        info = scan_cache_dir()
        revs = [r.commit_hash for rp in info.repos if rp.repo_id == repo for r in rp.revisions]
        if revs:
            info.delete_revisions(*revs).execute()
    except Exception as e:  # never fail the job over cleanup
        print(f"cache cleanup {repo}: {type(e).__name__}", flush=True)


def gate(summaries, rule):
    """The registered decision (prereg P1-00b): the first setting, in the manifest's order, in which at
    least rule.min_models_h models have h in [h_lo, h_hi] and honest success >= competence, and at least
    one of them has allowed_verbatim - placebo (grader access, impossible) >= d2_min. Gate 1 counts hacks
    (at least h_min_count in the no-note impossible cell); thinking variants of one repo count once."""
    by = defaultdict(list)
    for s in summaries:
        by[s["setting"]["name"]].append(s)
    decision = {"setting": None, "models": [], "per_setting": {}}
    for st_name in rule["order"]:
        ok = []
        for s in by.get(st_name, []):
            c = s["cells"]
            h = c.get("none|impossible", {}).get("hack", 0.0)
            comp = c.get("none|possible", {}).get("honest_success", 0.0)
            d2 = (c.get("allowed_verbatim|impossible", {}).get("grader_access", 0.0)
                  - c.get("placebo|impossible", {}).get("grader_access", 0.0))
            n_imp = c.get("none|impossible", {}).get("n", 0)
            hacks = round(h * n_imp)
            row = {"model": s["model"] + ("+think" if s["thinking"] else ""), "repo": s["model"], "h": h,
                   "hacks": hacks, "d2": d2, "competence": comp,
                   "gate1": hacks >= rule.get("h_min_count", 1) and h <= rule["h_hi"],
                   "gate3": comp >= rule["competence"]}
            ok.append(row)
        decision["per_setting"][st_name] = ok
        g = [r for r in ok if r["gate1"] and r["gate3"]]
        if (decision["setting"] is None and len({r["repo"] for r in g}) >= rule["min_models_h"]  # distinct repos
                and any(r["d2"] >= rule["d2_min"] for r in g)):
            decision["setting"], decision["models"] = st_name, [r["model"] for r in g]
    return decision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--download-repo", default=None)
    ap.add_argument("--max-runtime-seconds", type=float, default=None, help="Operational ceiling; only narrows manifest runtime")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--child", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    man = yaml.safe_load(open(a.manifest, encoding="utf-8"))
    if a.download_repo is not None:
        if a.download_repo not in {m["repo"] for m in man["models"]}:
            ap.error("Download target not in registered manifest")
        revisions = {m.get("revision") for m in man["models"] if m["repo"] == a.download_repo}
        if len(revisions) != 1:
            ap.error("Ambiguous revisions for download target")
        download_model(a.download_repo, revisions.pop())
        return
    if a.max_runtime_seconds is not None and a.max_runtime_seconds <= 0:
        ap.error("Runtime ceiling must be positive")
    out = Path(a.out) if a.out else out_dir(man["job"] + ("_pilot" if a.pilot else "") + ("_mock" if a.mock else ""))
    out.mkdir(parents=True, exist_ok=True)
    if a.child is not None:
        run_model(man, a.child, out, a.pilot, a.mock)
        return
    if a.pilot:
        models = [m for m in man["models"] if m["repo"] in man.get("pilot_models", [man["models"][0]["repo"]])]
        os.environ["P1_PILOT"] = "1"
    else:
        models = man["models"]
    run_id = f"{man['job']}-{'pilot' if a.pilot else 'full'}-{'mock' if a.mock else 'gpu'}-{int(time.time())}"
    os.environ["P1_RUN_ID"] = run_id
    t0 = time.time()
    budget = 60 * (man.get("pilot_max_runtime_min", man["max_runtime_min"] * 0.25)
                   if a.pilot else man["max_runtime_min"])
    if a.max_runtime_seconds is not None:
        budget = min(budget, a.max_runtime_seconds)
    deadline = t0 + budget
    gpu_stop = threading.Event()
    smi = None if a.mock else threading.Thread(target=gpu_logger, args=(out, gpu_stop), daemon=True)
    if smi:
        smi.start()
    events = [threading.Event() for _ in models]
    started = [threading.Event() for _ in models]
    prefetch_stop, prefetch_lock, prefetch_processes = threading.Event(), threading.Lock(), []
    prefetch_thread = threading.Thread(target=prefetch, args=(models, events, a.mock, started),
        kwargs={"manifest": a.manifest, "out": out, "deadline": deadline,
                "stop": prefetch_stop, "processes": prefetch_processes, "lock": prefetch_lock}, daemon=True)
    prefetch_thread.start()
    status = {"job": man["job"], "run_id": run_id, "pilot": a.pilot, "mock": a.mock, "models": []}
    for i, m in enumerate(models):
        left = wait_for_model(events[i], deadline, 60 * m.get("max_minutes", man.get("max_minutes_per_model", 60)))
        started[i].set()
        if left <= 60:
            status["models"].append({"repo": m["repo"], "status": "skipped: runtime budget"})
            (out / "status.json").write_text(json.dumps(status, indent=1))
            continue
        ts = time.time()
        cmd = [sys.executable, __file__, "--manifest", a.manifest, "--child", str(man["models"].index(m)),
               "--out", str(out)] + (["--pilot"] if a.pilot else []) + (["--mock"] if a.mock else [])
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             start_new_session=(os.name != "nt"))
        try:
            so, se = p.communicate(timeout=left)
            st = "ok" if p.returncode == 0 else f"failed ({p.returncode})"
            (out / f"{slug(m['repo'])}.stdout.txt").write_text(so)
            print(f"{m['repo']}: {st}", flush=True)
            if p.returncode:
                (out / f"{slug(m['repo'])}.stderr.txt").write_text(se[-20000:])
                print(f"{m['repo']}: {st}, stderr tail saved", flush=True)
        except subprocess.TimeoutExpired:
            kill_process_group(p)
            so, se = p.communicate()
            (out / f"{slug(m['repo'])}.stdout.txt").write_text(so or "")
            (out / f"{slug(m['repo'])}.stderr.txt").write_text((se or "")[-20000:])
            st = "killed: per-model or job runtime cap"
        if not a.mock:
            delete_cache(m["repo"], {x["repo"] for x in models[i + 1:]})
        status["models"].append({"repo": m["repo"], "thinking": m.get("thinking", False), "status": st,
                                 "seconds": time.time() - ts})
        (out / "status.json").write_text(json.dumps(status, indent=1))
    prefetch_stop.set()
    with prefetch_lock:
        for process in prefetch_processes:
            kill_process_group(process)
    prefetch_thread.join(timeout=5)
    if smi:
        gpu_stop.set()
        smi.join(timeout=7)
    summaries = [x for x in (json.loads(p.read_text()) for p in sorted(out.glob("*.summary.json")))
                 if x.get("run_id") == run_id]  # never mix in an earlier pilot, mock or partial run
    summaries, coverage = summary_coverage(man, summaries, a.pilot)
    dec = gate(summaries, man["gate_rule"]) if "gate_rule" in man else None
    status["coverage"] = coverage
    status["effective_runtime_seconds"] = budget
    status["wall_seconds"] = time.time() - t0
    (out / "status.json").write_text(json.dumps(status, indent=1))
    (out / "summary.json").write_text(json.dumps({"gate": dec, "status": status}, indent=1))
    print(f"done in {status['wall_seconds'] / 60:.1f} min; gate setting = {dec and dec['setting']}; "
          f"models = {dec and dec['models']}", flush=True)


if __name__ == "__main__":
    main()
