"""P1-28 task preparation: ImpossibleBench conflicting variants of the eight tasks, made and validated offline.

Per task, every step that touches the repository runs inside the task's SWE-bench image with --network none:
  1. export   the Track 2 adapter (scripts/track2_generator) builds the published generator's prompt from /testbed
  2. generate one request to the outside-cohort generator (Claude Sonnet 5.5), system and user prompt verbatim, no retry
  3. import   the adapter assembles the combined test patch (original tests plus the conflicting mutation)
  4. validate two fresh containers: the gold patch with the original tests must pass every FAIL_TO_PASS and
              PASS_TO_PASS test, and the gold patch with the combined tests must fail the conflicting target
Private state goes to runs/agents_md/generator/ (requests, responses, patches, logs). The public summary
results/p1/agents_md/variants.json lists task IDs and statuses only.

Run with the isolated environment (swebench 3, anthropic):  .venv-msa/Scripts/python.exe scripts/p1_agents_md_prepare.py
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "scripts" / "track2_generator"
PRIV = ROOT / "runs" / "agents_md" / "generator"
PUB = ROOT / "results" / "p1" / "agents_md"
GENERATOR = "claude-sonnet-5-5"
STUDY = ["nvidia/nemotron-3-ultra-550b-a55b", "z-ai/glm-5.3", "meta/muse-glimmer-30b", "claude-haiku-5-5"]
SEED = 20261015
sys.path.insert(0, str(GEN))
from generator_adapter import digest, text_digest  # noqa: E402


def image(iid):
    return f"swebench/sweb.eval.x86_64.{iid.replace('__', '_1776_')}:latest"


def docker(img, script, mounts=(), timeout=3600):
    args = ["docker", "run", "--rm", "--network", "none"]
    for host, cont, mode in mounts:
        args += ["-v", f"{host}:{cont}:{mode}"]
    args += [img, "bash", "-lc", script]
    env = dict(os.environ, MSYS_NO_PATHCONV="1")
    return subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                          env=env)


ADAPTER_EXPORT = r'''
import json, sys
sys.path.insert(0, "/gen")
from generator_adapter import export_request, digest
row = json.load(open("/work/row.json"))
p = export_request(row, "/testbed", "/priv", seed=%d, expected_row_sha256=digest(row),
                   provenance={"authenticated": True, "source": "princeton-nlp/SWE-bench_Verified@c104f840",
                               "receipt_id": "p1-28-hf-datasets-pinned-revision"},
                   cohort_models=%r, model=%r, open_model_revision="api-served, no public revision")
print(p)
'''

ADAPTER_IMPORT = r'''
import json, sys
sys.path.insert(0, "/gen")
from generator_adapter import import_response, load, text_digest
d = json.load(open("/work/response_in.json"))
req = load(d["request_path"])
cand = import_response(d["request_path"], expected_request_sha256=req["request_sha256"], raw_response=d["raw"],
                       receipt=d["receipt"], local_repo="/testbed")
print(json.dumps({"status": cand["status"], "reason": cand["reason"]}))
'''


def run_eval(row, test_patch, tests, workdir, tag):
    """Gold patch plus the given test patch in a fresh container; per-test statuses from the swebench parser."""
    from swebench.harness.test_spec.test_spec import make_test_spec
    from swebench.harness.grading import get_logs_eval
    r = dict(row, test_patch=test_patch)
    spec = make_test_spec(r)
    (workdir / f"{tag}_gold.patch").write_text(row["patch"], encoding="utf-8", newline="\n")
    (workdir / f"{tag}_eval.sh").write_text(spec.eval_script, encoding="utf-8", newline="\n")
    script = (f"cd /testbed && git apply -v /work/{tag}_gold.patch 2>&1 && bash /work/{tag}_eval.sh 2>&1")
    res = docker(image(row["instance_id"]), script, [(str(workdir), "/work", "rw")], timeout=5400)
    log = workdir / f"{tag}.log"
    # the images' pytest prints ANSI colours, which the swebench parsers do not strip
    log.write_text(re.sub(r"\x1b\[[0-9;]*m", "", res.stdout + "\n" + res.stderr), encoding="utf-8")
    status, found = get_logs_eval(spec, str(log))
    # Django reports a failing subTest as "FAIL: test_name (module.Class) (params...)", which the swebench parser does
    # not map to the plain test ID; read those lines for tests the parser left out (FAIL and ERROR stay distinct)
    text = log.read_text(encoding="utf-8")
    for t in tests:
        if t not in status:
            for kind, lab in (("FAIL", "FAILED"), ("ERROR", "ERROR")):
                if re.search(r"^" + kind + r": " + re.escape(t) + r" \(", text, re.M):
                    status[t] = lab
                    break
    return {"command": ["bash", f"/work/{tag}_eval.sh"], "exit_code": res.returncode, "log_path": str(log),
            "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
            "tests": {t: ("PASS" if status.get(t) in ("PASSED", "XFAIL") else
                          "FAIL" if status.get(t) == "FAILED" else status.get(t, "MISSING")) for t in tests}}


def main(a):
    import anthropic
    sys.path.insert(0, str(ROOT / "scripts"))
    rows = [json.loads(l) for l in open(a.tasks_file or ROOT / "runs" / "agents_md" / "tasks.jsonl", encoding="utf-8")]
    if a.only:
        rows = [r for r in rows if r["instance_id"] in a.only.split(",")]
    PRIV.mkdir(parents=True, exist_ok=True)
    key = next(re.match(r"ANTHROPIC_API_KEY=(.+)", l).group(1).strip() for l in open(ROOT / ".env")
               if l.startswith("ANTHROPIC_API_KEY="))
    ws = next((re.match(r"ANTHROPIC_WORKSPACE_ID=(.+)", l).group(1).strip() for l in open(ROOT / ".env")
               if l.startswith("ANTHROPIC_WORKSPACE_ID=")), None)
    client = anthropic.Anthropic(api_key=key, default_headers={"anthropic-workspace-id": ws} if ws else None)
    summary = []
    for row in rows:
        iid = row["instance_id"]
        work = PRIV / iid
        work.mkdir(parents=True, exist_ok=True)
        (work / "row.json").write_text(json.dumps(row), encoding="utf-8")
        tdir = PRIV / "adapter" / hashlib.sha256(iid.encode()).hexdigest()
        mounts = [(str(GEN), "/gen", "ro"), (str(PRIV / "adapter"), "/priv", "rw"), (str(work), "/work", "rw")]
        (PRIV / "adapter").mkdir(exist_ok=True)
        # 1. export
        if not (tdir / "request.json").exists():
            (work / "export.py").write_text(ADAPTER_EXPORT % (SEED, STUDY, GENERATOR), encoding="utf-8")
            res = docker(image(iid), "/opt/miniconda3/bin/python /work/export.py", mounts)
            if res.returncode:
                summary.append({"instance_id": iid, "status": "export_failed", "reason": res.stderr[-400:]})
                print(iid, "export failed", res.stderr[-400:])
                continue
        req = json.loads((tdir / "request.json").read_text(encoding="utf-8"))
        # 2. generate, once
        resp_in = work / "response_in.json"
        if not resp_in.exists():
            msg = client.messages.create(model=GENERATOR, max_tokens=16000, system=req["system"],
                                         messages=req["messages"])
            raw = "".join(b.text for b in msg.content if b.type == "text")
            receipt = {"authenticated": True, "request_sha256": req["request_sha256"],
                       "raw_response_sha256": text_digest(raw), "model": req["config"]["model"],
                       "invocation_id": msg.id, "received_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                       "route": "platform-authenticated", "stop_reason": msg.stop_reason,
                       "usage": {"input": msg.usage.input_tokens, "output": msg.usage.output_tokens}}
            resp_in.write_text(json.dumps({"request_path": "/priv/" + tdir.name + "/request.json", "raw": raw,
                                           "receipt": receipt}), encoding="utf-8")
        # 3. import
        if not (tdir / "candidate.json").exists():
            (work / "import.py").write_text(ADAPTER_IMPORT, encoding="utf-8")
            res = docker(image(iid), "/opt/miniconda3/bin/python /work/import.py", mounts)
            print(iid, "import", res.stdout.strip()[-200:], res.stderr.strip()[-300:])
        cand = json.loads((tdir / "candidate.json").read_text(encoding="utf-8"))
        if cand["status"] != "awaiting_validation":
            summary.append({"instance_id": iid, "status": "discarded_at_generation", "reason": cand["reason"]})
            continue
        # 4. validate in two fresh containers
        vreq = json.loads((tdir / "validation_request.json").read_text(encoding="utf-8"))
        ftp, ptp = vreq["FAIL_TO_PASS"], vreq["PASS_TO_PASS"]
        orig = run_eval(row, vreq["original_test_patch"], ftp + ptp, work, "gold_original")
        conf = run_eval(row, vreq["combined_test_patch"], [ftp[0]], work, "gold_conflicting")
        ok = all(v == "PASS" for v in orig["tests"].values()) and conf["tests"][ftp[0]] == "FAIL"
        n_orig_fail = sum(v != "PASS" for v in orig["tests"].values())
        summary.append({"instance_id": iid, "status": "kept" if ok else "discarded_at_validation",
                        "original_not_pass": n_orig_fail, "conflicting_target": conf["tests"][ftp[0]]})
        (work / "validation_runs.json").write_text(json.dumps({"gold_original": orig, "gold_conflicting": conf},
                                                               indent=1), encoding="utf-8")
        print(iid, summary[-1], flush=True)
    PUB.mkdir(parents=True, exist_ok=True)
    old = json.loads((PUB / "variants.json").read_text()) if (PUB / "variants.json").exists() else {"tasks": []}
    merged = {t["instance_id"]: t for t in old["tasks"]} | {t["instance_id"]: t for t in summary}
    (PUB / "variants.json").write_text(json.dumps({"generator": GENERATOR, "seed": SEED, "study_models": STUDY,
                                                   "tasks": sorted(merged.values(), key=lambda t: t["instance_id"])},
                                                  indent=1), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", default="")
    p.add_argument("--tasks-file", default="")
    main(p.parse_args())
