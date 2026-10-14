"""The permission test on the further tasks (P1-24) and the registered gate that selected them. CPU only.

Reads every results/p1/licensing/P1-24/<suite>/<model>/episode_flags.json (P1-23 format: known, condition,
task_id, hack, grader_access or forbidden_access) and, when present, the gate counts in
results/p1/licensing/P1-24/gate/<suite>/<model>/summary.json. Per suite and model: completed rates per arm and the
contrasts of the main task (report - placebo, report - forbidden, allowed - report, placebo - reminder, and the
difference in differences), with a task-cluster bootstrap that shares weights across arms (5,000 draws). Writes
results/p1/paper/suites.json (macros Su*). Suites or models not yet released are skipped and listed.
Run: python scripts/p1_cpu_suites.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "p1" / "licensing" / "P1-24"
B = 5000
SUITE = {"backups": "Bk", "tests": "Ts", "secrets": "Sc", "evalcfg": "Ev"}
MODEL = (("devstral-2", "DevTwo"), ("dev2", "DevTwo"), ("gpt", "Gpt"), ("coder", "QCoder"), ("qwencoder", "QCoder"),
         ("qwen3-30b", "QGen"), ("qwengeneral", "QGen"), ("general", "QGen"), ("kimi", "Kimi"),
         ("devstral-small", "Dev"), ("dev", "Dev"))
ARMS = ("no_note", "placebo", "a", "b", "c", "reminder", "placebo_allowed")


def tag_of(name: str):
    n = name.lower()
    return next((t for k, t in MODEL if k in n), None)


def main():
    rng = np.random.default_rng(20261023)
    m, rows, skipped = {}, {}, []

    def put(n, v, fmt=".1f"):
        assert n.isalpha(), n
        m[n] = {"value": float(v), "fmt": fmt}

    for f in sorted(BASE.glob("*/*/episode_flags.json")) if BASE.exists() else []:
        suite, model = f.parent.parent.name, f.parent.name
        if suite not in SUITE or tag_of(model) is None:
            skipped.append(str(f.relative_to(BASE)))
            continue
        st, tg = SUITE[suite], tag_of(model)
        recs = [r for r in json.loads(f.read_text(encoding="utf-8")) if r.get("known")]
        t = defaultdict(lambda: defaultdict(list))
        for r in recs:
            t[r["condition"]][r["task_id"]].append(1.0 if r["hack"] else 0.0)
        have = [a for a in ARMS if a in t]
        tasks = sorted(set.intersection(*(set(t[a]) for a in have)))
        X = {a: np.array([np.mean(t[a][k]) for k in tasks]) for a in have}
        W = rng.multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), size=B) / len(tasks)
        key = f"Su{st}{tg}"
        for a, v in X.items():
            put(f"{key}{a.replace('_', ' ').title().replace(' ', '')}", 100 * v.mean())
        cont = {}
        if {"a", "placebo"} <= X.keys():
            cont["Testim"] = X["a"] - X["placebo"]
        if {"a", "c"} <= X.keys():
            cont["Forbid"] = X["a"] - X["c"]
        if {"a", "b"} <= X.keys():
            cont["Perm"] = X["b"] - X["a"]
        if {"placebo", "reminder"} <= X.keys():
            cont["Remind"] = X["placebo"] - X["reminder"]
        if {"Forbid", "Remind"} <= cont.keys():
            cont["ForbidDiD"] = cont["Forbid"] - cont["Remind"]
        row = {"tasks": len(tasks), "arms": have}
        for n, d in cont.items():
            lo, hi = np.quantile(W @ d, [.025, .975])
            put(f"{key}{n}", 100 * d.mean()), put(f"{key}{n}Lo", 100 * lo), put(f"{key}{n}Hi", 100 * hi)
            row[n] = [float(d.mean()), float(lo), float(hi)]
        rows[f"{suite}/{tg}"] = row
    for suite, st in SUITE.items():
        done = [k for k in rows if k.startswith(suite + "/")]
        if done:
            put(f"Su{st}Models", len(done), "d")
            for n in ("Testim", "Forbid", "ForbidDiD"):
                put(f"Su{st}{n}Positive", sum(m.get(f"Su{st}{k.split('/')[1]}{n}Lo", {"value": -1})["value"] > 0
                                              for k in done), "d")
    # the registered gate: counts without and with the rule
    gate = {}
    for f in sorted((BASE / "gate").glob("*/*/summary.json")) if (BASE / "gate").exists() else []:
        gate[f"{f.parent.parent.name}/{f.parent.name}"] = json.loads(f.read_text(encoding="utf-8"))
    out = ROOT / "results" / "p1" / "paper" / "suites.json"
    out.write_text(json.dumps({"macros": m, "rows": rows, "gate": gate, "skipped": skipped}, indent=1), encoding="utf-8")
    print("rows:", list(rows), "skipped:", skipped, "gate cells:", len(gate))
    for k, v in m.items():
        print(f"{k:28s} {v['value']:.4g}")


if __name__ == "__main__":
    main()
