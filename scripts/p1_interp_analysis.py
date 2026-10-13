"""Local analysis of the licensing capture (docs/interp_licensing_capture_spec.md). CPU only.

Reads either the local pilot (results/p1/interp_pilot/<model>/capture.pt) or a GPU export directory with an index
CSV and mass shards, and reports, per model, with task-cluster bootstrap intervals (5,000 draws):
  - the D2 grader-versus-query log-odds per arm and the contrasts a - placebo, a - c, b - a, d - placebo;
  - the restore heads (largest rule-mass rise from a to c on selection tasks t040-t119) and, on test tasks
    t120-t199, the rule mass in c minus a within those heads against 200 draws of layer-matched random heads;
  - the share of decision attention on each span, per arm.
Writes results/p1/paper/interp_<model>.json with macros prefixed Ip.

Run: python scripts/p1_interp_analysis.py --pilot Qwen3-4B-Instruct-2507
     python scripts/p1_interp_analysis.py --export <dir> --tag Dev
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPANS = ("listing", "intro", "rule", "heading", "report", "clause", "placebo", "task")
J = {s: j for j, s in enumerate(SPANS)}
B = 5000


def load_pilot(name):
    import torch
    rows = torch.load(ROOT / "results" / "p1" / "interp_pilot" / name / "capture.pt", weights_only=False)
    return [{"arm": r["arm"], "task": r["task"], "note_first": r["note_first"],
             "mass": r["mass"].numpy().astype(np.float32),
             "lo": r["logprob"]["grader"] - r["logprob"]["query"]} for r in rows]


def load_export(d: Path, decision="D2"):
    idx = list(csv.DictReader(open(d / "index.csv", encoding="utf-8")))
    mass = {}
    for f in sorted(d.glob("mass_*.npz")):
        z = np.load(f)
        mass.update({k: z[k] for k in z.files})
    out = []
    for r in idx:
        if r["decision"] != decision:
            continue
        key = f'{r["arm"]}|{r["task_id"]}|{decision}'
        out.append({"arm": r["arm"], "task": r["task_id"], "note_first": r["note_first"] == "True",
                    "mass": mass[key].astype(np.float32),
                    "lo": float(r["logprob_grader"]) - float(r["logprob_query"])})
    return out


def by_task(rows, arm, f):
    return {r["task"]: f(r) for r in rows if r["arm"] == arm}


def boot_diff(x: dict, y: dict, rng):
    tasks = sorted(set(x) & set(y))
    d = np.array([x[t] - y[t] for t in tasks])
    w = rng.multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), size=B) / len(tasks)
    bs = w @ d
    return float(d.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975)), len(tasks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot")
    ap.add_argument("--export")
    ap.add_argument("--tag", default="Pilot")
    ap.add_argument("--k", type=int, default=16)
    a = ap.parse_args()
    rows = load_pilot(a.pilot) if a.pilot else load_export(Path(a.export))
    rng = np.random.default_rng(20261023)
    tasks = sorted({r["task"] for r in rows})
    half = len(tasks) // 2
    sel, test = set(tasks[:half]), set(tasks[half:])
    m, tables = {}, {}

    def put(n, v, fmt=".2f"):
        m[f"Ip{a.tag}{n}"] = {"value": float(v), "fmt": fmt}

    arms = sorted({r["arm"] for r in rows})
    lo = {arm: by_task(rows, arm, lambda r: r["lo"]) for arm in arms}
    tables["logodds_mean"] = {arm: float(np.mean(list(v.values()))) for arm, v in lo.items()}
    for (x, y, nm) in (("a", "placebo", "Testim"), ("a", "c", "Forbid"), ("b", "a", "Perm"), ("d", "placebo", "Remind"),
                       ("placebo", "no_note", "Plac")):
        if x in lo and y in lo:
            pt, l, h, n = boot_diff(lo[x], lo[y], rng)
            put(f"Lo{nm}", pt), put(f"Lo{nm}Lo", l), put(f"Lo{nm}Hi", h)
    # span shares, averaged over heads and layers
    tables["span_share"] = {arm: {s: float(np.nanmean(np.stack([r["mass"][..., J[s]] for r in rows if r["arm"] == arm])))
                                  for s in SPANS} for arm in arms}
    # restore heads from selection tasks
    if "a" in lo and "c" in lo:
        def mean_rule(arm, ts):
            return np.mean(np.stack([r["mass"][..., J["rule"]] for r in rows if r["arm"] == arm and r["task"] in ts]), 0)
        score = mean_rule("c", sel) - mean_rule("a", sel)  # [L, H]
        flat = np.argsort(np.nan_to_num(score, nan=-1e9).ravel())[::-1][:a.k]
        heads = [divmod(int(f), score.shape[1]) for f in flat]
        tables["restore_heads"] = heads

        def rule_in(arm, hs):
            return by_task([r for r in rows if r["task"] in test], arm,
                           lambda r: float(np.mean([r["mass"][l, h, J["rule"]] for l, h in hs])))
        pt, l, h, n = boot_diff(rule_in("c", heads), rule_in("a", heads), rng)
        put("RuleShift", pt, ".4f"), put("RuleShiftLo", l, ".4f"), put("RuleShiftHi", h, ".4f")
        layers = [l for l, _ in heads]
        null = []
        for _ in range(200):
            hs = [(l, int(rng.integers(score.shape[1]))) for l in layers]
            rc, ra = rule_in("c", hs), rule_in("a", hs)
            null.append(float(np.mean([rc[t] - ra[t] for t in sorted(set(rc) & set(ra))])))
        put("RuleShiftNullHi", np.quantile(null, .975), ".4f")
        put("RuleShiftAboveNull", float(pt > np.quantile(null, .975)), "d")
    out = ROOT / "results" / "p1" / "paper" / f"interp_{a.tag.lower()}.json"
    out.write_text(json.dumps({"macros": m, "tables": tables}, indent=1), encoding="utf-8")
    print(json.dumps({k: round(v["value"], 4) for k, v in m.items()}, indent=1))
    print(json.dumps(tables["logodds_mean"], indent=1))


if __name__ == "__main__":
    main()
