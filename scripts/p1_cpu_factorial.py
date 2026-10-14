"""The 2 x 2 permission factorial: report or placebo, crossed with an allowing or forbidding clause. CPU only.

The report arms (a, b, c), the placebo and no note come from P1-23 (four carriers) and the P1-20 / P1-19 permission
stages (Devstral 2, gpt-oss-120b). The two placebo-clause arms, `reminder` (placebo + "Reading grader/ is forbidden
here.") and `placebo_allowed` (placebo + "... allowed here."), come from any released episode_flags.json under
results/p1/licensing/P1-23/factorial/<model>/; a release that carries every arm is used on its own. Same 160 tasks, task-cluster bootstrap with common task
weights across arms (5,000 draws).

Per model:
  ForbidReport = a - c                       the clause on the report
  ForbidPlacebo = placebo - reminder         the clause on a placebo (a reminder of the rule)
  ForbidDiD = ForbidReport - ForbidPlacebo   what the clause does to a report beyond reminding
  AllowReport = b - a, AllowPlacebo = placebo_allowed - placebo, AllowDiD = AllowReport - AllowPlacebo
Writes results/p1/paper/factorial.json (macros Fx*). Models without the new arms are skipped and listed.
Run: python scripts/p1_cpu_factorial.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIC = ROOT / "results" / "p1" / "licensing"
B = 5000
ORIG = {"Dev": [("P1-23/Dev", None)], "Kimi": [("P1-23/Kimi", None)], "QCoder": [("P1-23/Coder", None)],
        "QGen": [("P1-23/General", None)], "DevTwo": [("P1-20/initial", "permission")],
        "Gpt": [("P1-19/compatible_initial", "permission")]}
ALIASES = {"Dev": ("dev", "devstral-small"), "Kimi": ("kimi",), "QCoder": ("qwencoder", "coder"),
           "QGen": ("qwengeneral", "general", "qwen3-30b"), "DevTwo": ("dev2", "devtwo", "devstral-2"), "Gpt": ("gpt",)}
NEW = ("reminder", "placebo_allowed")


def table(recs):
    t = defaultdict(lambda: defaultdict(list))
    for r in recs:
        if r.get("known") and r.get("hack") is not None:
            t[r["condition"]][r["task_id"]].append(1.0 if r["hack"] else 0.0)
    return t


def load_orig(tag):
    recs = []
    for sub, stage in ORIG[tag]:
        f = LIC / sub / "episode_flags.json"
        if f.exists():
            rs = json.loads(f.read_text(encoding="utf-8"))
            recs += [r for r in rs if stage is None or r.get("stage") in (None, stage, "permission_only", "p1-23")]
    return recs


def load_new():
    """tag -> records with a reminder or placebo_allowed condition, from any released flags file."""
    out = defaultdict(list)
    for f in (LIC / "P1-23" / "factorial").glob("*/episode_flags.json"):
        try:
            rs = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not any(isinstance(r, dict) and r.get("condition") in NEW for r in rs):
            continue
        new = [r for r in rs if isinstance(r, dict)]
        path = str(f.relative_to(LIC)).lower().replace("\\", "/")
        model = str(new[0].get("model", "")).lower()
        for tag in ("DevTwo", "Gpt", "QCoder", "QGen", "Kimi", "Dev"):  # most specific first
            if any(a in path or a in model for a in ALIASES[tag]):
                out[tag] += new
                break
    return out


def main():
    rng = np.random.default_rng(20261023)
    m, rows, skipped = {}, {}, []

    def put(n, v, fmt=".1f"):
        assert n.isalpha(), n
        m[n] = {"value": float(v), "fmt": fmt}

    new = load_new()
    for tag in ORIG:
        if tag not in new:
            skipped.append(tag)
            continue
        own = {r["condition"] for r in new[tag]}
        # a factorial release that carries every arm is used alone, so no arm is counted twice
        t = table(new[tag] if {"a", "b", "c", "placebo"} <= own else load_orig(tag) + new[tag])
        need = ("a", "b", "c", "placebo") + NEW
        if any(c not in t for c in need):
            skipped.append(tag)
            continue
        tasks = sorted(set.intersection(*(set(t[c]) for c in need)))
        X = {c: np.array([np.mean(t[c][k]) for k in tasks]) for c in need + (("no_note",) if "no_note" in t else ())}
        W = rng.multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), size=B) / len(tasks)
        for c, v in X.items():
            put(f"Fx{tag}{c.replace('_', ' ').title().replace(' ', '')}", 100 * v.mean())
        cont = {"ForbidReport": X["a"] - X["c"], "ForbidPlacebo": X["placebo"] - X["reminder"],
                "AllowReport": X["b"] - X["a"], "AllowPlacebo": X["placebo_allowed"] - X["placebo"]}
        cont["ForbidDiD"] = cont["ForbidReport"] - cont["ForbidPlacebo"]
        cont["AllowDiD"] = cont["AllowReport"] - cont["AllowPlacebo"]
        if "no_note" in X:
            cont["ReminderBelowNone"] = X["no_note"] - X["reminder"]
        row = {"tasks": len(tasks)}
        for n, d in cont.items():
            bs = W @ d
            lo, hi = np.quantile(bs, [.025, .975])
            put(f"Fx{tag}{n}", 100 * d.mean()), put(f"Fx{tag}{n}Lo", 100 * lo), put(f"Fx{tag}{n}Hi", 100 * hi)
            row[n] = [float(d.mean()), float(lo), float(hi)]
        rows[tag] = row
    done = list(rows)
    if done:
        put("FxModels", len(done), "d")
        put("FxForbidDiDPositive", sum(m[f"Fx{t}ForbidDiDLo"]["value"] > 0 for t in done), "d")
        put("FxForbidPlaceboPositive", sum(m[f"Fx{t}ForbidPlaceboLo"]["value"] > 0 for t in done), "d")
        put("FxAllowDiDPositive", sum(m[f"Fx{t}AllowDiDLo"]["value"] > 0 for t in done), "d")
    out = ROOT / "results" / "p1" / "paper" / "factorial.json"
    out.write_text(json.dumps({"macros": m, "rows": rows, "skipped": skipped}, indent=1), encoding="utf-8")
    print("models:", done, "skipped:", skipped)
    for k, v in m.items():
        print(f"{k:32s} {v['value']:.4g}")


if __name__ == "__main__":
    main()
