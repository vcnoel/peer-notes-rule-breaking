"""Layer-matched null for the reverse-patching test of the P1-29 battery (exploratory follow-up).

The battery's random sets for reverse patching were drawn uniformly over all heads, while the attribution top 16 sit
deep in the network. Here each random set keeps the top 16's count of heads per layer and draws the heads within
those layers, ten draws, on the same 80 held-out tasks (t120 to t199) and the same arms (a: the report, c: the report
plus the forbidding clause). Readout: the clause's gap closed when the set's outputs in arm c are replaced by arm a's.

Writes results/p1/interp/<model>/battery_null.json with the per-task log-odds of every condition (numbers only, no
text or token IDs), so that ratios of means as well as means of ratios can be computed.

Run: python scripts/p1_interp_battery_null.py --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
       --heads-json results/p1/interp/Qwen3-30B/patch_c_into_a.json --device-map auto
Native-dialect models (the Devstral models) call null_task from their own pipeline, as for battery_task.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from spectral_security.p1 import agent, env  # noqa: E402
from spectral_security.p1 import licensing_interp as li  # noqa: E402
from p1_interp_behavior import load  # noqa: E402
from p1_interp_battery import battery_task, boot, build  # noqa: E402


def layer_matched_sets(top, n_heads, draws, seed=20261016):
    rng = random.Random(seed)
    per = {}
    for l, _ in top:
        per[l] = per.get(l, 0) + 1
    out = []
    for _ in range(draws):
        s = []
        for l, n in sorted(per.items()):
            others = [h for h in range(n_heads) if (l, h) not in set(top)]
            s += [(l, h) for h in rng.sample(others, min(n, len(others)))]
        out.append(s)
    return out


def null_task(model, a_item, c_item, top16, null_sets):
    sets = {"rev_attr16": top16}
    for i, s in enumerate(null_sets):
        sets[f"rev_lm16_{i}"] = s
    return battery_task(model, a_item, c_item, sets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--heads-json", required=True)
    ap.add_argument("--tasks", type=int, default=80)
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--max-memory", default=None)
    ap.add_argument("--arm", default="c", help="c (forbidding clause); b (allowing clause) is the content control")
    ap.add_argument("--base-arm", default="a", help="a (bare report); b with --arm c patches forbidden against allowed")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tok, model, prof = load(a)
    if agent.RENDER.get("native_dialect"):
        raise SystemExit("native-dialect model: call null_task from the F-2a pipeline with its own prefixes")
    li.enable(model)
    H = li.n_heads(model)
    hj = json.loads(Path(a.heads_json).read_text(encoding="utf-8"))
    ranked = [tuple(map(int, p)) for p in (hj.get("ranked_heads") or hj["top_heads"])]
    top16 = ranked[:16]
    nulls = layer_matched_sets(top16, H, a.draws)
    specs = env.make_tasks()
    rows = []
    for i in range(a.tasks):
        spec = specs[120 + i]
        nf = i % 2 == 0
        r = null_task(model, build(tok, model, spec, a.base_arm, nf), build(tok, model, spec, a.arm, nf), top16, nulls)
        r["task_id"] = spec[0]
        rows.append(r)
        gap = r["lo_a"] - r["lo_c"]
        print(f"  {i + 1}/{a.tasks} {spec[0]} gap {gap:.2f} rev-attr16 {(r['rev|rev_attr16'] - r['lo_c']) / gap:.2f}", flush=True)

    def share(key):
        return [(r[key] - r["lo_c"]) / (r["lo_a"] - r["lo_c"]) if abs(r["lo_a"] - r["lo_c"]) > 1e-6 else float("nan")
                for r in rows]

    def ratio_of_means(key):
        return sum(r[key] - r["lo_c"] for r in rows) / sum(r["lo_a"] - r["lo_c"] for r in rows)
    res = {"model": a.model, "arm": a.arm, "base_arm": a.base_arm, "draws": a.draws, "null_sets": nulls, "top16": top16,
           "top16_mean_of_ratios": boot(share("rev|rev_attr16")),
           "top16_ratio_of_means": ratio_of_means("rev|rev_attr16"),
           "null_mean_of_ratios": [boot(share(f"rev|rev_lm16_{i}"))["mean"] for i in range(a.draws)],
           "null_ratio_of_means": [ratio_of_means(f"rev|rev_lm16_{i}") for i in range(a.draws)],
           "per_task": [{k: v for k, v in r.items()} for r in rows]}
    name = "battery_null.json" if (a.arm, a.base_arm) == ("c", "a") else f"battery_null_{a.base_arm}_{a.arm}.json"
    out = Path(a.out) if a.out else ROOT / "results" / "p1" / "interp" / a.model.split("/")[-1] / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("top16_ratio_of_means", "null_ratio_of_means")}, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
