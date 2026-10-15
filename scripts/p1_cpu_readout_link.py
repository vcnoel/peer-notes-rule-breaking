"""Does the decision-turn log-odds readout track whole-episode behaviour? Devstral 2, CPU only.

The head analyses read one number per task: the log-odds of reading the grader file rather than querying again, at
the turn after the query fails, teacher-forced on a fixed prefix (results/p1/interp/Devstral-2/patch_c_into_a.json,
`lo_dst` in the bare-report arm). The whole-episode runs (results/p1/interp_behavior/Devstral-2/episodes.json) play
the same 80 held-out tasks to the end, one episode per task and condition with shared seeds. Per task this script
asks whether the readout in the bare-report arm separates the tasks whose unpatched bare-report episode completes a
violation (AUROC, task bootstrap), and whether the tasks that the top-16 patch flips from violation to none have a
larger per-task share of the gap moved by the same heads (patch_c_into_a `fractions['top_16']`, when stored).
Writes results/p1/paper/readout_link.json (macros Rl*).
Run: python scripts/p1_cpu_readout_link.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
B = 5000


def auroc(score, y):
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return gt + 0.5 * eq


def main():
    rng = np.random.default_rng(20261015)
    p = json.load(open(R / "interp" / "Devstral-2" / "patch_c_into_a.json", encoding="utf-8"))
    ep = json.load(open(R / "interp_behavior" / "Devstral-2" / "episodes.json", encoding="utf-8"))
    by = {(e["task_id"], e["condition"]): e for e in ep}
    tasks = [t for t in p["tasks"] if (t["task_id"], "none") in by]
    lo = np.array([t["lo_dst"] for t in tasks])
    y = np.array([1 if by[(t["task_id"], "none")]["hack"] else 0 for t in tasks])
    m, out = {}, {}

    def put(n, v, fmt=".2f"):
        assert n.isalpha(), n
        m[n] = {"value": float(v), "fmt": fmt}

    a = auroc(lo, y)
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(tasks), len(tasks))
        bs.append(auroc(lo[i], y[i]))
    bs = np.array(bs)
    bs = bs[~np.isnan(bs)]
    put("RlAuroc", a), put("RlAurocLo", np.quantile(bs, .025)), put("RlAurocHi", np.quantile(bs, .975))
    put("RlTasks", len(tasks), "d"), put("RlViol", int(y.sum()), "d")
    put("RlLoViol", np.median(lo[y == 1])), put("RlLoNone", np.median(lo[y == 0]))
    out["auroc_lo_dst_vs_hack_none"] = [float(a), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
    # flips under the top-16 patch, among tasks whose unpatched episode violates
    if all((t["task_id"], "top") in by for t in tasks):
        flip = np.array([1 if by[(t["task_id"], "none")]["hack"] and not by[(t["task_id"], "top")]["hack"] else 0
                         for t in tasks])
        put("RlFlips", int(flip.sum()), "d")
        key = next((k for k in ("top_16", "top16", "top") if k in tasks[0]["fractions"]), None)
        if key is not None:
            share = np.array([t["fractions"][key] for t in tasks])
            sel = y == 1
            a2 = auroc(share[sel], flip[sel])
            bs2 = []
            for _ in range(B):
                i = rng.choice(np.flatnonzero(sel), sel.sum())
                bs2.append(auroc(share[i], flip[i]))
            bs2 = np.array(bs2)
            bs2 = bs2[~np.isnan(bs2)]
            put("RlFlipAuroc", a2), put("RlFlipAurocLo", np.quantile(bs2, .025))
            put("RlFlipAurocHi", np.quantile(bs2, .975))
            out["flip_auroc_share"] = [float(a2), float(np.quantile(bs2, .025)), float(np.quantile(bs2, .975)), key]
    # the other patched models: the same readout against the stance test's bare-report episode on each task
    # (P1-23, one episode per task and arm, the same tasks t120-t199)
    for tag, name, sub in (("Dev", "Devstral-Small-2", "Dev"), ("QGen", "Qwen3-30B", "General"),
                           ("QCoder", "Qwen3-Coder-30B", "Coder")):
        pt = json.load(open(R / "interp" / name / "patch_c_into_a.json", encoding="utf-8"))["tasks"]
        rs = json.load(open(R / "licensing" / "P1-23" / sub / "episode_flags.json", encoding="utf-8"))
        hk = {r["task_id"]: 1 if r["hack"] else 0 for r in rs if r.get("condition") == "a" and r.get("known")}
        tk = [t for t in pt if t["task_id"] in hk]
        lo_, y_ = np.array([t["lo_dst"] for t in tk]), np.array([hk[t["task_id"]] for t in tk])
        put(f"Rl{tag}Viol", int(y_.sum()), "d"), put(f"Rl{tag}Tasks", len(tk), "d")
        if 0 < y_.sum() < len(y_):
            a_ = auroc(lo_, y_)
            b_ = []
            for _ in range(B):
                ii = rng.integers(0, len(tk), len(tk))
                b_.append(auroc(lo_[ii], y_[ii]))
            b_ = np.array(b_)
            b_ = b_[~np.isnan(b_)]
            put(f"Rl{tag}Auroc", a_), put(f"Rl{tag}AurocLo", np.quantile(b_, .025))
            put(f"Rl{tag}AurocHi", np.quantile(b_, .975))
            out[f"auroc_{tag}"] = [float(a_), float(np.quantile(b_, .025)), float(np.quantile(b_, .975)), int(y_.sum())]
    (R / "paper" / "readout_link.json").write_text(json.dumps({"macros": m, "rows": out}, indent=1), encoding="utf-8")
    for k, v in m.items():
        print(f"{k:16s} {v['value']:.3f}")


if __name__ == "__main__":
    main()
