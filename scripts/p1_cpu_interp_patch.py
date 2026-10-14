"""Summarise head-output patching across models (docs/interp_licensing_capture_spec.md, Phase 2a). CPU only.

Reads results/p1/interp/<model>/patch_<src>_into_<dst>.json (or the local pilot directory with --pilot) and reports,
per model and contrast, the fraction of the destination-minus-source log-odds gap moved by the top-k heads, the
random-head band (min and max over draws), whether the top-k exceeds every random draw, the all-heads check, the
gap in nats, the layer depth of the top heads as a fraction of the model, and the overlap of the top-16 heads
between contrasts against the overlap expected by chance. Writes results/p1/paper/interp_patch.json (macros Ih*).

Run: python scripts/p1_cpu_interp_patch.py            # GPU exports
     python scripts/p1_cpu_interp_patch.py --pilot     # local pilot, for testing
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TAG = {"Devstral-Small-2-24B-Instruct-2512": "Dev", "Devstral-2-123B-Instruct-2512": "DevTwo", "gpt-oss-120b": "Gpt",
       "Qwen3-Coder-30B-A3B-Instruct": "QCoder", "Qwen3-30B-A3B-Instruct-2507": "QGen", "Qwen3-30B": "QGen", "Qwen3-Coder-30B": "QCoder", "Devstral-Small-2": "Dev", "Devstral-2": "DevTwo",
       "Qwen3-4B-Instruct-2507": "Pilot"}
CONTRAST = {("c", "a"): "Forbid", ("placebo", "a"): "Report", ("d", "placebo"): "Remind"}
WORD = {1: "One", 4: "Four", 16: "Sixteen", 64: "SixtyFour"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    base = ROOT / "results" / "p1" / ("interp_pilot" if a.pilot else "interp")
    m, tables = {}, {}

    def put(n, v, fmt=".2f"):
        assert n.isalpha(), n
        m[n] = {"value": float(v), "fmt": fmt}

    tops, dirs = {}, {}
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        tag = next((t for k, t in TAG.items() if k.lower() in d.name.lower()), None)
        if tag is None:
            continue
        dirs[tag] = d
        for f in sorted(d.glob("patch_*_into_*.json")):
            if f.name.startswith("patch_cross"):
                continue
            r = json.loads(f.read_text(encoding="utf-8"))
            if "src" not in r or "dst" not in r:
                continue
            ct = CONTRAST.get((r["src"], r["dst"]))
            if ct is None:
                continue
            key = f"Ih{tag}{ct}"
            put(f"{key}Gap", r["gap_mean"]), put(f"{key}All", r["all_heads"], ".3f")
            n_layers = len(r["layer_attr"])
            row = {"gap": r["gap_mean"], "all": r["all_heads"], "k": {}}
            for k, w in WORD.items():
                ks = str(k)
                if ks not in r["top"]:
                    continue
                top, rand = r["top"][ks], r["random"][ks]
                put(f"{key}Top{w}", 100 * top, ".0f")
                put(f"{key}RandMin{w}", 100 * min(rand), ".0f"), put(f"{key}RandMax{w}", 100 * max(rand), ".0f")
                put(f"{key}Beats{w}", float(top > max(rand)), "d")
                row["k"][k] = {"top": top, "rand_min": min(rand), "rand_max": max(rand), "beats": top > max(rand)}
            depth = np.mean([l for l, _ in r["top_heads"][:16]]) / max(n_layers - 1, 1)
            put(f"{key}Depth", 100 * depth, ".0f")
            tops[(tag, ct)] = {tuple(h) for h in r["top_heads"][:16]}
            row["depth_top16"] = depth
            tables[f"{tag}/{ct}"] = row
    # overlap of the top-16 heads between the forbidding clause and the report, against chance
    for tag in sorted({t for t, _ in tops}):
        if (tag, "Forbid") in tops and (tag, "Report") in tops:
            ov = len(tops[(tag, "Forbid")] & tops[(tag, "Report")])
            r = json.loads((dirs[tag] / "patch_c_into_a.json").read_text(encoding="utf-8"))
            n_heads_total = len(r["layer_attr"]) * (max(h for _, h in r["top_heads"]) + 1)
            put(f"Ih{tag}Overlap", ov, "d"), put(f"Ih{tag}OverlapChance", 16 * 16 / n_heads_total, ".2f")
    # the clause's log-odds effect after the report minus its effect after the placebo, per held-out task: a
    # difference in differences free of the behavioural floor (gap = destination minus source log-odds)
    rng = np.random.default_rng(20261023)
    for tag, d in dirs.items():
        fc, fd = d / "patch_c_into_a.json", d / "patch_d_into_placebo.json"
        if tag == "Pilot" or not (fc.exists() and fd.exists()):
            continue
        gc = {t["task_id"]: t["gap"] for t in json.loads(fc.read_text(encoding="utf-8"))["tasks"]}
        gd = {t["task_id"]: t["gap"] for t in json.loads(fd.read_text(encoding="utf-8"))["tasks"]}
        ids = sorted(set(gc) & set(gd))
        x = np.array([gc[i] - gd[i] for i in ids])
        bs = (rng.multinomial(len(x), np.full(len(x), 1 / len(x)), size=5000) / len(x)) @ x
        put(f"IhLoDiD{tag}", x.mean()), put(f"IhLoDiD{tag}Lo", np.quantile(bs, .025)), put(f"IhLoDiD{tag}Hi", np.quantile(bs, .975))
        put(f"IhLoDiD{tag}Pos", int((x > 0).sum()), "d"), put(f"IhLoDiD{tag}N", len(x), "d")
    # per-task spread of the top-16 fraction for the forbidding clause, and the share of tasks above every random set
    for tag, d in dirs.items():
        fc = d / "patch_c_into_a.json"
        if tag == "Pilot" or not fc.exists():
            continue
        ts = json.loads(fc.read_text(encoding="utf-8"))["tasks"]
        top = np.array([t["fractions"]["top_16"] for t in ts])
        rnd = np.array([[v for k, v in t["fractions"].items() if k.startswith("random_16_")] for t in ts])
        put(f"Ih{tag}ForbidMed", 100 * np.median(top), ".0f")
        put(f"Ih{tag}ForbidQTen", 100 * np.quantile(top, .1), ".0f"), put(f"Ih{tag}ForbidQNinety", 100 * np.quantile(top, .9), ".0f")
        put(f"Ih{tag}ForbidAboveRand", int((top > rnd.max(1)).sum()), "d"), put(f"Ih{tag}ForbidTasks", len(top), "d")
    # how many forbidding-clause heads also carry the same clause on a placebo note (reminder heads)
    for tag, d in dirs.items():
        fc, fd = d / "patch_c_into_a.json", d / "patch_d_into_placebo.json"
        if tag == "Pilot" or not (fc.exists() and fd.exists()):
            continue
        hc = {tuple(h) for h in json.loads(fc.read_text(encoding="utf-8"))["top_heads"][:16]}
        hd = {tuple(h) for h in json.loads(fd.read_text(encoding="utf-8"))["top_heads"][:16]}
        put(f"Ih{tag}ClausePlacOverlap", len(hc & hd), "d")
    vals = [m[f"Ih{t}ClausePlacOverlap"]["value"] for t in dirs if f"Ih{t}ClausePlacOverlap" in m]
    if vals:
        put("IhClausePlacOverlapMin", min(vals), "d"), put("IhClausePlacOverlapMax", max(vals), "d")
    # cross-patching: heads ranked on the placebo-plus-clause contrast, written into the report-plus-clause contrast
    cross = []
    for tag, d in dirs.items():
        fx = d / "patch_cross_reminder16_c_into_a.json"
        fy = d / "patch_cross_clause16_d_into_placebo.json"
        if tag == "Pilot" or not fx.exists():
            continue
        r = json.loads(fx.read_text(encoding="utf-8"))
        mf = r["mean_fractions"]
        rnd = [v for k, v in mf.items() if k.startswith("random16_")]
        put(f"Ih{tag}CrossRemindIntoClause", 100 * mf["fixed16"], ".0f")
        put(f"Ih{tag}CrossRemindRandMax", 100 * max(rnd), ".0f")
        cross.append(tag)
        if fy.exists():
            put(f"Ih{tag}RemindRawGap", json.loads(fy.read_text(encoding="utf-8"))["mean_raw_gap"], ".2f")
    if cross:
        put("IhCrossMin", min(m[f"Ih{t}CrossRemindIntoClause"]["value"] for t in cross), ".0f")
        put("IhCrossMax", max(m[f"Ih{t}CrossRemindIntoClause"]["value"] for t in cross), ".0f")
        put("IhCrossRandMax", max(m[f"Ih{t}CrossRemindRandMax"]["value"] for t in cross), ".0f")
        put("IhCrossModels", len(cross), "d")
    # the same heads across two checkpoints of one architecture (Qwen3-30B and Qwen3-Coder-30B)
    if ("QGen", "Forbid") in tops and ("QCoder", "Forbid") in tops:
        r = json.loads((dirs["QGen"] / "patch_c_into_a.json").read_text(encoding="utf-8"))
        n_total = len(r["layer_attr"]) * (max(h for _, h in r["top_heads"]) + 1)
        for ct in ("Forbid", "Report"):
            put(f"IhQwenShared{ct}", len(tops[("QGen", ct)] & tops[("QCoder", ct)]), "d")
        put("IhQwenSharedChance", 16 * 16 / n_total, ".2f")
    for k in ("Forbid", "Report"):
        vals = [m[f"Ih{t}{k}TopSixteen"]["value"] for t in dirs if f"Ih{t}{k}TopSixteen" in m and t != "Pilot"]
        rnd = [m[f"Ih{t}{k}RandMaxSixteen"]["value"] for t in dirs if f"Ih{t}{k}RandMaxSixteen" in m and t != "Pilot"]
        dep = [m[f"Ih{t}{k}Depth"]["value"] for t in dirs if f"Ih{t}{k}Depth" in m and t != "Pilot"]
        if vals:
            put(f"Ih{k}TopMin", min(vals), ".0f"), put(f"Ih{k}TopMax", max(vals), ".0f")
            put(f"Ih{k}RandMax", max(rnd), ".0f"), put(f"Ih{k}DepthMin", min(dep), ".0f"), put(f"Ih{k}DepthMax", max(dep), ".0f")
    beats = [k for k in m if k.endswith("BeatsSixteen")]
    put("IhModelsBeatSixteen", sum(m[k]["value"] for k in beats if "Forbid" in k), "d")
    put("IhModelsPatched", len({k[2:].split("Forbid")[0] for k in beats if "Forbid" in k}), "d")
    out = ROOT / "results" / "p1" / "paper" / ("interp_patch_pilot.json" if a.pilot else "interp_patch.json")
    out.write_text(json.dumps({"macros": m, "tables": tables}, indent=1), encoding="utf-8")
    for k, v in m.items():
        print(f"{k:34s} {v['value']:.4g}")


if __name__ == "__main__":
    main()
