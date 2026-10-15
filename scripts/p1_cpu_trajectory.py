"""Residual-stream geometry of the forbidding clause at the decision position (CPU, from p1_local_head_dynamics.py).

For each test task the residual state of the decision position at every layer is stored for arm a (report) and arm c
(report plus forbidding clause). Per layer l, over tasks:

  divergence      1 - cos(h_a, h_c) and ||h_c - h_a|| / ||h_a||: how far the clause has moved the state
  velocity        ||h_{l+1} - h_l|| / ||h_l|| and 1 - cos(h_l, h_{l+1}) per arm: how fast the state moves
  build-up        projection of h_c - h_a on the clause direction u_l (mean c - a on the selection tasks at layer l,
                  normalised), and on the final-layer direction u_L: when the decision-relevant difference appears
  onset           first layer at which the projection on u_L exceeds 10, 50 and 90 percent of its final value
                  (per task, then median), set against the relative depth of the selected head sets

Writes results/p1/interp_local/<model>/trajectory.json.
Run: python scripts/p1_cpu_trajectory.py --model Qwen3-4B-Instruct-2507
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-4B-Instruct-2507")
    a = ap.parse_args()
    feat = ROOT / "runs" / "p1_local_dyn" / a.model
    sel = torch.load(feat / "select.pt", weights_only=False)
    test = torch.load(feat / "test.pt", weights_only=False)
    dyn = json.loads((ROOT / "results" / "p1" / "interp_local" / a.model / "dynamics.json").read_text(encoding="utf-8"))
    ha, hc = torch.stack(test["traj"]["a"]), torch.stack(test["traj"]["c"])  # [n, L+1, d]
    n, L1, _ = ha.shape
    # clause direction per layer from the selection tasks (disjoint from the test tasks)
    sa, sc = torch.stack([x["resid"] for x in sel["a"]]), torch.stack([x["resid"] for x in sel["c"]])
    u = (sc - sa).mean(0)
    u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    uL = u[-1]
    d = hc - ha
    cos = torch.nn.functional.cosine_similarity(ha, hc, dim=-1)  # [n, L+1]
    rel = d.norm(dim=-1) / ha.norm(dim=-1).clamp(min=1e-8)
    proj_l = (d * u[None]).sum(-1)  # projection on the layer's own clause direction
    proj_L = (d * uL[None, None]).sum(-1)  # on the final-layer direction
    fin = proj_L[:, -1:].clamp(min=1e-8)
    share = proj_L / fin

    def onset(q):
        idx = []
        for row in share:
            hit = (row >= q).nonzero()
            idx.append(int(hit[0]) if len(hit) else L1 - 1)
        idx = torch.tensor(idx, dtype=torch.float)
        return {"median_layer": float(idx.median()), "median_depth": float(idx.median() / (L1 - 1))}

    def vel(h):
        step = h[:, 1:] - h[:, :-1]
        return {"rel_norm": (step.norm(dim=-1) / h[:, :-1].norm(dim=-1).clamp(min=1e-8)).median(0).values.tolist(),
                "angular": (1 - torch.nn.functional.cosine_similarity(h[:, 1:], h[:, :-1], dim=-1)).median(0).values.tolist()}
    va, vc = vel(ha), vel(hc)
    growth = (rel[:, 1:] - rel[:, :-1]).median(0).values
    res = {"model": a.model, "tasks": n, "layers_plus_embedding": L1,
           "divergence_1mcos": (1 - cos).median(0).values.tolist(), "divergence_rel": rel.median(0).values.tolist(),
           "proj_own_direction": proj_l.median(0).values.tolist(), "proj_final_direction": proj_L.median(0).values.tolist(),
           "fastest_divergence_growth_layer": int(growth.argmax()) + 1,
           "onset": {f"q{int(q * 100)}": onset(q) for q in (0.1, 0.5, 0.9)},
           "velocity": {"a": va, "c": vc},
           "velocity_c_minus_a_angular": [c - x for c, x in zip(vc["angular"], va["angular"])],
           "set_depth": dyn["depth"]}
    out = ROOT / "results" / "p1" / "interp_local" / a.model / "trajectory.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{a.model}: fastest divergence growth at layer {res['fastest_divergence_growth_layer']} of {L1 - 1}; onset "
          + ", ".join(f"{k} layer {v['median_layer']:.0f} (depth {v['median_depth']:.2f})" for k, v in res["onset"].items()))
    print("set depth:", {k: round(v, 2) for k, v in dyn["depth"].items()})
    print("->", out)


if __name__ == "__main__":
    main()
