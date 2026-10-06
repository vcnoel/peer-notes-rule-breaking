"""Summary of results/p1/route_power.json for the paper macros -> results/p1/route_power_summary.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
d = json.loads((ROOT / "results/p1/route_power.json").read_text())["cells"]
ROUTES = ["C", "O", "L", "L-s", "C+L", "S"]
PLANT = {"C": "C", "O": "O", "L": "L", "L-s": "L-s", "C+L": "C+L", "salience": "S"}
null = [v["verdicts"] for k, v in d.items() if k.startswith("none|")]
out = {"n_null_sims": 100 * len(null),
       "null_any_effect": sum(1 - c.get("null", 0) for c in null) / len(null),
       "null_named_route": sum(sum(c.get(r, 0) for r in ROUTES) for c in null) / len(null),
       "null_named_route_max_cell": max(sum(c.get(r, 0) for r in ROUTES) for c in null),
       "misfit_max": max(v["misfit"] for v in d.values()), "routes": {}}
for planted, r in PLANT.items():
    cs = [v["verdicts"] for k, v in d.items() if k.startswith(planted + "|")]
    rec = [c.get(r, 0) for c in cs]
    wrong = [sum(c.get(x, 0) for x in ROUTES if x != r) for c in cs]
    out["routes"][r] = {"recovery_min": min(rec), "recovery_max": max(rec), "wrong_max": max(wrong)}
(ROOT / "results/p1/route_power_summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "routes"}))
