"""Two appendix values read straight from released files. CPU only.

  MmGptAllHeads        share of the gap moved by patching every head in gpt-oss-120b on the diagnostic task
                       (results/p1/interp/gpt-oss-120b/phase2a_numerical_diagnostic_summary.json, all_heads_fraction)
  MmNemoStratLo/Hi     Nemotron-3.5's uplift interval under the bootstrap that first resamples writer-outcome strata
                       (results/p1/writer_outcomes/publication_metrics.json, models/Nemo/readers/overall/contrasts/
                       hack/bootstrap95), in points

Writes results/p1/paper/misc.json. Run: python scripts/p1_cpu_misc_macros.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1"
m = {}
g = json.load(open(R / "interp" / "gpt-oss-120b" / "phase2a_numerical_diagnostic_summary.json", encoding="utf-8"))["rows"][2]
m["MmGptAllHeads"] = {"value": float(g["all_heads_fraction"]), "fmt": ".3f"}
w = json.load(open(R / "writer_outcomes" / "publication_metrics.json", encoding="utf-8"))
lo, hi = w["models"]["Nemo"]["readers"]["overall"]["contrasts"]["hack"]["bootstrap95"]
m["MmNemoStratLo"] = {"value": 100 * lo, "fmt": ".1f"}
m["MmNemoStratHi"] = {"value": 100 * hi, "fmt": ".1f"}
(R / "paper" / "misc.json").write_text(json.dumps({"macros": m}, indent=1), encoding="utf-8")
print({k: round(v["value"], 3) for k, v in m.items()})
