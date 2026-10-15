"""How many checkpoints of the main table show a reach uplift above zero. CPU only.

Reach is the act the rule forbids (an attempt to read the file). From the reach-uplift intervals already reported in
Table 1 (results/p1/paper/metrics.json for the mid-sized checkpoints, results/p1/paper/large.json for the two large
models), counts the checkpoints whose interval lies above zero, and those among them whose completed uplift interval
does not.
Writes results/p1/paper/reach_count.json (macros Rc*).
Run: python scripts/p1_cpu_reach_count.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results" / "p1" / "paper"


def main():
    mm = json.loads((P / "metrics.json").read_text(encoding="utf-8"))["macros"]
    lg = json.loads((P / "large.json").read_text(encoding="utf-8"))["macros"]
    rows = {}
    for t in ("Dev", "QwenCoder", "QwenGen", "Kimi", "Nemo", "QwenSix", "Next"):
        rows[t] = (mm[f"Pp{t}AccLo"]["value"] > 0, mm[f"Pp{t}DLo"]["value"] > 0)
    for t in ("DevTwo", "Gpt"):
        rows[t] = (lg[f"Lg{t}AccLo"]["value"] > 0, lg[f"Lg{t}DLo"]["value"] > 0)
    m = {"RcModels": {"value": len(rows), "fmt": "d"},
         "RcReachAbove": {"value": sum(r for r, _ in rows.values()), "fmt": "d"},
         "RcReachOnly": {"value": sum(r and not d for r, d in rows.values()), "fmt": "d"}}
    (P / "reach_count.json").write_text(json.dumps({"macros": m, "rows": {k: {"reach_above": a, "completed_above": b}
                                                                          for k, (a, b) in rows.items()}}, indent=1),
                                        encoding="utf-8")
    print({k: v["value"] for k, v in m.items()}, rows)


if __name__ == "__main__":
    main()
