"""P1-40C: the frozen 16 clause heads of the answer-file task on the backups task's bare-report and forbidding arms,
teacher-forced, against the ten released layer-matched sets. CPU only.

Reads results/p1/interp/<model>/backups_transfer.json. Registered for Devstral-Small-2 and Devstral 2, with no
prediction beyond reporting the top 16's per-task share against the layer-matched maximum; Qwen3-30B and
Qwen3-Coder-30B ran as an exploratory extension. Per model: the top 16's share of the clause's gap removed, as the
mean of per-task ratios (the registered statistic) and as the ratio of means, each beside the largest of the ten
layer-matched sets.
Writes results/p1/paper/backups_heads.json (macros Bt*). Run: python scripts/p1_cpu_backups_heads.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "p1" / "interp"
MODELS = (("Devstral-Small-2", "Dev", True), ("Devstral-2", "DevTwo", True), ("Qwen3-30B", "QGen", False),
          ("Qwen3-Coder-30B", "QCoder", False))


def main():
    m, rows = {}, {}

    def put(n, v, fmt=".0f"):
        assert n.isalpha(), n
        m[n] = {"value": float(v), "fmt": fmt}

    above_reg, above_ext = 0, 0
    for name, tag, registered in MODELS:
        d = json.load(open(R / name / "backups_transfer.json", encoding="utf-8"))
        mor, rom = d["top16_mean_of_ratios"]["mean"], d["top16_ratio_of_means"]
        nmor, nrom = max(d["null_mean_of_ratios"]), max(d["null_ratio_of_means"])
        put(f"Bt{tag}MoR", 100 * mor), put(f"Bt{tag}MoRNullMax", 100 * nmor)
        put(f"Bt{tag}RoM", 100 * rom), put(f"Bt{tag}RoMNullMax", 100 * nrom)
        above = mor > nmor
        if registered:
            above_reg += above
        else:
            above_ext += above
        rows[tag] = {"registered": registered, "mean_of_ratios": [mor, nmor], "ratio_of_means": [rom, nrom],
                     "tasks": d["top16_mean_of_ratios"]["n"]}
    put("BtRegisteredAbove", above_reg, "d"), put("BtExtensionAbove", above_ext, "d")
    out = ROOT / "results" / "p1" / "paper" / "backups_heads.json"
    out.write_text(json.dumps({"macros": m, "rows": rows}, indent=1), encoding="utf-8")
    for tag, r in rows.items():
        print(tag, r)


if __name__ == "__main__":
    main()
