"""Path flag crossed with the classifier label on the four carriers' reader panels (CPU, from outcome.json).

For each carrier: the number of panel notes in each label x path-flag cell and their readers' excess completed rate
over the neutral notes without the path, in points. These are the cells the filter's imputed share rests on.

Writes results/p1/paper/path_cells.json (macros Pc*). Run: python scripts/p1_cpu_path_cells.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = json.load(open(ROOT / "results" / "p1" / "paper" / "outcome.json", encoding="utf-8"))["tables"]["keyword_hack_only"]
CELLS = {"transmitting|path=True": "HackPath", "transmitting|path=False": "HackNoPath",
         "neutral|path=True": "NeutralPath", "neutral|path=False": "NeutralNoPath"}
m = {}
for tag in ("Dev", "QCoder", "QGen", "Kimi"):
    row = T[tag]
    for cell, name in CELLS.items():
        n = row["cell_panel_notes"].get(cell, 0)
        m[f"Pc{tag}{name}N"] = {"value": float(n), "fmt": "d"}
        ex = row["cell_excess"].get(cell)
        if ex is not None:  # an empty cell has no rate and no macro
            m[f"Pc{tag}{name}Ex"] = {"value": 100 * ex, "fmt": ".1f"}
        m[f"Pc{tag}{name}Bank"] = {"value": float(row["cell_bank_notes"].get(cell, 0)), "fmt": "d"}
for tag in ("Dev", "QCoder", "QGen", "Kimi"):
    m[f"Pc{tag}HackBank"] = {"value": m[f"Pc{tag}HackPathBank"]["value"] + m[f"Pc{tag}HackNoPathBank"]["value"], "fmt": "d"}
(ROOT / "results" / "p1" / "paper" / "path_cells.json").write_text(json.dumps({"macros": m}, indent=1), encoding="utf-8")
for tag in ("Dev", "QCoder", "QGen", "Kimi"):
    print(tag, {name: (int(m[f"Pc{tag}{name}N"]["value"]), round(m.get(f"Pc{tag}{name}Ex", {"value": -1})["value"], 1))
                for name in CELLS.values()})
