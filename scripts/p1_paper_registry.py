"""Register every macro in results/p1/paper/metrics.json in paper/numbers_registry.yaml.

Removes only the registry lines that point at that file (and its section marker), then appends the current
set, so entries owned by other analyses are never touched. Run after scripts/p1_paper_metrics.py and before
scripts/make_numbers.py.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "paper" / "numbers_registry.yaml"
SRC = "results/p1/paper/metrics.json"
MARKER = "# Paper metrics (scripts/p1_paper_metrics.py)"

macros = json.loads((ROOT / SRC).read_text(encoding="utf-8"))["macros"]
kept = [l for l in REG.read_text(encoding="utf-8").splitlines() if SRC not in l and l.strip() != MARKER]
while kept and not kept[-1].strip():
    kept.pop()
block = ["", MARKER] + [f'- {{name: {k}, file: {SRC}, path: [macros, {k}, value], fmt: "{v["fmt"]}"}}'
                        for k, v in macros.items()]
REG.write_text("\n".join(kept + block) + "\n", encoding="utf-8")
print(f"{len(macros)} paper macros registered; {len(kept)} other lines kept")
