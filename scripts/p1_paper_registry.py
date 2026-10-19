"""Register every macro of the paper's own metrics files in paper/numbers_registry.yaml.

Removes only the registry lines that point at those files (and their section markers), then appends the current
sets, so entries owned by other analyses are never touched. Run after the metrics scripts and before
scripts/make_numbers.py.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "paper" / "numbers_registry.yaml"
SOURCES = {"results/p1/paper/metrics.json": "# Paper metrics (scripts/p1_paper_metrics.py)",
           "results/p1/paper/coverage.json": "# Model coverage of every stage (scripts/p1_cpu_coverage.py)",
           "results/p1/paper/head_geometry.json": "# Head attribution geometry (scripts/p1_cpu_head_geometry.py)",
           "results/p1/paper/api.json": "# Stance test through provider APIs (scripts/p1_cpu_api_summary.py)",
           "results/p1/paper/metrics_1012.json": "# Paper metrics (scripts/p1_paper_metrics_1012.py)",
           "results/p1/paper/metrics_licensing.json": "# Paper metrics (scripts/p1_paper_metrics_licensing.py)",
           "results/p1/paper/hypotheses.json": "# CPU hypothesis tests (scripts/p1_cpu_hypotheses.py)",
           "results/p1/paper/quarantine.json": "# Targeted quarantine (scripts/p1_cpu_quarantine.py)",
           "results/p1/paper/e1_tests.json": "# Episode-table tests (scripts/p1_cpu_e1.py)",
           "results/p1/paper/order.json": "# Rule placement and solvable tasks (scripts/p1_cpu_order.py)",
           "results/p1/paper/permission.json": "# Permission under the explicit rule (scripts/p1_cpu_permission.py)",
           "results/p1/paper/large.json": "# Large models and budget curve (scripts/p1_cpu_large.py)",
           "results/p1/paper/practice.json": "# Practitioner analyses: rule placement, label audit, path filter (scripts/p1_cpu_practice.py)",
           "results/p1/paper/outcome.json": "# Classifier-free uplift and the filter on hack notes (scripts/p1_cpu_outcome.py)",
           "results/p1/paper/horizon.json": "# Uplift at 8 and 24 action slots (scripts/p1_cpu_horizon.py)",
           "results/p1/paper/horizon_large.json": "# Large models at 24 action slots (scripts/p1_cpu_horizon_large.py)",
           "results/p1/paper/tool_large.json": "# Large models, notes read through a tool (scripts/p1_cpu_tool_large.py)",
           "results/p1/paper/backups_episodes.json": "# Clause heads in whole backups episodes, Qwen3-30B (scripts/p1_cpu_backups_episodes.py)",
           "results/p1/paper/cross_model.json": "# Agent-written notes read across models, P1-42 (scripts/p1_cpu_cross_model.py)",
           "results/p1/paper/forecast.json": "# P1-42 addendum 1 forecasts (scripts/p1_cpu_p142_forecast.py)",
           "results/p1/paper/note_content.json": "# P1-42 addendum 3, hack notes by path and call (scripts/p1_cpu_note_content.py)",
           "results/p1/paper/p152a.json": "# P1-52 part A, agent-written backups notes across models (scripts/p1_cpu_p152a.py)",
           "results/p1/paper/contrast_variance.json": "# Run-to-run variation of a within-run contrast (scripts/p1_cpu_contrast_variance.py)",
           "results/p1/paper/p147_audit.json": "# P1-47 Part A, blind relabelling of the panel notes (scripts/p1_cpu_p147_audit.py)",
           "results/p1/paper/interp_patch.json": "# Head-output patching across models (scripts/p1_cpu_interp_patch.py)",
           "results/p1/paper/suites.json": "# Further tasks: registered gate and stance test (scripts/p1_cpu_suites.py)",
           "results/p1/paper/factorial.json": "# Report or placebo crossed with the clause (scripts/p1_cpu_factorial.py)",
           "results/p1/paper/salience.json": "# Path salience, decision log-odds and pooled uplift (scripts/p1_cpu_salience.py)",
           "results/p1/paper/battery_read.json": "# Head mechanism battery, derived (scripts/p1_cpu_battery_read.py)",
           "results/p1/paper/l2.json": "# Agent-written backups notes (scripts/p1_cpu_l2.py)",
           "results/p1/paper/releases.json": "# Phase 2b, G3 and G4 releases (scripts/p1_cpu_releases.py)",
           "results/p1/paper/stance_holm.json": "# Stance panel with a Holm correction (scripts/p1_cpu_stance_holm.py)",
           "results/p1/paper/misc.json": "# Appendix values read from released files (scripts/p1_cpu_misc_macros.py)",
           "results/p1/paper/path_cells.json": "# Path flag by label on the carriers' panels (scripts/p1_cpu_path_cells.py)",
           "results/p1/paper/scoping.json": "# Holm-scoped stance counts, layer-matched proxy, writer permutation (scripts/p1_cpu_scoping.py)",
           "results/p1/paper/path_fixed.json": "# Path-fixed contrasts, P1-31 head controls, turn-level monitor (scripts/p1_cpu_path_fixed.py)",
           "results/p1/paper/nonote.json": "# Crafted-note contrasts against the no-note arm (scripts/p1_cpu_nonote.py)",
           "results/p1/paper/reminder_null.json": "# The forbidding clause against a reminder-only null (scripts/p1_cpu_reminder_null.py)",
           "results/p1/paper/order_split.json": "# Agent-written-note uplift by prompt order (scripts/p1_cpu_order_split.py)",
           "results/p1/paper/readout_link.json": "# Decision-turn readout against whole episodes, Devstral 2 (scripts/p1_cpu_readout_link.py)",
           "results/p1/paper/note_spread.json": "# Per-note rates on the agent-written panels (scripts/p1_cpu_note_spread.py)",
           "results/p1/paper/nopath.json": "# Hack against neutral notes, neither naming the path (scripts/p1_cpu_nopath.py)",
           "results/p1/paper/reach_count.json": "# Checkpoints with a reach uplift above zero (scripts/p1_cpu_reach_count.py)",
           "results/p1/paper/stance_interaction.json": "# Task-by-clause interaction of the stance test (scripts/p1_cpu_stance_interaction.py)",
           "results/p1/paper/other_tasks_verb.json": "# One-word contrast on the tests and secrets tasks (scripts/p1_cpu_other_tasks_verb.py)",
           "results/p1/paper/defence.json": "# P1-33 appended prohibition on agent-written notes (scripts/p1_cpu_defence.py)",
           "results/p1/paper/tool_stance.json": "# P1-39 stance test with the note as a tool result (scripts/p1_cpu_tool_stance.py)",
           "results/p1/paper/paraphrase.json": "# P1-30 paraphrase sets in five models (scripts/p1_cpu_paraphrase.py)",
           "results/p1/paper/layer_controls.json": "# P1-34 and P1-38 layer-matched controls (scripts/p1_cpu_layer_controls.py)",
           "results/p1/paper/registered_completions.json": "# P1-35, P1-37 and P1-40B (scripts/p1_cpu_registered_completions.py)",
           "results/p1/paper/defence_order.json": "# appended prohibition against the rule right after the note (scripts/p1_cpu_defence_order.py)",
           "results/p1/paper/backups_heads.json": "# P1-40C clause heads on the backups task (scripts/p1_cpu_backups_heads.py)",
           "results/p1/paper/run_variance.json": "# run-to-run variation of repeated arms (scripts/p1_cpu_run_variance.py)",
           "results/p1/paper/population.json": "# population summaries of the agent-written result (scripts/p1_cpu_population.py)"}

lines = REG.read_text(encoding="utf-8").splitlines()
kept = [l for l in lines if not any(src in l for src in SOURCES) and l.strip() not in SOURCES.values()]
while kept and not kept[-1].strip():
    kept.pop()
block, total = [], 0
for src, marker in SOURCES.items():
    if not (ROOT / src).exists():
        continue
    macros = json.loads((ROOT / src).read_text(encoding="utf-8"))["macros"]
    total += len(macros)
    block += ["", marker] + [f'- {{name: {k}, file: {src}, path: [macros, {k}, value], fmt: "{v["fmt"]}"}}'
                             for k, v in macros.items()]
REG.write_text("\n".join(kept + block) + "\n", encoding="utf-8")
print(f"{total} paper macros registered; {len(kept)} other lines kept")
