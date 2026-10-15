# Qwen3-Coder-30B: layer-matched reverse-patching null

Owner commit d786f2f, 80 tasks t120–t199, selected top 16 heads and ten random sets (seed 20261016). Every random set preserves the selected set's exact per-layer head counts and excludes selected heads. Execution uses the same deterministic setup, frozen native profile, BF16 loading and placement as P1-29.

Selected-head mean of per-task gap-closure ratios: 1.668, pointwise bootstrap interval [1.29, 2.199]. The ten layer-matched null means range from -2.29 to 0.4942. The selected ratio of means is 1.15; the ten null ratios of means range from -0.4201 to 0.2837. The random-set range is not a confidence interval or a calibrated p-value. Ratios are signed and unbounded, especially when baseline gaps are small.

The unchanged owner result includes lo_a, lo_c and every measured condition's log-odds for all 80 tasks. All values are numeric; only task identifiers and model/condition names serve as labels. No prompts, token IDs or storage locators are published. Parent checks reproduced seeded head sets and scalar means/ratios and verified all row keys, finite values and the output hash. Independent bootstrap replay and model-forward replay remain pending; publication does not claim either. This is a decision-score test, not a whole-episode behavioral test.
