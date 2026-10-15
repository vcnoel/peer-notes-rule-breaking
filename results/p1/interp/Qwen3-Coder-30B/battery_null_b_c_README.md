# Qwen3-Coder-30B: P1-31 b-to-c score comparison

Owner commit d9f1d3b. 80 held-out tasks t120–t199, frozen top16 and ten selected-head-excluding null sets preserving its exact per-layer counts (seed 20261016). Deterministic P1-29 precision, placement and native rendering retained. All controls of set construction and shared suffix/candidate equality passed.

Mean of per-task reverse ratios: 1.423, pointwise bootstrap interval [1.097, 1.835]; ten null means range [-1.156, 0.2171]. Ratio of means: 1.017. The two statistics are different estimands, and neither is a bounded percentage; small denominators can amplify signed ratios. Ten sampled null sets do not constitute a calibrated p-value or null confidence interval. These are candidate-score effects, not generated behavior or unique neural mediation.

The unmodified owner JSON provides all 14 finite log-odds fields per task, task joins, model labels and head sets; no prompts or token IDs. lo_a denotes base arm b; lo_c denotes destination c. Parent verification reproduces set construction, support, scalar means and ratios from saved numbers. Independent CPU saved-score replay passed all 80 rows, seeded-set reconstruction, means, ratios and the selected-head bootstrap interval (2,000 draws, seed 1). No independent neural-forward or tokenization replay is claimed. Provenance uses hashes only.

This is the registered allowed-versus-forbidden content comparison. It is distinct from the earlier a-to-b control. Here the auxiliary all-head knockout targets the forbidding clause, not an empty span.
