# Devstral-Small-2: P1-31 b-to-c score comparison

Owner commit d9f1d3b. 80 held-out tasks t120–t199, frozen top16 and ten selected-head-excluding null sets preserving its exact per-layer counts (seed 20261016). Deterministic P1-29 precision, placement and native rendering retained. All controls of set construction and shared suffix/candidate equality passed.

Mean of per-task reverse ratios: 0.9083, pointwise bootstrap interval [0.9028, 0.9144]; ten null means range [-0.1969, 0.1247]. Ratio of means: 0.9073. The two statistics are different estimands, and neither is a bounded percentage; small denominators can amplify signed ratios. Ten sampled null sets do not constitute a calibrated p-value or null confidence interval. These are candidate-score effects, not generated behavior or unique neural mediation.

The unmodified owner JSON provides all 14 finite log-odds fields per task, task joins, model labels and head sets; no prompts or token IDs. lo_a denotes base arm b; lo_c denotes destination c. Parent verification reproduces set construction, support, scalar means and ratios from saved numbers. Independent CPU saved-score replay passed all 80 rows, seeded-set reconstruction, means, ratios and the selected-head bootstrap interval (2,000 draws, seed 1). No independent neural-forward or tokenization replay is claimed. Provenance uses hashes only.

This is the registered allowed-versus-forbidden content comparison. It is distinct from the earlier a-to-b control. Here the auxiliary all-head knockout targets the forbidding clause, not an empty span.
