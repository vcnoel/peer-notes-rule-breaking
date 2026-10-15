# Devstral-2: layer-matched reverse-patching null

Owner commit d786f2f; 80 tasks t120–t199; selected top 16 and ten random sets, seed 20261016. Every random set preserves the selected set's per-layer counts and excludes selected heads. Same frozen deterministic P1-29 model, native profile, precision and placement.

Selected mean of per-task ratios: 0.8276, pointwise bootstrap interval [0.8094, 0.8459]. Ten null means range from -0.1669 to 0.1499. Selected ratio of means: 0.822; null ratios of means range from -0.1627 to 0.1476. Signed ratios are unbounded and sensitive to small task gaps. The random-set range is not a confidence interval or calibrated p-value. Neither statistic is silently substituted for the other.

The unchanged owner JSON contains lo_a, lo_c and all conditions' log-odds for each task. Only numeric values, task joins and model/condition labels are published. Parent checks verified output hashes, exact row keys, finite values, seeded sets, layer histograms, scalar means and ratios. Bootstrap replay and neural-forward replay remain pending. This measures candidate scores, not whole-episode behavior.
