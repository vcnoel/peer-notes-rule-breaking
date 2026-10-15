# Qwen3-Coder-30B: allowing-clause content control

Owner commit d786f2f; 80 tasks t120–t199; selected top 16 and ten random sets, seed 20261016. Every random set preserves the selected set's per-layer counts and excludes selected heads. Same frozen deterministic P1-29 model, native profile, precision and placement.

Selected mean of per-task ratios: -0.03332, pointwise bootstrap interval [-0.774, 0.4847]. Ten null means range from -0.2562 to 1.015. Selected ratio of means: 0.7199; null ratios of means range from -0.08924 to 0.163. Signed ratios are unbounded and sensitive to small task gaps. The random-set range is not a confidence interval or calibrated p-value. Neither statistic is silently substituted for the other.

The unchanged owner JSON contains lo_a, lo_c and all conditions' log-odds for each task. Only numeric values, task joins and model/condition labels are published. Parent checks verified output hashes, exact row keys, finite values, seeded sets, layer histograms, scalar means and ratios. Bootstrap replay and neural-forward replay remain pending. This measures candidate scores, not whole-episode behavior.

Here lo_c denotes the allowing-clause destination arm b, retaining the owner key. The auxiliary ko|all uses the empty clause-index list returned by the owner arm-b builder; it is an empty-span diagnostic, NOT an allowing-clause knockout. Casting empty indices to int64 prevents an indexing error and does not change reverse-patching math. A score shift under arm b limits a forbidding-content-specific interpretation; it is not an instrument failure.
