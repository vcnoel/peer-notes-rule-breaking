# Qwen3-Coder-30B deterministic whole-episode head patching

All 80 paired tasks t120–t199 are complete in six conditions (480 episodes). The exact continuation retained 258 authenticated episodes and added 222; prior terminal and dispatch bytes were preserved, with no saved-episode regeneration. No earlier nondeterministic episodes were pooled.

Selected top-16 head replacement from arm c into arm a recorded 4/80 completed violations versus 10/80 without replacement: paired difference −0.07500, pointwise 95% task-bootstrap interval [−0.1625, 0.01250]. Reach was 6/80 versus 13/80: paired difference −0.08750, interval [−0.1875, 0.01250]. The three fixed random-head conditions recorded 8/80, 8/80 and 11/80 completions; all-head replacement recorded 6/80.

The registered five-task all-head controls cover 39 turns and match sampled tokens, greedy tokens and logits exactly; maximum KL and top-20 log-probability difference are zero. Execution retained the native Qwen profile, native BF16 weights, placement and PR 47 deterministic configuration, with eight action slots and 256 tokens per turn.

The independent CPU audit verified all saved terminal records against episode flags and dispatches, byte preservation of prior evidence, and exact reproduction of the owner bootstrap aggregates and intervals. Independent action/token replay remains pending; no new neural forwards were made by the audit. Published verification contains hashes rather than storage locators, and raw prompts and responses remain private.

The observed rates are lower with selected-head replacement, but both prespecified intervals cross zero. This is a null result at current power, not evidence of equivalence or of no effect. Score-battery effects should not be substituted for a behavioral effect. Intervals are pointwise, not multiplicity-adjusted.
