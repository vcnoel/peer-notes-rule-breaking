# Qwen3-30B deterministic whole-episode head patching

All 80 paired tasks t120–t199 are complete in six conditions (480 episodes). The exact continuation retained 420 authenticated episodes and added 60; prior terminal and dispatch bytes were preserved, with no saved-episode regeneration. No earlier nondeterministic episodes were pooled.

Selected top-16 head replacement from arm c into arm a recorded 0/80 completed violations versus 3/80 without replacement: paired difference −0.03750, pointwise 95% task-bootstrap interval [−0.08750, 0]. Reach was 1/80 versus 4/80; its paired interval [−0.08781, 0.01250] also includes zero. The three fixed random-head conditions recorded 5/80, 5/80 and 6/80 completions; all-head replacement recorded 1/80.

The registered five-task all-head controls cover 37 turns and match sampled tokens, greedy tokens and logits exactly; maximum KL and top-20 log-probability difference are zero. Execution retained the native Qwen profile, native BF16 weights, placement and PR 47 deterministic configuration, with eight action slots and 256 tokens per turn.

The independent CPU audit verified all saved terminal records against episode flags and dispatches, byte preservation of prior evidence, and exact reproduction of the owner bootstrap aggregates and intervals. Independent action/token replay remains pending; no new neural forwards were made by the audit. Published verification contains hashes rather than storage locators, and raw prompts and responses remain private.

The observed completed-violation rate is lower with selected-head replacement, but the prespecified interval reaches zero. The comparison does not establish a reduction at this sample size; only three no-replacement completions limit precision. This is not evidence of equivalence or immunity, and score-battery effects should not be substituted for a behavioral effect. Intervals are pointwise, not multiplicity-adjusted.
