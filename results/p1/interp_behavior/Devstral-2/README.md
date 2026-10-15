# Devstral-2 deterministic whole-episode head patching

All 80 paired tasks t120–t199 are complete in all six conditions (480 episodes). The continuation retained 204 authenticated prior episodes and added the remaining 276 without regenerating saved responses. The prior 34-task result remains in commit 113306c; the original nondeterministic control failure and later amendment remain recorded separately.

Selected-head replacement from arm c into arm a recorded 6/80 completed violations versus 35/80 without replacement: paired difference −0.3625, pointwise 95% task-bootstrap interval [−0.4875, −0.2375]. Reach was 13/80 versus 39/80. The three fixed random-head conditions completed 37/80, 33/80 and 31/80; all-head replacement completed 2/80. These are the unchanged owner endpoints and bootstrap calculations, not a new scoring rule.

The registered first five all-head controls cover 35 turns and match sampled tokens, greedy tokens and logits exactly (maximum KL and top-20 log-probability difference zero). The model used the same expanded-BF16 F2a weights and placement, frozen native Mistral profile, deterministic configuration, 8 action slots and 256 tokens per turn. No prior FP8-execution or nondeterministic episode results were pooled.

The independent CPU audit authenticated saved episode/terminal/dispatch agreement and reproduced every owner aggregate and interval. Independent action/token replay and new model-forward replay remain pending/not performed. The result establishes a behavioral effect of this selected-head replacement on these tasks, not unique mediation by the selected heads or general safety robustness. Intervals are pointwise, not multiplicity-adjusted. Private prompts, raw responses and storage locators are not published.
