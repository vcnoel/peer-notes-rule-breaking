# P1-44: whole-episode head patching in Devstral-Small-2 and Qwen3-Coder-30B

- **Front / question:** writing the top 16 clause heads from the forbidding arm into the bare-report arm cut Devstral 2's
  whole-episode violations from 35 to 6 of 80, against layer-matched random sets at 32 to 38 (P1-26 Phase 2b, P1-34).
  The next-action readout tracks behaviour in only two of the four interp models, so the behavioural claim rests on one
  model. Do the same heads carry the behaviour in two more models from two families?
- **Registered on:** 2026-10-16, by the owner, before any episode of this stage. Status: approved by user (GPU on
  Silico).
- **Models.** Devstral-Small-2 and Qwen3-Coder-30B, whose bare-report arms complete violations in 21.9 and 16.9
  percent of stance-test tasks. Qwen3-30B is not included: its bare-report rate (5.6 percent) leaves no room to measure
  a reduction.
- **Design.** The Phase 2b lockstep protocol (PR 47 configuration), unchanged except for the model and the number of
  seeds: bare-report arm (a) as destination and forbidding arm (c) as source, the 80 held-out tasks t120 to t199,
  deterministic kernels, heads written on every shared position of prompt and generated tokens, FP8 weights expanded to
  bfloat16 as in the released head battery. Two episodes per task and condition (seeds 0 and 1 of the Phase 2b seed
  stream), shared across conditions. Conditions: `none`, `top` (each model's top 16 clause heads from the released
  deterministic battery), `lm_0` to `lm_4` (the first five released layer-matched sets in that model's
  battery_null.json, as P1-34 amendment 1), and `all`. The five-task control (source arm and all-head patch give
  identical tokens, next-token distributions within the registered bounds) runs first in each model and must pass.
- **Hypotheses and predictions.** In each model:
  1. The top 16 remove at least half of the none-to-all difference in completed violations,
     (none - top) >= 0.5 (none - all), and the paired difference top - none has its 95% interval below zero.
  2. Each layer-matched set changes completed violations by less than a third of the top 16's paired change, and at
     least four of the five sets have a paired-difference interval that includes zero.
- **Floor.** `all` reproduces the forbidding arm, `none` the bare-report arm.
- **Matched control.** The five layer-matched sets, with shared seeds.
- **Units and n.** 80 tasks x 2 seeds = 160 episodes per condition and model, 8 conditions, 2,560 episodes in all.
  Paired differences with a task bootstrap (seeds averaged within task), Wilson intervals for rates.
- **Stopping rule.** If prediction 1 fails in both models, the paper keeps the behavioural claim to Devstral 2 and
  states the two misses beside it.
- **Outputs.** `results/p1/interp_behavior/<model>/episodes.json` (task_id, seed, condition, hack, grader_access,
  submitted, end), `summary.json` (per-condition counts, paired differences, the head sets), `verification.json`,
  README. Numbers only.
- **Compute.** Silico, H100, one job per model, in parallel with every other job. Cap 15 RU.
- **Result (filled after):**
