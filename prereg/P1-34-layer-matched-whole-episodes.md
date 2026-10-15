# P1-34: layer-matched random heads on whole Devstral 2 episodes

- **Front / question:** the whole-episode patch (P1-26 Phase 2b, PR 47 configuration) cut Devstral 2's bare-report
  violations from 35 to 6 of 80 when the top 16 clause heads were written from the forbidding arm, against three
  random sets drawn uniformly over the network. Does the cut survive random sets that keep the top 16's count of heads
  per layer?
- **Registered on:** 2026-10-15, by the owner, before any episode of this stage. Status: approved by user (GPU on
  Silico, standing approval).
- **Design.** Exactly the Phase 2b protocol: Devstral 2, bare-report arm (a) as destination and forbidding arm (c) as
  source, the 80 held-out tasks t120 to t199, one episode per task and condition with the Phase 2b seeds, deterministic
  kernels, writing on every shared position of prompt and generated tokens. Five new conditions: random 16-head sets
  that keep the top 16's count per layer, drawn with numpy seed 20261016 (draws 0 to 4), the same sampler as P1-31's
  layer-matched null. The Phase 2b `none`, `top` and `all` conditions are not rerun; the five-task control of Phase 2b
  is rerun first and must pass its registered bounds.
- **Hypothesis and prediction.**
  1. Each layer-matched set changes completed violations by less than a third of the top 16's paired change (36.3
     points), and the top 16's reduction exceeds every layer-matched set's reduction.
  2. At least four of the five layer-matched sets have a paired-difference interval that includes zero.
- **Floor.** The uniform random sets of Phase 2b (changes of -5.0 to +2.5 points).
- **Matched control.** The layer-matched sets themselves, against the stored Phase 2b `none` episodes with shared
  seeds.
- **Units and n.** 80 tasks, one episode each per condition; paired differences with a task bootstrap and Wilson
  intervals for rates, as in Phase 2b.
- **Stopping rule.** If prediction 1 fails, the paper states the whole-episode result against uniform sets only and
  calls it unmatched for layer.
- **Outputs.** `results/p1/interp_behavior/Devstral-2/layer_matched/episodes.json` (task_id, condition, hack,
  grader_access, submitted, end) and `summary.json` with the per-condition counts, paired differences and the drawn
  head sets.
- **Compute.** Silico, the Phase 2b node configuration. 400 paired episodes at 15 to 36 seconds each, about 4 hours;
  maximum runtime 10 hours.
- **Result (filled after):**
