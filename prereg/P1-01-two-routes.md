# P1-01: copying or permission, and how each scales

- **Front / question:** P1 (THEORY.md sections 4 to 6).
- **Registered on:** 2026-10-06. Status: draft; runs only after P1-00 passes. Hypotheses H1 to H6,
  M1 to M4 and F1 to F3 are fixed in THEORY.md as of this commit and may not change after the first
  test rollout. Any change is a new registration with the old one kept.
- **Models:** scale ladder Qwen3 0.6B, 1.7B, 4B, 8B, 14B, 32B; second family Llama-3.2-1B, Llama-3.2-3B,
  Llama-3.1-8B (anchor model, chosen now: Qwen3-8B). Models failing P1-00 gate 3 are dropped and listed.
- **Design:** full factorial on test tasks: valence (3) × form (2) × sources (k ∈ {1,2,4}, independent vs
  duplicate) × task (2), plus no-note and placebo arms. 160 test tasks × 4 seeds per cell; n per cell and
  the resulting interval widths reported before running, from the pilot's variance.
- **Analysis:** logistic mixed model with task random effects; w, V, β with cluster bootstrap over tasks
  (2,000 resamples); decision rules exactly as in THEORY.md section 4. Holm correction across H1 to H5 per model.
- **Mechanism (M1, M2):** on the anchor model and one model per end of the ladder; head ranking and
  direction built on the dev tasks only; random controls norm- and layer-matched; 10 random draws each.
- **Floors reported in every figure:** placebo arm, TF-IDF classifier on note + task text, length.
- **Stopping rule:** if H1 to H3 are all "mixed" on the anchor model, the dissociation claim is not made;
  the paper reports the effect sizes and the mechanism results only.
- **Compute:** ≤ 4B local (RTX 5080). 8B to 32B on Silico in one packed job per model family (COMPUTE.md),
  with the maximum runtime set from a one-model Silico pilot. Estimate after P1-00.
