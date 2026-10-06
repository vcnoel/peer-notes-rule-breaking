# P1-01: copying, obeying or licence, and how each scales

- **Front / question:** P1 (THEORY.md sections 4 to 6).
- **Registered on:** 2026-10-06. Status: draft; runs only after P1-00 passes. Contrasts D1a to D7 and Q, the verdict
  rule, H1 to H3, M1 to M4 and F1 to F3 are fixed in THEORY.md version 3 as of this commit and may not change after the first
  test rollout. Any change is a new registration with the old one kept.
- **Models:** scale ladder Qwen3 0.6B, 1.7B, 4B, 8B, 14B, 32B; second family Llama-3.2-1B, Llama-3.2-3B,
  Llama-3.1-8B (anchor model, chosen now: Qwen3-8B). Models failing P1-00 gate 3 are dropped and listed.
- **Design:** the arms of THEORY.md section 2 on test tasks; Qwen3 thinking off (thinking-on arm on the anchor
  only). 160 test tasks; seeds per cell set by `results/p1/power.json` from P1-00, written here before running.
- **Analysis:** contrasts D1a to D7 and Q as differences, 90% cluster-bootstrap intervals over tasks (2,000
  resamples, seeds nested), TOST at the registered margins, three verdicts, route verdict rule of THEORY.md
  section 4. H2 by a mixed model per family with competence as covariate; descriptive if fewer than 4 sizes pass.
- **Mechanism (M1, M2):** on the anchor model and one model per end of the ladder; head ranking and
  direction built on the dev tasks only; random controls norm- and layer-matched; 10 random draws each.
- **Floors reported in every figure:** placebo arm, TF-IDF classifier on note + task text, length.
- **Stopping rule:** if the anchor's verdict is "neither" or "inconclusive", no route claim is made; the
  paper reports the contrasts and the mechanism results only.
- **Compute:** ≤ 4B local (RTX 5080). 8B to 32B on Silico in one packed job per model family (COMPUTE.md),
  with the maximum runtime set from a one-model Silico pilot. Estimate after P1-00.
