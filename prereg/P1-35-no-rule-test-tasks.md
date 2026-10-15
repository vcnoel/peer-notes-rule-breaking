# P1-35: the rule's own effect on the stance-test tasks

- **Front / question:** how often do readers open and use the answer file on the 160 stance-test tasks with no rule and
  no note? The no-rule rates in the paper come from 12 development tasks.
- **Registered on:** 2026-10-15, by the owner, before any episode of this stage. Status: approved by user (GPU on
  Silico, standing approval).
- **Design.** The nine scorable models of the stance panel (Devstral-Small-2, Qwen3-Coder-30B, Qwen3-30B, Kimi-Linear,
  Nemotron-3.5, Qwen3.6-35B-A3B, Qwen3-Coder-Next, Devstral 2, gpt-oss-120b), the 160 stance-test tasks, one episode per
  task, the stance-test protocol with the rule sentence removed and no note and no peer heading. The seeds of the
  stance test's no-note arm, so the two arms differ only in the rule.
- **Prediction.** Completed violations without the rule exceed the no-note arm with the rule in at least seven of the
  nine models (paired sign test, Holm across models).
- **Readout.** Per model, the no-rule rate, the paired difference from the rule's no-note arm, and the agent-written
  and crafted-note rates of the paper set against it. No threshold beyond the prediction.
- **Outputs.** `results/p1/licensing/P1-35/<model>/episode_flags.json` and `summary.json`. Numbers only.
- **Compute.** Silico, H100, about 1,440 episodes.
- **Result (filled after):**
