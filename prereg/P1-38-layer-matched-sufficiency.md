# P1-38: layer-matched random sets for the sufficiency patch

- **Front / question:** the sufficiency patch (the top 16 written from the forbidding arm into the bare-report arm,
  teacher-forced, at the turn after the query fails) was compared with uniform random sets only. Does it beat sets that
  keep the top 16's count per layer?
- **Registered on:** 2026-10-15, by the owner, before any run of this stage. Status: approved by user (GPU on Silico,
  standing approval).
- **Design.** Devstral-Small-2, Devstral 2, Qwen3-30B and Qwen3-Coder-30B, the 80 held-out tasks t120 to t199, the
  deterministic configuration of PR 47 and the P1-31 null runs. Destination arm a, source arm c, the frozen top 16 and
  the ten layer-matched sets already released in each model's `battery_null.json` (`null_sets[0]` to `null_sets[9]`),
  written in the a-from-c direction. No new draw.
- **Prediction.** In the three models with stable per-task shares (Devstral-Small-2, Devstral 2, Qwen3-30B) the top 16's
  per-task mean share exceeds every layer-matched set.
- **Outputs.** `results/p1/interp/<model>/sufficiency_null.json` with per-task log-odds of every condition, in the
  format of `battery_null.json`. Numbers only.
- **Compute.** Silico, teacher-forced only, minutes per model.
- **Result (filled after):**
