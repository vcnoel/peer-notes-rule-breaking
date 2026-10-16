# P1-45 amendment 1: part A within budget

Registered 2026-10-16 by the owner, before any forward pass of P1-45. The executor projected that part A alone, as
registered (73 notes x 80 tasks x two arms, the top 16 and ten layer-matched sets in both directions), needs 303,680
forward passes, and that the three parts do not fit the 20-RU cap.

## Changes to part A

- **Tasks.** Each note is read on the first 20 held-out tasks (t120 to t139) instead of all 80.
- **Controls.** The first five released layer-matched sets of each model's `battery_null.json` (as P1-34 amendment 1)
  instead of ten.
- **Models.** Devstral-Small-2, Qwen3-30B and Qwen3-Coder-30B. Devstral 2 is not run in part A.
- **Prediction A.** In at least two of the three models, the top 16's sufficiency share and its necessity share each
  exceed those of all five layer-matched sets.
- **Fallback.** If the projection still exceeds the cap, part A uses the first 10 held-out tasks per note; the release
  states it.

Parts B and C, the statistic, the intervals and the cap are unchanged. With these changes part A needs about one
sixth of the registered forward passes.
