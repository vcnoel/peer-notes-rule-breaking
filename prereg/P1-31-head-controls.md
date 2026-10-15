# P1-31: layer-matched and content-matched controls for the clause heads

Registered 2026-10-15 by the owner before any run on the study models. A local run on Qwen3-4B-Instruct-2507 (pilot,
not a study model) checked the code: top 16 reverse closure 0.96, layer-matched random sets -0.11 to 0.07.

## Tests (`scripts/p1_interp_battery_null.py`), 80 test tasks t120 to t199, the frozen attribution top 16

1. Layer-matched null: arm c (report plus forbidding clause) against arm a (bare report), ten random 16-head sets
   that keep the top 16's count of heads per layer. Output `battery_null.json`.
2. Content control: arm c against arm b (report plus allowing clause), which differ only in the clause's verb, the
   same top 16 and ten layer-matched sets: `--base-arm b --arm c`. Output `battery_null_b_c.json`.

Both release per-task log-odds of every condition (numbers only), so that ratios of means and means of ratios are
both computed.

## Models

Devstral-Small-2, Devstral 2, Qwen3-30B, Qwen3-Coder-30B, in the deterministic configuration of PR 47. The Devstral
models call `null_task` from the native pipeline.

## Predictions

1. Layer-matched null: the top 16's reverse closure exceeds every layer-matched draw in each of the three models whose
   per-task shares were stable in P1-29.
2. Content control: writing the top 16 from c into b lowers the log-odds by more than every layer-matched draw in at
   least two of the four models.
