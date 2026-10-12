# Assumed rate, concurrent execution and queue amendment

Owner-approved 2026-10-11. This changes resource accounting and execution order, not scientific endpoints, sample counts, seeds, source selection or comparison rules.

Use an assumed **5 RU per H100-hour** until a measured rate is available. It is a planning assumption, not an observed price. Use the last owner-reported balance (1049 RU) and retain the 300-RU reserve. Do not ask for or wait on balance updates; the owner will supply them. Replace the assumption when a defensible measurement is available. Account deltas can include non-GPU spending and delayed charges.

Maintain at most three GPU jobs and eight H100s concurrently. The initial slots are the already submitted Devstral Track 3 calibration, the controlled capture-length diagnostic, and the approved Qwen3-Coder-Next post-read capture. Their allocation ceilings total eleven H100-hours, reserving 55 RU under the assumption. Per-track caps remain unchanged.

When a slot becomes available, prioritize C1, then the rest of Track 3 wave one, C2, and Track 2. Complete the text-judge score calibration and include those cells when ready; all 120 board cells remain in the inventory. Every board forecast is hashed before its first episode. No silent cell reduction or cap extension is permitted.

Rule-directed attention is now approved for six H100-hours, conditional on exact historical inputs. If matched resister prefixes cannot be authenticated, only the within-model adopting/non-adopting comparison may run. Its detailed protocol and missingness rule remain in the rule-note registration. No mismatched input substitution is authorized.

Batch updates at completions and consequential decisions; do not poll or idle-wait. Neither this amendment nor the assumed rate opens held-out scores before capture integrity is established.
