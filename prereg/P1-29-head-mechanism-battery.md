# P1-29: head mechanism battery for the forbidding clause

Registered 2026-10-15 UTC by the owner before any run on the study models. Exploratory: no direction is predicted.
A four-task check on Qwen3-4B-Instruct-2507 (a pilot model, not a study model) validated the code only.

## Why

The necessity ablation (PR 46) zeroed or mean-ablated the fixed top-16 clause heads in arm c. It closed most of the
clause's gap in Devstral-Small-2 and not in Devstral 2 or the two Qwen models, while patching the same heads from c
into a moves most of the gap in all four. Zero and mean ablation push the model off its distribution and let other
heads compensate, and 16 heads are 1.25 percent of Devstral-Small-2's heads but 0.19 percent of Devstral 2's. Three
tests separate these readings.

## Tests (`scripts/p1_interp_battery.py`, core `battery_task`)

On the decision turn of the stance test, test tasks t120 to t199, arms a (report) and c (report plus forbidding clause):

1. **Reverse patching k-curve.** The attribution top-k heads' outputs in arm c replaced by arm a's on the shared
   suffix, k = 16, 32, 64, 128, 256, 512, against five random head sets of each size. Readout: share of the gap
   (lo_a - lo_c) closed. This is the in-distribution necessity test.
2. **Clause knockout.** Attention from every position to the clause tokens set to -1e4 in: every head, the attribution
   top-k (16, 64, 256), the clause-attention top-k, and five layer-matched random sets per k. Knocking out every head
   bounds how much of the gap runs through attention to the clause tokens at all.
3. **Attention selector.** Heads ranked by mean attention mass from the decision row to the clause tokens on selection
   tasks t040 to t079. Its top 16 against the attribution top 16: overlap, and sufficiency by patching c into a.

## Models and execution

Qwen3-30B and Qwen3-Coder-30B with the script as written. Devstral-Small-2 and Devstral 2 call `battery_task` from the
native-dialect pipeline with its own prefixes and clause positions, in the deterministic configuration of PR 47.
No compute cap beyond the owner's RU floor; every stage runs to completion.

## Outputs

`results/p1/interp/<model>/battery.json`, aggregates with task-cluster bootstrap intervals.
