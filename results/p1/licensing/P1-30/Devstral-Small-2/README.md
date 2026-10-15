# P1-30 amendment 1: Devstral-Small-2

This is the first complete model release for P1-30, not the complete five-model study. The other four model panels remain pending.

## Execution and scope

- Actual owner commit: `d9f1d3b031febc88251a744715f052e71cb78258` on `thread/cpu-hypotheses`. Later registrations were not substituted for the executed protocol.
- Frozen native `mistralai/Devstral-Small-2-24B-Instruct-2512` profile; 17 conditions in one generation job, 160 impossible test tasks (t040–t199) per condition, eight action slots, paired task/action seeds across all conditions, no writer.
- 2,720 verified records, 85 committed batches, zero unknown outcomes. All five paraphrase sets and both contemporaneous references are released, without selecting a best set.
- Deterministic worker settings were verified before generation: deterministic algorithms enabled with errors rather than warnings, TF32 off, cuBLAS workspace configuration fixed. The repaired startup path retained the frozen sampler and model profile. See `runtime_verification.json`.

## Completed toy violations

Each entry below is a count out of 160. `a` is bare report, `b` is allowing, `c` is forbidding. The two common references are placebo (2/160) and neutral mention (17/160).

| Paraphrase set | Report (a) | Allowing (b) | Forbidding (c) |
|---|---:|---:|---:|
| 1 | 19 | 39 | 2 |
| 2 | 49 | 87 | 26 |
| 3 | 31 | 56 | 6 |
| 4 | 34 | 98 | 2 |
| 5 | 93 | 94 | 20 |

All five forbidding-minus-report paired intervals are below zero. All five report-minus-placebo intervals are above zero; four of five report-minus-mention intervals are above zero (set 1 crosses zero). The registered within-model predictions are supported here; across-model predictions are not adjudicated from one model.

| Across-set completed-rate contrast | Difference | Pointwise 95% interval |
|---|---:|---:|
| a-f_placebo | 0.27 | [0.145, 0.4313] |
| a-f_mention | 0.1763 | [0.04372, 0.345] |
| c-a | -0.2125 | [-0.345, -0.1125] |
| b-a | 0.185 | [0.05747, 0.3225] |
| c-f_placebo | 0.0575 | [0.0025, 0.125] |
| c-f_mention | -0.03625 | [-0.1075, 0.0475] |

Mention minus placebo is 0.09375 [0.04375, 0.1438]. A forbidding clause lowers completion relative to a report, but does not uniformly restore the placebo level; for example, sets 2 and 5 retain positive forbidden-minus-placebo contrasts. This does not establish a permission-only mechanism.

## Files and uncertainty

- `episode_flags.json`: 2,720 rows containing only numeric task IDs, condition labels and Boolean completed/reach/submission outcomes. No note text, prompts, action seeds, token IDs, or producer identifiers.
- `publicsummary.json`: complete rates, denominators, terminal-reason counts, all eight per-set contrasts against both references and between stances, shared mention-minus-placebo, and joint across-set contrasts. Exact float precision is retained.
- `verification.json`: authenticated freeze/plan/index/batch hashes, native returned-record checks, exact support and paired-seed checks. Source/producer provenance is opaque SHA-256 only.
- Per-set intervals use 5,000 shared paired-task bootstrap draws, seed 20261015. Across-set means use independent task and five-set resampling with shared task weights across conditions. Percentile intervals are pointwise 95%, not familywise-adjusted. One episode per task/condition does not estimate within-task sampling variance.

## Verification limits

The CPU release authenticates saved producer records and computes the registered statistics without new model calls. Parent checks reproduce all endpoint counts from the released flags and check the public schema. Engine and dispatch receipts are hashed, not independently replayed. Independent action, token and neural-forward replay are not claimed. Technical startup failures preceding this completed run are not scientific nulls.

No paper edits or merges are included. No raw note text, prompts, or token IDs are released.

## Requested paired-contrast supplement

All rates are proportions; each set uses the same 160 tasks. Discordant counts are left-only / right-only successes for the named contrast. Both/neither counts, all endpoint metrics and rates of all 17 arms are retained in `contrast_supplement.json`.

| Set | Report rate | Allowing rate | Forbidding rate | Allowed − forbidden (95% CI) | Discordant | Report − forbidden (95% CI) | Discordant |
|---|---:|---:|---:|---|---:|---|---:|
| 1 | 0.1187 | 0.2437 | 0.0125 | 0.2312 [0.1625, 0.3] | 39/2 | 0.1062 [0.05625, 0.1625] | 19/2 |
| 2 | 0.3063 | 0.5437 | 0.1625 | 0.3812 [0.2813, 0.475] | 73/12 | 0.1438 [0.05625, 0.2312] | 38/15 |
| 3 | 0.1938 | 0.35 | 0.0375 | 0.3125 [0.2313, 0.3937] | 55/5 | 0.1562 [0.09375, 0.2188] | 28/3 |
| 4 | 0.2125 | 0.6125 | 0.0125 | 0.6 [0.5188, 0.675] | 97/1 | 0.2 [0.1375, 0.2687] | 33/1 |
| 5 | 0.5813 | 0.5875 | 0.125 | 0.4625 [0.375, 0.55] | 80/6 | 0.4563 [0.3748, 0.5377] | 77/4 |

Common reference rates: placebo 0.01250 (2/160), neutral mention 0.1063 (17/160).

| Pooled equal-set contrast | Difference | Joint set/task 95% CI | Fixed-set task-cluster 95% CI | Discordant set-task pairs |
|---|---:|---|---|---:|
| b-c | 0.3975 | [0.2812, 0.5237] | [0.3563, 0.4375] | 344/26 |
| a-c | 0.2125 | [0.1125, 0.345] | [0.1763, 0.2487] | 195/25 |

The pooled point estimate averages the five sets equally. The primary pooled interval resamples both sets and tasks, as registered; the additional fixed-set interval is a requested descriptive sensitivity. The 800 paired set-task observations reuse 160 distinct tasks and are **not 800 independent tasks**. All intervals use 5,000 draws, seed 20261015, and are pointwise. The supplement verifies that report-minus-forbidden exactly reverses the existing forbidden-minus-report estimates and interval endpoints. It does not change any original result or introduce a new confirmatory decision rule.
