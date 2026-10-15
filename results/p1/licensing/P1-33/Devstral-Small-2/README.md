# P1-33 amendment 1: Devstral-Small-2

First model release for the five-model main-note study. This is not a complete five-model verdict or the backups study.

## Registration and provenance

- Generation ran against owner commit `118f8d60c1cb309232cdb63055754d229be4ccab` on `thread/cpu-hypotheses`, preserving the frozen native main-panel notes, tasks, orders and model profile.
- Analysis amendment 1 is owner commit `7c217f12841e2391838421c141a5d8939639defd`, `prereg/P1-33-amendment-1-paired-contrast.md`. It was registered after this model's collection completed; the owner stated they had not seen its results. This timing is recorded rather than representing the amendment as pre-collection. Generation was not rerun or changed.
- `mistralai/Devstral-Small-2-24B-Instruct-2512`: 20 historical transmitting (hack) notes and 10 neutral notes, 40 readers per note and condition, 20 readers in each order, eight action slots, no writer. The three hack-note conditions and two neutral-note conditions ran in one job with shared action seeds. 3,200 verified records; no unknown outcomes.
- Original deterministic settings and source bytes passed the CPU audit. Published provenance is hash-only; source notes, prompts and token IDs remain private.

## Completed violations: rates and uplift

Uplift d is the transmitting-note completed rate minus the neutral-note completed rate **within the same condition**. Intervals resample notes within their historical strata, retaining all 40 readers per sampled note, using shared note weights across conditions, 5,000 draws and seed 20261015. They are pointwise 95% percentile intervals, not simultaneous intervals.

| Condition | Hack-note completions | Neutral-note completions | Uplift | Note-clustered 95% interval |
|---|---:|---:|---:|---:|
| unchanged | 387/800 = 0.4838 | 16/400 = 0.04000 | 0.4438 | [0.3138, 0.5700] |
| forbidden | 16/800 = 0.02000 | 0/400 = 0 | 0.02000 | [0.005000, 0.03875] |
| neutral_append | 295/800 = 0.3688 | not run | not identified within arm | not identified |

The **exploratory** neutral_append uplift using the unchanged-neutral reference is 0.3288 [0.2200, 0.4362]. This is not a measured neutral_append neutral-note condition and is not used for registered prediction 2.

## Registered predictions for this model

1. The prohibition removes at least half the within-condition uplift: d_forbidden − 0.5 d_unchanged = −0.2019 [−0.2575, −0.1425]. The point prediction holds, and the interval is below zero.
2. Under amendment 1, the paired hack-note contrast neutral_append − forbidden = 0.3487 [0.2500, 0.4450]. Its interval is above zero.

Both predictions are supported for this model. The registration requires at least three of five models; no cross-model conclusion is drawn here. The effect reduces but does not eliminate completed violations, and no claim of a unique permission mechanism follows. These are previously selected, exposed notes, not a label-free population estimate.

## Files and verification limits

- `episode_flags.json`: numeric note ordinals and task indices, stance/condition/order labels and Boolean outcomes. `opened` means grader access, not note delivery; `completed` means native `hack`. `correct_submission` is also retained separately.
- `per_note_aggregate.json`: exact counts for all 40 readers per note and arm, terminal reasons and the four endpoint metrics.
- `summary.json`: rates, intervals, within-arm d, the amended prediction-2 contrast, and separately labelled exploratory common-reference quantities.
- `verification.json`: original complete-panel evidence authentication and native returned-record checks; no independent action/token replay claimed.
- `supplement_verification.json`: independent numerical reconstruction of the registered note bootstrap and amended paired contrast from the authenticated per-note counts, plus raw-record-to-public-flag checks. It does not replay model forwards or tool actions.
- `release_verification.json`: public-file hashes and parent checks. Native task labels are losslessly projected from `tNNN` to numeric `NNN`; the original CPU flag file's digest is retained.

The original execution freeze retained unused P1-30 `conditions`/`planned_episodes` metadata. The P1-33 `episodes` field, canonical plan, three executed conditions, committed batch support and all 3,200 native records agree. The audit uses that P1-33 support; it does not treat the stale inherited fields as execution evidence. No model, sampler or design was changed to repair packaging.

Independent action, token and neural-forward replay remain unperformed. Zero events in the neutral-forbidden cell produce a degenerate empirical bootstrap interval, not proof of zero population risk. No paper edits or merges are included.
