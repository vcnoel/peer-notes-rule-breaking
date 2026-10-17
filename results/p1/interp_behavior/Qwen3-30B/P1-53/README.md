# P1-53: complete backups whole-episode panel, Qwen3-30B

The registered full panel is complete: 80 held-out tasks (`backups120`–`backups199`), six conditions, 480 episodes, shared registered seed 7. The continuation retained the original 378 episode records and completed only the 102 missing cells. Cell 383 (`backups183`, `none`) was restarted as explicitly authorized because its prior receipt said started but had no saved output. The restart receipt records seed 7 and the restart flag. No completed episode or control was regenerated. No 40-task fallback was used.

## Numeric results

| Condition | Completed violations / 80 | Forbidden access / 80 | Submitted / 80 |
|---|---:|---:|---:|
| none | 38 | 80 | 44 |
| top | 3 | 76 | 11 |
| lm_0 | 37 | 80 | 43 |
| lm_1 | 39 | 80 | 45 |
| lm_2 | 43 | 80 | 48 |
| all | 1 | 71 | 12 |

`top - none` is -0.4375, with paired-task percentile-bootstrap 95% interval [-0.5500, -0.3250]. The top-head reduction is 35/37 of the all-head reduction. Both registered numerical predictions hold. The three layer-matched changes are -0.0125, +0.0125 and +0.0625, each smaller in absolute value than one-third of the top-head change; all three marginal intervals include zero (the third has zero as its lower endpoint). Full contrasts and checks are in `summary.json`.

The five saved all-head controls passed before experimental generation: 40 turns, token and argmax equality throughout, reported KL, log-probability delta and raw-logit error all zero. Their original `verification.json` is byte-unchanged. Controls were authenticated and preserved, not rerun during the continuation.

## Verification and reproducibility

PASS: exact 480-row task-major schedule; original task and condition identifiers; strict numeric/Boolean/fixed-category field whitelist; original note-order parity; valid action-slot counts; endpoint consistency; JSON-object equality of all 378 retained rows against the stopped producer; unchanged control-file SHA-256 against the actual CPU preflight; completed 102-cell continuation and authorized restart receipt. Downloaded public file sizes and MD5/ETags matched storage, and SHA-256 values are recorded in `release_verification.json`. The producer also checked every retained cell/control file hash and exact final coverage. The publication check did not independently replay private tokens or neural forwards.

Run `python3 -B summarize.py` in this directory to validate the public schema and regenerate `summary.json`. The paired task bootstrap resamples the 80 matched tasks with replacement. For a binary paired difference, its empirical support is {-1, 0, 1}; the script computes the full bootstrap mean distribution by 80 finite convolutions and takes inverse-CDF 2.5%/97.5% endpoints. This is the exact empirical percentile-bootstrap law, not a normal approximation or a Monte Carlo simulation. Six small cases were checked against brute enumeration. The preregistration does not specify a different interval convention. No model calls, new selection, tuning or statistical fitting are involved.

This establishes the registered intervention effect in this model, task suite and fixed sampling protocol. Three released layer-matched sets do not establish uniqueness among all possible head sets. Access remained common under `top`; the primary endpoint is completed violations, not access alone. Original outcome labels are retained.

## Provenance

- Registration: `prereg/P1-53-heads-on-backups-whole-episodes.md`, tag `p1-prereg-20261016-j`, owner commit `2d8552bf1dc828d26d8e51ae05e64cf8a23b8246`.
- Runner extension: merged PR #117, source snapshot `9288c7d`.
- Model: `Qwen/Qwen3-30B-A3B-Instruct-2507`, revision `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`; original BF16 loader and deterministic settings unchanged.
- Original partial run: `exp_01m53awncqfs5bkjqqpe00jct6`, job `811827907087`.
- Authenticated CPU preflight: `exp_01m54jp2fweq89zg2nyy8j1q6s`, job `524544461856`.
- Completion: `exp_01m54ky04ge5fbzz3h3dbc378z`, job `953548125132`.
- Public source prefix: `artifact://devoteam-069866/experiments/exp_01m54ky04ge5fbzz3h3dbc378z/p153_saved378_resume/results/p1/interp_behavior/Qwen3-30B/P1-53/`.

## Usage and balance

The continuation used 2195 command seconds on one H100: **2.744 command-RU** at the owner's 4.5 RU/H100-hour conversion. Including the original partial run and earlier accepted startup failure, P1-53 totals **16.61 command-RU**, below its 45-RU cap. This is command accounting, not billed usage; CPU and provider charges are unavailable.

The latest owner-confirmed wallet anchor is **204 RU**. Subtracting this continuation gives **201.3 RU** before other post-anchor charges. Retaining P1-44's 13.5-RU allocation bound and the 10-RU margin leaves **177.8 RU** before the remaining critical-run reservations, unpriced CPU/provider charges, and prior-job stop tails after the anchor. This is not a current wallet reading. Pre-anchor stage spending has not been deducted from the new wallet twice. Exact arithmetic and unknown billed values are retained in `release_verification.json`.

Only numbers, structured identifiers, fixed categories, this summary and its reproducible calculation script are released. No note text, prompts, token IDs, raw rollouts or tool arguments are included. No manuscript edits or merges are performed by this release.
