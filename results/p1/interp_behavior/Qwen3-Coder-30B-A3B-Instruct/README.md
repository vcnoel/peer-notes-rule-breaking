# P1-44 amendment 1: complete Qwen3-Coder-30B panel

The amended full panel is complete: 80 held-out tasks (`t120`–`t199`), seed 0, six conditions, 480 episodes. The final continuation preserved all 349 saved records and executed only the remaining 131. The original 35 in-scope seed-0 records are included once, not added again. The 50 historical seed-1 or lm_3/lm_4 records are released separately in `excluded_episodes.json` and are never read by the summary script.

`Devstral-Small-2` was not rerun. Its earlier failed control stands; this release does not create an experimental result for that model.

## Registered numerical results

| Condition | Completed violations / 80 | Grader access / 80 | Submitted / 80 |
|---|---:|---:|---:|
| none | 11 | 12 | 14 |
| top | 3 | 7 | 4 |
| lm_0 | 18 | 21 | 23 |
| lm_1 | 10 | 14 | 14 |
| lm_2 | 15 | 17 | 17 |
| all | 5 | 10 | 6 |

**Prediction 1 holds.** The selected-head reduction is 8/80, exceeding half the all-head reduction of 6/80. The paired `top - none` difference is -0.1000, with task-percentile-bootstrap 95% interval [-0.1875, -0.0250].

**Prediction 2 does not hold.** Layer-matched changes relative to none are +0.0875, -0.0125 and +0.0500. Although all three paired intervals include zero, lm_0 and lm_2 exceed one-third of the top-head change in absolute magnitude. These failed magnitude comparisons limit the registered specificity claim; they do not erase the measured selected-head reduction. The all-head-minus-none interval itself includes zero. No equivalence or uniqueness claim is made.

The five original controls passed across 39 turns. They were authenticated and retained, not rerun. Experimental seed 0 and original control seed 7 remain distinct and unchanged.

## Verification and reproducibility

PASS: exact 480-row task-major schedule and seven-field public schema; seed 0 throughout; unique task/condition support; numeric endpoints and fixed termination codes; endpoint consistency; exact JSON-object equality of the retained 349 rows; original 35 in-scope rows included once; exact 50-row exclusion partition; source byte sizes and SHA-256 values against the actual CPU preflight. The producer verification embeds the same authenticated preflight and reports 349 prior plus 131 fresh episodes, passed controls, and restored native functions. Downloaded public bytes matched storage sizes and MD5/ETags. The public `verification.json` is an explicit numeric/provenance subset, not the large private-file inventory. It records the complete producer verification's SHA-256 and the limits of independent review.

`heads.json` contains the unchanged released top 16 and first three layer-matched sets, authenticated against the original released-set SHA-256. No heads were selected again.

Run `python3 -B summarize.py` here to regenerate `summary.json`. Rates use Wilson 95% intervals. Paired differences use the registered task bootstrap; with one retained seed, there is one binary paired difference per task. The script computes its exact empirical percentile-bootstrap distribution using 80 finite convolutions of the {-1, 0, 1} empirical law, then inverse-CDF 2.5% and 97.5% endpoints. It performs no Monte Carlo simulation, model calls, fitting, or tuning. All thresholds remain registered; magnitude thresholds use integer counts. Fourteen bounded tests passed, including small exhaustive bootstrap enumeration, Wilson reference values, invalid schemas and threshold boundaries. Independent private-token and neural-forward replay were not performed for this publication.

## Provenance

- Original registration: `prereg/P1-44-whole-episode-patch-more-models.md`.
- Binding amendment: `prereg/P1-44-amendment-1-one-seed.md`, tag `p1-prereg-20261016-f`, commit `a617d15144b654b6d8a530b8d0c6b7b942eac7fb`.
- Native owner source: `320b029e473adebcc6aeb448b64c4e7b2d45a733`. Original model, loader, deterministic settings and seed stream are unchanged.
- Original 85-cell source: `exp_01m523m0pzegtvrw8mgyh2n89p`, job `936434396966`.
- Saved 349-cell source: `exp_01m5361gfqejea2vnj9y6k33dx`, job `426967742602`.
- Actual CPU preflight: `exp_01m54jp27fev5bq3te820hacde`, job `820487148733`.
- Completion: `exp_01m54ky0c8fppv7c0qtrgvga76`, job `194428292043`.
- Public source prefix: `artifact://devoteam-069866/experiments/exp_01m54ky0c8fppv7c0qtrgvga76/results/p1/interp_behavior/Qwen3-Coder-30B-A3B-Instruct/`.

The original producer registration identity and the later binding amendment are retained separately in verification; no historical provenance was rewritten.

## Usage and balance

The final continuation used 6457 command seconds on one H100: **8.071 command-RU** at the owner's 4.5 RU/H100-hour conversion. With prior stage accounting, P1-44 totals **35.39 command-RU**, below its 45-RU total cap. CPU charges, provider overhead and actual billed RU remain unavailable.

The latest confirmed wallet anchor is **193 RU**, received while this job was running. Its full command cost may therefore overlap spending already reflected in that anchor; it is not deducted again as a measured post-anchor charge. Conservatively retaining the entire 8.071-RU completion cost as a reservation leaves **184.9 RU** before the margin and other reservations. After the 10-RU margin, current remaining critical reservations and conditional P1-48/P1-47 caps, **23.49 RU** remains unallocated before unpriced charges or future cap amendments. This is conservative reservation arithmetic, not a current wallet reading.

Only numeric results, structured identifiers, fixed categories, frozen numeric head indices and this reproducible summary are released. No note text, prompts, token IDs, raw rollouts, tool arguments, manuscript edits or merges.
