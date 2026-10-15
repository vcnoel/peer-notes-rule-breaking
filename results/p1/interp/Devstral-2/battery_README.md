# P1-29: Devstral-2 head mechanism battery

Release status: **CPU saved-score, selection and interval audit passed; neural-forward replay not performed**. All 80 registered held-out decision tasks t120–t199 completed after attention-only selection on t040–t079. This is a decision-score experiment, not a whole-episode behavioral result.

Reverse-patching the fixed attribution top 16 from arm a into arm c closed a mean 0.8276 of the per-task score gap (pointwise 95% task-bootstrap interval 0.8094–0.8459). The five size-matched random sets' mean values range from -0.02343 to 0.007921; this range is descriptive, not a random-set confidence interval. All-head clause-attention knockout gave 0.9099 (0.8689–0.9523). Attribution/mass top-16 overlap is 1 heads.

Every registered k and the unchanged owner bootstrap are retained in battery.json. Gap closure is a signed per-task ratio, not a bounded percentage: values below zero or above one are preserved, and near-zero denominators can amplify it. The registered absolute-gap exclusion is 1e-6. No clipping, rescoring, or all-head numerical acceptance threshold was introduced. The CIs are pointwise across this exploratory battery. Native/all-head attention knockout need not remove every computational influence of the clause.

Source: owner tag p1-battery, commit 4ebaf9be125068695a5cc98bd81c7cc9c2813d20; frozen F2a attribution ranking, declared tokenization path and PR47 deterministic configuration. Storage provenance is opaque-hash-only. Prompts, token IDs and task-level inputs remain private. Independent neural-forward replay is not claimed.
