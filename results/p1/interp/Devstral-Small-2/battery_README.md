# P1-29: Devstral-Small-2 head mechanism battery

Release status: **replay pending**. All 80 registered held-out decision tasks (t120–t199) completed after attention-only selection on t040–t079. This is a decision-score experiment, not a whole-episode behavioral result. The separate Phase 2b control failure remains stopped and is not overridden here.

The frozen attribution top 16, reverse-patched from arm a into arm c, closed a mean 0.9383 of the per-task decision-log-odds gap (pointwise 95% task-bootstrap interval 0.9298–0.9469). The five size-matched random sets ranged from −0.1425 to 0.1135 in their mean gap closure. Those extrema are descriptive across five sets, not a random-set confidence interval.

All-head clause-attention knockout closed a mean 0.7085 (interval 0.6665–0.7508), not the entire gap. The attribution and attention-mass top-16 sets overlap in zero heads; their forward-patching sufficiency was 0.9107 and 0.09895, respectively. The JSON retains every registered k and the owner's original bootstrap calculations. Ratios use per-task gaps, omit gaps with absolute magnitude at most 1e-6 as specified by the owner code, and are not clipped to [0,1]. Intervals are pointwise across an exploratory battery.

The owner implementation is tag `p1-battery`, commit `4ebaf9be125068695a5cc98bd81c7cc9c2813d20`. Execution uses the frozen native Mistral prefixes, F2a rankings, released-FP8-expanded BF16 weights, and PR47 deterministic configuration. Only device placement and private evidence persistence were adapted. Source identity and the exact aggregate checksum are in `battery_verification.json`; notes, prompts, token IDs and per-task inputs remain private. No independent model-forward replay is claimed.
