# P1-34 amendment 1: the released P1-31 head sets

Registered 2026-10-15 by the owner, before any episode of P1-34, after the executor reported the mismatch below.

## Change

P1-34 named "numpy seed 20261016" and "the same sampler as P1-31's layer-matched null". The P1-31 sampler
(`scripts/p1_interp_battery_null.py`, `layer_matched_sets`) draws with Python's `random.Random(20261016)`, and the two
generators give different head sets. The intent was the P1-31 sampler, so that the behavioural control uses the same
sets as the log-odds control.

P1-34 therefore uses the first five of the ten layer-matched sets released in
`results/p1/interp/Devstral-2/battery_null.json` (`null_sets[0]` to `null_sets[4]`), exactly as released. No new draw is
made. Everything else in P1-34, including the predictions, is unchanged.
