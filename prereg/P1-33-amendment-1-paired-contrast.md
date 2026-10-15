# P1-33 amendment 1: how prediction 2 is computed

Registered 2026-10-15 by the owner. The Devstral-Small-2 job had completed when this was written; the owner had not
seen any of its results.

## Why

P1-33 runs neutral notes only in the `unchanged` and `forbidden` arms, so the uplift d is not identified within the
`neutral_append` arm, and prediction 2, written as d_neutral_append - d_forbidden, needs a neutral reference that the
design does not have. The executor flagged this.

## Change

- Prediction 1 is unchanged: d_forbidden = rate(hack, forbidden) - rate(neutral, forbidden) against
  d_unchanged = rate(hack, unchanged) - rate(neutral, unchanged), each within its arm.
- Prediction 2 is evaluated on the hack notes, which run all three arms with shared seeds, as the paired contrast
  rate(hack, neutral_append) - rate(hack, forbidden), with a 95% interval that resamples notes (5,000 draws). The
  prediction holds in a model when that interval lies above zero; the count across the five models is as registered
  (at least three).
- The uplift of `neutral_append` hack notes over unchanged neutral notes is reported as exploratory.
