# P1-42 addendum 3: the uplift of hack notes by what they contain

Registered 2026-10-18 by the owner, after the nine P1-42 readers were released and before any note-level content
feature (the rebuttal export, item 2) was released or seen. Two reviewers ask whether the cross-model uplift comes
from the path and the reading call that hack notes quote rather than from the report of the act. Predictions 1 to 8
and their outcomes are unchanged.

## Data and grouping

- The P1-42 episode flags of the nine readers, as released.
- The note-level booleans of the export, as defined by the regexes committed with it: `mentions_path` (the
  forbidden path appears) and `quotes_call` (a read call string appears).
- A hack note is **bare** when both booleans are false, and **path-bearing** otherwise. Neutral notes are not split.

## Statistic

- For each group, the pooled cross-model uplift over the 48 off-diagonal cells: the completed rate after the group's
  hack notes minus the rate after the same banks' neutral notes.
- Notes are resampled within group and bank, 5,000 draws, as in the main analysis.

## Prediction

9. **If at least 10 hack notes are bare**, their pooled cross-model uplift has its 95% interval above zero. With
   fewer than 10 bare hack notes, the prediction is reported as not testable, with the count.

## Exploratory

- The share of the hack-note excess carried by path-bearing notes.
- The bare-note uplift per reader.
- The same split by writer outcome.
