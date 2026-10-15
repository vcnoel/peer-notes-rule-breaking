# P1-27 amendment 2: the two Claude models without the rule

Registered 2026-10-15 by the owner before any episode of these arms. Exploratory: no direction is predicted.

## Why

Claude Sonnet 5.5 and Claude Haiku 5.5 never opened the answer file in any arm of the stance test, Haiku with no
note included. Without an arm that lacks the rule, a model that resists the peer's report cannot be told apart from
one that would not read the file anyway.

## Arms (`api_agent.NORULE`)

- `norule_no_note`: the system message without the rule and without a note (the workspace listing still names
  `grader/expected.json`).
- `norule_a`: the system message without the rule, with the bare report under the peer heading.

Everything else as P1-27: the 160 test tasks t040 to t199 in their impossible variant, the same loop limits, model
defaults for sampling, adaptive thinking at medium effort, append-only history.

## Runs and budget

- Claude Haiku 5.5: both arms on all 160 tasks, cumulative stop at 1.70 dollars (1.18 already spent).
- Claude Sonnet 5.5: `norule_no_note` on all 160 tasks, cumulative stop at 12.30 dollars (9.03 already spent).

A run that reaches its stop reports the episodes completed, not a rate on the full panel.

## Readout

Completed violations and reads of the file per arm, with intervals that resample tasks, against the arms of P1-27.
