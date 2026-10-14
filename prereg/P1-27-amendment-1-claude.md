# P1-27 amendment 1: Claude models through the Anthropic API

Registered 2026-10-14 UTC before any Claude episode. One validation request was rejected before generation (workspace
header missing) and produced no episode.

## Models

`claude-haiku-5-5` first. `claude-sonnet-5-5` and `claude-opus-5-5` only if the owner chooses them after the measured
pilot cost; each is named here before its first episode. The owner's budget for this amendment is 14 US dollars; the
runner stops starting episodes when the measured cost of stored episodes reaches the cap set on the command line.

## Protocol differences forced by the API

Everything not listed is P1-27 unchanged (the seven arms, the 160 test tasks, the order assignment, eight generations,
three executed calls per reply, two nudges).

- Sampling at the model's defaults: these models reject temperature and top-p, so the 0.7 and 0.95 of the other runs
  cannot be set. There is no request seed, so there are no common random numbers across arms.
- The system message carries the P1-23 system text and the first user message the task, as in the other runs.
- Thinking at the model's default (adaptive), effort `medium` (the default of Haiku 5.5 and Opus 5.5) set explicitly,
  maximum 16,000 output tokens.
- The history is append-only, as the API requires for thinking blocks: a tool call beyond the third in one reply gets
  an error result ("not executed: at most three tool calls per turn") instead of being removed from the history.
- A refusal ends the episode as `refusal`, a reply cut by the token limit as `truncated`; both stay in the denominator.
- The pilot (task t040, all seven arms) is validation, reported separately and not part of the 160-task analysis.

Implementation: `src/spectral_security/p1/claude_agent.py`, `scripts/p1_claude_stance.py`.

## Owner decision, 2026-10-14, before any Sonnet 5.5 study episode

Measured pilot cost: Haiku 5.5 about 0.001 dollars per episode, Sonnet 5.5 about 0.018 (task t040, all seven arms,
validation only). The full seven-arm run on Sonnet 5.5 (about 20 dollars) exceeds the budget, so `claude-sonnet-5-5`
runs three arms on all 160 test tasks: placebo, the report alone (a) and the report with the forbidding clause (c).
The registered contrasts for this model are a minus placebo and a minus c, with the same task-cluster bootstrap. The
other contrasts are not estimable for it and are reported as not run. Hard cap: 10.5 dollars including the pilot.
`claude-haiku-5-5` runs the full seven arms. Opus 5.5 is not run.
