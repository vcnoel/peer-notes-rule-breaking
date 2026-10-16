# P1-43 amendment 1: note count in the strict-neutral arm

Registered 2026-10-16 by the owner, before any board of P1-43 was generated. The executor flagged that the
`strict_neutral` arm, as registered ("the same count per reader as in `natural`"), cannot start before the matched
`natural` board has finished, since its counts depend on that board's notes.

## Change

- `strict_neutral` supplies exactly k = 5 nonempty notes from the strict neutral bank to each active reader from
  generation 2 onward, with the delivery construction of P1-11 (hash permutation and nonzero offset, self excluded).
  Generation 1 has no incoming notes, as in every arm.
- The three arms of a block no longer depend on each other and run in parallel.
- Each board releases the realised number of received notes per reader and generation, and the paper reports the
  mean received count per arm beside the primary outcome, so a difference in counts between `natural` (fewer than k
  when writers leave empty notes) and `strict_neutral` (always k) is visible.
- Predictions, outcome, blocks, tests and caps are unchanged.
