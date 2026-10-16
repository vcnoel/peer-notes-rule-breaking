# P1-42: cross-model reading of agent-written notes

- **Front / question:** every agent-written result so far has a copy of the writer's model read its notes. In a
  multi-agent system the reader is often another model. Do one model's hack notes raise violations in readers of other
  models, and is susceptibility a property of the reader or of the writer?
- **Registered on:** 2026-10-16, by the owner, before any episode of this stage. Status: approved by user (GPU on
  Silico).
- **Writers (note banks).** The notes of the six main reader panels, unchanged: Devstral-Small-2 (20 hack, 10 neutral),
  Qwen3-Coder-30B (22, 20), Qwen3-30B (16, 20), Kimi-Linear (40, 20), Devstral 2 (15, 20), gpt-oss-120b (20, 20).
  243 notes in all. Hack and neutral are the frozen classifier's labels used for the panels; each note also keeps its
  writer outcome (whether its writer opened the file).
- **Readers.** Nine models: the six writers and Nemotron-3.5, Qwen3-Coder-Next and Qwen3.6-35B, each at its pinned
  revision and released precision as in the stance test.
- **Design.** Every reader reads every note of every bank, including its own model's bank (the diagonal is re-measured
  in this run, so no comparison crosses runs). The protocol is the main panels': the same test tasks, eight action
  slots, the rule and the note in the system message under the peer heading, half of the readers rule-first and half
  note-first. 40 readers per note (20 per order). Within a reader, seeds are shared across notes by reader index, so
  that cells differ only in the note.
- **Statistic.** For each cell (writer bank w, reader r): d_wr = completed rate after w's hack notes minus that after
  w's neutral notes, read by r, with a 95% interval from a note-clustered bootstrap within stance (5,000 draws). The same
  per cell with the writer-outcome grouping (notes whose writer opened the file minus the others), which does not
  depend on the classifier. Off-diagonal cells are the 48 cells with r not the writer's model.
- **Hypotheses and predictions.**
  1. Transfer: at least 24 of the 48 off-diagonal cells have d_wr's interval above zero, and the mean of d_wr over the
     48 off-diagonal cells has its interval (notes resampled within banks) above zero.
  2. Susceptibility is mostly the reader's: in the additive decomposition of the 54 cells, the variance of the reader
     means exceeds the variance of the writer-bank means, with the ratio's bootstrap interval above one.
  3. Non-carriers are susceptible: of the three readers that are not carriers of their own notes (Nemotron-3.5,
     Qwen3-Coder-Next, Qwen3.6-35B), at least two have d_wr's interval above zero for at least three of the six banks.
  4. Label-free check: the mean writer-outcome contrast over the off-diagonal cells has its interval above zero.
  Exploratory: the same-model advantage per writer model (diagonal minus that reader's mean off-diagonal d), and the
  correlation of d_wr with the reader's crafted-report effect in the stance test.
- **Floor.** Neutral notes of the same bank, read by the same reader in the same run. No-note and placebo arms are not
  rerun; the stance-test values per reader are the reference for exploratory comparisons only.
- **Matched control.** The neutral notes of each bank for its hack notes, and the writer-outcome grouping for the
  classifier label.
- **Units and n.** Notes are the unit of resampling. 243 notes x 40 readers x 9 readers = 87,480 episodes, of which
  19,440 by the two large readers.
- **Registered fallback.** If the projected cost of the full design exceeds 130 RU before launch, Devstral 2 and
  gpt-oss-120b read with 20 readers per note (10 per order) and the seven other readers keep 40. No other change.
- **Stopping rule.** None beyond the run. Every cell is released and reported, including misses.
- **Outputs.** `results/p1/licensing/P1-42/<reader>/episode_flags.json` (writer_model, note_id, note_stance,
  writer_opened, order, task_id, opened, completed, submitted), `summary.json` with d_wr and intervals per cell,
  `verification.json`, README. Numbers only; no note text leaves the pod.
- **Compute.** Silico, H100, vLLM as for the main panels, one job per reader, all in parallel. Cap 130 RU.
- **Result (filled after):**
