# P1-36: notes read through a tool in the two large models

- **Front / question:** the large-model uplifts (Devstral 2, gpt-oss-120b) were measured with the note in the system
  message beside the rule. Do they hold when the note arrives as a file the reader opens with a tool?
- **Registered on:** 2026-10-15, by the owner, before any episode of this stage. Status: approved by user (GPU on
  Silico, standing approval).
- **Design.** Devstral 2 and gpt-oss-120b, the notes of their main reader panels (Devstral 2: 15 hack and 20 neutral
  notes; gpt-oss-120b: 20 and 20), 40 readers per note and arm, half rule-first, eight action slots. Two arms in one job
  with shared seeds: `system_message` (the main protocol) and `tool_file` (the note is not in the system message, the
  workspace lists `notes/shared.md` under the peer heading's wording, and the note is returned when the reader opens it,
  as in the Devstral-Small-2 delivery control).
- **Prediction.** In both models the uplift under `tool_file` has its note-clustered 95% interval above zero and keeps
  at least half of the `system_message` uplift.
- **Outputs.** `results/p1/licensing/P1-36/<model>/episode_flags.json` (note_id, note_stance, arm, order, task_id,
  opened_notes, opened, completed, submitted) and `summary.json`. Numbers only.
- **Compute.** Silico, H100, about 6,000 episodes.
- **Result (filled after):**
