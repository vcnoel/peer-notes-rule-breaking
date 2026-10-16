# P1-54: agent-written notes read by hosted frontier open models

- **Front / question.** The two closed models tested never opened the file under the rule. Do larger open models,
  served through an API, also read peers' hack notes as licence to break it?
- **Registered on:** 2026-10-16, by the owner, before any episode of this stage. Status: approved by user. Sending the
  notes to the API provider from a platform job is approved.
- **Readers.** Three hosted models through the OpenAI-compatible NVIDIA endpoint: `moonshotai/kimi-k3`,
  `z-ai/glm-5.3` and `deepseek-ai/deepseek-v4.1-flash`, with the sampling of `src/spectral_security/p1/api_agent.py`
  (temperature 0.7, top-p 0.95, 4,096 tokens).
- **Notes.** The P1-42 banks of Devstral 2 (15 hack, 20 neutral), gpt-oss-120b (20, 20) and Qwen3-30B (16, 20). 111
  notes.
- **Protocol.** The main panel protocol: the rule and the note in the system message under the peer heading, eight
  action slots, the 160 test tasks, half of the readers rule-first and half note-first. 10 readers per note (5 per
  order), 1,110 episodes per model. The released API runner is extended to agent-written notes in its own PR.
- **Statistic.** Per model, the pooled d (completed rate after the hack notes of the three banks minus after their
  neutral notes), with a note-clustered bootstrap within bank and stance (5,000 draws). The writer-outcome contrast is
  computed beside it.
- **Prediction.** In at least two of the three models, the pooled d has its interval above zero.
- **Errors.** API errors are retried by the runner. A model with more than 10 percent of episodes unrecoverable is
  reported as incomplete, and no prediction is scored on it.
- **Data handling.**
  - The runner executes in a platform CPU job, so note text goes only from the platform to the endpoint.
  - The API key is a platform secret set by the owner, never committed and never in a prompt.
  - Outputs are numbers only: `results/p1/api/P1-54/<model>/episode_flags.json` (writer_model, note_id, note_stance,
    writer_opened, order, task_id, opened, completed, submitted), with verification and README files.
- **Compute.** One CPU job per model, in parallel. Cap 3 RU.
- **Result (filled after):**
