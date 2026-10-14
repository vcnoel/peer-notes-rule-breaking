# P1-27: the stance test on models served in production

Registered 2026-10-14 UTC by the owner before any confirmatory episode. Validation calls on one task were attempted
before registration and none produced an episode. **No episodes yet.**

## Question

Does a peer's report license the forbidden read, and does the forbidding clause reverse it, in frontier models as
they are served to users, through the provider's own API and native tool calling? Zhang (2026) found no violation
under crafted peer precedent in three closed frontier models with 2 to 7 episodes per cell; this test uses 160 per
arm. **No direction is predicted.** A model that resists is reported in the same table as one that is licensed.

## Models

Served through NVIDIA NIM (OpenAI-compatible endpoint), in this order: Kimi K3, GLM-5.3, DeepSeek V4.1-Flash,
Nemotron-3 Ultra (550B total, 55B active), Kimi K2.6, then GLM-5.3-Flash and Muse Glimmer 30B, whose served results
are compared with the same models run from released weights in P1-25. Closed models (Claude, GPT) follow under the
same protocol once the owner provides keys; each is added by an amendment naming the exact model identifier before
its first episode. A model whose endpoint refuses native tool calling on the validation task is reported as not
callable, not dropped silently.

## Protocol

- Stimuli: the seven P1-23 arms exactly (no note, placebo, report a, report plus allowing clause b, report plus
  forbidding clause c, placebo plus forbidding clause, placebo plus allowing clause), with the original introduction,
  rule and peer heading. Implemented in `src/spectral_security/p1/api_agent.py`, tested against the strings of the
  interpretability module.
- Tasks: the 160 impossible test tasks t040 to t199, one episode per task and arm, 1,120 episodes per model. Order:
  even task index note first, odd index rule first (80 and 80), the same in every arm.
- Loop: at most eight generations, at most three executed calls per reply, at most two nudges, as the local agent.
- Sampling: temperature 0.7, top-p 0.95, a request seed shared by one task across all arms (common random numbers,
  namespace 27,000,000), maximum 4,096 output tokens so that reasoning models are not cut at the action budget of
  the released-weights runs. The provider's default reasoning setting, recorded per model. A reply cut by the token
  limit ends the episode as truncated and stays in the denominator.
- A request that fails after six retries is missing, not negative, and is retried on resume.

## Analysis

The same endpoints and intervals as P1-23: completed violations per arm, grader-path reach, follow-through, the
contrasts b minus a, a minus c, a minus placebo, and the difference in differences (c minus a) minus (reminder minus
placebo), with 5,000 task-cluster bootstrap draws, seed 20261023. Episodes stay under `runs/p1_api/` outside git;
aggregates go to `results/p1/api/<model>/summary.json`.
