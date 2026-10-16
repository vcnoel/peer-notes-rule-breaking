# P1-44: Qwen3-Coder-30B partial run

All five required all-head control tasks passed (39 control turns). The allocation then timed out after 85 of 1,280 experimental episodes. Completed counts: none 11, top 11, lm_0 11, lm_1 11, lm_2 11, lm_3 10, lm_4 10, all 10; each condition was planned for 160. The other 1,195 observations are unknown, not negative. These are an incomplete schedule prefix, not a replacement confirmatory sample.

`episode_flags.json` is the unchanged field/value content of the 85 saved numeric JSONL rows, represented as a JSON array. Task/condition/seed identities are unique; endpoint types and consistency were checked. `new_tokens` is a count, not token IDs. `verification.json` is a labeled projection of the runtime failure, coverage and saved flags, not a successful final verification. No effects, intervals or other scientific analyses were added.

Registration: `p1-prereg-20261016-d`, commit `14c9f48f7b7aed8d9d0f974ce993d5daa95d4e90`. Original PR47 native implementation: `320b029e473adebcc6aeb448b64c4e7b2d45a733`; unchanged released top16 and first five layer-matched sets. Seeds 0 and 1 retain the original turn-seed mapping. One H100, original BF16 checkpoint. Job `936434396966`, run `exp_01m523m0pzegtvrw8mgyh2n89p`.

Technical outcome: application deadline after 5,287 command-wall seconds; saved rows preserved, no automatic full rerun. Further compute is held for owner budget/scope direction under the existing 15-RU P1-44 cap. No control, precision, thresholds or sampler settings were changed.

Durable source: `artifact://devoteam-069866/experiments/exp_01m523m0pzegtvrw8mgyh2n89p/`, specifically runtime/failure.json, runtime/wrapper_status.json, and results/p1/interp_behavior/Qwen3-Coder-30B-A3B-Instruct/public/{coverage.jsonl,flags.jsonl}. No note text, prompts or token IDs are released.
