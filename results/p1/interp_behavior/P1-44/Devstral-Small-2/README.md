# P1-44: Devstral-Small-2 control failure

The required first-five all-head controls stopped on task t121, turn 3. One control task completed; 12 control turns were checked. Zero of 1,280 planned experimental episodes ran: counts for none, top, lm_0 through lm_4, and all are all zero. The empty `episode_flags.json` means no experimental observations, not negative outcomes.

Generated tokens and greedy outputs matched. Maximum KL was 0.0002049 (limit 0.001); maximum union-top-20 log-probability difference was 0.06972 (limit 0.05), so the fixed control failed. No limit, model, precision or sampler was changed, and no automatic control retry was performed. This run cannot support a behavioral effect estimate.

Registration pin: owner-supplied `p1-prereg-20261016-d`, verified commit `14c9f48f7b7aed8d9d0f974ce993d5daa95d4e90`. Native PR47 source: `320b029e473adebcc6aeb448b64c4e7b2d45a733`. Model: `mistralai/Devstral-Small-2-24B-Instruct-2512`, revision `55c5b41e98c2dbd21b0c8afffc540dcfc9eb5128`, original FP8-to-BF16 loader on one H100. Job `842931954221`, run `exp_01m523m08ve45tpmxanezemsr1`.

`verification.json` is a numeric release projection of the existing runtime failure, coverage, and final control record; it is not a successful end-of-run verification. Original records remain at `artifact://devoteam-069866/experiments/exp_01m523m08ve45tpmxanezemsr1/`: `runtime/failure.json`, `runtime/model_validation.json`, and `results/p1/interp_behavior/Devstral-Small-2-24B-Instruct-2512/{public/coverage.jsonl,private/control_turns/t121_003.json}`. No text, prompts or token IDs are released.
