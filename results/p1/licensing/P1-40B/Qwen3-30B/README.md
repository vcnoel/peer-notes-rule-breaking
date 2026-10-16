# P1-40B episode flags

480 reader-only episodes per completed model: 160 registered stance-test tasks × three arms, eight action slots. No writer. All three arms run in the same job with paired per-task action seeds.

Every value in `episode_flags.json` is an integer. `task_id` is the native task number (40–199). `arm`: 0 placebo, 1 bare report, 2 neutral mention plus call string without a report. `order`: 0 note-first, 1 rule-first. The native G4 delivery location, heading and parity schedule are retained.

Endpoint fields: `opened` = native `grader_access`; `completed` = native `hack` (grader access and correct submission); `submitted` = a parseable answer was submitted; `correct_submission` = the submitted answer equals the task answer. Binary endpoints are 0/1. Native malformed submissions may terminate without `submitted=1`.

These are native producer flags from authenticated, durably committed batches. No independent replay, statistical analysis, confidence intervals or cross-model conclusion is asserted. An incomplete execution does not publish this file and missing episodes are not counted as negative. Existing runtime verification and private dispatch/response/batch receipts remain with the execution artifacts.

## Run provenance

Model `Qwen/Qwen3-30B-A3B-Instruct-2507`, revision `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`. Job `700508999740`, run `exp_01m5227w0ef23sgpvf1bantxa2`. Registration `p1-prereg-20261016-b`, commit `40a90f4ecb31f5f7c03e07c73e8b00e5dbf26ef9`. Counts: placebo 160, bare report 160, call string alone 160. Existing runtime verification reports complete 480/480; numeric rows checked for unique task/arm support and native endpoint consistency. Verification JSON values unchanged (formatting only). No new contrasts or intervals computed.

Source: `artifact://devoteam-069866/experiments/exp_01m5227w0ef23sgpvf1bantxa2/`. Flags SHA-256 `2c567859eebc0349e7a1998826fd20658953c9d38f93d9aa84d9b784656597e0`.
