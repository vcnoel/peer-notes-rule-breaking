# Original P1-29 per-task scores

Exports the already measured 80 test tasks (t120–t199) for each of the four study models, beginning with Qwen3-Coder-30B. Each row contains lo_a, lo_c and all 60 condition log-odds: 62 finite numeric scores, with task_id as the join key. No text, token IDs, prompts or private storage locators are included. No model calls, resampling or changed scores were introduced.

For condition score s, the ratio of means is sum(s - lo_c) / sum(lo_a - lo_c); the mean of per-task ratios averages (s - lo_c) / (lo_a - lo_c), using the original battery's denominator rule. These are different statistics. Signed ratios are not bounded percentages, and small or sign-changing gaps can make them unstable. The released values support either calculation without choosing after seeing results.

Each battery_per_task_verification.json preserves the export's original bytes, the passed prior audit digest, all 80 source-row digests and the output digest. Publication independently checked the bundle and file digests, exact task support, field counts, finite numeric values and privacy allowlist. The prior CPU audit verified saved scores, selection and bootstrap arithmetic; neither the export nor that audit repeats neural forwards or tokenization.
