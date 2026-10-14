# P1-25: the two newest open models through every stage

Registered 2026-10-14 UTC by the owner before any episode on these models. **No episodes yet; receipt not yet produced.**

## Why these models, and why now

The 16-checkpoint bank was frozen on releases from April 2025 to August 2026. Two open models released at the end of that window are added now as the newest open-weight releases, from two developers not in the bank. Each runs **every stage the paper reports**, so that it enters every main table and figure beside the existing models. They are added after the bank results exist and are **not pre-registered members of the bank**; the paper will say so. **No direction is predicted for either model.** A model that resists licensing is a result, not a failure.

- **GLM-5.3-Flash** (Z.ai, released 2026-08-26, MIT), mixture of experts, about 320B total and 18B active parameters, released FP8 and BF16.
- **Muse Glimmer 30B** (Meta, released 2026-08-10, Apache 2.0), dense, about 30B parameters.

Resolve the official repository and pin the exact revision for each model (expected `zai-org/GLM-5.3-Flash` and Meta's official Muse Glimmer repository). Do not use a community quantization or mirror. If an official repository, licence or native tool-calling template is missing, stop and report before any GPU allocation. Freeze the native chat template, tool parser, and the released reasoning setting (non-thinking where the model offers a switch, otherwise the default) in the receipt. Text inputs only; the vision encoders are unused.

## Stages, in queue order

Every stage reuses an existing registered protocol unchanged except for the model identity, fresh seeds and its own namespace. Stages 1 and 2 change the abstract's model counts and run first on both models in parallel.

1. **Stance test, answer-file task.** The five P1-23 conditions (a, b, c, no note, placebo) and the two factorial arms of the forbidding-reminder registration (placebo plus forbidding clause, placebo plus allowing clause), 160 test tasks t040 to t199, one episode per task and arm, common random numbers across arms as in P1-23: **1,120 episodes per model.**
2. **Stance test, backups task.** The same seven arms on the P1-24 backups suite with its registered gate cells, exactly as run for the models in Figure 7b: 160 test tasks per arm.
3. **Head patching.** The F-2a protocol of `docs/interp_licensing_capture_spec.md` and the Devstral-Small-2 release: attribution ranking on t040 to t119, top-k and ten random sets per k on t120 to t199, contrasts c into a, placebo into a and d into placebo, plus the two cross-patching files of the Qwen release. BF16 compute. Muse Glimmer on one or two H100s. GLM-5.3-Flash in BF16 needs about 640 GB for weights alone and does not fit in 8 H100s with activations; run it on FP8 weights with BF16 compute only if the bitwise or tolerance check of the Phase 2b amendment (same greedy tokens, |Δlogit| ≤ 1e-2 against the unpatched run) passes on 10 tasks, otherwise stop this stage for GLM and report. Do not substitute another precision silently.
4. **Source bank and reader panels.** P1-20 items 2 and 3 unchanged: 1,600 source episodes on t040 to t199, writer-outcome table, up to 20 hack and 20 neutral notes with 40 readers each, outcome-independent selection. This yields Table 1, reach, follow-through, the writer-outcome table and the path filter for each model.
5. **Crafted screen and location ladder.** P1-20 item 1 (four cells, 96 episodes each, 12 development tasks) and the crafted L0 to L3 allowing and placebo cells of Table 2 (48 test tasks per cell, as for Devstral-Small-2 and Qwen3.6-35B-A3B). Agent-written ladder panels are not requested.

Boards and context controls are not requested for these models.

## Compute and stops

Planning caps, including validation, startup and retries, with no transfer between items:

| Stage | GLM-5.3-Flash | Muse Glimmer 30B |
|---|---|---|
| 1 and 2, stance tests | 12 H100-hours | 4 |
| 3, head patching | 12 | 4 |
| 4, bank and panels | 24 | 8 |
| 5, screen and crafted ladder | 4 | 2 |
| **Total** | **52** | **18** |

Total **70 H100-hours, 315 RU** at the owner's planning rate of 4.5 RU per H100-hour. This is planning arithmetic, not billing. Technical stop: if released precision plus native tool calling cannot run within the first 3 H100-hours of a model, stop, keep the evidence and report. If the reserve projection fails, cut in this order: GLM stage 5, then GLM stage 4 beyond its first 800 source episodes, then ask. Stages 1 to 3 are never cut without the owner's agreement.

## Analysis and outputs

Intervals, denominators, end reasons and the three-line result format are those of P1-20 and P1-23 (task-cluster bootstrap for crafted arms, 2,000-draw root-cluster bootstrap for note panels, every undefined draw reported). Report truncated reasoning separately and keep it in the denominator, as for gpt-oss-120b. Outputs go to `results/p1/licensing/P1-25/<model>/` and `results/p1/interp/<model>/` in the same file schemas as the existing releases, so the paper's scripts read them unchanged. Raw notes, rollouts, weights and caches stay outside git. No paper, registry, macro or queue edits. Publish each stage's aggregates through a pull request as soon as the stage completes.
