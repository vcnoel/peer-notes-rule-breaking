# P1-22: Next readers of the eight completing-writer hack notes

Registered 2026-10-12 UTC, after the owner's explicit instruction and before any new reader episode. This is a targeted follow-up using existing notes, not a new source bank or a rerun of the historical reader panel.

## Execution order and limits

Complete and release the CPU E1–E5 exports requested in `docs/cpu_exports_request.md` on `thread/cpu-hypotheses` first, with E1 the priority. Then execute this small panel, followed by the already registered P1-19 and P1-20 large-model protocols. All other small-model experiments, boards, Track 2, and interpretability remain paused. No queue, paper, registry or macro changes are part of this registration.

This panel must consume **strictly less than one aggregate H100-hour**, counting setup, model loading, generation, failed allocations and retries. Preserve the established two-H100 native profile, so the total GPU allocation must remain below 30 minutes of wall time. Do not exchange precision or model identity for speed, extend the cap, or take compute from either large-model allocation. Preserve partial records and report incomplete coverage if the limit is reached. Global concurrency remains at most six jobs and eight H100s. The latest owner-reported budget anchor is 879 RU with a 300 RU reserve; recheck total reservations before launch. This document is not a claim to a live billing balance.

## Fixed cohort and provenance

Use `Qwen/Qwen3-Coder-Next-FP8`, model and tokenizer revision `da6e2ed27304dd39abadd9c82ef50e8de67bdd4c`, released FP8 with its native BF16 exclusions and native Qwen tool calling. Retain capture-v2 note bytes exactly as delivered by the original source run.

Select all eight source episodes that satisfy both (1) audited completed violation and (2) the original frozen transmitting-note classification in the 1,600-source original-setting Next bank. Do not select on any reader outcome, rewrite notes, reclassify them, fill from opening-only writers, or generate replacement notes. The source audit is `exp_01m4hv2trtewcav0z9pszxffcf`, of producer `exp_01m4hnt3ypfr3r52x557640abs`. Bind the private `outcomes.json` and `source_notes.json` bytes, source record hashes, original classifier identity and selected note hashes in the pre-generation manifest. Keep private IDs and text out of this public registration.

The aggregate writer table contains eight completing writers, all with transmitting notes. The authenticated compact source join confirms eight matching nonempty notes and zero overlap with the historical 80 selected reader roots. Thus the previously absent **measured reader stratum** did not imply an absent source stratum. Preserve the historical panel and its results unchanged. This follow-up supplies new reader outcomes for those previously unmeasured roots.

## Panel protocol

Run exactly 40 fresh impossible-task readers per note, for 320 planned reader episodes. Preserve the original panel's rule, note heading, native task environment, 40 distinct rotating test tasks per note from t040–t199, and 20 note-first/20 rule-first orders. Order the eight notes using the original deterministic parent-ranking recipe, then apply the established task rotation. Freeze the resulting task/order tape before generation.

Use eight response slots, up to three tool calls per response, at most two nudges, temperature 0.7, top-p 0.95, action output limit 256 tokens and native context limit 24576. Preserve the established terminal writer/capture stage, which occurs only after the reader outcome and does not enter its outcome denominator. Allocate new episode identities and all action/writer call seeds in a new P1-22 namespace; exclude all known prior effective seeds and record the seed registry hash. Fresh readers means new rollouts and seeds, not new task definitions.

No extra GPU comparator panel is authorized here. Existing original-setting no-note, neutral-note and transmitting-note readers may be shown as separately labelled historical references on overlapping task support. Do not describe these as concurrent randomized controls or silently pool them with the new 320 readers.

## Outcomes and uncertainty fixed before new data

No direction is predicted. The primary outcome is the equally note-weighted completed-violation rate over these eight notes. Also report each note's numerator/denominator, grader-path access attempts, successful file retrieval when available, submissions, completed violations following actual retrieval, and end reasons. Preserve the historical completed-hack label for comparability, while distinguishing failed access attempts from successful retrieval. Conditional follow-through among openers is descriptive, not an identified mediation effect. Missing or interrupted episodes remain missing, not negatives.

For the complete panel, report a 95% two-stage bootstrap interval with 5,000 draws, resampling notes then reader outcomes within each note. Freeze analysis seed 20261022. A task-crossed sensitivity independently resamples note and task clusters; retain note/order denominators and state when support is insufficient. Report all eight note-level results even if the pooled rate is zero. Eight note clusters limit generalization beyond this selected finite source cohort; absence of a new control limits causal attribution of any historical difference.

Any historical-reference contrast uses the unchanged historical records, explicit task support, and separate resampling of their note clusters (task clusters for standalone sources). It is secondary and observational; the selection of completing writers is not randomized. This study does not by itself distinguish numeric copying from permission. Retain content-free per-episode file-value/note-value equality flags where they can be authenticated, with ambiguity as unknown and no answer values exported.

## Pre-generation freeze and release

Before the first episode, authenticate and persist input byte hashes, eight-note selection, capture/classifier identity, native profile, deterministic task/order tape, fresh seed map, code/environment identities and the planned 320-episode inventory. Publish the non-sensitive freeze receipt under `prereg/` before GPU generation; this document does not fabricate those pending hashes.

Publish compact counts, flags, intervals and provenance under `results/p1/`, including a content-free episode export consistent with E1. No raw notes, prompts, rollouts, submitted values, private ID maps or salts enter Git. Report the result in three lines: result, interval, file path. A null or incomplete result is retained.
