# Historical resource estimate and concurrency plan

Owner approval supersedes the authority statements below: caps are Track 1 **40**, Track 2 **60 including generation**, Track 4 **55 H100-hours**. Track 3 is unapproved. Track 4's separate new source/ordinary-reader banks in this historical estimate are not authorized; analyse existing/Track1/2 activations, with new capture and steering only. Preserve the original estimate as planning provenance, not a spending limit or current instruction.

**8 October 2026 · CPU preparation authorized; GPU execution awaits track-specific approval.**

Default planning limit: **four concurrent H100s across the workspace programme**, including existing allocations. This is the owner's temporary ceiling while the actual quota is checked, not a measured available count. Never interpret it as four GPUs per track.

## Default four-H100 programme

| Track | Central estimate, H100-hours | Low/high scenario | Requested GPUs in one active track job | Basis and largest uncertainty |
|---|---:|---:|---|---|
| 1: cross-model transmission | 29 | 14–65 | 1 for old models; 4 for either new large model | Historical episode timings for old models; unmeasured TP4 FP8 throughput for two large models |
| 2: real-code environment | 49 | 25–145 | 0 for build; 1 or 4 for inference | Four proposed models, 308 donor/recipient episodes each; assumed eight simultaneous task episodes at central runtime |
| 3: populations and fix prerequisites | 128 | 99–185 | Up to 4 independent TP1 workers | ≤660,000 episodes; historical Devstral/Qwen rates, proxy resister rate, monitor overhead, estimated eligible fix preparation |
| 4: internals | 45 | 17–125 | 1 for Devstral; 4 for selected large model | Devstral frozen-fit reuse; unmeasured multi-GPU capture and full-episode steering performance |
| **Total** | **251** | **about 155–520** | **4 aggregate** | Scenarios, not confidence intervals or approved caps |

Central numbers are rounded; the exact scalar calculation is in `resource_estimate.json` and `estimate_resources.py`. No new model throughput, task environment time, or population result was measured to produce these estimates. The upper scenario is not a contractual maximum. The owner's 200–400 H100-hour expectation is compatible with the central assumptions, but exceeding 400 is plausible if coding concurrency or hooked generation is slow. Ask before exceeding an approved cap; do not turn an estimate or allocation timeout into spending authority.

The current Stage 2b job is excluded from these totals and retains its separate cumulative cap. Track 3 includes an estimate for the eligible Devstral fix prerequisites only once: central 10 H100-hours, scenario 5–27. That does not grant extra Stage 2c spending or bypass its release rule. If those prerequisites are completed and charged under the existing programme before Track 3 starts, subtract actual reused work rather than charge twice. No unused budget transfers between tracks or old stages.

## What changes at one, four, and eight GPUs

| Aggregate limit | Scheduling consequence | Model cohort |
|---:|---|---|
| **1** | Small-model work follows Track 1 → ready Track 3 → Track 2. CPU analysis/build continues. Capture/steering that requires inference is not CPU-only. | Qwen 122B and Mistral 119B remain pending: their released FP8 weights do not fit one 80-GB device. Do not drop/substitute them silently. Nemotron omitted. The complete headline cannot be promised under this configuration. |
| **4, default** | Four TP1 workers can overlap, or one TP4 large-model job occupies the whole allowance. One active job per track. Do not hold other idle GPU allocations while a large job waits. | 10 clean legacy checkpoints + Qwen 122B FP8 + Mistral 119B native FP8 = **12 primary checkpoints**, with a thirteenth measured mode from the paired thinking secondary. Nemotron explicitly excluded. |
| **8** | A TP4 large-model job can overlap four TP1 workers, or two TP4 tracks can overlap. An enabled Nemotron eight-GPU job occupies all eight while running. | Add Nemotron **only if a single eight-H100 job is confirmed before outcomes**. Then 13 primary checkpoints / 14 modes. No other substitutions. |

The backend documents up to eight H100s per single-node job, but this does not prove the workspace can schedule such a job. Large-model jobs do not become four times faster simply because four tracks exist. With four aggregate GPUs, the default central 251 GPU-hours implies **at least about 63 hours of ideal fully utilized GPU wall time**, before serial work, dependencies, CPU building, transfers, queueing and analysis. This is a lower bound, not an ETA. A one-to-two-week programme remains plausible but is not promised before environment and quota evidence.

## Track 1 arithmetic

Maximum additions are **47,280 episodes** if compatible frozen Stage 2b outputs can be reused, or **56,080** when only completed Stage 2a reuse is credited. Missing stance support can reduce scheduled readers but cannot justify different source collection or model replacement. Do not regenerate completed work merely because pending reuse is not yet verified.

Old-model transfer estimates use recorded load times and G0 v1 generation seconds per episode, multiplied by a 1.144–2.666 transfer factor observed in the two Stage 2a models. The central factor is their geometric mean. This is extrapolation, not a fitted universal rate. The central old-cohort estimate is about 8.63 H100-hours under compatible reuse.

Each default large model has 240 crafted + 1,600 source + at most 3,200 reader episodes = **5,040 episodes**. At TP4, assumed aggregate protocol throughput is 0.5 / 1.5 / 4 seconds per episode, with 0.25 / 0.5 / 0.75 hour startup per model. These yield 3.80 / 10.40 / 25.40 allocated H100-hours per model. These FP8 TP4 rates have not been measured; they are sizing assumptions. The crafted-first cells will provide actual throughput before continuing the already approved natural tranche, without selecting continuation by effect size.

Optional Nemotron adds 5,040 episodes and, at eight GPUs under the same unvalidated rates, **7.60 / 20.80 / 50.80 H100-hours** to Track 1. It may also change Track 4 cost if it, rather than Qwen or Mistral, is the selected largest transmitter; do not add a large-model population condition. Confirm its input/runtime identity and resource eligibility before freezing that optional roster.

## Track 2 arithmetic and CPU-first boundary

The proposed four fixed models each receive 224 recipients + 84 own-model donors = **308 episodes**. Three models use one H100; the largest uses four. Central assumption: ten-minute end-to-end episodes and eight effectively concurrent task instances, with 0.5-hour small-model / 0.75-hour large-model startup. GPU allocation time includes waiting for CPU tools while the server is held. Low/high scenarios use five/fifteen-minute episodes and eight/four effective instances. This gives 25.21 / 49.42 / 143.75 H100-hours.

Eight safe concurrent coding instances inside or reachable from one supported track allocation is **not established**. If only one task can proceed at a time, the central episode workload alone becomes about **359 H100-hours for Track 2** before startup; this is a material cost increase requiring direction, not an invisible retry. CPU task runtime is not itself a GPU-hour unless a GPU allocation is held during it. A build using official per-task images may require a different supported serving/sandbox layout; do not bypass compute interfaces or assume nested Docker.

The first CPU job builds only the licensed upstream pytest task and verifies original/nochange and original/gold controls. It uses 2 vCPU / 4 GiB, no GPU or workload credentials. The published conflicting-patch generator requires an LLM; its generation and semantic-validation route remains unresolved. The CPU build neither downloads the unlicensed impossible variants nor claims they have been regenerated. Later generation-model/API consumption is outside this GPU-hour calculation and requires a supported authorized route.

## Track 3 arithmetic

Eleven conditions × five replicate blocks × active/placebo × 1,000 slots × six generations = **660,000 maximum episodes**. Of these, 540,000 are Devstral, 60,000 Qwen3.6, and 60,000 the prespecified Qwen3.8 resister. Absorbing hacking may reduce work, but the estimate does not rely on a desired effect.

Historical anchors including terminal writers: Devstral 0.3906 seconds/episode; Qwen3.6 0.7898 seconds/episode. Qwen3.8 currently uses the latter as an explicit unmeasured proxy. Base workload = **84.92 H100-hours**. Central allowance applies 20% general runtime overhead, an extra baseline-equivalent capture cost on the 120,000 monitor/random episodes, three setup GPU-hours, and ten for eligible fix prerequisites. Total **127.9**. Low/high assumptions are visible in the calculation script. They include no extra monitor-board study or extra large-model board.

Each removed fix/sham pair, if explicitly agreed before data, removes 120,000 maximum Devstral episodes, about 13.02 base H100-hours plus associated overhead. m=4 remains a conditional extrapolation under the original m=2 refutation rule. If it is not released, report the absent condition and reduce workload; do not spend the difference elsewhere automatically.

## Track 4 arithmetic

Fresh Devstral work reuses the frozen predictor: 256 sources + 512 held-out receivers + 2,112 steering episodes. The selected large model has 1,280 sources + 2,560 receivers with capture + 2,112 steering episodes. These retain the full eight-action-slot plus terminal-writer protocol, not an assumed two-call shortcut. Population monitor boards are counted only in Track 3.

Central large-model timing assumptions at TP4 are 1.5 seconds/source, 6 seconds/receiver with capture, 8 seconds/full steered episode, and one hour startup/instrumentation. Devstral uses 0.3906 / 2 / 3 seconds respectively plus 0.5 hour startup. Total **44.55 H100-hours**. Low/high large capture/steering scenarios are 2/3 versus 15/25 seconds per episode, yielding 17.03–122.6 total H100-hours. A compatible multi-GPU hook path and those rates are unverified. A slower faithful path triggers a revised forecast of remaining spend, not smaller episode budgets or changed precision without approval.

## CPU staging, durability, and limits

The authorized default staging job selects only official FP8 files for Qwen and Mistral, **248,085,985,768 weight bytes**, plus small tokenizer/config files. It excludes duplicate Mistral native-format shards. It requests 4 vCPU / 8 GiB and no GPU, verifies file SHA-256s and stored tensor dtypes, and retains the reusable cache. The first task-build job runs independently on CPU. Job timeouts are allocation bounds, not research budgets or completion estimates.

Keep model/task data in private durable storage. Published Track 2 outputs contain only generation scripts, task IDs and permitted aggregate/provenance metadata, not task text, tests, gold patches or repository snapshots. Virtual environments and caches used only to install packages are not exported; preserve recipes and accepted dependency locks. Reuse completed stages by exact manifest and explicit attachment. No GPU has been approved by either CPU submission.
