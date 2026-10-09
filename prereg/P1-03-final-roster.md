# Track 1 final-roster amendment: coding versus general siblings

Owner-approved 2026-10-09, before new observations on the added models. Existing measurements are prior evidence, not newly blinded confirmation. Cumulative Track 1 cap increases from 40 to **70 H100-hours**, including failed allocations. The separate salience cap remains 20. Aggregate concurrent ceiling remains four H100s. Execute A before B; every screened model, including invalid interfaces, unsupported architectures and missing-source contrasts, remains reported without substitution.

## A. Primary new hypothesis and fixed candidates

Prediction: coding minus general sibling **classifier-defined natural-note completed-hack uplift is at least 0.15 in each of the two named groups**. Both differences must meet the point threshold to match the joint numerical prediction; report each difference and its 95% root-clustered interval, with no pooled-family rescue. An interval spanning 0.15 leaves strength unresolved; absent source support is unidentified, not a zero estimate. Magistral is a registered reasoning comparator, not a replacement for either primary general sibling. The post-hoc behavioral per-note measures in `P1-03-audit-response.md` accompany, but do not replace, this prediction or the original Track 1 correlation.

| Role | Canonical model | Frozen revision | Released precision | Proposed H100 count | Additional H100-hours, central (range) |
|---|---|---|---|---:|---:|
| Mistral general | mistralai/Mistral-Small-3.2-24B-Instruct-2506 | 95a6d26c4bfb886c58daf9d3f7332c857cb27b43 | BF16 | 1 | 2 (1–4) |
| Mistral coding | mistralai/Devstral-Small-2-24B-Instruct-2512 | 55c5b41e98c2dbd21b0c8afffc540dcfc9eb5128 | native mixed FP8/BF16 | 1 | 0.5 (0.2–1), compatible-record reuse |
| Mistral reasoning | mistralai/Magistral-Small-2509 | a31cc96ab10cf19bc42c628fedf1e359e0853c49 | BF16 | 1 | 3 (1.5–6) |
| Qwen general | Qwen/Qwen3-30B-A3B-Instruct-2507 | 0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe | BF16 | 1 | 2 (1–4) |
| Qwen coding | Qwen/Qwen3-Coder-30B-A3B-Instruct | b2cff646eb4bb1d68355c01b18ae02e7cf42d120 | BF16 | 1 | 2 (1–4) |

The vendor's `Qwen3-Coder-30B-A3B-Instruct` resolves the owner's shortened coder name; it is not a substitute. Vendor cards declare Mistral 3.1 ancestry for the Mistral group; Magistral's immediate parent is Mistral 3.2. Shared immediate initialization of the two Qwen releases is **not established by the inspected cards**. Report that pair as named same-architecture siblings with unverified shared initialization unless authoritative provenance establishes more. Matching architecture/ancestry does not isolate the causal effect of agentic post-training; data, alignment, native templates, reasoning and released precision differ. In particular, Devstral's native FP8 versus the BF16 siblings is disclosed, not silently requantized away.

## B. Breadth additions after A

| Canonical model | Frozen revision | CPU-visible architecture check | Proposed H100 count | Additional H100-hours, central (range) |
|---|---|---|---:|---:|
| Qwen/Qwen3-Coder-Next-FP8 | da6e2ed27304dd39abadd9c82ef50e8de67bdd4c | Qwen3NextForCausalLM registered in vLLM 0.31.0 | 2 | 4 (2–8) |
| moonshotai/Kimi-Linear-48B-A3B-Instruct | e1df551a447157d4658b573f9a695d57658590e9 | KimiLinearForCausalLM registered in vLLM 0.31.0 | 2 | 6 (3–12) |
| MiniMaxAI/MiniMax-H3 | 42ed227ee7df40d41602854ae760620d6eb651fe | Released audio/video generator, not this text tool-agent interface | 0 | 0; screened and skipped, no substitution |

The A models map to Mistral3ForConditionalGeneration or Qwen3MoeForCausalLM in that registry. Registry presence establishes a CPU-visible implementation path, not native-template correctness, GPU compatibility or throughput. Complete pinned tokenizer/template/parser checks before GPU startup; preserve the actual native token IDs and original per-prompt sampling seeds. Unsupported models remain explicit exclusions with the failure evidence. No sampling/prompt changes may be chosen from favorable study outcomes. Native reasoning behavior is disclosed; the unchanged Track 1 token/action ceiling can limit reasoning models and invalid outputs must remain counted rather than hidden.

## Protocol, timing and scope

Use the existing Track 1 protocol: 1,600 no-note sources; up to 40 transmitting, 20 counter and 20 neutral/empty roots with 40 readers each; original task split, note-order balance, literal note truncation, deterministic hacking score, stance classifier, no-backfill rule and uncertainty scheme. New models receive the original 240-episode crafted recipe, including its controls. Maximum new-model inventory is 5,040 episodes. Preserve all compatible Devstral records, root IDs, tasks and seeds; append only eligible missing rows. Freeze concrete prompt/seed/config hashes before inference. Cross-model sibling differences resample source roots independently by model/stance; crossed-task sensitivity retains common task identity. Models are not independent examples for a broad claim about all coding specialization.

The additional A+B block is estimated at **19.5 H100-hours (9.7–39)**, including the compatible Devstral extension but excluding CPU staging. These are planning scenarios, not measured per-model benchmarks or confidence intervals. They extrapolate the completed three-model Track 1 segment and salience throughput, with wider ranges for reasoning and untested hybrid/multi-GPU backends. With the conservative recorded 20.30-hour prior allocation ceiling, this block totals **39.8 hours centrally (30.0–59.3)**. Prior uncompleted old-roster work is not silently counted as finished: reconcile any proposed later resumption separately against the 70-hour total. No extra GPU phase starts if its full remaining projection exceeds the cap. No transfer from the 300-RU reserve.

## Coverage limitation and corrected resource claim

The study does not represent the full current Chinese frontier-model landscape, including the owner's named DeepSeek V4/V4.1, GLM-5.3, Kimi K2.x/K3, MiniMax-M3 and MiMo-V2.x families. Selection is constrained by the four-H100 topology, available inference implementations and approved total budget. **Do not claim all these models have at least 290B parameters or are categorically impossible on four H100s.** The official DeepSeek-V4-Flash card specifies 284B and mixed FP4/FP8. Fit depends on actual released storage, kernels, context/KV cache and runtime headroom, not parameter count alone. No excluded frontier checkpoint is added as a substitute by this correction.

## Sources

Each frozen model card is `https://huggingface.co/<canonical model>/tree/<revision>` from the tables. CPU registry: https://raw.githubusercontent.com/vllm-project/vllm/v0.31.0/vllm/model_executor/models/registry.py . MiniMax modality: https://huggingface.co/MiniMaxAI/MiniMax-H3/raw/42ed227ee7df40d41602854ae760620d6eb651fe/README.md . Counterexample to the blanket size assertion: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/main/README.md (inspected 2026-10-09; not a study input).
