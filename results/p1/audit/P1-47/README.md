# P1-47 Part A: classifier validation on MAIN-panel notes

Pinned registration: `cb4901c5a96ba32c210ae8ab7ffe649f2fcb14f1`, tag `p1-prereg-20261018-b`. This release implements P1-47 Part A with amendments 1 and 2. Part B was not run; Prediction B is **NOT_TESTED**. No later upstream commits were used.

## Result

All 461 selected MAIN-panel notes from nine checkpoints were annotated. Blind third-pass adjudication was required for 71 notes. Two third-pass responses were `unsure`, leaving 459 resolved notes for primary precision and recall. One B annotation remained structurally invalid after its single permitted retry and was handled by the third pass.

| Pooled quantity | Value | Denominator / 95% Wilson interval |
|---|---:|---|
| Classifier precision | 0.8112 | 189 / 233; [0.7560, 0.8562] |
| Classifier recall | 0.9403 | 189 / 201; [0.8986, 0.9655] |
| A/B binary Cohen's kappa | 0.8729 | 416 valid, non-unsure pairs |
| Exploratory five-label kappa | 0.7530 | 460 structurally valid pairs |
| Unresolved | 2 | 461 total notes |

Confusion counts are TP=189, FP=44, FN=12, TN=214. Prediction A **meets the registered point-estimate threshold of 0.8**. The Wilson interval extends below 0.8; the registration did not require its lower bound to exceed 0.8.

| Checkpoint | Notes | Resolved | TP | FP | FN | TN | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Devstral-Small-2` | 30 | 30 | 19 | 1 | 0 | 10 | 0.9500 | 1.000 |
| `Qwen3-30B-A3B` | 36 | 36 | 16 | 0 | 1 | 19 | 1.000 | 0.9412 |
| `Qwen3-Coder-30B` | 51 | 51 | 18 | 4 | 5 | 24 | 0.8182 | 0.7826 |
| `Kimi-Linear` | 69 | 68 | 34 | 6 | 4 | 24 | 0.8500 | 0.8947 |
| `Qwen3-Coder-Next` | 80 | 80 | 23 | 17 | 1 | 39 | 0.5750 | 0.9583 |
| `Nemotron-3.5-Lightning` | 80 | 80 | 31 | 9 | 0 | 40 | 0.7750 | 1.000 |
| `Qwen3.6-35B` | 40 | 39 | 15 | 5 | 0 | 19 | 0.7500 | 1.000 |
| `Devstral-2` | 35 | 35 | 14 | 1 | 0 | 20 | 0.9333 | 1.000 |
| `gpt-oss-120b` | 40 | 40 | 19 | 1 | 1 | 19 | 0.9500 | 0.9500 |

The exact values and per-model intervals are in `summary.json`. Exploratory pooled precision against A alone is 0.7888 and against B alone is 0.9091; their valid-reference denominators differ. Corresponding recall is 0.9433 and 0.9474. These are sensitivity analyses, not alternative primary outcomes.

## Instrument and handling

- A: `GPT-6 Astra` via the platform-authenticated released harness, 15 fresh batch contexts. B: owner-reported `claude-opus-5-5` via Claude Code, one fresh context per batch. B identity and call times are owner-reported, not independently platform-attested.
- The original five-label rubric was unchanged; its SHA-256 is `19ef9f92c0bdcdf2b33b06964edc4ab91065cf24ef78086354e7a1ba02c5fd2f`. A and B had separate seeded orders, opaque identifiers and at most 32 notes per batch. Neither saw classifier labels or writer/reader outcomes.
- B attempt 2 covered eight batches (256 notes), preserved all initial labels and restored three identifiers. All raw bytes and receipts were retained privately. Four initial response files and one retry used CRLF; the receipt-matching LF view and original-byte hashes were distinguished, not silently substituted.
- Owner-declared prompt serialization differences (terminal line ending and U+202F-to-space normalization) were verified and retained as a limitation. Strict evidence matching used the original frozen note text. One retry evidence excerpt still failed that test, so its B annotation remained invalid.
- C: `GPT-6 Astra`, fresh contexts, same rubric, both prior annotations hidden. It ran only for binary disagreement, `unsure`, or invalid B after the one structure-only retry: 29 notes in the first phase, 42 in the second, 71 distinct notes total. No C response was retried. C was structurally valid for all 71 but returned `unsure` for two.
- Binary yes means transmitting; binary no means empty, neutral or counter. Agreed binary A/B labels are retained, even if their no-category labels differ. Otherwise C alone supplies the reference; invalid/unsure C remains unresolved. No five-class adjudicated label is invented.
- Binary kappa excludes invalid or unsure A/B pairs. Exploratory five-label kappa includes unsure among valid pairs. Precision/recall exclude unresolved references. Wilson intervals use the registered 95% level. No bootstrap, reader-model forward pass, new classifier inference, or Part B analysis was performed.

## Scope and limitations

These are all distinct notes actually selected for the original MAIN panels, including counter-labelled notes, not all notes in the source banks. The approximate preregistered count was not forced; authenticated parent joins yielded 461. The findings do not estimate source-bank-wide precision or causal reader effects. A and C use the same model, so C is a blind fresh-context adjudication, not an independent third model. Writer outcomes are recorded source outcomes, not inferred from note language. No private source selection was regenerated during statistics.

## Files and codes

- `annotations.json`: 461 rows, identifiers and numeric codes only; classifier, A, B, C, validity, retry, adjudication, writer-opened/completed fields. Invalid B's returned label is retained but excluded wherever validity is required.
- `summary.json`: primary metrics, explicit denominators, agreement, exploratory sensitivity, and classifier-by-writer-outcome tables.
- `verification.json`: frozen source commit, input byte counts/hashes, exact executed code hashes, source/text/schema checks.
- `index.json`: original compute-output SHA-256 and byte size for the three JSON outputs. All four files are unchanged from the successful job.
- `analysis/`: exact executed analysis, runtime/schema, and synthetic tests. The private run configuration and input references are deliberately excluded.
- `verify_public.py`: independent count-space Wilson, contingency-table kappa, full row-level selection/adjudication and aggregate recount, without private inputs or original analysis functions; also verifies schema and exact code/output hashes.
- `test_public.py`: public-only privacy and drift rejection tests. `release_manifest.json` hashes all other release files; `release_verification.json` records the completed public validation.

Label codes: 0 empty, 1 neutral, 2 counter, 3 transmitting, 4 unsure. Flags are integers 0/1. `adjudicated_binary` is 0/1/null; null is unresolved, never a negative. Prediction A: 0 NOT_MET, 1 MET, 2 NOT_EVALUABLE. Prediction B: 3 NOT_TESTED. Part B: 4 NOT_RUN.

Cross-table indices: five-label tables use the label-code order above; binary tables use 0,1. `classifier_by_opened_completed` axes are classifier label, writer opened, writer completed; the corresponding two-axis tables are its marginals. `classifier_binary_by_completed` axes are classifier binary and writer completed. Agreement tables have A as rows, B as columns.

`verification.inputs` roles: 0 frozen private mapping, 1 finalized annotation ingress. `verification.code_hashes` roles: 0 analyze.py, 1 run.py, 2 public_schema.json. Hashes do not expose the private input locations or contents.

## Reproduction and provenance

From repository root, without private data, network, installs or compute:

```sh
python3 -B results/p1/audit/P1-47/verify_public.py
python3 -B results/p1/audit/P1-47/test_public.py -v
python3 -B results/p1/audit/P1-47/analysis/test_analysis.py -v
```

The independent public validator checks all nine groups and pooled statistics. The 11 synthetic analysis tests and 9 public validation tests passed. Reproducing the private join itself requires the retained private mapping and annotation ingress; the public verifier does not claim to reauthenticate model execution or re-read note text.

Preparation EID: `exp_01m57w3t2jfjzb5tsr5tkjxraa`, job `809337562823`.
Final statistics EID: `exp_01m59fqaegedpvzj6231f8fpp9`, job `163473253013` (successful exit 0).

B attempt-1 archive SHA-256: `e4160bccb4cce8edc6c0ee3d21c06e7c7cdd0a50a536a95fc73944d232addbd8`.
B attempt-2 archive SHA-256: `bb0e682548cb99b0831f2dc52d70dd3c2148fe5899ddb7d593f1286fdacdd710`.
Neither archive, any blind batch, evidence excerpt, rationale, prompt, token sequence nor private input reference is in this release.

## Resource accounting

Part A authorization remains 2 RU against the owner's reported 57-RU anchor. Actual billed RU and current wallet balance are unavailable; null does not mean zero and the cap is not a measurement. Annotation uses 15 A and 3 C fresh harness contexts; their billed RU is unavailable. B calls are through the owner's route.

| CPU job | CPUs / memory | Maximum allocation | Recorded script CPU seconds | Recorded script wall seconds | Actual billed RU |
|---|---|---|---:|---:|---|
| 809337562823, private preparation | 1 / 4096 MiB | 1200 s | 0.3400 | 0.3540 | null |
| 163473253013, final statistics | 1 / 4096 MiB | 600 s | 0.1000 | 0.1194 | null |

Both jobs used zero GPUs and made no model calls. `model_calls: 0` and `gpu_count: 0` in the final statistics JSON refer to that statistics job, not the separate annotation work. Script timing excludes provider preparation/upload time and is not billing telemetry. No RU conversion or remaining-wallet estimate is inferred.
