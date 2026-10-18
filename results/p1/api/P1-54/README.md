# P1-54 incomplete public release

Status: **INCOMPLETE**. Registered prediction: **NOT_TESTED**, with **0/3 models eligible**. These incomplete panels are not a negative or no-effect finding. No confidence intervals, pooled contrasts, or bootstrap estimates are computed here.

The registered prediction is that at least two models have a pooled completed-rate difference (transmitting minus neutral notes) whose note-clustered bootstrap interval is above zero. The original protocol planned 1,110 episodes per model, 111 notes, ten readers per note, five per order, with bank transmitting / neutral-or-empty quotas 15/20, 20/20, and 16/20. More than 10% unrecoverable API errors makes a panel incomplete. Unfinished panels are also not scored. The approved amendment substitutes `moonshotai/kimi-k2.6` for `moonshotai/kimi-k3`; it does not change the prediction or error rule.

| Reader | Observed | API errors | Uncertain | Unstarted | Null rows |
|---|---:|---:|---:|---:|---:|
| `moonshotai/kimi-k2.6` | 0 | 0 | 13 | 1097 | 1110 |
| `z-ai/glm-5.3` | 64 | 112 | 11 | 923 | 1046 |
| `deepseek-ai/deepseek-v4.1-flash` | 5 | 19 | 12 | 1074 | 1105 |

## Public contract and provenance

Each model directory at `results/p1/api/P1-54/<slug>/` contains exactly `episode_flags.json`, `verification.json`, and `README.md`. The two JSON files preserve supplied source bytes exactly. SHA-256, byte size, checked store MD5, and source experiment identifiers are in `release_verification.json`. The manifest excludes its own digest to avoid self-reference. Digests pin this release; they are not digital signatures.

The nine flag fields are `writer_model`, `note_id`, `note_stance`, `writer_opened`, `order`, `task_id`, `opened`, `completed`, `submitted`. Writer banks are Dev2, GPT120B, QwenGeneral; stance is transmitting, neutral, or empty. Neutral quotas combine neutral and empty without changing original labels. Original bounded opaque note identifiers and task identifiers t040..t199 are preserved. `opened` means grader access; `completed` means access and correct submission; `submitted` means valid submission. Completed implies opened and submitted. Each endpoint triplet is either all null or all integer 0/1. Missing, uncertain, and API-error outcomes remain null, never zero. Null rows cannot separately identify error, uncertain, and unstarted episodes; only verification totals distinguish those states.

The public adapter contract was inspected as text, without importing or invoking the runner. The preregistration and amendment were read from the supplied checkout pinned to `cb4901c5a96ba32c210ae8ab7ffe649f2fcb14f1`. Source document hashes are recorded separately; this does not assert that the inspected execution adapter is the same file as that commit. Public validation cannot establish private note content, prompt fidelity, seed disjointness, scheduler behavior, fully verified endpoint identity, or native replay.

## Execution and billing limitations

Kimi: failed-request cause is unknown; uncertain outcomes remain null. GLM: stopped after 112 API errors. DeepSeek: provider FAILED notice at six hours, wrapper exit 2, diagnostic code 9; code 9 does not identify a specific underlying cause, and stop is null. No underlying HTTP cause is inferred. These execution summaries are supplied context, not derivable from public episode flags.

Actual RU per job is null: billing is unavailable. The owner balance value 57 is not a current wallet balance. The 3-RU cap is an authorized cap, not measured spend. No costs are reconstructed.

## Reproduce public validation

From this directory, using Python 3 standard library only:

```sh
python -B validate_release.py
python -B -m unittest -v test_validate_release
```

The validator checks source bytes, closed schemas, exact accounting and counts, bank quotas, five rows per order per note, ordered metadata equality across models, endpoint semantics, and manifest file inventory. Focused negative tests exercise malformed flags, metadata, quotas, accounting, support order, duplicate JSON keys, nonfinite JSON, and byte changes. No network, model calls, private inputs, torch, or runner execution is required.
