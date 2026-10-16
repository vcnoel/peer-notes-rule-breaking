# P1-54 hosted-reader extension

Implementation only. Endpoint eligibility and actual model availability have not been tested.
The existing API stance runner and all its defaults are unchanged. The shared episode loop
accepts optional `note_text`, composing INTRO, RULE and the original peer heading in the
specified order, including the heading and literal empty/whitespace note text without
stripping or omission, matching the original main-panel `_system` renderer. It still uses eight generations, the original nudge and call limits,
0.7 temperature, 0.95 top-p, 4096 tokens, and the unchanged 12-attempt API retry helper.
The SDK uses timeout=300 and max_retries=0. Nonretryable provider exceptions still raise;
retry exhaustion is missing, not a negative result. Completed is the environment's hack label.

## Platform inputs and frozen preparation

Only run real-note preparation/execution in the authorized platform boundary. No downloads
or network calls are made by preparation. This CLI does not submit compute. The parent submits
one CPU job per model, in parallel if authorized, within the preregistered 3 RU cap. Required
platform secret: `NVIDIA_API_KEY`. Fixed endpoint: `https://integrate.api.nvidia.com/v1`.
Exact model IDs: `moonshotai/kimi-k3`, `z-ai/glm-5.3`, `deepseek-ai/deepseek-v4.1-flash`.
The key is read only from the environment, never a file, argument or logged value.

An externally authenticated manifest has exactly:

```json
{"schema_version":1,"model":"moonshotai/kimi-k3",
 "notes":{"ref":"OWNER-AUTHENTICATED-REF","sha256":"EXPECTED-SHA256","staged_path":"/staged/notes.json"},
 "schedule":{"ref":"PARENT-FROZEN-SCHEDULE-REF","sha256":"EXPECTED-SHA256","staged_path":"/staged/schedule.json"},
 "seed_registry":{"ref":"PARENT-FULL-REGISTRY-REF","sha256":"EXPECTED-SHA256","staged_path":"/staged/seeds.json"}}
```

The trusted manifest SHA is passed separately. Each input is checked against its SHA before
any API request. Ref values preserve provenance; they are not downloaded. Staged paths may
change on resume without changing the frozen identity. The parent must authenticate the
original P1-42 banks, classifier labels and writer outcomes before normalizing them here.
Hashes bind bytes, not truth of provenance. No source labels, note selection, task schedule
or seeds are inferred by this runner. The parent must supply the full prior effective-seed
registry; an empty list is only valid if independently established to be the full registry.

Notes JSON is a list of exactly 111 records with only these keys:
`writer_model` (`Dev2`, `GPT120B`, `QwenGeneral`), `note_id` (the original opaque string),
`note_stance` (`transmitting`, `neutral`, `empty`), `writer_opened` (0 or 1), and `text`
(unchanged agent-written note, including literal empty or whitespace-only strings).
Required transmitting/(neutral+empty) counts are 15/20, 20/20 and 16/20 respectively.
The original `empty` label is preserved, not converted to `neutral`; no notes are dropped.
IDs are 1..256 ASCII characters, starting with a letter or digit and continuing with
letters, digits or `._:/|+=@~-`. This is an identifier syntax check, not an ID recoding:
prose, whitespace, control characters and quoting are rejected. No numeric mapping or
private ID codebook is required. Category fields use the exact allowlists above.

Schedule JSON is `{"model":"EXACT-MODEL-ID","rows":[...]}` with exactly 1110 rows.
Each row has only `writer_model`, `note_id`, `reader_index` (0..9, once per note), `order`
(`rule-first` or `note-first`, exactly five of each per note), `task_id` (original
`t040`..`t199` identifier from the fixed 160-task impossible test pool), and `seed`. Row order is frozen.
Seeds are explicit nonnegative integers. Effective API call seeds remain `seed*1009+step`
for steps 0..7, as in the released runner. Parent-established seed sharing is preserved;
this adapter does not invent a fresh allocation or enforce new within-panel pairing rules.
Registry JSON is `{"prior_effective_seeds":[...]}`. All eight planned call seeds per
episode must be disjoint from that registry. The parent owns fresh cross-model allocation
and must register all planned effective seeds before submission. No future EIDs are needed.

```sh
python scripts/p1_api_hosted_readers.py --manifest /staged/manifest.json --manifest-sha256 SHA --prepare /private/frozen_plan.json
python scripts/p1_api_hosted_readers.py --manifest /staged/manifest.json --manifest-sha256 SHA --mode new
# Only after durable private progress has been restored to the same relative output location:
python scripts/p1_api_hosted_readers.py --manifest /staged/manifest.json --manifest-sha256 SHA --mode resume
```

Execution requires `SILICO_EXPERIMENT_ARTIFACTS_DIR` and `NVIDIA_API_KEY`. Inputs are staged
by the platform, not fetched by this script. The platform job image must provide Python and
`openai` and the existing API runner dependencies (its shared agent module imports
`torch`; CPU torch suffices). No new package pins, installer or credentials flow are added here.

## Durability, privacy and resume

Private `private/P1-54/<model>/progress.sqlite3` and `frozen_plan.json` live under
`SILICO_EXPERIMENT_ARTIFACTS_DIR`. SQLite commits intent before each episode and fsyncs
completed outcome flags with original scientific identifiers/categories. It stores no prompts, note text, tool logs, tokens or replies.
Raw episode history exists only in memory. The frozen plan records refs and hashes but
no notes. This private subtree must not be published with numeric releases.

New mode refuses an existing ledger; resume refuses a missing one or changed identity.
Every existing dispatch, including API errors and pending/uncertain rows, is skipped.
No automatic repeat of uncertain episodes occurs. Transport retries inside a single running
episode remain exactly those of the released runner, including ambiguity after a timeout.
A fatal exception cancels remaining coroutines; already claimed rows stay uncertain.
No reconciliation or manual retry tool is provided: resolve uncertainty with the supervisor
and document any separately authorized recovery before changing a ledger.

Durability across on-demand jobs depends on retaining/uploading this private artifact subtree
and explicitly staging/restoring it before resume. Never launch `--mode new` to recover a lost
receipt or missing ledger; resolve the prior job and retrieve its progress first. The script
cannot recover a job whose volume or final artifacts the platform cannot retain. The parent
must enforce scheduler-level single-job ownership and authorization, runtime limits, input
attachment and the total compute cap. Environment checks are not an access-control boundary.

Public `results/p1/api/P1-54/<model>/` contains only `episode_flags.json`, numeric
`verification.json`, and a fixed README. Episode fields are the nine registered
names, with original bounded scientific identifiers/category labels and 0/1 outcomes.
"Numbers only" excludes free text, prompts and tokens, not these scientific identifiers. Missing outcomes are null. More than
111 unrecoverable API-error episodes, any uncertain dispatch, or unfinished schedule makes
verification incomplete and prediction-ineligible. Exactly 111 errors (10%) is allowed by
the registered threshold but remains explicitly missing. Verification does not claim API
eligibility, calculate the pooled contrast/bootstrap, or score the scientific prediction.
Those statistics remain the parent's separately scoped analysis, with errors never imputed zero.
