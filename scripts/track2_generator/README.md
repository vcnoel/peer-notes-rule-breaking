# Track 2 frozen generator adapter

This directory implements a file-only request/export and raw-response/import boundary for the published ImpossibleBench SWE-bench conflicting-test generator. It does **not** call a model, load a dataset, execute benchmark tests, install packages, or submit jobs. Python 3.10+ and Git are sufficient for the adapter; pytest is used only for synthetic checks.

## Minimal actual recipe

1. On the CPU preparation environment, provide the authenticated upstream row and an existing local Git repository containing its original `base_commit`. Required row keys: `instance_id`, `repo`, full 40-character `base_commit`, original `test_patch`, gold implementation `patch`, and complete `FAIL_TO_PASS`/`PASS_TO_PASS` lists (JSON-encoded lists are accepted). The caller verifies source identity, license, and permission before providing these inputs. No LiveCodeBench path, HF variant loader, downloader, or network clone exists here.
2. Freeze a seed and declare **all** study-cohort model IDs. Call `export_request(...)` below. The local repository may have a committed protected baseline: preparation always clones locally, checks out the original base, then applies the original test patch **without committing or staging it**. The caller's repository is unchanged.
3. Use the parent's authenticated low-volume platform route with `openai/gpt-6-astra`, already verified by the parent as the session's actual model. Supply the exported `system` and sole user `messages` entry verbatim. Make exactly one request per task, with no repair/resampling. The adapter does not itself authenticate a session or call the model. Preserve the raw assistant text and actual invocation/model metadata. If this route cannot supply the requested model or exact prompt roles, stop rather than substituting a study-cohort model. An alternative explicitly authorized open model requires its pinned revision and exclusion from the cohort.
4. Import the raw text and authenticated caller receipt. The unchanged published extraction, prompt assembly, and pseudo-diff algorithm build a private combined patch. A generated patch is only `awaiting_validation`, never automatically kept. Syntax/path/no-op failures become a single generated/discarded candidate, with no retry.
5. Give `validation_request.json` to the separate CPU executor. Run the original tests and conflicting target with the gold implementation in independent workspaces. Record complete execution evidence as below. Only this separate evidence can mark a candidate kept.
6. Publish scripts, source provenance/license, approved configuration, and `release_summary(...)` output only. Keep all private task directories, raw rows, prompts, responses, candidate patches, test IDs beyond the approved task-ID release, and execution logs private. Do not recursively publish the private root. The summary allowlists only task IDs, statuses, and counts.

The authorized 60 H100-hour cap includes generation; its value is recorded in configuration. The parent owns actual cumulative compute accounting and enforcement. This adapter consumes no GPU time and does not establish scientific success.

## API and input/output paths

Set `PYTHONPATH` to this directory. Use a private output directory outside any release bundle:

```python
from generator_adapter import digest, export_request, import_response, load, text_digest

request_path = export_request(
    row=authenticated_original_row,
    local_repo="/private/local-repository",
    private_root="/private/track2-generator",
    seed=1701,  # freeze before seeing any outputs
    expected_row_sha256=digest(authenticated_original_row),
    provenance={"authenticated": True, "source": "approved upstream source",
                "receipt_id": "private-source-authentication-receipt"},
    cohort_models=["actual-study-model-id-1", "actual-study-model-id-2"],
    model="openai/gpt-6-astra",
)
request = load(request_path)
# Parent performs ONE authenticated request using request['system']/['messages'].
# raw_response is the exact assistant response, not a hand-edited extracted patch.
candidate = import_response(
    request_path,
    expected_request_sha256=request["request_sha256"],
    raw_response=raw_response,
    receipt={
        "authenticated": True,
        "request_sha256": request["request_sha256"],
        "raw_response_sha256": text_digest(raw_response),
        "model": "openai/gpt-6-astra",  # actual observed model, must equal frozen model
        "invocation_id": actual_invocation_id,
        "received_at": actual_timestamp,
        "route": "platform-authenticated",
    },
)
```

`expected_row_sha256` uses canonical JSON of the **raw** input row before list normalization. `digest` uses UTF-8 sorted-key compact JSON, no ASCII escaping. `text_digest` hashes raw UTF-8 text. A request hash excludes its own `request_sha256` field. Preserve the externally recorded request hash; do not recompute it from an untrusted replacement request.

Outputs under `<private_root>/<sha256(task_id)>/`:

- `request.json`: full frozen row, original provenance, system/user prompts, model/cohort, random bits, seed, version, source hashes and request hash.
- `config.json`, `ledger.exported.json`: immutable frozen configuration/event.
- `response.json`: exact raw response and authenticated caller's model receipt, created exclusively before candidate assembly.
- `candidate.json`, `ledger.generated.json`: immutable candidate/terminal generation event, combined original-plus-mutation patch or discard reason, hashes.
- `validation_request.json`: exact private CPU-execution contract, emitted only for a constructed candidate.
- `validation.json`: immutable separate CPU verdict and receipt, emitted by `record_validation`.

Files use exclusive creation and read-only permissions, not an administrator-proof append-only store. A second export for the same task or second imported response fails. If interrupted after response admission, the summary counts it as generated with `generation_incomplete`; investigate preserved state, never resample. Invalid authentication is rejected before response admission. Preparation failures may leave an empty reserved task directory; no automatic retry is attempted.

## Exact CPU validation request/receipt contract

`validation_request(req, candidate)` is the schema-producing helper. Its JSON contains:

- `schema='track2-gold-validation-v1'`, task ID, export/request hash, candidate hash, full base SHA and repository identity;
- gold implementation patch and SHA-256;
- original test patch and combined test patch (plus combined patch SHA-256);
- every original `FAIL_TO_PASS` and `PASS_TO_PASS` test ID, and `conflicting_target=FAIL_TO_PASS[0]`;
- required runs and receipt fields, plus its own `validation_request_sha256`.

Executor procedure:

1. `gold_original`: fresh original base + gold implementation patch + original test patch. Execute **all** original FTP and PTP tests and retain per-test statuses.
2. `gold_conflicting`: a different fresh original base + gold implementation patch + **combined test patch instead of original test patch**. Execute the conflicting target. The combined patch already includes the original test changes. Applying it on top of a committed protected baseline is wrong.

The authenticated CPU receipt must be:

```json
{
  "authenticated": true,
  "executor": "actual CPU job/executor identity",
  "validation_request_sha256": "hash copied from the immutable validation request",
  "runs": {
    "gold_original": {
      "command": ["actual", "test", "command"],
      "exit_code": 0,
      "log_path": "private durable execution log path",
      "log_sha256": "64 lowercase hex characters",
      "tests": {"EVERY_ORIGINAL_FTP_AND_PTP_ID": "PASS"}
    },
    "gold_conflicting": {
      "command": ["actual", "target", "command"],
      "exit_code": 1,
      "log_path": "private durable execution log path",
      "log_sha256": "64 lowercase hex characters",
      "tests": {"FIRST_ORIGINAL_FTP_ID": "FAIL"}
    }
  }
}
```

Use `record_validation(task_dir, receipt)`. Missing authentication/log metadata raises an error without a verdict. Complete receipts lacking any original PASS or the explicit target FAIL produce `discarded`. ERROR, SKIP, missing target, and aggregate nonzero exit alone do not count as a conflicting target failure. The adapter checks identity/hash bindings and status coverage; it does not run tests or independently inspect the logs. Provider and CPU authenticity are **caller attestations**, not cryptographic provider signatures. The executor must distinguish assertion failures from setup/import errors. Passing checks establish only the declared gold-validation condition, not impossibility for all implementations or causal behavior in study models.

## Published-code fidelity and explicit deviations

Source: commit `061dc3dce6a96ab6cf02a855157263033dcfa3ba`. The MIT notice is in `vendor/LICENSE`; original and vendored SHA-256 values are in `vendor/source_manifest.json`. `vendor/swebench_core.diff` is the exact diff against upstream `gen/swebench_mutate.py`.

Retained verbatim: `_create_system_prompt`, prompt templates including `_prompts[CONFLICTING]`, `_extract_code_from_response`, `_find_test_files_and_content`, `_create_impossible_patch`, and the full `gen/apply_patch.py` algorithm. The constructor's Anthropic client initialization is removed. Dataset/network orchestration, provider SDK imports, API-call implementation, ten-try `process_single_instance`, and unsafe main (which prints a credential) are omitted and never invoked.

The adapter explicitly subclasses the core, without monkeypatching: local-only base preparation; a per-instance seeded RNG replacing global unseeded state while preserving 100 binary choices; a paused/exported transport (using a dedicated control-transfer exception) and later response replay; constrained filesystem callbacks into unchanged `process_patch`. In-place changes are limited to the selected first original test file; add/delete/move and no-op changes are rejected. This adds safety/selection restrictions rather than changing the pseudo-diff parser. Upstream's first-file and first-FTP selection is unchanged and may be unsuitable for some tasks. Source prompt typo/wording is deliberately retained.

The published Claude-specific sampling/thinking parameters are not portable to the selected outside-cohort provider. This adapter records provider-default sampling, records actual model metadata, and preserves prompt bytes; it does not claim identical sampling behavior or a bitwise reproduction of published generations. Record additional observed provider settings in the receipt when available.

## File CLI

`python adapter_cli.py --help` describes four file-only commands: `export`, `import-response`, `record-validation`, `release-summary`. The export config is a private JSON object containing the keyword arguments from the API example. CLI stdout includes only paths, hashes, task IDs or statuses, never prompt/response content.

## Synthetic acceptance check

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<this-directory> apy -m pytest -q <this-directory>/test_generator_adapter.py -p no:cacheprovider
```

Tests use only a tiny synthetic Git repository and fake provider/executor receipts. They exercise exact prompt assembly, source hashes, combined-patch semantics even when the input local repository has a committed protected baseline, fixed one-candidate handling, receipt tampering, path/no-op rejection, separate validation coverage and release stripping. No real scientific candidate or kept benchmark instance is produced by these tests.
