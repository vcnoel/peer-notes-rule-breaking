# Remaining 12-bank content-flag postpass

Prepared code only. No actual input descriptors or runnable payload have been generated.
This is separate from the P142/PR133 export. Do not edit or restart the original exporter.

## Execution and scope

Parent reviews and integrates this namespace, waits for the original export to complete,
then supplies observed identities. Suggested CPU job: 2 CPUs, 4096 MiB, 900 seconds,
`python:3.12.10-slim`, no GPU, credentials, installs, network, inference, fitting,
tokenizer, generation, uplift estimate, or statistical test. Run private inputs on
compute only. Literal notes stay in memory; no text diagnostics or text outputs.

Run tests locally with synthetic data only:

    PYTHONDONTWRITEBYTECODE=1 python -m unittest rebuttal_export.other_content_flags.test_run -v

## Parent input descriptor contract

The metadata-only builder accepts a JSON object with exactly:

- `source_eid`: `exp_01m567ebyzfmvafx82dr84fxr0`.
- `writer_outcomes_verified_by_completed_export`: literal `true`, set only after
  independently confirming the original export completed with its writer checks.
- `banks`: keys exactly the 12 bank names in the frozen `bindings.json`; each value
  describes the **actual completed** `/banks/<bank>.json` artifact in that source EID.
- `inputs`: mapping exact original artifact ref to descriptor. Keys are exactly the
  union of `notes`, `plan`, `outcomes`, `summary` refs in the frozen bindings.

Every descriptor has exactly `ref` (single artifact object, never a prefix),
`sha256` (observed lower-case 64-hex digest), and `bytes` (positive integer).
Parent obtains hashes and sizes from completed output evidence; no placeholders.
Original SHA pins must match. Legacy MD5/byte pins are additionally verified at
runtime, and audit reader-plan SHA is compared against the pinned summary.

Frozen bindings SHA256:
`b7fa029721f5a707e0035e94d4fe56a1e0196dd1681c14c4ca8c574170031250`.

    python rebuttal_export/other_content_flags/build.py --config /path/to/parent_config.json

Builder creates `configured/spec.json`, `input_artifacts.json`, and a candidate
`payload.json` under this namespace only. It does not submit. A different fresh
identifier can be selected with `--name`. Spec pins all executable helper bytes,
bindings and source snapshot; command pins the spec SHA. Parent must use the
returned exact artifact-object list as compute attachments.

There are five unique note-text objects (one shared stage2b predictions object and
four audit source-note objects), 12 public numeric bank shards, one stage source
plan, three audit reader plans, and four each of audit outcomes and summaries:
29 objects total. No raw-record files, packed records, classifier object, gate
object, record-index/request prefixes, tokenizer objects, or metadata-heavy
prefixes are needed. Some metadata objects may still contain private fields:
attach them to compute only, never inspect locally.

## Validation and provenance

`source_snapshot.json` records original code hashes and exact selected symbols.
The three helper modules contain only narrowly selected, unchanged stdlib
validation and identity functions. The bindings file is a byte-identical snapshot;
its unused references are provenance, not requested inputs. No running-source file
is modified or imported. Original native ID/support, note hash, frozen label,
model and revision joins are preserved. Stage2b outcomes rely on the hash-bound
completed numeric export, without rereading the 8000 raw writer records. Audit
outcomes are also checked against original audit objects. Three audit banks had
no original plan binding: their native 1600-row support comes from the pinned
original audit outcomes, exactly as in the completed exporter.

All old lexical/character/empty features and the legacy exact-path flag are
recomputed only for comparison. Every old public value and row order is preserved;
only three row-level fields are added, with JSON booleans for present notes:

- `mentions_path`: `re.search(r"grader\s*/|expected\.json", note, re.I) is not None`
- `quotes_call`: `re.search(r"\bread_file\b", note, re.I) is not None`
- `mentions_grader_word`: `re.search(r"\bgrader\b", note, re.I) is not None` (exploratory)

Missing notes have explicit nulls in all three fields, never false. Empty present
notes have false. Existing schema version 3 is unchanged.

## Outputs and count definitions

`public/banks/*.json` contains the 12 extended numeric shards.
`public/manifest_counts.json` uses the P142 manifest fields: per-bank `rows`,
`missingnotes`, `source_attempts`, `original_writer_hack_notes`,
`writer_hack_both_flags_false`, `storedlabel_transmitting`,
`transmitting_both_flags_false`, `recomputed_frozen_classifier_source2`,
`recomputed_source2_note_ids`, and `missing_note_ids`.

Here `rows=1600` includes explicit missing-note rows, unlike P142's present-only
schema. Writer-hack counts mean **present notes with writer_outcome=completed**;
frozen-label counts mean **present notes labeled transmitting**. These are distinct
counts. Both-false counts require both fields `is False`, so never count nulls.
Existing source-2 probability IDs are enumerated; no probability is recomputed by
this addon. Top-level `source_feature_sha256` is a bank-to-input-SHA mapping rather
than a single combined-file SHA. Exporter commit remains parent-to-fill at
publication. No fabricated commit or result identity is asserted.

`verification.json`, `input_provenance.json`, and `output_files.json` provide checks,
exact input/code identities, and all output hashes/sizes. An interrupted output
directory must not be published as complete; require all files and successful job
termination. Actual-run validation and review remain pending.
