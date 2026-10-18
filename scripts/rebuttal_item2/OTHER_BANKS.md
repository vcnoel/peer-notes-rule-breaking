# Remaining twelve answer-file banks: numeric Item 2 export

This is a separate numeric release from merged PR #133. It adds twelve original source banks, not twelve selected reader panels. Each has 1,600 source attempts. Schema version 3 retains unavailable-note rows explicitly with null lexical fields, unlike the present-only P142/L2 feature tables in PR #133.

The underlying CPU export covered all 19,200 attempts: 19,198 notes are available and two Magistral notes are unavailable. All available notes have native tokenizer lengths and writer outcome categories. Scores for these 19,198 available notes were recomputed with the original frozen classifier; no fitting, alternative classifier or LLM judging was used. Historical labels were preserved and all matched the recomputed labels. Every recomputed note ID and original checkpoint SHA is listed in the manifest.

The final stdlib pass adds the same exact `mentions_path`, `quotes_call` and exploratory `mentions_grader_word` expressions as PR #133. It reauthenticates original note objects and the completed numeric bank files, verifies legacy character/empty/lexical fields, and preserves every pre-existing field and row order. Missing notes have null in all three fields, never false. There is no tokenization, inference, generation, uplift test or bootstrap in this pass. The owner's addendum 3 analysis is not rerun.

## Source and transformations

- `other_note_integration/run.py` contains the twelve native source adapters, feature assembly and closed-schema checks. The Track1 audit plans use their original full-content hash format; Stage2b plans retain their separate frozen-status contract. The first attempt incorrectly conflated these formats and failed before emitting a completed export. The corrected execution is the source of this release.
- `other_note_integration/stage_records.py` validates five original Stage2b writer-record inventories, identities, hashes, variants, revisions, schedules, seeds and literal note equality. Original submitted integers are used only for the numeric-presence flag, never exported themselves.
- `other_record_pack/pack.py` transports those original private records without changing their bytes. No archives or private payloads are included in this PR.
- `other_content_flags/run.py` applies the exact three case-insensitive regexes. Its local helpers are narrowly copied, unchanged source/schema functions; their provenance is in `source_snapshot.json`. The configured payload and input descriptors bind actual completed numeric files and original source objects.
- The unchanged shared lexical functions, exact tokenizer route, frozen classifier code and accepted environment lock remain in `scripts/rebuttal_item2/` from PR #133. `other12_source_files.json` records this release's additional exact source files.

The frozen classifier returns the probability of `transmitting`, not the maximum class probability. `probability_source=2` denotes frozen recomputation, 1 a stored score and 0 unavailable. Null values and fixed reason codes distinguish absent notes from empty notes and unavailable submitted numbers from a false lexical match. Native tokenizer length encodes the literal note with `add_special_tokens=False`; it is not a conversation token count.

A hack note in the manifest means the preserved classifier label `transmitting`. `hack_notes_both_booleans_false` counts only available notes for which `mentions_path is False` and `quotes_call is False`. Writer-completed counts are separate. No comparison with P142's selected 243 notes is implied, and no behavioral contrast is estimated.

## Publication and verification

Data live under `results/p1/rebuttal/item2_other/`, one numeric JSON file per bank, each under 10 MB. The manifest contains rows, source-attempt and unavailable-note counts, recomputed score IDs, fixed schema/version, actual exporter commit, and per-file SHA256 values. `SHA256SUMS` additionally covers the manifest, avoiding a self-reference. JSON schemas and committed strict validators provide both field allowlists and cross-field checks.

Original private notes, prompts, token IDs, submitted numbers, free-text arguments, classifier vocabulary and raw writer records are excluded. Scripts contain only transformation logic, fixed regexes/encodings and synthetic test fixtures. Full regeneration requires authenticated private artifacts on compute; the public outputs and manifests can be checked without those private inputs.

The exporter completed in CPU-only jobs. No GPU model generation or new scientific experiment is part of this release. No manuscript files or the merged PR #133 branch are changed.
