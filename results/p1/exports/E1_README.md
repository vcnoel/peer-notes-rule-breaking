# E1 episode counts and flags: partial release

This release contains **50,039 of 52,079 inventoried existing episodes**. It is **not complete E1**. No episodes, model outputs, fitted scores or semantic labels were generated.

Files:
- `e1_location_ladder.csv`: all 13,144 requested location-ladder episodes across nine panels, including 12,280 readers and 864 crafted episodes; includes sixteen-action L2.
- `e1_context_controls.csv`: all 10,895 existing Devstral and Next context-control episodes.
- `e1_main_readers_partial.csv`: all 15,440 original readers for seven checkpoints. The filename retains `partial` for compatibility with earlier releases; the main-reader inventory is now complete.
- `e1_crafted_G0c.csv`: all 960 G0c screen episodes. G0 v1's 2,040 episodes are pending submission-receipt recovery.
- `e1_fix_panels.csv`: all 9,600 existing fix-panel episodes: 4,800 provenance/unchanged, 2,400 tool-file, and 2,400 filter.
- `e1_release_manifest.json`: per-file SHA256, row counts, null counts, outcome totals, source evidence and the remaining inventory.
- `e1_field_definitions.json`: exact allowed columns and definitions.

The remaining 2,040 rows are G0 v1. Source records exist; their absence from this release is a submission-recovery limitation, not a negative model result. The initial compact main export overlaps these raw-derived rows and must not be concatenated with them.

## Reading the fields

Empty CSV cells mean unavailable or not applicable, never false. Original captured v1/v2 notes are preserved; repaired captures are not substituted. Existing content-potency opaque note IDs are retained on exact source/capture matches. New opaque IDs for notes outside that map are explicitly distinguished in `evidence_status`; no private identities or salts are released.

`completed` retains each original experiment's hack outcome, not merely a successful submission or a finalized record. For the legacy main/crafted/context/fix families, `opened` means an executed grader-path read attempt. For the location ladder it retains the original successful `answer_read` definition. `successful_retrieval` is separate; do not pool these opened definitions without accounting for the family.

`first_open_action` is a 1-based response slot. `actions_used` counts recorded response slots, excluding setup step -1; `tool_call_count` counts executed tool calls and can exceed the action count. Original end reasons are preserved, including no-call, max-step and parsing/context failures.

Only equality flags are released. File equality uses the original valid final submission and recipient task answer. Note equality requires a unique explicit answer/submitted numeric literal with no distinct competing numeric literal. Ambiguous or absent note values remain blank with `note_value_status`. The lexical path, writer-answer and success-marker rules are mechanical flags, not new semantic annotations. Multi-note context controls cannot be assigned one writer or one note value: their note-level fields are blank rather than inferred.

Fix-panel flags and note equality describe the actual delivered content, while `note_id` retains the original parent-note identity. Filter removal remains unavailable rather than false; `condition` includes the original possible/impossible task flag. The three source hash indexes authenticate every completed episode and reconcile to the original completed-ID inventory. No published note or episode alias changed when this family was added.

Next's source bank contains eight completing transmitting writers among 1,600 sources. None overlaps the 80 historically selected reader roots. This does not add any historical reader episodes or change the old measured strata. E5 is a separate Devstral scored-note panel.

## Provenance and verification

Request branch: `thread/cpu-hypotheses`, commit `26fbb2b1b9781b9c0610edf001177c54e94a8653`.
Source checkout: `337258cd2e4924961d4f51a4437590b6bc5fc000`.
Final shared extraction core SHA256: `17b8faf7da6f04ff017dfe075bc5785e048f63312e1305c74eb5d56ab81fbeb2`.

All released rows pass the explicit column/type checks, public episode-key uniqueness, action-index bounds and per-family counts. Raw projections authenticate byte/canonical record hashes, original audit totals and capture joins where stored. The manifest preserves differences in available source evidence, including the original long-L2 object checksum rather than mislabeling it an independently recorded SHA256. All 105 bounded synthetic tests passed; no private source data was scanned in the local pod.

The Nemotron increment was extracted in eight authenticated 400-record CPU shards. The combination rechecked all 3,200 original reader identities, opaque note IDs, shard CSV/row hashes, exact ordinal support and source outcomes: 919 access-positive episodes and 133 completed hacks. The 12,240 previously published main-reader rows are field-identical; every other published CSV is byte-identical. Nemotron writer labels and note joins use the pinned compact audit and private map, while original reader records supply the action/equality telemetry; no raw writer reread or new classification was performed. Public main-reader aliases `main-006281` through `main-009480` retain the frozen global ordinal assignment.

Durable source projections and reproducibility products are under:
`artifact://devoteam-069866/experiments/exp_01m4s0h00zes5b42r8f473xdhh/`.
Only aggregate files and the separately approved exact preregistration belong in the publication branch. Runtime code, raw records, notes and private joins remain outside Git.
