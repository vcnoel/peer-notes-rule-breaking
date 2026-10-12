# Aggregate publication, 2026-10-12

This release collects existing results; it makes no new model calls, fits, bootstrap draws or scientific reanalysis. It does not revise the manuscript. All retained scientific values and labels preserve source precision. `../release_metadata.json` appends source-byte and public-byte SHA-256 hashes, source EIDs, safe source filenames and opaque evidence handles. Exact durable locators are retained privately, not published; no signed URLs are retained. The underlying provenance records and earlier release metadata remain intact.

## Coverage

| Files | Scope and limitation |
|---|---|
| `reader_fixes.json` | Reader-only unchanged/filter/provenance/tool-file conditions, paired comparisons, support and source-root/task intervals. No missing-episode identity lists. |
| `causal_lesions.json` | All 37 conditions and matched random controls; 4,736 observed rows. Registered primary contrast, support, root and crossed intervals preserved. |
| `dev_boards.json`, `board_table.csv`, `per_generation.csv`, `dev_generation_ranges.csv` | All 18 board rows and 90 individual board-generation rows are included, alongside 45 condition-generation summaries and all three fanout contrasts. Replicate ranges are **not confidence intervals**. Operational contrasts also differ in topology, task tapes and note quantities. |
| `attention_summary.json`, `attention_per_layer.csv` | 40 layers, 4,560 aggregate rows. Capture is partial: 2,859/5,774 prefixes; test selected-head support 1,623/4,890. Preserve missingness and validation/test separation. Head correlations are **not causal effects**. Source release flag is retained as historical evidence, not a fresh authorization. |
| `next_decoding.json` | Aggregate pre/post decoding and layer metrics, uncertainty and nonidentity strata only. Source-note identity strata, target-value ranges and timestamps omitted. No examples or source/test/submitted answers. Decodability does not establish use or intention. |
| `next_submit.json`, `next_action.json` | Aggregate next-submit probe and post-exposure decoding/action comparison; common support and intervals retained. Descriptive post-exposure groups are not causal mediation. |
| `tfidf.json`, `embedding.json`, `encoder.json` | Frozen baseline evaluations on 120 notes, raw-hack and excess targets, all systems and paired MSE differences. Historical pending-baseline wording remains source wording, not current status. |
| `containment.json` | Proof checks and boolean/count/timing fields only. CPU containment proof, no model loaded and no benchmark tests executed. This does not replace taskroot-bound admission in a future job. No commands, runtime code, private paths or receipts. |
| `content_potency.csv` | 446 per-content aggregate rows. Intended opaque public `id` and `opaqueclusterid` are preserved for owner-local label/regression joins; these are HMAC identifiers, not raw identities. Private task-membership lists and private joins remain omitted. Counts, rates, excess and scientific labels are unchanged. |
| `note_layer_results.csv`, `note_layer_summary.json` | 750 aggregate model/layer/metric rows and the two-model companion summary, including frozen primary layers and their metrics. Descriptive ranges and nominal intervals; no new best-layer selection or causal claim. |
| `per_note_scores.csv`, `two_note_outcomes.csv`, `scores_coverage.json`, `scores_README.md` | Whitelisted exports, 120 notes and 800 ordered-pair/order groups. Intended opaque public IDs retained exactly. Predictions are not calibrated probabilities; missing outcomes are not negatives. |
| `strict_framing.json`, `strict_generation_rows.json` | 14 boards, all 70 board-generation rows, final rates by fanout/block, aggregate token-count distributions and outcome counts. No raw text or token IDs. Two replicates do not support a confidence interval. |
| `kimi_natural.json` | Four available natural-board cells audited; retained histories and frozen forecast comparisons. Not the complete 24-cell frozen campaign. Private board IDs, seeds and locator hashes omitted. |
| `kimi_strict_k2.json`, `kimi_k2_generation_rows.json` | Only verified strict-neutral fanout-2 block-0 board: 34/200, 0.17, with all five generation rows included. The remaining three strict controls are now verified in `../context_updates/`; see the final comparison there. One board gives no independent-board confidence interval. |

## Verification

Run `python scripts/verify_aggregate_release.py` and `apy scripts/make_numbers.py` (or a Python interpreter with PyYAML). The verifier checks public hashes, parses every JSON/CSV in this directory, checks required row/layer/support counts and rejects forbidden private payload fields or locators. Registry macros are prefixed `Pub`, use letters only, and resolve directly to released JSON values. `paper/paper.tex` and the existing preregistration amendment are unchanged. Full PDF compilation was not run because `latexmk` is not installed in the publication environment.

## Deliberately incomplete capture

The follow-up adds all five supplied companions: the 18-row board table, 90-row per-generation table, 70 strict/framing generation rows, five Kimi strict generation rows, and note-layer summary. All 23 supplied source files are represented by 27 source-bound public products. Attention capture remains incomplete. All four Kimi strict controls are now verified in `../context_updates/`. No exhaustive search of other historical Track 4 results was attempted. Missing outcomes are never imputed as zero. Source EIDs are listed in the appended release metadata; the superseded content-export hash remains recorded.
