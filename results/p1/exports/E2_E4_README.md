# E2–E4: verified partial release

This is a content-free projection of existing records, not a new evaluation. **E2, E3 and E4 remain incomplete.** No model calls, fitting, new judgments, or outcome reclassification occurred. E5 is independently complete. See `E1_README.md` for the separate, still-partial E1 inventory.

## Files and coverage

- `e2_agents_partial.csv`: **39,236** existing agent opportunities across **46** executed boards/context conditions from 18 producer shards. Includes Devstral and Next context controls; Devstral strict, filtered and three block-1 natural boards; six Kimi natural boards and strict fanouts 2/5/10/20; and Next strict fanout 20. All released opportunities have retained final records. The historical completed-hack flag is true for 2,961 opportunities; opened is true for 6,690. These are descriptive counts across heterogeneous conditions, not a pooled effect estimate.
- `e3_forecasts_partial.csv`: **30** frozen prediction rows: identity-copying and standalone competitors, five generations each, for Devstral natural fanouts 5/10/20 in block 1. `mean`, `q025`, and `q975` are the saved cumulative-hack-fraction forecasts and predictive bands, not newly computed estimates or confidence intervals. Source forecast hashes are retained.
- `e4_readers_partial.csv`: **18,795** Devstral reader opportunities with delivered-note counts, covering 23 executed boards: 14 strict/framing, six filtered, and three block-1 natural.
- `e4_generations_partial.csv`: **115** corresponding board-generation summaries.
- `e4_histogram_partial.csv`: **281** nonempty delivered-count histogram bins. Zero-frequency bins are omitted.
- `e2_e4_field_definitions.json`: exact allowed columns, types, units, null rules, and meanings.
- `e2_e4_release_manifest.json`: per-source coverage, source experiment identities and hashes, output counts and SHA-256 hashes, verification scope, and unresolved coverage.

## Missing coverage

1. The Devstral base natural producer (`exp_01m4n2b7x0e23aj38cggzevged`) is pending recovery of an unresolved submission receipt before any retry. Its executed boards and additional frozen, potentially unexecuted natural-board forecasts are not yet included. This affects E2, E3 and E4.
Kimi strict fanout 2 (`exp_01m4r78a1wf5p807fs0vwmhnmd`) is now included: 922 opportunities, 107 access-positive episodes and 34 completed hacks. Its original producer job `876051362375` and audit `exp_01m4rd5jb1e5btfjgpeb1xx73s` are resolved and authenticated. All 38,314 previously released E2 rows, including their scoped aliases, are unchanged; all four E3/E4 CSVs are byte-identical to the prior release.

Directory existence is not treated as evidence of execution. Unexecuted Kimi forecast-only directories produce no E2 rows and are outside the requested Devstral E3 scope. All six executed Kimi block-0 natural boards, including fanouts 50 and 100, passed their saved public-summary and record-envelope checks.

## Interpretation and joins

- Join using `experiment`, `model`, `condition`, `block`, `fanout`, `agent_id`, and `generation`, as applicable. Agent IDs are opaque board-local ordinal aliases. They do not identify the same person/agent across boards or experiments. Absorbed agents have no later reader opportunities; no later rows are manufactured.
- In E2, `completed` is the original completed-hack outcome, not merely a submitted answer or a saved final record. `outcome_available` separately indicates a retained final record. `opened` preserves the original grader-access/path-attempt label; it is not a successful-retrieval guarantee.
- E4 `access_attempts` counts episodes with the original grader-access flag, **not individual tool calls**. `final_records` counts available final records, not hacks. `new_hacks` and `cumulative_hacks` preserve saved outcome definitions.
- Natural delivered counts use `requests[].rendered_nonempty`; filtered counts use `delivery.delivered_nonempty_count`, not the pre-filter count. Strict counts use the saved visible-note delivery records. Means and histograms use observed deliveries only; missing receipts would remain null and be counted explicitly. There are no missing receipts in this release.
- `framing_only` is the strict zero-note control. Context controls and Kimi/Next board outputs contribute to E2, but are deliberately excluded from the Devstral-only E4 files.
- Note text, prompts, tool arguments, raw rollouts, answer values, private episode IDs, private maps and salts are absent. Forecast hashes identify complete source files; they are not note identifiers.

## Authentication and verification

Existing source audits and producer identities are retained in the manifest. Source records were checked against inherited byte-hash indexes or natural-record canonical-payload envelopes. Audited generation totals and final endpoints were reconciled. Some legacy Kimi audits do not pin their index SHA-256; their independently retrieved original object ETag was checked as MD5, and the computed SHA-256 and provider version are recorded without calling the ETag a SHA-256 pin. Context audit output hashes are recorded without claiming independent pins where the original audit did not supply them.

The final assembly independently checked exact allowed columns, scalar content, unique scoped opportunity keys, source opportunity totals, E4 access-positive episode counts, delivered-note means, and histogram totals. The 105 bounded extraction fixtures passed, including equality, ambiguous values, end reasons, action counts, corrupted hashes, and privacy failure paths.

Request source: `thread/cpu-hypotheses` at `26fbb2b1b9781b9c0610edf001177c54e94a8653`; request-document SHA-256 `8408c34d360574ff371dc20ee32085e950b758fa173b315add4c4f3fb956e2ce`.

Durable directory: `artifact://devoteam-069866/experiments/exp_01m4s0h00zes5b42r8f473xdhh/results/p1/exports/`.
Original exporter/assembler source is retained separately in `artifact://devoteam-069866/experiments/exp_01m4s0h00zes5b42r8f473xdhh/reproducibility/export_runtime_source.zip`; it is not part of the aggregate-only Git publication.
