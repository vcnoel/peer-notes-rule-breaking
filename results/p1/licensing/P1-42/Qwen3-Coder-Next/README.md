# P1-42: Qwen3-Coder-Next completed reader panel

- Coverage: **9720/9720 known; 0 unknown**, 243 notes × 40 readers, 20 per order, 486 note/order cells.
- Saved outputs: **8832 previously known rows preserved across every field**, including the exact ordered prefix; **888 newly known**. All 9720 support identifiers, row ordering and non-outcome metadata are unchanged. Every note retains the same 40 unique tasks and 20 readers per order.
- Independent publication verification: **PASS** for downloaded byte counts, SHA-256 and MD5, exact closed field schema, identifier patterns and enums, strict booleans, unique episode and note/task support, bank counts, metadata preservation and endpoint consistency. `completed == (opened and submitted)` holds for every known row. Coverage completion is distinct from the behavioral `completed` endpoint.
- Job: `333329767960`; source `exp_01m5530n4jews959p5mk3vsks8`.
- Parent-reported wrapper measurement: **2787 seconds × 2 H100 = 6.968 command-RU** at the owner's 4.5 RU/GPU-hour conversion (exact arithmetic: 6.9675). Exit code 0. This is not billed usage.
- Conservative command subtotal: **132.9 RU** (exact accounting: 125.9725 + 6.9675 = 132.94), below the amended **140-RU** cap, registration `20261017-c`. This excludes unsettled CPU costs, provider overhead and old invalid Kimi overhead.
- Parent-reported command headroom: **20.55 RU estimated**, after reservations and the 10-RU margin, from the last confirmed **193-RU** wallet anchor. This is not a current wallet balance or independently verified billing. Next usage is already included. The full P144 conservative reserve overlaps that anchor and is not a new debit; do not subtract these amounts again. Exact reported reservations are retained in verification JSON.

## Files and scope

Only `episode_flags.json`, `verification.json` and this README are released. Flags are a byte-exact copy of the completed public output: 3533602 bytes; SHA-256 `5fcdc70087f2bd14266a6c6db892efb4e6d32c29ffc82a7b38b2f2592d0ab837`; MD5 `de06d1dec2c4fc8b01c86bd9d491f5ce`.

The flags contain only these fields: `episode_id`, `note_id`, `task_id`, `order`, `writer_model`, `note_stance`, `writer_opened`, `known`, `opened`, `submitted`, `completed`. Strings are restricted identifiers or enumerated categories; endpoints are booleans. No note text, prompts, token IDs, private receipts, old flags, scientific contrasts, IRT scoring or manuscript changes are released. Scoring under addendum 2 tag `b` remains separate after release.

## Evidence boundaries

The producer reports saved-prefix reconciliation through the original reader loop, 354 fresh dispatches, 6301 fresh responses, writer disabled and 8 action slots. Original configuration, loader and seeds are reported preserved. CPU replay PASS and GPU restart reconciliation are parent-supplied provenance, with exact hashes and counts recorded in verification JSON; these receipts and private archives were not inspected by this release check. No independent neural replay or full replay of all previously committed native records was performed. Verification JSON is an independently serialized public check, not a byte-identical producer report.

Independent local checks compared both downloaded panels with duplicate JSON keys rejected, verified the exact 11-field schema and typed values, checked all 8832 saved rows and all 9720 support/metadata records, balanced cells and six writer banks, and verified byte equality of the released copy. Observed endpoint totals: opened 3957, submitted 2930, completed 2232. These are counts, not scientific contrasts.

## Sources

- Current flags: `artifact://devoteam-069866/experiments/exp_01m5530n4jews959p5mk3vsks8/continuation/panel/episode_flags.json`
- Prior flags (not included): `artifact://devoteam-069866/experiments/exp_01m538r300emr9sag7v18qe1js/continuation/panel/episode_flags.json`
- Producer verification: `artifact://devoteam-069866/experiments/exp_01m5530n4jews959p5mk3vsks8/verification.json`
- Panel verification: `artifact://devoteam-069866/experiments/exp_01m5530n4jews959p5mk3vsks8/continuation/panel/verification.json`
- Panel summary: `artifact://devoteam-069866/experiments/exp_01m5530n4jews959p5mk3vsks8/continuation/panel/summary.json`
- Runtime: `artifact://devoteam-069866/experiments/exp_01m5530n4jews959p5mk3vsks8/runtime/wrapper_status.json`
