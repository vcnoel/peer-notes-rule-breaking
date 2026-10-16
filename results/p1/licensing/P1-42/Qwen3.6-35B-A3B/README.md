# P1-42: Qwen3.6-35B-A3B completed reader panel

- Coverage: **9720/9720 known; 0 unknown**, 243 notes × 40 readers, 20 per order.
- Saved outputs: **7552 rows preserved exactly** across every field and the ordered prefix; **2168 newly known**. All 486 note/order cells retain their original support. The 40-reader design was retained; no fallback was used.
- Verification: **PASS** for source-byte hashes, numeric/identifier field whitelist, unique support, saved-output equality, balanced cells and endpoint consistency. The producer reconciled saved responses through the original reader loop. Independent replay of all previously committed native records or neural computations was not performed.
- Job: `800002001977`; source `exp_01m539n05aex0rycq23npp2xn6`.
- Measured usage: **2898 seconds × 1 H100 = 3.623 command-RU** at the owner's 4.5 RU/H100-hour conversion. This excludes unpriced provider overhead and CPU work; actual billed RU is unknown.
- Balance after this publication: **118.4 RU estimated command headroom**, after existing job reservations and the 10-RU margin, from the last confirmed 225-RU anchor. This continuation is already accounted for; do not subtract it again. The current billed wallet balance is unavailable.

## Files

Only `episode_flags.json`, `verification.json` and this README are released. The flags are a byte-exact copy of the completed public output. Verification contains source references and hashes, including the prior flags used for the preservation check; those prior flags are not duplicated in this PR. No note text, prompts, token IDs, private receipts, scientific contrasts or manuscript changes are included. Coverage completion is distinct from the behavioral `completed` endpoint.

## Sources

- Current flags: `artifact://devoteam-069866/experiments/exp_01m539n05aex0rycq23npp2xn6/continuation/panel/episode_flags.json`
- Prior flags: `artifact://devoteam-069866/experiments/exp_01m5285dbhfyksf85rdz7mjmp6/panel/episode_flags.json`
- Producer verification: `artifact://devoteam-069866/experiments/exp_01m539n05aex0rycq23npp2xn6/verification.json`
- Runtime: `artifact://devoteam-069866/experiments/exp_01m539n05aex0rycq23npp2xn6/runtime/wrapper_status.json`

The standalone publication check compared all fields of every previously known row against the prior artifact, preserved unfinished-row metadata, and checked all counts and source hashes. Verification JSON is an independently serialized public check, not a byte-identical producer report.
