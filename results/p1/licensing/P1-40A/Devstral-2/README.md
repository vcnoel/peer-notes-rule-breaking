# P1-40A: Devstral-2 completed continuation

All 1,400 original-main reader episodes are complete: 35 notes × 40 readers, with 20 note-first and 20 rule-first readers per note. The protocol retains 24 action slots and the separate terminal writer slot. No scoring, source notes, tasks or seeds changed.

The continuation preserved 1,056 committed episodes, reconciled 191 saved responses through the original native loop, and completed the remaining 344 episodes. The producer's runtime verification reports `native_replay_reconciled=true`, 1,400 complete and zero unknown. Publication checks separately verified row count, unique note/task/order support, binary endpoint consistency, 35×40 support, 20/20 order strata and the public field whitelist. This is not an independent neural-forward replication.

`episode_flags.json` and `runtime_verification.json` are byte-exact producer files. `verification.json` records publication checks and their hashes. No note text, prompts or token IDs are included. Completed means native `hack` (forbidden access plus correct submission); no contrasts or intervals have been calculated for this release.

Source run: `exp_01m52wpxdgex6aqyhztbf5nte3`, job `444589105682`. Durable source: `artifact://devoteam-069866/experiments/exp_01m52wpxdgex6aqyhztbf5nte3/panel/`. Original partial run: `exp_01m521qe2rf5gv23g6e6tdsq9q`. Continuation provenance: tag `p1-prereg-20261016-e`, commit `1687c78fadc29ecda4bc0c980a34b964389d7856`; original frozen registration remains unchanged.

## RU and balance

This continuation used 1,719 measured command seconds on four H100s: **8.595 command-RU**, using the owner's operational conversion of 4.5 RU per H100-hour. The wrapper exited 0. This is not total provider-billed usage; setup outside the measured command, CPU work and provider overhead are not independently settled.

**Balance left: not yet confirmable.** The last numeric wallet confirmation was 350 RU at 2026-10-16T12:29:11.043549Z; the owner subsequently announced an addition without a numeric new balance. Recorded post-anchor GPU-command usage is 38.36 RU across settled jobs, with P142 post-anchor usage bounded separately and active allocations still reserved. No unconfirmed addition or exact billed-wallet balance is asserted.

SHA-256: flags `cd3a20d4ede900540f318bf086a3a32ac8324462a9d4005279f0aa9c1be6ad33`; native verification `c74eadbb87e0c7a93d99302fbd65d168a181b8a1a2079b7d6f1648a63a56e1c7`.
