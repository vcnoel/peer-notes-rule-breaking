# P1-36: gpt-oss-120b completed continuation

All 3,200 registered episodes are complete: 40 notes × 40 readers × two delivery arms, with 20 readers per note/arm/order. The original eight action slots and reader-only protocol are unchanged. The continuation preserves all 3,136 previously committed public rows as an exact prefix and completes the remaining 64. Native replay reconciled 192 saved responses and validated 161 saved progress records before fresh generation.

The public producer files `episode_flags.json` and `runtime_verification.json` are copied byte-for-byte. Publication checks cover count, support uniqueness, 20/20 order balance, binary endpoints, completion consistency, preserved prefix and allowed public fields. `opened_notes` is the note-file opening indicator, not general directory access; it is zero by construction in the system-message arm. Labels are native tool outcomes, not an independent neural-forward replication. No contrasts or statistical supplement were calculated. No note text, prompts or token IDs are released.

Source: `exp_01m532qxwffearhwz882v9ak97`, job `468656430070`; original partial source `exp_01m5227tpqfqtt0fm0vp2bkwqt`. Durable numeric source: `artifact://devoteam-069866/experiments/exp_01m532qxwffearhwz882v9ak97/continuation/results/p1/licensing/P1-36/GPT120B/`. Original protocol/plan/seeds are preserved; continuation provenance is tag `p1-prereg-20261016-e`, commit `1687c78fadc29ecda4bc0c980a34b964389d7856`. SHA-256 and checks are in `verification.json`.

## RU and balance

This completed job used 618 command seconds on one H100: **0.7725 command-RU**, at the owner's operational conversion of 4.5 RU per H100-hour; wrapper exit 0. This excludes provider overhead and unpriced CPU preparation, and is not a billed-wallet measurement. The original partial job and first continuation attempt used 2,528 and 477 seconds respectively (3.160 and 0.5963 command-RU); these three GPU commands total **4.529 RU**.

**Balance left: not independently confirmable.** Last confirmed wallet: **225 RU** at 2026-10-16T19:34:07Z. This job straddled that anchor, so its post-anchor command usage is bounded by 0–0.7725 RU rather than charged twice. Reserving all 0.7725 RU, the two accepted P1-42 allocations (12 RU), the accepted P1-44 allocation (37.5 RU), and the 10-RU margin leaves **164.7 RU of command-budget headroom**, before unpriced CPU costs/provider overhead and later commitments. This is a budget bound, not an exact wallet balance.
