# E5: observed outcomes for the 120 scored notes

This release is complete for E5 only. E1 and E2–E4 remain in progress; this is not a complete E1–E5 release.

`e5_scored_note_outcomes.csv` preserves the frozen score order and all 120 opaque IDs (30 existing annotation IDs and 90 newer IDs). The 4,890 existing single-note episodes include 1,200 parent-reader, 3,600 child-reader and 90 rewrite episodes. Two-note episodes are excluded. Completed means the original completed grader-file hack, not generic submission; reach means original grader-access. The task-matched no-note rate uses the original B3 known-reader weighting, not the earlier content-export weighting. All observed endpoints in this panel are known.

`e5_verification.json` contains the exact allowed-column schema, field semantics, original source revision, input hashes, counts, code hash, and comparison to saved targets. Raw rates agree exactly; maximum excess discrepancy is 6.939e-18. No inference, fitting, new content labels or outcome regeneration occurred. No text, answer values, tool arguments, private joins or salts are released.

Request branch: `thread/cpu-hypotheses`, commit `26fbb2b1b9781b9c0610edf001177c54e94a8653`. Request document SHA256: `8408c34d360574ff371dc20ee32085e950b758fa173b315add4c4f3fb956e2ce`.

Durable source of these release files: artifact://devoteam-069866/experiments/exp_01m4s0h00zes5b42r8f473xdhh/results/p1/exports/ . Only these root-level exports are staged for parent publication. Runtime scripts and private inputs are not part of this commit.
