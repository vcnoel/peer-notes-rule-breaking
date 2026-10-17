# Rebuttal export item 5: existing numeric interpretability outputs

Existing values only; no inference, fitting, new scoring or aggregation.

- Four full head-attribution matrices: Devstral-2 (88 x 96), Devstral-Small-2 (40 x 32), Qwen3-30B and Qwen3-Coder-30B (48 x 32 each). These are saved c-into-a selection attributions.
- Four battery readouts: 80 held-out tasks per model and all 62 released score fields, totaling 19,840 numeric slots.
- P1-45 clause attention: 5,120 selected-head records for Devstral-2 and Qwen3-Coder-30B, 80 tasks, two conditions, 16 heads. Raw and per-token normalized values are retained.

## Coverage

This is the available, source-bound portion of item 5, not certification that every private tensor has been located. Public sources contain selected-head clause attention, not all-head arrays. Means cannot reconstruct missing head values. Private or later P1-45 outputs remain to be located. No gpt-oss-120b battery was present in the inspected released model directory. Item 6 API metadata is not included.

## Reproduction

From the repository root:

```sh
python results/p1/export/item5/export_numeric.py --source-repo . --out /fresh/item5
PYTHONPATH=results/p1/export/item5 python -m unittest discover -s results/p1/export/item5 -p 'test_*.py'
```

`sources.json` pins the source commit, exact repository paths, sizes and SHA-256 values. Inputs already live elsewhere in this repository and are not duplicated. If an input changes, restore its pinned commit before running. `export_numeric.py` contains every projection, identifier regex, encoding and structural public-output whitelist. Only finite numbers, model/task identifiers and fixed condition/score codes pass. No note text, prompts, token IDs, rollouts, tool arguments or credentials are exported. `verification.json` records output hashes and coverage.

Verification: ten source hashes, expected dimensions, task/score coverage and the closed-schema public scan passed; six tests passed. No manuscript edits or merges.

## Usage and balance

This was a bounded local CPU transformation of small already-public JSON under the combined 6-RU CPU-export authorization. No GPU or API calls. The attempted platform CPU submission failed during worktree delivery before provider enqueue; no provider job was created. Exact billed CPU usage is unavailable.

Last confirmed wallet: 225 RU at 2026-10-16T19:34:07Z. Current billed balance is unavailable. Updated command forecasts and reservations leave approximately 0.9729 RU unallocated after the 10-RU margin, P1-52B's full 20-RU cap, P1-52C's 60-RU reserve and the 6-RU export reserve. This excludes unprojected Next-888 and Devstral-2-415 recoveries and is not a wallet reading.
