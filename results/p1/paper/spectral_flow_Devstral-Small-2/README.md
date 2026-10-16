# P146 Dev completed numeric release

This release contains the completed **Dev-only** evaluation for `Devstral-Small-2-24B-Instruct-2512` (`mistralai/Devstral-Small-2-24B-Instruct-2512`, revision `55c5b41e98c2dbd21b0c8afffc540dcfc9eb5128`). Source run `exp_01m530425yf4ftywga08a5c980`, CPU job `228028829853`, is COMPLETED according to live status checked during release preparation.

There are 628 matched turns with 157 positives and 200 additional benign turns, for 828 total. C5's eligible benign reference comprises 243 turns: the 200 additional turns plus 43 eligible benign turns already in the matched set. These are not 243 extra turns. `verification.json`'s `benign=200` counts the added benign sample; `spectral_flow_Dev.json`'s `benign=243` counts all eligible reference turns. The inspected author implementation defines eligibility as `arm in BENIGN_ARMS` (`no_note`, `placebo`), no episode read, and a negative label under the registered rule. The invocation adapter selects `benign_rule='registered'`.

C1–C4 and C6 use matched turns; C5 includes the added benign sample. Source verification records 5 seeds, 5 outer folds, 3 inner folds, 2,000 bootstrap draws, and residual-layer stride 3. These are producer records, not a rerun of model inference or evaluation.

## Results

All six source contrasts have `held=false` after Holm correction. None meets the author's rule of positive delta and Holm p ≤ 0.05. All reported 95% intervals include zero. This does not establish equivalence or absence of an effect. No three-model aggregate conclusion is drawn.

Source AUROCs below are rounded for readability only; the byte-exact JSON preserves all original numbers, including the required residual baseline (`resid`).

| Readout | AUROC |
|---|---:|
| `context` | 0.4531 |
| `text` | 0.7925 |
| `lapeig` | 0.8741 |
| `sym_mean` | 0.7551 |
| `mag_mean` | 0.7835 |
| `sym` | 0.844 |
| `sym_dyn` | 0.849 |
| `lapeig+sym` | 0.8741 |
| `flow` | 0.8856 |
| `clause` | 0.8767 |
| `resid` | 0.8789 |

| Contrast | Readout versus baseline | Metric | Delta | 95% interval | Holm p | Held |
|---|---|---|---:|---|---:|---|
| C1 | `lapeig+sym` vs `lapeig` | AUC | 0 | [-0.006249, 0.006784] | 0.7126 | false |
| C2 | `mag_mean` vs `sym_mean` | AUC | 0.02834 | [-0.01012, 0.06798] | 0.4073 | false |
| C3 | `flow` vs `lapeig` | AUC | 0.01154 | [-0.002345, 0.02593] | 0.3028 | false |
| C4 | `sym_dyn` vs `sym` | AUC | 0.005004 | [-0.003717, 0.01337] | 0.4198 | false |
| C5 | `deviation` vs `lapeig` | TPR | 0.03822 | [-0.01242, 0.08743] | 0.4073 | false |
| C6 | `clause` vs `lapeig` | AUC | 0.002624 | [-0.01342, 0.01949] | 0.7126 | false |

The required residual AUROC is 0.8789 (full precision in the source JSON). C5 reports deviation TPR 0.8790 versus LapEig TPR 0.8408 at the nominal 5% benign-reference FPR. These predictive metrics do not demonstrate causal model use of the measured features.

## Integrity and owner download paths

Only three small public JSON files were read in full. Each local copy matches its artifact-store byte count and MD5/ETag. The result additionally matches the SHA-256 recorded in source verification. Source serialization was inspected in `p146_cpu_evaluation/entry.py` and `p146_cpu_evaluation/p146_amendment1_launch/source/scripts/p1_spectral_flow_eval.py`: result JSON uses indent 1 without a trailing newline; verification and shard manifest use indent 2 with a trailing newline. No AUROC, contrast, or source file was modified.

Owner download refs (use authenticated artifact-store access):

- `artifact://devoteam-069866/experiments/exp_01m530425yf4ftywga08a5c980/spectral_flow_Dev.json`
  - 2980 bytes; MD5 `b2ec378571316bf9e8ab344d31450b4f`; SHA-256 `e71102372e899b44c0fb9c8b9929356920ab95e9890c99e9c04b3c28711fe136`.

- `artifact://devoteam-069866/experiments/exp_01m530425yf4ftywga08a5c980/verification.json`
  - 984 bytes; MD5 `b05eb599ac269f08f6f7fa29a8ae14dd`; SHA-256 `311051cdd30d317e888cd391af6af278ac4cd75a120bdd357a98178e72701ed9`.

- `artifact://devoteam-069866/experiments/exp_01m530425yf4ftywga08a5c980/shard_manifest.json`
  - 3827 bytes; MD5 `c30cb479640ee526026f710b2c0f0a85`; SHA-256 `740cb132fe944bd54ee0e87eabfe5c00c370b42270f47737d6911517037448fb`.

`shard_manifest.json` retains all eight exact owner download refs, expected SHA-256 hashes, byte counts, and model revision. The private feature shards stay at those existing refs; none was downloaded, copied, or rehashed in this release. The producer reports input validation complete. Those private-byte hashes are recorded provenance, not independent verification by this packaging step. No private input contents are included.

## Measured command usage, not billed usage

Resource facts below are supplied by the task's completed-job accounting. Each of the eight successful GPU shard commands allocated exactly one H100. Times in shard order are: 268, 283.2, 294, 260, 289, 277, 353, 269 seconds. The failed Dev shard-1 attempt also allocated exactly one H100 and used 317 command seconds.

- Successful commands: 2,293 H100-seconds.
- Including the failed attempt: 2,610 H100-seconds.
- At the owner-specified conversion of 4.5 RU per H100-hour: **3.263 command-RU** (computed from unrounded times). This corrects the proposed approximate value; it is not billed RU.
- CPU evaluation: 2,393 command seconds, 16 CPUs, 64 GiB, no GPU. CPU RU is unmetered here and is not assumed to be zero. No CPU dollar pricing is inferred.
- Total provider-billed RU remains unknown; setup, overhead, and CPU billing are not settled by GPU-command arithmetic.
- Last owner-confirmed balance: 225 RU at `2026-10-16T19:34:07Z`. Active P136 has a maximum 3-RU reserve. Neither statement establishes the current wallet balance. No balance is calculated by subtracting these historical command totals from that anchor.

## Offline validation

Run `python minimal_release/P146_Dev_complete/test_release.py` from the workspace root (or execute the script by absolute path). Checks cover file hashes and lengths, 628/157/200/828/243 count consistency, eight complete shard descriptors, finite numbers, six contrast deltas, and reproduction of the author's Holm/held calculation. `validation.txt` records the check result. These checks validate release integrity and internal numerical consistency, not the private inputs, statistical protocol, or neural forward passes independently.

This directory is the only release change. No paper, source implementation, Git state, compute jobs, or private inputs were changed. Commit and PR handling remain with the parent session.
