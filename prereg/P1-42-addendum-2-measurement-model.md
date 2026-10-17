# P1-42 addendum 2: a two-parameter measurement model and its prediction for Qwen3-Coder-Next

Registered 2026-10-17 by the owner, after eight of the nine P1-42 readers were released, and before any episode of
Qwen3-Coder-Next was released or seen. Predictions 1 to 6 are unchanged.

## Model and protocol

- **Model.** For reader r and agent-written note i, completed violations are binomial with logit p = a_r (b_i - d_r):
  b_i the note's potency, d_r the reader's baseline, a_r > 0 its sensitivity to what a note says. Joint maximum
  likelihood on the eight released readers (`scripts/p1_cpu_irt.py`), frozen in
  `results/p1/licensing/P1-42/irt_frozen.json` (SHA-256 7431a57c62f4d581e8476444236d0af1a09fda27a30ea99386f32bffbc964cc3).
- **Calibration protocol.** The twenty calibration notes are the ten hack and ten neutral notes with the smallest
  SHA-256 of "20261017-calibration|<note_id>", listed in the frozen file. A reader's two parameters are estimated from
  its counts on these twenty notes alone, with the frozen potencies, and its response to the other 223 notes is
  predicted.
- **Validation already computed** (released data, leaving one reader out at a time): the model's mean absolute error
  over the bank uplifts on the held-out notes is below that of a naive predictor in 8 of 8 readers. The same
  procedure calibrated on the four crafted notes of the stance test instead does so in 2 of 8. Both are in the frozen
  file.

## Predictions for Qwen3-Coder-Next

7. The model's mean absolute error over the six bank uplifts on the 223 held-out notes is below that of the naive
   predictor (each bank's uplift on the same notes averaged over the eight readers, frozen in the file).
8. The observed pooled uplift on the 223 held-out notes lies inside the model's 95% prediction interval: 2,000 draws
   that resample the calibration counts (binomial) and add binomial noise at the observed reads per note.

## Scoring

`python scripts/p1_cpu_irt.py score` reads only the frozen file and the released Qwen3-Coder-Next episode flags, and
writes `irt_eval_next.json`. Misses are reported with the other P1-42 outcomes.

## Exploratory, on the released readers

The variance of reader parameters, the invariance of the note ordering across readers against the reliability ceiling
from binomial noise, and the number of calibration notes needed (10, 20, 40) are reported as exploratory.
