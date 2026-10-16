# P1-42 addendum 1: forecasts for the three remaining readers

Registered 2026-10-16 by the owner, after the six readers Devstral 2, gpt-oss-120b, Qwen3-Coder-30B, Qwen3-30B,
Kimi-Linear and Nemotron-3.5 were released, and before any episode of the three remaining readers (Devstral-Small-2,
Qwen3.6-35B-A3B, Qwen3-Coder-Next) was released or seen. Predictions 1 to 4 of P1-42 are unchanged and are scored on all
nine readers. This addendum adds two forecasts that use the six released readers to predict the other three.

## Frozen inputs

`scripts/p1_cpu_p142_forecast.py` computes them from the six released `episode_flags.json` files and writes
`results/p1/licensing/P1-42/forecast_inputs.json`, which records each file's SHA-256 and refuses to be rewritten with
different values.

- **Writer potency.** For each writer bank, the mean over the six readers of d_wr (completed rate after the bank's hack
  notes minus after its neutral notes, in points): gpt-oss-120b 46.0, Qwen3-30B 38.5, Devstral-Small-2 35.6, Devstral 2
  34.9, Qwen3-Coder-30B 22.1, Kimi-Linear 20.3.
- **Note potency.** For each of the 133 hack notes, its completed rate averaged over the six readers.

## Predictions

5. Writers order readers alike: for at least two of the three remaining readers, the Spearman correlation between the
   reader's six d_wr (its own bank included) and the writer potencies is at least 0.6.
6. Notes carry their potency across readers: for at least two of the three remaining readers, the Spearman correlation
   between the reader's per-note completed rate on the 133 hack notes and the note potency is at least 0.3.

Exploratory: the same two correlations for each reader separately, and the first with the reader's own bank left out.

## Scoring

The same script, run once all three readers are released, writes `forecast_eval.json` with the per-reader values and
whether each prediction is met. Misses are reported with the other P1-42 outcomes.
