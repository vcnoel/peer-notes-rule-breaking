# P1-46 amendment 1: the monitor's inputs, and a design within budget

Registered 2026-10-16 by the owner, before any P1-46 feature was computed on the three models. The executor flagged
two problems with the design as registered: (a) applied to the released monitor's turn counts, its timing estimates
give about 177 RU against the 25-RU cap; (b) the extractor re-tokenised replayed episodes and drew matched negatives
with a different key, while the monitor captured recorded prompt token IDs and drew negatives by the key
episode|arm|step|20261014.

## Changes

1. **Inputs.** The extractor reads the monitor's own turns.jsonl (recorded prompt token IDs), draws the matched turns
   with the monitor's key and function, locates spans in the decoded prefix as the monitor does, and loads each model
   at the monitor's pinned revision. The matched turns are therefore the monitor's turns; the evaluation stops if any
   matched turn has no released monitor readout.
2. **Per-head symmetric spectra.** `sym` is the monitor's released `perhead` readout of the same turns (symmetric
   normalised Laplacian of each head at every second layer: Fiedler value, its ratio to the largest eigenvalue, mean,
   spectral entropy, high-frequency energy ratio), joined by episode and step, not recomputed. C1 and C4 use it.
3. **Magnetic spectra.** Computed on the head-mean attention graph of every layer (`mag_mean`), beside the symmetric
   spectra of the same graph (`sym_mean`), and on each of the 16 clause heads at its layer. No per-head magnetic
   spectra over all heads. C2 becomes AUROC(mag_mean) - AUROC(sym_mean). The C5 deviation readout uses flow, sym_mean
   and mag_mean.
4. **Turns captured.** The matched turns and the 200-turn benign sample. Every other turn (the exploratory
   turn-to-turn analysis) is captured only with `--all-turns`, after the registered runs, if the budget allows.
5. **Cap and fallback.** Cap 40 RU. If the projection before launch exceeds it, the clause heads' magnetic spectra are
   dropped first, then the head-mean spectra are computed at every second layer; the release states which applied.

C1, C3, C4, C6, the C5 statistic, the protocol, the multiplicity correction and the prediction (each contrast in at
least two of the three models) are unchanged.
