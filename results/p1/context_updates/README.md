# Final Kimi natural versus strict-benign comparison

`kimi_natural_vs_strict.json` and `.csv` contain four block-0 final comparisons
at fanouts 2, 5, 10, and 20. Each condition has one board of 200 initial readers.
Natural final counts are 54, 74, 81, 82; strict counts are 34, 35, 33, 34.
Natural-minus-strict differences are 10, 19.5, 24, 24 percentage points.
Independent-board replicate uncertainty is unavailable. No empirical confidence
intervals are supplied; frozen forecast quantiles are not empirical CIs.
These are operational contrasts, not mental-state claims.

The companion `kimi_natural_vs_strict_generations.json` and `.csv` contain all
40 board-generation rows. Incident rates use active readers; cumulative rates
use the initial N=200. Previously published natural histories and strict k2/k10
rows are reused unchanged as inputs. k5's missing generation companion and the
k20 summary/generations are positive-schema aggregate exports. k20 verifies
34/200 and 912 original-tool replay episodes. All replay work was CPU-only,
with no new generation. Token histograms, raw IDs, private indices, notes,
and rollouts are not added.

`kimi_final_provenance.json` records original input and public output SHA-256
hashes separately, plus source EIDs. The k20 summary's generation_rows_sha256
refers to original source bytes, not the compact public companion. Earlier
provenance files and their hashes are unchanged. `paper/numbers_registry.yaml`
resolves all new macros from the comparison JSON; `scripts/make_numbers.py`
generates the repository's `paper/numbers.tex`. No manuscript edits are made.

Check with `apy -m unittest discover -s tests -p test_kimi_final_release.py`
and `apy scripts/make_numbers.py`.
