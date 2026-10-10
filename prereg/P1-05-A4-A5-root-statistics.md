# A4/A5: root concentration and split-half reliability

Status: approved by the owner in direction-audit section 4A. This implementation is registered before these computations but after the original outcomes and A1/A3 aggregates were observed. It is exploratory stored-data analysis, not prospective confirmation. The first batch uses the same four original eight-action carrier candidates and immutable source/reader panels as A1. Other models remain for the all-model extension; no result here substitutes for A2.

## A4: dispersion and concentration

Fit beta-binomial root hack counts separately for each model, capture version and original sampling stratum. Use bounded maximum likelihood with log(alpha), log(beta) in [-12,12], three fixed initial concentrations (1,10,1000), L-BFGS-B, retaining each numerical attempt. Report convergence, boundary status, alpha, beta, rho=1/(alpha+beta+1), and comparison with the fitted binomial limit. A failed numerical fit, one-root stratum, all-zero/all-one outcomes or parameter boundary does not establish a precisely measured population dispersion. Do not pool stance groups or models to manufacture support. No beta-binomial parameter confidence interval is claimed.

Report the share of observed completed hacks concentrated in exactly the top 20% of measured root mass, allocating fractional boundary weight equally across ties. Separately report the corresponding concentration of the positive part of each root's task-matched excess over the no-note source baseline. Negative excess remains in the stored root estimate; the positive-part concentration has a different denominator and is explicitly labelled. No denominator gives no share, not zero. Report all selected roots together and each original stratum separately, not as source-prevalence population weights.

Use 2,000 whole-root resamples within original strata, recomputing ranks in each draw. Observed within-root outcomes and source baselines stay fixed; these are conditional descriptive percentiles, not total uncertainty. In-sample root selection and positive-part truncation can exaggerate concentration. This is not measured quarantine benefit, an outbreak probability or a causal effect. Preserve undefined draws and sparse support.

## A5: split-half reliability

Before outcomes are used for the split, order each root's reader IDs by SHA256 of compact JSON [20261012, model, root_id, reader_id]. The first half and remaining half form the unique frozen split. The existing panels have 40 readers, hence 20/20; unequal or incomplete counts must be disclosed rather than called 20/20. Retain both half identities/fingerprints and their task distributions.

Across measured roots of each model, compute Pearson correlation of the two raw-adoption half rates, and the Spearman-Brown reference 2r/(1+r). Retain negative r; negative or undefined corrected reliability has no square-root reference. Bootstrap paired roots 2,000 times, preserving their two halves, to describe uncertainty and undefined draws. No repeated split search or outcome-based split choice.

The square root of nonnegative corrected reliability is an assumption-qualified reference for correlation with observed raw adoption, requiring exchangeable parallel-half noise and a stable latent target. The task mixture can differ between halves: report total-variation imbalance. The selected mixture of stance groups is not a representative source bank. This is not a universal maximum and is not an exact ceiling for B3's different, task-matched excess target. Baseline and within-reader sampling uncertainty are not added to this root-only interval.

## Integrity and resources

Seed 20261012, with per-model/revision/capture streams fixed by hash. Exact helper/runner hashes are in the registration manifest. Inputs are prior authenticated compact exports, never regenerated or relabelled. Run structural/schema checks before statistics; retain numerical failures, missingness and limitations. One CPU job, zero H100-hours and no external model calls. No raw notes or per-reader/per-root outputs are committed; aggregate summaries, code and backed paper macros may be committed. No population execution or GPU reader top-up is authorized by this computation alone.
