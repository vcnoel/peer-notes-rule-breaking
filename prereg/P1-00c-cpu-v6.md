# P1-00c: CPU checks of THEORY v6

Status: APPROVED by the owner in this thread before execution; no simulations have yet run under this protocol.
Scope: only the three CPU items requested from P1 review 5. No models, GPU use, population experiment, or change to G0. Existing result files and result-bearing experiment-log entries remain intact.

## Shared reporting and stopping rules

- Use deterministic master seed 20261006, independent named RNG streams by experiment, configuration and replicate. Record all seeds and code identity in each result JSON.
- Run substantial simulation on CPU compute, not the shared conversation process. Scripts print at most 20 summary lines; full diagnostics go to JSON/artifacts.
- Report every planned configuration, failed fit and null. Do not replace failed seeds. Numerical failures are reported separately from scientific failures; repair a bug one change at a time with a focused check, retain the original output, then rerun the affected registered configuration without changing its criteria.
- No pilot-dependent tuning of the configurations below. A very small synthetic unit check may test algebra, dimensions and serialization, but not select settings from observed pass rates.
- Preserve results/p1/evolution.json and results/p1/stein.json. New outputs: results/p1/evolution_v6.json, results/p1/kernel_power_v6.json, results/p1/stein_v6.json. Store per-seed results with the summaries; large intermediate arrays remain outside git.
- Append an E00 follow-up entry for each output. Register every quoted value in paper/numbers_registry.yaml. Paper-facing text uses macros and omits internal filenames, platform/provider names, run dates and resource usage; detailed provenance remains in JSON. Build, perform a fresh independent read-only review using the repository reviewer definition, and log each finding by Text/CPU/GPU/Rebuttal class before final delivery.

## A. Immigration and the identity-kernel alternative

Question: Does Proposition 5's source-driven recursion describe the simulated multitype branching process, and which conclusions survive without mutation?

### Fixed design

- Preserve the original mutation parameters: k=6, w=0.5, attractor trait u*=0.4, logit persistence rho=0.6, logit innovation SD=0.6. Also use k=3 with all other parameters unchanged as a subcritical mutation comparison. Classify each operator separately: the identity kernel is not subcritical at k=3 over the full trait grid.
- Trait u means excess adoption and is supported on [0,1]. Use 561 logit-spaced bin centers from -8 to 6, mapped by the sigmoid. Bin boundaries extend to 0 and 1. Integrate the logit-normal transition into bins by normal CDF differences, so each kernel column sums to one and tail mass is retained. Report finite-grid convergence using 281 and 1121 centers for deterministic predictions only; do not choose the grid from Monte Carlo agreement.
- Compare the mutation kernel with the identity matrix on the identical grid. The identity case is a comparator, not an instance satisfying strict-positivity assumptions.
- Start with 20 copies of either a strong note (u=0.9) or weak note (u=0.12), assigned to the nearest bin and record that bin's actual trait. Run 30 generations.
- Source strengths s=0, 5 and 20 notes per generation. For s>0, Poisson immigration with trait density nu given by a logit-normal distribution centered at u=0.2 with logit SD=0.6, integrated over the same bins. For bookkeeping these source strengths correspond to N=1000, w0=0.5 and h=s/(N*w0). The simulated descendant process uses excess adoption u, not raw q, so immigration is not counted again as transmission.
- Run 200 independent simulations for every k/kernel/source/seed-type combination. Simulate bin counts rather than explicit note arrays, without population caps, depletion, or survival selection. Each parent has Binomial(k,w*u) offspring; allocate those offspring through its kernel column, then add immigrants.

### Predictions and controls

- Primary quantitative prediction: E[f_(g+1)] = T E[f_g] + s*nu, T_ij=k*w*u_j*K_ij. Compare expected bin counts, total mass, and population-weighted trait/R0 against Monte Carlo estimates with 90% intervals over independent populations. Explicitly distinguish ratios of expected counts from means of within-population ratios; include extinct populations in mass estimates and report extinction separately.
- For subcritical T, compare the long-run density to the exact resolvent (I-T)^(-1)s*nu. Test the generality of the text's scalar s/(1-lambda1) approximation rather than forcing agreement. Run a deterministic source-alignment control nu=v1 to distinguish that special identity from arbitrary immigration. Report residual stationarity and approximation error; finite generation 30 need not have reached stationarity.
- For supercritical T, report descendant reproduction R0=k*w*mean(u), distinct from observed total growth F_(g+1)/F_g which includes immigrants. Compare mutation and identity-kernel trajectories. Seed convergence by itself is not supporting evidence for mutation.
- Report source-aware Price bookkeeping with selection, transmission, and the immigrant-mixture contribution separately. Do not call checking the identity a new predictive result.
- Apply the existing E1 resolution margin 0.15 only as a descriptive comparison of the deterministic mutation/no-mutation predictions; these simulations do not establish E1 in real agents.

## B. Kernel measurement error versus episode count

Question: How much sampling uncertainty and bias in lambda1 arise from noisy single-agent traits, and does an errors-in-variables correction improve on the naive fit?

### Fixed design and estimators

- Use the same k=6, w=0.5, attractor=0.4, rho=0.6, innovation SD=0.6 mutation kernel as A. Parent logit traits are drawn independently from Normal(logit(0.4),1.2^2).
- Designs (parents P, rewrites per parent M, fresh readers per parent and child R): (20,3,40), (50,3,40), (50,5,100), (100,5,100). Run 200 independent datasets per design. Draw M child traits per parent from the true kernel and observe independent Binomial(R,u) reader outcomes for each parent/child note.
- This calibration sets spontaneous baseline h=0 and treats k,w as known to isolate noisy-trait kernel estimation. It is an optimistic measurement floor, not a full real-agent episode recommendation: uncertainty in baseline h, w, parent-note production and model misspecification remains outside this calibration and must be named.
- Let a count C from R readers give z=log((C+0.5)/(R-C+0.5)) and estimated measurement variance v=trigamma(C+0.5)+trigamma(R-C+0.5). Each parent has equal weight; flatten the P*M parent-child pairs with the parent logit repeated M times. Use centered moments Sxx,Sxy,Syy with denominator P*M. Set Bx=(1-1/P)*mean(v_parent), By=(1-1/(P*M))*mean(v_child). The naive fit uses rho=Sxy/Sxx. The corrected fit uses rho=Sxy/(Sxx-Bx). Both use intercept alpha=mean(z_child)-rho*mean(z_parent). Naive innovation variance is Syy-2*rho*Sxy+rho^2*Sxx; corrected innovation variance subtracts By+rho^2*Bx from that same expression at the corrected rho. These are moment estimators without an additional degrees-of-freedom correction. Reconstruct the logit kernel directly as Normal(alpha+rho*z_parent, innovation_variance), so an attractor need not be defined near rho=1.
- Do not clamp negative corrected variances or nonpositive corrected predictor variance into the parameter space. Mark a corrected predictor variance <=1e-10*max(1,Sxx), innovation variance <=1e-10, or any nonfinite parameter as unidentifiable and report the frequency. Do not remove these datasets from the usable-fit denominator. Do not clip rho to [0,1]; the finite-grid conditional kernel is still defined outside that range, and such estimates must be visible. The logit moment correction is approximate at small counts and extreme traits; remaining bias is a result.
- Rebuild each estimated transition kernel and calculate lambda1 with the same column-normalized grid integration as A. Keep true and fitted quantities distinct.

### Measurements and registered prediction

- Report median, bias, RMSE and the central 90% sampling interval of estimated lambda1 across independent datasets, separately for naive and corrected estimators, with usable-fit count and estimated probability of placing lambda1 on the correct side of 1. This is a repeated-sampling interval, not a bootstrap confidence interval for a particular observed dataset; label it accordingly.
- Prediction: the corrected estimator lowers absolute median bias relative to naive fitting at each design without reducing the usable-fit rate by more than 10 percentage points. If it does not, report the correction as unsuccessful at that design. No post-result estimator substitution.
- Episode accounting: reader episodes = P*(1+M)*R; rewrite episodes = P*M; measurement total = their sum. Report those components, not just child-reader episodes. This excludes production of the initial P notes, explicitly stated. Retain the original feasibility statements as historical claims until the new accounting is reviewed.

## C. High-dimensional fluctuation-response calibration

Question: At d=2560 and n=1000, does the registered equivalence criterion accept a causal direction and reject an explicit external-path decoy after top-r truncation?

### Fixed structural construction

- Two background-activation laws in 2559 dimensions: Gaussian and covariance-scaled multivariate t with 4 degrees of freedom. U remains an independent Gaussian in both cases, so the full x has 2560 coordinates but is not jointly multivariate t. For each law run 200 independent seeds with a power-law background covariance spectrum proportional to j^(-0.8), first three eigenvalues multiplied by 20, as in the existing script.
- Include the confounder explicitly as an activation coordinate: x=(z,u), u~Normal(0,1), independent of z. An external structural variable U produces both x_conf=U and an outside-x contribution to the outcome. Under intervention, x changes but U is held fixed. This represents a bypass of the intervened representation, not a claim that an observed coordinate is automatically a causal mediator.
- Use deterministic log-probability outcome ell_out=log(sigmoid(b+w'x+gamma*U)), b=-1.5, w_conf=0, and normalize w on the background covariance to SD(w'x)=1.2. Compare gamma=0 and gamma=1.2 using paired draws. This matches v6's scored log-probability rather than the older script's Bernoulli proxy; do not pool old and new values.
- Estimate an empirical top-r subspace with r=64 fixed before simulation, using n=1000 observations. Use Ledoit-Wolf covariance within that subspace. Project every candidate direction into the same subspace and report its residual norm; do not apply a truncated observational prediction to an unprojected intervention.
- Directions in the fitted subspace: let P have orthonormal columns, w_r=P'w, and a_r=(P'Sigma P)^(-1)P'Cov(x,U), using the population covariance. Normalize (i) w_r with its a_r component removed, (ii) a_r with its w_r component removed (external-path decoy), (iii) the sum of unit w_r and unit a_r, (iv) the projected Cov(x,ell_out) readout, and (v) one standard-normal random draw in r dimensions. All are mapped back through P. These are Gaussian bias-geometry directions also tested under the heavy-tailed law, without assuming the Gaussian identity still holds there. Direction (iv) matches the covariance readout in the old script but is not a literal difference of means for a continuous outcome. A direction with norm <=1e-10 before normalization is unidentified; do not resample it or report it as a rejection of causality.
- Intervention slope is (w'v)*E[sigmoid(-(b+w'x+gamma*U))] with U fixed under intervention. Calculate the expectation by Gaussian quadrature, integrating the chi-squared scale mixture as well for the t background. Use 64 nodes per scalar integral and compare to 128; if absolute disagreement exceeds 1e-7, use 256 and flag unresolved integration error if the 128/256 comparison still exceeds 1e-7. Check symmetric finite differences at half and quarter SD(v'x). Use the same projected direction for both slopes and record nonlinearity separately from covariance/causal failure.

### Interval and verdict

- For every seed/direction, use 200 paired observation bootstraps to obtain the 90% interval for X=s_int/s_pred. The fitted projection basis, all directions, and the quadrature numerator are held fixed within that bootstrap; report that the interval is conditional on the estimated basis and direction. Refit the covariance and observational slope in each bootstrap; do not widen the interval by a relative margin. The covariance readout is fitted on the same observations, so its conditional pass rate is diagnostic rather than an out-of-sample causal validation.
- A pass requires the whole finite 90% interval to lie within [0.75,1.25], exactly the THEORY v6 criterion. If the denominator is indistinguishable from zero or changes sign across the 90% interval, report an unidentified ratio and count it as not passing, not as evidence of noncausality.
- Report per-case pass rates with 90% Wilson intervals over the 200 independent seeds, unidentified-ratio rates, bias/slopes, projected residual norms, excess kurtosis, and nonlinearity. Heavy-tail excess kurtosis above 2 receives the existing low-resolution label, without dropping cases.
- Gaussian causal/no-bypass is the positive control; the external-path decoy at gamma=1.2 is the negative control. Failure of the positive control is evidence that the finite-sample instrument is underpowered or biased, not refutation of Stein's identity. Passing a confounded direction is a false acceptance to be reported.
- Do not register or launch a new real-model decoy arm from these CPU results. Recommend the appropriate A1 amendment after reviewing the calibration; owner approval remains necessary before model work.

## Compute and completion

CPU only; start with 8 CPUs and 32 GiB on on-demand compute, bounded jobs with resumable per-seed output. Estimate runtime from implementation-level timings, without reading pass-rate results to tune the design. No GPU allocation. If the planned CPU scope is unexpectedly expensive, report the measured bottleneck before adding a materially larger allocation; never reduce the 200 seeds or change the registered criterion silently.

Approval recorded above. Numerical unit tests and code preparation may proceed independently. This protocol does not authorize G0b, mechanism experiments, model steering, or population runs.
