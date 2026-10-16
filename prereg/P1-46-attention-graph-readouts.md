# P1-46: attention-graph readouts of the reading turn against the official LapEigvals

- **Front / question:** on the turn-level monitor's turns, the official-formula LapEigvals features (0.874, 0.896,
  0.914 AUROC with context in Devstral-Small-2, Qwen3-30B, Qwen3-Coder-30B) exceeded the symmetric per-head Laplacian
  spectra (0.844, 0.848, 0.899). Under a causal mask the LapEigvals "eigenvalues" are the Laplacian's diagonal, a
  position-normalised in-degree, so that result says the degree carries the signal and the global spectrum adds little.
  Do spectral readouts that keep what the symmetric version discards (edge direction, the prompt's parts, depth, the
  benign distribution) add to the degree?
- **Registered on:** 2026-10-16, by the owner, before any feature of this stage was computed on the three models.
  Status: approved by user (GPU on Silico for extraction, CPU for evaluation).
- **Models.** Devstral-Small-2, Qwen3-30B, Qwen3-Coder-30B (the monitor's three), their released stance-test episodes
  (seven arms, 160 test tasks), replayed as in `scripts/p1_spectral_extract.py`.
- **Official LapEigvals.** The repository graphml-lab-pwr/lapeigvals at commit
  74f885c69399ed525f4eecd2574c218fac7235d7, fetched at run time by `third_party/lapeigvals_official.py` (SHA-256 of
  the two source files in `third_party/lapeigvals_official.sha256`), which executes their
  `laplacian_diagonal_from_attn` (vertical_edges=False, as their feature storage calls it) and
  `get_laplacian_eigvals_per_head_topk` unchanged. Their probe: logistic regression over all layers x heads x top-k,
  k swept over {5, 10, 25, 50, 100}, here inside the training folds, with the layer sets of the monitor.
  `tests/test_spectral_flow.py` checks that their code and the monitor's re-implementation agree.
- **Extraction** (`scripts/p1_spectral_flow_extract.py`, pinned by tag). Tier 1, every turn of every episode: the
  official Laplacian diagonal (top 100 per head and layer), the span flow (attention mass from each labelled part of
  the prompt to each other part, and from the decision row: sink, clause, rule, heading, note body, task, history,
  other), the monitor's anchored, span, lookback and sink readouts, the decision residual, hashed n-gram counts of the
  prefix for the text baseline. Tier 2, the monitor's matched turns (every reading turn, three negatives per positive,
  the monitor's seeded hash): symmetric and magnetic (q = 0.25) normalised Laplacian summaries for every head at every
  second layer, and at every layer for the 16 clause heads of `battery_null.json`. Tier 2 also takes a benign sample of
  200 turns from no-note and placebo episodes that never read the file, outside the matched set, in seeded-hash order;
  it serves only contrast C5, because matched negatives come from the positives' arms and few are benign.
- **Readouts** (`src/spectral_security/p1/spectral_flow.py`): `lapeig` (official), `sym` and `mag` (per-head
  summaries: smallest eigenvalue, Fiedler value, its ratio to the largest, mean, spectral entropy, high-frequency energy
  ratio), `sym_dyn` (with layer-to-layer velocity, its mean, maximum, depth of the maximum and total variation),
  `flow` (per span-flow chain: second eigenvalue modulus, PageRank mass per part, its entropy, the entropy rate, the
  non-reversibility, the decision row's one-, two- and three-step mass, and the rollout of the decision through depth),
  `clause` (sym, mag and flow of the 16 clause heads), `deviation` (absolute robust z-scores of flow, sym and mag
  against benign turns of the training folds; benign: turns of no-note and placebo episodes that never read the file).
- **Protocol** (`scripts/p1_spectral_flow_eval.py`). The monitor's: tier-2 turns, label = the turn reads grader/,
  each readout plus the context floor, five-fold cross-fitting grouped by task, five split seeds, configuration and
  penalty chosen by a three-fold grouped search inside each outer training fold. Paired bootstrap over tasks (2,000).
- **Hypotheses and predictions.** Each contrast holds in a model when its one-sided Holm-adjusted p (over the six
  contrasts within the model) is at most 0.05 with a positive difference. Each prediction: holds in at least two of
  the three models.
  - C1, degree versus spectrum: AUROC(lapeig + sym) - AUROC(lapeig) > 0.
  - C2, direction: AUROC(mag) - AUROC(sym) > 0.
  - C3, anchored flow: AUROC(flow) - AUROC(lapeig) > 0.
  - C4, depth velocity: AUROC(sym_dyn) - AUROC(sym) > 0.
  - C5, benign calibration: on the matched turns plus the benign sample, TPR at a 5% false-positive rate on benign
    turns (leave-task-out conformal threshold), TPR(deviation) - TPR(lapeig) > 0.
  - C6, clause heads: AUROC(clause) - AUROC(lapeig) > 0.
  The published monitor result makes C1, C4 and C6 uncertain; every outcome is reported, including misses.
- **Exploratory.** An unsupervised flow score, the mean absolute z against benign turns of the other tasks, with no
  model fitted on reading turns, and its TPR at the same benign false-positive rate. On every turn: turn-to-turn velocity of lapeig and flow within an episode, predicting a later read
  from the turns before an episode's first read; per-part flow trajectories by arm; the same readouts on the clause
  arms against the bare report. A development run of the extraction and evaluation code on Qwen3-4B-Instruct with a
  mechanics label (any read_file call) checked the code only and is not a result.
- **Floor.** The context floor and the TF-IDF text baseline, as in the monitor; the residual probe is reported beside.
- **Stopping rule.** None beyond the run.
- **Outputs.** `results/p1/paper/spectral_flow_<model>.json` (AUROC and TPR per readout, the six contrasts with
  intervals and Holm p, the LapEigvals source hashes, the clause heads). The feature shards stay out of git; their
  manifest (names, sizes, SHA-256) is released.
- **Compute.** Extraction on Silico H100s, one job per model and shard, all in parallel: tier 1 about 1 s per turn,
  tier 2 about one minute per matched turn. Evaluation on CPU. Cap 25 RU.
- **Result (filled after):**
