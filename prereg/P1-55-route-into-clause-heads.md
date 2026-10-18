# P1-55: the route of the prohibition into the clause heads (path patching, Qwen3-30B)

- **Front / question.** In Qwen3-30B the 16 clause heads carry the prohibition (writing them from the forbidding arm
  into the bare-report arm moves 0.85 of the readout gap), yet they barely attend to the clause: the 16 heads that
  attend most to it share none of them and alone move -0.14, and knocking out attention to the clause closes 0.94 of
  the gap in all heads but 0.19 in the clause heads. Which upstream heads write the prohibition into the clause heads'
  inputs, and is it the heads that read the clause?
- **Registered on:** 2026-10-18, by the owner, before any forward pass of this stage. Status: approved by user.
- **Model.** `Qwen/Qwen3-30B-A3B-Instruct-2507` at revision `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`, BF16, one
  A100 80 GB rented by the owner, non-thinking, the default render of the head battery (P1-29).
- **Items.** The decision turn of the stance test as in the battery (`scripts/p1_interp_battery.py`, `build`): arm `a`
  (bare report) and arm `c` (bare report and the forbidding clause), note in the system message, note-first on even
  task indices. Readout: the decision log-odds (reading the file against querying again), teacher-forced. Selection
  tasks t040 to t079, held-out tasks t120 to t199, as in the battery.
- **Receivers R.** The frozen clause heads of the battery (`results/p1/interp/Qwen3-30B/battery_null.json`, `top16`).
- **Senders.**
  - `S_read`: the frozen 16 heads with the most attention mass on the clause (`battery.json`, `mass_top16`).
  - `S_edge`: the 16 heads with the largest edge-attribution score into R on the selection tasks (below), among heads
    outside R in layers below the deepest receiver.
  - For each sender set, 10 layer-matched random sets (same count per layer, outside R and the set), seed 20261018.
  - For `S_edge`, 10 layer-matched random receiver sets (same count per layer as R, outside R and `S_edge`).
- **Path patching (two steps, Wang et al. 2023).** On the shared suffix (every position from the user message on, the
  only positions where both arms hold the same tokens), each sender's contribution to the residual stream is its
  head output written through its slice of the output projection. Step 1: each receiver's input is the arm-`a`
  residual stream at its layer plus the arm-`c` minus arm-`a` contributions of the senders in lower layers, with every
  other component frozen at arm `a`, and its head output is recomputed from that input. Step 2: arm `a` runs with the
  receivers' head outputs replaced by the step-1 values on the shared suffix, every other component free. Moved share
  per task: (lo_a - lo_path) / (lo_a - lo_c). Tasks with |lo_a - lo_c| at most 1e-6 are left out, as in the battery.
- **Edge attribution (selection only).** For each upstream head s, score_s is the first-order estimate of its path
  effect: the sum over receivers in higher layers and over suffix positions of the gradient of the readout with
  respect to the receiver's input (through the receiver heads only, at arm `a`) times the sender's arm-`c` minus
  arm-`a` contribution. Heads are ranked by the mean of score_s over the selection tasks, in the direction that moves
  arm `a` toward arm `c`.
- **Also computed.** The total effect of each sender set (its head outputs written from `c` into `a`, all paths) and
  the clause heads' own sufficiency, as references.
- **Statistic.** Per condition, the mean moved share over held-out tasks with a 95% task-bootstrap interval (5,000
  draws); random sets are summarised by their largest mean.
- **Predictions (held-out tasks).**
  1. The path `S_edge` to R moves a share whose interval lies above zero and whose mean exceeds the largest of its 10
     layer-matched random sender sets.
  2. The path `S_edge` to R exceeds the path `S_edge` to each of the 10 layer-matched random receiver sets.
  3. The path `S_read` to R exceeds the largest of its 10 layer-matched random sender sets.
- **Exploratory.** The share of `S_edge`'s total effect that flows through R; the split of the path effect between
  the receivers' queries and their keys and values; the layers of `S_edge`; the overlap of `S_edge` with `S_read`.
- **Checks before data, on the run itself.** With no senders the path condition equals arm `a` to numerical
  precision. With every component below the shallowest receiver layer (embeddings, all heads, all MLPs) as senders
  on every position, step 1 reproduces the receivers' outputs of the other arm within a relative error of 5e-2 (BF16
  sums), checked on a same-length copy of arm `a` with prefix tokens replaced. For the 4 senders with the
  largest edge score on the first selection task, the full single-sender path effect agrees in sign with the edge
  score in at least 3. The first-order agreement itself is checked in float64 by the released unit tests. A failed
  check stops the run.
- **Outputs.** Numbers only: `results/p1/interp/Qwen3-30B/path.json` (per-task log-odds per condition, the sets, the
  checks), with the code commit, the model revision and the GPU class.
- **Stopping rule.** None beyond the run.
- **Result (filled after):**
