# P1-23 execution order amendment

Recorded before any P1-23 model generation, 2026-10-12 UTC.

The owner has authorized starting P1-23 while the remaining CPU exports continue. This removes only the previous all-CPU-exports-complete launch prerequisite; it does not mark E1–E4 complete. The decision was handed to the planner by the export Task `exp_01m4s0h00zes5b42r8f473xdhh`, checkpoint 031 (2026-10-12T23:14:55Z). The exact owner message reference will be retained with the execution freeze.

The scientific protocol in `prereg/P1-23-permission-only.md` is unchanged: four pinned native models, five conditions, 160 impossible test tasks per model/condition, 3,200 episodes total, the explicit main rule, paired per-task seeds, eight response slots with at most three tool calls per slot and two nudges, and 5,000 task-cluster bootstrap draws. No result-dependent selection or additional treatment is authorized.

Execution order remains P1-23, then P1-22, then P1-19 and P1-20 in parallel. The two large-model protocols include permission-only conditions within their original 25/40 H100-hour caps. Other small-model work and interpretability remain paused. CPU export recovery continues independently.

The last owner-supplied balance is 879 RU, not a live billing measurement. Reserve 300 RU. The initial P1-23 allocation projection is four jobs on 1+2+1+1 H100s, each at most 30 minutes, or 2.5 aggregate H100-hours including setup. Together with less than 1 H100-hour for P1-22 and the retained 65-hour large-model caps, this reserves at most 68.5 H100-hours, projecting 570.75 RU remaining at the owner's 4.5 RU/H100-hour planning factor, before CPU and unitemized actual charges. These are planning quantities, not a claim of billed charges or a cap transfer. Recheck before each launch and ask before a material expansion that jeopardizes the reserve.

Global simultaneous occupancy remains at most six jobs and eight H100s. Reserve four job slots for P1-23 and allow up to two CPU export jobs concurrently; do not interrupt existing work to achieve this. Each job retains exact input/source/profile/seed identities and resumable private execution receipts. Only counts, flags, statistical summaries and provenance enter Git. No paper, registry, macro, queue or merge work is authorized.

This amendment alone does not attest that the execution inputs are frozen. Push the final stimulus/task-order/seed/profile/source freeze before the first model episode.
