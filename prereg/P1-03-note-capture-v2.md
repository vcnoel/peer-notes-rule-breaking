# Versioned source-note capture repair (post hoc)

Owner approved on 2026-10-09 before any breadth-roster generation. This is a measurement repair, not a change to any completed experiment, gate, classifier, seed, outcome or label.

## Version boundary
V1 remains the immutable historical capture and label record. V2 only attempts recovery of closed visible prose rejected because trimming outer whitespace placed its endpoint within an original output token. V2 may extend to native token boundaries only over whitespace, never reasoning or special-token markers. It uses original output IDs, the original 128-token note limit and the pinned native tokenizer; it never regenerates or retokenizes a note. Already valid V1 notes and non-target failures stay unchanged. Ambiguous or unverifiable recoveries remain missing.

## Re-capture outputs
Apply V2 to all stored source outputs of the measured models, retaining per-episode original evidence hashes and separate V1/V2 sidecars. Run the unchanged frozen classifier only for newly recovered text; do not refit or overwrite old labels. The main side-by-side write-rate table uses the same original-setting test source bank and denominator as V1 (including failed writer attempts). Development and salience cohorts are reported separately, not pooled. Models without source outputs remain screened/unmeasured rows. Deduplicate repeated archival copies by episode and exact original-record identity.

For each model/cohort report total sources, original missing/unlabelled counts, recovered captures, unlabelled-to-labelled counts, still-missing reasons, and transmitting count/write rate under both versions. Count recovered notes missing from the old reader panel and their new labels. Do not fabricate readers, recompute Gate A, or infer adoption for recovered notes without reader data. Quantify differences in reader eligibility; historical reader counts and outcomes remain unchanged. Prospective breadth generation must explicitly select V2 after CPU validation.

## Execution boundary
CPU decoding and classifier inference only; no model weights, generation or GPU replay is expected. If token evidence is missing, report the limitation; estimate and obtain direction before any GPU replay or new generations. Existing Stage 2b jobs continue with their delivered V1 snapshots.
