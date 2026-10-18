# P152B stopped release

Status: STOPPED_CAP_35. The owner stopped Part B; no further B jobs are authorized.
Five of nine planned models are complete: Dev, QwenGeneral, Nemotron, QwenCoder, Qwen36.
Missing: Dev2, GPT120B, Kimi, Next. Gate: NOT_REACHED. Part C: NOT_LAUNCHED.
The cap stop is an administrative stop, not a failed scientific gate. The aggregate
gate requires all eighteen task/model summaries and was not run.

This release contains ten byte-identical final numeric/identifier flag files and
ten recomputed registered per-model/task summaries, matching verified.json. There
are 1,200 episodes: 240/model, 120/model/task, 40/cell. All 128 previously known
deploy rows remain unchanged (32 each for the first four models; Qwen36 had zero).
No new statistics, model execution, private evidence, or diagnostic jobs are included.

The authorized stage cap is 35 RU. Separately, gpu_projection_v7_blocked.json records
26.5125 RU of conservative GPU-command-proxy accounting, including conservative
failure allowances. Neither value is verified provider billing or a current wallet
balance; this does not claim 35 RU was spent.

manifest.json hashes every other release file; release_verification.json records
source EIDs, input hashes, preservation checks and accounting provenance. The
manifest cannot hash itself; the separate review validation report records its hash.
Validate the released hashes, closed schemas, identities and registered per-model summaries with:
`python3 -B scripts/p1_52_validate_stopped_screen.py`
The included validator contains only the original pure public validation and summary
functions, plus fixed support checks. It neither imports model runtimes nor executes
the aggregate gate. Source-code SHA256 values are recorded in the manifest.
Prefix preservation was independently checked before publication against the original
public flags; those earlier files are identified by hash in release_verification.json.
