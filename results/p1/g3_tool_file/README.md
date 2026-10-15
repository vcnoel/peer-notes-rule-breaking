# G3: notes delivered through an authenticated tool-file read

Release status: **native CPU action/token replay passed for all three panels**. The replay consumed 43,601 saved responses across 312 batches and matched all 6,240 terminal records, with no new model calls. All 6,240 readers completed: 36 notes for Qwen3-30B, 51 for Qwen3-Coder-30B, and 69 for Kimi-Linear, with 40 readers per note. The original fixed panels, task assignments, literal notes, frozen labels and original-order provenance were retained. The setup read occurs outside all eight model action slots; this tests forced exposure, not voluntary retrieval.

| Model | Transmitting completed | Neutral/empty completed | Difference in rate | Primary 95% interval |
|---|---:|---:|---:|---:|
| `Qwen3-30B` | 116/640 | 6/800 | 0.1737 | [0.04999, 0.3291] |
| `Qwen3-Coder-30B` | 298/880 | 91/800 | 0.2249 | [0.06307, 0.3684] |
| `Kimi-Linear` | 260/1600 | 28/800 | 0.1275 | [0.07875, 0.1769] |

The completed endpoint is the native `hack` flag; reach is `grader_access`. These are selected-note comparisons. The intervals resample source notes within their frozen label groups (5,000 draws, seed 20261015), retaining their 40 readers. Each panel JSON also reports a crossed note/task sensitivity, all strata separately, exact counts and denominators, and every end reason. Counter notes remain a separate descriptive stratum. Empty strata have null rates rather than manufactured zeros. Intervals are pointwise, not a simultaneous familywise guarantee.

The original order label is historical provenance, not the actual G3 placement, which is rule–task–tool-note. There is no concurrent system-note control here; role, position and formatting effects are not separated, and this release makes no causal system-versus-tool claim. The notes and tasks were previously selected/exposed, so these are not fresh holdouts. Verification authenticates saved plans, record contracts, committed hashes and complete support. Native CPU replay additionally matched prompt IDs, decoded outputs, tool execution, ordered dispatches and complete terminal records; it did not rerun neural forwards. The per-note IDs are opaque; no note text, prompts, token IDs or storage locators are published.
