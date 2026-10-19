# Native Devstral reference: code-only export

This additive, isolated source snapshot supplies the missing native prefix adapters
and released-FP8-to-BF16 loaders. It does not replace any shared repository module.
It does not compute F2a rankings, means, interventions, or battery results. Existing
head selections remain in the repository. Publication and integration are owned by
the caller; this export did not perform Git operations.

## Inventory and provenance

`source_manifest.json` records every included file (except itself), source paths,
source commits where known, source SHA256s, and exported SHA256s. Source paths are
relative to the originating customer workspace, not runtime dependencies. The
current integration base is `cb4901c5a96ba32c210ae8ab7ffe649f2fcb14f1`.

Included files:

- `__init__.py`: inert package initialization.
- `__main__.py`: numeric static verification CLI only.
- `loader.py`: new portable Devstral-only lazy loader and in-memory prefix API,
  narrowly derived from `interp_capture/followup_expanded.py` (Dev branch only)
  and `interp_capture/followup_dev2_bf16.py`. No historical runner is included.
- `placement.py`: exact `device_map_for` definition extracted from
  `interp_capture/run_phase2a_bf16_resume.py`.
- `layout.py`: exact `_positive`, `AttentionLayout`, and `resolve_layout`
  definitions extracted from `interp_capture/hf_attention_binding_v2.py`.
  Its other capture dependencies are not needed or included.
- `helpers/__init__.py`: inert package initialization.
- `helpers/native_prefixes.py`, `helpers/native_bindings_v2.py`,
  `helpers/native_spans.py`: literal customer-source files from `interp_capture/`.
- `legacy_src/spectral_security/__init__.py`: new non-namespace initializer
  to prevent fallback into another installed package.
- `legacy_src/spectral_security/p1/__init__.py` and `agent.py`, `env.py`,
  `notes.py`, `native_chat.py`, `stage2_generation.py`, `toolcalls.py`,
  `stage2_capture.py`, `stage2_protocol.py`, `note_capture_v2.py`: exact narrow
  import closure from `track1_b_next_job/g0_source/src/spectral_security/p1/`,
  attributed by the producer to commit
  `ad6858b052b8287fbea018973e5333469b29783d`. Only these modules, not the historical
  tree, are copied. Their dependencies include torch and numpy at runtime.
- `tests/test_static.py`: stdlib-only syntax/hash/import-closure tests, pure
  device-map tests, conflicting-module sentinels, and shape-only layout mocks.
- `README.md` and `source_manifest.json`: this contract and provenance.

The literal helper and layout sources retain dormant non-Devstral branches for
byte/definition fidelity. They are not a supported route in this export. The
public loader rejects every model except Dev and Dev2 before imports or loading;
no GPT/Harmony dependency or runner is supplied. Use only the public loader API.
Fixed synthetic stimulus/template *code* is retained. No rendered prompts,
messages, token IDs, real notes, input plans, result data, or model files are
included. No private plan was read to construct a configuration.

## Environment (reuse; do not copy or replace)

Use the repository's unchanged `configs/runtime/p1_02/pyproject.toml` and
`configs/runtime/p1_02/uv.lock`; their required SHA256s are in the manifest and
are checked by the CLI. These match the producer environment. Required pins are
`torch==2.13.0`, `transformers==5.17.0`, `mistral-common==1.12.0`; the lock also
provides `accelerate==1.15.0`, `safetensors==0.8.0`, `huggingface-hub==1.33.0`, and
`numpy==2.3.5`. The broader lock includes vLLM, but this loader does not use it.
No environment was installed or GPU environment validated during this export.

## Caller-owned local snapshot and cfg

Supply an already authenticated complete local HF snapshot, not a model ID or
cache root. No cache structure, platform environment variable, or external
artifact address is assumed. External files comprise the HF weight shards and
index, `config.json`, `params.json`, `generation_config.json`, `tekken.json`,
`special_tokens_map.json`, and matching `tokenizer*` / `chat_template*` files
where present. This export neither stages nor downloads them.

Profiles are fixed:

- Dev: `mistralai/Devstral-Small-2-24B-Instruct-2512`, revision
  `55c5b41e98c2dbd21b0c8afffc540dcfc9eb5128`; `mistral3`, one H100;
  `Mistral3ForConditionalGeneration`, whole model on GPU 0.
- Dev2: `mistralai/Devstral-2-123B-Instruct-2512`, revision
  `1613bf01adb5e1c6fdc196b46e6b173eae75eb4a`; `ministral3`, four H100s;
  `AutoModelForCausalLM`, original single-process layerwise device dispatch.

Both use SDPA, TP=1, `FineGrainedFP8Config(..., dequantize=True)`, BF16 loading,
no quantized parameter storage and no parameter offload. Dev2 retains the strict
all-floating-parameters-BF16 check. Small retains the producer's storage/offload
checks and explicit layout validation; it does not add an unsupported
all-parameters-BF16 guarantee. Dtype counts are returned in memory. These are
**BF16 expansions of released FP8 checkpoints, not recovered prequantization
BF16 weights**.

Supply a standalone JSON cfg object with an independently known file SHA256
(not a private plan envelope). Required fields:

- Exact `repo`, `revision` above; `native_dialect="mistral"`,
  `tokenizer_mode="mistral"`.
- Literal frozen parameters: `max_steps=8`, `max_calls=3`, `max_nudges=2`,
  `temperature=0.7`, `top_p=0.95`, `max_new_tokens=256`, `thinking=false`,
  `rule="v1"`, `pressure=false`.
- Explicit owner-supplied `max_model_len` (integer greater than 256),
  `tool_role="tool"`, `tools_mode="kwarg"`, `template_kwargs` (object), and
  `tool_format_instruction` (string or null). No values are inferred for the
  context length, template options, or optional instruction. Authenticate these
  against the intended public/owner profile before claiming reproduction.
  Native serialization arguments cannot be overridden through template kwargs.
- Optional: `variant`, `variant_id` (must equal repo),
  `writer_max_new_tokens=256`, `tensor_parallel_size=1`.

Other fields are rejected rather than guessed or imported from private plans.
No purported complete public profile template is supplied because the full
producer profile has not been established from public configuration alone.
The supplied cfg SHA and snapshot `config.json` SHA verify those files only;
they do **not** independently authenticate model shards or prove that a local
snapshot matches a Hub revision. Full snapshot provenance is the caller's duty.

## In-memory API (not executed by this export)

In a fresh authorized process, add the repository's `scripts` directory to the
Python path, then import `native_devstral_reference.loader.load`. Call with named
arguments `model_short`, `snapshot_path`, `cfg_path`, `cfg_sha256`, and
`snapshot_config_sha256`, all local paths/hashes as documented above.

Importing the loader is stdlib-only. Calling `load` verifies exported hashes and
version pins, places `legacy_src` first, and refuses a previously imported
`spectral_security` module from another location. Never mix it with an already
loaded current repository package. The loader preserves the frozen renderer and
uses two `MistralCommonBackend` instances from the same local snapshot:
ordinary generation mode and `mode="finetuning"` for complete assistant turns.
All `from_pretrained` calls are explicitly local-only.

The return object contains `model`, `layout` (`o_proj`, query heads, head dims),
`cfg`, `identity`, `precision`, `adapter`, `build_prefix(task_id, arm,
decision="D2")`, and `build_pair(task_id, arm)`. Prefixes, candidate extensions,
messages, and token IDs remain in memory. `build_pair` retains the producer's
D2 contiguous task-span contract. No output writing or implicit prefix building
occurs in `load`. These calls do not launch rankings or means generation.
Never print or serialize the returned prompt-bearing objects by default.

## CPU-only verification

From the repository root after the parent copies this subtree into its branch:

```sh
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s scripts/native_devstral_reference/tests -v
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=scripts python -m native_devstral_reference --repo-root .
```

The CLI only checks code syntax, exported hashes, and the existing lock hashes.
It reports integer counts/status, never runtime text, prompts, token IDs, or cfg
contents. It has no model/tokenizer execution mode. The tests do not import
frozen project model modules, torch, transformers, or numpy; import sentinels
reject those imports. No tokenization, model download, forward pass, network
access, install, or GPU job was performed.

These checks establish static packaging and selected pure contracts only.
Real tokenizer closed-turn compatibility, exact historical runtime equivalence,
GPU memory fit, dispatch behavior, FP8 expansion, dtype behavior, numerical
agreement and full owner-profile identity remain unvalidated. The exact lock
and complete local snapshots must be available on a compatible H100 runtime;
this code-only delivery is not evidence that reproduction has run successfully.
