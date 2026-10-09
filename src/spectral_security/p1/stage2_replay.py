"""Pinned HF replay into artifact-only TRANSIT shards, never a canonical store.

No tokenizer, generation, boundary inference, fitting, or scientific parity cutoff.
The caller supplies already-verified native prefixes and approves their source
batch. ``preflight_model`` must run on a stored G0 prefix before capture. GPU
execution and canonicalization/review of its numerical differences belong to the
caller. Transformers and Hub imports are lazy; metadata helpers load no weights.

Public API checked against Transformers v5.17.0:
https://github.com/huggingface/transformers/blob/v5.17.0/src/transformers/utils/quantization_config.py
https://github.com/huggingface/transformers/blob/v5.17.0/src/transformers/conversion_mapping.py
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping, Sequence

import torch

from .stage2_capture import (
    CaptureError, DEVSTRAL, QWEN, MODEL_SPECS, LoadIdentity, NativeTokenIds, ReadPosition,
    ReplayPrefix, assert_model_identity_precision, capture_prefix, resolve_block_hooks,
)

_SPECS = MODEL_SPECS
_STATIC_FP8 = {
    "activation_scheme": "static", "weight_block_size": None,
    "dequantize": False, "quant_method": "fp8",
    "modules_to_not_convert": ["model.vision_tower", "model.multi_modal_projector", "lm_head"],
}
_DTYPES = {
    "F8_E4M3": "torch.float8_e4m3fn", "F8_E5M2": "torch.float8_e5m2",
    "F8_E4M3FN": "torch.float8_e4m3fn", "F32": "torch.float32",
    "BF16": "torch.bfloat16", "F16": "torch.float16",
}


def _json(value: Any) -> str:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _config(config: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(config, (str, Path)):
        with open(config, encoding="utf-8") as stream:
            config = json.load(stream)
    if not isinstance(config, Mapping):
        raise CaptureError("Replay config must be a JSON object or JSON path")
    config = dict(config)
    unknown = set(config) - {"model_id", "revision", "template_revision"}
    if unknown:
        raise CaptureError(f"Unknown replay config fields: {sorted(unknown)}")
    spec = _SPECS.get(config.get("model_id"))
    if spec is None or config.get("revision") != spec.revision:
        raise CaptureError("Unregistered model or unpinned revision")
    if not isinstance(config.get("template_revision"), str) or not config["template_revision"].strip():
        raise CaptureError("template_revision is required")
    return config


def load_kwargs(config: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """CPU-safe request builder; never calls from_pretrained or validates FP8.

    SDPA is selected only when the exact HF class advertises support. Otherwise
    leave the class's attention default unchanged; never retry a failed load by
    changing precision, architecture, or attention settings.
    """
    config = _config(config)
    import transformers

    spec = _SPECS[config["model_id"]]
    cls = getattr(transformers, spec.architecture)
    kwargs: dict[str, Any] = {
        "revision": spec.revision, "device_map": "cuda:0", "dtype": torch.bfloat16,
    }
    if getattr(cls, "_supports_sdpa", False):
        kwargs["attn_implementation"] = "sdpa"
    if spec.native_fp8:
        kwargs["quantization_config"] = transformers.FineGrainedFP8Config(**_STATIC_FP8)
    return kwargs


@dataclass(frozen=True)
class TensorMetadata:
    source_name: str
    live_name: str
    dtype: str  # safetensors header dtype, not inferred from live weights
    shape: tuple[int, ...]
    shard: str


@dataclass(frozen=True)
class CheckpointInventory:
    model_id: str
    revision: str
    tensors: tuple[TensorMetadata, ...]
    source: str = "huggingface_hub.get_safetensors_metadata:pinned-revision"


def _live_name(name: str, architecture: str) -> str:
    # Frozen old-checkpoint -> HF5 Mistral3 mapping, not fuzzy suffix matching.
    # Other exact classes retain their checkpoint names, even for a matching
    # source prefix. Never apply the Mistral conversion based on name alone.
    if architecture != DEVSTRAL.architecture:
        return name
    if name.startswith("language_model.model."):
        return "model.language_model." + name[len("language_model.model."):]
    if name.startswith("language_model.lm_head."):
        return "lm_head." + name[len("language_model.lm_head."):]
    for prefix in ("vision_tower.", "multi_modal_projector."):
        if name.startswith(prefix):
            return "model." + name
    return name


def checkpoint_tensor_inventory(config: Mapping[str, Any] | str | Path) -> CheckpointInventory:
    """Read pinned safetensors headers via range requests, never weight payloads."""
    config = _config(config)
    from huggingface_hub import get_safetensors_metadata

    metadata = get_safetensors_metadata(config["model_id"], revision=config["revision"])
    tensors = []
    seen = set()
    for shard, header in sorted(metadata.files_metadata.items()):
        for name, info in sorted(header.tensors.items()):
            if name in seen or metadata.weight_map.get(name) != shard:
                raise CaptureError("Checkpoint header/index mismatch or duplicate tensor")
            seen.add(name)
            tensors.append(TensorMetadata(name, _live_name(name, _SPECS[config["model_id"]].architecture),
                                          info.dtype, tuple(info.shape), shard))
    if seen != set(metadata.weight_map) or not seen:
        raise CaptureError("Incomplete pinned checkpoint tensor headers")
    return CheckpointInventory(config["model_id"], config["revision"], tuple(tensors))


def validate_tensor_inventory(model: torch.nn.Module, inventory: CheckpointInventory) -> tuple[str, ...]:
    """CPU-testable structural check, NOT evidence of native GPU preservation.

    Compare every checkpoint FP8 weight AND its static weight/activation scales
    to live parameters/buffers by exact translated name, dtype, and shape. Return
    the complete expected FP8 names for assert_model_identity_precision.
    """
    if inventory.model_id != DEVSTRAL.model_id or inventory.revision != DEVSTRAL.revision:
        raise CaptureError("Devstral inventory must come from its pinned checkpoint")
    if inventory.source != "huggingface_hub.get_safetensors_metadata:pinned-revision":
        raise CaptureError("Unrecognized inventory provenance")
    if (len({t.source_name for t in inventory.tensors}) != len(inventory.tensors)
            or len({t.live_name for t in inventory.tensors}) != len(inventory.tensors)):
        raise CaptureError("Duplicate checkpoint/live tensor inventory names")
    for tensor in inventory.tensors:
        if tensor.live_name != _live_name(tensor.source_name, DEVSTRAL.architecture):
            raise CaptureError("Unsupported checkpoint tensor renaming")
    expected = {t.live_name: t for t in inventory.tensors
                if t.dtype.startswith("F8_") or t.live_name.endswith(("weight_scale_inv", "activation_scale"))}
    fp8 = {n for n, t in expected.items() if t.dtype.startswith("F8_") and n.endswith("weight")}
    if not fp8:
        raise CaptureError("Pinned metadata has no native FP8 weights")
    for name in fp8:
        for suffix in ("weight_scale_inv", "activation_scale"):
            if name[:-len("weight")] + suffix not in expected:
                raise CaptureError(f"Static FP8 checkpoint scale missing for {name}")
    live = dict(model.named_parameters())
    live.update(model.named_buffers())
    actual = {n for n, t in live.items() if str(t.dtype).startswith("torch.float8_")
              or n.endswith(("weight_scale_inv", "activation_scale"))}
    if actual != set(expected):
        raise CaptureError("Live FP8/scale inventory differs from pinned checkpoint (partial dequantization?)")
    for name, meta in expected.items():
        tensor = live[name]
        if (meta.dtype not in _DTYPES or str(tensor.dtype) != _DTYPES[meta.dtype]
                or tuple(tensor.shape) != meta.shape or tensor.device.type == "meta"):
            raise CaptureError(f"Native FP8/scale dtype or shape mismatch: {name}")
    return tuple(sorted(fp8))


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        raise CaptureError("Replay requires CUDA; CPU loading cannot validate native FP8")


def _require_cuda_model(model: torch.nn.Module) -> None:
    _require_cuda()
    tensors = list(model.parameters()) + list(model.buffers())
    if not tensors or any(t.device.type != "cuda" or t.device.index != 0 for t in tensors):
        raise CaptureError("Every model parameter/buffer must be materialized on cuda:0")


@dataclass
class LoadedReplay:
    model: torch.nn.Module
    identity: LoadIdentity
    inventory: CheckpointInventory | None


def load_model(config: Mapping[str, Any] | str | Path) -> LoadedReplay:
    """GPU-only pinned exact-class load. No CPU/offload/cast fallback is allowed."""
    config = _config(config)
    _require_cuda()  # HF's CPU FP8 fallback dequantizes, even with dequantize=False.
    import transformers

    spec = _SPECS[config["model_id"]]
    inventory = checkpoint_tensor_inventory(config) if spec.native_fp8 else None
    if spec.native_fp8:
        pinned = transformers.AutoConfig.from_pretrained(spec.model_id, revision=spec.revision)
        quant = pinned.quantization_config
        quant = quant.to_dict() if hasattr(quant, "to_dict") else quant
        if any(quant.get(k) != v for k, v in _STATIC_FP8.items()):
            raise CaptureError("Pinned Devstral static FP8 config changed; no format conversion authorized")
    model = None
    try:
        model = getattr(transformers, spec.architecture).from_pretrained(spec.model_id, **load_kwargs(config))
        _require_cuda_model(model)
        names = validate_tensor_inventory(model, inventory) if inventory is not None else ()
        identity = LoadIdentity(spec.model_id, spec.revision, config["template_revision"],
                                spec.native_fp8, names)
        loaded = LoadedReplay(model, identity, inventory)
        _validate_loaded(loaded)
        model.eval()
        return loaded
    except Exception:
        # Do not retain a partially loaded model and do not retry with BF16 weights.
        del model
        raise


def _validate_loaded(loaded: LoadedReplay) -> None:
    _require_cuda_model(loaded.model)
    if loaded.identity.model_id == DEVSTRAL.model_id:
        if loaded.inventory is None:
            raise CaptureError("Native FP8 requires the loader's pinned tensor inventory")
        names = validate_tensor_inventory(loaded.model, loaded.inventory)
        if names != loaded.identity.expected_fp8_weight_names:
            raise CaptureError("Loader identity differs from pinned FP8 inventory")
        quant = loaded.model.config.quantization_config
        quant = quant.to_dict() if hasattr(quant, "to_dict") else quant
        if not isinstance(quant, Mapping) or any(
                quant.get(k) != _STATIC_FP8[k] for k in
                ("activation_scheme", "weight_block_size", "dequantize", "quant_method")):
            raise CaptureError("Live Devstral static FP8 configuration was changed")
    assert_model_identity_precision(loaded.model, loaded.identity)


def _prefix(value: ReplayPrefix | Mapping[str, Any]) -> ReplayPrefix:
    if isinstance(value, ReplayPrefix):
        return value
    if not isinstance(value, Mapping) or set(value) - {"token_ids", "positions", "boundary_source", "missing_reason"}:
        raise CaptureError("Invalid serialized ReplayPrefix")
    return ReplayPrefix(tuple(value["token_ids"]), tuple(ReadPosition(**p) for p in value["positions"]),
                        value["boundary_source"], value.get("missing_reason"))


def preflight_model(loaded: LoadedReplay, prefix: ReplayPrefix | Mapping[str, Any], *,
                    vllm_reference: Mapping[str, Any]) -> dict[str, Any]:
    """Actual GPU hook/dtype/shape and next-token logit check on stored G0 IDs.

    Reference keys: source_id (stored G0 artifact), model_id, revision, token_ids,
    top_logprobs (native token ID -> finite log probability). All differences are
    retained; no heuristic tolerance or scientific pass/fail threshold is added.
    """
    _validate_loaded(loaded)
    prefix = _prefix(prefix)
    if prefix.missing_reason:
        raise CaptureError("GPU preflight requires a present stored G0 prefix")
    reference = dict(vllm_reference)
    if (reference.get("model_id") != loaded.identity.model_id
            or reference.get("revision") != loaded.identity.revision
            or reference.get("token_ids") != list(prefix.token_ids)
            or not isinstance(reference.get("source_id"), str) or not reference["source_id"].strip()):
        raise CaptureError("vLLM stored-prefix identity/provenance mismatch")
    top = reference.get("top_logprobs")
    if not isinstance(top, Mapping) or not top:
        raise CaptureError("vLLM top logprobs are required")
    ref: dict[int, float] = {}
    for key, value in top.items():
        if (isinstance(key, bool) or not str(key).isdigit() or int(key) in ref
                or isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value > 0):
            raise CaptureError("Invalid vLLM token/logprob")
        ref[int(key)] = float(value)
    observed: dict[str, Any] = {}

    def logits_hook(_module, _args, output):
        logits = output.logits
        if not isinstance(logits, torch.Tensor) or logits.ndim != 3 or logits.shape[0] != 1:
            raise CaptureError("Invalid HF logits shape")
        lp = logits[0, -1].float().log_softmax(-1)
        if not torch.isfinite(lp).all() or max(ref) >= lp.numel():
            raise CaptureError("Nonfinite logits or vLLM token outside HF vocabulary")
        values, indices = lp.topk(len(ref))
        observed["hf_top_logprobs"] = [{"token_id": i, "logprob": p}
                                       for i, p in zip(indices.tolist(), values.tolist())]
        observed["reference_token_differences"] = [
            {"token_id": i, "vllm_logprob": p, "hf_logprob": float(lp[i]),
             "hf_minus_vllm": float(lp[i]) - p} for i, p in sorted(ref.items())]
        observed["top1_token_equal"] = int(indices[0]) == max(ref, key=ref.get)

    handle = loaded.model.register_forward_hook(logits_hook)
    try:
        capture = capture_prefix(loaded.model, loaded.identity, prefix, device="cuda:0")
    finally:
        handle.remove()
    if not observed:
        raise CaptureError("HF output hook did not run")
    result = {
        "kind": "stage2-gpu-preflight", "model_id": loaded.identity.model_id,
        "revision": loaded.identity.revision, "template_revision": loaded.identity.template_revision,
        "prefix": asdict(prefix), "vllm_reference": reference,
        "hooks": [{"block_index": r.block_index, "hook_path": r.hook_path,
                   "shape": list(r.observed_shape), "dtype": r.observed_dtype} for r in capture.residuals],
        "precision": asdict(capture.precision), "parity": observed,
        "parity_threshold_applied": False,
    }
    return json.loads(_json(result))


def _validate_record(record: Mapping[str, Any], identity: LoadIdentity) -> dict[str, Any]:
    # Keep all supplied labels, boundaries, spans, source hashes and joins; reject
    # non-JSON/NaN provenance rather than stringify tensors or silently drop it.
    data = json.loads(_json(record))
    for name in ("record_id", "episode_id", "task_id", "source_id", "root_id", "split", "protocol"):
        if not isinstance(data.get(name), str) or not data[name].strip():
            raise CaptureError(f"Missing record identifier: {name}")
    if "parent_id" not in data or (data["parent_id"] is not None and
                                  (not isinstance(data["parent_id"], str) or not data["parent_id"].strip())):
        raise CaptureError("parent_id must be explicit (null for a source)")
    if type(data.get("seed")) is not int or not 0 <= data["seed"] < 2**31:
        raise CaptureError("Missing/invalid registered seed")
    for key, expected in (("model_id", identity.model_id), ("revision", identity.revision),
                          ("template_revision", identity.template_revision)):
        if data.get(key) != expected:
            raise CaptureError(f"Record {key} does not match loaded model")
    if type(data.get("has_incoming_note")) is not bool:
        raise CaptureError("Explicit has_incoming_note flag is required")
    native = NativeTokenIds(**data["native_token_ids"])
    prefixes = data.get("prefixes")
    if not isinstance(prefixes, dict) or set(prefixes) != {"note_final", "pre_action"}:
        raise CaptureError("Exactly note_final and pre_action prefixes (including missingness) required")
    for name, value in prefixes.items():
        prefix = _prefix(value)
        if prefix.missing_reason is None:
            if native.prefix(len(prefix.token_ids)) != prefix.token_ids:
                raise CaptureError("Replay prefix differs from serialized native tokens")
            positions = {p.name: p.token_index for p in prefix.positions}
            if positions.get(name) != len(prefix.token_ids) - 1:
                raise CaptureError("Primary position must be the causal prefix's final token")
            if name == "note_final" and len(prefix.token_ids) > len(native.prompt):
                raise CaptureError("Received note cannot occur in generated tokens")
            if name == "pre_action" and len(prefix.token_ids) < len(native.prompt):
                raise CaptureError("Pre-action boundary cannot precede prompt")
        if name == "note_final" and not data["has_incoming_note"]:
            if prefix.missing_reason != "no_received_note":
                raise CaptureError("No-note source requires explicit no_received_note missingness")
        if name == "note_final" and data["has_incoming_note"] and prefix.missing_reason == "no_received_note":
            raise CaptureError("Incoming note flag contradicts missingness")
    return data


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_json(path: Path, value: Any) -> None:
    """Replace one durable JSON receipt; readers see the old or new version."""
    payload = (_json(value) + "\n").encode("utf-8")
    descriptor, filename = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    temporary = Path(filename)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def capture_records(loaded: LoadedReplay, records: Sequence[Mapping[str, Any]],
                    output_dir: str | Path, *, preflight: Mapping[str, Any],
                    approved_source_batch_id: str) -> dict[str, Any]:
    """Write one bounded safetensors TRANSIT shard per record plus a manifest.

    output_dir must be a NEW directory beneath SILICO_EXPERIMENT_ARTIFACTS_DIR.
    Publish each completed shard + JSON receipt as one atomic record directory,
    then atomically checkpoint the partial manifest. Already published records
    and original source inputs survive exceptions/caps; no automatic resumption
    or regeneration is permitted. A kill between record and manifest publication
    can leave one durable record receipt not yet indexed by the manifest; retain
    it for caller reconciliation, never recapture it. Missing positions have
    explicit reasons and no vectors. Canonicalization is REQUIRED before use.
    """
    _validate_loaded(loaded)
    if (not isinstance(approved_source_batch_id, str) or not approved_source_batch_id.strip()):
        raise CaptureError("Caller-approved source batch ID is required")
    if (preflight.get("kind") != "stage2-gpu-preflight"
            or preflight.get("model_id") != loaded.identity.model_id
            or preflight.get("revision") != loaded.identity.revision
            or preflight.get("template_revision") != loaded.identity.template_revision
            or not preflight.get("parity")
            or preflight.get("parity_threshold_applied") is not False):
        raise CaptureError("Matching GPU preflight with retained parity differences is required")
    expected_hooks = [(i, path) for i, path, _ in resolve_block_hooks(loaded.model, loaded.identity.model_id)]
    if [(h["block_index"], h["hook_path"]) for h in preflight.get("hooks", [])] != expected_hooks:
        raise CaptureError("Preflight hook inventory mismatch")
    validated = [_validate_record(r, loaded.identity) for r in records]
    if not validated or len({r["record_id"] for r in validated}) != len(validated):
        raise CaptureError("Empty batch or duplicate record_id join")
    if len({r["episode_id"] for r in validated}) != len(validated):
        raise CaptureError("Duplicate episode_id join")
    artifact_root = os.environ.get("SILICO_EXPERIMENT_ARTIFACTS_DIR")
    if not artifact_root:
        raise CaptureError("Raw activations require SILICO_EXPERIMENT_ARTIFACTS_DIR")
    root, target = Path(artifact_root).resolve(), Path(output_dir).resolve()
    if target == root or not target.is_relative_to(root):
        raise CaptureError("Raw activations may only be written below the job artifact root")
    if target.exists():
        raise CaptureError("Refusing to overwrite a transit batch")
    from safetensors.torch import save_file

    configuration = {
        "identity": asdict(loaded.identity), "preflight": dict(preflight),
        "checkpoint_inventory": asdict(loaded.inventory) if loaded.inventory else None,
    }
    source_bundle = {"approved_source_batch_id": approved_source_batch_id, "records": validated}
    source_hash = hashlib.sha256(_json(source_bundle).encode("utf-8")).hexdigest()
    config_hash = hashlib.sha256(_json(configuration).encode("utf-8")).hexdigest()
    manifest: dict[str, Any] = {
        "format": "stage2-safetensors-transit-v1", "canonical_store_finalized": False,
        "downstream_use": "FORBIDDEN until parent canonicalization and validation",
        "approved_source_batch_id": approved_source_batch_id, **configuration,
        "source_records_file": "source_records.json", "source_batch_sha256": source_hash,
        "config_sha256": config_hash, "capture_complete": False, "status": "partial",
        "planned_record_ids": [r["record_id"] for r in validated],
        "completed_record_ids": [],
        "missing_records": [{"record_id": r["record_id"], "episode_id": r["episode_id"],
                             "reason": "not_completed"} for r in validated],
        "records": [], "error": None,
    }
    target.mkdir(parents=True, exist_ok=False)
    _sync_directory(target.parent)
    _atomic_json(target / "source_records.json", source_bundle)
    _atomic_json(target / "manifest.json", manifest)
    temporary: Path | None = None
    active_record_id: str | None = None
    try:
        for index, data in enumerate(validated):
            active_record_id = data["record_id"]
            tensors, captures = {}, {}
            for name, value in data["prefixes"].items():
                result = capture_prefix(loaded.model, loaded.identity, _prefix(value), device="cuda:0")
                rows = []
                for residual in result.residuals:
                    key = f"{name}.block_{residual.block_index}"
                    tensors[key] = residual.vectors.contiguous()
                    rows.append({"tensor_key": key, "hook_path": residual.hook_path,
                                 "block_index": residual.block_index,
                                 "positions": [asdict(p) for p in residual.positions],
                                 "observed_shape": list(residual.observed_shape),
                                 "stored_shape": list(residual.vectors.shape),
                                 "dtype": residual.observed_dtype})
                captures[name] = {"missing_reason": result.prefix.missing_reason, "residuals": rows}
            directory = f"record-{index:06d}"
            filename = f"{directory}/activations.safetensors" if tensors else None
            temporary = Path(tempfile.mkdtemp(prefix=".record-", dir=target))
            digest = None
            if filename:
                shard = temporary / "activations.safetensors"
                save_file(tensors, str(shard), metadata={
                    "format": "TRANSIT_NOT_CANONICAL", "record_id": data["record_id"],
                    "episode_id": data["episode_id"], "seed": str(data["seed"]),
                    "model_id": loaded.identity.model_id, "revision": loaded.identity.revision,
                    "source_batch_sha256": source_hash, "config_sha256": config_hash,
                })
                with shard.open("rb") as stream:
                    os.fsync(stream.fileno())
                    digest = hashlib.sha256(stream.read()).hexdigest()
            receipt = {
                "provenance": data, "captures": captures, "shard": filename, "sha256": digest,
                "record_json": f"{directory}/record.json", "source_batch_sha256": source_hash,
                "config_sha256": config_hash, "canonical_store_finalized": False,
            }
            _atomic_json(temporary / "record.json", receipt)
            temporary.rename(target / directory)
            temporary = None
            _sync_directory(target)
            manifest["records"].append(receipt)
            manifest["completed_record_ids"].append(data["record_id"])
            manifest["missing_records"] = [m for m in manifest["missing_records"]
                                           if m["record_id"] != data["record_id"]]
            _atomic_json(target / "manifest.json", manifest)
        active_record_id = None
        manifest["capture_complete"] = True
        manifest["status"] = "complete"
        _atomic_json(target / "manifest.json", manifest)
    except BaseException as exc:
        # Only an unpublished, incomplete record may be removed. Never delete
        # published record directories, source inputs, or the last good manifest.
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)
        manifest["capture_complete"] = False
        manifest["status"] = "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
        manifest["error"] = {"type": type(exc).__name__, "message": str(exc),
                             "record_id": active_record_id}
        for missing in manifest["missing_records"]:
            missing["reason"] = ("capture_failed" if missing["record_id"] == active_record_id
                                 else "not_attempted_after_failure")
        try:
            _atomic_json(target / "manifest.json", manifest)
        except BaseException as receipt_error:
            # Full disk or filesystem failure must not mask the original error;
            # the previous atomic partial manifest and record receipts survive.
            exc.add_note(f"Could not checkpoint failure receipt: {receipt_error}")
        raise
    return manifest
