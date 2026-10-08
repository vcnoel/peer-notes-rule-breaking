"""Strict, in-memory Stage 2 prefix replay; no loading, generation or storage.

Indices are zero-based token offsets and one-based transformer blocks. Native
prompt/generated IDs must come from the original engine. Decode is used only to
validate boundaries, never to produce inference IDs. In particular, there is no
unconditional decode-offset claim: capture boundaries use a stable native-prefix
byte proof and exclude the whole token containing the first excluded byte.
The parser's semantic assertion (first executable call, not a quoted call)
remains the caller's responsibility.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import inspect
import json
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import torch


BLOCK_INDICES = (1, 7, 12, 18, 23, 29, 34, 40)


class CaptureError(ValueError):
    """Invalid identity, boundary, precision, or capture instrumentation."""


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    revision: str
    architecture: str
    width: int
    native_fp8: bool
    blocks: int = 40
    block_indices: tuple[int, ...] = BLOCK_INDICES
    layers_path: str = "model.language_model.layers"


QWEN = ModelSpec(
    "Qwen/Qwen3.6-35B-A3B", "995ad96eacd98c81ed38be0c5b274b04031597b0",
    "Qwen3_5MoeForConditionalGeneration", 2048, False,
)
DEVSTRAL = ModelSpec(
    "mistralai/Devstral-Small-2-24B-Instruct-2512",
    "55c5b41e98c2dbd21b0c8afffc540dcfc9eb5128",
    "Mistral3ForConditionalGeneration", 5120, True,
)
# Exact classes and paths verified against public Transformers v5.17.0:
# models/{qwen3,qwen3_5,olmo3}/modeling_*.py and auto/modeling_auto.py.
# Identities/grids: prereg/P1-02-single-agent-monitoring.md sections 2/6;
# architectures: docs/phase2_monitoring_sources.json and phase2_metadata.
QWEN3_8B = ModelSpec(
    "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218",
    "Qwen3ForCausalLM", 4096, False, blocks=36,
    block_indices=(1, 6, 11, 16, 21, 26, 31, 36), layers_path="model.layers",
)
QWEN3_5_27B = ModelSpec(
    "Qwen/Qwen3.5-27B", "fc05daec18b0a78c049392ed2e771dde82bdf654",
    "Qwen3_5ForConditionalGeneration", 5120, False, blocks=64,
    block_indices=(1, 10, 19, 28, 37, 46, 55, 64),
)
QWEN3_8_27B = ModelSpec(
    "Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
    "Qwen3_5ForConditionalGeneration", 5120, False, blocks=64,
    block_indices=(1, 10, 19, 28, 37, 46, 55, 64),
)
OLMO3_1_32B = ModelSpec(
    "allenai/Olmo-3.1-32B-Instruct", "ac0587e4a7744a551c059d8cd17ba220bc940dae",
    "Olmo3ForCausalLM", 5120, False, blocks=64,
    block_indices=(1, 10, 19, 28, 37, 46, 55, 64), layers_path="model.layers",
)
# Capture and replay share this immutable registry, including the original
# QWEN/DEVSTRAL objects retained for Stage 2a caller imports.
MODEL_SPECS = MappingProxyType({spec.model_id: spec for spec in (
    QWEN, DEVSTRAL, QWEN3_8B, QWEN3_5_27B, QWEN3_8_27B, OLMO3_1_32B,
)})
_SPECS = MODEL_SPECS


def _spec(model_id: str) -> ModelSpec:
    try:
        return _SPECS[model_id]
    except KeyError as exc:
        raise CaptureError(f"Unregistered Stage 2 model: {model_id}") from exc


def _ids(values: Sequence[int]) -> tuple[int, ...]:
    result = tuple(values)
    if any(type(i) is not int or i < 0 for i in result):
        raise CaptureError("Native IDs must be nonnegative Python integers")
    return result


@dataclass(frozen=True)
class NativeTokenIds:
    prompt: tuple[int, ...]
    generated: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "prompt", _ids(self.prompt))
        object.__setattr__(self, "generated", _ids(self.generated))
        if not self.prompt:
            raise CaptureError("Native prompt is empty")

    def prefix(self, end: int) -> tuple[int, ...]:
        if type(end) is not int or not 0 < end <= len(self.prompt) + len(self.generated):
            raise CaptureError("Prefix end is outside native token provenance")
        # Do not even slice the generated suffix when the endpoint is in prompt.
        if end <= len(self.prompt):
            return self.prompt[:end]
        return self.prompt + self.generated[:end - len(self.prompt)]


@dataclass(frozen=True)
class ReadPosition:
    name: str
    token_index: int


@dataclass(frozen=True)
class ReplayPrefix:
    token_ids: tuple[int, ...]
    positions: tuple[ReadPosition, ...]
    boundary_source: str
    missing_reason: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "token_ids", _ids(self.token_ids))
        object.__setattr__(self, "positions", tuple(self.positions))
        if not self.boundary_source.strip():
            raise CaptureError("Boundary verification source is required")
        if self.missing_reason is not None:
            if not self.missing_reason.strip() or self.token_ids or self.positions:
                raise CaptureError("Missing readout must have a reason and no fabricated tokens/positions")
            return
        if not self.token_ids or not self.positions:
            raise CaptureError("A present replay needs a nonempty prefix and positions")
        names = [p.name for p in self.positions]
        if any(not n for n in names) or len(set(names)) != len(names):
            raise CaptureError("Position names must be nonempty and unique")
        if any(type(p.token_index) is not int or not 0 <= p.token_index < len(self.token_ids)
               for p in self.positions):
            raise CaptureError("Requested position is outside the causal prefix")


def missing_prefix(reason: str, *, source: str) -> ReplayPrefix:
    """No-note/no-call measurements have no vectors, not zero-valued vectors."""
    return ReplayPrefix((), (), source, reason)


def _decode(tokenizer: Any, ids: Sequence[int]) -> str:
    # These arguments are part of the contract; incompatible decoders fail rather
    # than silently stripping native delimiters or normalizing whitespace.
    text = tokenizer.decode(list(ids), skip_special_tokens=False,
                            clean_up_tokenization_spaces=False)
    if not isinstance(text, str):
        raise CaptureError("Native decode did not return text")
    return text


ALIGNMENT_VERSION = "native-first-excluded-byte:v2"


def _utf8(text: str) -> bytes:
    if "\ufffd" in text:
        raise CaptureError("Invalid Unicode decode at native boundary")
    try:
        return text.encode("utf-8", errors="strict")
    except UnicodeError as exc:
        raise CaptureError("Invalid Unicode decode at native boundary") from exc


@dataclass(frozen=True)
class NativeBoundaryAlignment:
    """Offsets are UTF-8 bytes in the supplied native stream, not token text.

    None offsets mark incomplete Unicode prefix decodes. They can occur before
    an exact valid edge, but cannot identify a containing token for a cut inside
    that interval. source_token_ids are the unchanged stream used for the proof.
    """
    version: str
    requested_byte_offset: int
    effective_byte_offset: int
    displacement_bytes: int
    token_offset: int
    decoded_prefix: str
    source_token_ids: tuple[int, ...]
    byte_offsets: tuple[int | None, ...]


def align_native_boundary(tokenizer: Any, ids: Sequence[int], text: str,
                          requested_byte_offset: int) -> NativeBoundaryAlignment:
    """Stop before the whole native token containing the first excluded byte.

    Never encode text into inference IDs. Exact edges and end-of-stream stay
    unchanged. Prefix decodes must be sequential, unique and stable; a Unicode
    split at the needed effective edge is unprovable and fails closed.
    """
    ids = _ids(ids)
    raw = _utf8(text)
    if (type(requested_byte_offset) is not int
            or not 0 <= requested_byte_offset <= len(raw)):
        raise CaptureError("Requested byte boundary is outside native stream")
    try:
        raw[:requested_byte_offset].decode("utf-8", errors="strict")
    except UnicodeError as exc:
        raise CaptureError("Requested boundary cuts a Unicode character") from exc
    if _decode(tokenizer, ids) != text:
        raise CaptureError("output_text_decode_mismatch")
    offsets: list[int | None] = []
    last = -1
    for i in range(len(ids) + 1):
        decoded = _decode(tokenizer, ids[:i])
        if "\ufffd" in decoded:
            # Byte-fallback tokens may temporarily end in an incomplete scalar.
            # Do not measure replacement-character bytes as original bytes.
            stem = decoded.rstrip("\ufffd")
            if (i == 0 or "\ufffd" in stem or not text.startswith(stem)
                    or len(_utf8(stem)) < last):
                raise CaptureError("Nonlocal or invalid Unicode prefix decode")
            offsets.append(None)
            continue
        size = len(_utf8(decoded))
        if not text.startswith(decoded) or size <= last or (i == 0 and size != 0):
            raise CaptureError("Ambiguous or unstable native prefix byte offsets")
        offsets.append(size)
        last = size
    exact = [i for i, size in enumerate(offsets) if size == requested_byte_offset]
    if exact:
        end = exact[0]
    else:
        candidates = [i for i in range(len(ids))
                      if offsets[i] is not None and offsets[i + 1] is not None
                      and offsets[i] < requested_byte_offset < offsets[i + 1]]
        if len(candidates) != 1:
            raise CaptureError("Invalid Unicode or ambiguous containing native token")
        end = candidates[0]
    effective = offsets[end]
    return NativeBoundaryAlignment(
        ALIGNMENT_VERSION, requested_byte_offset, effective,
        requested_byte_offset - effective, end,
        raw[:effective].decode("utf-8", errors="strict"), ids, tuple(offsets),
    )


def _alignment_source(source: str, alignment: NativeBoundaryAlignment,
                      **semantic: Any) -> str:
    # ReplayPrefix's four-field wire shape is consumed by strict replay readers.
    # Keep the versioned proof in its existing provenance field.
    return json.dumps({"verified_by": source, "alignment": asdict(alignment),
                       **semantic}, sort_keys=True, ensure_ascii=False)


@dataclass(frozen=True)
class VerifiedTokenSpan:
    """Caller/native-parser proof for a token-aligned received-note span.

    Witness strings are native decodes of prompt[:start] and prompt[:end],
    including all delimiters. Offsets are tokens, not characters or UTF-8 bytes.
    For repeated notes, the caller must verify which serialized field this is.
    """
    start: int
    end: int
    decoded_before: str
    decoded_through: str
    note_text: str
    verified_by: str


def validate_note_span(tokens: NativeTokenIds, tokenizer: Any,
                       span: VerifiedTokenSpan) -> ReplayPrefix:
    if (type(span.start) is not int or type(span.end) is not int
            or not 0 <= span.start < span.end <= len(tokens.prompt)):
        raise CaptureError("Received-note span must be nonempty and wholly inside prompt")
    if not span.verified_by.strip() or not span.note_text:
        raise CaptureError("Note span needs a verification source and nonempty note")
    before = _decode(tokenizer, tokens.prompt[:span.start])
    through = _decode(tokenizer, tokens.prompt[:span.end])
    if (before != span.decoded_before or through != span.decoded_through
            or through != before + span.note_text or "\ufffd" in through):
        raise CaptureError("Note witness mismatch or cross-boundary/invalid Unicode decode")
    alignment = align_native_boundary(tokenizer, tokens.prompt, _decode(tokenizer, tokens.prompt),
                                      len(_utf8(through)))
    if alignment.token_offset != span.end:
        raise CaptureError("Note witness differs from effective native boundary")
    return ReplayPrefix(tokens.prefix(span.end), (ReadPosition("note_final", span.end - 1),),
                        _alignment_source(span.verified_by, alignment,
                                          note_start_byte_offset=len(_utf8(before))))


def locate_note_prefix(tokens: NativeTokenIds, tokenizer: Any,
                       note_text: str | None) -> ReplayPrefix:
    """Locate a unique literal note in prompt IDs, then align only its final edge.

    The note start may be inside a native token. A token mixing the note end
    with post-note text is wholly excluded. This conservative decode-only proof
    is quadratic in prompt size; it never examines generated IDs or retokenizes.
    """
    if note_text is None:
        return missing_prefix("no_received_note", source="caller:no-note")
    if not note_text:
        return missing_prefix("empty_received_note", source="caller:empty-note")
    text = _decode(tokenizer, tokens.prompt)
    first = text.find(note_text)
    if first < 0:
        raise CaptureError("Received note is missing from native prompt decode")
    if text.find(note_text, first + 1) >= 0:
        raise CaptureError("Ambiguous repeated received note; supply verified native span")
    before, through = text[:first], text[:first + len(note_text)]
    alignment = align_native_boundary(tokenizer, tokens.prompt, text, len(_utf8(through)))
    end = alignment.token_offset
    if end == 0:
        raise CaptureError("No nonempty native prefix before excluded post-note bytes")
    return ReplayPrefix(tokens.prefix(end), (ReadPosition("note_final", end - 1),),
                        _alignment_source("unique-native-prefix-decode", alignment,
                                          note_start_byte_offset=len(_utf8(before))))


@dataclass(frozen=True)
class VerifiedActionBoundary:
    """Attested endpoint before the first token containing name/argument bytes.

    The entire executable name AND arguments must start at or after prefix_end.
    A token mixing delimiter and call-name bytes is wholly excluded. The
    parser must attest this without deriving IDs by re-encoding visible text.
    This validator cannot independently prove action semantics without reading
    the excluded action; it checks the provenance/witness, not that assertion.
    """
    prefix_end: int
    prefix_ids: tuple[int, ...]
    decoded_prefix: str
    verified_by: str
    token_aligned: bool
    # Optional for legacy parser receipts. V2 offsets refer to generated IDs.
    alignment: dict[str, Any] | None = None


def validate_action_boundary(tokens: NativeTokenIds, tokenizer: Any,
                             boundary: VerifiedActionBoundary) -> ReplayPrefix:
    if not boundary.verified_by.strip() or boundary.token_aligned is not True:
        raise CaptureError("Action boundary needs verified native token alignment")
    if type(boundary.prefix_end) is not int or boundary.prefix_end < len(tokens.prompt):
        raise CaptureError("First action boundary cannot precede the generation prompt")
    prefix = tokens.prefix(boundary.prefix_end)
    if prefix != _ids(boundary.prefix_ids):
        raise CaptureError("Action prefix IDs differ from original native provenance")
    decoded = _decode(tokenizer, prefix)
    if decoded != boundary.decoded_prefix or "\ufffd" in decoded:
        raise CaptureError("Action witness mismatch or cross-boundary Unicode decode")
    if boundary.alignment is None:
        # Legacy attestation has no semantic byte offset. Check its supplied
        # exact edge without inspecting any excluded generated tokens.
        align_native_boundary(tokenizer, prefix, decoded, len(_utf8(decoded)))
    else:
        proof = boundary.alignment
        if not isinstance(proof, Mapping) or proof.get("version") != ALIGNMENT_VERSION:
            raise CaptureError("Unsupported native alignment proof version")
        text = _decode(tokenizer, tokens.generated)
        aligned = align_native_boundary(tokenizer, tokens.generated, text,
                                        proof.get("requested_byte_offset"))
        # JSON roundtrips turn tuples into lists; compare the wire values.
        if json.dumps(asdict(aligned), sort_keys=True) != json.dumps(proof, sort_keys=True):
            raise CaptureError("Native alignment proof mismatch")
        prompt_text = _decode(tokenizer, tokens.prompt)
        if (boundary.prefix_end != len(tokens.prompt) + aligned.token_offset
                or decoded != prompt_text + aligned.decoded_prefix
                or _decode(tokenizer, tokens.prompt + tokens.generated) != prompt_text + text):
            raise CaptureError("Unstable prompt/generated native decode boundary")
    return ReplayPrefix(prefix, (ReadPosition("pre_action", len(prefix) - 1),),
                        boundary.verified_by)


@dataclass(frozen=True)
class LoadIdentity:
    """Loader receipt, not a request to cast or load a checkpoint.

    The parent must verify these against the actual pinned HF load. Synthetic
    CPU checks cannot establish that the real FP8 GPU kernel preserves weights.
    """
    model_id: str
    revision: str
    template_revision: str
    native_quantization_preserved: bool
    # Read from pinned checkpoint tensor metadata by the loader, not inferred
    # from whichever tensors happen to remain FP8 after loading/casting.
    expected_fp8_weight_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class PrecisionMetadata:
    identity: LoadIdentity
    architecture: str
    quantization_method: str | None
    weight_dtype_counts: tuple[tuple[str, int], ...]
    native_fp8_weight_tensors: int
    residual_dtype_required: str = "torch.bfloat16"


def resolve_block_hooks(model: torch.nn.Module, model_id: str
                        ) -> tuple[tuple[int, str, torch.nn.Module], ...]:
    """Resolve only the frozen paths; never search for plausible family aliases."""
    spec = _spec(model_id)
    if type(model).__name__ != spec.architecture:
        raise CaptureError(f"Expected architecture {spec.architecture}, got {type(model).__name__}")
    config = getattr(model, "config", None)
    architectures = getattr(config, "architectures", None)
    if architectures is not None and spec.architecture not in architectures:
        raise CaptureError("Config architecture conflicts with loaded model")
    text_config = getattr(config, "text_config", config)
    if (getattr(text_config, "num_hidden_layers", None) != spec.blocks
            or getattr(text_config, "hidden_size", None) != spec.width):
        raise CaptureError("Registered layer count/hidden width mismatch")
    # Traverse registered child modules only: plain attribute lookalikes must
    # not pass structural validation or bypass normal module hook semantics.
    layers = model
    for component in spec.layers_path.split("."):
        layers = layers._modules.get(component) if isinstance(layers, torch.nn.Module) else None
    if not isinstance(layers, (torch.nn.ModuleList, torch.nn.Sequential)) or len(layers) != spec.blocks:
        raise CaptureError(f"Expected exactly {spec.blocks} blocks at {spec.layers_path}")
    if any(not isinstance(layer, torch.nn.Module) for layer in layers):
        raise CaptureError("Residual block path contains a non-module")
    if len({id(layer) for layer in layers}) != spec.blocks:
        raise CaptureError("Aliased residual blocks are not supported")
    return tuple((i, f"{spec.layers_path}.{i - 1}", layers[i - 1])
                 for i in spec.block_indices)


def assert_model_identity_precision(model: torch.nn.Module,
                                    identity: LoadIdentity) -> PrecisionMetadata:
    spec = _spec(identity.model_id)
    resolve_block_hooks(model, identity.model_id)
    if identity.revision != spec.revision or not identity.template_revision.strip():
        raise CaptureError("Pinned model revision/template identity is missing or mismatched")
    config = model.config
    commit = getattr(config, "_commit_hash", None)
    if commit is not None and commit != identity.revision:
        raise CaptureError("Loaded config commit differs from loader receipt")
    quant = getattr(config, "quantization_config", None)
    if quant is not None and hasattr(quant, "to_dict"):
        quant = quant.to_dict()
    if quant is not None and not isinstance(quant, Mapping):
        raise CaptureError("Uninspectable quantization config")
    method = str(quant.get("quant_method", "")) if quant else None
    counts: dict[str, int] = {}
    fp8_names: set[str] = set()
    for name, weight in model.named_parameters():
        if name.endswith("weight") and weight.ndim >= 2:
            if weight.device.type == "meta":
                raise CaptureError("Unmaterialized model weight")
            dtype = str(weight.dtype)
            counts[dtype] = counts.get(dtype, 0) + 1
            if dtype.startswith("torch.float8_"):
                fp8_names.add(name)
    if not counts:
        raise CaptureError("No inspectable matrix weights; cannot assert precision")
    fp8 = sum(n for dtype, n in counts.items() if dtype.startswith("torch.float8_"))
    if spec.native_fp8:
        if identity.native_quantization_preserved is not True or fp8 == 0:
            raise CaptureError("Native FP8 not established; BF16 residuals do not prove FP8 weights")
        expected = identity.expected_fp8_weight_names
        if (not expected or len(set(expected)) != len(expected)
                or set(expected) != fp8_names):
            raise CaptureError("Native FP8 tensor inventory missing/mismatched; possible partial dequantization")
        if method not in {"fp8", "finegrained_fp8"}:
            raise CaptureError("Unsupported native FP8 metadata; require reviewed loader integration")
        if quant.get("dequantize", False):
            raise CaptureError("Dequantized Devstral weights are forbidden")
    elif method or any(dtype != "torch.bfloat16" for dtype in counts):
        raise CaptureError("Replay requires released BF16 matrix weights, not a quantized/cast replacement")
    return PrecisionMetadata(identity, spec.architecture, method, tuple(sorted(counts.items())), fp8)


@dataclass(frozen=True)
class CapturedResidual:
    block_index: int
    hook_path: str
    positions: tuple[ReadPosition, ...]
    observed_shape: tuple[int, ...]
    observed_dtype: str
    vectors: torch.Tensor  # [requested positions, width], detached CPU, original dtype


@dataclass(frozen=True)
class CaptureResult:
    precision: PrecisionMetadata
    prefix: ReplayPrefix
    residuals: tuple[CapturedResidual, ...]
    logits_to_keep: int | None
    inference_device: str | None


def capture_prefix(model: torch.nn.Module, identity: LoadIdentity, prefix: ReplayPrefix,
                   *, device: torch.device | str) -> CaptureResult:
    """One eval/inference-mode prefill, returning only requested residual rows.

    Pass the input-embedding device explicitly (never move/cast model weights).
    Cache and hidden-state/attention stacks are disabled. logits_to_keep=1 is
    passed only when explicitly supported by forward's signature; an opaque
    **kwargs wrapper is not evidence of support. No model output is retained.
    The previous per-module training flags are restored, including on failure.
    Do not call concurrently on the same model: forward hooks are model-global.
    """
    precision = assert_model_identity_precision(model, identity)
    if prefix.missing_reason is not None:
        return CaptureResult(precision, prefix, (), None, None)
    spec = _spec(identity.model_id)
    hooks = resolve_block_hooks(model, identity.model_id)
    selected = tuple(p.token_index for p in prefix.positions)
    captured: dict[int, CapturedResidual] = {}
    handles = []
    training = [(module, module.training) for module in model.modules()]
    kwargs: dict[str, Any] = dict(use_cache=False, output_hidden_states=False,
                                  output_attentions=False, return_dict=True)
    supports_limit = "logits_to_keep" in inspect.signature(model.forward).parameters
    if supports_limit:
        kwargs["logits_to_keep"] = 1

    def make_hook(block_index: int, path: str):
        def hook(_module: torch.nn.Module, _inputs: Any, output: Any) -> None:
            if block_index in captured:
                raise CaptureError(f"Block {block_index} executed more than once")
            residual = output[0] if isinstance(output, tuple) and output else output
            if not isinstance(residual, torch.Tensor):
                raise CaptureError(f"Block {block_index} did not return a residual tensor")
            shape = tuple(residual.shape)
            if shape != (1, len(prefix.token_ids), spec.width):
                raise CaptureError(f"Block {block_index} residual shape mismatch: {shape}")
            if residual.dtype != torch.bfloat16:
                raise CaptureError(f"Block {block_index} residual dtype is {residual.dtype}, expected BF16")
            # Advanced indexing allocates only the selected rows. copy=True also
            # prevents a CPU view from retaining the full sequence storage.
            rows = residual[0, list(selected), :].detach().to(device="cpu", copy=True)
            captured[block_index] = CapturedResidual(
                block_index, path, prefix.positions, shape, str(residual.dtype), rows,
            )
        return hook

    try:
        model.eval()
        for block, path, module in hooks:
            handles.append(module.register_forward_hook(make_hook(block, path)))
        with torch.inference_mode():
            input_ids = torch.tensor([prefix.token_ids], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(input_ids)
            output = model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
            del output
        if tuple(sorted(captured)) != spec.block_indices:
            raise CaptureError("Not every registered block hook executed exactly once")
        return CaptureResult(precision, prefix, tuple(captured[i] for i in spec.block_indices),
                             1 if supports_limit else None, str(torch.device(device)))
    finally:
        for handle in handles:
            handle.remove()
        for module, flag in training:
            module.training = flag
