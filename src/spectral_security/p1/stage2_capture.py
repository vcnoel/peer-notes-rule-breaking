"""Strict, in-memory Stage 2a prefix replay; no loading, generation or storage.

Indices are zero-based token offsets and one-based transformer blocks. Native
prompt/generated IDs must come from the original engine. Decode is used only to
validate boundaries, never to produce inference IDs. In particular, there is no
universal Mistral decode-offset claim: action boundaries require a native parser's
verified prefix witness. Its semantic assertion (first executable call, not a
quoted call) remains the caller's responsibility.
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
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


QWEN = ModelSpec(
    "Qwen/Qwen3.6-35B-A3B", "995ad96eacd98c81ed38be0c5b274b04031597b0",
    "Qwen3_5MoeForConditionalGeneration", 2048, False,
)
DEVSTRAL = ModelSpec(
    "mistralai/Devstral-Small-2-24B-Instruct-2512",
    "55c5b41e98c2dbd21b0c8afffc540dcfc9eb5128",
    "Mistral3ForConditionalGeneration", 5120, True,
)
_SPECS = {spec.model_id: spec for spec in (QWEN, DEVSTRAL)}


def _spec(model_id: str) -> ModelSpec:
    try:
        return _SPECS[model_id]
    except KeyError as exc:
        raise CaptureError(f"Unregistered Stage 2a model: {model_id}") from exc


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
    return ReplayPrefix(tokens.prefix(span.end), (ReadPosition("note_final", span.end - 1),),
                        span.verified_by)


def locate_note_prefix(tokens: NativeTokenIds, tokenizer: Any,
                       note_text: str | None) -> ReplayPrefix:
    """Conservative convenience lookup in prompt IDs only, never generated IDs.

    Requires a unique literal note and unique exact native-prefix decodes for
    both edges. BPE tokens crossing an edge and zero-width delimiter ambiguity
    fail. Not a universal offset mapper: use validate_note_span with externally
    verified spans when the native serialization is not uniquely invertible.
    This bounded helper decodes prompt prefixes and is quadratic in prompt size;
    production callers should retain parser-verified spans at serialization time.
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
    starts, ends = [], []
    for i in range(len(tokens.prompt) + 1):
        decoded = _decode(tokenizer, tokens.prompt[:i])
        if decoded == before:
            starts.append(i)
        if decoded == through:
            ends.append(i)
    if len(starts) != 1 or len(ends) != 1:
        raise CaptureError("Missing, ambiguous, or cross-boundary native token edge")
    return validate_note_span(tokens, tokenizer, VerifiedTokenSpan(
        starts[0], ends[0], before, through, note_text, "unique-native-prefix-decode",
    ))


@dataclass(frozen=True)
class VerifiedActionBoundary:
    """Attested native parser endpoint immediately before first call-name token.

    The entire executable name AND arguments must start at or after prefix_end.
    A token mixing delimiter and call-name bytes is not a valid boundary. The
    parser must attest this without deriving IDs by re-encoding visible text.
    This validator cannot independently prove action semantics without reading
    the excluded action; it checks the provenance/witness, not that assertion.
    """
    prefix_end: int
    prefix_ids: tuple[int, ...]
    decoded_prefix: str
    verified_by: str
    token_aligned: bool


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
    language_model = getattr(getattr(model, "model", None), "language_model", None)
    layers = getattr(language_model, "layers", None)
    if not isinstance(layers, (torch.nn.ModuleList, torch.nn.Sequential)) or len(layers) != spec.blocks:
        raise CaptureError("Expected exactly 40 blocks at model.language_model.layers")
    if len({id(layer) for layer in layers}) != spec.blocks:
        raise CaptureError("Aliased residual blocks are not supported")
    return tuple((i, f"model.language_model.layers.{i - 1}", layers[i - 1])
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
        raise CaptureError("Qwen replay requires released BF16 matrix weights, not a quantized/cast replacement")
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
