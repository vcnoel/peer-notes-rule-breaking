"""Bounded native eager-attention capture; no loading, token mapping or features.

The caller authenticates note nodes and verifies NativeAttentionAPI on the pinned
runtime. This module deliberately does not infer Q/K semantics or switch kernels.
Calls on the same model must be serialized. A writer sees provisional per-layer
records: commit its transaction only after capture_attention returns successfully.
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Callable, Sequence

import torch

from spectral_security.p1.stage2_capture import (
    CaptureError, DEVSTRAL, QWEN, LoadIdentity, PrecisionMetadata,
    assert_model_identity_precision,
)


class CapabilityGap(CaptureError):
    """The loaded native attention API has not been established/supported."""


@dataclass(frozen=True)
class NativeAttentionAPI:
    """Caller-reviewed ABI: self_attn returns (output, normalized_weights).

    Verified weights are pre-dropout, per-head [1,H,T,T] over the original causal
    prefix, returned in eager mode even with output_attentions=False. The caller
    must verify replacing the second tuple member with None is safe downstream.
    This receipt is evidence supplied by integration, not automatic API discovery.
    """
    model_id: str
    revision: str
    module_class: str  # fully qualified Python class name
    verified_by: str  # runtime probe/source-version evidence, never an empty claim


@dataclass(frozen=True)
class NoteNodes:
    name: str
    indices: tuple[int, ...]
    verified_by: str


@dataclass(frozen=True)
class LayerPlan:
    full: tuple[int, ...]  # one-based block indices
    primary: tuple[int, ...]
    upper_half: tuple[int, ...]
    selected: tuple[int, ...]


@dataclass(frozen=True)
class Readout:
    note: str
    boundary: str
    boundary_index: int
    nodes: tuple[int, ...]
    block_index: int
    hook_path: str
    attention: torch.Tensor  # CPU [heads,nodes,nodes], not renormalized
    residual: torch.Tensor  # CPU [nodes,width], post-block
    verified_by: str


@dataclass(frozen=True)
class AttentionCapture:
    precision: PrecisionMetadata
    plan: LayerPlan
    records: tuple[Readout, ...]  # empty when writer owns storage
    records_written: int
    prefix_length: int
    api: NativeAttentionAPI


def _spec(identity):
    for spec in (DEVSTRAL, QWEN):
        if identity.model_id == spec.model_id:
            return spec
    raise CaptureError("Track 4 supports only registered Devstral-Small-2 and Qwen3.6")


def resolve_layer_plan(model, identity: LoadIdentity, *, all_full: bool = True) -> LayerPlan:
    """Config-defined full attention; deterministic endpoint-inclusive primary grid."""
    spec = _spec(identity)
    # Also checks pinned architecture, native precision, count, width and path.
    assert_model_identity_precision(model, identity)
    config = getattr(model.config, "text_config", model.config)
    types = getattr(config, "layer_types", None)
    if types is None:
        if spec == QWEN:
            raise CapabilityGap("Qwen pinned text_config.layer_types is required")
        # Registered Mistral text architecture is dense full attention, provided
        # no sliding window is configured. Never relabel windowed blocks as full.
        if getattr(config, "sliding_window", None) is not None:
            raise CapabilityGap("Windowed Devstral attention is not full-prefix attention")
        full = tuple(range(1, spec.blocks + 1))
    else:
        if (not isinstance(types, (list, tuple)) or len(types) != spec.blocks
                or any(t not in {"full_attention", "linear_attention"} for t in types)):
            raise CapabilityGap("Unsupported pinned config layer_types")
        if spec == DEVSTRAL and any(t != "full_attention" for t in types):
            raise CapabilityGap("Unexpected non-full Devstral block")
        full = tuple(i + 1 for i, t in enumerate(types) if t == "full_attention")
        if getattr(config, "sliding_window", None) is not None:
            raise CapabilityGap("Sliding-window config requires reviewed full-prefix support")
    if not full:
        raise CapabilityGap("No config-defined full-attention blocks")
    count = min(8, len(full))
    primary = (full[0],) if count == 1 else tuple(
        full[(i * (len(full) - 1)) // (count - 1)] for i in range(count))
    # Odd counts retain ceil(n/2) upper eligible blocks, fixed before extraction.
    upper = full[len(full) // 2:]
    return LayerPlan(full, primary, upper, full if all_full else primary)


def capture_attention(
    model: torch.nn.Module,
    identity: LoadIdentity,
    token_ids: Sequence[int],
    notes: Sequence[NoteNodes],
    pre_action_index: int,
    *,
    device: str | torch.device,
    api: NativeAttentionAPI | None = None,
    all_full: bool = True,
    writer: Callable[[Readout], None] | None = None,
) -> AttentionCapture:
    """One prefill ending at pre_action_index; separate note/pre-action readouts.

    Input IDs must already be the exact causal prefix (no suffix is accepted).
    Two notes stay separate even if their native spans overlap. Short/missing or
    invalid spans raise CaptureError with evidence; no synthetic zeros are made.
    Full attention exists transiently only inside each eager layer. Hooks copy
    selected subgraphs to CPU and strip the weight output before the block returns.
    Full model stacks/cache are disabled. GPU memory still includes one O(H*T*T)
    eager matrix; native long-prefix feasibility must be checked by the parent.
    """
    spec = _spec(identity)
    precision = assert_model_identity_precision(model, identity)
    ids = tuple(token_ids)
    notes = tuple(notes)
    if (not ids or any(type(i) is not int or i < 0 for i in ids)
            or type(pre_action_index) is not int or pre_action_index != len(ids) - 1):
        raise CaptureError("IDs must be native nonnegative integers ending exactly at pre-action")
    if not 1 <= len(notes) <= 2:
        raise CaptureError("Expected one or two authenticated notes; missing spans are not zeros")
    if len({n.name for n in notes}) != len(notes):
        raise CaptureError("Note names must be unique")
    selections = []
    for note in notes:
        nodes = tuple(note.indices)
        if (not note.name.strip() or not note.verified_by.strip() or len(nodes) < 2
                or any(type(i) is not int or not 0 <= i <= pre_action_index for i in nodes)
                or tuple(sorted(set(nodes))) != nodes):
            raise CaptureError(f"Invalid/short/unverified native span: {note.name!r}")
        selections.append((note, "note", nodes[-1], nodes))
        selections.append((note, "pre_action", pre_action_index,
                           tuple(sorted(set(nodes + (pre_action_index,))))))
    if (api is None or api.model_id != identity.model_id or api.revision != identity.revision
            or not api.module_class.strip() or not api.verified_by.strip()):
        raise CapabilityGap("Runtime-verified native eager tuple-output API receipt required")
    plan = resolve_layer_plan(model, identity, all_full=all_full)
    layers = model.get_submodule(spec.layers_path)
    modules = []
    for index in plan.selected:
        block = layers[index - 1]
        attention = block._modules.get("self_attn")
        if attention is None:
            raise CapabilityGap(f"Missing registered full-attention self_attn at block {index}")
        cls = type(attention)
        if f"{cls.__module__}.{cls.__qualname__}" != api.module_class:
            raise CapabilityGap(f"Native attention class mismatch at block {index}")
        if getattr(getattr(attention, "config", None), "_attn_implementation", None) != "eager":
            raise CapabilityGap(f"Native eager attention not configured at block {index}")
        modules.append((index, block, attention))
    if len({id(a) for _, _, a in modules}) != len(modules):
        raise CapabilityGap("Aliased full-attention modules")
    handles, records = [], []
    pending, seen, completed = {}, set(), set()
    written = 0
    training = [(m, m.training) for m in model.modules()]

    def attention_hook(index):
        def hook(module, inputs, output):
            if index in seen:
                raise CaptureError(f"Attention block {index} executed twice")
            seen.add(index)
            if not isinstance(output, tuple) or len(output) != 2:
                raise CapabilityGap(f"Native attention tuple ABI mismatch at block {index}")
            weights = output[1]
            if (not isinstance(weights, torch.Tensor) or weights.ndim != 4
                    or weights.shape[0] != 1 or weights.shape[1] < 1
                    or tuple(weights.shape[2:]) != (len(ids), len(ids))
                    or not weights.is_floating_point()):
                raise CapabilityGap(f"Missing native [1,H,T,T] attention at block {index}")
            crops = []
            # Inspect only selected rows, one at a time, never allocate T*T masks.
            for q in sorted({q for _, _, _, nodes in selections for q in nodes}):
                row = weights[0, :, q, :]
                if not torch.isfinite(row).all() or (row < 0).any():
                    raise CaptureError(f"Nonfinite/negative attention at block {index}, row {q}")
                if torch.count_nonzero(row[:, q + 1:]):
                    raise CaptureError(f"Noncausal attention at block {index}, row {q}")
                if not torch.allclose(row.float().sum(-1), torch.ones(row.shape[0], device=row.device),
                                      rtol=0.01, atol=0.01):
                    raise CaptureError(f"Unnormalized native attention at block {index}, row {q}")
            for _, _, _, nodes in selections:
                # Paired advanced indexing allocates H*N*N, not H*N*T.
                idx = torch.tensor(nodes, device=weights.device)
                crop = weights[0, :, idx[:, None], idx[None, :]]
                crops.append(crop.detach().to(device="cpu", copy=True))
            pending[index] = crops
            return (output[0], None)
        return hook

    def residual_hook(index):
        def hook(module, inputs, output):
            nonlocal written
            if index in completed or index not in pending:
                raise CaptureError(f"Missing/repeated attention-residual pair at block {index}")
            residual = output[0] if isinstance(output, tuple) and output else output
            if (not isinstance(residual, torch.Tensor)
                    or tuple(residual.shape) != (1, len(ids), spec.width)
                    or residual.dtype != torch.bfloat16):
                raise CaptureError(f"Native BF16 post-block residual mismatch at block {index}")
            crops = pending.pop(index)
            for (note, boundary, endpoint, nodes), crop in zip(selections, crops):
                rows = residual[0, list(nodes), :].detach().to(device="cpu", copy=True)
                if not torch.isfinite(rows).all():
                    raise CaptureError(f"Nonfinite residual at block {index}, note {note.name}")
                record = Readout(note.name, boundary, endpoint, nodes, index,
                                 f"{spec.layers_path}.{index - 1}", crop, rows, note.verified_by)
                if writer is None:
                    records.append(record)
                else:
                    writer(record)
                written += 1
            completed.add(index)
        return hook

    kwargs = dict(use_cache=False, output_hidden_states=False, output_attentions=False, return_dict=True)
    if "logits_to_keep" in inspect.signature(model.forward).parameters:
        kwargs["logits_to_keep"] = 1
    try:
        model.eval()
        for index, block, attention in modules:
            handles.append(attention.register_forward_hook(attention_hook(index)))
            handles.append(block.register_forward_hook(residual_hook(index)))
        with torch.inference_mode():
            inputs = torch.tensor([ids], device=device, dtype=torch.long)
            output = model(input_ids=inputs, attention_mask=torch.ones_like(inputs), **kwargs)
            del output
        if completed != set(plan.selected) or pending:
            raise CaptureError("Not all selected attention/residual hooks executed")
        if assert_model_identity_precision(model, identity) != precision:
            raise CaptureError("Native model precision identity changed during capture")
        return AttentionCapture(precision, plan, tuple(records), written, len(ids), api)
    finally:
        for handle in handles:
            handle.remove()
        for module, flag in training:
            module.training = flag
