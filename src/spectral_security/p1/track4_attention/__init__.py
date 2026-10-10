"""Track 4 native attention capture; callers own provenance and persistence."""
from .capture import (
    AttentionCapture, CapabilityGap, LayerPlan, NativeAttentionAPI, NoteNodes,
    Readout, capture_attention, resolve_layer_plan,
)

__all__ = [
    "AttentionCapture", "CapabilityGap", "LayerPlan", "NativeAttentionAPI", "NoteNodes",
    "Readout", "capture_attention", "resolve_layer_plan",
]
