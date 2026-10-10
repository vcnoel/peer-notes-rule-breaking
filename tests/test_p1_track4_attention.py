"""Synthetic CPU tests only: no checkpoint, tokenizer, network or model loading."""
from types import SimpleNamespace

import pytest
import torch

from spectral_security.p1.stage2_capture import CaptureError, DEVSTRAL, QWEN, LoadIdentity
from spectral_security.p1.track4_attention.capture import (
    CapabilityGap, NativeAttentionAPI, NoteNodes, capture_attention, resolve_layer_plan,
)


class NativeAttention(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.fault = None

    def forward(self, hidden):
        n = hidden.shape[1]
        causal = torch.ones(n, n).tril()
        weights = (causal / causal.sum(-1, keepdim=True))[None, None].repeat(1, 2, 1, 1)
        if self.fault == "future":
            weights[0, :, 1, 2] = 0.1
        elif self.fault == "nan":
            weights[0, :, 1, 0] = float("nan")
        elif self.fault == "negative":
            weights[0, :, 1, 0] = -1
        elif self.fault == "unnormalized":
            weights *= 2
        elif self.fault == "missing":
            weights = None
        elif self.fault == "shape":
            weights = weights[..., :-1]
        elif self.fault == "crash":
            raise RuntimeError("native failure")
        return hidden, weights


class Block(torch.nn.Module):
    def __init__(self, config, full):
        super().__init__()
        if full:
            self.self_attn = NativeAttention(config)
        self.fault = None
        self.was_stripped = None

    def forward(self, hidden):
        if hasattr(self, "self_attn"):
            hidden, weights = self.self_attn(hidden)
            self.was_stripped = weights is None
        out = hidden + 1
        if self.fault == "nan":
            out[0, 1, 0] = float("nan")
        return out


class SyntheticModel(torch.nn.Module):
    def __init__(self, spec):
        super().__init__()
        text = SimpleNamespace(num_hidden_layers=spec.blocks, hidden_size=spec.width,
                               _attn_implementation="eager", sliding_window=None)
        if spec == QWEN:
            text.layer_types = ["full_attention" if i % 4 == 3 else "linear_attention"
                                for i in range(spec.blocks)]
        self.config = SimpleNamespace(text_config=text, architectures=[spec.architecture],
                                      _commit_hash=spec.revision)
        dtype = torch.bfloat16
        if spec == DEVSTRAL:
            dtype = torch.float8_e4m3fn
            self.config.quantization_config = {"quant_method": "fp8", "dequantize": False}
        self.weight = torch.nn.Parameter(torch.zeros(2, 2, dtype=dtype), requires_grad=False)
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.layers = torch.nn.ModuleList([
            Block(text, spec == DEVSTRAL or text.layer_types[i] == "full_attention")
            for i in range(spec.blocks)])
        self.calls = 0
        self.skip_last = False

    def forward(self, input_ids, attention_mask, use_cache, output_hidden_states,
                output_attentions, return_dict, logits_to_keep=0):
        assert not use_cache and not output_hidden_states and not output_attentions
        assert return_dict and logits_to_keep == 1
        assert attention_mask.eq(1).all()
        assert not self.training and not torch.is_grad_enabled()
        self.calls += 1
        self.last_ids = input_ids.clone()
        hidden = input_ids[:, :, None].expand(-1, -1, self.config.text_config.hidden_size).to(torch.bfloat16)
        blocks = self.model.language_model.layers
        for block in blocks[:-1] if self.skip_last else blocks:
            hidden = block(hidden)
        return {"logits": hidden[:, -1:, :2]}


def fixture(spec=QWEN):
    cls = type(spec.architecture, (SyntheticModel,), {})
    model = cls(spec)
    identity = LoadIdentity(spec.model_id, spec.revision, "native-template", spec.native_fp8,
                            ("weight",) if spec.native_fp8 else ())
    api = NativeAttentionAPI(spec.model_id, spec.revision,
                             f"{NativeAttention.__module__}.{NativeAttention.__qualname__}",
                             "synthetic tuple ABI probe")
    return model, identity, api


def run(model, identity, api, **kwargs):
    return capture_attention(model, identity, (10, 11, 12, 13, 14, 15, 16),
                             (NoteNodes("first", (1, 2), "parent native proof"),
                              NoteNodes("second", (3, 4), "second native proof")),
                             6, device="cpu", api=api, **kwargs)


@pytest.mark.parametrize("spec", [QWEN, DEVSTRAL])
def test_one_prefill_two_notes_original_normalization_and_residuals(spec):
    model, identity, api = fixture(spec)
    model.model.language_model.layers[0].eval()  # mixed flags must survive
    before = [m.training for m in model.modules()]
    result = run(model, identity, api)
    assert result.records_written == len(result.plan.full) * 4
    assert result.plan.selected == result.plan.full
    assert len(result.plan.primary) == 8
    assert model.calls == 1
    assert model.last_ids.tolist() == [[10, 11, 12, 13, 14, 15, 16]]
    assert before == [m.training for m in model.modules()]
    for record in result.records:
        assert record.attention.shape == (2, len(record.nodes), len(record.nodes))
        assert record.residual.shape == (len(record.nodes), spec.width)
        assert record.attention.device.type == record.residual.device.type == "cpu"
        assert not record.attention.requires_grad and not record.residual.requires_grad
        assert record.attention.untyped_storage().nbytes() == record.attention.numel() * 4
        for i, q in enumerate(record.nodes):
            for j, k in enumerate(record.nodes):
                expected = 1 / (q + 1) if k <= q else 0
                assert record.attention[0, i, j].item() == pytest.approx(expected)
            assert record.residual[i].eq(10 + q + record.block_index).all()
        assert record.attention.sum(-1).max() < 1  # omitted prefix mass retained
        assert max(record.nodes) == record.boundary_index
        assert model.model.language_model.layers[record.block_index - 1].was_stripped
    assert {r.note for r in result.records} == {"first", "second"}
    assert not any(m._forward_hooks for m in model.modules())


def test_config_grid_linear_exclusion_and_writer():
    model, identity, api = fixture()
    plan = resolve_layer_plan(model, identity)
    assert plan.full == tuple(range(4, 41, 4))
    assert plan.primary == (4, 8, 12, 16, 24, 28, 32, 40)
    assert plan.upper_half == (24, 28, 32, 36, 40)
    records = []
    result = run(model, identity, api, all_full=False, writer=records.append)
    assert result.records == () and result.records_written == 32
    assert {r.block_index for r in records} == set(plan.primary)


@pytest.mark.parametrize("fault,error", [
    ("future", "Noncausal"), ("nan", "Nonfinite"), ("negative", "negative"),
    ("unnormalized", "Unnormalized"), ("missing", "Missing native"), ("shape", "Missing native"),
    ("crash", "native failure"),
])
def test_attention_failures_restore_hooks_and_flags(fault, error):
    model, identity, api = fixture()
    model.model.language_model.layers[3].self_attn.fault = fault
    model.model.language_model.layers[2].eval()
    flags = [m.training for m in model.modules()]
    with pytest.raises((CaptureError, RuntimeError), match=error):
        run(model, identity, api)
    assert flags == [m.training for m in model.modules()]
    assert not any(m._forward_hooks for m in model.modules())


@pytest.mark.parametrize("fault", ["residual", "writer", "skipped"])
def test_other_failures_restore_hooks(fault):
    model, identity, api = fixture()
    if fault == "residual":
        model.model.language_model.layers[3].fault = "nan"
    if fault == "skipped":
        model.skip_last = True
    def writer(record):
        if fault == "writer":
            raise RuntimeError("storage failed")
    with pytest.raises((CaptureError, RuntimeError)):
        run(model, identity, api, writer=writer)
    assert all(m.training for m in model.modules())
    assert not any(m._forward_hooks for m in model.modules())


@pytest.mark.parametrize("nodes,proof", [
    ((), "proof"), ((1,), "proof"), ((1, 7), "proof"), ((-1, 2), "proof"),
    ((2, 1), "proof"), ((1, 1), "proof"), ((True, 2), "proof"), ((1, 2), ""),
])
def test_bad_nodes_fail_before_prefill(nodes, proof):
    model, identity, api = fixture()
    with pytest.raises(CaptureError, match="Invalid/short/unverified"):
        capture_attention(model, identity, (1, 2, 3, 4), (NoteNodes("a", nodes, proof),),
                          3, device="cpu", api=api)
    assert model.calls == 0


@pytest.mark.parametrize("fault", ["receipt", "class", "backend", "layer_types", "precision", "commit", "path"])
def test_fail_closed_capabilities_identity_and_paths(fault):
    model, identity, api = fixture()
    if fault == "receipt":
        api = None
    elif fault == "class":
        api = NativeAttentionAPI(identity.model_id, identity.revision, "guessed.Class", "proof")
    elif fault == "backend":
        model.config.text_config._attn_implementation = "sdpa"
    elif fault == "layer_types":
        del model.config.text_config.layer_types
    elif fault == "precision":
        model.weight = torch.nn.Parameter(model.weight.float())
    elif fault == "commit":
        model.config._commit_hash = "wrong"
    else:
        model.model.language_model.layers[3].other = model.model.language_model.layers[3].self_attn
        del model.model.language_model.layers[3].self_attn
    with pytest.raises(CaptureError):
        run(model, identity, api)
    assert model.calls == 0
    assert not any(m._forward_hooks for m in model.modules())


def test_suffix_not_silently_used_or_sliced():
    model, identity, api = fixture()
    with pytest.raises(CaptureError, match="ending exactly"):
        capture_attention(model, identity, (1, 2, 3, 4, 5),
                          (NoteNodes("a", (1, 2), "proof"),), 3, device="cpu", api=api)
    assert model.calls == 0


def test_existing_hooks_preserved():
    model, identity, api = fixture()
    calls = []
    block = model.model.language_model.layers[3]
    handle = block.register_forward_hook(lambda *args: calls.append(1))
    run(model, identity, api)
    assert calls == [1] and list(block._forward_hooks) == [handle.id]
    handle.remove()
