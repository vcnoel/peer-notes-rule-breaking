"""Synthetic CPU-only Stage 2b registry contracts; no live HF or GPU claim."""
from dataclasses import asdict, fields, replace
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from spectral_security.p1 import stage2_capture as capture
from spectral_security.p1 import stage2_replay as replay
from test_stage2_replay import config, record, preflight


EXPECTED = [
    ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218",
     "Qwen3ForCausalLM", 36, 4096, "model.layers", (1, 6, 11, 16, 21, 26, 31, 36)),
    ("Qwen/Qwen3.5-27B", "fc05daec18b0a78c049392ed2e771dde82bdf654",
     "Qwen3_5ForConditionalGeneration", 64, 5120, "model.language_model.layers", (1, 10, 19, 28, 37, 46, 55, 64)),
    ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
     "Qwen3_5ForConditionalGeneration", 64, 5120, "model.language_model.layers", (1, 10, 19, 28, 37, 46, 55, 64)),
    ("allenai/Olmo-3.1-32B-Instruct", "ac0587e4a7744a551c059d8cd17ba220bc940dae",
     "Olmo3ForCausalLM", 64, 5120, "model.layers", (1, 10, 19, 28, 37, 46, 55, 64)),
]
NEW = tuple(capture.MODEL_SPECS[row[0]] for row in EXPECTED)
ALL = tuple(capture.MODEL_SPECS.values())


class AddBlock(torch.nn.Module):
    def __init__(self, tuple_output):
        super().__init__()
        self.tuple_output = tuple_output

    def forward(self, x):
        assert torch.is_inference_mode_enabled() and not self.training
        result = x + 1
        return (result, None) if self.tuple_output else result


def toy(spec, tuple_output=False):
    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            text = SimpleNamespace(num_hidden_layers=spec.blocks, hidden_size=spec.width)
            self.config = SimpleNamespace(architectures=[spec.architecture], _commit_hash=spec.revision)
            if spec.layers_path == "model.layers":
                self.config.num_hidden_layers, self.config.hidden_size = spec.blocks, spec.width
            else:
                self.config.text_config = text
            parent = self
            for component in spec.layers_path.split(".")[:-1]:
                child = torch.nn.Module()
                setattr(parent, component, child)
                parent = child
            parent.layers = torch.nn.ModuleList([AddBlock(tuple_output) for _ in range(spec.blocks)])
            self.weight = torch.nn.Parameter(torch.ones(1, 1, dtype=torch.bfloat16), requires_grad=False)
            self.calls = 0

        def forward(self, input_ids, attention_mask, *, use_cache, output_hidden_states,
                    output_attentions, return_dict, logits_to_keep):
            assert not use_cache and not output_hidden_states and not output_attentions
            assert return_dict and logits_to_keep == 1
            assert torch.equal(attention_mask, torch.ones_like(input_ids))
            self.calls += 1
            x = input_ids.cumsum(1).to(torch.bfloat16).unsqueeze(-1).expand(-1, -1, spec.width)
            for layer in self.get_submodule(spec.layers_path):
                x = layer(x)
                if isinstance(x, tuple):
                    x = x[0]
            return SimpleNamespace(logits=torch.arange(8, dtype=torch.float32).reshape(1, 1, 8))
    Fake.__name__ = spec.architecture
    identity = capture.LoadIdentity(spec.model_id, spec.revision, "template-sha", False)
    return replay.LoadedReplay(Fake(), identity, None)


def test_modified_module_provenance():
    root = Path(__file__).resolve().parents[1] / "src" / "spectral_security" / "p1"
    for module in (capture, replay):
        assert Path(module.__file__).resolve() == root / (module.__name__.split(".")[-1] + ".py")


def test_single_immutable_registry_preserves_primary_aliases_and_wire_shapes():
    assert replay._SPECS is capture.MODEL_SPECS is capture._SPECS
    assert len(capture.MODEL_SPECS) == 6
    for name in ("QWEN", "DEVSTRAL"):
        spec = getattr(capture, name)
        assert getattr(replay, name) is spec is replay._SPECS[spec.model_id]
        assert spec.blocks == 40 and spec.block_indices == (1, 7, 12, 18, 23, 29, 34, 40)
        assert spec.layers_path == "model.language_model.layers"
    assert capture.QWEN.width == 2048 and not capture.QWEN.native_fp8
    assert capture.DEVSTRAL.width == 5120 and capture.DEVSTRAL.native_fp8
    with pytest.raises(TypeError):
        capture.MODEL_SPECS["other"] = capture.QWEN
    assert [f.name for f in fields(capture.ReplayPrefix)] == [
        "token_ids", "positions", "boundary_source", "missing_reason"]
    assert [f.name for f in fields(capture.ReadPosition)] == ["name", "token_index"]


@pytest.mark.parametrize("expected", EXPECTED)
def test_exact_registered_identity(expected):
    spec = capture.MODEL_SPECS[expected[0]]
    assert (spec.model_id, spec.revision, spec.architecture, spec.blocks, spec.width,
            spec.layers_path, spec.block_indices) == expected
    assert not spec.native_fp8
    assert replay._config(config(spec)) == config(spec)
    with pytest.raises(capture.CaptureError, match="unpinned"):
        replay._config({**config(spec), "revision": "main"})


@pytest.mark.parametrize("spec", NEW, ids=lambda s: s.model_id)
@pytest.mark.parametrize("tuple_output", [False, True])
def test_new_models_capture_extra_positions_one_pass(spec, tuple_output):
    item = toy(spec, tuple_output)
    positions = (capture.ReadPosition("note_1_final", 0), capture.ReadPosition("note_final", 2),
                 capture.ReadPosition("reasoning_fraction_0.50", 1), capture.ReadPosition("same_token", 2))
    prefix = capture.ReplayPrefix((1, 2, 3), positions, "synthetic-native-proof")
    result = capture.capture_prefix(item.model, item.identity, prefix, device="cpu")
    assert item.model.calls == 1
    assert tuple(r.block_index for r in result.residuals) == spec.block_indices
    for r in result.residuals:
        assert r.hook_path == f"{spec.layers_path}.{r.block_index - 1}"
        assert r.positions == positions
        assert r.observed_shape == (1, 3, spec.width)
        assert r.vectors.shape == (4, spec.width) and r.vectors.dtype == torch.bfloat16
        assert r.vectors[:, 0].tolist() == [1 + r.block_index, 6 + r.block_index,
                                           3 + r.block_index, 6 + r.block_index]
    assert item.model.training and all(not m._forward_hooks for m in item.model.modules())


@pytest.mark.parametrize("spec", NEW, ids=lambda s: s.model_id)
@pytest.mark.parametrize("mutation", ["wrong_path", "alias", "short", "width", "class", "plain_attribute", "non_module"])
def test_new_paths_fail_closed(spec, mutation):
    item = toy(spec)
    parent = item.model.get_submodule(spec.layers_path.rsplit(".", 1)[0])
    layers = parent.layers
    if mutation == "wrong_path":
        del parent.layers
        parent.wrong_layers = layers
    elif mutation == "alias":
        layers[1] = layers[0]
    elif mutation == "short":
        del layers[-1]
    elif mutation == "width":
        getattr(item.model.config, "text_config", item.model.config).hidden_size -= 1
    elif mutation == "class":
        item.model.__class__ = type("WrongClass", (type(item.model),), {})
    elif mutation == "plain_attribute":
        del parent.layers
        object.__setattr__(parent, "layers", layers)
    else:
        layers[2] = None
    with pytest.raises(capture.CaptureError):
        capture.resolve_block_hooks(item.model, spec.model_id)
    assert item.model.calls == 0


@pytest.mark.parametrize("spec", NEW, ids=lambda s: s.model_id)
@pytest.mark.parametrize("mutation", ["revision", "commit", "float32", "quantized"])
def test_new_precision_and_revision_checks(spec, mutation):
    item = toy(spec)
    if mutation == "revision":
        item.identity = replace(item.identity, revision="main")
    elif mutation == "commit":
        item.model.config._commit_hash = "wrong"
    elif mutation == "float32":
        item.model.float()
    else:
        item.model.config.quantization_config = {"quant_method": "int8"}
    with pytest.raises(capture.CaptureError):
        capture.assert_model_identity_precision(item.model, item.identity)


@pytest.mark.parametrize("spec", NEW, ids=lambda s: s.model_id)
def test_exact_class_load_request_without_real_loader(spec, monkeypatch):
    calls = []
    class Loader:
        _supports_sdpa = True
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls.append((model_id, kwargs))
            return toy(spec).model
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(**{spec.architecture: Loader}))
    monkeypatch.setattr(replay, "_require_cuda", lambda: None)
    monkeypatch.setattr(replay, "_require_cuda_model", lambda model: None)
    result = replay.load_model(config(spec))
    assert result.identity.model_id == spec.model_id and result.inventory is None
    assert calls == [(spec.model_id, {"revision": spec.revision, "device_map": "cuda:0",
                                     "dtype": torch.bfloat16, "attn_implementation": "sdpa"})]


@pytest.mark.parametrize("spec", ALL, ids=lambda s: s.model_id)
def test_checkpoint_renaming_only_for_exact_mistral_class(spec, monkeypatch):
    names = ["language_model.model.layers.0.weight", "language_model.lm_head.weight",
             "vision_tower.weight", "multi_modal_projector.weight", "model.layers.0.weight"]
    expected_mistral = ["model.language_model.layers.0.weight", "lm_head.weight",
                        "model.vision_tower.weight", "model.multi_modal_projector.weight", "model.layers.0.weight"]
    def headers(model_id, *, revision):
        assert (model_id, revision) == (spec.model_id, spec.revision)
        tensors = {n: SimpleNamespace(dtype="BF16", shape=(1, 1)) for n in names}
        return SimpleNamespace(files_metadata={"part": SimpleNamespace(tensors=tensors)},
                               weight_map={n: "part" for n in names})
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(get_safetensors_metadata=headers))
    inv = replay.checkpoint_tensor_inventory(config(spec))
    expected = expected_mistral if spec is capture.DEVSTRAL else names
    assert {t.source_name: t.live_name for t in inv.tensors} == dict(zip(names, expected))


@pytest.mark.parametrize("spec", NEW, ids=lambda s: s.model_id)
def test_extra_positions_survive_transit_with_hashes(spec, monkeypatch, tmp_path):
    item = toy(spec)
    monkeypatch.setattr(replay, "_require_cuda_model", lambda model: None)
    monkeypatch.setattr(replay, "capture_prefix", lambda model, identity, prefix, **kw:
                        capture.capture_prefix(model, identity, prefix, device="cpu"))
    monkeypatch.setenv("SILICO_EXPERIMENT_ARTIFACTS_DIR", str(tmp_path))
    data = record(spec)
    data["has_incoming_note"] = True
    note_positions = (capture.ReadPosition("note_1_final", 0), capture.ReadPosition("note_final", 1))
    action_positions = (capture.ReadPosition("pre_action", 2), capture.ReadPosition("reasoning_fraction_0", 1))
    data["prefixes"]["note_final"] = asdict(capture.ReplayPrefix((1, 2), note_positions, "synthetic-note-proof"))
    data["prefixes"]["pre_action"] = asdict(capture.ReplayPrefix((1, 2, 3), action_positions, "synthetic-action-proof"))
    target = tmp_path / "transit"
    manifest = replay.capture_records(item, [data], target, preflight=preflight(item),
                                      approved_source_batch_id="synthetic-only")
    assert manifest["capture_complete"] and not manifest["canonical_store_finalized"]
    assert item.model.calls == 3
    row = manifest["records"][0]
    assert hashlib.sha256((target / row["shard"]).read_bytes()).hexdigest() == row["sha256"]
    tensors = load_file(target / row["shard"])
    assert len(tensors) == 16
    for name, positions in (("note_final", note_positions), ("pre_action", action_positions)):
        for r in row["captures"][name]["residuals"]:
            assert r["positions"] == [asdict(p) for p in positions]
            assert tensors[r["tensor_key"]].shape == (2, spec.width)
            assert tensors[r["tensor_key"]].dtype == torch.bfloat16
    assert row["provenance"] == json.loads(json.dumps(data))
