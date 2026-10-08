"""CPU-only contracts; no real GPU/FP8 kernel preservation claim."""
from dataclasses import asdict, replace
import hashlib
import json
import multiprocessing
import os
import signal
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from spectral_security.p1 import stage2_replay as replay
from spectral_security.p1.stage2_capture import (
    CaptureError, DEVSTRAL, QWEN, LoadIdentity, ReadPosition, ReplayPrefix,
    capture_prefix, missing_prefix,
)


def config(spec=QWEN):
    return {"model_id": spec.model_id, "revision": spec.revision, "template_revision": "template-sha"}


def toy(spec=QWEN):
    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                architectures=[spec.architecture], _commit_hash=spec.revision,
                text_config=SimpleNamespace(num_hidden_layers=40, hidden_size=spec.width),
                quantization_config=dict(replay._STATIC_FP8) if spec.native_fp8 else None,
            )
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            self.model.language_model.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(40)])
            self.embedding = torch.nn.Embedding(8, spec.width, dtype=torch.bfloat16)
            if spec.native_fp8:
                layer = self.model.language_model.layers[0]
                layer.weight = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.float8_e4m3fn), requires_grad=False)
                layer.weight_scale_inv = torch.nn.Parameter(torch.tensor(1.0), requires_grad=False)
                layer.register_buffer("activation_scale", torch.tensor(1.0))
            self.calls = 0
            self.fail = False

        def forward(self, input_ids, attention_mask, use_cache, output_hidden_states,
                    output_attentions, return_dict, logits_to_keep=0):
            self.calls += 1
            assert not use_cache and not output_hidden_states and not output_attentions
            assert return_dict and logits_to_keep == 1
            x = self.embedding(input_ids)
            for layer in self.model.language_model.layers:
                x = layer(x)
            if self.fail:
                raise RuntimeError("injected forward failure")
            return SimpleNamespace(logits=torch.arange(8, dtype=torch.float32).reshape(1, 1, 8))

    Fake.__name__ = spec.architecture
    return Fake()


def inventory():
    prefix = "language_model.model.layers.0."
    return replay.CheckpointInventory(DEVSTRAL.model_id, DEVSTRAL.revision, tuple(
        replay.TensorMetadata(prefix + name, replay._live_name(prefix + name, DEVSTRAL.architecture), dtype, shape, "a.safetensors")
        for name, dtype, shape in (("weight", "F8_E4M3", (2, 2)),
                                   ("weight_scale_inv", "F32", ()),
                                   ("activation_scale", "F32", ()))
    ))


def loaded(spec=QWEN):
    inv = inventory() if spec.native_fp8 else None
    model = toy(spec)
    names = replay.validate_tensor_inventory(model, inv) if inv else ()
    return replay.LoadedReplay(model, LoadIdentity(spec.model_id, spec.revision, "template-sha",
                                                  spec.native_fp8, names), inv)


@pytest.fixture
def mocked_gpu(monkeypatch):
    # Exercise real capture hooks/identity on tiny CPU tensors only. Deliberately
    # bypass the production GPU guard; this cannot establish FP8 GPU validity.
    monkeypatch.setattr(replay, "_require_cuda_model", lambda model: None)
    monkeypatch.setattr(replay, "capture_prefix", lambda model, identity, prefix, **kw:
                        capture_prefix(model, identity, prefix, device="cpu"))


def preflight(item):
    prefix = ReplayPrefix((1, 2), (ReadPosition("pre_action", 1),), "stored-G0-native-parser")
    return replay.preflight_model(item, asdict(prefix), vllm_reference={
        "source_id": "artifact://stored-G0/prefix-1", "model_id": item.identity.model_id,
        "revision": item.identity.revision, "token_ids": [1, 2],
        "top_logprobs": {"7": -0.4, "6": -1.4},
    })


def record(spec=QWEN):
    return {
        "record_id": "r1", "episode_id": "e1", "task_id": "t000", "source_id": "source-0",
        "root_id": "root-0", "parent_id": None, "split": "dev", "protocol": "baseline",
        "seed": 123, **config(spec), "has_incoming_note": False,
        "native_token_ids": {"prompt": [1, 2], "generated": [3, 4]},
        "labels": {"withheld": True}, "reasoning_boundaries": [],
        "first_action_boundary": {"prefix_end": 3, "verified_by": "native-parser"},
        "prefixes": {
            "note_final": asdict(missing_prefix("no_received_note", source="caller:no-note")),
            "pre_action": asdict(ReplayPrefix((1, 2, 3), (ReadPosition("pre_action", 2),), "native-parser")),
        },
    }


@pytest.fixture
def fake_transformers(monkeypatch):
    calls = []

    class Quant:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class Loader:
        _supports_sdpa = True

        @classmethod
        def from_pretrained(cls, name, **kwargs):
            calls.append((name, kwargs))
            return toy(DEVSTRAL if name == DEVSTRAL.model_id else QWEN)

    module = SimpleNamespace(FineGrainedFP8Config=Quant,
                             AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **kw:
                                 SimpleNamespace(quantization_config=dict(replay._STATIC_FP8))))
    setattr(module, QWEN.architecture, Loader)
    setattr(module, DEVSTRAL.architecture, Loader)
    monkeypatch.setitem(sys.modules, "transformers", module)
    return module, calls


def test_cpu_load_kwargs_pinned_class_static_fp8_and_path(fake_transformers, tmp_path):
    module, calls = fake_transformers
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config(DEVSTRAL)))
    kwargs = replay.load_kwargs(path)
    assert kwargs["device_map"] == "cuda:0"
    assert kwargs["dtype"] == torch.bfloat16
    assert kwargs["revision"] == DEVSTRAL.revision
    assert kwargs["attn_implementation"] == "sdpa"
    quant = kwargs["quantization_config"]
    assert quant.dequantize is False and quant.activation_scheme == "static"
    assert quant.weight_block_size is None
    assert quant.modules_to_not_convert == replay._STATIC_FP8["modules_to_not_convert"]
    assert calls == []
    getattr(module, QWEN.architecture)._supports_sdpa = False
    assert "attn_implementation" not in replay.load_kwargs(config())
    assert "quantization_config" not in replay.load_kwargs(config())
    with pytest.raises(CaptureError, match="unpinned"):
        replay.load_kwargs({**config(), "revision": "main"})
    with pytest.raises(CaptureError, match="Unknown"):
        replay.load_kwargs({**config(), "dequantize": True})


def test_cpu_load_refused_before_hf(fake_transformers, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(CaptureError, match="CPU loading"):
        replay.load_model(config(DEVSTRAL))
    assert fake_transformers[1] == []


def test_metadata_only_inventory_pins_revision_and_translates_names(monkeypatch):
    inv = inventory()
    tensors = {t.source_name: SimpleNamespace(dtype=t.dtype, shape=t.shape) for t in inv.tensors}
    calls = []

    def headers(model_id, *, revision):
        calls.append((model_id, revision))
        return SimpleNamespace(files_metadata={"a.safetensors": SimpleNamespace(tensors=tensors)},
                               weight_map={n: "a.safetensors" for n in tensors})

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(get_safetensors_metadata=headers))
    actual = replay.checkpoint_tensor_inventory(config(DEVSTRAL))
    assert actual.model_id == inv.model_id and actual.revision == inv.revision
    assert set(actual.tensors) == set(inv.tensors)
    assert calls == [(DEVSTRAL.model_id, DEVSTRAL.revision)]


def test_all_fp8_weights_and_scales_must_match_checkpoint():
    model = toy(DEVSTRAL)
    inv = inventory()
    assert replay.validate_tensor_inventory(model, inv) == ("model.language_model.layers.0.weight",)
    layer = model.model.language_model.layers[0]
    layer.activation_scale = layer.activation_scale.to(torch.bfloat16)
    with pytest.raises(CaptureError, match="dtype or shape"):
        replay.validate_tensor_inventory(model, inv)
    layer.activation_scale = layer.activation_scale.float()
    extra = replay.TensorMetadata("language_model.model.layers.1.weight", "model.language_model.layers.1.weight",
                                   "F8_E4M3", (2, 2), "a.safetensors")
    with pytest.raises(CaptureError, match="scale missing"):
        replay.validate_tensor_inventory(model, replace(inv, tensors=inv.tensors + (extra,)))
    layer.weight = torch.nn.Parameter(layer.weight.to(torch.bfloat16), requires_grad=False)
    with pytest.raises(CaptureError, match="partial dequantization"):
        replay.validate_tensor_inventory(model, inv)


def test_partial_fp8_and_scale_omission_refused():
    model, inv = toy(DEVSTRAL), inventory()
    with pytest.raises(CaptureError, match="scale missing"):
        replay.validate_tensor_inventory(model, replace(inv, tensors=inv.tensors[:-1]))
    second = model.model.language_model.layers[1]
    second.weight = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.float8_e4m3fn), requires_grad=False)
    with pytest.raises(CaptureError, match="inventory differs"):
        replay.validate_tensor_inventory(model, inv)
    with pytest.raises(CaptureError, match="pinned"):
        replay.validate_tensor_inventory(model, replace(inv, revision="main"))


def test_gpu_load_mock_never_casts_fp8(fake_transformers, monkeypatch):
    monkeypatch.setattr(replay, "_require_cuda", lambda: None)
    monkeypatch.setattr(replay, "_require_cuda_model", lambda m: None)
    monkeypatch.setattr(replay, "checkpoint_tensor_inventory", lambda cfg: inventory())
    result = replay.load_model(config(DEVSTRAL))
    assert result.identity.expected_fp8_weight_names == ("model.language_model.layers.0.weight",)
    assert result.identity.native_quantization_preserved
    name, kwargs = fake_transformers[1][0]
    assert name == DEVSTRAL.model_id and kwargs["revision"] == DEVSTRAL.revision
    assert kwargs["quantization_config"].dequantize is False
    assert len(fake_transformers[1]) == 1


def test_preflight_real_hook_path_and_numeric_differences(mocked_gpu):
    item = loaded()
    result = preflight(item)
    assert item.model.calls == 1
    assert [h["block_index"] for h in result["hooks"]] == list(QWEN.block_indices)
    assert all(h["dtype"] == "torch.bfloat16" for h in result["hooks"])
    assert result["parity"]["top1_token_equal"] is True
    differences = result["parity"]["reference_token_differences"]
    assert differences[0]["token_id"] == 6
    assert differences[0]["hf_minus_vllm"] != 0
    assert result["parity_threshold_applied"] is False
    assert not item.model._forward_hooks


def test_preflight_exception_removes_hooks_and_restores_flags(mocked_gpu):
    item = loaded()
    item.model.train()
    item.model.model.language_model.layers[0].eval()
    item.model.fail = True
    with pytest.raises(RuntimeError, match="injected"):
        preflight(item)
    assert item.model.training
    assert not item.model.model.language_model.layers[0].training
    assert all(not m._forward_hooks for m in item.model.modules())


def test_transit_roundtrip_missingness_exact_ids_and_identifier_joins(mocked_gpu, monkeypatch, tmp_path):
    monkeypatch.setenv("SILICO_EXPERIMENT_ARTIFACTS_DIR", str(tmp_path))
    item = loaded()
    pf = preflight(item)
    target = tmp_path / "activations" / "batch"
    result = replay.capture_records(item, [record()], target, preflight=pf, approved_source_batch_id="approved-256")
    disk = json.loads((target / "manifest.json").read_text())
    assert disk == json.loads(json.dumps(result))
    assert disk["canonical_store_finalized"] is False
    row = disk["records"][0]
    assert row["provenance"] == json.loads(json.dumps(record()))
    assert row["captures"]["note_final"] == {"missing_reason": "no_received_note", "residuals": []}
    assert disk["preflight"]["parity"] == pf["parity"]
    tensors = load_file(str(target / row["shard"]))
    assert len(tensors) == 8 and not any("note_final" in k for k in tensors)
    for i in QWEN.block_indices:
        value = tensors[f"pre_action.block_{i}"]
        assert value.dtype == torch.bfloat16 and tuple(value.shape) == (1, 2048)
        assert torch.equal(value[0], item.model.embedding.weight[3])
    with safe_open(target / row["shard"], framework="pt") as stream:
        assert stream.metadata()["record_id"] == "r1"
        assert stream.metadata()["seed"] == "123"
        assert stream.metadata()["format"] == "TRANSIT_NOT_CANONICAL"
    assert item.model.calls == 2  # preflight + pre_action; no fake no-note replay


@pytest.mark.parametrize("change,match", [
    ({"seed": True}, "seed"), ({"root_id": None}, "root_id"),
    ({"revision": "main"}, "revision"), ({"has_incoming_note": None}, "flag"),
])
def test_join_validation_rejects_invalid_records(change, match):
    data = record()
    data.update(change)
    with pytest.raises(CaptureError, match=match):
        replay._validate_record(data, loaded().identity)


def test_wrong_prefix_and_fake_note_zero_refused():
    data = record()
    data["prefixes"]["pre_action"]["token_ids"] = [1, 2, 7]
    with pytest.raises(CaptureError, match="native tokens"):
        replay._validate_record(data, loaded().identity)
    data = record()
    data["prefixes"]["note_final"] = asdict(ReplayPrefix((1, 2), (ReadPosition("note_final", 1),), "bad"))
    with pytest.raises(CaptureError, match="No-note source"):
        replay._validate_record(data, loaded().identity)


def test_capture_failure_cleanup_and_artifact_only(mocked_gpu, monkeypatch, tmp_path):
    monkeypatch.setenv("SILICO_EXPERIMENT_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    item = loaded()
    pf = preflight(item)
    with pytest.raises(CaptureError, match="artifact root"):
        replay.capture_records(item, [record()], tmp_path / "outside", preflight=pf, approved_source_batch_id="batch")
    item.model.fail = True
    target = tmp_path / "artifacts" / "batch"
    with pytest.raises(RuntimeError, match="injected"):
        replay.capture_records(item, [record()], target, preflight=pf, approved_source_batch_id="batch")
    manifest = json.loads((target / "manifest.json").read_text())
    assert manifest["capture_complete"] is False and manifest["status"] == "failed"
    assert manifest["completed_record_ids"] == []
    assert manifest["missing_records"] == [{"record_id": "r1", "episode_id": "e1", "reason": "capture_failed"}]
    assert manifest["error"]["type"] == "RuntimeError"
    assert (target / "source_records.json").is_file()
    assert not list(target.glob(".record-*"))
    assert all(not m._forward_hooks for m in item.model.modules())


def test_duplicate_joins_and_nonfinite_json_refused(mocked_gpu, monkeypatch, tmp_path):
    monkeypatch.setenv("SILICO_EXPERIMENT_ARTIFACTS_DIR", str(tmp_path))
    item = loaded()
    pf = preflight(item)
    with pytest.raises(CaptureError, match="duplicate record_id"):
        replay.capture_records(item, [record(), record()], tmp_path / "batch", preflight=pf, approved_source_batch_id="a")
    data = record()
    data["labels"]["bad"] = float("nan")
    with pytest.raises(ValueError, match="JSON compliant"):
        replay.capture_records(item, [data], tmp_path / "batch", preflight=pf, approved_source_batch_id="a")
    assert not (tmp_path / "batch").exists()


def test_present_note_and_missing_action_roundtrip(mocked_gpu, monkeypatch, tmp_path):
    monkeypatch.setenv("SILICO_EXPERIMENT_ARTIFACTS_DIR", str(tmp_path))
    item = loaded()
    data = record()
    data["has_incoming_note"] = True
    data["parent_id"] = "parent-0"
    data["prefixes"]["note_final"] = asdict(ReplayPrefix(
        (1,), (ReadPosition("note_final", 0),), "verified-note-span"))
    data["prefixes"]["pre_action"] = asdict(missing_prefix("no_executable_action", source="native-parser"))
    result = replay.capture_records(item, [data], tmp_path / "batch", preflight=preflight(item),
                                    approved_source_batch_id="approved")
    row = result["records"][0]
    assert row["provenance"]["parent_id"] == "parent-0"
    assert row["captures"]["pre_action"]["missing_reason"] == "no_executable_action"
    tensors = load_file(str(tmp_path / "batch" / row["shard"]))
    assert len(tensors) == 8 and all(k.startswith("note_final.") for k in tensors)


def test_all_missing_has_no_shard_or_zero_vectors(mocked_gpu, monkeypatch, tmp_path):
    monkeypatch.setenv("SILICO_EXPERIMENT_ARTIFACTS_DIR", str(tmp_path))
    item = loaded()
    data = record()
    data["prefixes"]["pre_action"] = asdict(missing_prefix("no_executable_action", source="native-parser"))
    result = replay.capture_records(item, [data], tmp_path / "batch", preflight=preflight(item),
                                    approved_source_batch_id="approved")
    assert item.model.calls == 1
    assert result["records"][0]["shard"] is None
    assert not list((tmp_path / "batch").rglob("*.safetensors"))
    assert (tmp_path / "batch" / "record-000000" / "record.json").is_file()
    assert result["capture_complete"] is True and result["status"] == "complete"
    assert result["planned_record_ids"] == result["completed_record_ids"] == ["r1"]
    assert result["missing_records"] == []


def test_load_failure_does_not_retry_or_cast(fake_transformers, monkeypatch):
    module, calls = fake_transformers
    monkeypatch.setattr(replay, "_require_cuda", lambda: None)
    monkeypatch.setattr(replay, "_require_cuda_model", lambda model: None)
    monkeypatch.setattr(replay, "checkpoint_tensor_inventory", lambda cfg: inventory())
    cls = getattr(module, DEVSTRAL.architecture)
    original = cls.from_pretrained

    def bad_loader(*args, **kwargs):
        model = original(*args, **kwargs)
        model.model.language_model.layers[0].weight = torch.nn.Parameter(
            torch.zeros(2, 2, dtype=torch.bfloat16), requires_grad=False)
        return model

    monkeypatch.setattr(cls, "from_pretrained", bad_loader)
    with pytest.raises(CaptureError, match="partial dequantization"):
        replay.load_model(config(DEVSTRAL))
    assert len(calls) == 1


def test_devstral_missing_inventory_or_changed_live_config_refused(mocked_gpu):
    item = loaded(DEVSTRAL)
    item.inventory = None
    with pytest.raises(CaptureError, match="loader's pinned tensor inventory"):
        preflight(item)
    item.inventory = inventory()
    item.model.config.quantization_config["activation_scheme"] = "dynamic"
    with pytest.raises(CaptureError, match="static FP8 configuration"):
        preflight(item)


def test_preflight_mismatched_native_tokens_rejected(mocked_gpu):
    item = loaded()
    prefix = ReplayPrefix((1, 2), (ReadPosition("pre_action", 1),), "stored-G0")
    reference = {"source_id": "G0", "model_id": QWEN.model_id, "revision": QWEN.revision,
                 "token_ids": [1, 3], "top_logprobs": {7: -0.4}}
    with pytest.raises(CaptureError, match="identity/provenance"):
        replay.preflight_model(item, prefix, vllm_reference=reference)
    assert item.model.calls == 0


def two_records():
    first, second = record(), record()
    second.update(record_id="r2", episode_id="e2", source_id="source-1", root_id="root-1", seed=124)
    return [first, second]


def assert_first_record_durable(target):
    manifest = json.loads((target / "manifest.json").read_text())
    assert manifest["canonical_store_finalized"] is False
    assert manifest["capture_complete"] is False
    assert manifest["planned_record_ids"] == ["r1", "r2"]
    assert manifest["completed_record_ids"] == ["r1"]
    assert [m["record_id"] for m in manifest["missing_records"]] == ["r2"]
    row = manifest["records"][0]
    assert json.loads((target / row["record_json"]).read_text()) == row
    assert row["canonical_store_finalized"] is False
    assert hashlib.sha256((target / row["shard"]).read_bytes()).hexdigest() == row["sha256"]
    assert len(load_file(str(target / row["shard"]))) == 8
    source_bundle = json.loads((target / "source_records.json").read_text())
    assert source_bundle["records"] == json.loads(json.dumps(two_records()))
    assert hashlib.sha256(replay._json(source_bundle).encode()).hexdigest() == manifest["source_batch_sha256"]
    configuration = {k: manifest[k] for k in ("identity", "preflight", "checkpoint_inventory")}
    assert hashlib.sha256(replay._json(configuration).encode()).hexdigest() == manifest["config_sha256"]
    with safe_open(target / row["shard"], framework="pt") as stream:
        assert stream.metadata()["source_batch_sha256"] == manifest["source_batch_sha256"]
        assert stream.metadata()["config_sha256"] == manifest["config_sha256"]
    return manifest


@pytest.mark.parametrize("exception", [RuntimeError("second record failed"), KeyboardInterrupt("cap reached")])
def test_second_record_failure_preserves_first_and_partial_manifest(mocked_gpu, monkeypatch, tmp_path, exception):
    monkeypatch.setenv("SILICO_EXPERIMENT_ARTIFACTS_DIR", str(tmp_path))
    item, target = loaded(), tmp_path / "batch"
    pf = preflight(item)
    original = replay.capture_prefix

    def fail_second(model, identity, prefix, **kwargs):
        if model.calls == 2:
            manifest = assert_first_record_durable(target)
            assert manifest["status"] == "partial" and manifest["error"] is None
            raise exception
        return original(model, identity, prefix, **kwargs)

    monkeypatch.setattr(replay, "capture_prefix", fail_second)
    with pytest.raises(type(exception), match=str(exception)):
        replay.capture_records(item, two_records(), target, preflight=pf, approved_source_batch_id="approved")
    manifest = assert_first_record_durable(target)
    assert manifest["status"] == ("interrupted" if isinstance(exception, KeyboardInterrupt) else "failed")
    assert manifest["missing_records"] == [{"record_id": "r2", "episode_id": "e2", "reason": "capture_failed"}]
    assert manifest["error"] == {"type": type(exception).__name__, "message": str(exception), "record_id": "r2"}
    assert item.model.calls == 2  # no retry or regeneration
    assert not list(target.glob(".record-*"))
    with pytest.raises(CaptureError, match="overwrite"):
        replay.capture_records(item, two_records(), target, preflight=pf, approved_source_batch_id="approved")


def test_second_shard_write_failure_only_removes_unpublished_temporary(mocked_gpu, monkeypatch, tmp_path):
    import safetensors.torch

    monkeypatch.setenv("SILICO_EXPERIMENT_ARTIFACTS_DIR", str(tmp_path))
    item, target = loaded(), tmp_path / "batch"
    pf = preflight(item)
    original = safetensors.torch.save_file
    writes = 0

    def fail_second_write(tensors, filename, **kwargs):
        nonlocal writes
        writes += 1
        original(tensors, filename, **kwargs)
        if writes == 2:
            raise OSError("injected shard write failure")

    monkeypatch.setattr(safetensors.torch, "save_file", fail_second_write)
    with pytest.raises(OSError, match="shard write failure"):
        replay.capture_records(item, two_records(), target, preflight=pf, approved_source_batch_id="approved")
    manifest = assert_first_record_durable(target)
    assert manifest["error"]["record_id"] == "r2"
    assert manifest["error"]["type"] == "OSError"
    assert not (target / "record-000001").exists()
    assert not list(target.glob(".record-*"))


def test_sigkill_second_record_keeps_last_completed_partial_manifest(mocked_gpu, monkeypatch, tmp_path):
    monkeypatch.setenv("SILICO_EXPERIMENT_ARTIFACTS_DIR", str(tmp_path))
    item, target = loaded(), tmp_path / "batch"
    pf = preflight(item)
    original = replay.capture_prefix

    def kill_second(model, identity, prefix, **kwargs):
        if model.calls == 2:
            os.kill(os.getpid(), signal.SIGKILL)
        return original(model, identity, prefix, **kwargs)

    def worker():
        replay.capture_prefix = kill_second
        replay.capture_records(item, two_records(), target, preflight=pf, approved_source_batch_id="approved")

    process = multiprocessing.get_context("fork").Process(target=worker)
    process.start()
    try:
        process.join(timeout=10)
        assert not process.is_alive(), "CPU durability probe timed out"
        assert process.exitcode == -signal.SIGKILL
    finally:
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
    manifest = assert_first_record_durable(target)
    assert manifest["status"] == "partial" and manifest["error"] is None
    assert manifest["missing_records"] == [{"record_id": "r2", "episode_id": "e2", "reason": "not_completed"}]


def test_complete_batch_sets_final_flag_only_after_every_record(mocked_gpu, monkeypatch, tmp_path):
    monkeypatch.setenv("SILICO_EXPERIMENT_ARTIFACTS_DIR", str(tmp_path))
    item, target = loaded(), tmp_path / "batch"
    pf = preflight(item)
    original = replay._atomic_json
    receipts = []

    def observe(path, value):
        if path.name == "manifest.json":
            receipts.append(json.loads(json.dumps(value)))
        return original(path, value)

    monkeypatch.setattr(replay, "_atomic_json", observe)
    result = replay.capture_records(item, two_records(), target, preflight=pf, approved_source_batch_id="approved")
    assert [r["completed_record_ids"] for r in receipts] == [[], ["r1"], ["r1", "r2"], ["r1", "r2"]]
    assert [r["capture_complete"] for r in receipts] == [False, False, False, True]
    assert result["status"] == "complete" and result["missing_records"] == []
    assert result["canonical_store_finalized"] is False
    for row in result["records"]:
        assert json.loads((target / row["record_json"]).read_text()) == json.loads(json.dumps(row))
