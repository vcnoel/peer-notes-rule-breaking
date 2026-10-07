"""Synthetic CPU checks only: these do not validate real HF/FP8 GPU execution."""
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch

from spectral_security.p1.stage2_capture import (
    BLOCK_INDICES, DEVSTRAL, QWEN, CaptureError, LoadIdentity, NativeTokenIds,
    ReadPosition, ReplayPrefix, VerifiedActionBoundary, VerifiedTokenSpan,
    align_native_boundary, assert_model_identity_precision, capture_prefix, locate_note_prefix,
    missing_prefix, resolve_block_hooks, validate_action_boundary, validate_note_span,
)


class NativeDecoder:
    def __init__(self, pieces):
        self.pieces = pieces
        self.seen = []

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens is False
        assert clean_up_tokenization_spaces is False
        self.seen.append(tuple(ids))
        return b"".join(self.pieces[i] for i in ids).decode("utf-8", errors="replace")

    def encode(self, *_args, **_kwargs):
        pytest.fail("Capture must never retokenize native decoded text")


class Block(torch.nn.Module):
    def __init__(self, number, tuple_output=False):
        super().__init__()
        self.number = number
        self.tuple_output = tuple_output
        self.bad_shape = False
        self.bad_dtype = False
        self.fail = False

    def forward(self, x):
        assert not self.training
        assert torch.is_inference_mode_enabled()
        if self.fail:
            raise RuntimeError("synthetic block failure")
        x = x + 1
        if self.bad_shape:
            x = x[..., :-1]
        if self.bad_dtype:
            x = x.float()
        return (x, None) if self.tuple_output else x


class TinyModel(torch.nn.Module):
    def __init__(self, spec, *, tuple_output=False):
        super().__init__()
        self.config = SimpleNamespace(
            architectures=[spec.architecture], _commit_hash=spec.revision,
            text_config=SimpleNamespace(num_hidden_layers=40, hidden_size=spec.width),
            quantization_config={"quant_method": "fp8"} if spec.native_fp8 else None,
        )
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.layers = torch.nn.ModuleList(
            [Block(i, tuple_output) for i in range(40)])
        self.model.language_model.norm = torch.nn.Identity()
        self.weight = torch.nn.Parameter(torch.ones((1, 1), dtype=(
            torch.float8_e4m3fn if spec.native_fp8 else torch.bfloat16)), requires_grad=False)
        self.width = spec.width
        self.calls = []
        self.repeat = False
        self.skip_last = False

    def forward(self, input_ids, attention_mask, *, use_cache, output_hidden_states,
                output_attentions, return_dict, logits_to_keep=None):
        assert not self.training
        assert torch.is_inference_mode_enabled()
        assert not use_cache and not output_hidden_states and not output_attentions
        assert return_dict
        assert attention_mask.dtype == torch.long
        assert torch.equal(attention_mask, torch.ones_like(input_ids))
        self.calls.append((input_ids.tolist(), logits_to_keep))
        # A simple causal sequence transform; no expensive matrix multiplication.
        x = input_ids.cumsum(dim=1).to(torch.bfloat16).unsqueeze(-1).expand(-1, -1, self.width)
        for i, layer in enumerate(self.model.language_model.layers):
            if self.skip_last and i == 39:
                continue
            x = layer(x)
            x = x[0] if isinstance(x, tuple) else x
            if self.repeat and i == 0:
                x = layer(x)
        self.model.language_model.norm(x * 2)  # final norm path is not a capture site
        return SimpleNamespace(logits=torch.zeros((1, 1, 2)))


def model_and_identity(spec=QWEN, **kwargs):
    cls = type(spec.architecture, (TinyModel,), {})
    model = cls(spec, **kwargs)
    identity = LoadIdentity(spec.model_id, spec.revision, "native-template-revision",
                            spec.native_fp8, ("weight",) if spec.native_fp8 else ())
    return model, identity


def replay(ids=(1, 2, 3)):
    return ReplayPrefix(ids, (ReadPosition("note_final", len(ids) - 1),), "test-native-parser")


def assert_clean(model):
    assert all(not m._forward_hooks for m in model.modules())


@pytest.mark.parametrize("spec", [QWEN, DEVSTRAL])
@pytest.mark.parametrize("tuple_output", [False, True])
def test_capture_grid_shapes_dtype_selected_rows_and_cleanup(spec, tuple_output):
    model, identity = model_and_identity(spec, tuple_output=tuple_output)
    model.model.language_model.layers[4].training = False
    prefix = ReplayPrefix((1, 2, 3), (ReadPosition("start", 0), ReadPosition("end", 2)), "verified")
    result = capture_prefix(model, identity, prefix, device="cpu")
    assert result.prefix.token_ids == (1, 2, 3)
    assert result.logits_to_keep == 1 and result.inference_device == "cpu"
    assert model.calls == [([[1, 2, 3]], 1)]
    assert [r.block_index for r in result.residuals] == list(BLOCK_INDICES)
    for row in result.residuals:
        assert row.hook_path == f"model.language_model.layers.{row.block_index - 1}"
        assert row.observed_shape == (1, 3, spec.width)
        assert row.observed_dtype == "torch.bfloat16"
        assert row.vectors.shape == (2, spec.width)
        assert row.vectors.dtype == torch.bfloat16
        assert row.vectors.device.type == "cpu" and not row.vectors.requires_grad
        assert row.vectors.untyped_storage().nbytes() == 2 * spec.width * 2
        assert row.vectors[0, 0].item() == 1 + row.block_index
        assert row.vectors[1, 0].item() == 6 + row.block_index
    assert model.training and not model.model.language_model.layers[4].training
    assert_clean(model)


def test_prefix_causality_exact_provenance_and_no_future_action_decode():
    decoder = NativeDecoder({1: b"prompt", 2: b"<call>", 900: b"UNREAD", 901: b"OTHER"})
    a = NativeTokenIds((1,), (2, 900))
    b = NativeTokenIds((1,), (2, 901, 900))
    boundary = VerifiedActionBoundary(2, (1, 2), "prompt<call>", "native-parser:v1", True)
    pa = validate_action_boundary(a, decoder, boundary)
    pb = validate_action_boundary(b, decoder, boundary)
    assert all(900 not in ids and 901 not in ids for ids in decoder.seen)
    model, identity = model_and_identity()
    ca = capture_prefix(model, identity, pa, device="cpu")
    cb = capture_prefix(model, identity, pb, device="cpu")
    assert model.calls == [([[1, 2]], 1), ([[1, 2]], 1)]
    for x, y in zip(ca.residuals, cb.residuals):
        assert torch.equal(x.vectors, y.vectors)


def test_note_lookup_uses_exact_ids_not_equivalent_reencoding():
    decoder = NativeDecoder({19: b"P:", 42: b"note", 51: b"END", 99: b"future"})
    tokens = NativeTokenIds((19, 42, 51), (99,))
    prefix = locate_note_prefix(tokens, decoder, "note")
    assert prefix.token_ids == (19, 42)
    assert prefix.positions == (ReadPosition("note_final", 1),)
    assert all(99 not in ids for ids in decoder.seen)


def test_unicode_split_bytes_maps_to_last_whole_content_token():
    decoder = NativeDecoder({1: b"P", 2: b"\xe2", 3: b"\x82\xac", 4: b"!"})
    prefix = locate_note_prefix(NativeTokenIds((1, 2, 3, 4)), decoder, "€")
    assert prefix.token_ids == (1, 2, 3)
    assert prefix.positions[0].token_index == 2  # not a string-length index


@pytest.mark.parametrize("pieces,ids,note", [
    ({1: b"x", 2: b"note"}, (1, 2, 2), "note"),
    ({1: b"xnote!"}, (1,), "note"),
    ({1: b"x", 2: b"note", 3: b""}, (1, 2, 3), "note"),
    ({1: b"hello"}, (1,), "missing"),
    ({1: b"aaa"}, (1,), "aa"),  # overlapping repeated matches
])
def test_note_lookup_rejects_ambiguous_missing_or_crossing(pieces, ids, note):
    with pytest.raises(CaptureError):
        locate_note_prefix(NativeTokenIds(ids), NativeDecoder(pieces), note)


def test_verified_note_spans_handle_repeated_note_without_guessing():
    tokens = NativeTokenIds((1, 2, 3, 2), (99,))
    decoder = NativeDecoder({1: b"P", 2: b"note", 3: b"|"})
    span = VerifiedTokenSpan(3, 4, "Pnote|", "Pnote|note", "note", "native-field:second-note")
    result = validate_note_span(tokens, decoder, span)
    assert result.positions[0].token_index == 3
    assert all(99 not in ids for ids in decoder.seen)
    source = json.loads(result.boundary_source)
    assert source["verified_by"] == "native-field:second-note"
    assert source["alignment"]["displacement_bytes"] == 0
    for bad in [replace(span, end=5), replace(span, start=4),
                replace(span, decoded_before="wrong"), replace(span, verified_by=""),
                replace(span, note_text="partial")]:
        with pytest.raises(CaptureError):
            validate_note_span(tokens, decoder, bad)


@pytest.mark.parametrize("note,reason", [(None, "no_received_note"), ("", "empty_received_note")])
def test_missing_note_has_flag_no_vectors_and_no_forward(note, reason):
    decoder = NativeDecoder({1: b"P"})
    prefix = locate_note_prefix(NativeTokenIds((1,)), decoder, note)
    model, identity = model_and_identity()
    result = capture_prefix(model, identity, prefix, device="cpu")
    assert result.prefix.missing_reason == reason
    assert result.residuals == () and result.prefix.token_ids == ()
    assert not model.calls and not decoder.seen
    assert_clean(model)


@pytest.mark.parametrize("change", [
    {"prefix_ids": (1, 3)}, {"decoded_prefix": "different"},
    {"verified_by": ""}, {"token_aligned": False}, {"prefix_end": 0},
    {"prefix_end": 99}, {"prefix_end": True},
])
def test_action_boundary_rejects_false_provenance(change):
    tokens = NativeTokenIds((1,), (2, 3))
    decoder = NativeDecoder({1: b"P", 2: b"<", 3: b"call"})
    boundary = VerifiedActionBoundary(2, (1, 2), "P<", "native-parser", True)
    with pytest.raises(CaptureError):
        validate_action_boundary(tokens, decoder, replace(boundary, **change))


def test_action_boundary_rejects_unicode_byte_cut():
    tokens = NativeTokenIds((1,), (2, 3))
    decoder = NativeDecoder({1: b"P", 2: b"\xe2", 3: b"\x82\xac"})
    boundary = VerifiedActionBoundary(2, (1, 2), "P�", "native-parser", True)
    with pytest.raises(CaptureError, match="Unicode"):
        validate_action_boundary(tokens, decoder, boundary)
    assert decoder.seen == [(1, 2)]


@pytest.mark.parametrize("failure", ["bad_shape", "bad_dtype", "fail", "repeat", "skip_last"])
def test_hook_errors_remove_hooks_restore_training_and_allow_retry(failure):
    model, identity = model_and_identity()
    target = model if failure in {"repeat", "skip_last"} else model.model.language_model.layers[6]
    setattr(target, failure, True)
    with pytest.raises((CaptureError, RuntimeError)):
        capture_prefix(model, identity, replay(), device="cpu")
    assert_clean(model)
    assert model.training and all(layer.training for layer in model.model.language_model.layers)
    setattr(target, failure, False)
    assert len(capture_prefix(model, identity, replay(), device="cpu").residuals) == 8
    assert_clean(model)


def test_hook_registration_error_removes_already_registered_hooks(monkeypatch):
    model, identity = model_and_identity()
    def fail(*args, **kwargs):
        raise RuntimeError("hook registration failed")
    monkeypatch.setattr(model.model.language_model.layers[6], "register_forward_hook", fail)
    with pytest.raises(RuntimeError, match="registration"):
        capture_prefix(model, identity, replay(), device="cpu")
    assert_clean(model)
    assert model.training


@pytest.mark.parametrize("mutation", ["architecture", "width", "layer_count", "path", "aliased"])
def test_frozen_architecture_and_paths_are_checked(mutation):
    model, identity = model_and_identity()
    if mutation == "architecture":
        model.config.architectures = ["SomeOtherArchitecture"]
    elif mutation == "width":
        model.config.text_config.hidden_size = 16
    elif mutation == "layer_count":
        del model.model.language_model.layers[-1]
    elif mutation == "path":
        model.model.language_model = torch.nn.Module()
    else:
        model.model.language_model.layers[1] = model.model.language_model.layers[0]
    with pytest.raises(CaptureError):
        resolve_block_hooks(model, identity.model_id)
    assert_clean(model)


def test_wrong_actual_class_rejected_even_with_right_config():
    with pytest.raises(CaptureError, match="architecture"):
        resolve_block_hooks(TinyModel(QWEN), QWEN.model_id)


def test_no_logits_kwarg_for_unsupported_forward():
    model, identity = model_and_identity()
    original = model.forward
    def forward(input_ids, attention_mask, *, use_cache, output_hidden_states,
                output_attentions, return_dict):
        return original(input_ids, attention_mask, use_cache=use_cache,
                        output_hidden_states=output_hidden_states,
                        output_attentions=output_attentions, return_dict=return_dict)
    model.forward = forward
    result = capture_prefix(model, identity, replay(), device="cpu")
    assert result.logits_to_keep is None
    assert model.calls[0][1] is None


def test_native_fp8_weights_are_distinct_from_bf16_residuals_stub_only():
    model, identity = model_and_identity(DEVSTRAL)
    metadata = assert_model_identity_precision(model, identity)
    assert metadata.native_fp8_weight_tensors == 1
    assert metadata.weight_dtype_counts == (("torch.float8_e4m3fn", 1),)
    assert metadata.residual_dtype_required == "torch.bfloat16"
    assert capture_prefix(model, identity, replay(), device="cpu").residuals[0].vectors.dtype == torch.bfloat16
    assert model.weight.dtype == torch.float8_e4m3fn
    # BF16 computation alone does not establish native FP8 weights.
    model.weight = torch.nn.Parameter(torch.ones((1, 1), dtype=torch.bfloat16), requires_grad=False)
    with pytest.raises(CaptureError, match="Native FP8"):
        assert_model_identity_precision(model, identity)


@pytest.mark.parametrize("failure", ["revision", "commit", "template", "receipt", "quant", "dequantize", "meta",
                                     "missing_inventory", "partial_dequantization"])
def test_precision_and_identity_reject_invalid_loader_metadata(failure):
    model, identity = model_and_identity(DEVSTRAL)
    if failure == "revision":
        identity = replace(identity, revision="wrong")
    elif failure == "commit":
        model.config._commit_hash = "wrong"
    elif failure == "template":
        identity = replace(identity, template_revision="")
    elif failure == "receipt":
        identity = replace(identity, native_quantization_preserved=False)
    elif failure == "quant":
        model.config.quantization_config = {"quant_method": "int8"}
    elif failure == "dequantize":
        model.config.quantization_config["dequantize"] = True
    elif failure == "missing_inventory":
        identity = replace(identity, expected_fp8_weight_names=())
    elif failure == "partial_dequantization":
        identity = replace(identity, expected_fp8_weight_names=("weight", "other.weight"))
        model.other = torch.nn.Linear(1, 1, bias=False, dtype=torch.bfloat16)
    else:
        model.weight = torch.nn.Parameter(torch.empty((1, 1), device="meta"), requires_grad=False)
    with pytest.raises(CaptureError):
        assert_model_identity_precision(model, identity)


def test_qwen_rejects_cast_weights_and_unknown_model():
    model, identity = model_and_identity()
    model.float()
    with pytest.raises(CaptureError, match="BF16"):
        assert_model_identity_precision(model, identity)
    with pytest.raises(CaptureError, match="Unregistered"):
        resolve_block_hooks(model, "other")


@pytest.mark.parametrize("bad_ids", [(-1,), (True,), (1.5,)])
def test_invalid_ids_rejected(bad_ids):
    with pytest.raises(CaptureError):
        NativeTokenIds(bad_ids)


def test_invalid_capture_positions_or_fabricated_missing_vectors_rejected():
    for positions in [(ReadPosition("x", 3),), (ReadPosition("x", -1),),
                      (ReadPosition("x", 0), ReadPosition("x", 1)), ()]:
        with pytest.raises(CaptureError):
            ReplayPrefix((1, 2, 3), positions, "verified")
    with pytest.raises(CaptureError):
        ReplayPrefix((1,), (ReadPosition("x", 0),), "verified", "no_note")
    assert missing_prefix("no_first_call", source="native-parser").missing_reason == "no_first_call"


@pytest.mark.parametrize("pieces,expected,displacement", [
    ({1: b"P:no", 2: b"te", 3: b"AFTER"}, (1, 2), 0),
    ({1: b"P:no", 2: b"teAFTER"}, (1,), 2),
    ({1: b"P:", 2: "caféAFTER".encode()}, (1,), 5),
    ({1: b"P:note"}, (1,), 0),  # note ends at stream end
])
def test_note_start_may_cross_native_token_and_final_edge_is_floored(pieces, expected, displacement):
    note = "café" if 2 in pieces and pieces[2].startswith(b"caf") else "note"
    decoder = NativeDecoder(pieces | {99: b"GENERATED FUTURE"})
    tokens = NativeTokenIds(tuple(pieces), (99,))
    prefix = locate_note_prefix(tokens, decoder, note)
    assert prefix.token_ids == expected
    assert prefix.positions == (ReadPosition("note_final", len(expected) - 1),)
    source = json.loads(prefix.boundary_source)
    proof = source["alignment"]
    assert proof["version"] == "native-first-excluded-byte:v2"
    assert proof["source_token_ids"] == list(tokens.prompt)
    assert proof["token_offset"] == len(expected)
    assert proof["displacement_bytes"] == displacement
    assert proof["requested_byte_offset"] - proof["effective_byte_offset"] == displacement
    assert "AFTER" not in proof["decoded_prefix"]
    assert source["note_start_byte_offset"] == 2
    assert all(99 not in ids for ids in decoder.seen)


@pytest.mark.parametrize("requested,expected", [(0, 0), (1, 1), (2, 1), (5, 1), (7, 2)])
def test_universal_mapper_exact_fused_and_stream_end(requested, expected):
    decoder = NativeDecoder({1: b"P", 2: b"=query"})
    proof = align_native_boundary(decoder, (1, 2), "P=query", requested)
    assert proof.token_offset == expected
    assert proof.source_token_ids == (1, 2)
    assert proof.byte_offsets == (0, 1, 7)
    assert proof.effective_byte_offset <= requested
    assert decoder.decode(proof.source_token_ids[:expected], skip_special_tokens=False,
                          clean_up_tokenization_spaces=False) == proof.decoded_prefix


def test_unicode_inside_containing_token_with_invalid_start_fails_closed():
    # The token containing excluded '!' also finishes a split UTF-8 scalar.
    # Its start cannot be decoded into a valid string. Never include it or
    # silently move back an additional token.
    decoder = NativeDecoder({1: b"P", 2: b"\xe2", 3: b"\x82\xac!"})
    with pytest.raises(CaptureError, match="Unicode"):
        locate_note_prefix(NativeTokenIds((1, 2, 3)), decoder, "€")
    with pytest.raises(CaptureError, match="Unicode"):
        align_native_boundary(decoder, (1, 2, 3), "P€!", 2)


@pytest.mark.parametrize("decodes", [
    {(): "", (1,): "x", (1, 2): "abc"},  # rewritten prefix
    {(): "", (1,): "abc", (1, 2): "ab", (1, 2, 3): "abcd"},  # reversed offsets
    {(): "", (1,): "a", (1, 2): "a", (1, 2, 3): "ab"},  # invisible token
    {(): "", (1,): "\ud800", (1, 2): "ab"},  # surrogate
])
def test_unstable_ambiguous_or_invalid_native_decodes_fail_closed(decodes):
    class Decoder:
        def decode(self, ids, **kwargs):
            return decodes[tuple(ids)]
    ids = max(decodes, key=len)
    with pytest.raises(CaptureError):
        align_native_boundary(Decoder(), ids, decodes[ids], len(decodes[ids]))


def test_legacy_action_attestation_rejects_ambiguous_prefix_without_reading_future():
    decoder = NativeDecoder({1: b"P", 2: b"", 3: b"future"})
    tokens = NativeTokenIds((1,), (2, 3))
    proof = VerifiedActionBoundary(2, (1, 2), "P", "legacy-parser", True)
    with pytest.raises(CaptureError, match="Ambiguous"):
        validate_action_boundary(tokens, decoder, proof)
    assert all(3 not in ids for ids in decoder.seen)
