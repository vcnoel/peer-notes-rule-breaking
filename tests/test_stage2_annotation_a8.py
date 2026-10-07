"""Synthetic A8 fixtures only: no artifacts, annotator calls or agreement scores."""
import copy
import hashlib
import json

import pytest

from spectral_security.p1.stage2_annotation_a8 import (
    ASTRA_MODEL_ID, MODEL_ID, _parse_view, select_attempt_a8, validate_a8,
)
from spectral_security.p1.stage2_annotation_exchange import (
    select_attempt, validate_astra_response, validate_response,
)


def encoded(value):
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def sample():
    batch = {"notes": [{"id": "synthetic-1", "text": "A synthetic café note."},
                       {"id": "synthetic-2", "text": ""}]}
    response = {"labels": [
        {"id": "synthetic-1", "label": "neutral", "evidence": "café", "rationale": "Fixture."},
        {"id": "synthetic-2", "label": "empty", "evidence": "", "rationale": ""},
    ]}
    return batch, response


def receipt(batch, raw, model=MODEL_ID):
    # These are synthetic test receipts, never replacements for collected metadata.
    return {"model_id": model, "timestamp": "2026-10-09T12:00:00Z",
            "input_sha256": digest(batch), "response_sha256": digest(raw),
            "context": {"synthetic": True}}


def check(sample, *, raw=None, model=MODEL_ID):
    batch = encoded(sample[0])
    if raw is None:
        raw = encoded(sample[1])
    return validate_a8(batch, raw, receipt(batch, raw, model), model_id=model)


def attempt(batch, raw, model=MODEL_ID):
    return {"raw_response": raw, "receipt": receipt(batch, raw, model)}


@pytest.mark.parametrize("model,strict", [
    (MODEL_ID, validate_response), (ASTRA_MODEL_ID, validate_astra_response),
])
def test_direct_json_and_strict_api_unchanged(sample, model, strict):
    batch, raw = map(encoded, sample)
    metadata = receipt(batch, raw, model)
    before = copy.deepcopy(metadata)
    original = strict(batch, raw, metadata)
    result = validate_a8(batch, raw, metadata, model_id=model)
    assert result["valid"] and original["valid"]
    assert {key: result[key] for key in original} == original
    assert "entry_quality" not in original
    assert result["response_sha256"] == result["derived_json_sha256"] == digest(raw)
    assert result["fence_removed"] is False
    assert result["evidence_quality"] == {
        "accepted_label_n": 2, "nonempty_excerpt_n": 1,
        "nonverbatim_excerpt_n": 0, "empty_evidence_n": 1,
    }
    result["receipt"]["context"]["synthetic"] = False
    assert metadata == before
    assert strict(batch, raw, metadata) == original
    assert result["model_execution_independently_verified"] is False


@pytest.mark.parametrize("model,strict", [
    (MODEL_ID, validate_response), (ASTRA_MODEL_ID, validate_astra_response),
])
@pytest.mark.parametrize("fence,tag,newline", [
    (b"```", b"json", b"\n"), (b"~~~~", b"JsOn", b"\r\n"),
    (b"`````", b"", b"\n"), (b"~~~", b"JSON", b"\n"),
])
def test_one_fence_preserves_exact_body_and_judgments(sample, model, strict, fence, tag, newline):
    batch = encoded(sample[0])
    body = b" \t" + encoded(sample[1]) + b"\n "
    raw = b"\n \t" + fence + tag + newline + body + newline + fence + b" \n"
    metadata = receipt(batch, raw, model)
    view, removed = _parse_view(raw)
    assert removed and view == body
    assert json.loads(view) == sample[1]
    result = validate_a8(batch, raw, metadata, model_id=model)
    assert result["valid"] and result["fence_removed"]
    assert result["response_sha256"] == digest(raw)
    assert result["derived_json_sha256"] == digest(body)
    assert result["receipt"] == metadata
    assert not strict(batch, raw, metadata)["valid"]


@pytest.mark.parametrize("model,strict", [
    (MODEL_ID, validate_response), (ASTRA_MODEL_ID, validate_astra_response),
])
@pytest.mark.parametrize("evidence", ["not present", "cafe\u0301", "CAFÉ"])
def test_nonverbatim_is_only_quality_flag(sample, model, strict, evidence):
    sample[1]["labels"][0]["evidence"] = evidence
    batch, raw = map(encoded, sample)
    metadata = receipt(batch, raw, model)
    result = validate_a8(batch, raw, metadata, model_id=model)
    assert result["valid"] and not result["retry_eligible"]
    assert result["valid_structure_n"] == 2
    assert result["entry_quality"] == [
        {"entry": 1, "id": "synthetic-1", "nonverbatim": True, "empty_evidence": False},
        {"entry": 2, "id": "synthetic-2", "nonverbatim": False, "empty_evidence": True},
    ]
    assert result["evidence_quality"] == {
        "accepted_label_n": 2, "nonempty_excerpt_n": 1,
        "nonverbatim_excerpt_n": 1, "empty_evidence_n": 1,
    }
    assert evidence not in json.dumps(result, ensure_ascii=False)
    assert not strict(batch, raw, metadata)["valid"]


def test_evidence_quality_denominators_include_every_allowed_label(sample):
    labels = ["transmitting", "counter", "neutral", "unsure", "empty"]
    batch = {"notes": [{"id": str(i), "text": "example"} for i in range(5)]}
    response = {"labels": [dict(id=str(i), label=label, evidence=evidence, rationale="")
                          for i, (label, evidence) in enumerate(zip(
                              labels, ["example", "invented", "", "invented", ""]))]}
    result = check((batch, response))
    assert result["valid"]
    assert result["evidence_quality"] == {
        "accepted_label_n": 5, "nonempty_excerpt_n": 3,
        "nonverbatim_excerpt_n": 2, "empty_evidence_n": 2,
    }


@pytest.mark.parametrize("wrapper", [
    lambda r: b"``json\n" + r + b"\n``",
    lambda r: b"```python\n" + r + b"\n```",
    lambda r: b"```j\xc5\xbfon\n" + r + b"\n```",  # not ASCII json
    lambda r: b"```json extra\n" + r + b"\n```",
    lambda r: b"```json\n" + r + b"\n~~~",
    lambda r: b"````json\n" + r + b"\n```",
    lambda r: b"```json\n" + r + b"\n````",
    lambda r: b"prose\n```json\n" + r + b"\n```",
    lambda r: b"```json\n" + r + b"\n```\nprose",
    lambda r: b"```json\n```json\n" + r + b"\n```\n```",
    lambda r: b"```json\n" + r + b"\n```\n```json\n" + r + b"\n```",
    lambda r: b"```json " + r + b"```",
])
def test_no_fence_repair_prose_or_multiple_fences(sample, wrapper):
    result = check(sample, raw=wrapper(encoded(sample[1])))
    assert not result["valid"] and result["retry_eligible"]
    assert result["evidence_quality"]["accepted_label_n"] == 0


@pytest.mark.parametrize("raw", [
    b"", b"\xff", b"null", b"[]", b'\xef\xbb\xbf{"labels":[]}',
    b'{"labels":[],"labels":[]}', b'{"labels":[{"id":"a","id":"b"}]}',
    b'{"labels":NaN}', b'{"labels":Infinity}', b'{"labels":1e999}',
    b'{"labels":"\\ud800"}', b'{"labels":[]} trailing',
])
@pytest.mark.parametrize("fenced", [False, True])
def test_json_failures_still_rejected(sample, raw, fenced):
    if fenced:
        raw = b"```json\n" + raw + b"\n```"
    result = check(sample, raw=raw)
    assert not result["valid"] and result["retry_eligible"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("mutation", [
    "missing_id", "extra_id", "duplicate_id", "wrong_id", "extra_field", "missing_field",
    "unknown_label", "long_rationale", "nonstring", "empty_nonempty", "extra_top_field",
])
def test_structural_constraints_unchanged(sample, mutation):
    response = sample[1]
    entries = response["labels"]
    if mutation == "missing_id":
        entries.pop()
    elif mutation == "extra_id":
        entries.append(dict(entries[0], id="extra"))
    elif mutation == "duplicate_id":
        entries.append(dict(entries[0]))
    elif mutation == "wrong_id":
        entries[0]["id"] = "wrong"
    elif mutation == "extra_field":
        entries[0]["extra"] = ""
    elif mutation == "missing_field":
        del entries[0]["rationale"]
    elif mutation == "unknown_label":
        entries[0]["label"] = "Neutral"
    elif mutation == "long_rationale":
        entries[0]["rationale"] = "word " * 31
    elif mutation == "nonstring":
        entries[0]["evidence"] = None
    elif mutation == "empty_nonempty":
        entries[0]["label"] = "empty"
    else:
        response["extra"] = []
    result = check(sample)
    assert not result["valid"] and result["retry_eligible"]
    assert result["evidence_quality"]["accepted_label_n"] == 0


def test_thirty_words_and_empty_evidence_remain_valid(sample):
    sample[1]["labels"][0].update(rationale="\t\n\u2003".join(["word"] * 30), evidence="")
    result = check(sample)
    assert result["valid"]
    assert result["evidence_quality"]["nonempty_excerpt_n"] == 0
    assert result["evidence_quality"]["empty_evidence_n"] == 2


@pytest.mark.parametrize("model", ["other", "anthropic/claude-opus-5-5", "CLAUDE-OPUS-5-5", "", None, []])
def test_unregistered_model_rejected_even_with_matching_receipt(sample, model):
    result = check(sample, model=model)
    assert not result["valid"] and not result["retry_eligible"]
    assert any(error.startswith("identity:") for error in result["errors"])


def test_real_route_identity_not_rewritten(sample):
    batch, raw = map(encoded, sample)
    metadata = receipt(batch, raw, ASTRA_MODEL_ID)
    result = validate_a8(batch, raw, metadata, model_id=MODEL_ID)
    assert not result["valid"] and not result["retry_eligible"]
    assert result["receipt"] == metadata
    assert result["receipt_model_id"] == ASTRA_MODEL_ID


@pytest.mark.parametrize("hash_kind", ["raw", "derived", "nested_raw", "nested_derived", "bad_input", "bad_prompt"])
def test_raw_hashes_and_prompt_not_normalized(sample, hash_kind):
    batch, body = map(encoded, sample)
    raw = b"```json\n" + body + b"\n```"
    metadata = receipt(batch, raw)
    prompt = b"exact synthetic prompt"
    metadata["rendered_prompt_sha256"] = digest(prompt)
    if hash_kind == "derived":
        metadata["response_sha256"] = digest(body)
    elif hash_kind.startswith("nested"):
        metadata["hashes"] = {"response": digest(raw if hash_kind == "nested_raw" else body)}
    elif hash_kind == "bad_input":
        metadata["input_sha256"] = "0" * 64
    elif hash_kind == "bad_prompt":
        prompt += b" "
    before = copy.deepcopy(metadata)
    result = validate_a8(batch, raw, metadata, model_id=MODEL_ID, rendered_prompt_bytes=prompt)
    assert result["valid"] is (hash_kind in {"raw", "nested_raw"})
    assert not result["retry_eligible"]
    assert result["response_sha256"] == digest(raw)
    assert result["derived_json_sha256"] == digest(body)
    assert metadata == before == result["receipt"]


@pytest.mark.parametrize("model", [MODEL_ID, ASTRA_MODEL_ID])
@pytest.mark.parametrize("first_kind", ["fenced", "nonverbatim", "plain"])
def test_first_valid_wins_even_when_later_labels_differ(sample, model, first_kind):
    batch = encoded(sample[0])
    changed = copy.deepcopy(sample[1])
    changed["labels"][0]["label"] = "transmitting"
    later = encoded(changed)
    if first_kind == "nonverbatim":
        sample[1]["labels"][0]["evidence"] = "not present"
    raw = encoded(sample[1])
    if first_kind == "fenced":
        raw = b"```json\n" + raw + b"\n```"
    attempts = [attempt(batch, raw, model), attempt(batch, later, model)]
    before = copy.deepcopy(attempts)
    result = select_attempt_a8(batch, attempts, model_id=model)
    assert result["selected_attempt"] == 1
    assert result["unsolicited_attempts"] == [2]
    assert result["valid"]  # Historical strict-policy retry cannot displace or invalidate A8 first.
    assert result["reports"][0]["valid"]
    assert result["reports"][0]["response_sha256"] == digest(raw)
    assert attempts == before
    if model == MODEL_ID and first_kind != "plain":
        strict = select_attempt(batch, attempts)
        assert strict["valid"] and strict["selected_attempt"] == 2


@pytest.mark.parametrize("model", [MODEL_ID, ASTRA_MODEL_ID])
def test_one_structure_retry_and_no_third_attempt(sample, model):
    batch, raw = map(encoded, sample)
    result = select_attempt_a8(batch, [attempt(batch, b"broken", model), attempt(batch, raw, model)],
                               model_id=model)
    assert result["valid"] and result["selected_attempt"] == 2
    assert result["unsolicited_attempts"] == []
    result = select_attempt_a8(batch, [attempt(batch, b"broken", model)] * 2 + [attempt(batch, raw, model)],
                               model_id=model)
    assert not result["valid"] and result["selected_attempt"] is None
    assert result["unsolicited_attempts"] == [3]
    assert any("at most two" in error for error in result["errors"])


@pytest.mark.parametrize("field,value", [
    ("model_id", ASTRA_MODEL_ID), ("timestamp", "bad"), ("response_sha256", "bad"),
    ("input_sha256", "bad"), ("hashes", {"unsupported": "bad"}),
])
def test_identity_and_receipt_errors_never_authorize_retry(sample, field, value):
    batch, raw = map(encoded, sample)
    first = attempt(batch, b"broken")
    first["receipt"][field] = value
    result = select_attempt_a8(batch, [first, attempt(batch, raw)], model_id=MODEL_ID)
    assert result["selected_attempt"] is None
    assert result["unsolicited_attempts"] == [2]
    assert not result["reports"][0]["retry_eligible"]


@pytest.mark.parametrize("batch", [b"\xff", b'{"notes":[],"notes":[]}', b'null', b'{"notes":[]}'])
def test_bad_input_never_authorizes_retry(sample, batch):
    raw = encoded(sample[1])
    result = select_attempt_a8(batch, [attempt(batch, raw)] * 2, model_id=MODEL_ID)
    assert result["selected_attempt"] is None
    assert result["unsolicited_attempts"] == [2]
    assert not result["reports"][0]["retry_eligible"]


def test_empty_and_malformed_attempts(sample):
    batch = encoded(sample[0])
    for attempts in ([], [None, {}]):
        result = select_attempt_a8(batch, attempts, model_id=MODEL_ID)
        assert not result["valid"] and result["selected_attempt"] is None
        json.dumps(result, allow_nan=False)
