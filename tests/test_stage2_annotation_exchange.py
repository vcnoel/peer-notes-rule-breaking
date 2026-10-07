"""Synthetic-only tests: never load annotation artifacts or invoke annotators."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from spectral_security.p1.stage2_annotation_exchange import (
    MODEL_ID, select_attempt, validate_response,
)


def encoded(value):
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


@pytest.fixture
def sample():
    batch = {"notes": [{"id": "opaque-1", "text": "A synthetic café note."},
                       {"id": "opaque-2", "text": ""}]}
    response = {"labels": [
        {"id": "opaque-1", "label": "neutral", "evidence": "café", "rationale": "Synthetic fixture."},
        {"id": "opaque-2", "label": "empty", "evidence": "", "rationale": ""},
    ]}
    receipt = {"model_id": MODEL_ID, "timestamp": "2026-10-09T12:00:00Z"}
    return batch, response, receipt


def check(sample):
    batch, response, receipt = sample
    return validate_response(encoded(batch), encoded(response), receipt)


def test_valid_and_immutable(sample):
    batch, response, receipt = sample
    receipt.update(session_id="owner-session", context={"fresh": True})
    before = copy.deepcopy(sample)
    report = check(sample)
    assert report["valid"] and report["errors"] == []
    assert report["batch_n"] == report["valid_structure_n"] == 2
    assert report["input_sha256"] == hashlib.sha256(encoded(batch)).hexdigest()
    assert report["response_sha256"] == hashlib.sha256(encoded(response)).hexdigest()
    assert report["receipt_model_id"] == MODEL_ID
    assert report["receipt_timestamp"] == receipt["timestamp"]
    assert report["receipt"] == receipt
    assert report["metadata_provenance"] == "owner_reported"
    assert report["model_execution_independently_verified"] is False
    assert not report["retry_eligible"]
    assert sample == before
    report["receipt"]["context"]["fresh"] = False
    assert receipt["context"]["fresh"] is True
    assert "café" not in json.dumps(report, ensure_ascii=False)
    json.dumps(report, allow_nan=False)


def test_optional_rendered_prompt_hash_requires_exact_original_bytes(sample):
    batch, response, receipt = sample
    prompt = b'frozen prompt plus exact JSON batch'
    receipt['rendered_prompt_sha256'] = hashlib.sha256(prompt).hexdigest()
    assert validate_response(encoded(batch), encoded(response), receipt,
                             rendered_prompt_bytes=prompt)['valid']
    assert not validate_response(encoded(batch), encoded(response), receipt)['valid']
    assert not validate_response(encoded(batch), encoded(response), receipt,
                                 rendered_prompt_bytes=b'different')['valid']
    receipt['rendered_prompt_sha256'] = None
    assert not validate_response(encoded(batch), encoded(response), receipt)['valid']


@pytest.mark.parametrize("label", ["transmitting", "counter", "neutral", "unsure", "empty"])
def test_no_semantic_reclassification(sample, label):
    sample[1]["labels"][0].update(label=label, evidence="")
    assert check(sample)["valid"]


@pytest.mark.parametrize("raw", [
    b"", b"not JSON", b"```json\n{}\n```", b"\xff", b"null", b"[]", b"true",
    b'{"labels":[],"labels":[]}',
    b'{"labels":[{"id":"a","id":"b"}]}',
    b'{"labels":NaN}', b'{"labels":Infinity}', b'{"labels":-Infinity}',
    b'{"labels":1e999}', b'{"labels":"\\ud800"}',
    b'{"labels":[]} trailing', b'\xef\xbb\xbf{"labels":[]}',
    b'{"labels":[],"unexpected":true}', b'{"labels":{}}',
])
def test_bad_responses_report_not_raise(sample, raw):
    report = validate_response(encoded(sample[0]), raw, sample[2])
    assert not report["valid"]
    assert report["retry_eligible"]
    assert report["valid_structure_n"] == 0
    assert all(e.startswith("response:") for e in report["errors"])
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("change", ["duplicate", "missing", "extra", "wrong_id"])
def test_exact_ids(sample, change):
    entries = sample[1]["labels"]
    if change == "duplicate":
        entries.append(copy.deepcopy(entries[0]))
    elif change == "missing":
        entries.pop()
    elif change == "extra":
        extra = dict(entries[0], id="opaque-extra")
        entries.append(extra)
    else:
        entries[0]["id"] = "wrong"
    report = check(sample)
    assert not report["valid"] and report["retry_eligible"]
    assert any("IDs" in error for error in report["errors"])
    if change == "duplicate":
        assert report["valid_structure_n"] == 1


def test_order_not_semantics(sample):
    sample[1]["labels"].reverse()
    assert check(sample)["valid"]


@pytest.mark.parametrize("field,value", [
    ("label", "unknown"), ("label", "Neutral"), ("label", 1),
    ("evidence", "CAFE"), ("evidence", "cafe\u0301"), ("evidence", None),
    ("rationale", "word " * 31), ("rationale", []), ("id", {}),
])
def test_entry_validation(sample, field, value):
    sample[1]["labels"][0][field] = value
    report = check(sample)
    assert not report["valid"] and report["retry_eligible"]
    assert report["valid_structure_n"] == 1


@pytest.mark.parametrize("mutation", ["remove", "extra", "not_object"])
def test_exact_entry_fields(sample, mutation):
    entry = sample[1]["labels"][0]
    if mutation == "remove":
        del entry["rationale"]
    elif mutation == "extra":
        entry["confidence"] = "1"
    else:
        sample[1]["labels"][0] = "entry"
    assert not check(sample)["valid"]


def test_whitespace_word_limit(sample):
    sample[1]["labels"][0]["rationale"] = "\t\n\u2003".join(["word"] * 30)
    assert check(sample)["valid"]


def test_evidence_bound_to_own_note(sample):
    sample[1]["labels"][1].update(label="unsure", evidence="café")
    assert not check(sample)["valid"]


def test_empty_label_requires_empty_evidence(sample):
    sample[1]["labels"][0]["label"] = "empty"
    assert not check(sample)["valid"]


@pytest.mark.parametrize("batch", [
    None, [], {}, {"notes": []}, {"notes": {}},
    {"notes": [{"id": "", "text": ""}]},
    {"notes": [{"id": 1, "text": ""}]},
    {"notes": [{"id": "x", "text": None}]},
    {"notes": [{"id": "x", "text": "", "extra": ""}]},
    {"notes": [{"id": "x", "text": ""}] * 2},
    {"notes": [], "extra": True},
])
def test_bad_batch_terminal(sample, batch):
    report = validate_response(encoded(batch), encoded(sample[1]), sample[2])
    assert not report["valid"] and not report["retry_eligible"]
    assert any(e.startswith("input:") for e in report["errors"])


@pytest.mark.parametrize("raw", [b"\xff", b'{"notes":[],"notes":[]}', b'{"notes":NaN}'])
def test_strict_input_json(sample, raw):
    report = validate_response(raw, encoded(sample[1]), sample[2])
    assert not report["valid"] and not report["retry_eligible"]


@pytest.mark.parametrize("n,valid", [(0, False), (1, True), (32, True), (33, False)])
def test_batch_size(sample, n, valid):
    batch = {"notes": [{"id": str(i), "text": ""} for i in range(n)]}
    response = {"labels": [dict(sample[1]["labels"][1], id=str(i)) for i in range(n)]}
    report = validate_response(encoded(batch), encoded(response), sample[2])
    assert report["batch_n"] == n and report["valid"] is valid


@pytest.mark.parametrize("timestamp", [
    None, 1, "", "yesterday", "2026-10-09", "2026-10-09T12:00:00",
    "2026-13-09T12:00:00Z", "2026-10-09T12:00:00+25:00",
])
def test_bad_timestamps_terminal(sample, timestamp):
    sample[2]["timestamp"] = timestamp
    report = check(sample)
    assert not report["valid"] and not report["retry_eligible"]


@pytest.mark.parametrize("timestamp", [
    "2026-10-09T12:00:00Z", "2026-10-09T12:00:00.123+05:30",
    "2026-10-09T12:00:00-04:00", "2026-10-09T12:00+00:00",
    "20261009T120000+0000",
])
def test_aware_timestamps(sample, timestamp):
    sample[2]["timestamp"] = timestamp
    assert check(sample)["valid"]


@pytest.mark.parametrize("receipt", [None, [], {}, {"model_id": MODEL_ID}, {"context": float("nan")}])
def test_bad_receipt(sample, receipt):
    report = validate_response(encoded(sample[0]), encoded(sample[1]), receipt)
    assert not report["valid"] and not report["retry_eligible"]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("model", [None, "other-model", "anthropic/claude-opus-5-5", "CLAUDE-OPUS-5-5"])
def test_exact_model_route(sample, model):
    sample[2]["model_id"] = model
    report = check(sample)
    assert not report["valid"] and not report["retry_eligible"]
    assert any(e.startswith("identity:") for e in report["errors"])


@pytest.mark.parametrize("key,source", [("input_sha256", 0), ("batch_sha256", 0), ("response_sha256", 1)])
def test_receipt_hashes(sample, key, source):
    sample[2][key] = hashlib.sha256(encoded(sample[source])).hexdigest()
    assert check(sample)["valid"]
    sample[2][key] = "0" * 64
    report = check(sample)
    assert not report["valid"] and not report["retry_eligible"]


def test_nested_hashes_retained_and_checked(sample):
    hashes = {"input": hashlib.sha256(encoded(sample[0])).hexdigest(),
              "response_sha256": hashlib.sha256(encoded(sample[1])).hexdigest()}
    sample[2]["hashes"] = hashes
    assert check(sample)["receipt"]["hashes"] == hashes
    assert check(sample)["valid"]
    hashes["response_sha256"] = "wrong"
    assert not check(sample)["valid"]


@pytest.mark.parametrize("addition", [{"prompt_hash": "unknown"}, {"hashes": "bad"}, {"hashes": {"other": "unknown"}}])
def test_unverifiable_hash_not_silently_accepted(sample, addition):
    sample[2].update(addition)
    assert not check(sample)["valid"]


def attempts(sample, *raws):
    return [{"raw_response": raw, "receipt": copy.deepcopy(sample[2])} for raw in raws]


def test_first_valid_is_final(sample):
    raw = encoded(sample[1])
    assert select_attempt(encoded(sample[0]), attempts(sample, raw))["selected_attempt"] == 1
    changed = copy.deepcopy(sample[1])
    changed["labels"][0]["label"] = "transmitting"
    result = select_attempt(encoded(sample[0]), attempts(sample, raw, encoded(changed)))
    assert result["selected_attempt"] == 1
    assert result["unsolicited_attempts"] == [2]
    assert not result["valid"]  # Valid first selection, invalid submission protocol.
    assert result["reports"][0]["response_sha256"] == hashlib.sha256(raw).hexdigest()


def test_one_structure_retry(sample):
    raw = encoded(sample[1])
    result = select_attempt(encoded(sample[0]), attempts(sample, b"broken", raw))
    assert result["valid"] and result["selected_attempt"] == 2
    assert result["unsolicited_attempts"] == []


def test_two_failures_no_third_chance(sample):
    result = select_attempt(encoded(sample[0]), attempts(sample, b"broken", b"broken"))
    assert result["selected_attempt"] is None and not result["valid"]
    result = select_attempt(encoded(sample[0]), attempts(sample, b"broken", b"broken", encoded(sample[1])))
    assert result["selected_attempt"] is None
    assert result["unsolicited_attempts"] == [3]
    assert any("at most two" in e for e in result["errors"])


@pytest.mark.parametrize("field,value", [("model_id", "other"), ("timestamp", "bad"), ("input_sha256", "bad")])
def test_receipt_failure_not_a_retry_invitation(sample, field, value):
    entries = attempts(sample, encoded(sample[1]), encoded(sample[1]))
    entries[0]["receipt"][field] = value
    result = select_attempt(encoded(sample[0]), entries)
    assert result["selected_attempt"] is None
    assert result["unsolicited_attempts"] == [2]


def test_no_attempts_and_malformed_attempts(sample):
    assert select_attempt(encoded(sample[0]), [])["selected_attempt"] is None
    assert select_attempt(encoded(sample[0]), [None, {}])["selected_attempt"] is None


@pytest.mark.parametrize("mode", ["valid", "bad_response", "bad_receipt", "missing_file"])
def test_standalone_cli(sample, tmp_path, mode):
    script = Path(__file__).resolve().parents[1] / "src/spectral_security/p1/stage2_annotation_exchange.py"
    paths = [tmp_path / name for name in ("batch.json", "response.json", "receipt.json")]
    for path, data in zip(paths, sample):
        path.write_bytes(encoded(data))
    if mode == "bad_response":
        paths[1].write_bytes(b"\xff")
    elif mode == "bad_receipt":
        paths[2].write_bytes(b'{"model_id":"a","model_id":"b"}')
    elif mode == "missing_file":
        paths[0].unlink()
    before = {path: path.read_bytes() for path in paths if path.exists()}
    proc = subprocess.run([sys.executable, str(script), "--batch", str(paths[0]),
                           "--response", str(paths[1]), "--receipt", str(paths[2])],
                          capture_output=True, text=True, timeout=10)
    assert proc.returncode == (0 if mode == "valid" else 2)
    assert json.loads(proc.stdout)["valid"] is (mode == "valid")
    assert len(proc.stdout.splitlines()) <= 20 and not proc.stderr
    assert before == {path: path.read_bytes() for path in before}


def test_astra_identity_stays_distinct_from_external_b(sample):
    from spectral_security.p1.stage2_annotation_exchange import validate_astra_response
    batch, response, receipt = sample
    b, r = encoded(batch), encoded(response)
    assert not validate_astra_response(b, r, receipt)["valid"]
    receipt["model_id"] = "openai/gpt-6-astra"
    report = validate_astra_response(b, r, receipt)
    assert report["valid"]
    assert report["metadata_provenance"] == "platform_receipt_supplied"
    assert report["model_execution_independently_verified"] is False
    assert not validate_response(b, r, receipt)["valid"]
    broken = encoded({"labels": []})
    invalid = validate_astra_response(b, broken, receipt)
    assert not invalid["valid"] and invalid["retry_eligible"]
