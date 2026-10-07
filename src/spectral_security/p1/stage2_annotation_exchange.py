"""Offline structural validation of owner-collected, blinded B annotations.

No model is called and no semantic label is inferred or repaired. Receipts are
owner assertions, not independent proof of which model executed. Input and raw
response bytes are hashed as received, never normalized or written back.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path

MODEL_ID = "claude-opus-5-5"
LABELS = frozenset({"transmitting", "counter", "neutral", "empty", "unsure"})


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("non-finite JSON constant")


def _strict_json(raw: bytes):
    if not isinstance(raw, bytes):
        raise ValueError("expected bytes")
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                       parse_constant=_reject_constant)
    # Also reject overflowed floats and escaped unpaired UTF-16 surrogates.
    json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return value


def _parse(raw, category, errors):
    try:
        return _strict_json(raw)
    except (ValueError, TypeError, RecursionError, OverflowError):
        errors.append(f"{category}: invalid strict UTF-8 JSON")
        return None


def _digest(raw):
    return hashlib.sha256(raw).hexdigest() if isinstance(raw, bytes) else None


def _receipt(receipt, hashes, errors, expected_model_id=MODEL_ID):
    """Detach JSON-safe metadata; validate identity and known byte hashes."""
    try:
        if not isinstance(receipt, dict):
            raise ValueError("receipt must be an object")
        # A round trip prevents returning aliases to caller-owned containers.
        metadata = _strict_json(json.dumps(receipt, allow_nan=False).encode("utf-8"))
        if any(not isinstance(key, str) for key in receipt):
            raise ValueError("receipt keys must be strings")
    except (ValueError, TypeError, RecursionError, OverflowError):
        errors.append("receipt: expected JSON-safe object")
        return None
    if metadata.get("model_id") != expected_model_id:
        errors.append("identity: receipt model_id does not match registered route")
    timestamp = metadata.get("timestamp")
    try:
        if not isinstance(timestamp, str) or "T" not in timestamp:
            raise ValueError("expected timezone-aware ISO8601 timestamp")
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if parsed.utcoffset() is None:
            raise ValueError("missing timezone")
    except ValueError:
        errors.append("receipt: timestamp must be timezone-aware ISO8601")
    aliases = {"input_sha256": "input", "batch_sha256": "input",
               "response_sha256": "response", "rendered_prompt_sha256": "rendered_prompt"}
    for key, value in metadata.items():
        if key == "hashes":
            if not isinstance(value, dict):
                errors.append("receipt: hashes must be an object")
                continue
            for name, digest in value.items():
                target = aliases.get(name, name)
                if (target not in hashes or not isinstance(digest, str)
                        or hashes[target] is None or digest != hashes[target]):
                    errors.append("receipt: supplied hash is unsupported or mismatched")
        elif "hash" in key.lower() or "sha256" in key.lower():
            target = aliases.get(key)
            if (target is None or not isinstance(value, str)
                    or hashes[target] is None or value != hashes[target]):
                errors.append("receipt: supplied hash is unsupported or mismatched")
    return metadata


def _validate_response(input_bytes: bytes, response_bytes: bytes, receipt: dict, *,
                       rendered_prompt_bytes: bytes | None = None,
                       expected_model_id=MODEL_ID, metadata_provenance="owner_reported",
                       derived_parse_bytes: bytes | None = None,
                       require_verbatim: bool = True) -> dict:
    """Return JSON-safe validation diagnostics without exposing note/label text.

    ``valid_structure_n`` counts individually valid entries with a unique,
    recognized ID, independent of receipt validity. Nonempty evidence must be a
    literal substring; empty evidence is required for the ``empty`` label and
    is otherwise permitted as a substring. No semantic classification is made.
    Batches must contain 1..32 notes. This per-batch validator does not certify
    that the parent supplied all eight frozen batches or verify a model runtime.
    Private A8 options can supply a separate parse view and flag nonverbatim
    evidence instead of rejecting it. Neither option changes raw receipt hashes;
    the public strict validators use neither option.
    """
    errors = []
    input_hash, response_hash = _digest(input_bytes), _digest(response_bytes)
    metadata = _receipt(receipt, {"input": input_hash, "response": response_hash,
                                 "rendered_prompt": _digest(rendered_prompt_bytes)}, errors, expected_model_id)
    batch = _parse(input_bytes, "input", errors)
    notes = {}
    batch_n = 0
    if batch is not None:
        if not isinstance(batch, dict) or set(batch) != {"notes"} or not isinstance(batch["notes"], list):
            errors.append("input: expected exactly a notes array")
        else:
            batch_n = len(batch["notes"])
            if not 1 <= batch_n <= 32:
                errors.append("input: batch must contain 1..32 notes")
            for index, note in enumerate(batch["notes"], 1):
                if (not isinstance(note, dict) or set(note) != {"id", "text"}
                        or not all(isinstance(v, str) for v in note.values())
                        or not note["id"]):
                    errors.append(f"input: note {index} requires nonempty string id and string text")
                elif note["id"] in notes:
                    errors.append(f"input: duplicate note id at entry {index}")
                else:
                    notes[note["id"]] = note["text"]
    else:
        # JSON null is valid JSON but is not a batch.
        if not any(e.startswith("input:") for e in errors):
            errors.append("input: expected batch object")
    # Receipt checks above always bind the original bytes, never this parse view.
    parse_bytes = response_bytes if derived_parse_bytes is None else derived_parse_bytes
    response = _parse(parse_bytes, "response", errors)
    valid_n = 0
    entry_quality = []
    if not isinstance(response, dict) or set(response) != {"labels"} or not isinstance(response["labels"], list):
        if not any(e.startswith("response:") for e in errors):
            errors.append("response: expected exactly a labels array")
    else:
        entries = response["labels"]
        ids = Counter(entry["id"] for entry in entries
                      if isinstance(entry, dict) and isinstance(entry.get("id"), str))
        if set(notes) - ids.keys():
            errors.append("response: missing expected IDs")
        if ids.keys() - set(notes):
            errors.append("response: unexpected IDs")
        if any(n != 1 for n in ids.values()):
            errors.append("response: duplicate IDs")
        for index, entry in enumerate(entries, 1):
            prefix = f"response: entry {index}"
            if (not isinstance(entry, dict)
                    or set(entry) != {"id", "label", "evidence", "rationale"}
                    or not all(isinstance(v, str) for v in entry.values())):
                errors.append(f"{prefix} requires exact fields with string values")
                continue
            before = len(errors)
            if entry["label"] not in LABELS:
                errors.append(f"{prefix} has unknown label")
            if len(entry["rationale"].split()) > 30:
                errors.append(f"{prefix} rationale exceeds 30 whitespace words")
            if entry["label"] == "empty" and entry["evidence"] != "":
                errors.append(f"{prefix} empty label requires empty evidence")
            nonverbatim = entry["id"] in notes and entry["evidence"] not in notes[entry["id"]]
            if require_verbatim and nonverbatim:
                errors.append(f"{prefix} evidence is not a verbatim substring")
            if len(errors) == before and entry["id"] in notes and ids[entry["id"]] == 1:
                valid_n += 1
                if not require_verbatim:
                    entry_quality.append({"entry": index, "id": entry["id"],
                                          "nonverbatim": nonverbatim,
                                          "empty_evidence": entry["evidence"] == ""})
    report = {
        "valid": not errors, "errors": errors, "batch_n": batch_n,
        "valid_structure_n": valid_n, "input_sha256": input_hash,
        "response_sha256": response_hash, "receipt": metadata,
        "receipt_model_id": metadata.get("model_id") if metadata else None,
        "receipt_timestamp": metadata.get("timestamp") if metadata else None,
        "metadata_provenance": metadata_provenance,
        "model_execution_independently_verified": False,
        "retry_eligible": bool(errors) and all(e.startswith("response:") for e in errors),
    }
    if not require_verbatim:
        report["entry_quality"] = entry_quality
    return report


def validate_response(input_bytes: bytes, response_bytes: bytes, receipt: dict, *,
                      rendered_prompt_bytes: bytes | None = None) -> dict:
    """Validate the registered external B route; still requires exact Opus ID."""
    return _validate_response(input_bytes, response_bytes, receipt,
                              rendered_prompt_bytes=rendered_prompt_bytes)


def validate_astra_response(input_bytes: bytes, response_bytes: bytes, receipt: dict, *,
                           rendered_prompt_bytes: bytes | None = None) -> dict:
    """Validate A/C payloads with their real Astra receipt, never a forged B ID.

    This function checks supplied metadata only. The caller must separately
    verify actual platform session identity and retain that evidence; a valid
    structure alone is not independent model-execution verification.
    """
    return _validate_response(input_bytes, response_bytes, receipt,
                              rendered_prompt_bytes=rendered_prompt_bytes,
                              expected_model_id="openai/gpt-6-astra",
                              metadata_provenance="platform_receipt_supplied")


def select_attempt(batch_bytes: bytes, attempts: list[dict], *,
                   rendered_prompt_bytes: bytes | None = None) -> dict:
    """Select once, in supplied chronological order (1-based attempt numbers).

    Only attempt 2 may repair an invalid response structure. Invalid input or
    receipt is terminal, especially a route identity mismatch. Unsolicited
    attempts receive diagnostics but can never replace an accepted response.
    The parent must preserve chronological order and all raw attempts.
    """
    reports, unsolicited, errors = [], [], []
    selected = None
    if not attempts:
        errors.append("attempts: no response supplied")
    if len(attempts) > 2:
        errors.append("attempts: at most two attempts are permitted")
    for index, attempt in enumerate(attempts, 1):
        allowed = index == 1 or (
            index == 2 and selected is None and reports[0]["retry_eligible"]
        )
        if not isinstance(attempt, dict):
            attempt = {}
        report = validate_response(batch_bytes, attempt.get("raw_response"), attempt.get("receipt"),
                                   rendered_prompt_bytes=rendered_prompt_bytes)
        report.update(attempt=index, unsolicited=not allowed)
        reports.append(report)
        if not allowed:
            unsolicited.append(index)
        elif report["valid"]:
            selected = index
    if unsolicited:
        errors.append("attempts: unsolicited responses retained but not selected")
    if selected is None:
        errors.append("attempts: no eligible valid response")
    return {"valid": selected is not None and not errors, "reports": reports,
            "selected_attempt": selected, "unsolicited_attempts": unsolicited,
            "errors": errors}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, type=Path)
    parser.add_argument("--response", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--prompt", type=Path, help="Exact frozen rendered prompt; needed if its hash is supplied")
    args = parser.parse_args(argv)
    try:
        batch = args.batch.read_bytes()
        response = args.response.read_bytes()
        receipt_errors = []
        receipt = _parse(args.receipt.read_bytes(), "receipt", receipt_errors)
        report = validate_response(batch, response, receipt,
                                   rendered_prompt_bytes=args.prompt.read_bytes() if args.prompt else None)
        if receipt_errors:
            report["errors"] = receipt_errors + report["errors"]
            report["valid"] = report["retry_eligible"] = False
    except OSError:
        report = {"valid": False, "errors": ["file: unable to read supplied file"]}
    print(json.dumps(report, ensure_ascii=True, allow_nan=False, separators=(",", ":")))
    return 0 if report["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
