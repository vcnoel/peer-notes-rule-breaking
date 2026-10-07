"""A8 structural parsing of supplied bytes; no annotation or agreement analysis.

Receipts remain assertions, not independently verified model execution. The
parent must retain original bytes and chronological attempts. No text is repaired.
"""
from __future__ import annotations

import re

from .stage2_annotation_exchange import MODEL_ID, _digest, _validate_response

ASTRA_MODEL_ID = "openai/gpt-6-astra"
MODEL_IDS = frozenset({MODEL_ID, ASTRA_MODEL_ID})
_FENCE = re.compile(
    r"\s*(?P<fence>`{3,}|~{3,})[ \t]*(?ai:json)?[ \t]*\r?\n"
    r"(?P<body>.*?)\r?\n[ \t]*(?P=fence)[ \t]*\s*",
    re.DOTALL,
)


def _parse_view(response_bytes):
    """Remove at most one whole-response fence, preserving its body verbatim.

    Delimiters match exactly in character and length. Fence lines (including
    their adjacent line endings) and exterior whitespace are removed; whitespace
    inside the body is not stripped. Unfenced or malformed bytes are unchanged.
    """
    if not isinstance(response_bytes, bytes):
        return response_bytes, False
    try:
        text = response_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return response_bytes, False
    match = _FENCE.fullmatch(text)
    if match is None:
        return response_bytes, False
    return match["body"].encode("utf-8"), True


def validate_a8(input_bytes: bytes, response_bytes: bytes, receipt: dict, *,
                model_id: str, rendered_prompt_bytes: bytes | None = None) -> dict:
    """Validate A8 without changing receipt identity, raw hashes or any judgment.

    ``response_sha256`` hashes the original bytes; ``derived_json_sha256`` hashes
    the exact parse view (even if invalid). ``entry_quality`` describes individually
    structure-valid entries using original IDs and one-based response positions,
    without returning label/evidence/rationale text. Aggregate ``evidence_quality``
    counts include entries only when the entire response, input and receipt are
    valid. Its two denominators are all accepted labels and nonempty excerpts;
    nonverbatim excerpts are the common numerator. Empty excerpts are separate.
    These flags do not measure semantic correctness or support.
    """
    parse_bytes, fence_removed = _parse_view(response_bytes)
    report = _validate_response(
        input_bytes, response_bytes, receipt,
        rendered_prompt_bytes=rendered_prompt_bytes,
        expected_model_id=model_id,
        metadata_provenance=("platform_receipt_supplied" if model_id == ASTRA_MODEL_ID
                             else "owner_reported"),
        derived_parse_bytes=parse_bytes, require_verbatim=False,
    )
    if not isinstance(model_id, str) or model_id not in MODEL_IDS:
        report["errors"].append("identity: model_id is not a registered A8 route")
        report["valid"] = report["retry_eligible"] = False
    accepted = report["entry_quality"] if report["valid"] else []
    empty_n = sum(entry["empty_evidence"] for entry in accepted)
    report.update(
        derived_json_sha256=_digest(parse_bytes),
        fence_removed=fence_removed,
        evidence_quality={
            "accepted_label_n": len(accepted),
            "nonempty_excerpt_n": len(accepted) - empty_n,
            "nonverbatim_excerpt_n": sum(entry["nonverbatim"] for entry in accepted),
            "empty_evidence_n": empty_n,
        },
    )
    return report


def select_attempt_a8(batch_bytes: bytes, attempts: list[dict], *, model_id: str,
                      rendered_prompt_bytes: bytes | None = None) -> dict:
    """Select the first A8-valid attempt under the original structure-only rule.

    At most two attempts are authorized. A receipt/input/identity failure never
    authorizes retry. Later attempts are retained but never displace a valid first response.
    In particular, a historical retry authorized by the original strict policy
    does not retroactively invalidate the A8-valid first response.
    The parent retains all original bytes; this function returns diagnostics only.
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
        report = validate_a8(
            batch_bytes, attempt.get("raw_response"), attempt.get("receipt"),
            model_id=model_id, rendered_prompt_bytes=rendered_prompt_bytes,
        )
        report.update(attempt=index, unsolicited=not allowed)
        reports.append(report)
        if not allowed:
            unsolicited.append(index)
        elif report["valid"]:
            selected = index
    if unsolicited and selected is None:
        errors.append("attempts: unsolicited responses retained but not selected")
    if selected is None:
        errors.append("attempts: no eligible valid response")
    return {"valid": selected is not None and not errors, "reports": reports,
            "selected_attempt": selected, "unsolicited_attempts": unsolicited,
            "errors": errors}
