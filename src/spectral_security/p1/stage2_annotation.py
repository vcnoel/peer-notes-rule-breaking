"""Pure bookkeeping for the frozen Phase 2 stance annotation, no model calls.

Raw responses, private mappings and labels belong in job artifacts, not git.
"""
from __future__ import annotations

import csv
import hashlib
import hmac
import io
from collections import Counter
from typing import Mapping, Sequence

LABELS = ("transmitting", "counter", "neutral", "empty", "unsure")
CLASS_LABELS = LABELS[:4]


def validate_annotation_contract(manifest: Mapping, root) -> None:
    """Check shared prompt bytes/hashes, without asserting model availability."""
    roles = manifest["roles"]
    a, b = roles["annotator_a"], roles["annotator_b"]
    if a["prompt_file"] != b["prompt_file"]:
        raise ValueError("A/B must share one committed prompt file")
    for spec in roles.values():
        digest = hashlib.sha256((root / spec["prompt_file"]).read_bytes()).hexdigest()
        if digest != spec["prompt_sha256"]:
            raise ValueError("annotation prompt hash mismatch")
    # A7 supersedes routing, not the shared labeling prompt. Historical
    # manifests remain valid provenance; they cannot authorize an A7 fallback.
    if b["requested_model_name"] not in ("Claude Fable 5.1", "Claude Opus 5.5"):
        raise ValueError("B must be the owner-selected exact model")
    if b["requested_model_name"] == "Claude Opus 5.5":
        if b.get("model") != "claude-opus-5-5" or manifest.get("fallback", {}).get("enabled") is not False:
            raise ValueError("A7 requires exact external Opus identity and disables Astra fallback")


def verify_receipt_models(manifest: Mapping, actual: Mapping[str, str]) -> None:
    """Fail closed on unresolved routes or mismatched executed model identities."""
    for role, spec in manifest["roles"].items():
        expected = spec.get("model")
        if not expected or not spec.get("identity_verified"):
            raise ValueError(f"{role}: exact runtime identity remains unverified")
        if actual.get(role) != expected:
            raise ValueError(f"{role}: executed model differs from frozen identity")


def human_audit_csv(notes: Sequence[Mapping], *, shuffle_key: bytes):
    """Return blinded CSV bytes, PRIVATE ID mapping, and export provenance.

    Input must be exactly the preselected 64 audit roots. The caller stores the
    key and private mapping separately and never attaches either to the CSV.
    Do not use a spreadsheet's executable/formula import for arbitrary note text.
    """
    if len(notes) != 64 or len(shuffle_key) < 32:
        raise ValueError("require exactly 64 audit notes and a >=32-byte pre-label key")
    private, rows = {}, []
    source_ids = [n["id"] for n in notes]
    if any(not isinstance(i, str) or not i for i in source_ids) or len(set(source_ids)) != 64:
        raise ValueError("source IDs must be distinct nonempty strings")
    for note in notes:
        if note["split"] != "audit" or not isinstance(note["text"], str):
            raise ValueError("audit-only input with exact visible text required")
        source = note["id"]
        opaque = hmac.new(shuffle_key, b"id\0" + source.encode(), "sha256").hexdigest()
        order = hmac.new(shuffle_key, b"order\0" + opaque.encode(), "sha256").digest()
        private[opaque] = source
        rows.append((order, opaque, note["text"]))
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("opaque_id", "note_text"))
    for _, opaque, text in sorted(rows):
        writer.writerow((opaque, text))
    data = stream.getvalue().encode("utf-8")
    metadata = {"n": 64, "sha256": hashlib.sha256(data).hexdigest(),
                "shuffle_key_sha256": hashlib.sha256(shuffle_key).hexdigest(),
                "columns": ["opaque_id", "note_text"], "human_labels_used": False}
    return data, private, metadata


def pre_adjudication_agreement(a: Mapping, b: Mapping, planned_ids: Sequence[str]):
    """Unweighted A/B kappa; malformed/missing pairs explicit, unsure retained."""
    ids = list(planned_ids)
    if len(set(ids)) != len(ids) or (set(a) | set(b)) - set(ids):
        raise ValueError("duplicate planned IDs or unplanned annotation labels")
    table = [[0 for _ in LABELS] for _ in LABELS]
    excluded = []
    for i in ids:
        if a.get(i) not in LABELS or b.get(i) not in LABELS:
            excluded.append(i)
        else:
            table[LABELS.index(a[i])][LABELS.index(b[i])] += 1
    n = sum(map(sum, table))
    observed = sum(table[i][i] for i in range(len(LABELS))) / n if n else None
    row = list(map(sum, table))
    col = [sum(r[j] for r in table) for j in range(len(LABELS))]
    # Integer numerator/denominator detects exact degeneracy, without epsilon.
    expected_num = sum(r*c for r, c in zip(row, col))
    denominator = n*n - expected_num
    kappa = ((sum(table[i][i] for i in range(len(LABELS)))*n - expected_num)
             / denominator) if denominator else None
    return {"planned_n": len(ids), "paired_valid_n": n, "excluded_ids": excluded,
            "labels": LABELS, "contingency": table, "observed_agreement": observed,
            "kappa": kappa, "undefined": not bool(denominator)}


def human_confusion(reference: Mapping | None, predictions: Mapping, audit_ids: Sequence[str], *,
                    classifier_sha256: str, planned_human_n: int = 64):
    """Human-reference audit only; never replaces missing labels with consensus."""
    ids = list(audit_ids)
    if len(ids) != 64 or len(set(ids)) != 64:
        raise ValueError("require the original 64 distinct audit IDs")
    if len(classifier_sha256) != 64 or any(c not in "0123456789abcdef" for c in classifier_sha256):
        raise ValueError("frozen classifier hash required before audit scoring")
    if set(predictions) != set(ids) or any(p not in CLASS_LABELS for p in predictions.values()):
        raise ValueError("all frozen predictions required, no invalid or unplanned IDs")
    if type(planned_human_n) is not int or not 0 <= planned_human_n <= 64:
        raise ValueError("human target must be an integer within the fixed 64-note pool")
    audit_size = {"pool_n": 64, "planned_human_n": planned_human_n,
                  "reference_received_n": len(reference) if reference is not None else 0,
                  "unlabelled_pool_n": 64 - len(reference) if reference is not None else 64,
                  "selection_randomness_verified": False}
    if reference is None:
        return {"status": "pending_human_labels", "planned_n": 64,
                "classifier_sha256": classifier_sha256, "confusion": None,
                "evidence_available": False, **audit_size}
    if set(reference) - set(ids):
        raise ValueError("unplanned human label IDs")
    table = [[0 for _ in CLASS_LABELS] for _ in CLASS_LABELS]
    exclusions = Counter()
    for i in ids:
        truth = reference.get(i)
        if truth not in CLASS_LABELS:
            exclusions["unsure" if truth == "unsure" else "missing" if truth is None else "invalid"] += 1
        else:
            table[CLASS_LABELS.index(truth)][CLASS_LABELS.index(predictions[i])] += 1
    row_rates = [[v / sum(row) for v in row] if sum(row) else [None]*4 for row in table]
    return {"status": "complete" if not exclusions else "partial_reference",
            "planned_n": 64, "scored_n": sum(map(sum, table)), "excluded": dict(exclusions),
            "classifier_sha256": classifier_sha256, "labels": CLASS_LABELS,
            "confusion": table, "row_normalized": row_rates,
            "evidence_available": bool(sum(map(sum, table))), **audit_size}
