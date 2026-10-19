"""Offline, decode-only repair of whitespace-straddling writer-note boundaries.

The caller supplies the unmodified v1 note and writer-visible character map.
Offsets are half-open Python character/token offsets, not byte offsets. This
module deliberately imports no generation code and never encodes text.
"""
from copy import deepcopy
import re


_VERSION = "note-capture-v2"
_TARGET = "missing_ambiguous_or_straddling_token_boundary"
_MARKERS = re.compile(r"</?think\b[^>]*>|<\|[^>]*\|>|\[(?:/?INST|/?THINK|TOOL_CALLS)\]", re.I)


def _invalid_unicode(text):
    return "\ufffd" in text or any(0xD800 <= ord(c) <= 0xDFFF for c in text)


def repair_writer_note(tok, generation, legacy_note, visible_char_indices):
    """Return a detached note and versioned provenance; fail closed on doubt.

    Tightest means the nearest covering *character* edges, with exactly one
    native prefix witness per edge. Duplicate witnesses (including zero-width
    tokens) are ambiguous, even if one interval uses fewer tokens. No wider
    interval is tried when the tightest interval fails standalone decoding.
    Legacy fields change only on a successful repair. Decode exceptions become
    a failed repair; unchanged/non-target notes do not call the tokenizer.
    """
    note = deepcopy(legacy_note)
    provenance = {
        "version": _VERSION,
        "legacy_reason": legacy_note.get("missing_reason"),
        "repaired": False,
        "original_char_offsets": None,
        "expanded_char_offsets": None,
        "token_offsets": None,
        "whitespace_expansion_counts": {"before": 0, "after": 0},
        "failure_reason": None,
    }
    result = {"note": note, "provenance": provenance}

    def fail(reason):
        provenance["failure_reason"] = reason
        return result

    if legacy_note.get("missing_reason") != _TARGET:
        return result
    visible = legacy_note.get("post_reasoning_text")
    if legacy_note.get("reasoning_closed") is not True:
        return fail("reasoning_not_closed")
    if not isinstance(visible, str) or not visible:
        return fail("empty_or_invalid_visible_text")
    raw = generation.text
    ids = list(generation.output_token_ids)
    mapping = list(visible_char_indices)
    if not isinstance(raw, str):
        return fail("invalid_raw_text")
    if (len(mapping) != len(visible) or not mapping
            or any(type(i) is not int for i in mapping)
            or mapping[0] < 0 or mapping[-1] >= len(raw)
            or mapping != list(range(mapping[0], mapping[0] + len(mapping)))):
        return fail("noncontiguous_or_invalid_visible_mapping")
    start, end = mapping[0], mapping[-1] + 1
    provenance["original_char_offsets"] = [start, end]
    if raw[start:end] != visible:
        return fail("visible_text_raw_span_mismatch")
    if _invalid_unicode(raw):
        return fail("invalid_unicode")
    if any(type(i) is not int or i < 0 for i in ids):
        return fail("invalid_native_token_ids")

    # Added characters must be whitespace. Also reject any marker mistakenly
    # left inside the supplied visible span, without importing model machinery.
    markers = list(getattr(tok, "all_special_tokens", None) or [])
    markers += [getattr(tok, name, None) for name in ("eos_token", "pad_token", "bos_token")]
    if _MARKERS.search(visible) or any(m and m in visible for m in markers):
        return fail("visible_contains_reasoning_or_special_marker")

    def decode(token_ids):
        text = tok.decode(list(token_ids), skip_special_tokens=False,
                          clean_up_tokenization_spaces=False)
        if not isinstance(text, str):
            raise TypeError("decode must return text")
        return text

    try:
        if decode(ids) != raw:
            return fail("output_text_decode_mismatch")
        # Only exact prefix decodes witness native edges. Partial Unicode or
        # context-dependent prefix decodes cannot witness an edge.
        edges = {}
        for index in range(len(ids) + 1):
            prefix = decode(ids[:index])
            if not _invalid_unicode(prefix) and raw.startswith(prefix):
                edges.setdefault(len(prefix), []).append(index)
        left = [p for p in edges if p <= start and not raw[p:start].strip()]
        right = [p for p in edges if p >= end and not raw[end:p].strip()]
        if not left or not right:
            return fail("no_whitespace_only_covering_boundary")
        lo, hi = max(left), min(right)
        provenance["expanded_char_offsets"] = [lo, hi]
        provenance["whitespace_expansion_counts"] = {"before": start - lo, "after": hi - end}
        if len(edges[lo]) != 1 or len(edges[hi]) != 1:
            return fail("ambiguous_tightest_token_interval")
        first, last = edges[lo][0], edges[hi][0]
        provenance["token_offsets"] = [first, last]
        if first >= last:
            return fail("invalid_token_interval")
        selected = ids[first:last]
        captured = raw[lo:hi]
        if _MARKERS.search(captured) or any(m and m in captured for m in markers):
            return fail("captured_contains_reasoning_or_special_marker")
        if decode(selected) != captured:
            return fail("nonlocal_visible_decode")
        shared = selected[:128]
        text = decode(shared)
        if _invalid_unicode(text):
            return fail("invalid_unicode_shared_decode")
        if not text or not captured.startswith(text):
            return fail("nonlocal_shared_decode")
        if decode(ids[:first + len(shared)]) != raw[:lo] + text:
            return fail("nonlocal_shared_prefix_decode")
    except Exception:
        return fail("tokenizer_decode_error")
    note.update(missing_reason=None, shared_text=text, shared_token_ids=shared,
                visible_token_ids=selected, truncated=len(selected) > 128)
    provenance["repaired"] = True
    return result
