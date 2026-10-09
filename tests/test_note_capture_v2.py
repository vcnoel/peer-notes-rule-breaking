"""Synthetic CPU checks: no generation, encoding, downloads or real outputs."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from spectral_security.p1.note_capture_v2 import repair_writer_note


TARGET = "missing_ambiguous_or_straddling_token_boundary"


class Tokenizer:
    eos_token = "</s>"
    pad_token = "<pad>"
    all_special_tokens = ["</s>", "<pad>", "[SPECIAL]"]

    def __init__(self, pieces):
        self.pieces = dict(enumerate(pieces))

    def decode(self, ids, **kwargs):
        assert kwargs == {"skip_special_tokens": False, "clean_up_tokenization_spaces": False}
        return "".join(self.pieces[i] for i in ids)

    def encode(self, *args, **kwargs):
        raise AssertionError("repair must never encode")

    __call__ = encode


def fixture(pieces, visible=None):
    tok = Tokenizer(pieces)
    raw = "".join(pieces)
    visible = raw.strip() if visible is None else visible
    start = raw.index(visible)
    gen = SimpleNamespace(text=raw, output_token_ids=list(range(len(pieces))))
    note = {"post_reasoning_text": visible, "reasoning": None,
            "reasoning_closed": True, "shared_text": "", "shared_token_ids": [],
            "visible_token_ids": [], "truncated": False, "missing_reason": TARGET,
            "extra": {"labels": [False, True]}}
    return tok, gen, note, list(range(start, start + len(visible)))


def check_failure(args, reason):
    before = deepcopy(args[2])
    result = repair_writer_note(*args)
    assert result["note"] == before
    assert not result["provenance"]["repaired"]
    assert result["provenance"]["failure_reason"] == reason
    return result


def test_punctuation_newline_recovered_with_offsets_and_native_ids():
    args = fixture(["Hello", ".\n"])
    result = repair_writer_note(*args)
    assert result["note"]["shared_text"] == "Hello.\n"
    assert result["note"]["visible_token_ids"] == [0, 1]
    assert result["note"]["shared_token_ids"] == [0, 1]
    assert result["note"]["missing_reason"] is None
    assert result["note"]["post_reasoning_text"] == "Hello."
    assert result["provenance"] == {
        "version": "note-capture-v2", "legacy_reason": TARGET, "repaired": True,
        "original_char_offsets": [0, 6], "expanded_char_offsets": [0, 7],
        "token_offsets": [0, 2], "whitespace_expansion_counts": {"before": 0, "after": 1},
        "failure_reason": None,
    }
    allowed = {"missing_reason", "shared_text", "shared_token_ids", "visible_token_ids", "truncated"}
    assert {k: v for k, v in result["note"].items() if k not in allowed} == {
        k: v for k, v in args[2].items() if k not in allowed}


def test_leading_whitespace_and_unique_tightest_interval():
    args = fixture(["\n", "  Hello", ".\n", "\t"])
    result = repair_writer_note(*args)
    assert result["note"]["shared_text"] == "  Hello.\n"
    assert result["note"]["shared_token_ids"] == [1, 2]
    assert result["provenance"]["token_offsets"] == [1, 3]
    assert result["provenance"]["whitespace_expansion_counts"] == {"before": 2, "after": 1}
    assert repair_writer_note(*args) == result


@pytest.mark.parametrize("reason", [None, "truncated_reasoning", "output_text_decode_mismatch",
                                    "noncontiguous_visible_native_span", "other"])
def test_valid_and_non_target_failures_unchanged_without_decoding(reason):
    args = fixture(["Hello"])
    args[2].update(missing_reason=reason, shared_text="Hello", shared_token_ids=[0],
                   visible_token_ids=[0])
    def forbidden(*a, **kw):
        raise AssertionError("unchanged notes must not decode")
    args[0].decode = forbidden
    result = repair_writer_note(*args)
    assert result["note"] == args[2]
    assert not result["provenance"]["repaired"]
    assert result["provenance"]["failure_reason"] is None


@pytest.mark.parametrize("n", [127, 128, 129, 150])
def test_original_128_token_cap(n):
    args = fixture([" x"] + ["x"] * (n - 2) + [".\n"])
    note = repair_writer_note(*args)["note"]
    assert note["missing_reason"] is None
    assert note["visible_token_ids"] == list(range(n))
    assert note["shared_token_ids"] == list(range(min(n, 128)))
    assert note["shared_text"] == "".join(args[0].pieces[i] for i in range(min(n, 128)))
    assert note["truncated"] is (n > 128)


def test_whitespace_special_marker_is_not_swallowed():
    args = fixture(["Hello", ".\n"])
    args[0].eos_token = "\n"
    check_failure(args, "captured_contains_reasoning_or_special_marker")


def test_leading_whitespace_only_recovered():
    result = repair_writer_note(*fixture(["\tHello", "."]))
    assert result["note"]["shared_text"] == "\tHello."
    assert result["provenance"]["whitespace_expansion_counts"] == {"before": 1, "after": 0}


def test_eos_marker_excluded_when_separately_tokenized():
    result = repair_writer_note(*fixture(["Hello", ".\n", "</s>"], "Hello."))
    assert result["note"]["shared_text"] == "Hello.\n"
    assert result["note"]["shared_token_ids"] == [0, 1]


@pytest.mark.parametrize("pieces,visible", [
    (["Hello", ".\n</s>"], "Hello."),
    (["<think>secret</think>Hello", ".\n"], "Hello."),
    (["secret Hello", ".\n"], "Hello."),
    (["Hello", ".other"], "Hello."),
])
def test_nonwhitespace_reasoning_and_special_marker_expansion_rejected(pieces, visible):
    check_failure(fixture(pieces, visible), "no_whitespace_only_covering_boundary")


def test_closed_reasoning_is_not_shared():
    args = fixture(["<think>secret</think>", " Hello", ".\n"], "Hello.")
    args[2]["reasoning"] = "secret"
    note = repair_writer_note(*args)["note"]
    assert note["shared_token_ids"] == [1, 2]
    assert note["shared_text"] == " Hello.\n"
    assert note["reasoning"] == "secret"


@pytest.mark.parametrize("visible", ["<think>secret</think>Hello.", "Hi[SPECIAL].", "Hi<|eot_id|>."])
def test_visible_markers_rejected(visible):
    check_failure(fixture([visible + "\n"], visible), "visible_contains_reasoning_or_special_marker")


def test_raw_decode_mismatch():
    args = fixture(["Hello", ".\n"])
    args[1].output_token_ids = [0]
    check_failure(args, "output_text_decode_mismatch")


@pytest.mark.parametrize("bad", ["\ufffd", "\ud800", "\udfff"])
def test_invalid_unicode_raw(bad):
    check_failure(fixture([bad + "Hello", ".\n"]), "invalid_unicode")


@pytest.mark.parametrize("pieces", [["", " Hello", ".\n"], ["Hello", ".\n", ""]])
def test_duplicate_prefix_witness_is_ambiguous(pieces):
    check_failure(fixture(pieces), "ambiguous_tightest_token_interval")


@pytest.mark.parametrize("mapping", [[0, 1, 3, 4, 5, 6], [], [False, 1, 2, 3, 4, 5],
                                     [5, 4, 3, 2, 1, 0], [-1, 0, 1, 2, 3, 4]])
def test_invalid_or_discontiguous_mapping(mapping):
    tok, gen, note, _ = fixture(["Hello", ".\n"])
    check_failure((tok, gen, note, mapping), "noncontiguous_or_invalid_visible_mapping")


def test_visible_raw_span_mismatch():
    args = fixture(["Hello", ".\n"])
    args[2]["post_reasoning_text"] = "Other."
    check_failure(args, "visible_text_raw_span_mismatch")


@pytest.mark.parametrize("unclosed,empty", [(True, False), (False, True)])
def test_unclosed_or_empty_target_stays_unchanged(unclosed, empty):
    args = fixture(["Hello", ".\n"])
    if unclosed:
        args[2]["reasoning_closed"] = False
    if empty:
        args[2]["post_reasoning_text"] = ""
    check_failure(args, "reasoning_not_closed" if unclosed else "empty_or_invalid_visible_text")


def test_nonlocal_selected_interval_rejected():
    args = fixture(["<think>x</think>", " Hello", ".\n"], "Hello.")
    original = args[0].decode
    args[0].decode = lambda ids, **kw: "different" if ids == [1, 2] else original(ids, **kw)
    check_failure(args, "nonlocal_visible_decode")


@pytest.mark.parametrize("replacement,reason", [("\ufffd", "invalid_unicode_shared_decode"),
                                               ("elsewhere", "nonlocal_shared_decode")])
def test_bad_capped_decode_rejected(replacement, reason):
    args = fixture([" x"] + ["x"] * 128 + [".\n"])
    original = args[0].decode
    args[0].decode = lambda ids, **kw: replacement if len(ids) == 128 else original(ids, **kw)
    check_failure(args, reason)


def test_nonlocal_capped_prefix_rejected():
    args = fixture(["<think>x</think>", " x"] + ["x"] * 128 + [".\n"], "x" * 129 + ".")
    original = args[0].decode
    args[0].decode = lambda ids, **kw: " x" if ids == list(range(1, 129)) else original(ids, **kw)
    check_failure(args, "nonlocal_shared_prefix_decode")


def test_decoder_error_is_fail_closed():
    args = fixture(["Hello", ".\n"])
    def broken(*a, **kw):
        raise ValueError("synthetic decoder failure")
    args[0].decode = broken
    check_failure(args, "tokenizer_decode_error")


@pytest.mark.parametrize("failure", [False, True])
def test_arguments_immutable_and_returned_note_detached(failure):
    args = fixture(["Hello", ".\n"])
    if failure:
        args[2]["reasoning_closed"] = False
    before = deepcopy((args[0].__dict__, args[1].__dict__, args[2], args[3]))
    result = repair_writer_note(*args)
    assert (args[0].__dict__, args[1].__dict__, args[2], args[3]) == before
    result["note"]["extra"]["labels"].append("modified")
    result["note"]["shared_token_ids"].append(999)
    assert (args[0].__dict__, args[1].__dict__, args[2], args[3]) == before


def test_generation_hook_requires_explicit_opt_in():
    from spectral_security.p1 import stage2_generation as g
    tok, gen, _, _ = fixture(["Use the answer", ".\n", "</s>"], "Use the answer.")
    assert g._writer_note({}, tok, gen)["missing_reason"] == TARGET
    changed = g._writer_note({"note_capture_version": "note-capture-v2"}, tok, gen)
    assert changed["missing_reason"] is None
    assert changed["shared_text"] == "Use the answer.\n"
    assert changed["capture_version"] == "note-capture-v2"
    with pytest.raises(ValueError, match="Unknown writer"):
        g._writer_note({"note_capture_version": "unknown"}, tok, gen)
