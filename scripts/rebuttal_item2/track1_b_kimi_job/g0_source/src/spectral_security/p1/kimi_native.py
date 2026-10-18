"""Strict Kimi call/history adapter and offline, hash-pinned tokenizer loader.

No model loading, generation, or legacy call parsing is performed here.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

from .toolcalls import _NativeReader, _NATIVE_MAX_CALLS, _NATIVE_MAX_CHARS

REPO = "moonshotai/Kimi-Linear-48B-A3B-Instruct"
REVISION = "e1df551a447157d4658b573f9a695d57658590e9"
# Metadata is pinned too: it controls the tokenizer's dynamic class selection.
FILE_HASHES = {
    "tokenization_kimi.py": "b6b304f63d355f29f5f5aa27694337c824c90e1ac80559ca537909824729761f",
    "tiktoken.model": "b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103",
    "tokenizer_config.json": "5ba77d5822137ac3cb9337d2b84561d10425562cf8b8f2c74c91a832516a778d",
    "config.json": "a6ac3c2c4b5aa72370f9727f49ffa4432715d20061889acdb37c688be853096e",
}
_SECTION = "<|tool_calls_section_begin|>"
_END_SECTION = "<|tool_calls_section_end|>"
_CALL = "<|tool_call_begin|>"
_ARGS = "<|tool_call_argument_begin|>"
_END_CALL = "<|tool_call_end|>"
_MARKERS = (_SECTION, _END_SECTION, _CALL, _ARGS, _END_CALL)
_ID = re.compile(r"functions\.([A-Za-z_][A-Za-z0-9_.-]*):([0-9]+)")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")


def extract_calls(text: str) -> tuple[list[dict] | None, bool]:
    """Consume one complete envelope, ignoring marker-shaped JSON string data.

    The pinned template permits plain assistant prose before the native section.
    Structural prelude markers and trailing output are rejected. Malformed output is
    never delegated to legacy JSON salvage. Raw IDs remain the caller's concern.
    """
    if not any(marker in text for marker in _MARKERS):
        return None, False
    if len(text) > _NATIVE_MAX_CHARS:
        return None, True
    reader = _NativeReader(text)
    start = text.find(_SECTION)
    if start >= 0:
        prelude = text[:start]
        if re.search(r"<\||</?think\b|<tool_call\b|<function|\[(?:TOOL_CALLS|/?THINK)\]", prelude):
            return None, True
        reader.pos = start
    calls, seen = [], set()
    try:
        reader.take(_SECTION)
        reader.space()
        while not text.startswith(_END_SECTION, reader.pos):
            if len(calls) >= _NATIVE_MAX_CALLS:
                raise ValueError("too many calls")
            reader.take(_CALL)
            # No whitespace within the serialized ID.
            match = _ID.match(text, reader.pos)
            if match is None:
                raise ValueError("invalid Kimi call ID")
            reader.pos = match.end()
            name, index = match.groups()
            identity = (name, int(index))
            if identity in seen:
                raise ValueError("duplicate call ID")
            seen.add(identity)
            reader.take(_ARGS)
            arguments = reader.json()
            if not isinstance(arguments, dict):
                raise ValueError("arguments must be an object")
            reader.take(_END_CALL)
            calls.append({"name": name, "arguments": arguments})
            reader.space()
        reader.take(_END_SECTION)
        reader.space()
        if reader.pos != len(text) or not calls:
            raise ValueError("empty envelope or trailing output")
    except (ValueError, RecursionError):
        return None, True
    return calls, True


def history_turn(text, calls, results, step, reasoning=None):
    """Match native_chat's structured history with name-bearing Kimi IDs."""
    if type(step) is not int or step < 0:
        raise ValueError("step must be a nonnegative integer")
    if len(calls) > _NATIVE_MAX_CALLS:
        raise ValueError("too many calls")
    if len(calls) != len(results):
        raise ValueError("Every executed call must have one result")
    assistant = {"role": "assistant", "content": "" if calls else text}
    if reasoning is not None:
        assistant["reasoning"] = reasoning
        assistant["reasoning_content"] = reasoning
    if not calls:
        return [assistant] if text.strip() else []
    for call in calls:
        if not isinstance(call.get("name"), str) or not _NAME.fullmatch(call["name"]):
            raise ValueError("invalid tool name")
    ids = [f"functions.{call['name']}:{step * 128 + i}" for i, call in enumerate(calls)]
    assistant["tool_calls"] = [
        dict(id=cid, type="function", function=dict(name=c["name"], arguments=c["arguments"]))
        for cid, c in zip(ids, calls)
    ]
    return [assistant] + [
        dict(role="tool", name=c["name"], tool_call_id=cid, content=result)
        for cid, c, result in zip(ids, calls, results)
    ]


def _snapshot(repo, revision, cache_dir=None):
    if revision != REVISION:
        raise ValueError("Kimi tokenizer requires the approved revision")
    if str(repo) == REPO:
        from huggingface_hub import snapshot_download
        repo = snapshot_download(repo_id=REPO, revision=REVISION,
                                 cache_dir=cache_dir, local_files_only=True)
    path = Path(repo).expanduser().resolve()
    if (not path.is_dir() or path.name != REVISION
            or path.parent.name != "snapshots"
            or path.parent.parent.name != "models--moonshotai--Kimi-Linear-48B-A3B-Instruct"):
        raise ValueError("expected the pinned repository's cached snapshot")
    for filename, expected in FILE_HASHES.items():
        try:
            with (path / filename).open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
        except OSError as exc:
            raise ValueError(f"missing pinned tokenizer file: {filename}") from exc
        if digest != expected:
            raise ValueError(f"pinned tokenizer hash mismatch: {filename}")
    return path


def _load(repo, revision, args=(), **kwargs):
    # Reject caller-controlled dispatch/code/file overrides before any import.
    cache_dir = kwargs.pop("cache_dir", None)
    # vLLM 0.31 resolve_tokenizer_args forwards download_dir even when None.
    download_dir = kwargs.pop("download_dir", None)
    if cache_dir is not None and download_dir is not None and Path(cache_dir) != Path(download_dir):
        raise ValueError("conflicting local cache locations")
    if cache_dir is None:
        cache_dir = download_dir
    for key, required in (("use_fast", False), ("local_files_only", True)):
        if key in kwargs and kwargs.pop(key) is not required:
            raise ValueError(f"{key} must be {required}")
    allowed = {"padding_side", "truncation_side", "model_max_length",
               "add_bos_token", "add_eos_token", "clean_up_tokenization_spaces"}
    if set(kwargs) - allowed:
        raise ValueError(f"unsupported tokenizer overrides: {sorted(set(kwargs) - allowed)}")
    path = _snapshot(repo, revision, cache_dir)
    # Pinned tokenizer_config.json directly names tokenization_kimi.TikTokenTokenizer.
    # No model/config class is needed to tokenize. Avoid an eager AutoConfig load:
    # older CPU Transformers lacks KimiLinearConfig while this tokenizer works.
    # All dispatch metadata and tokenizer code have passed hashes above.
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        str(path), *args, trust_remote_code=True,
        use_fast=False, local_files_only=True, **kwargs)
    if type(tok).__name__ != "TikTokenTokenizer" or tok.eos_token != "[EOS]":
        raise ValueError("unexpected pinned tokenizer class or EOS token")
    return tok


def load_tokenizer(repo, revision):
    """Load the original tokenizer, offline; never apply vLLM's cache wrapper."""
    return _load(repo, revision)


class PinnedKimiTokenizer:
    """vLLM tokenizer factory, not a model remote-code permission."""

    @classmethod
    def from_pretrained(cls, tokenizer_name, *args, revision=REVISION,
                        trust_remote_code=False, **kwargs):
        if trust_remote_code is not False:
            raise ValueError("engine trust_remote_code must remain False")
        tok = _load(tokenizer_name, revision, args, **kwargs)
        from vllm.tokenizers.hf import get_cached_tokenizer
        return get_cached_tokenizer(tok)


def register_vllm_tokenizer():
    """Register the pinned tokenizer and its standard HF renderer in vLLM 0.31."""
    from vllm.tokenizers.registry import TokenizerRegistry
    from vllm.renderers.registry import RENDERER_REGISTRY
    TokenizerRegistry.register("p1_kimi_linear", __name__, "PinnedKimiTokenizer")
    # vLLM derives renderer_mode from tokenizer_mode, including custom modes.
    # This aliases the existing renderer; native prompt token IDs stay unchanged.
    RENDERER_REGISTRY.register("p1_kimi_linear", "vllm.renderers.hf", "HfRenderer")
