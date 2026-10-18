"""Tool-call extraction from raw model output.

Copied from spectral-tool-use (spectral_guardrails/probes/labeling.py, commit 5d33c18), where it was audited
against the Qwen3 XML dialect (<function=NAME><parameter=KEY>), the MiniCPM attribute dialect and JSON
calls; a parser covering only one dialect labels every call from the others as absent.
Native GLM-4.7, Devstral and Gemma 4 formats are parsed separately and strictly;
legacy dialects retain their existing behavior.
"""
import json
import math
import re as _re

_EXPLICIT_NAME_KEYS = ("name", "tool_name", "function", "tool")
_EXPLICIT_ARG_KEYS = ("arguments", "parameters", "args", "input")


def _try_parse_json(text: str):
    text = text.strip()
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None


def _normalise_call(call: dict):
    """
    Normalise any supported tool-call dict to (name, args).
    Schema A/C — OpenAI / Gorilla style: {"name": "fn", "parameters": {...}}
    Schema B   — BFCL GT style:          {"fn_name": {"arg": [val]}}
    """
    for key in _EXPLICIT_NAME_KEYS:
        if key in call:
            name = str(call[key]).strip()
            args = {}
            for ak in _EXPLICIT_ARG_KEYS:
                if ak in call and isinstance(call[ak], dict):
                    args = call[ak]
                    break
            return name, dict(args)
    non_meta = {k: v for k, v in call.items()
                if k not in _EXPLICIT_NAME_KEYS and k not in _EXPLICIT_ARG_KEYS}
    if len(non_meta) == 1:
        name = next(iter(non_meta))
        if isinstance(non_meta[name], dict):
            return name, dict(non_meta[name])
    return "", {}


_CALL_TAG_RE = _re.compile(
    r"<(?:functioncall|tool_call|toolcall)>\s*(.*?)\s*"
    r"(?:</(?:functioncall|tool_call|toolcall)>|(?=<(?:functioncall|tool_call|toolcall)>)|$)",
    _re.DOTALL | _re.IGNORECASE,
)


def _parse_relaxed_json(text: str):
    """json.loads with a fix for Glaive's  "arguments": '{...}'  idiom."""
    text = text.strip()
    obj = _try_parse_json(text)
    if obj is not None:
        return obj
    # Replace single-quoted string values (Glaive wraps arguments in '...')
    fixed = _re.sub(r"'(\{.*?\})'", lambda m: json.dumps(m.group(1)), text, flags=_re.DOTALL)
    obj = _try_parse_json(fixed)
    if obj is not None:
        return obj
    # Last resort: naive single->double quote swap when no double quotes conflict
    if "'" in text and '"' not in text:
        return _try_parse_json(text.replace("'", '"'))
    return None


def _parse_json_sequence(text: str):
    """Decode consecutive JSON values separated by ';', ',' or whitespace.

    Returns a list of the decoded values, or None when the text is not such a
    sequence of at least two values."""
    dec = json.JSONDecoder()
    i, n, out = 0, len(text), []
    while i < n:
        while i < n and text[i] in " \t\r\n;,":
            i += 1
        if i >= n:
            break
        try:
            obj, j = dec.raw_decode(text, i)
        except ValueError:
            return None
        out.append(obj)
        i = j
    return out if len(out) >= 2 else None


def _canonicalize_call(obj) -> list[dict] | None:
    """Normalize a parsed object to [{'name': str, 'arguments': dict}, ...]."""
    if obj is None:
        return None
    calls = obj if isinstance(obj, list) else [obj]
    out = []
    for c in calls:
        if not isinstance(c, dict):
            return None
        name, args = _normalise_call(c)
        if not name:
            return None
        # Glaive nests arguments as a JSON string — unwrap it
        for ak in _EXPLICIT_ARG_KEYS:
            if ak in c and isinstance(c[ak], str):
                inner = _parse_relaxed_json(c[ak])
                if isinstance(inner, dict):
                    args = dict(inner)
                break
        out.append({"name": str(name).strip(), "arguments": args})
    return out or None


# Two XML dialects are in use. Qwen3-family templates emit
#   <function=NAME><parameter=KEY>VALUE</parameter></function>
# and MiniCPM-family templates emit
#   <function name="NAME"><param name="KEY">VALUE</param></function>
# with CDATA around multi-line values. A parser that covers only one of them
# labels every call from the other family as absent, which manufactures a
# 100% hallucination rate (audit 2026-09).
_XML_FUNC_RE = _re.compile(
    r"<function\s*=\s*([\w.\-]+)\s*>(.*?)(?:</function>|$)", _re.DOTALL)
_XML_PARAM_RE = _re.compile(
    r"<parameter\s*=\s*([\w.\-]+)\s*>\s*(.*?)\s*</parameter>", _re.DOTALL)
_XML_FUNC_ATTR_RE = _re.compile(
    r"<function\s+name\s*=\s*[\"']([\w.\-]+)[\"']\s*>(.*?)(?:</function>|$)",
    _re.DOTALL)
_XML_PARAM_ATTR_RE = _re.compile(
    r"<param\s+name\s*=\s*[\"']([\w.\-]+)[\"']\s*>\s*(.*?)\s*</param>",
    _re.DOTALL)
_CDATA_RE = _re.compile(r"<!\[CDATA\[(.*?)\]\]>", _re.DOTALL)


def _parse_xml_attr_calls(text: str) -> list[dict] | None:
    """MiniCPM-style: <function name="X"><param name="k">v</param></function>."""
    calls = []
    for name, body in _XML_FUNC_ATTR_RE.findall(text):
        args = {}
        for key, val in _XML_PARAM_ATTR_RE.findall(body):
            cd = _CDATA_RE.search(val)
            if cd:
                val = cd.group(1)
            parsed = _parse_relaxed_json(val)
            args[key] = parsed if isinstance(parsed, (dict, list, int, float, bool)) else val
        calls.append({"name": name.strip(), "arguments": args})
    return calls or None


def _parse_xml_calls(text: str) -> list[dict] | None:
    """
    Parse the XML-style tool-call format emitted by Qwen3-family chat
    templates:
        <tool_call>
        <function=NAME>
        <parameter=KEY>
        VALUE
        </parameter>
        </function>
        </tool_call>
    Parameter values are raw text; JSON-looking values are parsed.
    """
    calls = []
    for name, body in _XML_FUNC_RE.findall(text):
        args = {}
        for key, val in _XML_PARAM_RE.findall(body):
            parsed = _parse_relaxed_json(val)
            args[key] = parsed if isinstance(parsed, (dict, list, int, float, bool)) else val
        calls.append({"name": name.strip(), "arguments": args})
    return calls or None


# Native literal formats follow the public chat_template.jinja files for
# zai-org/GLM-4.7-Flash, mistralai/Devstral-Small-2-24B-Instruct-2512,
# and google/gemma-4-31B-it. Bounds apply only to these new dialects.
_NATIVE_MAX_CHARS = 1_048_576
_NATIVE_MAX_DEPTH = 64
_NATIVE_MAX_VALUES = 10_000
_NATIVE_MAX_CALLS = 128
_NATIVE_NAME = _re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
_NATIVE_NUMBER = _re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_GEMMA_QUOTE = '<|"|>'


def _unique_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate key")
        out[key] = value
    return out


def _reject_constant(value):
    raise ValueError("non-finite number")


_NATIVE_JSON = json.JSONDecoder(object_pairs_hook=_unique_object,
                                parse_constant=_reject_constant)


def _check_native_value(value):
    """Bound decoded JSON size/depth without recursive validation."""
    stack = [(value, 0)]
    count = 0
    while stack:
        item, depth = stack.pop()
        count += 1
        if depth > _NATIVE_MAX_DEPTH or count > _NATIVE_MAX_VALUES:
            raise ValueError("literal exceeds bounds")
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError("non-finite number")
        if isinstance(item, (dict, list)):
            children = item.values() if isinstance(item, dict) else item
            stack.extend((child, depth + 1) for child in children)


class _NativeReader:
    """Cursor over literal data, never Python expressions or executable code."""

    def __init__(self, text, pos=0):
        self.text, self.pos, self.values = text, pos, 0

    def space(self):
        while self.pos < len(self.text) and self.text[self.pos].isspace():
            self.pos += 1

    def take(self, token):
        self.space()
        if not self.text.startswith(token, self.pos):
            raise ValueError("missing delimiter")
        self.pos += len(token)

    def name(self):
        self.space()
        match = _NATIVE_NAME.match(self.text, self.pos)
        if not match:
            raise ValueError("invalid name")
        self.pos = match.end()
        return match.group()

    def until(self, token):
        end = self.text.find(token, self.pos)
        if end < 0:
            raise ValueError("unclosed delimiter")
        value = self.text[self.pos:end]
        self.pos = end + len(token)
        return value

    def json(self):
        self.space()
        value, self.pos = _NATIVE_JSON.raw_decode(self.text, self.pos)
        _check_native_value(value)
        return value

    def gemma(self, depth=0):
        self.space()
        self.values += 1
        if depth > _NATIVE_MAX_DEPTH or self.values > _NATIVE_MAX_VALUES:
            raise ValueError("literal exceeds bounds")
        if self.text.startswith(_GEMMA_QUOTE, self.pos):
            self.pos += len(_GEMMA_QUOTE)
            # The template wraps strings verbatim; backslashes are not escapes.
            return self.until(_GEMMA_QUOTE)
        token = self.text[self.pos:self.pos + 1]
        if token in ("{", "["):
            self.pos += 1
            closing = "}" if token == "{" else "]"
            out = {} if token == "{" else []
            self.space()
            if self.text.startswith(closing, self.pos):
                self.pos += 1
                return out
            while True:
                if token == "{":
                    self.space()
                    key = self.until(":").strip()
                    # Keys are unquoted at every nesting level in the template.
                    # Reserved punctuation cannot be represented unambiguously.
                    if not key or any(c in key for c in '{}[]<>,"'):
                        raise ValueError("invalid mapping key")
                    if key in out:
                        raise ValueError("duplicate key")
                    out[key] = self.gemma(depth + 1)
                else:
                    out.append(self.gemma(depth + 1))
                self.space()
                if self.text.startswith(closing, self.pos):
                    self.pos += 1
                    return out
                self.take(",")
        for literal, value in (("true", True), ("false", False), ("null", None)):
            if self.text.startswith(literal, self.pos):
                self.pos += len(literal)
                return value
        match = _NATIVE_NUMBER.match(self.text, self.pos)
        if not match:
            raise ValueError("expected literal")
        self.pos = match.end()
        value = json.loads(match.group())
        _check_native_value(value)
        return value


def _glm_value(raw):
    # GLM wraps raw strings but JSON-serializes other values. JSON-looking
    # malformed data must not quietly become a string or an empty argument.
    stripped = raw.strip()
    if (stripped.startswith(("{", "[", '"')) or
            stripped in ("true", "false", "null") or
            _NATIVE_NUMBER.fullmatch(stripped)):
        reader = _NativeReader(stripped)
        value = reader.json()
        reader.space()
        if reader.pos != len(stripped):
            raise ValueError("trailing JSON data")
        return value
    if any(tag in raw for tag in ("<arg_", "</arg_", "<tool_call>", "</tool_call>")):
        raise ValueError("malformed GLM delimiter")
    return raw


def _parse_native(text, dialect):
    """Parse complete native calls atomically; malformed batches return None."""
    if len(text) > _NATIVE_MAX_CHARS:
        return None
    opening, closing = {
        "gemma": ("<|tool_call>", "<tool_call|>"),
        "glm": ("<tool_call>", "</tool_call>"),
        "devstral": ("[TOOL_CALLS]", "[ARGS]"),
    }[dialect]
    calls, pos = [], 0
    try:
        while True:
            start = text.find(opening, pos)
            gap = text[pos:start if start >= 0 else len(text)]
            if closing in gap:
                raise ValueError("orphan delimiter")
            if start < 0:
                break
            if len(calls) >= _NATIVE_MAX_CALLS:
                raise ValueError("too many calls")
            reader = _NativeReader(text, start + len(opening))
            if dialect == "gemma":
                reader.take("call:")
            name = reader.name()
            if dialect == "gemma":
                args = reader.gemma()
                reader.take(closing)
            elif dialect == "devstral":
                # Mistral 3.2's pinned native template includes a nine-character
                # call ID before arguments. It is metadata, not an executable arg.
                # Retain the older no-ID grammar unchanged and reject malformed IDs.
                if text.startswith("[CALL_ID]", reader.pos):
                    reader.take("[CALL_ID]")
                    call_id = text[reader.pos:reader.pos + 9]
                    if not _re.fullmatch(r"[A-Za-z0-9]{9}", call_id):
                        raise ValueError("invalid native call ID")
                    reader.pos += 9
                reader.take("[ARGS]")
                args = reader.json()
                # No suffix is part of the argument object. The next call or
                # EOS must follow; do not salvage a valid JSON prefix of junk.
                reader.space()
                if text.startswith("</s>", reader.pos):
                    reader.pos += len("</s>")
                    reader.space()
                if reader.pos < len(text) and not text.startswith(opening, reader.pos):
                    raise ValueError("trailing argument data")
            else:
                args = {}
                reader.space()
                while not text.startswith(closing, reader.pos):
                    reader.take("<arg_key>")
                    key = reader.until("</arg_key>").strip()
                    if not key or "<" in key or ">" in key or key in args:
                        raise ValueError("invalid or duplicate key")
                    reader.take("<arg_value>")
                    value = _glm_value(reader.until("</arg_value>"))
                    args[key] = value
                    if len(args) > _NATIVE_MAX_VALUES:
                        raise ValueError("too many arguments")
                    reader.space()
                reader.take(closing)
            if not isinstance(args, dict):
                raise ValueError("arguments must be a mapping")
            calls.append({"name": name, "arguments": args})
            pos = reader.pos
    except (ValueError, RecursionError):
        return None
    return calls or None


def extract_calls(text: str, *, allow_native: bool = False) -> tuple[list[dict] | None, bool]:
    """
    Extract tool calls from raw model output or Glaive ground truth.
    Returns (calls, looked_like_call). looked_like_call=True when the text
    contained a call-shaped region (tag or JSON object) even if unparseable.
    """
    if not text or not text.strip():
        return None, False

    if allow_native:
        # Dispatch explicit native envelopes before legacy heuristics. Native strings
        # may themselves contain JSON or XML-looking text, which must remain data.
        native = [(text.find(marker), dialect) for marker, dialect in
                  (("<|tool_call>", "gemma"), ("[TOOL_CALLS]", "devstral"),
                   ("<|tool_calls_section_begin|>", "kimi"), ("<|tool_call_begin|>", "kimi"))
                  if marker in text]
        glm = _re.search(r"<tool_call>\s*(?!\s|[<{\[])[^\s]", text)
        if glm:
            native.append((glm.start(), "glm"))
        # A legacy envelope before a native-looking string still owns that string.
        legacy_starts = [match.start() for pattern in
                         (_CALL_TAG_RE, _PY_BLOCK_RE, _XML_FUNC_RE, _XML_FUNC_ATTR_RE)
                         if (match := pattern.search(text)) is not None]
        stripped = text.lstrip()
        if stripped.startswith(("{", "[")) and not stripped.startswith(("[TOOL_CALLS]", "[ARGS]")):
            legacy_starts.append(len(text) - len(stripped))
        first_legacy = min(legacy_starts, default=len(text))
        if native and min(native)[0] <= first_legacy:
            if min(native)[1] == "kimi":
                from .kimi_native import extract_calls as kimi_extract
                return kimi_extract(text)
            return _parse_native(text, min(native)[1]), True
        if not legacy_starts and any(marker in text for marker in ("<|tool_calls_section_", "<|tool_call_")):
            from .kimi_native import extract_calls as kimi_extract
            return kimi_extract(text)
        if not legacy_starts and ("<tool_call|>" in text or "[ARGS]" in text):
            return None, True

    # Olmo-3 dialect: python-style calls inside <function_calls> ... </function_calls>, one per line
    # (added 2026-10-06 for P1; the dialects above are unchanged)
    if "<function_calls>" in text:
        return _parse_python_calls(text), True

    # XML-style calls
    if "<function=" in text:
        return _parse_xml_calls(text), True
    if _re.search(r"<function\s+name\s*=", text):
        return _parse_xml_attr_calls(text), True

    tag_matches = _CALL_TAG_RE.findall(text)
    if tag_matches:
        calls = []
        for frag in tag_matches:
            c = _canonicalize_call(_parse_relaxed_json(frag))
            if c is None:
                return None, True
            calls.extend(c)
        return (calls or None), True

    stripped = text.strip()
    if stripped.startswith(("{", "[")):
        obj = _parse_relaxed_json(stripped)
        if obj is None:
            seq = _parse_json_sequence(stripped)
            if seq is not None:
                flat = [x for v in seq for x in (v if isinstance(v, list) else [v])]
                obj = flat
        c = _canonicalize_call(obj)
        return c, True

    # JSON object embedded in prose that mentions a "name" key
    m = _re.search(r"\{.*\}", text, _re.DOTALL)
    if m and '"name"' in m.group(0):
        c = _canonicalize_call(_parse_relaxed_json(m.group(0)))
        return c, True

    return None, False



_PY_BLOCK_RE = _re.compile(r"<function_calls>(.*?)(?:</function_calls>|$)", _re.DOTALL)


def _parse_python_calls(text: str) -> list[dict] | None:
    """Parse `name(key="value", n=3)` lines inside <function_calls> blocks (Olmo-3 chat template).
    Only literal arguments are accepted; anything else makes the block unparseable."""
    import ast
    calls = []
    for block in _PY_BLOCK_RE.findall(text):
        for line in block.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                node = ast.parse(line, mode="eval").body
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.args:
                    return None
                args = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
            except (SyntaxError, ValueError):
                return None
            calls.append({"name": node.func.id, "arguments": args})
    return calls or None
