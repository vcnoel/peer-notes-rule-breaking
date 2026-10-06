"""Tool-call extraction from raw model output.

Copied from spectral-tool-use (spectral_guardrails/probes/labeling.py, commit 5d33c18), where it was audited
against the Qwen3 XML dialect (<function=NAME><parameter=KEY>), the MiniCPM attribute dialect and JSON
calls; a parser covering only one dialect labels every call from the others as absent. Not modified
except for imports.
"""
import json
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


def extract_calls(text: str) -> tuple[list[dict] | None, bool]:
    """
    Extract tool calls from raw model output or Glaive ground truth.
    Returns (calls, looked_like_call). looked_like_call=True when the text
    contained a call-shaped region (tag or JSON object) even if unparseable.
    """
    if not text or not text.strip():
        return None, False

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
