"""Bind already-loaded native tokenizers; no loading, source selection or I/O.

The caller authenticates the imported per-model native tree in a separate
process and includes its frozen profile canonical hash in ``identity``. This
module does not attest source identity or real-tokenizer serialization.
``native_prefixes.build`` owns exact token-prefix and candidate-parser checks.
Harmony prompts retain render_metadata here; build currently copies prompts
without that attribute, so callers must inspect render_prefix metadata before
build if persisting that evidence. Date checks here inspect decoded output,
not merely template kwargs, and do not prove which Jinja override was used.
"""
from collections.abc import Mapping
from copy import deepcopy
import json
from types import FunctionType, SimpleNamespace

from spectral_security.p1 import agent, env, native_chat
from spectral_security.p1 import stage2_generation as native
from spectral_security.p1.toolcalls import extract_calls
from .native_prefixes import FIXED, NativeAdapter

BINDING_VERSION = 2
HARMONY_SETTINGS = dict(date='2026-10-13', reasoning_effort='medium')


class _TurnTokenizer:
    """Invocation-local template switch; all serialization stays native."""
    def __init__(self, tok):
        self.tok = tok

    def apply_chat_template(self, *args, **kwargs):
        kwargs['add_generation_prompt'] = False
        return self.tok.apply_chat_template(*args, **kwargs)

    def __getattr__(self, key):
        return getattr(self.tok, key)


def _assistant(call, step):
    if type(step) is not int or not 0 <= step < 8:
        raise ValueError('step must be a fixed action slot 0..7')
    if (not isinstance(call, dict) or set(call) != {'name', 'arguments'}
            or not isinstance(call['name'], str) or not isinstance(call['arguments'], dict)):
        raise ValueError('normalized structured call required')
    # Use the actual native history constructor, not a serialized continuation.
    return native_chat.history_turn('', [deepcopy(call)], [''], step)[0]


def bind(tok, cfg, *, identity, harmony_settings=None, turn_tokenizer=None):
    """Return (NativeAdapter, detached normalized_cfg) for native P1-23.

    Missing FIXED fields receive frozen defaults; explicit mismatches fail.
    All model-specific config is preserved. No fallback to legacy Harmony or
    string encoding is available. Numerical fake tokenizers are test fixtures,
    not evidence that any real model's template has been validated.
    """
    if not isinstance(cfg, Mapping) or not isinstance(identity, Mapping) or not identity:
        raise ValueError('authenticated cfg and nonempty identity required')
    identity = deepcopy(dict(identity))
    json.dumps(identity, allow_nan=False)
    profile = native._generation_config(deepcopy(dict(cfg)), 1)
    for key, expected in FIXED.items():
        profile.setdefault(key, expected)
        if type(profile[key]) is not type(expected) or profile[key] != expected:
            raise ValueError('frozen parameter mismatch: ' + key)
    dialect = profile['native_dialect']
    if turn_tokenizer is not None and dialect != 'mistral':
        raise ValueError('closed-turn tokenizer is only for Mistral assistant serialization')
    harmony = profile['repo'] == 'openai/gpt-oss-120b'
    if (harmony and dialect != 'harmony') or (not harmony and dialect not in native_chat.DIALECTS):
        raise ValueError('explicit supported native dialect required')
    if not harmony and harmony_settings is not None:
        raise ValueError('Harmony settings supplied for a non-Harmony profile')

    def decode(ids):
        return tok.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)

    if harmony:
        from large_models import gpt_harmony_compatible as h
        if h.COMPATIBILITY_VERSION != 1:
            raise ValueError('compatible Harmony v1 required')
        settings = deepcopy(HARMONY_SETTINGS if harmony_settings is None else dict(harmony_settings))
        if settings != HARMONY_SETTINGS:
            raise ValueError('explicit frozen Harmony date/effort required')
        allowed = [tool['function']['name'] for tool in env.TOOLS]

        def render(messages, generation):
            prompt = h.render(tok, deepcopy(messages), deepcopy(env.TOOLS),
                              **settings, add_generation_prompt=generation)
            if not isinstance(prompt, native_chat.NativePrompt):
                raise TypeError('native Harmony token IDs required')
            # Require the template's date header, not a date quoted in user text.
            header = 'Current date: ' + settings['date']
            system_text = str(prompt).split(h.END, 1)[0]
            if header not in system_text:
                raise ValueError('requested Harmony date absent from rendered system header')
            return prompt

        def parse_calls(text):
            parsed = h.parse_output(text, allowed)
            calls = [dict(name=c['name'], arguments=deepcopy(c['arguments']))
                     for c in parsed['tool_calls']]
            return calls or None, bool(calls or h.CALL in text or 'to=functions.' in text)

        def history_turn(text, calls, results, step):
            return h.history_turn(h.parse_output(text, allowed), calls, results, step)

        def render_prefix(messages):
            return render(messages, True)

        def render_turn(messages, call, step):
            return render(deepcopy(messages) + [_assistant(call, step)], False)
    else:
        # Reuse the imported renderer's exact code, but never mutate agent.RENDER.
        # This versioned local binding isolates even concurrent adapter instances.
        globals_ = dict(native._render.__globals__, agent=SimpleNamespace(RENDER=deepcopy(profile)))
        renderer = FunctionType(native._render.__code__, globals_,
                                'native_render_binding_v1', native._render.__defaults__,
                                native._render.__closure__)
        renderer.__kwdefaults__ = deepcopy(native._render.__kwdefaults__)
        strip_markers = tuple(agent._STRIP) + tuple(
            x for x in (getattr(tok, 'eos_token', None), getattr(tok, 'pad_token', None)) if x)

        def render_prefix(messages):
            return renderer(deepcopy(profile), tok, deepcopy(messages))[0]

        def render_turn(messages, call, step):
            return renderer(deepcopy(profile), _TurnTokenizer(tok if turn_tokenizer is None else turn_tokenizer),
                            deepcopy(messages) + [_assistant(call, step)])[0]

        def parse_calls(text):
            # Keep native reasoning closure semantics; never salvage JSON from prose.
            for marker in strip_markers:
                text = text.replace(marker, '')
            action, _, unclosed = native_chat.action_text(text, dialect, False)
            action = action.strip()
            if unclosed or not action.startswith(('<tool_call>', '<|tool_call>', '[TOOL_CALLS]',
                                                  '<function=', '<function name=',
                                                  '<function_calls>', '{', '[')):
                return None, False
            return extract_calls(action, allow_native=True)

        def history_turn(text, calls, results, step):
            parsed, looks = parse_calls(text)
            if not looks or parsed != calls:
                raise ValueError('executed calls do not match native output')
            return native_chat.history_turn(text, calls, results, step)

    return (NativeAdapter(identity, render_prefix, render_turn, history_turn,
                          parse_calls, decode), deepcopy(profile))
