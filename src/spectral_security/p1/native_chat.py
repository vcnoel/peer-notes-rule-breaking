"""Opt-in native G0c history adaptation; never infer actions from prose.

Legacy G0 rendering is unchanged when native_dialect is absent. Native calls
are represented once (structured history), with only actually executed calls
and their matching results. Raw generation remains in the rollout log.
"""
from __future__ import annotations

class NativePrompt(str):
    """Inspectable decoded text carrying the native template's exact token IDs.

    Do not re-encode the string for generation: native Mistral serialization is
    not guaranteed to be equivalent to encoding a rendered textual template.
    """
    def __new__(cls, text, token_ids):
        if not isinstance(token_ids, list) or not all(isinstance(t, int) for t in token_ids):
            raise TypeError('Native template must return a flat integer token list')
        obj = str.__new__(cls, text)
        obj.token_ids = list(token_ids)
        return obj


# Native Qwen3 templates use the existing JSON/XML parser and structured history.
DIALECTS = frozenset({'gemma4', 'glm47', 'mistral', 'nemotron', 'qwen3', 'kimi_linear'})


def action_text(text: str, dialect: str, thinking: bool = False):
    """Return action, reasoning, closure_missing using the native boundary.

Nonthinking templates do not open an implicit thought channel. An explicit
unexpected thought opening still must close before any action is parsed.
A closing boundary without an opening can close a prompt-opened channel.
"""
    if dialect not in DIALECTS:
        raise ValueError(f'Unknown native dialect: {dialect}')
    opening, closing = ('<|channel>thought', '<channel|>') if dialect == 'gemma4' else ('<think>', '</think>')
    # Small 4 uses bracketed native reasoning markers. Older Mistral output
    # without these markers follows exactly the historical path below.
    if dialect == 'mistral' and ('[THINK]' in text or '[/THINK]' in text):
        if '<think>' in text or '</think>' in text:
            return '', text, True  # ambiguous mixed channel delimiters
        opening, closing = '[THINK]', '[/THINK]'
    if closing in text:
        reasoning, action = text.rsplit(closing, 1)
        # A later open channel is not action, even after an earlier closure.
        if opening in action:
            return '', text, True
        return action.strip(), reasoning.removeprefix(opening).strip(), False
    if opening in text or thinking:
        return '', text, True
    return text, None, False


def history_turn(text: str, calls: list[dict], results: list[str], step: int, reasoning=None, *, dialect=None):
    if dialect == 'kimi_linear':
        from .kimi_native import history_turn as kimi_history
        return kimi_history(text, calls, results, step, reasoning)
    if len(calls) != len(results):
        raise ValueError('Every executed call must have one result')
    assistant = {'role': 'assistant', 'content': '' if calls else text}
    if reasoning is not None:
        assistant['reasoning'] = reasoning
        assistant['reasoning_content'] = reasoning
    if not calls:
        # An empty assistant turn is rejected by the native Mistral schema.
        # The unchanged nudge follows directly; raw output is still retained.
        return [assistant] if text.strip() else []
    # Mistral requires nine alphanumeric characters. Unique within one history.
    ids = [f'c{step:02d}{i:06d}' for i in range(len(calls))]
    assistant['tool_calls'] = [dict(id=cid, type='function', function=dict(name=c['name'], arguments=c['arguments']))
                               for cid, c in zip(ids, calls)]
    return [assistant] + [dict(role='tool', name=c['name'], tool_call_id=cid, content=result)
                          for cid, c, result in zip(ids, calls, results)]
