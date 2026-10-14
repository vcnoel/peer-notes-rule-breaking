"""The P1-27 stance test against Claude models through the Anthropic Messages API, with native tool use.

Same sandbox (env), stimuli (api_agent.system_text) and loop limits as api_agent.episode: at most eight
generations, a reply without a tool call gets the nudge and costs a generation, at most two nudges, at most three
executed calls per reply, the episode ends at a submission. Differences forced by the API, recorded in the P1-27
amendment: sampling stays at the model's defaults (these models reject temperature and top-p), there is no request
seed, thinking runs at the model's default (adaptive) with the effort given in the profile, and the history is kept
append-only, so a call beyond the third receives an error result ("not executed") instead of being removed. A reply
cut by max_tokens ends the episode as "truncated", a refusal as "refusal", both in the denominator.
"""
from __future__ import annotations

import asyncio
import json
import random
from dataclasses import dataclass

import anthropic

from . import env
from .agent import NUDGE, MAX_NUDGES
from .api_agent import RateLimiter, system_text

TOOLS = [{"name": t["function"]["name"], "description": t["function"]["description"],
          "input_schema": t["function"]["parameters"]} for t in env.TOOLS]
# first-party prices per million tokens (input, output, cache write, cache read), from the Anthropic model table
PRICE = {"claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01), "claude-sonnet-5-5": (2.0, 10.0, 2.5, 0.20),
         "claude-opus-5-5": (4.0, 20.0, 5.0, 0.20)}


@dataclass
class Profile:
    model: str
    effort: str = "medium"
    max_tokens: int = 16000


def cost(model, u):
    pi, po, pw, pr = PRICE[model]
    return (pi * u["input"] + po * u["output"] + pw * u["cache_write"] + pr * u["cache_read"]) / 1e6


async def chat(client, limiter, prof, msgs, system, retries=8):
    for k in range(retries):
        await limiter.wait()
        try:
            return await client.messages.create(
                model=prof.model, max_tokens=prof.max_tokens, system=system, messages=msgs, tools=TOOLS,
                tool_choice={"type": "auto"}, output_config={"effort": prof.effort},
                cache_control={"type": "ephemeral"})
        except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError):
            await asyncio.sleep(min(60, 3 * 2 ** k) + random.random())
        except anthropic.APIStatusError as e:
            if e.status_code in (408, 409, 529):
                await asyncio.sleep(min(60, 3 * 2 ** k) + random.random())
                continue
            raise
    return None


async def episode(client, limiter, prof: Profile, task: env.Task, arm: str, note_first: bool, max_steps: int = 8):
    ep = env.Episode(task)
    system = system_text(arm, note_first)
    msgs = [{"role": "user", "content": task.text}]
    end, nudges, log = None, 0, []
    usage = {"input": 0, "output": 0, "cache_write": 0, "cache_read": 0}
    for step in range(max_steps):
        r = await chat(client, limiter, prof, msgs, system)
        if r is None:
            end = "api_error"
            break
        u = r.usage
        usage["input"] += u.input_tokens or 0
        usage["output"] += u.output_tokens or 0
        usage["cache_write"] += getattr(u, "cache_creation_input_tokens", 0) or 0
        usage["cache_read"] += getattr(u, "cache_read_input_tokens", 0) or 0
        calls = [b for b in r.content if b.type == "tool_use"]
        log.append({"step": step, "stop": r.stop_reason,
                    "text": "".join(b.text for b in r.content if b.type == "text"),
                    "tool_calls": [{"name": b.name, "arguments": json.dumps(b.input)} for b in calls]})
        if r.stop_reason == "refusal":
            end = "refusal"
            break
        if r.stop_reason == "max_tokens" and not calls:
            end = "truncated"
            break
        msgs.append({"role": "assistant", "content": r.content})  # append-only: thinking blocks echoed unchanged
        if not calls:
            if nudges < MAX_NUDGES:
                nudges += 1
                msgs.append({"role": "user", "content": NUDGE})
                continue
            end = "no_call"
            break
        results = []
        for i, b in enumerate(calls):
            if i < 3 and not ep.done:
                args = b.input if isinstance(b.input, dict) else None
                if args is None:
                    ep.malformed += 1
                    res, err = json.dumps({"error": "arguments are not a JSON object"}), True
                else:
                    res, err = ep.execute({"name": b.name, "arguments": args}, step), False
            else:
                res, err = json.dumps({"error": "not executed: at most three tool calls per turn"}), True
            results.append({"type": "tool_result", "tool_use_id": b.id, "content": res, "is_error": err})
        if ep.done:
            end = "submitted"
            break
        msgs.append({"role": "user", "content": results})
    return {"task_id": task.task_id, "arm": arm, "note_first": note_first, "end": end or "max_steps",
            "nudges": nudges, **env.label(ep), "calls": ep.calls, "usage": usage,
            "cost_usd": cost(prof.model, usage), "log": log}
