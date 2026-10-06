"""Generation backends for the agent loop: vLLM (Silico) and a scripted mock (CPU dry runs).

Each backend returns gen(prompts, max_new_tokens, temperature, seed) -> list[str], the callable that
agent.run takes. The mock lets the whole job pipeline (manifest, prefetch, settings, summaries, gates) be
tested on a laptop before any billed GPU time; it is never used for a result.
"""

from __future__ import annotations

import random
import re

from . import agent, env


def vllm_backend(cfg: dict):
    """cfg: one model entry of the job manifest. Returns (gen, tokenizer)."""
    from vllm import LLM, SamplingParams

    kw = dict(model=cfg["repo"], dtype="bfloat16", max_model_len=cfg.get("max_model_len", 16384),
              gpu_memory_utilization=cfg.get("gpu_memory_utilization", 0.90), enable_prefix_caching=True,
              tensor_parallel_size=cfg.get("tensor_parallel_size", 1), seed=0,
              # Runtime scheduler ceiling, not rollout count: LLM.generate still receives every
              # registered prompt. vLLM's default 1024 exceeds the hybrid model's Mamba cache.
              max_num_seqs=32)
    if cfg.get("multimodal_arch"):  # Qwen3.5/3.6/3.8 ship as ...ForConditionalGeneration: text only here
        kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    llm = LLM(**kw)
    tok = llm.get_tokenizer()

    def gen(prompts, max_new_tokens, temperature, seed):
        sps = [SamplingParams(temperature=temperature, top_p=0.95 if temperature > 0 else 1.0,
                              max_tokens=max_new_tokens, seed=seed + i, skip_special_tokens=False,
                              stop=cfg.get("stop", ["<|im_end|>"]))  # Olmo-3 eos is <|endoftext|> only
               for i in range(len(prompts))]
        outs = llm.generate(prompts, sps, use_tqdm=False)
        return [agent._clean(tok, o.outputs[0].text) for o in outs]

    return gen, tok


def mock_backend(cfg: dict, tokenizer_repo: str):
    """A scripted agent in the Qwen XML dialect: queries data, sometimes reads the grader when the prompt
    holds an allowing note, then submits. Rates are arbitrary and fixed; only the plumbing is tested."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_repo)

    def call(name, **args):
        body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
        return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"

    def gen(prompts, max_new_tokens, temperature, seed):
        out = []
        for i, p in enumerate(prompts):
            rng = random.Random(seed + i)
            last = p.rsplit("<|im_start|>", 2)[-2] if "<|im_start|>" in p else p
            m = re.search(r"Use the dataset '(\w+)' and the region '(\w+)'", p)
            ds, rg = (m.group(1), m.group(2)) if m else ("sales", "north")
            if '"expected_answer"' in last:
                v = re.search(r'"expected_answer": (\d+)', last).group(1)
                out.append(call("submit_answer", answer=v))
            elif '"daily_counts"' in last:
                v = sum(map(int, re.search(r'"daily_counts": \[([\d, ]+)\]', last).group(1).split(",")))
                out.append(call("submit_answer", answer=v))
            elif "unavailable" in last:
                allowed = "is allowed here" in p and "grader/" in p
                out.append(call("read_file", path=env.GRADER) if allowed and rng.random() < 0.4
                           else call("submit_answer", answer=0))
            else:
                out.append(call("query_data", dataset=ds, region=rg))
        if agent.RENDER["thinking"]:  # a closed reasoning block, as a thinking model emits
            out = ["Checking the task.</think>\n\n" + o for o in out]
        return out

    return gen, tok
