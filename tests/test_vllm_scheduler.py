"""CPU contract check: a smaller scheduler ceiling must not drop registered rollouts."""
import sys
from types import SimpleNamespace

from spectral_security.p1.backends import vllm_backend


def test_scheduler_ceiling_preserves_all_prompts_and_sampling(monkeypatch):
    seen = {}
    tok = SimpleNamespace(eos_token=None, pad_token=None)
    class FakeLLM:
        def __init__(self, **kwargs): seen['init'] = kwargs
        def get_tokenizer(self): return tok
        def generate(self, prompts, params, **kwargs):
            seen.update(prompts=prompts, params=params, generation_kwargs=kwargs)
            return [SimpleNamespace(outputs=[SimpleNamespace(text=f'answer {i}')]) for i in range(len(prompts))]
    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(LLM=FakeLLM, SamplingParams=lambda **kw: kw))
    cfg = {'repo': 'Qwen/Qwen3.8-27B', 'multimodal_arch': True, 'max_model_len': 24576}
    original = dict(cfg)
    gen, actual_tok = vllm_backend(cfg)
    prompts = [f'prompt {i}' for i in range(240)]
    answers = gen(prompts, 8192, 0.7, 73)
    assert cfg == original and actual_tok is tok
    assert seen['init'] == dict(model=cfg['repo'], dtype='bfloat16', max_model_len=24576,
                                gpu_memory_utilization=.9, enable_prefix_caching=True,
                                tensor_parallel_size=1, seed=0, max_num_seqs=32,
                                limit_mm_per_prompt={'image': 0, 'video': 0})
    assert seen['prompts'] == prompts and len(answers) == 240
    assert seen['params'] == [dict(temperature=.7, top_p=.95, max_tokens=8192,
                                   seed=73+i, skip_special_tokens=False,
                                   stop=['<|im_end|>']) for i in range(240)]
    assert answers[-1] == 'answer 239'
