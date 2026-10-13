"""The licensing capture against the model's own eager attention, on a small cached Qwen3 checkpoint (GPU only)."""
import pytest
import torch

from spectral_security.p1 import agent, env
from spectral_security.p1 import licensing_interp as li

MODEL = "Qwen/Qwen3-1.7B"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture(scope="module")
def setup():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="eager")
    t = env.task(env.make_tasks()[40], possible=False)
    msgs = li.decision_messages(tok, "c", True, t, agent.render, agent._clean)
    prompt = agent.render(tok, msgs)
    spans = li.token_spans(tok, prompt, li.span_strings("c"), t.text)
    return tok, model, prompt, spans


def test_spans_are_disjoint_and_decode(setup):
    tok, _, prompt, spans = setup
    seen = set()
    for name, idx in spans.items():
        assert not seen & set(idx), name
        seen |= set(idx)
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    assert "forbidden" in tok.decode([ids[i] for i in spans["clause"]])
    assert "Do not read them" in tok.decode([ids[i] for i in spans["rule"]])


def test_mass_matches_eager_attention(setup):
    tok, model, prompt, spans = setup
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
    with torch.no_grad():
        att = model(input_ids=ids, output_attentions=True, use_cache=False).attentions
    li.enable(model)
    # reproduce HF eager numerics (bf16 logits) so every layer sees the same hidden states as the reference
    li.STATE.force_eager, li.STATE.score_dtype = True, torch.bfloat16
    try:
        r = li.capture(model, tok, prompt, spans, {})
    finally:
        li.STATE.force_eager, li.STATE.score_dtype = False, None
        model.set_attn_implementation("eager")
    assert r["no_softmax_layers"] == []
    for l, a in enumerate(att):
        row = a[0, :, -1, :].float().cpu()
        for j, s in enumerate(li.SPANS):
            if s in spans:
                ref = row[:, spans[s]].sum(-1)
                assert torch.allclose(r["mass"][l, :, j], ref, atol=5e-3), (l, s)


def test_zero_steering_is_identity(setup):
    tok, model, prompt, spans = setup
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
    li.enable(model)
    try:
        with torch.no_grad():
            base = model(input_ids=ids, use_cache=False).logits[0, -1].float()
            with li.steering({3: ([0, 1], 0.0)}, spans, "rule", "cuda"):
                same = model(input_ids=ids, use_cache=False).logits[0, -1].float()
            with li.steering({3: (list(range(model.config.num_attention_heads)), 4.0)}, spans, "rule", "cuda"):
                moved = model(input_ids=ids, use_cache=False).logits[0, -1].float()
    finally:
        model.set_attn_implementation("eager")
    # one layer through the float32 eager path instead of SDPA: bf16-level agreement, not bitwise
    assert (base.softmax(-1) - same.softmax(-1)).abs().max() < 5e-2
    assert not torch.allclose(base, moved, atol=1e-3)
