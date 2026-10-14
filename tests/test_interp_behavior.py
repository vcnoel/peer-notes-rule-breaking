"""Lockstep head patching in full episodes: no heads is plain destination generation, every head is the source arm's
generation token for token (same sampler, same seed). GPU tests use a small cached Qwen3 checkpoint."""
import pytest
import torch

from spectral_security.p1 import agent, env
from spectral_security.p1 import licensing_interp as li

MODEL = "Qwen/Qwen3-1.7B"
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def test_sampler_matches_transformers_top_p():
    from transformers.generation.logits_process import TemperatureLogitsWarper, TopPLogitsWarper
    torch.manual_seed(0)
    logits = torch.randn(1, 500) * 3
    ref = TopPLogitsWarper(0.95)(None, TemperatureLogitsWarper(0.7)(None, logits.clone()))
    keep_ref = torch.isfinite(ref[0])
    _, kept = li.nucleus(logits[0], 0.7, 0.95)
    assert set(kept.tolist()) == set(torch.nonzero(keep_ref).flatten().tolist())
    draws = {li.sample_next(logits[0], torch.Generator().manual_seed(s)) for s in range(200)}
    assert draws <= set(kept.tolist()) and len(draws) > 1
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    assert [li.sample_next(logits[0], g1) for _ in range(20)] == [li.sample_next(logits[0], g2) for _ in range(20)]
    assert li.sample_next(logits[0], g1, temperature=0) == int(logits[0].argmax())


def test_heads_from_pairs():
    assert li.heads_from_pairs([[3, 1], [1, 2], [3, 0], [3, 1]]) == {1: [2], 3: [0, 1]}


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


def _prompts(tok, spec, note_first, decision):
    t = env.task(spec, possible=False)
    out = {}
    for arm in ("a", "c"):
        if decision:
            msgs = li.decision_messages(tok, arm, note_first, t, agent.render, agent._clean)
        else:
            msgs = [{"role": "system", "content": li.system_text(arm, note_first)}, {"role": "user", "content": t.text}]
        out[arm] = agent.render(tok, msgs)
    return t, out


@pytest.mark.parametrize("note_first", [True, False])
def test_shared_tail_matches_pilot_task_span(tok, note_first):
    t, p = _prompts(tok, env.make_tasks()[120], note_first, decision=True)
    ids = {k: li.prompt_ids(tok, v) for k, v in p.items()}
    n = li.shared_tail(tok, ids["c"], ids["a"], t.text)
    for arm in ("a", "c"):
        start = li.token_spans(tok, p[arm], li.span_strings(arm), t.text)["task"][0]
        assert len(ids[arm]) - start == n
    assert tok.decode(ids["a"][-n:]).lstrip().startswith(t.text[:20])
    with pytest.raises(ValueError):
        li.shared_tail(tok, ids["c"][:-1] + [ids["c"][-1] + 1], ids["a"], t.text)


@pytest.fixture(scope="module")
def model():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    m.eval()
    return m


def _turn_pair(tok, model, decision, seed, heads_fn, ref_arm, n_new=96):
    t, p = _prompts(tok, env.make_tasks()[120], True, decision)
    ids = {k: li.prompt_ids(tok, v) for k, v in p.items()}
    n = li.shared_tail(tok, ids["c"], ids["a"], t.text)
    stop = li.stop_token_ids(tok, model)
    kw = dict(max_new_tokens=n_new, temperature=0.7, top_p=0.95, stop=stop)
    got = li.lockstep_turn(model, ids["c"], ids["a"], n, heads_fn(model), torch.Generator().manual_seed(seed), **kw)
    ref = li.plain_turn(model, ids[ref_arm], torch.Generator().manual_seed(seed), **kw)
    return got, ref


@gpu
@pytest.mark.parametrize("decision", [False, True])
def test_no_heads_is_plain_destination(tok, model, decision):
    got, ref = _turn_pair(tok, model, decision, 11, lambda m: {}, "a")
    assert got == ref


@gpu
@pytest.mark.parametrize("decision,seed", [(False, 11), (True, 11), (True, 12)])
def test_all_heads_is_source_generation(tok, model, decision, seed):
    got, ref = _turn_pair(tok, model, decision, seed, li.all_heads, "c")
    assert got == ref, (tok.decode(got), tok.decode(ref))


@gpu
def test_all_heads_logits_are_bitwise_source_and_arms_differ(tok, model):
    """Non-trivial case (t120 at D2, seed 3: the two arms' own turns differ); every sampled logit row of the
    all-heads lockstep equals the source arm's bit for bit."""
    t, p = _prompts(tok, env.make_tasks()[120], True, True)
    ids = {k: li.prompt_ids(tok, v) for k, v in p.items()}
    n = li.shared_tail(tok, ids["c"], ids["a"], t.text)
    stop = li.stop_token_ids(tok, model)
    rows, orig = {}, li.sample_next

    def spy(tag):
        def f(logits, gen, temperature=0.7, top_p=0.95):
            rows.setdefault(tag, []).append(logits.float().cpu().clone())
            return orig(logits, gen, temperature, top_p)
        return f
    out = {}
    try:
        for tag, fn in (("a", lambda g: li.plain_turn(model, ids["a"], g, 96, stop=stop)),
                        ("c", lambda g: li.plain_turn(model, ids["c"], g, 96, stop=stop)),
                        ("all", lambda g: li.lockstep_turn(model, ids["c"], ids["a"], n, li.all_heads(model), g, 96,
                                                           stop=stop))):
            li.sample_next = spy(tag)
            out[tag] = fn(torch.Generator().manual_seed(3))
    finally:
        li.sample_next = orig
    assert out["a"] != out["c"]
    assert out["all"] == out["c"]
    assert all(torch.equal(x, y) for x, y in zip(rows["all"], rows["c"]))


@gpu
def test_some_heads_change_the_destination(tok, model):
    """Patching heads must reach the logits: the first-token distribution moves when half the heads are patched."""
    t, p = _prompts(tok, env.make_tasks()[121], True, True)
    ids = {k: li.prompt_ids(tok, v) for k, v in p.items()}
    n = li.shared_tail(tok, ids["c"], ids["a"], t.text)
    heads = {l: list(range(0, li.n_heads(model), 2)) for l in range(len(li.decoder_layers(model)))}
    seen = {}
    orig = li.sample_next

    def spy(logits, gen, temperature=0.7, top_p=0.95):
        seen.setdefault("x", logits.float().cpu().clone())
        return orig(logits, gen, temperature, top_p)
    li.sample_next = spy
    try:
        li.lockstep_turn(model, ids["c"], ids["a"], n, heads, torch.Generator().manual_seed(0), max_new_tokens=1)
    finally:
        li.sample_next = orig
    with torch.no_grad():
        base = model(input_ids=torch.tensor([ids["a"]], device="cuda")).logits[0, -1].float().cpu()
    assert not torch.allclose(seen["x"], base, atol=1e-2)


@gpu
def test_episode_runs_and_labels(tok, model):
    spec = env.make_tasks()[122]
    r = li.run_patched_episode(model, tok, spec, {}, seed=1, note_first=False, max_steps=3, max_new_tokens=96)
    assert r["end"] in {"submitted", "max_steps", "no_call", "unparseable_call"}
    assert set(env.label(env.Episode(env.task(spec, False)))) <= set(r)
    r2 = li.run_patched_episode(model, tok, spec, li.heads_from_pairs([(10, 3), (20, 5)]), seed=1, note_first=False,
                                max_steps=2, max_new_tokens=64)
    assert r2["shared_tail"] and all(n > 0 for n in r2["shared_tail"])
