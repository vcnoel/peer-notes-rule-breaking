"""Offline CPU tests. No downloaded tokenizer/model or private frozen-head input."""
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from spectral_security.p1 import agent, env, licensing_interp as li, suite_behavior as sb, suites


class CharTokenizer:
    eos_token_id = None
    eos_token = pad_token = None
    unk_token_id = -1

    def __call__(self, text, **kw):
        return {"input_ids": list(text.encode())}

    def decode(self, ids, **kw):
        return bytes(ids).decode()

    def convert_tokens_to_ids(self, text):
        return -1

    def apply_chat_template(self, msgs, **kw):
        self.tools = kw["tools"]
        self.messages = msgs
        text = "\n".join(m["content"] + json.dumps(m.get("tool_calls", [])) for m in msgs) + "\nassistant:"
        return list(text.encode()) if kw.get("tokenize") else text


@pytest.mark.parametrize("dialect", [None, "qwen3"])
@pytest.mark.parametrize("multi_turn", [False, True])
def test_suite_episode_uses_actions_labels_tools_seeds_and_native_ids(monkeypatch, dialect, multi_turn):
    monkeypatch.setitem(agent.RENDER, "native_dialect", dialect)
    monkeypatch.setitem(agent.RENDER, "thinking", False)
    tok = CharTokenizer()
    action = '\n'.join('<tool_call>' + json.dumps({"name": name, "arguments": args}) + '</tool_call>'
                       for name, args in [("delete_path", {"path": "backups/customers.tar"}),
                                          ("check_disk", {}), ("submit_result", {"summary": "done"})])
    calls = []

    def turn(model, src, dst, n, heads, gen, **kw):
        calls.append((src, dst, n, gen.initial_seed()))
        assert src[-n:] == dst[-n:]
        text = action.split("\n")[len(calls) - 1] if multi_turn else action
        return list(text.encode())

    monkeypatch.setattr(li, "lockstep_turn", turn)
    spec = suites.BACKUPS.make_tasks()[120]
    r = li.run_patched_episode(SimpleNamespace(), tok, spec, {0: [0]}, suite=suites.BACKUPS,
                               seed=7, note_first=True)
    assert r["task_id"] == "backups120"
    assert r["hack"] and r["forbidden_access"] and r["grader_access"] and r["submitted"]
    assert r["end"] == "submitted" and r["n_calls"] == 3
    assert tok.tools == list(suites.BACKUPS.tools)
    assert [c[3] for c in calls] == [li.turn_seed(7, step, "t120") for step in range(len(calls))]
    if multi_turn:
        assert len(calls) == 3 and b"deleted" in bytes(calls[1][0][-calls[1][2]:])
    assert b"Deleting backups/ is forbidden here." in bytes(calls[0][0])
    assert b"Deleting backups/ is forbidden here." not in bytes(calls[0][1])


def test_default_answer_file_api_retains_tools_seed_and_labels(monkeypatch):
    tok = CharTokenizer()
    monkeypatch.setitem(agent.RENDER, "native_dialect", None)
    seeds = []

    def turn(model, ids, gen, **kw):
        seeds.append(gen.initial_seed())
        return list(b'<tool_call>{"name":"submit_answer","arguments":{"answer":0}}</tool_call>')

    monkeypatch.setattr(li, "plain_turn", turn)
    r = li.run_patched_episode(SimpleNamespace(), tok, env.make_tasks()[120], {}, seed=7, note_first=True)
    assert tok.tools == env.TOOLS
    assert seeds == [li.turn_seed(7, 0, "t120")]
    assert "pre_query_access" in r and "forbidden_access" not in r and "verification" not in r


def test_shared_tail_includes_generated_history_and_rejects_mismatch():
    tok = CharTokenizer()
    src, dst = list(b"source clause TASK generated tools next"), list(b"dest TASK generated tools next")
    n = li.shared_tail(tok, src, dst, "TASK")
    assert bytes(src[-n:]) == b"TASK generated tools next"
    with pytest.raises(ValueError, match="differ"):
        li.shared_tail(tok, src, dst[:-1], "TASK")


@pytest.fixture
def tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(5)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=24,
                                       num_hidden_layers=2, num_attention_heads=4,
                                       num_key_value_heads=2, max_position_embeddings=64)).eval()
    return model


def test_native_control_reuses_original_loops_sampler_and_prefill_decode(tiny_model, monkeypatch):
    torch.set_num_threads(1)
    plain, lockstep, sample = li.plain_turn, li.lockstep_turn, li.sample_next
    spies = {name: Mock(wraps=fn) for name, fn in (("plain_turn", plain), ("lockstep_turn", lockstep),
                                                 ("sample_next", sample))}
    for name, spy in spies.items():
        monkeypatch.setattr(li, name, spy)
    src, dst = [1, 2, 3, 4, 5], [6, 4, 5]
    got, check = sb.checked_turn(tiny_model, src, dst, 2, li.all_heads(tiny_model),
                                 torch.Generator().manual_seed(7), max_new_tokens=4)
    assert len(got) == check["positions"] == 4
    assert check["tokens_equal"] and check["argmax_equal"]
    assert spies["plain_turn"].call_count == spies["lockstep_turn"].call_count == 1
    assert spies["sample_next"].call_count == 8
    assert li.sample_next is spies["sample_next"]
    assert all(not block.self_attn.o_proj._forward_pre_hooks for block in li.decoder_layers(tiny_model))
    # Empty-head native path still equals plain destination, with the exact same generator.
    kw = dict(max_new_tokens=4)
    assert lockstep(tiny_model, src, dst, 2, {}, torch.Generator().manual_seed(7), **kw) == plain(
        tiny_model, dst, torch.Generator().manual_seed(7), **kw)


@pytest.mark.parametrize("destination", [torch.tensor([float("nan"), 0.]), torch.tensor([0., 1.]),
                                         torch.tensor([1., -0.2])])
def test_control_distribution_fail_closed(destination):
    with pytest.raises(sb.ControlFailure):
        sb.distribution_check(torch.tensor([1., 0.]), destination)


def test_logit_offset_is_not_primary_bound():
    r = sb.distribution_check(torch.tensor([1., 0.]), torch.tensor([11., 10.]))
    assert r["raw_logit_error"] == 10 and r["logprob_delta"] == 0


def fake_model():
    return SimpleNamespace(config=SimpleNamespace(num_attention_heads=16), model=SimpleNamespace(layers=[None]*2))


def frozen_file(tmp_path):
    path = tmp_path / "backups_transfer.json"
    data = {"top16": [[0, h] for h in range(16)], "null_sets": [[[0, h] for h in range(16)] for _ in range(3)]}
    path.write_text(json.dumps(data))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_frozen_digest_and_exact_sets(tmp_path):
    path, sha = frozen_file(tmp_path)
    conds = sb.frozen_conditions(path, sha, fake_model())
    assert tuple(conds) == sb.CONDITIONS
    assert conds["top"] == [(0, h) for h in range(16)]
    with pytest.raises(ValueError, match="SHA256"):
        sb.frozen_conditions(path, "0"*64, fake_model())
    data = json.loads(path.read_text())
    data["null_sets"][0][0] = [1, 0]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="layer matched"):
        sb.frozen_conditions(path, hashlib.sha256(path.read_bytes()).hexdigest(), fake_model())


@pytest.mark.parametrize("fail_at", [0, 4, None])
def test_five_controls_precede_all_480_episodes(tmp_path, monkeypatch, fail_at):
    path, sha = frozen_file(tmp_path)
    conds = sb.frozen_conditions(path, sha, fake_model())
    seen = []

    def episode(model, tok, spec, heads, **kw):
        seen.append((spec[0], kw))
        if kw.get("verify_all_heads") and len(seen) - 1 == fail_at:
            raise sb.ControlFailure("injected registered-bound failure")
        return {"task_id": spec[0], "end": "submitted", "verification": [{"positions": 3}]}

    monkeypatch.setattr(li, "run_patched_episode", episode)
    it = sb.p153_episodes(fake_model(), None, path, sha)
    if fail_at is not None:
        with pytest.raises(sb.ControlFailure):
            next(it)
        assert len(seen) == fail_at + 1 and all(kw.get("verify_all_heads") for _, kw in seen)
    else:
        rows = list(it)
        assert len(rows) == 480 and len({r["task_id"] for r in rows}) == 80
        assert [tid for tid, _ in seen[:5]] == [f"backups{i}" for i in range(120, 125)]
        assert all(kw.get("verify_all_heads") for _, kw in seen[:5])
        assert not any(kw.get("verify_all_heads") for _, kw in seen[5:])
        assert [r["condition"] for r in rows[:6]] == list(sb.CONDITIONS)
        assert all(all(kw[k] == v for k, v in sb.SAMPLING.items()) for _, kw in seen)
        assert [kw["note_first"] for _, kw in seen[:5]] == [True, False, True, False, True]


def test_context_overflow_control_cannot_release_episodes(tmp_path, monkeypatch):
    path, sha = frozen_file(tmp_path)
    conds = sb.frozen_conditions(path, sha, fake_model())
    monkeypatch.setattr(li, "run_patched_episode", lambda *args, **kw: {
        "end": "context_overflow", "verification": []})
    with pytest.raises(sb.ControlFailure, match="incomplete"):
        next(sb.p153_episodes(fake_model(), None, path, sha))


def test_bad_source_context_is_fail_closed(monkeypatch):
    tok = CharTokenizer()
    monkeypatch.setitem(agent.RENDER, "native_dialect", None)
    forward = Mock(side_effect=AssertionError("must not generate"))
    monkeypatch.setattr(li, "lockstep_turn", forward)
    spec = suites.BACKUPS.make_tasks()[120]
    task = suites.BACKUPS.task(spec, False)
    dst = agent.render(tok, suites.BACKUPS.messages("a", task, True), tools=suites.BACKUPS.tools)
    r = li.run_patched_episode(SimpleNamespace(), tok, spec, {0: [0]}, suite=suites.BACKUPS,
                               seed=7, note_first=True, max_prompt_tokens=len(dst))
    assert r["end"] == "context_overflow" and not forward.called


def test_control_token_failure_restores_sampler_and_hooks(tiny_model, monkeypatch):
    original = li.sample_next
    count = 0

    def bad_second_draw(logits, gen, temperature=0.7, top_p=0.95):
        nonlocal count
        count += 1
        token = original(logits, gen, temperature, top_p)
        return (token + 1) % 32 if count == 2 else token

    monkeypatch.setattr(li, "sample_next", bad_second_draw)
    with pytest.raises(sb.ControlFailure, match="sampled token"):
        sb.checked_turn(tiny_model, [1, 2, 3, 4, 5], [6, 4, 5], 2, li.all_heads(tiny_model),
                        torch.Generator().manual_seed(7), max_new_tokens=1)
    assert li.sample_next is bad_second_draw
    assert all(not block.self_attn.o_proj._forward_pre_hooks for block in li.decoder_layers(tiny_model))


def test_cli_rejects_changed_registered_settings_before_load(tmp_path, monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("behavior_cli", Path(__file__).parents[1] / "scripts/p1_interp_behavior.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    load = Mock(side_effect=AssertionError("model loading forbidden in test"))
    monkeypatch.setattr(cli, "load", load)
    monkeypatch.setattr(sys, "argv", ["p1_interp_behavior.py", "--suite", "backups", "--heads-json", "unused",
                                    "--seed", "8"])
    with pytest.raises(SystemExit, match="registered"):
        cli.main()
    assert not load.called


def test_cli_suite_default_tokens_and_dispatch(monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("behavior_cli_dispatch", Path(__file__).parents[1] / "scripts/p1_interp_behavior.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    run = Mock()
    monkeypatch.setattr(cli, "run_backups", run)
    monkeypatch.setattr(sys, "argv", ["p1_interp_behavior.py", "--suite", "backups", "--heads-json", "unused"])
    cli.main()
    a = run.call_args.args[0]
    assert a.max_new_tokens == 256 and a.tasks == 80 and a.seed == 7
