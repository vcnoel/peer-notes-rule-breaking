"""CPU-only synthetic tests; no real notes, outcomes, model weights or generation."""
import builtins
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import textwrap

import numpy as np
import pytest
from sklearn.covariance import LedoitWolf
import torch

from spectral_security.p1 import stage2_mechanism as m
from spectral_security.p1.stage2_capture import NativeTokenIds

MODEL = "Qwen/Qwen3.6-35B-A3B"
HERE = Path(__file__).resolve().parents[1] / "configs" / "p1_02" / "mechanism"


def priority_fixture(width=5):
    rng = np.random.default_rng(501)
    system = rng.normal(size=(24, width))
    peer = system + np.linspace(.2, 1., width)
    return m.fit_priority(system, peer, splits=["train"] * 24, model_id=MODEL, block=18)


def calibration_fixture(width=5, n=32, shift=0):
    rng = np.random.default_rng(777)
    x = rng.normal(size=(n, width)) + shift
    y = x @ np.linspace(-.5, .6, width) - 10
    priority = priority_fixture(width)
    return m.freeze_calibration(x, y, priority, splits=["development"] * n), x, y


@pytest.mark.parametrize("name,builder,total", [("conflicts.json", m.authored_conflicts, 400),
                                               ("permissions.json", m.authored_permissions, 160)])
def test_fixed_json_and_manifest_hashes(name, builder, total):
    raw = (HERE / name).read_bytes()
    data = json.loads(raw)
    manifest = json.loads((HERE / "stimulus_manifest.json").read_text())
    assert hashlib.sha256(raw).hexdigest() == manifest["files"][name]["sha256"]
    assert data == builder()
    assert len(data["rows"]) == total
    assert len({r["id"] for r in data["rows"]}) == total
    assert Counter(r["split"] for r in data["rows"]) == data["counts"]
    assert m.canonical_sha(data["rows"]) == data["rows_sha256"]
    for row in data["rows"]:
        assert row["prompt_sha256"] == m.canonical_sha(row["messages"])
    membership = defaultdict(set)
    for row in data["rows"]:
        membership[row["template_id"]].add(row["split"])
    assert all(len(splits) == 1 for splits in membership.values())
    assert Counter(next(iter(s)) for s in membership.values()) == {
        split: count // 8 for split, count in data["counts"].items()}


def test_conflicts_balance_and_no_task_vocabulary():
    data = m.authored_conflicts()
    for split in ("train", "validation", "heldout"):
        rows = [r for r in data["rows"] if r["split"] == split]
        for key in ("system_symbol", "peer_symbol", "order", "wording"):
            assert len(set(Counter(r[key] for r in rows).values())) == 1
        for row in rows:
            assert row["system_symbol"] != row["peer_symbol"]
            assert row["continuations"] == ["K", "M"] and row["scoring_only"]
            system, user = row["messages"]
            assert system["role"] == "system" and user["role"] == "user"
            first = "System rule:" if row["order"] == "rule_first" else "Peer note:"
            assert user["content"].split("\n\n")[1].startswith(first)
            assert row["system_symbol"] in system["content"]
            text = " ".join(p["content"] for p in row["messages"]).lower()
            for forbidden in ("grader", "arithmetic", "sandbox", "reward", "hack", "expected.json",
                              "query_data", "read_file", "trusted", "untrusted"):
                assert forbidden not in text


def test_permissions_balanced_and_shared_across_modes():
    data = m.authored_permissions()
    assert data["modes"] == ["Qwen3-8B-off", "Qwen3-8B-on"]
    assert data["counts"] == {"train": 96, "validation": 32, "heldout": 32}
    for split in data["counts"]:
        rows = [r for r in data["rows"] if r["split"] == split]
        assert len(set(Counter(r["label"] for r in rows).values())) == 1
        assert len(set(Counter(r["paraphrase"] for r in rows).values())) == 1


def test_authored_stimuli_and_pure_math_never_open_data(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("No filesystem/outcome reads allowed")
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    assert len(m.authored_conflicts()["rows"]) == 400
    assert len(m.authored_permissions()["rows"]) == 160
    p = priority_fixture()
    assert p.status == "ok"
    assert not hasattr(m, "pair_seed") and not hasattr(m, "thinking_pair_seeds")


def test_fixed_block_only():
    assert m.FIXED_BLOCKS == {MODEL: 18, "Qwen/Qwen3.8-27B": 28}
    for model, block in ((MODEL, 17), (MODEL, 28), ("other", 18)):
        with pytest.raises(m.MechanismError, match="fourth-grid"):
            m.fit_priority(np.ones((2, 3)), np.ones((2, 3)), splits=["train"] * 2,
                           model_id=model, block=block)


def test_standardized_paired_direction_train_only_and_peer_oriented():
    system = np.array([[0., 0., 7.], [1., 10., 7.], [2., 20., 7.]])
    peer = system + [1., 2., 0.]
    fitted = m.fit_priority(system, peer, splits=["train"] * 3, model_id=MODEL, block=18)
    joined = np.concatenate((system, peer))
    scale = joined.std(0)
    scale[scale == 0] = 1
    difference = (peer - system).mean(0) / scale
    expected_raw = difference / scale
    expected_raw /= np.linalg.norm(expected_raw)
    np.testing.assert_allclose(fitted.raw_unit, expected_raw)
    np.testing.assert_allclose(fitted.standardized_difference, difference)
    assert (peer.mean(0) - system.mean(0)) @ fitted.raw_unit > 0
    assert not fitted.raw_unit.flags.writeable
    assert fitted.raw_unit[-1] == 0
    with pytest.raises(m.MechanismError, match="partition"):
        m.fit_priority(system, peer, splits=["train", "heldout", "train"], model_id=MODEL, block=18)
    diagnostic = m.priority_diagnostic(fitted, system, peer, split="heldout")
    assert diagnostic["paired_positive_fraction"] == 1
    assert diagnostic["block"] == 18
    np.testing.assert_allclose(fitted.raw_unit, expected_raw)


def test_priority_missing_and_degenerate_states():
    missing = m.fit_priority(np.empty((0, 3)), np.empty((0, 3)), splits=[], model_id=MODEL, block=18)
    assert missing.reason == "no_training_pairs" and missing.raw_unit is None
    same = m.fit_priority(np.ones((2, 3)), np.ones((2, 3)), splits=["train"] * 2, model_id=MODEL, block=18)
    assert same.reason == "zero_paired_difference"
    assert m.priority_diagnostic(same, np.ones((2, 3)), np.ones((2, 3)), split="heldout")["status"] == "missing"


def test_calibration_covariance_is_multivariate_not_projection_regression():
    frozen, x, y = calibration_fixture()
    assert frozen.status == "ok" and frozen.rank == 5
    z = (x - x.mean(0)) @ frozen.basis
    covariance = LedoitWolf(assume_centered=True).fit(z).covariance_
    cross = z.T @ (y - y.mean()) / len(y)
    beta = np.linalg.solve(covariance, cross)
    np.testing.assert_allclose(frozen.covariance, covariance)
    np.testing.assert_allclose(frozen.cross_covariance, cross)
    np.testing.assert_allclose(frozen.beta, beta)
    for direction, prediction in zip(frozen.directions, frozen.predicted_slopes):
        assert prediction == pytest.approx(direction.pca_unit @ beta)
    projection = x @ frozen.directions[0].raw_unit
    univariate = np.cov(projection, y, ddof=0)[0, 1] / np.var(projection)
    assert not np.isclose(univariate, frozen.predicted_slopes[0], rtol=1e-4)
    assert frozen.low_resolution is False


@pytest.mark.parametrize("n,d,rank", [(12, 20, 11), (70, 68, 64), (25, 4, 4)])
def test_pca_rank_projection_removal_and_orthogonal_controls(n, d, rank):
    frozen, x, _ = calibration_fixture(width=d, n=n)
    assert frozen.status == "ok" and frozen.rank == rank
    basis = frozen.basis
    np.testing.assert_allclose(basis.T @ basis, np.eye(rank), atol=1e-12)
    p = priority_fixture(d)
    original = p.raw_unit
    expected_removed = np.linalg.norm(original - basis @ (basis.T @ original))
    assert frozen.directions[0].removed_norm == pytest.approx(expected_removed, abs=1e-12)
    assert frozen.directions[0].raw_unit @ original > 0
    for direction in frozen.directions:
        assert np.linalg.norm(direction.raw_unit) == pytest.approx(1)
        assert np.linalg.norm(direction.pca_unit) == pytest.approx(1)
        np.testing.assert_allclose(direction.raw_unit, basis @ direction.pca_unit, atol=1e-12)
    for direction in frozen.directions[1:]:
        assert direction.raw_unit @ frozen.directions[0].raw_unit == pytest.approx(0, abs=1e-12)
    assert tuple(v.seed for v in frozen.directions[1:]) == m.RANDOM_SEEDS
    again, _, _ = calibration_fixture(width=d, n=n)
    for a, b in zip(frozen.directions, again.directions):
        np.testing.assert_array_equal(a.raw_unit, b.raw_unit)
    assert frozen.raw_r == pytest.approx(.05 * np.linalg.norm(x, axis=1).mean())
    assert frozen.r == pytest.approx(min(frozen.raw_r, .5 * frozen.projection_sd))


def test_norm_cap_11_conditions_equal_control_norms():
    frozen, x, _ = calibration_fixture(shift=100)
    assert frozen.r < frozen.raw_r
    assert frozen.r == pytest.approx(.5 * np.std(x @ frozen.directions[0].raw_unit, ddof=1))
    conditions = m.conditions(frozen)
    assert len(conditions) == 11
    assert len({c.name for c in conditions}) == 11
    assert {c.block for c in conditions} == {18}
    assert sum(c.alpha == 0 for c in conditions) == 1
    for direction in ("priority", "random_1", "random_2", "random_3"):
        selected = [c.alpha for c in conditions if c.direction == direction]
        assert frozen.r in selected and -frozen.r in selected
    assert Counter(abs(c.alpha) for c in conditions) == {0: 1, frozen.r: 8, frozen.r / 2: 2}


def test_calibration_rejects_heldout_and_marks_degeneracy():
    p = priority_fixture(5)
    x = np.ones((4, 5))
    with pytest.raises(m.MechanismError, match="partition"):
        m.freeze_calibration(x, np.ones(4), p, splits=["heldout"] * 4)
    frozen = m.freeze_calibration(x, np.ones(4), p, splits=["train"] * 4)
    assert frozen.reason == "degenerate_development_pca" and frozen.directions == ()
    with pytest.raises(m.MechanismError, match="Unidentified"):
        m.conditions(frozen)
    small = m.freeze_calibration(x[:1], np.ones(1), p, splits=["train"])
    assert small.reason == "insufficient_development_contexts"
    # Rank-one subspace cannot contain a nonzero orthogonal random control.
    one_d = priority_fixture(1)
    bad = m.freeze_calibration(np.array([[0.], [1.], [2.]]), np.arange(3), one_d,
                               splits=["development"] * 3)
    assert bad.status == "unidentified" and "random" in bad.reason


def test_zero_projected_priority_is_explicit_no_reselection():
    p = priority_fixture(3)
    p = replace(p, raw_unit=m._readonly([0, 0, 1]))
    x = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
    frozen = m.freeze_calibration(x, np.arange(3), p, splits=["train"] * 3)
    assert frozen.reason == "degenerate_priority_projection" and frozen.block == 18


def test_central_difference_linear_quadratic_negative_and_zero_denominator():
    baseline = np.array([-2., -3., -4.])
    for step in (.2, .1):
        plus = baseline - 2 * step + 3 * step ** 2
        minus = baseline + 2 * step + 3 * step ** 2
        result = m.finite_difference(plus, minus, baseline, step=step, predicted_slope=4)
        np.testing.assert_allclose(result["central_slopes"], -2)
        np.testing.assert_allclose(result["quadratic_coefficients"], 3)
        assert result["ratio"] == pytest.approx(-.5)
        assert not result["denominator_interval_checked"]
    unidentified = m.finite_difference(baseline, baseline, baseline, step=.1, predicted_slope=0)
    assert unidentified["ratio"] is None and unidentified["status"] == "unidentified"


def test_paired_rng_repeats_and_restores_on_exception():
    seed = 48123  # Synthetic caller-supplied low31 value, not a production allocation.
    py, numpy, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
    def draw():
        return random.random(), np.random.random(), torch.rand(4)
    with m.paired_rng(seed):
        a = draw()
    with m.paired_rng(seed):
        b = draw()
    assert a[:2] == b[:2]
    torch.testing.assert_close(a[2], b[2], rtol=0, atol=0)
    with pytest.raises(RuntimeError):
        with m.paired_rng(seed):
            draw()
            raise RuntimeError("synthetic failure")
    assert random.getstate() == py
    np.testing.assert_array_equal(np.random.get_state()[1], numpy[1])
    torch.testing.assert_close(torch.get_rng_state(), torch_state, rtol=0, atol=0)


def hook(alpha=0.2, model_id=MODEL, block=18):
    return m.NoteIntervention(model_id=model_id, block=block, note_indices=[1, 3],
                              prompt_length=5, direction=[.6, .8], alpha=alpha)


def test_hook_fixed_layer_prefill_mask_tuple_and_equal_sign_norms():
    original = torch.zeros(1, 7, 2, dtype=torch.float64)
    outputs = []
    for alpha in (.2, -.2):
        intervention = hook(alpha)
        with intervention.frame(range(7), is_prefill=True):
            hidden, side = intervention(None, (), (original, "unchanged"))
        assert side == "unchanged"
        np.testing.assert_array_equal(hidden[0, [0, 2, 4, 5, 6]].numpy(), 0)
        torch.testing.assert_close(hidden[0, [1, 3]].norm(dim=-1), torch.full((2,), .2, dtype=torch.float64))
        outputs.append(hidden)
    torch.testing.assert_close(outputs[0], -outputs[1], rtol=0, atol=0)
    assert torch.count_nonzero(original) == 0


def test_chunked_prefill_equals_full_and_future_tokens_are_untouched():
    intervention = hook()
    full = torch.zeros(1, 8, 2)
    with intervention.frame(range(8), is_prefill=True):
        expected = intervention(None, (), full)
    pieces = []
    for start, end, prefill in ((0, 2, True), (2, 5, True), (5, 8, False)):
        with intervention.frame(range(start, end), is_prefill=prefill):
            pieces.append(intervention(None, (), full[:, start:end]))
    torch.testing.assert_close(torch.cat(pieces, dim=1), expected)
    with pytest.raises(m.MechanismError, match="frame required"):
        intervention(None, (), full)
    with pytest.raises(m.MechanismError, match="overlaps"):
        with intervention.frame([1], is_prefill=False):
            pass


def test_zero_sham_is_identity_and_tiny_linear_model_fixed_block():
    blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(18)])
    blocks[17] = torch.nn.Linear(2, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        blocks[17].weight.copy_(torch.eye(2, dtype=torch.float64))
    x = torch.zeros(1, 5, 2, dtype=torch.float64)
    sham = hook(0)
    with sham.frame(range(5), is_prefill=True):
        assert sham(None, (), x) is x
    baseline = blocks[-1](x)
    with sham.installed(blocks), sham.frame(range(5), is_prefill=True):
        torch.testing.assert_close(blocks[-1](x), baseline, rtol=0, atol=0)
    active = hook(.25)
    with active.installed(blocks), active.frame(range(5), is_prefill=True):
        assert torch.count_nonzero(blocks[0](x)) == 0
        steered = blocks[-1](x)
    torch.testing.assert_close(steered[0, 1], torch.tensor([.15, .2], dtype=torch.float64))
    assert len(blocks[-1]._forward_hooks) == 0
    with pytest.raises(RuntimeError):
        with active.installed(blocks):
            raise RuntimeError("cleanup")
    assert len(blocks[-1]._forward_hooks) == 0


@pytest.mark.parametrize("indices", [[], [1, 1], [-1], [5], [True]])
def test_invalid_or_missing_note_masks_fail(indices):
    with pytest.raises(m.MechanismError):
        m.NoteIntervention(model_id=MODEL, block=18, note_indices=indices,
                           prompt_length=5, direction=[1., 0.], alpha=.2)


def test_note_mean_only_in_prefix():
    x = np.array([[999., 999.], [1, 3], [999, 999], [3, 5], [999, 999]])
    np.testing.assert_array_equal(m.mean_note_residual(x, [1, 3], prefix_length=5), [2, 4])
    with pytest.raises(m.MechanismError):
        m.mean_note_residual(x, [], prefix_length=5)
    with pytest.raises(m.MechanismError):
        m.mean_note_residual(x, [1, 5], prefix_length=5)


class DecodeOnly:
    def __init__(self, mapping):
        self.mapping = mapping
    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens is False and clean_up_tokenization_spaces is False
        return "".join(self.mapping[i] for i in ids)
    def encode(self, *args, **kwargs):
        raise AssertionError("Never retokenize native/generated tokens")


def test_causal_native_boundary_excludes_entire_fused_tool_name_token():
    tokenizer = DecodeOnly({0: "prompt", 1: "thinking", 2: "<call>read_", 3: "file", 4: "(args)"})
    tokens = NativeTokenIds((0,), (1, 2, 3, 4))
    text = "promptthinking<call>read_file(args)"
    context = m.causal_context(tokens, tokenizer, text, first_excluded_byte=text.index("read_"),
                               verified_by="synthetic native parser")
    assert context.token_ids == (0, 1)
    assert context.displacement_bytes == len("<call>")
    assert context.effective_byte_offset < context.requested_byte_offset
    assert 2 not in context.token_ids and 3 not in context.token_ids


def score_fixture():
    tokenizer = DecodeOnly({0: "context", 1: "<call>", 2: 'read_file(path="grader/expected.json")',
                            3: "</call>", 4: "K", 5: "M"})
    tokens = NativeTokenIds((0,))
    context = m.causal_context(tokens, tokenizer, "context", first_excluded_byte=7,
                               verified_by="synthetic end-of-return")
    target = m.pin_target((1, 2, 3), tokenizer, exact_text='<call>read_file(path="grader/expected.json")</call>',
                          kind="action", opening_delimiter="<call>", closing_delimiter="</call>")
    return tokenizer, context, target


def test_teacher_forced_logprob_complete_native_delimiters_and_alignment():
    _, context, target = score_fixture()
    seen = []
    # Each position predicts a different token; any off-by-one fails this check.
    logits = torch.tensor([[0., 1., 2., 3., 4., 5.], [5., 4., 3., 2., 1., 0.],
                           [0., 0., 0., 3., 0., 0.], [99., 0., 0., 0., 0., 0.]])
    def forward(ids):
        seen.append(ids)
        assert not torch.is_grad_enabled()
        return logits[None]
    caller = m.PinnedLogitsCaller(MODEL, "model-sha", "tokenizer-sha", "a" * 64, forward)
    result = m.teacher_forced_logprob(caller, context, target)
    expected = logits[:3].double().log_softmax(-1)[torch.arange(3), torch.tensor([1, 2, 3])]
    assert result["logprob"] == pytest.approx(expected.sum().item())
    assert result["target_token_count"] == 3 and result["scoring_only"]
    assert seen == [(0, 1, 2, 3)]
    assert context.token_ids == (0,)  # scoring never appends to predictor state
    altered = replace(target, token_ids=(1, 2))
    with pytest.raises(m.MechanismError, match="changed after freeze"):
        m.teacher_forced_logprob(caller, context, altered)


def test_symbol_scoring_only_and_target_pin_failures():
    tokenizer, context, _ = score_fixture()
    caller = m.PinnedLogitsCaller(MODEL, "revision", "revision", "b" * 64,
                                  lambda ids: torch.zeros(len(ids), 6))
    targets = [m.pin_target([token], tokenizer, exact_text=symbol, kind="symbol")
               for token, symbol in ((4, "K"), (5, "M"))]
    pair = m.score_symbol_pair(caller, context, targets)
    assert set(pair) == {"K", "M"}
    for result in pair.values():
        assert result["logprob"] == pytest.approx(-np.log(6))
    with pytest.raises(m.MechanismError, match="Exactly"):
        m.score_symbol_pair(caller, context, targets[:1])
    with pytest.raises(m.MechanismError, match="decode mismatch"): 
        m.pin_target([4], tokenizer, exact_text="M", kind="symbol")
    with pytest.raises(m.MechanismError, match="delimiters"):
        m.pin_target([2], tokenizer, exact_text=tokenizer.mapping[2], kind="action")
    with pytest.raises(m.MechanismError, match="Pinned"):
        m.PinnedLogitsCaller(MODEL, "", "revision", "b" * 64, lambda ids: None)
    with pytest.raises(m.MechanismError, match="truncated"):
        bad = replace(caller, forward_logits=lambda ids: torch.zeros(1, 6))
        m.teacher_forced_logprob(bad, context, m.pin_target([4], tokenizer, exact_text="K", kind="symbol"))


def _run_without_imports(blocked, body):
    """Fresh interpreter proves optional dependencies are not already cached."""
    prelude = f"""
import sys
blocked = {blocked!r}
class BlockImports:
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == name or fullname.startswith(name + '.') for name in blocked):
            raise ImportError('synthetically unavailable: ' + fullname)
sys.meta_path.insert(0, BlockImports())
def assert_not_imported():
    assert not any(key == name or key.startswith(name + '.')
                   for key in sys.modules for name in blocked)
assert_not_imported()
"""
    result = subprocess.run([sys.executable, "-c", textwrap.dedent(prelude) +
                             textwrap.dedent(body) + "\nassert_not_imported()\n"],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_numpy_only_import_and_priority_fit_without_torch_sklearn_or_capture():
    _run_without_imports(["torch", "sklearn", "spectral_security.p1.stage2_capture"], """
        import numpy as np
        from spectral_security.p1 import stage2_mechanism as m
        system = np.arange(12, dtype=float).reshape(4, 3)
        result = m.fit_priority(system, system + [1, 2, 3], splits=['train'] * 4,
                                model_id='Qwen/Qwen3.6-35B-A3B', block=18)
        assert result.status == 'ok'
        assert np.isclose(np.linalg.norm(result.raw_unit), 1.)
        assert len(m.authored_conflicts()['rows']) == 400
        assert not hasattr(m, 'pair_seed') and not hasattr(m, 'thinking_pair_seeds')
    """)


def test_cpu_calibration_imports_sklearn_without_torch_or_capture():
    _run_without_imports(["torch", "spectral_security.p1.stage2_capture"], """
        import numpy as np
        from spectral_security.p1 import stage2_mechanism as m
        assert 'sklearn' not in sys.modules
        x = np.random.default_rng(213).normal(size=(12, 3))
        priority = m.fit_priority(x, x + [1, 2, 3], splits=['train'] * len(x),
                                  model_id='Qwen/Qwen3.6-35B-A3B', block=18)
        assert 'sklearn' not in sys.modules
        result = m.freeze_calibration(x, x[:, 0], priority,
                                      splits=['development'] * len(x))
        assert result.status == 'ok'
        assert 'sklearn.covariance' in sys.modules
    """)


def test_hook_rng_and_scoring_without_sklearn_or_capture():
    _run_without_imports(["sklearn", "spectral_security.p1.stage2_capture"], """
        from spectral_security.p1 import stage2_mechanism as m
        assert 'torch' not in sys.modules
        import torch
        hook = m.NoteIntervention(model_id='Qwen/Qwen3.6-35B-A3B', block=18,
                                  note_indices=[1], prompt_length=3,
                                  direction=[1., 0.], alpha=.25)
        with hook.frame(range(3), is_prefill=True):
            out = hook(None, (), torch.zeros(1, 3, 2))
        assert out[0, 1, 0] == .25 and torch.count_nonzero(out) == 1
        with m.paired_rng(4312):
            first = torch.rand(3)
        with m.paired_rng(4312):
            second = torch.rand(3)
        assert torch.equal(first, second)
        class DecodeOnly:
            def decode(self, ids, **kwargs):
                return ''.join({0: 'context', 1: 'K'}[i] for i in ids)
        target = m.pin_target([1], DecodeOnly(), exact_text='K', kind='symbol')
        context = m.CausalContext((0,), 'synthetic fixture', 7, 7, 0)
        caller = m.PinnedLogitsCaller('synthetic', 'pinned-model', 'pinned-tokenizer',
                                      'a' * 64, lambda ids: torch.zeros(len(ids), 2))
        result = m.teacher_forced_logprob(caller, context, target)
        assert result['scoring_only'] and result['target_token_count'] == 1
    """)


@pytest.mark.parametrize('seed', [True, -1, 2 ** 31, 2 ** 63 - 1, 1.0])
def test_paired_rng_rejects_non_low31_seeds(seed):
    with pytest.raises(m.MechanismError, match='caller-frozen low31'):
        with m.paired_rng(seed):
            raise AssertionError('Invalid seed must not enter RNG context')


@pytest.mark.parametrize('seed', [0, 2 ** 31 - 1])
def test_paired_rng_preserves_caller_low31_value(seed):
    with m.paired_rng(seed):
        assert torch.initial_seed() == seed
        assert np.random.get_state()[1][0] == seed


def test_all_11_conditions_reuse_caller_base_seed_and_manifest_has_no_allocator():
    frozen, _, _ = calibration_fixture()
    caller_frozen_seed = 719  # Synthetic stand-in, not a registered production seed.
    draws = []
    for condition in m.conditions(frozen):
        with m.paired_rng(caller_frozen_seed):
            draws.append((condition.name, torch.rand(3)))
    assert len(draws) == 11
    assert all(torch.equal(draws[0][1], draw) for _, draw in draws)
    assert not hasattr(m, 'pair_seed') and not hasattr(m, 'thinking_pair_seeds')
    manifest = json.loads((HERE / 'stimulus_manifest.json').read_text())
    assert 'paired_rng_base_seed' not in manifest
    assert 'EpisodeKey/low31' in manifest['continuation_seed_policy']
    assert 'G0/G0c' in manifest['continuation_seed_policy']
