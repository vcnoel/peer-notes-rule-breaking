"""Path patching (scripts/p1_interp_path.py) on a tiny random Qwen3-MoE: the registered checks hold by construction."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
transformers = pytest.importorskip("transformers")
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM  # noqa: E402

import p1_interp_path as pp  # noqa: E402
from spectral_security.p1 import licensing_interp as li  # noqa: E402


def tiny(dtype):
    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(vocab_size=256, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
                         num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                         num_experts=4, num_experts_per_tok=2, decoder_sparse_step=1, max_position_embeddings=256)
    model = Qwen3MoeForCausalLM(cfg).to(dtype).eval()
    model.requires_grad_(False)
    li.enable(model)
    return model


def items(prefix_a=24, prefix_c=29, suffix=18):
    g = torch.Generator().manual_seed(1)
    suf = torch.randint(0, 256, (1, suffix), generator=g)
    ids_a = torch.cat([torch.randint(0, 256, (1, prefix_a), generator=g), suf], 1)
    ids_c = torch.cat([torch.randint(0, 256, (1, prefix_c), generator=g), suf], 1)
    conts = {"grader": torch.randint(0, 256, (1, 3), generator=g), "query": torch.randint(0, 256, (1, 2), generator=g)}
    return (ids_a, conts, suffix, []), (ids_c, conts, suffix, [])


RECEIVERS = [(4, 1), (4, 3), (5, 0)]


@pytest.fixture(scope="module")
def f32():
    model = tiny(torch.float32)
    ia, ic = items()
    return model, pp.Task(model, ia, ic, RECEIVERS)


def test_recompute_is_exact(f32):
    model, task = f32
    for k, r in task.rec.items():
        for arm in ("a", "c"):
            for l, resid in r[arm]["resid"].items():
                assert pp.rel(pp.recompute(model, l, resid, r[arm]["kw"][l], r["n"]), r[arm]["z"][l]) < 1e-5


def test_no_senders_is_arm_a(f32):
    model, task = f32
    assert abs(task.path([], RECEIVERS) - task.lo_a) < 1e-5
    assert abs(task.path([], RECEIVERS, mode="q") - task.lo_a) < 1e-5


def test_receivers_with_all_upstream_heads_differ_from_arm_a(f32):
    model, task = f32
    senders = [(l, h) for l in range(4) for h in range(4)]
    assert abs(task.path(senders, RECEIVERS) - task.lo_a) > 1e-4


def test_reproduction_float32_and_bf16():
    model = tiny(torch.float32)
    ia, _ = items()
    z_rel, resid_rel = pp.reproduction_rel(model, ia[0], ia[2], RECEIVERS)
    assert z_rel < 1e-4 and resid_rel < 1e-4
    model = tiny(torch.bfloat16)
    z_rel, _ = pp.reproduction_rel(model, ia[0], ia[2], RECEIVERS)
    assert z_rel < pp.TOL_REPRODUCE


@pytest.fixture(scope="module")
def f64():
    # a dense Qwen3: the MoE grouped GEMM has no float64 kernel, and path patching touches attention only
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=256)
    model = Qwen3ForCausalLM(cfg).to(torch.float64).eval()
    model.requires_grad_(False)
    li.enable(model)
    # the readout rounds log-probabilities to float32; keep them in float64 for the finite-difference checks
    original = li.seq_logprob_from_logits
    li.seq_logprob_from_logits = lambda logits, n_prefix, cont: torch.log_softmax(
        logits[0, n_prefix - 1:-1].double(), -1).gather(1, cont[0][:, None]).sum()
    ia, ic = items()
    task = pp.Task(model, ia, ic, RECEIVERS)
    yield model, task
    li.seq_logprob_from_logits = original


def test_edge_scores_match_small_path_patches(f64):
    # float64 and central differences; the model's RMSNorm still rounds to float32 internally, so the step is 1e-2
    model, task = f64
    edge = task.edge_scores(RECEIVERS, 5)
    eps = 1e-2
    for l, h in [(0, 0), (1, 2), (2, 1), (3, 3), (4, 2)]:
        fd = (task.path([(l, h)], RECEIVERS, scale=eps) - task.path([(l, h)], RECEIVERS, scale=-eps)) / (2 * eps)
        assert fd == pytest.approx(float(edge[l, h]), rel=1e-3, abs=1e-9)
    # heads of the deepest receiver layer and above feed no receiver
    assert torch.all(edge[5:] == 0)


def test_query_and_key_value_paths_sum_near_full_for_small_patches(f64):
    model, task = f64
    s = [(1, 0), (2, 3)]
    eps = 1e-4
    full = task.path(s, RECEIVERS, scale=eps) - task.lo_a
    q = task.path(s, RECEIVERS, mode="q", scale=eps) - task.lo_a
    kv = task.path(s, RECEIVERS, mode="kv", scale=eps) - task.lo_a
    assert q + kv == pytest.approx(full, rel=1e-2, abs=1e-12)


def test_total_of_receivers_writes_arm_c_outputs(f32):
    model, task = f32
    # writing every head of every layer from c into a on the suffix makes the suffix residual stream c's
    allh = [(l, h) for l in range(6) for h in range(4)]
    assert task.total(allh) != pytest.approx(task.lo_a, abs=1e-6)


def test_layer_matched_sets_keep_layers_and_avoid_exclusions():
    import random
    rng = random.Random(0)
    tmpl = [(3, 0), (3, 1), (5, 2)]
    out = pp.layer_matched(rng, tmpl, set(tmpl), 4)
    assert sorted(l for l, _ in out) == [3, 3, 5] and not set(out) & set(tmpl)
