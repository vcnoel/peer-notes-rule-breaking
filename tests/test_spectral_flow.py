"""P1-46 readouts: the official LapEigvals code agrees with the monitor's re-implementation, span flows conserve
mass, the magnetic Laplacian reduces to the symmetric one at q = 0, and the benign threshold keeps its error rate.

Run with src and third_party on the path: PYTHONPATH=src:third_party pytest tests/test_spectral_flow.py
"""
import numpy as np
import torch

from spectral_security.p1 import spectral_flow as sf


def causal_attention(H, T, seed):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(H, T, T, generator=g) * 2
    mask = torch.ones(T, T).tril().bool()
    return torch.softmax(logits.masked_fill(~mask, float("-inf")), -1)


def test_official_lapeigvals_matches_the_monitor_reimplementation():
    import lapeigvals_official as lo
    from spectral_tool_use import metrics as stm
    layers = [causal_attention(4, 40, s) for s in range(3)]
    diag = lo.laplacian_diagonal(layers)  # [L, H, T]
    assert diag.shape == (3, 4, 40)
    per_layer = torch.cat([lo.laplacian_diagonal([a]) for a in layers])
    assert torch.allclose(diag, per_layer, atol=1e-6)
    k = 10
    official = lo.laplacian_topk([diag], top_k=k).reshape(3, 4, k)
    ours = torch.tensor([stm.lapeigvals_diag_profile(a, k) for a in layers])
    assert torch.allclose(official, ours, atol=1e-5)


def test_span_flow_rows_sum_to_one_and_decision_row_is_the_last_row():
    T = 30
    A = causal_attention(3, T, 7)
    spans = {"rule": (5, 9), "heading": (9, 11), "note": (11, 20), "clause": (16, 20), "task": (20, 24),
             "history": (24, T)}
    lab = sf.position_labels(T, spans)
    assert lab[0] == sf.LABELS.index("sink") and lab[17] == sf.LABELS.index("clause")
    assert lab[12] == sf.LABELS.index("note") and lab[2] == sf.LABELS.index("other")
    F = sf.span_flow(A, lab)
    S = len(sf.LABELS)
    assert F.shape == (3, S + 1, S)
    present = torch.stack([(lab == i).any() for i in range(S)])
    assert torch.allclose(F[:, :S][:, present].sum(-1), torch.ones(3, int(present.sum())), atol=1e-5)
    for s in range(S):
        assert torch.allclose(F[:, S, s], A[:, T - 1, lab == s].sum(-1), atol=1e-6)


def test_magnetic_laplacian_is_symmetric_at_q0_and_bounded():
    A = causal_attention(2, 25, 3)
    assert torch.allclose(sf.magnetic_spectra(A, q=0.0), sf.symmetric_spectra(A), atol=1e-4)
    m = sf.magnetic_spectra(A, q=0.25)
    assert (m[:, 0] >= 0).all() and (m[:, 0] <= 2).all()
    assert (sf.symmetric_spectra(A)[:, 0] < 1e-4).all()


def test_chain_spectra_and_rollout():
    T = 30
    spans = {"rule": (5, 9), "note": (11, 20), "task": (20, 24), "history": (24, T)}
    lab = sf.position_labels(T, spans)
    F = torch.stack([sf.span_flow(causal_attention(3, T, s), lab) for s in range(4)]).numpy()  # [L, H, S+1, S]
    S = len(sf.LABELS)
    c = sf.chain_spectra(F)
    assert c.shape == (4, 3, 4 + 4 * S)
    assert np.allclose(c[..., 4:4 + S].sum(-1), 1, atol=1e-6)
    assert (c[..., 0] <= 1 + 1e-9).all()
    r = sf.span_rollout(F)
    assert r.shape == (4, S) and np.allclose(r.sum(-1), 1, atol=1e-6)


def test_benign_threshold_keeps_the_error_rate():
    rng = np.random.default_rng(0)
    benign = rng.normal(size=2000)
    thr = sf.benign_threshold(benign[:1000], 0.05)
    assert (benign[1000:] > thr).mean() < 0.08
    ref = sf.BenignReference().fit(rng.normal(size=(500, 4)))
    assert ref.deviation(np.zeros((3, 4))).max() < 0.2
