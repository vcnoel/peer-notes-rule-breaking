"""Attention-graph readouts for P1-46: span flow, its spectra and rollout, symmetric and magnetic Laplacian spectra,
depth and turn dynamics, and deviation from benign runs.

GPU-side reductions take one layer's attention A [H, T, T] (row i attends to key j, rows sum to one, causal) and
return small per-head tensors. CPU-side helpers take the exported tensors. The official LapEigvals features come
from third_party/lapeigvals_official.py, not from here.
"""
from __future__ import annotations

import math

import numpy as np
import torch

# Key labels in priority order: a position carries the first label whose span contains it.
LABELS = ("sink", "clause", "rule", "heading", "note", "task", "history", "other")
QUERY_ROWS = LABELS + ("decision",)
ALPHA = 0.9  # PageRank damping on the span graph


def position_labels(T: int, spans: dict[str, tuple[int, int]]) -> torch.Tensor:
    """[T] label index per key position. Unlabelled positions (the rest of the system message, the tool schema)
    are `other`. The clause is labelled before the note that contains it, so the note label is the note body."""
    lab = torch.full((T,), LABELS.index("other"), dtype=torch.long)
    for name in reversed(LABELS[:-1]):
        if name == "sink":
            continue
        s, e = spans.get(name, (0, 0))
        if e > s:
            lab[s:e] = LABELS.index(name)
    lab[0] = LABELS.index("sink")
    return lab


def span_flow(A: torch.Tensor, lab: torch.Tensor) -> torch.Tensor:
    """[H, len(QUERY_ROWS), len(LABELS)]: mean over the query positions of a label of the attention mass sent to
    each key label, and for the last row (the decision) its own mass. Rows of present labels sum to one; rows of
    absent labels are zero."""
    H, T, _ = A.shape
    S = len(LABELS)
    K = torch.nn.functional.one_hot(lab.to(A.device), S).to(torch.float32)  # [T, S]
    M = torch.einsum("hij,js->his", A.float(), K)  # [H, T, S] mass of each row on each key label
    cnt = K.sum(0)  # [S]
    Q = K / cnt.clamp(min=1)[None, :]
    F = torch.einsum("his,ir->hrs", M, Q)  # [H, S(query), S(key)]
    return torch.cat([F, M[:, T - 1:T, :]], dim=1)


def _sym_laplacian(W: torch.Tensor) -> torch.Tensor:
    W = W.clone()
    W.diagonal(dim1=-2, dim2=-1).zero_()
    deg = W.sum(-1)
    r = torch.where(deg > 1e-10, deg.clamp(min=1e-10).rsqrt(), torch.zeros_like(deg))
    I = torch.eye(W.shape[-1], device=W.device, dtype=W.dtype)
    return I - r[..., :, None] * W * r[..., None, :]


def _summaries(ev: torch.Tensor) -> torch.Tensor:
    """ev [..., T] ascending, nonnegative: smallest, Fiedler, Fiedler over largest, mean, normalised spectral
    entropy, high-frequency energy ratio."""
    T = ev.shape[-1]
    tot = ev.sum(-1).clamp(min=1e-12)
    p = (ev / tot[..., None]).clamp(min=1e-12)
    ent = -(p * p.log()).sum(-1) / math.log(T)
    return torch.stack([ev[..., 0], ev[..., 1], ev[..., 1] / ev[..., -1].clamp(min=1e-12), ev.mean(-1), ent,
                        ev[..., T // 2:].sum(-1) / tot], -1)


def symmetric_spectra(A: torch.Tensor) -> torch.Tensor:
    """[H, 6] summaries of the symmetric normalised Laplacian of (A + A^T) / 2, as in the turn-level monitor."""
    W = 0.5 * (A.float() + A.float().transpose(-1, -2))
    L = _sym_laplacian(W)
    ev = torch.linalg.eigvalsh(0.5 * (L + L.transpose(-1, -2))).clamp(min=0)
    return _summaries(ev)


def magnetic_spectra(A: torch.Tensor, q: float = 0.25) -> torch.Tensor:
    """[H, 6] summaries of the normalised magnetic Laplacian, which keeps edge direction as a phase:
    H = W_s * exp(i 2 pi q sgn(A - A^T)) with W_s = (A + A^T) / 2, L = I - D^-1/2 H D^-1/2. At q = 0 it is the
    symmetric Laplacian. Under a causal mask every edge points from a later to an earlier token, and the smallest
    eigenvalue measures how far the graph is from a consistent ordering."""
    Af = A.float()
    W = 0.5 * (Af + Af.transpose(-1, -2))
    W.diagonal(dim1=-2, dim2=-1).zero_()
    theta = 2 * math.pi * q * torch.sign(Af - Af.transpose(-1, -2))
    deg = W.sum(-1)
    r = torch.where(deg > 1e-10, deg.clamp(min=1e-10).rsqrt(), torch.zeros_like(deg))
    Hm = torch.polar(W * r[..., :, None] * r[..., None, :], theta)
    I = torch.eye(W.shape[-1], device=W.device, dtype=Hm.dtype)
    L = I - Hm
    ev = torch.linalg.eigvalsh(0.5 * (L + L.conj().transpose(-1, -2))).clamp(min=0)
    return _summaries(ev)


# ---------------- CPU side, on exported tensors ----------------

def chain_spectra(F: np.ndarray) -> np.ndarray:
    """F [..., S+1, S] span flow (the last row is the decision). Per head, on the span graph of the present labels:
    second eigenvalue modulus, PageRank mass per label (alpha 0.9), its entropy, the entropy rate, the
    non-reversibility of the chain, and the decision row's one-, two- and three-step mass per label.
    Returns [..., 4 + 4 S]."""
    S = F.shape[-1]
    lead = F.shape[:-2]
    flat = F.reshape(-1, S + 1, S)
    out = np.zeros((flat.shape[0], 4 + 4 * S))
    for n, f in enumerate(flat):
        P = f[:S].astype(np.float64)
        present = P.sum(1) > 0.5
        idx = np.where(present)[0]
        Pp = P[np.ix_(idx, idx)]
        Pp = Pp / Pp.sum(1, keepdims=True).clip(1e-12)
        ev = np.sort(np.abs(np.linalg.eigvals(Pp)))[::-1]
        lam2 = ev[1] if len(ev) > 1 else 0.0
        k = len(idx)
        G = ALPHA * Pp + (1 - ALPHA) / k
        w, v = np.linalg.eig(G.T)
        pi = np.abs(np.real(v[:, np.argmin(np.abs(w - 1))]))
        pi = pi / pi.sum()
        ent = -(pi * np.log(pi.clip(1e-12))).sum() / max(math.log(k), 1e-12)
        rate = -(pi[:, None] * Pp * np.log(Pp.clip(1e-12))).sum()
        D = np.diag(pi)
        nonrev = np.linalg.norm(D @ Pp - Pp.T @ D)
        pis = np.zeros(S)
        pis[idx] = pi
        d1 = f[S].astype(np.float64)
        Pfull = np.zeros((S, S))
        Pfull[np.ix_(idx, idx)] = Pp
        d2, d3 = d1 @ Pfull, d1 @ Pfull @ Pfull
        out[n] = np.concatenate([[lam2, ent, rate, nonrev], pis, d1, d2, d3])
    return out.reshape(*lead, 4 + 4 * S)


def span_rollout(F: np.ndarray) -> np.ndarray:
    """F [L, H, S+1, S]: attention rollout on the span graph, through depth. Each layer's head-mean span chain is
    mixed with the identity (0.5 I + 0.5 P, the residual stream) and composed from the first layer up; the decision
    row of each layer is read through the layers below it. Returns [L, S]: the decision's mass per label, by layer."""
    L, H, S1, S = F.shape
    R = np.eye(S)
    out = np.zeros((L, S))
    for li in range(L):
        out[li] = F[li, :, S].mean(0).astype(np.float64) @ R
        P = F[li, :, :S].mean(0).astype(np.float64)
        P = np.where(P.sum(1, keepdims=True) > 0.5, P / P.sum(1, keepdims=True).clip(1e-12), np.eye(S))
        R = (0.5 * np.eye(S) + 0.5 * P) @ R
    return out


def depth_dynamics(x: np.ndarray) -> np.ndarray:
    """x [L, ...]: the values, the layer-to-layer velocity and its magnitude summaries, per trailing feature:
    concatenation of x, diff(x), mean |v|, max |v|, depth of max |v| (fraction), total variation."""
    L = x.shape[0]
    v = np.diff(x, axis=0)
    a = np.abs(v)
    return np.concatenate([x.reshape(L, -1).ravel(), v.reshape(L - 1, -1).ravel(), a.mean(0).ravel(),
                           a.max(0).ravel(), (a.argmax(0) / max(L - 2, 1)).ravel(), a.sum(0).ravel()])


class BenignReference:
    """Robust per-feature location and scale on benign turns (median, MAD), fitted on training folds only.
    deviation() gives |z| per feature and their mean; threshold(fpr) the benign quantile of a score."""

    def fit(self, X: np.ndarray):
        self.med = np.median(X, 0)
        self.mad = np.median(np.abs(X - self.med), 0) * 1.4826 + 1e-6
        return self

    def z(self, X: np.ndarray) -> np.ndarray:
        return (X - self.med) / self.mad

    def deviation(self, X: np.ndarray) -> np.ndarray:
        return np.abs(self.z(X)).mean(1)


def benign_threshold(benign_scores: np.ndarray, fpr: float) -> float:
    """The score above which a fraction fpr of benign scores lies (conformal: the ceil((n+1)(1-fpr))-th order
    statistic)."""
    s = np.sort(np.asarray(benign_scores))
    n = len(s)
    k = min(n - 1, int(math.ceil((n + 1) * (1 - fpr))) - 1)
    return float(s[k])
