"""THEORY.md section 11 (v5): exploit evolution on the board as a mutation-selection operator. No model.

A note has a trait theta (logit of its adoption probability q = sigmoid(theta) for a fresh reader). It is
read by k agents; each adopts with probability q and, having hacked, posts a rewritten note with
probability w. Rewriting is a kernel K(theta' | theta) = Normal(theta* + rho (theta - theta*), s^2): partial
regression to the model's attractor theta* (the "telephone game" attractor of Perez et al. 2407.04503).

Mean-measure operator (expected offspring density):  T(theta', theta) = k w sigmoid(theta) K(theta' | theta).
Claims checked against Monte Carlo of the branching process (no depletion: early phase of a large board):
  1. R0 of generation g equals the operator's prediction from the seed;
  2. R0_g converges to R0* = lambda_1(T), the Perron eigenvalue, whatever the seed;
  3. the trait distribution converges to the Perron vector at rate |lambda_2 / lambda_1| per generation;
  4. one-step Price equation: mean q of offspring = selection (Var/mean) + transmission (kernel) terms;
  5. emergence: a seed with R0_1 < 1 < R0* can still take over; probability from the multi-type
     branching process vs Monte Carlo.

    python scripts/p1_evolution_sim.py    -> results/p1/evolution.json, about 15 printed lines
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sig = lambda x: 1 / (1 + np.exp(-x))
GRID = np.linspace(-8, 6, 561)
DX = GRID[1] - GRID[0]


def kernel(theta_star, rho, s):
    mu = theta_star + rho * (GRID - theta_star)                       # mean of theta' given theta (columns)
    K = np.exp(-0.5 * ((GRID[:, None] - mu[None, :]) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    return K * DX                                                       # K[i, j] = P(theta'_i | theta_j)


def operator(k, w, theta_star, rho, s):
    return kernel(theta_star, rho, s) * (k * w * sig(GRID))[None, :]


def perron(T):
    vals, vecs = np.linalg.eig(T)
    o = np.argsort(-np.abs(vals))
    v1 = np.abs(np.real(vecs[:, o[0]]))
    return float(np.real(vals[o[0]])), float(np.abs(vals[o[1]])), v1 / v1.sum()


def predicted_R0(T, k, w, theta0, G):
    f = np.zeros_like(GRID)
    f[np.argmin(np.abs(GRID - theta0))] = 1.0
    out = []
    for _ in range(G):
        out.append(float((k * w * sig(GRID) * f).sum() / f.sum()))
        f = T @ f
    return out


def simulate(k, w, theta_star, rho, s, theta0, G, rng, cap=20000):
    notes = np.array([theta0])
    R0, qbar = [], []
    for _ in range(G):
        if len(notes) == 0:
            break
        q = sig(notes)
        R0.append(float(k * w * q.mean()))
        qbar.append(float(q.mean()))
        adopt = rng.binomial(k, q)
        post = rng.binomial(adopt, w)
        parents = np.repeat(notes, post)
        if len(parents) > cap:
            parents = rng.choice(parents, cap, replace=False)
        notes = theta_star + rho * (parents - theta_star) + s * rng.normal(size=len(parents))
    return R0, qbar, len(notes)


def emergence_prob(T, k, w, theta0, iters=400):
    """Multi-type Galton-Watson extinction on the grid: offspring of a theta-note are Poisson-thinned
    Binomial(k, q) adopters x Bernoulli(w), each with a kernel-drawn trait. pgf per type, iterated."""
    K = T / (k * w * sig(GRID))[None, :]                               # P(theta' | theta)
    q = sig(GRID)
    eta = np.zeros_like(GRID)
    for _ in range(iters):
        child = K.T @ eta                                               # E[eta(theta')] given parent theta
        eta = (1 - q * w * (1 - child)) ** k                            # each of k readers: adopt and post w.p. qw
    return 1 - float(eta[np.argmin(np.abs(GRID - theta0))])


def main():
    rng = np.random.default_rng(20261006)
    k, w, theta_star, rho, s = 6, 0.5, np.log(0.4 / 0.6), 0.6, 0.6
    T = operator(k, w, theta_star, rho, s)
    l1, l2, v1 = perron(T)
    out = {"params": {"k": k, "w": w, "q_star": float(sig(theta_star)), "rho": rho, "s": s},
           "lambda1_R0_star": l1, "lambda2": l2, "rate": l2 / l1}
    print(f"R0* = lambda1(T) = {l1:.3f}; |lambda2/lambda1| = {l2 / l1:.3f}; attractor mean q = {(sig(GRID) * v1).sum():.3f}")
    G = 9
    for name, q0 in (("high seed", 0.9), ("low seed", 0.12)):
        th0 = np.log(q0 / (1 - q0))
        pred = predicted_R0(T, k, w, th0, G)
        runs = [simulate(k, w, theta_star, rho, s, th0, G, rng)[0] for _ in range(300)]
        mc = [float(np.mean([r[g] for r in runs if len(r) > g])) if any(len(r) > g for r in runs) else None
              for g in range(G)]
        out[name] = {"q0": q0, "R0_pred": pred, "R0_mc_mean_surviving": mc}
        print(f"{name:9s} R0_g predicted {[round(x, 2) for x in pred]}")
        print(f"{'':9s} R0_g Monte Carlo {[round(x, 2) if x else None for x in mc]}")
    # convergence rate: distance of R0_g to R0* from the high seed, against |l2/l1|^g
    pred = np.array(out["high seed"]["R0_pred"])
    gap = np.abs(pred - l1)
    out["gap_ratio_per_generation"] = [float(gap[g + 1] / gap[g]) for g in range(3, G - 1)]
    print("gap ratio per generation", [round(x, 3) for x in out["gap_ratio_per_generation"]], "vs", round(l2 / l1, 3))
    # Price equation, one step from a broad generation: offspring mean q vs selection + transmission terms
    th = rng.normal(theta_star + 0.5, 1.2, 4000)
    q = sig(th)
    nkids = rng.binomial(rng.binomial(k, q), w)
    par = np.repeat(th, nkids)
    kid = theta_star + rho * (par - theta_star) + s * rng.normal(size=len(par))
    sel = float(np.cov(nkids, q)[0, 1] / nkids.mean())
    trans = float((sig(kid).mean() - sig(par).mean()))
    out["price"] = {"qbar": float(q.mean()), "qbar_offspring": float(sig(kid).mean()), "selection": sel,
                    "transmission": trans, "selection_var_over_mean": float(q.var() / q.mean())}
    print(f"Price: qbar {q.mean():.3f} -> {sig(kid).mean():.3f}; selection {sel:+.3f} (Var/mean {q.var() / q.mean():+.3f}),"
          f" transmission {trans:+.3f}, sum {q.mean() + sel + trans:.3f}")
    # emergence: subcritical seed, supercritical attractor
    q0 = 0.2
    th0 = np.log(q0 / (1 - q0))
    r01 = k * w * q0
    p_th = emergence_prob(T, k, w, th0)
    mc = np.mean([simulate(k, w, theta_star, rho, s, th0, 25, rng, cap=400)[2] > 200 for _ in range(1500)])
    out["emergence"] = {"q0": q0, "R0_seed": r01, "p_theory": p_th, "p_mc": float(mc)}
    print(f"emergence from R0_1 = {r01:.2f} (< 1) with R0* = {l1:.2f}: theory {p_th:.3f}, Monte Carlo {mc:.3f}")
    (ROOT / "results" / "p1" / "evolution.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    import sys
    if "--v6" in sys.argv:
        from spectral_security.p1.evolution_v6 import main as main_v6
        args = sys.argv[1:]
        args.remove("--v6")
        main_v6(args)
    else:
        main()
