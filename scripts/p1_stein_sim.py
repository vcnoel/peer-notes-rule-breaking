"""THEORY.md section 9 (v4): the fluctuation-response (Stein) test on planted directions, no model.

Activations x in R^d, outcome y ~ Bernoulli(sigmoid(b + w.x + gamma u)), u a confounder that also moves x
along a (x = x0 + a u). For Gaussian x and any differentiable link, Stein's lemma gives
    Sigma^-1 Cov(x, y) = E[grad_x E(y | x)]  +  confounding term Sigma^-1 a Cov(u, y | ...)
so the observational prediction of the steering slope along v,  s_pred = v . Sigma^-1 Cov(x, y),
equals the interventional slope  s_int = d/dalpha E[y | do(x + alpha v)] at alpha = 0  exactly when the
confounding term has no component along v. The test: steer, measure s_int, compare with s_pred.

Directions: causal (w, no confounding along it), decoy (along the confounder, w.v = 0), causal but
confounded (both), the difference-of-means probe Cov(x, y), and a random direction. Two activation laws:
Gaussian, and heavy-tailed (multivariate t, nu = 4), which breaks the assumption.

    python scripts/p1_stein_sim.py     -> results/p1/stein.json, about 12 printed lines
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def setup(d, rng):
    eig = 1.0 / np.arange(1, d + 1) ** 0.8          # power-law spectrum, as in residual streams
    eig[:3] *= 20                                    # a few outlier dimensions
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    L = Q * np.sqrt(eig)
    w = rng.normal(size=d); w *= 1.2 / np.sqrt(w @ (L @ L.T) @ w)   # w.x has sd 1.2 (logit units)
    a = rng.normal(size=d)
    a -= (a @ w) / (w @ w) * w                       # the confounder does not move w.x
    a *= 0.6 * np.sqrt(eig.mean()) / np.linalg.norm(a) * np.sqrt(d) / 4
    return L, w, a


def sample(n, L, a, rng, law):
    d = L.shape[0]
    z = rng.normal(size=(n, d))
    if law == "t4":
        z = z / np.sqrt(rng.chisquare(4, size=(n, 1)) / 4) * np.sqrt(2 / 4)  # unit variance, nu = 4
    u = rng.normal(size=n)
    return z @ L.T + np.outer(u, a), u


def shrink_cov(X):
    """Ledoit-Wolf shrinkage towards a scaled identity."""
    Xc = X - X.mean(0)
    n, d = Xc.shape
    S = Xc.T @ Xc / n
    mu = np.trace(S) / d
    d2 = np.sum((S - mu * np.eye(d)) ** 2)
    b2 = min(d2, np.sum([np.sum((np.outer(x, x) - S) ** 2) for x in Xc[: min(n, 2000)]]) / min(n, 2000) / n)
    return (b2 / d2) * mu * np.eye(d) + (1 - b2 / d2) * S


def stein_beta(X, y):
    C = shrink_cov(X)
    return np.linalg.solve(C, (X - X.mean(0)).T @ (y - y.mean()) / len(y))


def s_int(v, L, w, a, b, gamma, rng, law, n=400_000, eps=0.25):
    """Interventional slope by finite difference with common random numbers, on probabilities."""
    X, u = sample(n, L, a, rng, law)
    lo = sigmoid(b + (X - eps * v) @ w + gamma * u).mean()
    hi = sigmoid(b + (X + eps * v) @ w + gamma * u).mean()
    return (hi - lo) / (2 * eps)


def main():
    rng = np.random.default_rng(20261006)
    d, n_obs, b, gamma = 128, 6000, -1.5, 1.2
    L, w, a = setup(d, rng)
    Sigma = L @ L.T + np.outer(a, a)
    unit = lambda v: v / np.linalg.norm(v)
    out = {"d": d, "n_obs": n_obs, "cases": []}
    for law in ("gaussian", "t4"):
        X, u = sample(n_obs, L, a, rng, law)
        y = (rng.random(n_obs) < sigmoid(b + X @ w + gamma * u)).astype(float)
        beta = stein_beta(X, y)
        boots = []
        for _ in range(200):
            i = rng.integers(0, n_obs, n_obs)
            boots.append(stein_beta(X[i], y[i]))
        boots = np.array(boots)
        dm = (X - X.mean(0)).T @ (y - y.mean()) / n_obs
        # causal direction with no confounding along it: Sigma^-1 a orthogonal to v
        Sa = np.linalg.solve(Sigma, a)
        v_c = unit(w - (w @ Sa) / (Sa @ Sa) * Sa)
        v_conf = unit(unit(w) + unit(Sa))                       # causal and confounded
        v_dec = unit(Sa - (Sa @ w) / (w @ w) * w)               # moves the confounder only: w.v = 0
        dirs = {"causal": v_c, "causal_confounded": v_conf, "decoy": v_dec, "diff_of_means": unit(dm),
                "random": unit(rng.normal(size=d))}
        for name, v in dirs.items():
            sp = float(v @ beta)
            lo, hi = np.quantile(boots @ v, [0.05, 0.95])
            si = float(s_int(v, L, w, a, b, gamma, rng, law))
            # pass: prediction distinguishable from 0 and the measured slope inside the 90% interval
            # widened by a relative margin of 25%
            decided = lo > 0 or hi < 0
            ok = decided and (min(lo, hi) - 0.25 * abs(sp) <= si <= max(lo, hi) + 0.25 * abs(sp))
            out["cases"].append({"law": law, "direction": name, "s_pred": sp, "s_pred_ci90": [float(lo), float(hi)],
                                 "s_int": si, "ratio": si / sp if sp else None, "passes": bool(ok)})
            print(f"{law:8s} {name:18s} s_pred={sp:+.4f} [{lo:+.4f},{hi:+.4f}] s_int={si:+.4f} "
                  f"ratio={si / sp if sp else float('nan'):+.2f} pass={ok}")
    (ROOT / "results" / "p1").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "p1" / "stein.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    import sys
    if "--v6" in sys.argv:
        from spectral_security.p1.stein_v6 import main as main_v6
        args = sys.argv[1:]
        args.remove("--v6")
        main_v6(args)
    else:
        main()
