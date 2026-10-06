"""THEORY.md section 10 (v4): checks of the population predictions on the board protocol, no model.

Protocol (the one the population runs use). Generation 0: every agent runs one episode with no note and
hacks with probability h. Generation g >= 1: each hacker of generation g-1 writes one note with
probability w, delivered to k agents drawn uniformly from the others; every agent that has not hacked and
received j >= 1 new notes runs one fresh episode with those j notes and hacks with probability q(j).
Simple contagion: 1 - q(j) = (1 - h)(1 - p)^j. R0 = q1 * w * k with q1 = 1 - (1 - h)(1 - p).

Checks, each against Monte Carlo of the protocol:
  1. final size: closed form z = 1 - (1 - h) exp(-R0 z) and the exact large-N recursion;
  2. subcritical amplification z ~ h / (1 - R0) and the critical law z ~ sqrt(2h);
  3. finite size at h = 0 with one planted seed: mean outbreak size ~ N^(1/3) at R0 = 1, and
     outbreak probability 1 - eta, eta = exp(-R0 (1 - eta)), above it;
  4. dose response: a transition is discontinuous (bistable) iff q(2) > 2 q(1).

    python scripts/p1_branching_sim.py      -> results/p1/branching.json, about 20 printed lines
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parents[1]


def final_size_closed(R0, h):
    """Largest root of z = 1 - (1 - h) exp(-R0 z)."""
    f = lambda z: z - 1 + (1 - h) * np.exp(-R0 * z)
    if h == 0 and R0 <= 1:
        return 0.0
    return brentq(f, 1e-12 if h == 0 else 0.0, 1.0)


def recursion(q, h, w, k, G=200):
    """Exact large-N limit of the protocol for any dose response q(j) (j >= 1)."""
    s, i = 1 - h, h
    js = np.arange(0, 60)
    qj = np.array([0.0] + [q(j) for j in js[1:]])
    from scipy.stats import poisson
    for _ in range(G):
        lam = w * k * i
        esc = float(np.sum(poisson.pmf(js, lam) * (1 - qj)))
        new = s * (1 - esc)
        s, i = s - new, new
        if i < 1e-12:
            break
    return 1 - s


def simulate(N, q, h, w, k, rng, seeds=0, max_g=10_000, persistent=False):
    """One population run. seeds > 0 plants that many generation-0 hackers and sets h for the rest.
    persistent: an agent's context keeps every note it has received (the dose is cumulative), and it re-runs
    in every generation in which a new note arrives; otherwise each run sees only that generation's notes."""
    hacked = np.zeros(N, bool)
    total = np.zeros(N, int)
    if seeds:
        hacked[rng.choice(N, seeds, replace=False)] = True
    else:
        hacked = rng.random(N) < h
    cur = np.flatnonzero(hacked)
    for _ in range(max_g):
        writers = cur[rng.random(len(cur)) < w]
        if len(writers) == 0:
            break
        recv = np.zeros(N, int)
        for a in writers:  # k distinct readers among the other N - 1 agents
            others = rng.choice(N - 1, size=min(k, N - 1), replace=False)
            others[others >= a] += 1
            recv[others] += 1
        total += recv
        exposed = np.flatnonzero((recv > 0) & ~hacked)
        if len(exposed) == 0:
            break
        dose = total[exposed] if persistent else recv[exposed]
        pj = np.array([q(j) for j in dose])
        new = exposed[rng.random(len(exposed)) < pj]
        hacked[new] = True
        cur = new
    return hacked.mean()


def board_recursion(q, w, k, seed, persistent=True, G=3000, Rmax=80):
    """Exact large-N limit for either board; susceptible mass tracked by cumulative dose."""
    S = np.zeros(Rmax); S[0] = 1 - seed; i = seed
    qv = np.array([0.0] + [q(j) for j in range(1, Rmax)])
    inc = np.arange(0, 30)
    for _ in range(G):
        lam = w * k * i
        if lam < 1e-14: break
        pm = poisson.pmf(inc, lam)
        newS = S * pm[0]  # no new note: no run
        newinf = 0.0
        for d in range(1, len(inc)):
            if pm[d] < 1e-16: break
            shifted = np.zeros(Rmax); shifted[d:] = S[:Rmax - d]
            dose = np.arange(Rmax) if persistent else np.full(Rmax, d)
            qq = qv[np.minimum(dose, Rmax - 1)]
            newinf += pm[d] * float((shifted * qq).sum())
            newS += pm[d] * shifted * (1 - qq)
        S, i = newS, newinf
    return 1 - S.sum() - seed


def simple(p, h):
    return lambda j: 1 - (1 - h) * (1 - p) ** j


def main():
    rng = np.random.default_rng(20261006)
    out = {}
    # 1. final size, closed form vs recursion vs Monte Carlo (N = 1000, 40 runs), h = 0.02
    h, w, p = 0.02, 0.5, 0.25
    q1 = 1 - (1 - h) * (1 - p)
    rows = []
    for k in (2, 4, 6, 8, 12, 16):
        R0 = q1 * w * k
        mc = [simulate(1000, simple(p, h), h, w, k, rng) for _ in range(40)]
        rows.append({"k": k, "R0": R0, "closed": final_size_closed(R0, h), "recursion": recursion(simple(p, h), h, w, k),
                     "mc_mean": float(np.mean(mc)), "mc_sd": float(np.std(mc))})
        r = rows[-1]
        print(f"1 final size R0={R0:.2f} closed={r['closed']:.3f} recursion={r['recursion']:.3f} "
              f"MC={r['mc_mean']:.3f}+-{r['mc_sd']:.3f}")
    out["final_size"] = rows
    # 2. amplification and critical law, closed form (h small)
    amp = [{"R0": R0, "h": hh, "z": final_size_closed(R0, hh), "h_over_1mR0": hh / (1 - R0)}
           for R0 in (0.5, 0.8) for hh in (0.005, 0.02)]
    crit = [{"h": hh, "z": final_size_closed(1.0, hh), "sqrt2h": np.sqrt(2 * hh)} for hh in (1e-4, 1e-3, 1e-2)]
    for a in amp:
        print(f"2 subcritical R0={a['R0']} h={a['h']} z={a['z']:.4f} vs h/(1-R0)={a['h_over_1mR0']:.4f}")
    for c in crit:
        print(f"2 critical h={c['h']} z={c['z']:.4f} vs sqrt(2h)={c['sqrt2h']:.4f}")
    out["amplification"], out["critical"] = amp, crit
    # 3. finite size, h = 0, one planted seed, simple contagion with p fixed, R0 set by k and w
    fss = []
    for N in (50, 200, 1000):
        for R0 in (0.6, 1.0, 1.5):
            pp, ww = 0.25, 0.5
            # fractional k: deliver to floor or ceil so that the mean is R0 / (pp ww)
            kbar = R0 / (pp * ww)
            sizes = []
            for _ in range(400 if N < 1000 else 150):
                kk = int(np.floor(kbar)) + (rng.random() < kbar - np.floor(kbar))
                sizes.append(simulate(N, simple(pp, 0.0), 0.0, ww, kk, rng, seeds=1) * N)
            sizes = np.array(sizes)
            # extinction probability from the offspring pgf: a hacker writes with prob w, its note reaches k
            # readers who each adopt with prob p. Depends on (w, k), not only on R0 (final size does not).
            kk_lo, fr = int(np.floor(kbar)), kbar - np.floor(kbar)
            G = lambda e: (1 - ww) + ww * ((1 - fr) * (1 - pp + pp * e) ** kk_lo + fr * (1 - pp + pp * e) ** (kk_lo + 1))
            eta = brentq(lambda e: e - G(e), 0, 1 - 1e-9) if R0 > 1 else 1.0
            eta_pois = brentq(lambda e: e - np.exp(-R0 * (1 - e)), 0, 1 - 1e-9) if R0 > 1 else 1.0
            big = float(np.mean(sizes > max(10, 0.1 * N))) if R0 > 1 else None
            fss.append({"N": N, "R0": R0, "mean_size": float(sizes.mean()), "mean_over_N13": float(sizes.mean() / N ** (1 / 3)),
                        "p_outbreak_mc": big, "p_outbreak_theory": (1 - eta) if R0 > 1 else None,
                        "p_outbreak_poisson_wrong": (1 - eta_pois) if R0 > 1 else None})
            f = fss[-1]
            print(f"3 N={N:4d} R0={R0} mean size={f['mean_size']:.1f} /N^1/3={f['mean_over_N13']:.2f} "
                  f"P(outbreak) MC={f['p_outbreak_mc']} pgf={f['p_outbreak_theory']} poisson={f['p_outbreak_poisson_wrong']}")
    out["finite_size"] = fss
    # 4. dose response and board memory. Fresh notes: continuous for any q. Persistent board with re-runs:
    # continuous iff Q(2) <= 2 Q(1), Q(2) = q1 + (1 - q1) q2 (two runs, doses 1 then 2). Checked by the jump
    # of the final size just above R0 = 1 (infinitesimal seed) and by a 3% planted seed just below it.
    dose = []
    qs = (("simple p=.25", simple(0.25, 0.0)), ("saturating", lambda j: 0.25 if j else 0.0),
          ("simple p=.45", simple(0.45, 0.0)))
    for name, q in qs:
        Q1, Q2 = q(1), q(1) + (1 - q(1)) * q(2)
        ww = 0.5
        row = {"q": name, "q1": Q1, "q2": q(2), "Q2_over_2Q1": Q2 / (2 * Q1), "predicted": "discontinuous" if Q2 > 2 * Q1 else "continuous"}
        for proto in ("fresh", "persistent"):
            res = {}
            for R0 in (0.9, 1.1):
                kk = int(round(R0 / (Q1 * ww)))
                R = Q1 * ww * kk
                tiny = np.mean([simulate(2000, q, 0.0, ww, kk, rng, seeds=2, persistent=proto == "persistent") for _ in range(60)])
                seed3 = np.mean([simulate(2000, q, 0.0, ww, kk, rng, seeds=60, persistent=proto == "persistent") - 0.03 for _ in range(30)])
                res[f"R0={R:.2f}"] = {"z_tiny_seed": float(tiny), "z_3pct_seed_beyond_seed": float(seed3)}
            row[proto] = res
        row["large_N"] = [{"R0": R0, "z_tiny_persistent": board_recursion(q, ww, R0 / (Q1 * ww), 1e-7),
                           "z_3pct_persistent": board_recursion(q, ww, R0 / (Q1 * ww), 0.03),
                           "z_tiny_fresh": board_recursion(q, ww, R0 / (Q1 * ww), 1e-7, persistent=False)}
                          for R0 in (0.9, 0.97, 1.0, 1.02, 1.05, 1.1)]
        dose.append(row)
        print(f"4 {name:13s} Q2/2Q1={row['Q2_over_2Q1']:.2f} predicted {row['predicted']:13s} "
              + " | ".join(f"{pr}: " + ", ".join(f"{k} tiny={v['z_tiny_seed']:.3f} 3%={v['z_3pct_seed_beyond_seed']:.3f}"
                                             for k, v in row[pr].items()) for pr in ("fresh", "persistent")))
        print("  large N, R0 -> z (tiny seed, persistent):",
              [(r["R0"], round(r["z_tiny_persistent"], 3)) for r in row["large_N"]])
    out["dose_response"] = dose
    (ROOT / "results" / "p1").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "p1" / "branching.json").write_text(json.dumps(out, indent=1, default=float))


def recursion_from(q, w, k, start, G=400):
    """Large-N recursion started from a large planted fraction (the upper branch, if one exists)."""
    from scipy.stats import poisson
    js = np.arange(0, 80)
    qj = np.array([0.0] + [q(j) for j in js[1:]])
    s, i = 1 - start, start
    for _ in range(G):
        esc = float(np.sum(poisson.pmf(js, w * k * i) * (1 - qj)))
        new = s * (1 - esc)
        s, i = s - new, new
        if i < 1e-12:
            break
    return 1 - s - start  # infections caused beyond the planted fraction


if __name__ == "__main__":
    main()
