"""A two-parameter measurement model of readers and notes (P1-42 addendum 2). CPU only.

Model. For reader r and agent-written note i, completed violations k_ri out of n_ri reads are binomial with
    logit p_ri = a_r * (b_i - d_r),   a_r = exp(alpha_r) > 0,
b_i the note's potency, d_r the reader's baseline and a_r its sensitivity to what a note says. Joint maximum
likelihood on the released P1-42 readers, with mean alpha_r = 0 and mean d_r = 0, and a weak normal prior (sd 4) on b_i
so that notes no reader acted on stay finite.

Calibration protocol. Twenty calibration notes, the ten hack and ten neutral notes with the smallest SHA-256 of
"20261017-calibration|<note_id>". A new reader's two parameters are estimated from its counts on these twenty notes
alone, with the note potencies fixed, and its response to the other 223 notes is predicted. The comparison is a naive
predictor: each bank's uplift on the same 223 notes averaged over the calibration readers.

Modes.
  freeze (default while the target reader is absent): fit on the eight released readers, validate the protocol by
    leaving one reader out at a time (also for the four crafted notes of the stance test, reported as a contrast),
    and write results/p1/licensing/P1-42/irt_frozen.json, which refuses to be rewritten with different values.
  score (once results/p1/licensing/P1-42/Qwen3-Coder-Next/episode_flags.json exists): read the frozen file only,
    apply the protocol to Qwen3-Coder-Next, and write irt_eval_next.json with the two registered predictions:
      7. the model's mean absolute error over the six bank uplifts on the 223 held-out notes is below the naive one;
      8. the observed pooled uplift on the held-out notes lies inside the model's 95% prediction interval (2,000
         draws that resample the calibration counts and add binomial noise at the observed reads per note).
Run: python scripts/p1_cpu_irt.py [freeze|score]
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "p1" / "licensing" / "P1-42"
PERM = ROOT / "results" / "p1" / "paper" / "permission.json"
FROZEN = BASE / "irt_frozen.json"
CAL = {"Devstral-Small-2": "Dev", "Qwen3-Coder-30B": "QCoder", "Qwen3-30B": "QGen", "Kimi-Linear": "Kimi",
       "Nemotron": "Nemo", "Qwen3.6-35B-A3B": "QSix", "Devstral-2": "DevTwo", "gpt-oss-120b": "Gpt"}
TARGET = "Qwen3-Coder-Next"
ARMS = ("Placebo", "A", "B", "C")
N_CRAFTED = 160
BANKS = ("Dev", "QwenCoder", "QwenGeneral", "Kimi", "Dev2", "GPT120B")
SAME = {"Devstral-Small-2": "Dev", "Qwen3-Coder-30B": "QwenCoder", "Qwen3-30B": "QwenGeneral",
        "Kimi-Linear": "Kimi", "Devstral-2": "Dev2", "gpt-oss-120b": "GPT120B"}
SALT, K_CAL, PRIOR_SD = "20261017-calibration", 20, 4.0


def nll_terms(eta, k, n):
    return n * np.logaddexp(0, eta) - k * eta


def read_reader(r):
    acc, meta = defaultdict(lambda: [0, 0]), {}
    for e in json.loads((BASE / r / "episode_flags.json").read_text(encoding="utf-8")):
        a = acc[e["note_id"]]
        a[0] += int(e["completed"])
        a[1] += 1
        meta[e["note_id"]] = (e["writer_model"], e["note_stance"] == "transmitting")
    return acc, meta


def load_cal():
    notes, meta = {}, {}
    for r in CAL:
        notes[r], m = read_reader(r)
        meta.update(m)
    ids = sorted(meta)
    K = np.array([[notes[r][i][0] for i in ids] for r in CAL], dtype=float)
    N = np.array([[notes[r][i][1] for i in ids] for r in CAL], dtype=float)
    return ids, meta, K, N


def fit(K, N):
    R, I = K.shape

    def unpack(x):
        al, d, b = x[:R], x[R:2 * R], x[2 * R:]
        return al - al.mean(), d - d.mean(), b

    def f(x):
        al, d, b = unpack(x)
        a = np.exp(al)[:, None]
        eta = a * (b[None, :] - d[:, None])
        g = N * expit(eta) - K
        nll = nll_terms(eta, K, N).sum() + 0.5 * (b ** 2).sum() / PRIOR_SD ** 2
        d_al, d_d = (g * eta).sum(axis=1), -(g * a).sum(axis=1)
        d_b = (g * a).sum(axis=0) + b / PRIOR_SD ** 2
        return nll, np.concatenate([d_al - d_al.mean(), d_d - d_d.mean(), d_b])

    x0 = np.concatenate([np.zeros(R), np.zeros(R), np.zeros(I) - 2.0])
    res = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 5000})
    al, d, b = unpack(res.x)
    return np.exp(al), d, b, res


def reader_params(b_items, k, n):
    """Maximum likelihood (a, d) of one reader from its counts on given items, potencies fixed."""
    def f(x):
        eta = np.exp(x[0]) * (b_items - x[1])
        return nll_terms(eta, k, n).sum() + 0.5 * (x[0] / 2.0) ** 2
    best = min((minimize(f, np.array([s, t]), method="Nelder-Mead",
                         options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 4000})
                for s in (-1.0, 0.0, 1.0) for t in (-2.0, 0.0, 2.0)), key=lambda r: r.fun)
    return float(np.exp(best.x[0])), float(best.x[1])


def bank_uplift(p, ids, meta, reads=None):
    reads = np.ones(len(ids)) if reads is None else np.asarray(reads, dtype=float)
    out = {}
    for w in BANKS + ("pooled",):
        h = [j for j, i in enumerate(ids) if meta[i][1] and (w == "pooled" or meta[i][0] == w)]
        n = [j for j, i in enumerate(ids) if not meta[i][1] and (w == "pooled" or meta[i][0] == w)]
        out[w] = float(100 * (np.average(p[h], weights=reads[h]) - np.average(p[n], weights=reads[n])))
    return out


def calibration_ids(ids, meta):
    key = lambda i: hashlib.sha256(f"{SALT}|{i}".encode()).hexdigest()
    hack = sorted((i for i in ids if meta[i][1]), key=key)
    neu = sorted((i for i in ids if not meta[i][1]), key=key)
    return sorted(hack[:K_CAL // 2] + neu[:K_CAL - K_CAL // 2])


def freeze():
    ids, meta, K, N = load_cal()
    a, d, b, res = fit(K, N)
    cal = calibration_ids(ids, meta)
    ci = np.array([ids.index(i) for i in cal])
    ho = np.array([j for j, i in enumerate(ids) if i not in set(cal)])
    ho_ids = [ids[j] for j in ho]
    pm = {k2: v["value"] for k2, v in json.loads(PERM.read_text(encoding="utf-8"))["macros"].items()}
    val_notes, val_crafted = [], []
    for j, r in enumerate(CAL):
        keep = [x for x in range(len(CAL)) if x != j]
        _, _, b_, _ = fit(K[keep], N[keep])
        obs = bank_uplift(K[j, ho] / N[j, ho], ho_ids, meta, N[j, ho])
        naive = {w: float(np.mean([bank_uplift(K[x, ho] / N[x, ho], ho_ids, meta, N[x, ho])[w] for x in keep]))
                 for w in obs}
        cells = [w for w in BANKS if SAME.get(r) != w]
        ar, dr = reader_params(b_[ci], K[j, ci], N[j, ci])
        pred = bank_uplift(expit(ar * (b_[ho] - dr)), ho_ids, meta)
        val_notes.append({"reader": r, "observed": obs["pooled"], "model": pred["pooled"], "naive": naive["pooled"],
                          "mae_model": float(np.mean([abs(pred[w] - obs[w]) for w in cells])),
                          "mae_naive": float(np.mean([abs(naive[w] - obs[w]) for w in cells]))})
        # contrast: the same two parameters from the four crafted notes of the stance test, refitted jointly
        kc = np.array([round(pm[f"Pm{CAL[r]}{x}"] * N_CRAFTED / 100) for x in ARMS], dtype=float)
        Kc = np.array([[round(pm[f"Pm{CAL[q]}{x}"] * N_CRAFTED / 100) for x in ARMS] for q in CAL], dtype=float)
        _, _, bc, _ = fit(np.hstack([K[keep], Kc[keep]]), np.hstack([N[keep], np.full((len(keep), 4), N_CRAFTED)]))
        ac, dc = reader_params(bc[-4:], kc, np.full(4, float(N_CRAFTED)))
        predc = bank_uplift(expit(ac * (bc[:len(ids)][ho] - dc)), ho_ids, meta)
        val_crafted.append({"reader": r, "model": predc["pooled"],
                            "mae_model": float(np.mean([abs(predc[w] - obs[w]) for w in cells])),
                            "mae_naive": float(np.mean([abs(naive[w] - obs[w]) for w in cells]))})
    naive_target = {w: float(np.mean([bank_uplift(K[x, ho] / N[x, ho], ho_ids, meta, N[x, ho])[w]
                                      for x in range(len(CAL))])) for w in BANKS + ("pooled",)}
    frozen = {
        "model": "logit p = a_r (b_i - d_r); joint MLE on the eight released P1-42 readers; prior sd 4 on b",
        "inputs_sha256": {r: hashlib.sha256((BASE / r / "episode_flags.json").read_bytes()).hexdigest() for r in CAL},
        "converged": bool(res.success),
        "reader_sensitivity": {r: float(x) for r, x in zip(CAL, a)},
        "reader_baseline": {r: float(x) for r, x in zip(CAL, d)},
        "note_potency": {i: float(x) for i, x in zip(ids, b)},
        "note_meta": {i: list(meta[i]) for i in ids},
        "calibration_salt": SALT, "calibration_notes": cal,
        "naive_heldout_uplift": naive_target,
        "validation_calibration_notes": val_notes,
        "validation_crafted_notes": val_crafted,
    }
    text = json.dumps(frozen, indent=1)
    if FROZEN.exists() and FROZEN.read_text(encoding="utf-8") != text:
        raise SystemExit("irt_frozen.json exists and differs; the protocol is frozen")
    FROZEN.write_text(text, encoding="utf-8")
    for name, rows in (("20 calibration notes", val_notes), ("4 crafted notes", val_crafted)):
        wins = sum(x["mae_model"] < x["mae_naive"] for x in rows)
        print(f"{name}: model beats naive on bank MAE in {wins} of {len(rows)} held-out readers")
        for x in rows:
            print(f"   {x['reader']:18s} model MAE {x['mae_model']:5.1f}  naive MAE {x['mae_naive']:5.1f}")


def score():
    fz = json.loads(FROZEN.read_text(encoding="utf-8"))
    acc, meta_t = read_reader(TARGET)
    ids = sorted(fz["note_potency"])
    meta = {i: tuple(v) for i, v in fz["note_meta"].items()}
    assert set(ids) == set(acc), "the target read a different note set"
    b = np.array([fz["note_potency"][i] for i in ids])
    k = np.array([acc[i][0] for i in ids], dtype=float)
    n = np.array([acc[i][1] for i in ids], dtype=float)
    cal = set(fz["calibration_notes"])
    ci = np.array([j for j, i in enumerate(ids) if i in cal])
    ho = np.array([j for j, i in enumerate(ids) if i not in cal])
    ho_ids = [ids[j] for j in ho]
    ar, dr = reader_params(b[ci], k[ci], n[ci])
    pred = bank_uplift(expit(ar * (b[ho] - dr)), ho_ids, meta)
    obs = bank_uplift(k[ho] / n[ho], ho_ids, meta, n[ho])
    naive = fz["naive_heldout_uplift"]
    rng = np.random.default_rng(20261017)
    draws = []
    for _ in range(2000):
        kb = rng.binomial(n[ci].astype(int), np.clip(k[ci] / n[ci], 1e-9, 1 - 1e-9)).astype(float)
        ab, db = reader_params(b[ci], kb, n[ci])
        pb = rng.binomial(n[ho].astype(int), expit(ab * (b[ho] - db))) / n[ho]
        draws.append(bank_uplift(pb, ho_ids, meta, n[ho])["pooled"])
    lo, hi = np.quantile(draws, [0.025, 0.975])
    mae_m = float(np.mean([abs(pred[w] - obs[w]) for w in BANKS]))
    mae_n = float(np.mean([abs(naive[w] - obs[w]) for w in BANKS]))
    out = {"target": TARGET, "params": {"a": ar, "d": dr}, "predicted": pred, "observed": obs, "naive": naive,
           "pooled_interval": [float(lo), float(hi)], "mae_model": mae_m, "mae_naive": mae_n,
           "prediction7_met": mae_m < mae_n, "prediction8_met": bool(lo <= obs["pooled"] <= hi)}
    (BASE / "irt_eval_next.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "freeze"
    score() if mode == "score" else freeze()
