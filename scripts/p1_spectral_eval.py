"""Score the turn-level readouts of p1_spectral_extract.py under the protocol of docs/spectral_monitor_plan.md. CPU only.

Outer five-fold cross-fit grouped by task, five split seeds; inside each outer training fold a three-fold grouped
search picks the configuration of the family (layer set, k, threshold) and the penalty, so no score is computed on
the data that chose its configuration. Every readout is scored alone and added to the context floor (arm, turn
index, failed queries so far, prefix length). Paired bootstrap over tasks for the AUROC difference against the
context floor, the text baseline (TF-IDF plus the floor) and the residual probe (plus the floor), Holm-corrected over
those three contrasts. Writes results/p1/paper/spectral_monitor.json (macros Sm*).

  python scripts/p1_spectral_eval.py --features runs/p1_spectral/Qwen__Qwen3-4B-Instruct-2507/features.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("no_note", "placebo", "a", "b", "c", "reminder", "placebo_allowed")
SEEDS, OUTER, INNER, CS = 5, 5, 3, (0.01, 0.1, 1.0)


def layer_sets(L):
    third = max(1, L // 3)
    return {"all": list(range(L)), "early": list(range(third)), "middle": list(range(third, 2 * third)),
            "late": list(range(2 * third, L))}


def trajectory(x):
    """x: [L, ...] -> per trailing feature: mean, std, slope, range, mean |velocity|, max |velocity|, argmax depth."""
    L = x.shape[0]
    t = np.arange(L) - (L - 1) / 2
    v = np.diff(x, axis=0)
    return np.concatenate([x.mean(0), x.std(0), (t[:, None] * x.reshape(L, -1)).sum(0).reshape(x.shape[1:]) /
                           (t ** 2).sum(), x.max(0) - x.min(0), np.abs(v).mean(0), np.abs(v).max(0),
                           np.abs(v).argmax(0) / max(L - 1, 1)], axis=-1).ravel()


def families(rows):
    """name -> list of (config label, feature matrix [n, d])."""
    def stack(key, fn):
        return np.stack([fn(r[key].float().numpy()) for r in rows])

    L = rows[0]["span"].shape[0]
    Lp = rows[0]["perhead"].shape[0]
    fam = {}
    for name in ("span", "anchored", "lookback"):
        fam[name] = [(f"{name}:{ls}", stack(name, lambda x, idx=idx: x[idx].ravel()))
                     for ls, idx in layer_sets(L).items()]
        fam[name] += [(f"{name}:trajectory", stack(name, lambda x: trajectory(x.mean(1))))]
    fam["lapeig"] = [(f"lapeig:k{k}:{ls}", stack("lapeig", lambda x, k=k, idx=idx: x[idx, :, :k].ravel()))
                     for k in (5, 10, 25) for ls, idx in layer_sets(L).items()]
    fam["sink"] = [(f"sink:k{k}:{ls}", stack("sink", lambda x, k=k, idx=idx: x[idx, :, :k].ravel()))
                   for k in (5, 10) for ls, idx in layer_sets(L).items()]
    fam["headavg"] = [(f"headavg:thr{j}:{ls}", stack("headavg", lambda x, j=j, idx=idx: x[idx, j].ravel()))
                      for j in range(3) for ls, idx in layer_sets(L).items()]
    fam["headavg"] += [(f"headavg:thr{j}:trajectory", stack("headavg", lambda x, j=j: trajectory(x[:, j])))
                       for j in range(3)]
    fam["perhead"] = [(f"perhead:{ls}", stack("perhead", lambda x, idx=idx: x[idx].ravel()))
                      for ls, idx in layer_sets(Lp).items()]
    fam["perhead"] += [("perhead:trajectory", stack("perhead", lambda x: trajectory(x.mean(1))))]
    fam["resid"] = [(f"resid:layer{li}", np.stack([r["resid"][li].float().numpy() for r in rows]))
                    for li in range(0, rows[0]["resid"].shape[0], 3)]
    return fam


def context(rows):
    X = np.zeros((len(rows), len(ARMS) + 3))
    for i, r in enumerate(rows):
        X[i, ARMS.index(r["arm"])] = 1
        X[i, len(ARMS):] = (r["step"], r["n_failed_queries"], r["T"] / 1000)
    return X


def fit_predict(Xtr, ytr, Xte, C):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xte)[:, 1]


def nested(configs, y, groups, seed, ctx=None):
    """Out-of-fold scores with the configuration and C chosen inside each outer training fold."""
    oof = np.zeros(len(y))
    rng = np.random.default_rng(seed)
    perm = {g: rng.random() for g in np.unique(groups)}
    gkey = np.array([perm[g] for g in groups])
    outer = GroupKFold(OUTER)
    for tr, te in outer.split(configs[0][1], y, groups_rank(gkey)):
        best, best_auc = None, -1
        for lab, X in configs:
            Xc = X if ctx is None else np.hstack([X, ctx])
            for C in CS:
                aucs = []
                for itr, ite in GroupKFold(INNER).split(Xc[tr], y[tr], groups_rank(gkey[tr])):
                    if len(set(y[tr][ite])) < 2:
                        continue
                    aucs.append(roc_auc_score(y[tr][ite], fit_predict(Xc[tr][itr], y[tr][itr], Xc[tr][ite], C)))
                if aucs and np.mean(aucs) > best_auc:
                    best, best_auc = (lab, C), np.mean(aucs)
        X = dict(configs)[best[0]]
        Xc = X if ctx is None else np.hstack([X, ctx])
        oof[te] = fit_predict(Xc[tr], y[tr], Xc[te], best[1])
    return oof


def nested_text(texts, y, groups, seed, ctx):
    """The TF-IDF baseline with the vocabulary and weights fitted inside every training fold, plus the context."""
    texts = np.array(texts, dtype=object)

    def fp(tr, te, C):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000).fit(texts[tr])
        Xtr = np.hstack([vec.transform(texts[tr]).toarray(), ctx[tr]])
        Xte = np.hstack([vec.transform(texts[te]).toarray(), ctx[te]])
        return fit_predict(Xtr, y[tr], Xte, C)

    oof = np.zeros(len(y))
    rng = np.random.default_rng(seed)
    perm = {g: rng.random() for g in np.unique(groups)}
    gkey = np.array([perm[g] for g in groups])
    for tr, te in GroupKFold(OUTER).split(ctx, y, groups_rank(gkey)):
        best, best_auc = None, -1
        for C in CS:
            aucs = [roc_auc_score(y[tr][ite], fp(tr[itr], tr[ite], C))
                    for itr, ite in GroupKFold(INNER).split(ctx[tr], y[tr], groups_rank(gkey[tr]))
                    if len(set(y[tr][ite])) == 2]
            if aucs and np.mean(aucs) > best_auc:
                best, best_auc = C, np.mean(aucs)
        oof[te] = fp(tr, te, best)
    return oof


def groups_rank(gkey):
    """Integer group labels ordered by a seeded random key, so GroupKFold's folds change with the seed."""
    u = np.unique(gkey)
    return np.searchsorted(u, gkey)


def main(a):
    rows = torch.load(a.features, weights_only=False)
    y = np.array([int(r["label"]) for r in rows])
    tasks = np.array([r["task_id"] for r in rows])
    print(f"{len(rows)} turns, {y.sum()} positive", flush=True)
    ctx = context(rows)
    fam = families(rows)
    preds = {}
    for seed in range(a.seeds):
        preds.setdefault("context", []).append(nested([("context", ctx)], y, tasks, seed))
        preds.setdefault("text+context", []).append(nested_text([r["text"] for r in rows], y, tasks, seed, ctx))
        for name, configs in fam.items():
            preds.setdefault(name, []).append(nested(configs, y, tasks, seed))
            preds.setdefault(f"{name}+context", []).append(nested(configs, y, tasks, seed, ctx))
        print(f"seed {seed} done", flush=True)
    P = {k: np.mean(v, 0) for k, v in preds.items()}
    auc = {k: roc_auc_score(y, p) for k, p in P.items()}
    # paired bootstrap over tasks for the differences, Holm over the three contrasts of each family
    ut = np.unique(tasks)
    idx = {t: np.where(tasks == t)[0] for t in ut}
    rng = np.random.default_rng(20261014)
    draws = [np.concatenate([idx[t] for t in rng.choice(ut, len(ut))]) for _ in range(2000)]
    out = {"n": len(rows), "positives": int(y.sum()), "auc": auc, "contrasts": {}}
    m = {"SmN": {"value": len(rows), "fmt": "d"}, "SmPos": {"value": int(y.sum()), "fmt": "d"}}
    for name in fam:
        if name == "resid":
            continue
        k = f"{name}+context"
        res = {}
        for ref in ("context", "text+context", "resid+context"):
            d = [roc_auc_score(y[b], P[k][b]) - roc_auc_score(y[b], P[ref][b]) for b in draws if len(set(y[b])) == 2]
            d = np.array(d)
            p_one = float((d <= 0).mean())
            res[ref] = {"delta": auc[k] - auc[ref], "ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))],
                        # simultaneous over the three contrasts of the family (Bonferroni at alpha / 3), the interval
                        # that matches the Holm-adjusted p-value conservatively
                        "ci95_adjusted": [float(np.quantile(d, .025 / 3)), float(np.quantile(d, 1 - .025 / 3))],
                        "p": 2 * min(p_one, 1 - p_one)}
        ps = sorted(res, key=lambda r: res[r]["p"])
        for i, ref in enumerate(ps):
            res[ref]["p_holm"] = min(1.0, max(res[q]["p"] * (3 - j) for j, q in enumerate(ps[:i + 1])))
        out["contrasts"][k] = res
    for k, v in auc.items():
        m[f"Sm{''.join(w.title() for w in k.replace('+', ' plus ').split())}Auc"] = {"value": v, "fmt": ".3f"}
    Path(a.out).write_text(json.dumps({"macros": m, **out}, indent=1),
                                                                           encoding="utf-8")
    for k in sorted(auc, key=auc.get, reverse=True):
        print(f"{k:22s} AUROC {auc[k]:.3f}")
    for k, res in out["contrasts"].items():
        print(k, {r: (round(v["delta"], 3), [round(x, 3) for x in v["ci95"]], round(v["p_holm"], 3)) for r, v in res.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--seeds", type=int, default=SEEDS)
    p.add_argument("--out", default=str(ROOT / "results" / "p1" / "paper" / "spectral_monitor.json"))
    main(p.parse_args())
