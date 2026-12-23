"""Offline evaluation: time-aware hold-out, ranking metrics, beyond-accuracy metrics, hybrid tuning, cold start."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from recommendiq import models as M
from recommendiq.data import Dataset, Split, time_split, user_item_matrix


def histories(train: pd.DataFrame, ds: Dataset, users: np.ndarray):
    H, _ = user_item_matrix(train, ds, users, binary=True)
    R, _ = user_item_matrix(train, ds, users, binary=False)
    return H, R


def top_k(scores: np.ndarray, H, k: int) -> np.ndarray:
    S = scores.astype(float).copy()
    S[H.toarray() > 0] = -np.inf
    part = np.argpartition(-S, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(S, part, axis=1), axis=1)
    return np.take_along_axis(part, order, axis=1)


def metrics(recs: np.ndarray, relevant: list[set], ds: Dataset, pop_counts: np.ndarray, n_users_train: int,
            k: int = 10, M_text=None) -> dict:
    prec, rec, ndcg, hit, ap = [], [], [], [], []
    disc = 1 / np.log2(np.arange(2, k + 2))
    for row, rel in zip(recs, relevant, strict=True):
        if not rel:
            continue
        h = np.array([i in rel for i in row[:k]], dtype=float)
        prec.append(h.sum() / k)
        rec.append(h.sum() / len(rel))
        idcg = disc[: min(len(rel), k)].sum()
        ndcg.append((h * disc).sum() / idcg)
        hit.append(float(h.any()))
        ap.append((np.cumsum(h) / np.arange(1, k + 1) * h).sum() / min(len(rel), k))
    p = np.clip(pop_counts / max(n_users_train, 1), 1e-6, 1)
    out = {"users_scored": len(prec), f"precision@{k}": np.mean(prec), f"recall@{k}": np.mean(rec), f"ndcg@{k}": np.mean(ndcg),
           f"hit_rate@{k}": np.mean(hit), f"map@{k}": np.mean(ap),
           "coverage": len(np.unique(recs[:, :k])) / ds.n_items,
           "novelty": float(np.mean(-np.log2(p[recs[:, :k]])))}
    if M_text is not None:
        sub = recs[: min(300, len(recs)), :k]
        div = []
        for row in sub:
            V = M_text[row]
            G = (V @ V.T).toarray()
            div.append(1 - (G.sum() - np.trace(G)) / (k * (k - 1)))
        out["diversity"] = float(np.mean(div))
    return out


def relevant_sets(test: pd.DataFrame, ds: Dataset, users: np.ndarray) -> list[set]:
    pos = test[test["rating"] >= ds.positive_threshold]
    g = pos.groupby("user_id")["item_id"].apply(lambda s: {ds.item_index[i] for i in s})
    return [g.get(u, set()) for u in users]


def fit_all(ds: Dataset, train: pd.DataFrame, ease_lambda: float = 200.0) -> dict:
    content = M.Content().fit(ds, train)
    ease = M.EASE(ease_lambda).fit(ds, train)
    pop = M.Popularity().fit(ds, train)
    return {"random": M.Random().fit(ds, train), "popularity": pop, "content": content,
            "item_knn": M.ItemKNN().fit(ds, train), "ease": ease,
            "hybrid": M.Hybrid().fit(ds, train, {"content": content, "ease": ease, "popularity": pop})}


def tune_hybrid(ds: Dataset, train: pd.DataFrame, k: int = 10, max_users: int = 1500, seed: int = 0) -> dict:
    """Choose hybrid weights on a validation split carved out of the training data (never the test data)."""
    inner = time_split(train, test_frac=0.2)
    users = inner.users
    if len(users) > max_users:
        users = np.sort(np.random.default_rng(seed).choice(users, max_users, replace=False))
    H, R = histories(inner.train, ds, users)
    rel = relevant_sets(inner.test, ds, users)
    # EASE regularisation, chosen on the same validation split
    lam_scores = {}
    for lam in (50.0, 200.0, 500.0, 1000.0):
        e = M.EASE(lam).fit(ds, inner.train)
        lam_scores[lam] = metrics(top_k(e.score(H), H, k), rel, ds, np.zeros(ds.n_items), 1, k)[f"ndcg@{k}"]
    lam = max(lam_scores, key=lam_scores.get)
    hyb = M.Hybrid().fit(ds, inner.train, {"ease": M.EASE(lam).fit(ds, inner.train)})
    comps = hyb.components(H, R)
    grid = [w for w in itertools.product(np.arange(0, 1.01, 0.1), repeat=3) if abs(sum(w) - 1) < 1e-9]
    n_hist = np.asarray(H.sum(axis=1)).ravel()

    def best_for(mask):
        res = []
        for w in grid:
            S = w[0] * comps[0][mask] + w[1] * comps[1][mask] + w[2] * comps[2][mask]
            recs = top_k(S, H[mask], k)
            sc = metrics(recs, [r for r, m in zip(rel, mask, strict=True) if m], ds, hyb.pop.counts, len(users), k)
            res.append((sc[f"ndcg@{k}"], tuple(round(float(x), 1) for x in w)))
        return max(res)

    warm = n_hist > hyb.cold_max
    w_best = best_for(warm)
    # cold-start weights: simulate short histories by keeping each user's first 3 training interactions
    short = inner.train.sort_values("t").groupby("user_id").head(3)
    Hc, Rc = histories(short, ds, users)
    comps_c = hyb.components(Hc, Rc)
    res = []
    for w in grid:
        S = w[0] * comps_c[0] + w[1] * comps_c[1] + w[2] * comps_c[2]
        sc = metrics(top_k(S, Hc, k), rel, ds, hyb.pop.counts, len(users), k)
        res.append((sc[f"ndcg@{k}"], tuple(round(float(x), 1) for x in w)))
    c_best = max(res)
    return {"weights": w_best[1], "val_ndcg": float(w_best[0]), "cold_weights": c_best[1], "cold_val_ndcg": float(c_best[0]),
            "ease_lambda": lam, "ease_lambda_val_ndcg": {str(int(a)): round(float(b), 4) for a, b in lam_scores.items()}}


def evaluate(ds: Dataset, k: int = 10, max_users: int = 2000, seed: int = 0, tuned: dict | None = None,
             split: Split | None = None) -> tuple[pd.DataFrame, dict]:
    """Fit every model on the training part and score the held-out later interactions."""
    split = split or time_split(ds.interactions)
    users = split.users
    if len(users) > max_users:
        users = np.sort(np.random.default_rng(seed).choice(users, max_users, replace=False))
    tuned = tuned or tune_hybrid(ds, split.train, k)
    models = fit_all(ds, split.train, tuned.get("ease_lambda", 200.0))
    models["hybrid"].weights, models["hybrid"].cold_weights = tuned["weights"], tuned["cold_weights"]
    H, R = histories(split.train, ds, users)
    rel = relevant_sets(split.test, ds, users)
    n_train_users = split.train["user_id"].nunique()
    rows = []
    for name, m in models.items():
        recs = top_k(m.score(H, R), H, k)
        r = metrics(recs, rel, ds, models["popularity"].counts, n_train_users, k, models["content"].M)
        rows.append({"model": name, "label": m.label, **r})
    res = pd.DataFrame(rows)
    # cold start: the same users, but only their first 3 training interactions are known
    short = split.train.sort_values("t").groupby("user_id").head(3)
    Hc, Rc = histories(short, ds, users)
    cold = []
    for name in ("popularity", "content", "item_knn", "ease", "hybrid"):
        recs = top_k(models[name].score(Hc, Rc), Hc, k)
        cold.append({"model": name, f"ndcg@{k}": metrics(recs, rel, ds, models["popularity"].counts, n_train_users, k)[f"ndcg@{k}"]})
    return res, {"tuned": tuned, "cold_start": pd.DataFrame(cold), "users": len(users), "k": k}


def taste_recovery(ds: Dataset, model, k: int = 10, n_users: int = 500, seed: int = 0) -> float | None:
    """For synthetic data with known tastes: share of top-k recommendations in the user's true favourite category."""
    if ds.true_tastes is None:
        return None
    col = "top_topic" if "top_topic" in ds.true_tastes else "top_category"
    users = np.sort(np.random.default_rng(seed).choice(ds.true_tastes["user_id"], n_users, replace=False))
    H, R = histories(ds.interactions, ds, users)
    recs = top_k(model.score(H, R), H, k)
    truth = ds.true_tastes.set_index("user_id").loc[users, col].to_numpy()
    cats = ds.items["category"].to_numpy()
    return float(np.mean([np.mean(cats[r] == t) for r, t in zip(recs, truth, strict=True)]))
