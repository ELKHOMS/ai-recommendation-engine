"""Recommendation models. All share one interface:

    fit(ds, train)            learn from a training interactions table
    score(H, R)               scores for every item, for users given as history matrices
                              H: binary users x items (what they interacted with), R: ratings users x items
    explain(h_idx, h_r, i)    why item i is recommended to a user with history items h_idx (ratings h_r)

Scores are only compared within a model; the hybrid rescales them per user before mixing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from recommendiq.data import Dataset, user_item_matrix


def _dense(x):
    return np.asarray(x.todense()) if sp.issparse(x) else np.asarray(x)


class Random:
    name = "random"
    label = "Random (baseline)"

    def fit(self, ds: Dataset, train: pd.DataFrame, seed: int = 0):
        self.n = ds.n_items
        self.rng = np.random.default_rng(seed)
        return self

    def score(self, H, R=None):
        return self.rng.random((H.shape[0], self.n))

    def explain(self, h_idx, h_r, i):
        return {"reason": "random pick (baseline)", "items": []}


class Popularity:
    """Items liked by the most people, with a Bayesian average so a few perfect ratings do not win."""
    name = "popularity"
    label = "Most popular (baseline)"

    def fit(self, ds: Dataset, train: pd.DataFrame):
        g = train.groupby("item_id")
        pos = (train["rating"] >= ds.positive_threshold).groupby(train["item_id"]).sum()
        counts = g.size()
        s = np.zeros(ds.n_items)
        idx = [ds.item_index[i] for i in counts.index]
        prior = pos.sum() / max(counts.sum(), 1)
        s[idx] = (pos + 10 * prior) / (counts + 10) * np.log1p(counts)
        self.scores = s
        self.counts = np.zeros(ds.n_items)
        self.counts[idx] = counts.to_numpy()
        return self

    def score(self, H, R=None):
        return np.tile(self.scores, (H.shape[0], 1))

    def explain(self, h_idx, h_r, i):
        return {"reason": f"popular: {int(self.counts[i]):,} people interacted with it", "items": []}


class Content:
    """TF-IDF over item text (title, authors, tags, description). A user's profile is the average of the items
    they liked (less weight for items they only touched); recommendations are the items closest to it."""
    name = "content"
    label = "Content-based (TF-IDF)"

    def fit(self, ds: Dataset, train: pd.DataFrame):
        self.ds = ds
        self.vec = TfidfVectorizer(token_pattern=r"(?u)\b[\w-][\w-]+\b", min_df=2, max_df=0.5, sublinear_tf=True)
        self.M = normalize(self.vec.fit_transform(ds.items["text"]))
        self.terms = np.array(self.vec.get_feature_names_out())
        self.thr = ds.positive_threshold
        return self

    def _weights(self, H, R):
        W = H.multiply(0.3).tocsr() if sp.issparse(H) else H * 0.3
        if R is not None:
            liked = (R >= self.thr).astype(float) if not sp.issparse(R) else (R >= self.thr).astype(float)
            W = W + liked * 0.7
        return W

    def score(self, H, R=None):
        P = normalize(sp.csr_matrix(self._weights(H, R)) @ self.M)
        return _dense(P @ self.M.T)

    def explain(self, h_idx, h_r, i):
        w = np.where(np.asarray(h_r) >= self.thr, 1.0, 0.3)
        prof = np.asarray((sp.csr_matrix(w) @ self.M[h_idx]).todense()).ravel()
        item = self.M[i].toarray().ravel()
        shared = np.argsort(-(prof * item))[:3]
        terms = [self.terms[t] for t in shared if prof[t] * item[t] > 0]
        sims = _dense(self.M[h_idx] @ self.M[i].T).ravel()
        best = [int(h_idx[k]) for k in np.argsort(-sims)[:2] if sims[k] > 0]
        return {"reason": "similar to what you liked" + (f": {', '.join(terms)}" if terms else ""), "items": best, "terms": terms}


class ItemKNN:
    """Item-to-item collaborative filtering: two items are similar when the same people interacted with both
    (cosine on the user-item matrix). Each item keeps its k nearest neighbours."""
    name = "item_knn"
    label = "Collaborative: item-to-item (k-NN)"

    def __init__(self, k: int = 50):
        self.k = k

    def fit(self, ds: Dataset, train: pd.DataFrame):
        X, _ = user_item_matrix(train, ds)
        Xn = normalize(X.T.tocsr())
        S = _dense(Xn @ Xn.T)
        np.fill_diagonal(S, 0)
        if self.k < S.shape[0]:
            cut = np.partition(S, -self.k, axis=1)[:, -self.k][:, None]
            S[S < cut] = 0
        self.S = S
        return self

    def score(self, H, R=None):
        return _dense(sp.csr_matrix(H) @ self.S)

    def explain(self, h_idx, h_r, i):
        c = self.S[h_idx, i]
        best = [int(h_idx[k]) for k in np.argsort(-c)[:2] if c[k] > 0]
        return {"reason": "people who chose these also chose it", "items": best}


class EASE:
    """Embarrassingly Shallow Autoencoder (Steck, 2019): a closed-form item-item model,
    B = I - P diagMat(1/diag(P)) with P = (X'X + lambda I)^-1 and diag(B) = 0. Strong, simple, explainable."""
    name = "ease"
    label = "Collaborative: EASE (linear autoencoder)"

    def __init__(self, lam: float = 200.0):
        self.lam = lam

    def fit(self, ds: Dataset, train: pd.DataFrame):
        X, _ = user_item_matrix(train, ds)
        G = _dense(X.T @ X).astype(float)
        G[np.diag_indices_from(G)] += self.lam
        P = np.linalg.inv(G)
        B = -P / np.diag(P)
        np.fill_diagonal(B, 0)
        self.B = B
        return self

    def score(self, H, R=None):
        return _dense(sp.csr_matrix(H) @ self.B)

    def explain(self, h_idx, h_r, i):
        c = self.B[h_idx, i]
        best = [int(h_idx[k]) for k in np.argsort(-c)[:2] if c[k] > 0]
        return {"reason": "people with a history like yours went on to choose it", "items": best}


def _minmax_rows(S: np.ndarray, mask=None) -> np.ndarray:
    S = S.astype(float).copy()
    if mask is not None:
        S[mask] = np.nan
    lo = np.nanmin(S, axis=1, keepdims=True)
    hi = np.nanmax(S, axis=1, keepdims=True)
    out = (S - lo) / np.where(hi > lo, hi - lo, 1.0)
    return np.nan_to_num(out, nan=0.0)


class Hybrid:
    """Weighted mix of content, collaborative (EASE) and popularity scores, each rescaled to 0-1 per user.
    The weights are tuned on a validation split; users with short histories get their own weights
    (collaborative signals are weak until someone has a few interactions)."""
    name = "hybrid"
    label = "Hybrid (content + EASE + popularity)"

    def __init__(self, weights=(0.2, 0.7, 0.1), cold_weights=(0.5, 0.3, 0.2), cold_max: int = 5):
        self.weights, self.cold_weights, self.cold_max = weights, cold_weights, cold_max

    def fit(self, ds: Dataset, train: pd.DataFrame, parts: dict | None = None):
        parts = parts or {}
        self.content = parts.get("content") or Content().fit(ds, train)
        self.ease = parts.get("ease") or EASE().fit(ds, train)
        self.pop = parts.get("popularity") or Popularity().fit(ds, train)
        return self

    def components(self, H, R=None):
        H = sp.csr_matrix(H)
        seen = H.toarray() > 0
        return (_minmax_rows(self.content.score(H, R), seen), _minmax_rows(self.ease.score(H, R), seen),
                _minmax_rows(self.pop.score(H, R), seen))

    def score(self, H, R=None, weights=None):
        c, e, p = self.components(H, R)
        n_hist = np.asarray(sp.csr_matrix(H).sum(axis=1)).ravel()
        w = np.array(weights or self.weights)
        wc = np.array(self.cold_weights)
        cold = (n_hist <= self.cold_max)[:, None]
        W = np.where(cold, wc[None, :], w[None, :])
        return W[:, [0]] * c + W[:, [1]] * e + W[:, [2]] * p

    def explain(self, h_idx, h_r, i):
        H = sp.csr_matrix((np.ones(len(h_idx)), (np.zeros(len(h_idx), int), h_idx)), shape=(1, self.ease.B.shape[0]))
        R = sp.csr_matrix((np.asarray(h_r, float), (np.zeros(len(h_idx), int), h_idx)), shape=H.shape)
        c, e, p = (x[0, i] for x in self.components(H, R))
        w = self.cold_weights if len(h_idx) <= self.cold_max else self.weights
        parts = {"content": w[0] * c, "collaborative": w[1] * e, "popularity": w[2] * p}
        main = max(parts, key=parts.get)
        sub = {"content": self.content, "collaborative": self.ease, "popularity": self.pop}[main].explain(h_idx, h_r, i)
        total = sum(parts.values()) or 1.0
        sub["shares"] = {k: round(v / total, 2) for k, v in parts.items()}
        sub["main_driver"] = main
        return sub


MODELS = {"random": Random, "popularity": Popularity, "content": Content, "item_knn": ItemKNN, "ease": EASE, "hybrid": Hybrid}
