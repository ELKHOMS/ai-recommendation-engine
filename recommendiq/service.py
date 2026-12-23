"""The functions the app, API and CLI call: fitted models per dataset, recommendations with explanations,
similar items, diversity re-ranking, cached evaluations."""

from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from recommendiq import evaluate as E
from recommendiq.config import DATA_DIR
from recommendiq.data import Dataset, load

CACHE = DATA_DIR / "precomputed" / "evaluation.joblib"


def fingerprint(ds: Dataset) -> str:
    i = ds.interactions
    return f"{ds.key}:{len(i)}:{int(i['item_id'].sum())}:{float(i['rating'].sum()):.1f}:{ds.n_items}"


@lru_cache(maxsize=1)
def _cache() -> dict:
    try:
        return joblib.load(CACHE) if CACHE.exists() else {}
    except Exception:
        return {}


def precompute(keys=("books", "courses", "products")) -> dict:
    out = {}
    for k in keys:
        ds = load(k)
        res, info = E.evaluate(ds)
        out[k] = {"fingerprint": fingerprint(ds), "results": res, "info": info}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(out, CACHE, compress=3)
    _cache.cache_clear()
    return out


def evaluation(key: str) -> tuple[pd.DataFrame, dict]:
    ds = load(key)
    c = _cache().get(key)
    if c and c["fingerprint"] == fingerprint(ds):
        return c["results"], c["info"]
    return E.evaluate(ds)


@lru_cache(maxsize=4)
def fitted(key: str) -> dict:
    """All models trained on every interaction of the dataset, hybrid weights from the evaluation's tuning."""
    ds = load(key)
    _, info = evaluation(key)
    t = info["tuned"]
    models = E.fit_all(ds, ds.interactions, t.get("ease_lambda", 200.0))
    models["hybrid"].weights, models["hybrid"].cold_weights = t["weights"], t["cold_weights"]
    return models


def fit_upload(ds: Dataset) -> dict:
    split = E.time_split(ds.interactions)
    tuned = E.tune_hybrid(ds, split.train) if split.train["user_id"].nunique() >= 50 else \
        {"weights": (0.3, 0.5, 0.2), "cold_weights": (0.5, 0.2, 0.3), "ease_lambda": 200.0}
    models = E.fit_all(ds, ds.interactions, tuned.get("ease_lambda", 200.0))
    models["hybrid"].weights, models["hybrid"].cold_weights = tuned["weights"], tuned["cold_weights"]
    return models


def user_history(ds: Dataset, user_id) -> pd.DataFrame:
    h = ds.interactions[ds.interactions["user_id"] == user_id].sort_values("t")
    if h.empty:
        raise KeyError(f"No user {user_id} in {ds.name}")
    return h.merge(ds.items[["item_id", "title", "category"]], on="item_id")


def _history_vectors(ds: Dataset, item_ids, ratings):
    idx = np.array([ds.item_index[i] for i in item_ids], dtype=int)
    r = np.asarray(ratings, dtype=float)
    H = sp.csr_matrix((np.ones(len(idx)), (np.zeros(len(idx), int), idx)), shape=(1, ds.n_items))
    R = sp.csr_matrix((r, (np.zeros(len(idx), int), idx)), shape=(1, ds.n_items))
    return idx, r, H, R


def mmr(scores: np.ndarray, candidates: np.ndarray, sim: sp.csr_matrix, n: int, diversity: float) -> list[int]:
    """Maximal Marginal Relevance: trade relevance for variety. diversity 0 = pure relevance."""
    if diversity <= 0:
        return list(candidates[:n])
    s = (scores[candidates] - scores[candidates].min()) / (np.ptp(scores[candidates]) or 1)
    chosen: list[int] = []
    pool = list(range(len(candidates)))
    V = sim[candidates]
    G = (V @ V.T).toarray()
    while pool and len(chosen) < n:
        if chosen:
            red = G[np.ix_(pool, chosen)].max(axis=1)
        else:
            red = np.zeros(len(pool))
        val = (1 - diversity) * s[pool] - diversity * red
        best = pool[int(np.argmax(val))]
        chosen.append(best)
        pool.remove(best)
    return [int(candidates[c]) for c in chosen]


def recommend(ds: Dataset, models: dict, item_ids, ratings=None, n: int = 10, model: str = "hybrid",
              diversity: float = 0.0, exclude_categories=(), only_category: str | None = None) -> pd.DataFrame:
    """Top-n items for someone whose history is `item_ids` (with ratings). Works for a known user's history and for
    a brand-new visitor who has only picked a few items they like (cold start)."""
    if model not in models:
        raise KeyError(f"Unknown model {model}. Choose from {', '.join(models)}.")
    if len(item_ids) == 0:
        model = "popularity"
    ratings = np.full(len(item_ids), max(ds.positive_threshold, 1.0)) if ratings is None else ratings
    idx, r, H, R = _history_vectors(ds, item_ids, ratings)
    m = models[model]
    s = np.asarray(m.score(H, R)).ravel().astype(float)
    s[idx] = -np.inf
    cats = ds.items["category"].astype(str).to_numpy()
    if exclude_categories:
        s[np.isin(cats, list(exclude_categories))] = -np.inf
    if only_category:
        s[cats != only_category] = -np.inf
    order = np.argsort(-s)
    order = order[np.isfinite(s[order])][: max(n * 5, 50)]
    picks = mmr(s, order, models["content"].M, n, diversity)
    rows = []
    for rank, i in enumerate(picks, 1):
        ex = m.explain(idx, r, i) if len(idx) else models["popularity"].explain(idx, r, i)
        because = [ds.items.at[j, "title"] for j in ex.get("items", [])]
        text = ex["reason"] + (f" (because of: {'; '.join(because)})" if because else "")
        rows.append({"rank": rank, "item_id": ds.items.at[i, "item_id"], "title": ds.items.at[i, "title"],
                     "category": cats[i], "score": float(s[i]), "why": text, "main_driver": ex.get("main_driver", model),
                     "shares": ex.get("shares")})
    return pd.DataFrame(rows)


def recommend_for_user(ds: Dataset, models: dict, user_id, **kw) -> pd.DataFrame:
    h = user_history(ds, user_id)
    return recommend(ds, models, h["item_id"].tolist(), h["rating"].tolist(), **kw)


def similar_items(ds: Dataset, models: dict, item_id, n: int = 10, method: str = "both") -> pd.DataFrame:
    i = ds.item_index[item_id]
    content = np.asarray((models["content"].M @ models["content"].M[i].T).todense()).ravel()
    collab = models["item_knn"].S[i]
    if method == "content":
        s = content
    elif method == "collaborative":
        s = collab
    else:
        s = 0.5 * content / (content.max() or 1) + 0.5 * collab / (collab.max() or 1)
    s = s.astype(float).copy()
    s[i] = -np.inf
    top = np.argsort(-s)[:n]
    return pd.DataFrame({"item_id": ds.items["item_id"].to_numpy()[top], "title": ds.items["title"].to_numpy()[top],
                         "category": ds.items["category"].to_numpy()[top], "content_similarity": content[top],
                         "co_interaction_similarity": collab[top]})


def search_items(ds: Dataset, query: str, n: int = 20) -> pd.DataFrame:
    q = query.strip().lower()
    hit = ds.items[ds.items["text"].str.lower().str.contains(q, regex=False)] if q else ds.items
    return hit.head(n)[["item_id", "title", "category"]]
