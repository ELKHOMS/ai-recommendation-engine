import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from recommendiq import evaluate as E
from recommendiq import models as M
from recommendiq import service
from recommendiq.data import time_split, user_item_matrix


def _hist(ds, ids, rating=5.0):
    idx = [ds.item_index[i] for i in ids]
    H = sp.csr_matrix((np.ones(len(idx)), ([0] * len(idx), idx)), shape=(1, ds.n_items))
    return H, H * rating


@pytest.mark.parametrize("name", ["content", "item_knn", "ease", "hybrid"])
def test_models_stay_in_the_users_taste_group(toy, name):
    m = M.MODELS[name]().fit(toy, toy.interactions)
    H, R = _hist(toy, [1, 2])  # likes two alpha items
    s = np.asarray(m.score(H, R)).ravel()
    s[[0, 1]] = -np.inf
    top3 = np.argsort(-s)[:3]
    assert (toy.items["category"].to_numpy()[top3] == "alpha").all()


def test_ease_closed_form_properties(toy):
    e = M.EASE(10.0).fit(toy, toy.interactions)
    assert np.allclose(np.diag(e.B), 0)
    X, _ = user_item_matrix(toy.interactions, toy)
    G = (X.T @ X).toarray() + 10 * np.eye(toy.n_items)
    # stationarity of the constrained least-squares problem: G B = G - diag(lambda_j) (off-diagonal part matches)
    resid = G @ e.B - G
    off = resid - np.diag(np.diag(resid))
    assert np.abs(off).max() < 1e-8


def test_popularity_and_random_baselines(toy):
    p = M.Popularity().fit(toy, toy.interactions)
    H, R = _hist(toy, [1])
    s1 = p.score(H, R)
    s2 = p.score(*_hist(toy, [9]))
    assert np.allclose(s1, s2)  # same list for everyone
    r = M.Random().fit(toy, toy.interactions)
    assert r.score(H).shape == (1, toy.n_items)


def test_explanations_name_history_items(toy):
    models = E.fit_all(toy, toy.interactions)
    recs = service.recommend(toy, models, [1, 2], n=3, model="ease")
    assert recs["why"].str.contains("because of").any()
    assert not set(recs["item_id"]) & {1, 2}  # never recommends what the user already has
    h = service.recommend(toy, models, [1, 2], n=3, model="hybrid")
    assert all(abs(sum(s.values()) - 1) < 0.05 for s in h["shares"])
    c = M.Content().fit(toy, toy.interactions).explain(np.array([0, 1]), np.array([5.0, 5.0]), 2)
    assert set(c["terms"]) <= {"space", "rockets", "stars"} and c["terms"]


def test_cold_start_and_filters(toy):
    models = E.fit_all(toy, toy.interactions)
    empty = service.recommend(toy, models, [], n=5)
    assert len(empty) == 5  # falls back to popularity
    only_beta = service.recommend(toy, models, [1], n=4, only_category="beta")
    assert (only_beta["category"] == "beta").all()
    no_alpha = service.recommend(toy, models, [1], n=4, exclude_categories=["alpha"])
    assert (no_alpha["category"] != "alpha").all()
    varied = service.recommend(toy, models, [1, 2], n=6, model="hybrid", diversity=0.9)
    assert varied["category"].nunique() == 2  # variety brings in the other group
    with pytest.raises(KeyError):
        service.recommend(toy, models, [1], model="nope")


def test_time_split_never_leaks_future(toy):
    s = time_split(toy.interactions, test_frac=0.25)
    for u, g in s.test.groupby("user_id"):
        assert s.train.loc[s.train["user_id"] == u, "t"].max() < g["t"].min()
    assert len(s.train) + len(s.test) == len(toy.interactions)


def test_metrics_hand_computed(toy):
    recs = np.array([[0, 1, 2], [3, 4, 5]])
    rel = [{0, 2}, {9}]
    out = E.metrics(recs, rel, toy, np.ones(toy.n_items), 10, k=3)
    assert out["precision@3"] == pytest.approx((2 / 3 + 0) / 2)
    assert out["recall@3"] == pytest.approx((1 + 0) / 2)
    ndcg1 = (1 + 1 / np.log2(4)) / (1 + 1 / np.log2(3))
    assert out["ndcg@3"] == pytest.approx(ndcg1 / 2)
    assert out["hit_rate@3"] == pytest.approx(0.5)
    assert out["coverage"] == pytest.approx(6 / 12)


def test_upload_validation(toy):
    from recommendiq.data import validate_upload
    items = toy.items[["item_id", "title", "category"]]
    inter = toy.interactions.drop(columns=["t"])
    with pytest.raises(ValueError, match="needs column"):
        validate_upload(items.drop(columns=["title"]), inter)
    bad = pd.concat([inter, pd.DataFrame({"user_id": [1], "item_id": [999], "rating": [5]})])
    ds, notes = validate_upload(items, bad)
    assert any("not in the items file" in n for n in notes) and any("row order" in n for n in notes)
    ds2, notes2 = validate_upload(items, inter.drop(columns=["rating"]))
    assert ds2.feedback == "implicit" and any("implicit" in n for n in notes2)
    with pytest.raises(ValueError, match="20 users"):
        validate_upload(items, inter[inter["user_id"] <= 5])
