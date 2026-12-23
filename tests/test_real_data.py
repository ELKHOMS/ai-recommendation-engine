import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from recommendiq import db, reports, service
from recommendiq.api import app
from recommendiq.data import load


def test_books_sample_provenance():
    ds = load("books")
    assert not ds.is_synthetic and ds.licence == "CC BY-SA 4.0"
    i = ds.interactions
    assert ds.n_items == 2000 and i["user_id"].nunique() == 6000
    assert i["rating"].between(1, 5).all() and not i.duplicated(["user_id", "item_id"]).any()
    assert i.groupby("user_id").size().min() >= 40
    assert ds.items["title"].str.contains("Harry Potter").any()


def test_synthetic_catalogs_are_labelled_and_reproducible():
    from recommendiq import synthetic
    for key in ("courses", "products"):
        assert load(key).is_synthetic and load(key).true_tastes is not None
    a = synthetic.products(n_users=200)[1]
    b = synthetic.products(n_users=200)[1]
    pd.testing.assert_frame_equal(a, b)


def test_evaluation_ranks_learned_models_above_baselines():
    res, info = service.evaluation("books")
    s = res.set_index("model")["ndcg@10"]
    assert s["ease"] > s["popularity"] > s["random"]
    assert s["hybrid"] >= s["content"] and s["hybrid"] >= 0.95 * s["ease"]
    assert res.set_index("model").loc["popularity", "coverage"] < 0.05  # popularity shows the same few items
    assert set(info["tuned"]) >= {"weights", "cold_weights", "ease_lambda"}


def test_taste_recovery_on_synthetic():
    from recommendiq import evaluate as E
    ds = load("courses")
    m = service.fitted("courses")
    assert E.taste_recovery(ds, m["ease"]) > 3 * E.taste_recovery(ds, m["popularity"])


def test_similar_items_for_a_series():
    ds = load("books")
    m = service.fitted("books")
    hp = ds.items.loc[ds.items["title"].str.startswith("Harry Potter and the Sorcerer"), "item_id"].iloc[0]
    sim = service.similar_items(ds, m, hp, 5)
    assert sim["title"].str.contains("Harry Potter").sum() >= 4


def test_database_feedback_loop(tmp_path):
    ds = load("courses")
    eng = db.make_engine(f"sqlite:///{tmp_path / 'r.db'}")
    db.load_dataset(eng, ds)
    top = db.query(eng, db.TOP_BY_CATEGORY_SQL, ds="courses", thr=4)
    assert (top.groupby("category").size() <= 3).all() and len(top) > 10
    recs = service.recommend_for_user(ds, service.fitted("courses"), 7, n=3)
    ids = db.log_served(eng, "courses", "7", recs, "hybrid")
    db.add_feedback(eng, ids[0], "like")
    db.add_feedback(eng, ids[1], "dislike")
    fb = db.query(eng, db.FEEDBACK_BY_MODEL_SQL)
    assert fb.loc[0, "served"] == 3 and fb.loc[0, "likes"] == 1 and fb.loc[0, "like_rate"] == pytest.approx(0.333, abs=1e-3)
    with pytest.raises(ValueError):
        db.add_feedback(eng, ids[0], "love")
    with pytest.raises(KeyError):
        db.add_feedback(eng, 9999, "like")


def test_api_and_report():
    c = TestClient(app)
    assert c.get("/datasets/books").json()["licence"] == "CC BY-SA 4.0"
    r = c.get("/datasets/courses/users/7/recommendations?n=5").json()
    assert len(r["recommendations"]) == 5 and r["recommendations"][0]["why"]
    p = c.post("/datasets/books/recommendations", json={"liked_item_ids": [1, 2], "n": 4}).json()
    assert len(p["recommendations"]) == 4
    assert c.post("/datasets/books/recommendations", json={"liked_item_ids": [999999]}).status_code == 422
    assert c.get("/datasets/books/items/2/similar?method=content").status_code == 200
    assert c.get("/datasets/nope").status_code == 404
    assert c.get("/datasets/courses/users/999999/recommendations").status_code == 404
    ev = c.get("/datasets/products/evaluation").json()
    assert {m["model"] for m in ev["models"]} >= {"hybrid", "random"}
    x = reports.excel_report(("courses",))
    import io
    sheets = pd.read_excel(io.BytesIO(x), sheet_name=None)
    assert sheets["Datasets"].loc[0, "real_or_synthetic"] == "SYNTHETIC"
    assert np.isfinite(sheets["courses models"]["ndcg@10"]).all()
