"""Relational storage: items, interactions, served recommendations and user feedback; SQL analytics."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
from sqlalchemy import CheckConstraint, Column, DateTime, Float, ForeignKey, Integer, MetaData, String, Table, Text, create_engine, text

meta = MetaData()

items_t = Table("items", meta,
                Column("dataset", String(20), primary_key=True), Column("item_id", Integer, primary_key=True),
                Column("title", Text, nullable=False), Column("category", String(60)), Column("tags", Text))
interactions_t = Table("interactions", meta,
                       Column("dataset", String(20), primary_key=True), Column("user_id", Integer, primary_key=True),
                       Column("item_id", Integer, primary_key=True), Column("rating", Float, nullable=False),
                       Column("t", Integer, nullable=False))
served_t = Table("served", meta,
                 Column("id", Integer, primary_key=True, autoincrement=True), Column("dataset", String(20), nullable=False),
                 Column("user_ref", String(40), nullable=False), Column("item_id", Integer, nullable=False),
                 Column("rank", Integer, nullable=False), Column("model", String(20), nullable=False),
                 Column("served_at", DateTime, nullable=False), CheckConstraint("rank >= 1", name="ck_rank"))
feedback_t = Table("feedback", meta,
                   Column("id", Integer, primary_key=True, autoincrement=True),
                   Column("served_id", Integer, ForeignKey("served.id"), nullable=False),
                   Column("signal", String(10), nullable=False), Column("at", DateTime, nullable=False),
                   CheckConstraint("signal IN ('like', 'dislike', 'click')", name="ck_signal"))


def make_engine(url: str):
    eng = create_engine(url, future=True)
    meta.create_all(eng)
    return eng


def load_dataset(eng, ds) -> None:
    with eng.begin() as c:
        c.execute(items_t.delete().where(items_t.c.dataset == ds.key))
        c.execute(interactions_t.delete().where(interactions_t.c.dataset == ds.key))
        it = ds.items[["item_id", "title", "category", "tags"]].assign(dataset=ds.key)
        c.execute(items_t.insert(), it.astype(object).where(it.notna(), None).to_dict("records"))
        x = ds.interactions[["user_id", "item_id", "rating", "t"]].assign(dataset=ds.key)
        c.execute(interactions_t.insert(), x.to_dict("records"))


def log_served(eng, dataset: str, user_ref: str, recs: pd.DataFrame, model: str) -> list[int]:
    now = datetime.now()
    ids = []
    with eng.begin() as c:
        for _, r in recs.iterrows():
            res = c.execute(served_t.insert().values(dataset=dataset, user_ref=str(user_ref), item_id=int(r["item_id"]),
                                                     rank=int(r["rank"]), model=model, served_at=now))
            ids.append(int(res.inserted_primary_key[0]))
    return ids


def add_feedback(eng, served_id: int, signal: str) -> None:
    if signal not in ("like", "dislike", "click"):
        raise ValueError("signal must be like, dislike or click")
    with eng.begin() as c:
        if c.execute(served_t.select().where(served_t.c.id == served_id)).first() is None:
            raise KeyError(f"No served recommendation {served_id}")
        c.execute(feedback_t.insert().values(served_id=served_id, signal=signal, at=datetime.now()))


TOP_BY_CATEGORY_SQL = """
WITH liked AS (
  SELECT i.category, i.title, COUNT(*) AS n
  FROM interactions x JOIN items i ON i.dataset = x.dataset AND i.item_id = x.item_id
  WHERE x.dataset = :ds AND x.rating >= :thr
  GROUP BY i.category, i.title
)
SELECT category, title, n FROM (
  SELECT category, title, n, ROW_NUMBER() OVER (PARTITION BY category ORDER BY n DESC) AS r FROM liked
) WHERE r <= 3 ORDER BY category, n DESC
"""

FEEDBACK_BY_MODEL_SQL = """
SELECT s.model, COUNT(DISTINCT s.id) AS served,
       SUM(CASE WHEN f.signal = 'like' THEN 1 ELSE 0 END) AS likes,
       SUM(CASE WHEN f.signal = 'dislike' THEN 1 ELSE 0 END) AS dislikes,
       ROUND(1.0 * SUM(CASE WHEN f.signal = 'like' THEN 1 ELSE 0 END) / COUNT(DISTINCT s.id), 3) AS like_rate
FROM served s LEFT JOIN feedback f ON f.served_id = s.id
GROUP BY s.model ORDER BY like_rate DESC
"""


def query(eng, sql: str, **params) -> pd.DataFrame:
    with eng.connect() as c:
        return pd.read_sql(text(sql), c, params=params)
