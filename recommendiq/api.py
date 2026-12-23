"""REST API (FastAPI)."""

from __future__ import annotations

import math

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from recommendiq import service
from recommendiq.data import LOADERS, load

app = FastAPI(title="RecommendIQ API", version="1.0.0",
              description="Recommendations with explanations. Books are real (goodbooks-10k); courses and products are synthetic.")


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if hasattr(o, "item"):
        return _clean(o.item())
    return o


def _ds(name: str):
    if name not in LOADERS:
        raise HTTPException(404, f"Unknown dataset {name}. Choose from {', '.join(LOADERS)}.")
    return load(name), service.fitted(name)


class Profile(BaseModel):
    liked_item_ids: list[int] = Field(..., min_length=1, max_length=200)
    n: int = Field(10, ge=1, le=50)
    model: str = "hybrid"
    diversity: float = Field(0.0, ge=0, le=1)


@app.get("/health")
def health():
    return {"status": "ok", "datasets": list(LOADERS)}


@app.get("/datasets/{name}")
def dataset_info(name: str):
    ds, _ = _ds(name)
    return {"name": ds.name, "is_synthetic": ds.is_synthetic, "source": ds.source, "licence": ds.licence,
            "items": ds.n_items, "users": int(ds.interactions["user_id"].nunique()), "interactions": len(ds.interactions)}


@app.get("/datasets/{name}/users/{user_id}/recommendations")
def recommend_user(name: str, user_id: int, n: int = Query(10, ge=1, le=50), model: str = "hybrid",
                   diversity: float = Query(0.0, ge=0, le=1)):
    ds, models = _ds(name)
    try:
        recs = service.recommend_for_user(ds, models, user_id, n=n, model=model, diversity=diversity)
    except KeyError as e:
        raise HTTPException(404, str(e)) from e
    return _clean({"user_id": user_id, "model": model, "recommendations": recs.drop(columns=["shares"]).to_dict("records")})


@app.post("/datasets/{name}/recommendations")
def recommend_profile(name: str, profile: Profile):
    ds, models = _ds(name)
    unknown = [i for i in profile.liked_item_ids if i not in ds.item_index]
    if unknown:
        raise HTTPException(422, f"Unknown item id(s): {unknown[:10]}")
    try:
        recs = service.recommend(ds, models, profile.liked_item_ids, n=profile.n, model=profile.model, diversity=profile.diversity)
    except KeyError as e:
        raise HTTPException(422, str(e)) from e
    return _clean({"recommendations": recs.drop(columns=["shares"]).to_dict("records")})


@app.get("/datasets/{name}/items/{item_id}/similar")
def similar(name: str, item_id: int, n: int = Query(10, ge=1, le=50),
            method: str = Query("both", pattern="^(content|collaborative|both)$")):
    ds, models = _ds(name)
    if item_id not in ds.item_index:
        raise HTTPException(404, f"No item {item_id}")
    return _clean({"item": ds.title(item_id), "similar": service.similar_items(ds, models, item_id, n, method).to_dict("records")})


@app.get("/datasets/{name}/evaluation")
def evaluation(name: str):
    _ds(name)
    res, info = service.evaluation(name)
    return _clean({"k": info["k"], "users": info["users"], "tuned": {k: (list(v) if isinstance(v, tuple) else v) for k, v in info["tuned"].items()},
                   "models": res.to_dict("records"), "cold_start": info["cold_start"].to_dict("records")})
