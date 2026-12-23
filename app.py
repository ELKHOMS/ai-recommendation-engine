"""RecommendIQ dashboard: streamlit run app.py"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from recommendiq import evaluate as E
from recommendiq import reports, service
from recommendiq.data import LOADERS, load, validate_upload

warnings.simplefilter("ignore")
st.set_page_config(page_title="RecommendIQ", page_icon="🎯", layout="wide")

MODEL_LABELS = {"hybrid": "Hybrid", "ease": "Collaborative (EASE)", "item_knn": "Collaborative (item k-NN)",
                "content": "Content-based", "popularity": "Most popular", "random": "Random"}


@st.cache_resource(show_spinner="Training models...")
def models_for(key: str):
    return service.fitted(key)


@st.cache_data(show_spinner="Evaluating models...")
def evaluation_for(key: str):
    return service.evaluation(key)


def recs_table(recs: pd.DataFrame, show_shares: bool = True):
    df = recs[["rank", "title", "category", "why"]].copy()
    df["why"] = df["why"].str.replace("people with a history like yours went on to choose it", "people like you chose it", regex=False)
    if show_shares and recs["shares"].notna().any():
        df["mix (content / collaborative / popularity)"] = recs["shares"].map(
            lambda s: f"{s['content']:.0%} / {s['collaborative']:.0%} / {s['popularity']:.0%}" if isinstance(s, dict) else "")
    st.dataframe(df, hide_index=True, use_container_width=True,
                 column_config={"why": st.column_config.TextColumn("why", width="large"), "rank": st.column_config.NumberColumn(width="small")})


st.title("🎯 RecommendIQ: explainable recommendation engine")
key = st.sidebar.radio("Catalog", list(LOADERS), format_func=lambda k: load(k).name)
ds = load(key)
if ds.is_synthetic:
    st.warning(f"**{ds.name}** is SYNTHETIC: made-up items and simulated people with known tastes, used to test the models. "
               "Switch to Books for real data.", icon="🧪")
else:
    st.success(f"**{ds.name}**: real ratings. {ds.source}. Licence {ds.licence}.", icon="✅")
models = models_for(key)
users = np.sort(ds.interactions["user_id"].unique())

tabs = st.tabs(["Recommend for a user", "New visitor", "Similar items", "Compare models", "Evaluation",
                "Catalog & data", "Your data"])

# ---------- Recommend for a user ----------
with tabs[0]:
    c = st.columns([1, 1, 1, 1])
    uid = c[0].selectbox("User", users[:500], index=6)
    model = c[1].selectbox("Model", list(MODEL_LABELS)[:-1], format_func=MODEL_LABELS.get)
    n = c[2].slider("How many", 5, 20, 10)
    div = c[3].slider("Variety", 0.0, 0.9, 0.0, 0.1, help="0 = most relevant first; higher values trade relevance for variety (MMR).")
    cats = sorted(ds.items["category"].dropna().astype(str).unique())
    excl = st.multiselect("Never show these categories", cats)
    hist = service.user_history(ds, uid)
    labels = ds.rating_labels or {}
    h = hist.tail(12).iloc[::-1][["title", "category", "rating"]].copy()
    h["rating"] = h["rating"].map(lambda r: labels.get(int(r), f"{r:g} ★"))
    with st.expander(f"Recent history of user {uid} ({len(hist)} items in total)", expanded=False):
        st.dataframe(h, hide_index=True, use_container_width=True)
    st.markdown("**Recommended**")
    recs = service.recommend(ds, models, hist["item_id"].tolist(), hist["rating"].tolist(), n=n, model=model,
                             diversity=div, exclude_categories=excl)
    recs_table(recs)
    if ds.true_tastes is not None:
        tt = ds.true_tastes.set_index("user_id").loc[uid]
        st.caption(f"Known true taste of this simulated person: {', '.join(f'{k} = {v}' for k, v in tt.items())}. "
                   f"{(recs['category'] == tt.iloc[0]).mean():.0%} of these recommendations are in that favourite category.")

# ---------- New visitor ----------
with tabs[1]:
    st.markdown("Pick a few items you like. With no history at all, a recommender has to start from content and popularity: "
                "this is the cold-start problem.")
    q = st.text_input("Search the catalog", value="tolkien" if key == "books" else "")
    found = service.search_items(ds, q, 30)
    default = found["item_id"].head(2).tolist()
    picks = st.multiselect("Items you like", ds.items["item_id"].tolist(), default=default, format_func=ds.title)
    cols = st.columns(3)
    for col, m in zip(cols, ["hybrid", "content", "ease"], strict=True):
        col.markdown(f"**{MODEL_LABELS[m]}**")
        r = service.recommend(ds, models, picks, n=8, model=m)
        col.dataframe(r[["title", "category"]], hide_index=True, use_container_width=True)
    if picks:
        st.markdown("**Why the hybrid picked its first three**")
        for _, row in service.recommend(ds, models, picks, n=3, model="hybrid").iterrows():
            st.write(f"- **{row['title']}**: {row['why']}")

# ---------- Similar items ----------
with tabs[2]:
    item = st.selectbox("Item", ds.items["item_id"].tolist(), format_func=ds.title)
    method = st.radio("Similar by", ["both", "content", "collaborative"], horizontal=True,
                      format_func={"both": "both", "content": "description and tags", "collaborative": "the same people chose them"}.get)
    sim = service.similar_items(ds, models, item, 12, method)
    st.dataframe(sim.style.format({"content_similarity": "{:.2f}", "co_interaction_similarity": "{:.2f}"}),
                 hide_index=True, use_container_width=True)
    st.caption("Content similarity: cosine of TF-IDF vectors of title, authors/brand and tags. Co-interaction similarity: "
               "cosine of the items' user vectors (who interacted with both). The two often disagree, which is why the hybrid uses both.")

# ---------- Compare models ----------
with tabs[3]:
    uid2 = st.selectbox("User", users[:500], index=10, key="cmp_user")
    hist2 = service.user_history(ds, uid2)
    cols = st.columns(4)
    for col, m in zip(cols, ["hybrid", "ease", "content", "popularity"], strict=True):
        col.markdown(f"**{MODEL_LABELS[m]}**")
        r = service.recommend(ds, models, hist2["item_id"].tolist(), hist2["rating"].tolist(), n=8, model=m)
        col.dataframe(r[["title"]], hide_index=True, use_container_width=True)
    st.caption("Popularity gives everyone the same list; content stays close to what the user already likes; "
               "collaborative models find what similar people chose next.")

# ---------- Evaluation ----------
with tabs[4]:
    res, info = evaluation_for(key)
    k = info["k"]
    st.markdown(f"**Time-ordered hold-out.** For each person, the latest 20% of their interactions are hidden; models learn "
                f"from the rest and must rank the hidden items they liked. {info['users']:,} people scored, top {k}. "
                "Hybrid weights and the EASE setting were tuned on a validation split taken from the training part only.")
    show = res.drop(columns=["model"]).set_index("label")
    st.dataframe(show.style.format({c: "{:.3f}" for c in show.columns if c != "users_scored"}).highlight_max(
        subset=[f"ndcg@{k}", f"recall@{k}"], color="#c6efce"), use_container_width=True)
    left, right = st.columns(2)
    fig = px.bar(res, x="label", y=f"ndcg@{k}", title=f"NDCG@{k} (higher is better)", text_auto=".3f")
    fig.update_layout(xaxis_title=None)
    left.plotly_chart(fig, use_container_width=True)
    cs = info["cold_start"].assign(label=lambda d: d["model"].map(MODEL_LABELS))
    fig = px.bar(cs, x="label", y=f"ndcg@{k}", title="Cold start: only 3 known interactions per person", text_auto=".3f")
    fig.update_layout(xaxis_title=None)
    right.plotly_chart(fig, use_container_width=True)
    t = info["tuned"]
    st.write(f"Tuned hybrid weights (content, collaborative, popularity): **{t['weights']}** for people with more than 5 "
             f"interactions, **{t['cold_weights']}** for shorter histories. EASE regularisation: {t.get('ease_lambda')}.")
    st.caption("Coverage = share of the catalog that appears in anyone's top list. Novelty = how unpopular the recommended items are "
               "(bits). Diversity = 1 - average similarity between items in the same list. Random is a floor, not a contender.")
    if ds.true_tastes is not None:
        st.markdown("**Do the models recover the known tastes?** (share of top-10 in each simulated person's true favourite category)")
        rows = [{"model": MODEL_LABELS[m], "share in true favourite category": E.taste_recovery(ds, models[m])}
                for m in ("popularity", "content", "ease", "hybrid")]
        st.dataframe(pd.DataFrame(rows).style.format({"share in true favourite category": "{:.0%}"}), hide_index=True)

# ---------- Catalog & data ----------
with tabs[5]:
    i = ds.interactions
    c = st.columns(4)
    c[0].metric("Items", f"{ds.n_items:,}")
    c[1].metric("People", f"{i['user_id'].nunique():,}")
    c[2].metric("Interactions", f"{len(i):,}")
    c[3].metric("Matrix filled", f"{len(i) / (ds.n_items * i['user_id'].nunique()):.2%}")
    left, right = st.columns(2)
    pop = i["item_id"].value_counts().reset_index(drop=True)
    fig = px.area(x=np.arange(1, len(pop) + 1), y=pop.to_numpy(), title="Long tail: interactions per item, most popular first")
    fig.update_layout(xaxis_title="item rank", yaxis_title="interactions")
    left.plotly_chart(fig, use_container_width=True)
    rc = i["rating"].map(lambda r: (ds.rating_labels or {}).get(int(r), f"{r:g} ★")).value_counts().reset_index()
    fig = px.bar(rc, x="rating", y="count", title="Feedback types")
    right.plotly_chart(fig, use_container_width=True)
    st.dataframe(ds.items.drop(columns=["text"]).head(50), hide_index=True, use_container_width=True)
    st.download_button("Download the evaluation report (Excel)", reports.excel_report((key,)), f"recommendiq_{key}.xlsx")

# ---------- Your data ----------
with tabs[6]:
    st.markdown("Upload an **items** CSV (`item_id, title`, optional `category, tags, description`) and an **interactions** CSV "
                "(`user_id, item_id`, optional `rating, timestamp`).")
    a, b = st.columns(2)
    fi = a.file_uploader("Items CSV", type=["csv"])
    fx = b.file_uploader("Interactions CSV", type=["csv"])
    thr = st.number_input("Ratings at or above this count as 'liked'", value=4.0)
    if fi and fx:
        try:
            uds, notes = validate_upload(pd.read_csv(fi), pd.read_csv(fx), thr)
            for note in notes:
                st.info(note)
            with st.spinner("Evaluating on your data..."):
                ures, uinfo = E.evaluate(uds, max_users=1000)
            st.dataframe(ures.drop(columns=["model"]).set_index("label").round(3), use_container_width=True)
            um = service.fit_upload(uds)
            uu = st.selectbox("Recommend for user", np.sort(uds.interactions["user_id"].unique())[:500])
            uh = service.user_history(uds, uu)
            recs_table(service.recommend(uds, um, uh["item_id"].tolist(), uh["rating"].tolist(), n=10))
        except ValueError as err:
            st.error(str(err))
