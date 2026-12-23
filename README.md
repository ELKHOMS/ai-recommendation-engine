# RecommendIQ: Explainable Recommendation Engine

![tests](https://github.com/ELKHOMS/ai-recommendation-engine/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11%2B-blue)

A recommendation engine that suggests items from someone's history, says **why** each item was suggested, and proves
it works with an honest offline evaluation. It includes content-based filtering, two collaborative models (item-to-item
k-NN and EASE), a tuned hybrid, a cold-start path for new visitors, similar-item search, variety control, a feedback
database, a REST API and an interactive dashboard.

**Live demo:** https://elkhoms-recommender.streamlit.app

![Recommend for a user](docs/screenshots/01_recommend_for_a_user.png)

## Datasets

| Catalog | Data | Real or synthetic |
|---|---|---|
| **Books** | 483,096 ratings by 6,000 Goodreads readers on the 2,000 most-rated books, with titles, authors and shelves (a sample of **goodbooks-10k**, CC BY-SA 4.0) | **Real** |
| **Online courses** | 300 courses, 4,000 learners, 58,063 enrolments and ratings; learners move up levels and follow topic paths | **Synthetic**, labelled |
| **E-commerce products** | 288 products, 5,000 shoppers, 53,510 views, carts and purchases; accessories bought after devices | **Synthetic**, labelled |

The synthetic catalogs exist for one reason: every simulated person has a **known** favourite topic or category, so
the app can check whether a model recovers real taste rather than just popular items. They also contain patterns that only
collaborative filtering can see (course paths, "bought a camera, then a memory card"). The app shows a banner on every
synthetic catalog. You can also upload your own items and interactions.

## Results (books, real data)

Time-ordered hold-out: for each reader, the latest 20% of their ratings are hidden and the models must rank the hidden
books the reader rated 4 or 5. 2,000 readers scored, top 10. Hybrid weights and the EASE setting are tuned on a validation
split taken **from the training part only**.

| Model | Precision@10 | Recall@10 | NDCG@10 | Hit rate@10 | Catalog coverage |
|---|---|---|---|---|---|
| Random (floor) | 0.006 | 0.005 | 0.006 | 5.6% | 100% |
| Most popular | 0.041 | 0.038 | 0.045 | 24.1% | 2% |
| Content-based (TF-IDF) | 0.045 | 0.047 | 0.052 | 27.7% | 53% |
| Collaborative: item k-NN | 0.054 | 0.055 | 0.062 | 33.4% | 31% |
| Collaborative: EASE | 0.070 | 0.071 | 0.079 | **45.3%** | 58% |
| **Hybrid (0.3 content, 0.5 EASE, 0.2 popularity)** | **0.073** | **0.074** | **0.084** | 44.2% | 58% |

- The hybrid improves NDCG by 6% over EASE alone, and by 87% over "most popular", while covering 29 times more of
  the catalog than the popularity list.
- **Cold start** (only 3 known ratings per reader): the hybrid switches to cold-start weights tuned for short histories
  (mostly popularity, some content) and scores NDCG 0.030 against 0.022 for EASE.
- On the synthetic catalogs the hybrid ties the best collaborative model (courses NDCG 0.256 vs 0.260 for item k-NN;
  products 0.119 vs 0.125). That is reported as is: mixing in content does not always help.
- **Taste recovery** (synthetic, known tastes): share of a person's top 10 in their true favourite topic:
  courses 47% hybrid vs 3% popularity; products 49% hybrid vs 11% popularity.

## Features

| Area | What it does |
|---|---|
| Profiles and history | Each user's interactions in time order; ratings, enrolments, views, carts and purchases on one scale per catalog |
| Content-based | TF-IDF over title, authors/brand, tags and description; user profile from liked items (less weight for items only touched) |
| Collaborative | Item-to-item k-NN (cosine on who-chose-what) and EASE, a closed-form linear autoencoder (Steck, 2019) |
| Hybrid | Per-user rescaled mix of content, EASE and popularity; weights tuned on validation; separate weights for short histories |
| Cold start | A new visitor picks a few items and gets recommendations immediately; with nothing picked, a popularity list |
| Similarity | Similar items by description, by co-interaction, or both |
| Ranking | Never re-recommends what the user has; category exclusions and filters; variety control with Maximal Marginal Relevance |
| Explanations | Every item says why: the history items that drove it, the shared tags, or its popularity; the hybrid shows its mix |
| Evaluation | Time-ordered hold-out; precision, recall, NDCG, hit rate, MAP; coverage, novelty and list diversity; cold-start test; taste recovery |
| Feedback | SQL tables for served recommendations and likes/dislikes, like rate per model, top items per category (window function) |
| Your data | Upload items and interactions CSVs; validation with plain messages; evaluation and recommendations on your data |
| Interfaces | Streamlit dashboard (7 tabs), FastAPI (6 endpoints), CLI, Excel evaluation report |

## Screenshots

| | |
|---|---|
| ![New visitor](docs/screenshots/02_new_visitor.png) | ![Similar items](docs/screenshots/03_similar_items.png) |
| ![Compare models](docs/screenshots/04_compare_models.png) | ![Evaluation](docs/screenshots/05_evaluation.png) |

## Install

```bash
git clone https://github.com/ELKHOMS/ai-recommendation-engine.git
cd ai-recommendation-engine
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.11 or newer. No API keys or secrets are needed.

## Usage

```bash
python -m recommendiq datasets                    # the three catalogs, real or synthetic
python -m recommendiq evaluate books              # compare all models (about 15 s)
python -m recommendiq recommend books 103         # a reader's recent books and the recommendations, with reasons
python -m recommendiq recommend courses 7 --model content --diversity 0.5
python -m recommendiq similar books 2             # books like Harry Potter #1
python -m recommendiq report --out reports        # Excel evaluation report
python -m recommendiq load-db                     # SQLite (set RECOMMENDIQ_DB for another database)
python -m recommendiq precompute                  # cache evaluation results for the dashboard
python -m recommendiq prepare-data                # re-download goodbooks-10k and rebuild the books sample

streamlit run app.py
uvicorn recommendiq.api:app --reload
#   GET  /datasets/{name}                                   GET /datasets/{name}/evaluation
#   GET  /datasets/{name}/users/{id}/recommendations        GET /datasets/{name}/items/{id}/similar
#   POST /datasets/{name}/recommendations  {"liked_item_ids": [1, 2], "n": 10}
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q          # 18 tests, about 10 seconds
ruff check .
```

The tests use a small hand-made catalog with two clear taste groups to check that every model stays in a user's group,
that EASE satisfies its closed-form conditions, that explanations name real history items, that the time split never
leaks the future, and the metrics against hand-computed values. On the real data they check the sample's provenance,
that learned models beat the baselines, that Harry Potter's neighbours are Harry Potter books, the feedback database,
the API and the report. CI also rebuilds the books sample from the original files and checks it matches the shipped copy.

## How it works

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Limitations

- Offline metrics measure how well a model predicts what people did next, not whether they would have liked something
  they never saw. An A/B test on live traffic is the real judge; the feedback tables are built for that.
- The books sample favours active readers (40+ ratings) and popular books; results on sparse, long-tail data will be lower.
- Goodreads shelves are user tags and noisy; the content model inherits that.
- The synthetic catalogs show the method and allow taste-recovery checks; their absolute scores say nothing about real shops or schools.
- All models are retrained in full; there is no incremental update for very large catalogs.

## Roadmap

- Sequence-aware models (next-item prediction) for course paths.
- Implicit-feedback matrix factorisation (ALS) for very large catalogs.
- Online A/B testing harness on top of the feedback tables.
- Business rules: stock, margins and freshness in the final ranking.

## Data credits

goodbooks-10k by Zygmunt Zając, https://github.com/zygmuntz/goodbooks-10k, CC BY-SA 4.0. The books sample in
`data/sample/` is a derivative and is shared under CC BY-SA 4.0. Code: MIT.
