# Architecture

```
 goodbooks-10k (GitHub) ──► prepare.build_books_sample ──► data/sample/books_*.csv
 synthetic.courses / synthetic.products (seeded, with true tastes)
                    │
                    ▼
 data.Dataset  (items, interactions, real/synthetic flag, licence, "liked" threshold)
        │
        ├── data.time_split ──► train / test (latest 20% per person)
        │
        ├── models: Random · Popularity · Content (TF-IDF) · ItemKNN · EASE · Hybrid
        │
        ├── evaluate: tune_hybrid (validation inside train) ─► evaluate (test) ─► cold start ─► taste recovery
        │
        └── service: fitted models per catalog ─► recommend / similar / MMR variety / explanations
                         │
            app.py (Streamlit) · api.py (FastAPI) · cli.py · reports.py · db.py (served + feedback)
```

## Models

| Model | Score for item i, user u | Explanation |
|---|---|---|
| Popularity | Bayesian-smoothed share of "liked" interactions × log(count) | "popular: N people interacted with it" |
| Content | cosine(profile_u, tfidf_i), profile = weighted mean of the user's item vectors (liked 1.0, touched 0.3) | top shared terms and the closest history items |
| Item k-NN | Σ_j x_uj · S_ji, S = cosine between item columns, 50 neighbours kept | the two history items with the largest S_ji |
| EASE | Σ_j x_uj · B_ji with B = I − P·diagMat(1/diag(P)), P = (XᵀX + λI)⁻¹, diag(B) = 0 | the two history items with the largest B_ji |
| Hybrid | w_c·ĉ + w_e·ê + w_p·p̂, each component min-max scaled per user over unseen items | the dominant component's explanation and the mix |

## Evaluation protocol

1. **Split by time, per person.** The latest 20% of each person's interactions are the test set (at least one, and only for
   people with three or more earlier interactions). Nothing from the test period is used for training or tuning.
2. **Tune on validation.** Inside the training part, the same split is repeated; hybrid weights (grid over the simplex,
   step 0.1) and EASE λ ∈ {50, 200, 500, 1000} are chosen there by NDCG@10. Cold-start weights are tuned on people cut
   to their first three interactions.
3. **Score.** Relevant = test items rated at or above the catalog's "liked" threshold (books 4★, courses 4★, products purchase).
   Items the user already has are never recommended.
4. **Beyond accuracy.** Coverage (share of catalog ever recommended), novelty (mean −log₂ popularity) and intra-list
   diversity (1 − mean pairwise TF-IDF cosine).

## Design choices

- **EASE over matrix factorisation** for these catalog sizes: no training loop, one regularisation parameter, strong
  published accuracy, and its item-item weights give direct explanations.
- **Rank-scale mixing.** Component scores live on different scales, so the hybrid rescales each to 0-1 per user before mixing.
- **Variety as a separate step.** MMR re-ranks the top 5×n candidates, so variety never pulls in irrelevant items.
- **Cached evaluation.** The dashboard loads evaluation results from `data/precomputed/`, keyed by a fingerprint of the
  data; any other data is evaluated fresh.
