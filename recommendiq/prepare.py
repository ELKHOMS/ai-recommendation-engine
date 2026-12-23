"""Build the shipped books sample from goodbooks-10k (CC BY-SA 4.0).

The full dataset has 6 million ratings. The sample keeps the 2,000 most-rated books and 6,000 randomly chosen
readers with at least 40 ratings of those books (seed 42), in the source's time order, so the app and the tests
run in seconds. The sample is a derivative of goodbooks-10k and is shared under the same licence.
"""

from __future__ import annotations

import logging
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from recommendiq.config import GOODBOOKS_BASE, GOODBOOKS_FILES, RAW_DIR, SAMPLE_DIR

log = logging.getLogger(__name__)

# shelves that say how people store a book, not what it is about
GENERIC = re.compile(r"(?:to-?read|currently|favou?rite|owned|own|books?-i|library|kindle|ebook|audio|default|wish|"
                     r"maybe|did-not|dnf|re-?read|borrowed|buy|^read|-read$|series|book-club|my-|i-own|shelf|"
                     r"^\d|20\d\d|19\d\d|abandoned|have|tbr|on-hold|unfinished|all-time|5-star|4-star|stars|faves|"
                     r"must|loved|recommended|e-book|kobo|nook|paperback|hardcover|calibre|bookclub|school|book-)")


def download(dest: Path = RAW_DIR) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for f in GOODBOOKS_FILES:
        with urllib.request.urlopen(GOODBOOKS_BASE + f, timeout=600) as r:
            (dest / f).write_bytes(r.read())
        log.info("downloaded %s", f)


def clean_tags(book_tags: pd.DataFrame, tags: pd.DataFrame, per_book: int = 8) -> pd.Series:
    bt = book_tags.merge(tags, on="tag_id")
    bt["tag_name"] = bt["tag_name"].str.lower().str.strip()
    bt = bt[~bt["tag_name"].str.contains(GENERIC) & (bt["tag_name"].str.len() > 2)]
    bt = bt.sort_values(["goodreads_book_id", "count"], ascending=[True, False])
    return bt.groupby("goodreads_book_id")["tag_name"].apply(lambda s: " ".join(s.head(per_book)))


def build_books_sample(raw: Path = RAW_DIR, out: Path = SAMPLE_DIR, n_books: int = 2000, n_users: int = 6000,
                       min_ratings: int = 40, seed: int = 42) -> dict:
    r = pd.read_csv(raw / "ratings.csv")
    r["t"] = np.arange(len(r))  # the source file is sorted by time
    top = r["book_id"].value_counts().head(n_books).index
    s = r[r["book_id"].isin(top)]
    uc = s["user_id"].value_counts()
    elig = uc[uc >= min_ratings].index.to_numpy()
    users = np.random.default_rng(seed).choice(elig, min(n_users, len(elig)), replace=False)
    s = s[s["user_id"].isin(users)].rename(columns={"book_id": "item_id"})
    books = pd.read_csv(raw / "books.csv")
    books = books[books["book_id"].isin(top)].copy()
    tags = clean_tags(pd.read_csv(raw / "book_tags.csv"), pd.read_csv(raw / "tags.csv"))
    books["tags"] = books["goodreads_book_id"].map(tags).fillna("")
    items = pd.DataFrame({
        "item_id": books["book_id"], "title": books["title"], "authors": books["authors"],
        "year": books["original_publication_year"].round().astype("Int64"), "category": books["tags"].str.split().str[0].fillna(""),
        "tags": books["tags"], "avg_rating_goodreads": books["average_rating"], "goodreads_book_id": books["goodreads_book_id"],
    })
    out.mkdir(parents=True, exist_ok=True)
    s[["user_id", "item_id", "rating", "t"]].to_csv(out / "books_interactions.csv.gz", index=False)
    items.to_csv(out / "books_items.csv", index=False)
    return {"ratings": len(s), "users": s["user_id"].nunique(), "books": len(items)}
