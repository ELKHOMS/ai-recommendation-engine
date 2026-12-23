"""Paths and source URLs."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SAMPLE_DIR = DATA_DIR / "sample"
RAW_DIR = DATA_DIR / "raw"
DB_URL = os.environ.get("RECOMMENDIQ_DB", f"sqlite:///{(DATA_DIR / 'recommendiq.db').as_posix()}")

GOODBOOKS_BASE = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/"
GOODBOOKS_FILES = ["ratings.csv", "books.csv", "book_tags.csv", "tags.csv"]
