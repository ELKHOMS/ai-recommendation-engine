# Sample data

| File | What | Real or synthetic | Licence |
|---|---|---|---|
| `books_interactions.csv.gz` | 483,096 ratings (1-5) by 6,000 readers on 2,000 books, in the source's time order (`t`) | Real, a sample of goodbooks-10k | CC BY-SA 4.0 |
| `books_items.csv` | Title, authors, year, Goodreads average and the top user shelves (tags) of those 2,000 books | Real, from goodbooks-10k | CC BY-SA 4.0 |

goodbooks-10k: Zygmunt Zając, https://github.com/zygmuntz/goodbooks-10k, CC BY-SA 4.0. The sample keeps the 2,000
most-rated books and 6,000 readers chosen at random (seed 42) among those with at least 40 ratings of them; generic
shelves such as "to-read" or "favorites" are removed from the tags. Rebuild with `python -m recommendiq prepare-data`.
As a derivative of a CC BY-SA work, these two files are shared under CC BY-SA 4.0 (the code is MIT).

The courses and products catalogs are generated in code (`recommendiq/synthetic.py`) and are synthetic.
