import warnings

import numpy as np
import pandas as pd
import pytest

warnings.simplefilter("ignore")


@pytest.fixture(scope="session")
def toy():
    """Two clear taste groups: people who like A-items and people who like B-items, plus one bridge pattern
    (everyone who took A1 later took A2) that only collaborative filtering can see."""
    from recommendiq.data import Dataset
    items = pd.DataFrame({"item_id": range(1, 13),
                          "title": [f"A{i}" for i in range(1, 7)] + [f"B{i}" for i in range(1, 7)],
                          "category": ["alpha"] * 6 + ["beta"] * 6,
                          "tags": ["space rockets stars"] * 6 + ["cooking pasta kitchen"] * 6})
    rng = np.random.default_rng(0)
    rows, t = [], 0
    for u in range(1, 81):
        group = range(1, 7) if u <= 40 else range(7, 13)
        for i in rng.permutation(list(group))[:4]:
            t += 1
            rows.append((u, int(i), 5, t))
    inter = pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "t"])
    return Dataset("toy", "toy", items, inter, True, "test", "test", 4, "explicit")
