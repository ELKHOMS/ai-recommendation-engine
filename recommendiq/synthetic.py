"""Two SYNTHETIC demo catalogs with known tastes: online courses and e-commerce products.

They are made up (fictional providers and brands), labelled as synthetic everywhere, and exist because they let
us check something real data cannot: each simulated person has a known taste profile, so we can see whether
a recommender recovers it. They also contain patterns only collaborative filtering can find (course paths,
products bought together), so content-based and collaborative models genuinely differ.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TOPICS = ["python", "sql", "statistics", "machine-learning", "deep-learning", "data-visualization", "excel", "cloud",
          "web-development", "cybersecurity", "product-management", "marketing", "finance", "design", "leadership"]
RELATED = {"python": ["machine-learning", "data-visualization"], "sql": ["excel", "data-visualization"],
           "statistics": ["machine-learning", "finance"], "machine-learning": ["deep-learning", "python"],
           "deep-learning": ["machine-learning", "cloud"], "data-visualization": ["excel", "design"],
           "excel": ["finance", "sql"], "cloud": ["cybersecurity", "web-development"], "web-development": ["design", "cloud"],
           "cybersecurity": ["cloud"], "product-management": ["leadership", "design"], "marketing": ["design", "data-visualization"],
           "finance": ["excel", "statistics"], "design": ["web-development", "marketing"], "leadership": ["product-management"]}
LEVELS = ["beginner", "intermediate", "advanced"]
NICE = {"python": "Python", "sql": "SQL", "statistics": "Statistics", "machine-learning": "Machine Learning",
        "deep-learning": "Deep Learning", "data-visualization": "Data Visualization", "excel": "Excel", "cloud": "Cloud Computing",
        "web-development": "Web Development", "cybersecurity": "Cybersecurity", "product-management": "Product Management",
        "marketing": "Marketing", "finance": "Finance", "design": "UX Design", "leadership": "Leadership"}
PROVIDERS = ["Northwind Academy", "Bluefield Learning", "Open Harbor", "Cedar Institute", "Lumen School"]
COURSE_WORDS = {
    "beginner": ["Introduction to", "Foundations of", "Getting Started with", "Basics of"],
    "intermediate": ["Practical", "Applied", "Hands-on", "Working with"],
    "advanced": ["Advanced", "Mastering", "Expert", "Deep Dive into"],
}


def courses(n_courses: int = 300, n_learners: int = 4000, seed: int = 3) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns items, interactions (rating 1-5 for finished courses, 0 = enrolled only), and the true learner tastes."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_courses):
        topic = TOPICS[i % len(TOPICS)]
        level = LEVELS[(i // len(TOPICS)) % 3]
        second = rng.choice(RELATED[topic])
        title = f"{rng.choice(COURSE_WORDS[level])} {NICE[topic]}"
        if rng.random() < 0.5:
            title += f" for {NICE[second]}"
        hours = int(rng.choice([4, 6, 8, 12, 20, 30]) * (1 + LEVELS.index(level) * 0.5))
        rows.append({"item_id": i + 1, "title": f"{title} ({i + 1})", "category": topic, "level": level,
                     "secondary_topic": second, "provider": rng.choice(PROVIDERS), "hours": hours,
                     "tags": f"{topic} {second} {level}",
                     "description": f"A {level} course on {topic.replace('-', ' ')} with applications in "
                                    f"{second.replace('-', ' ')}. About {hours} hours of video and exercises."})
    items = pd.DataFrame(rows)
    T = len(TOPICS)
    topic_idx = items["category"].map(TOPICS.index).to_numpy()
    sec_idx = items["secondary_topic"].map(TOPICS.index).to_numpy()
    lvl = items["level"].map(LEVELS.index).to_numpy()
    quality = rng.normal(0, 0.6, n_courses)  # some courses are simply better
    inter, tastes = [], []
    t = 0
    for u in range(1, n_learners + 1):
        interest = rng.dirichlet(np.full(T, 0.15))
        skill = rng.choice(3, p=[0.5, 0.35, 0.15])
        tastes.append({"user_id": u, "top_topic": TOPICS[int(interest.argmax())], "start_level": LEVELS[skill]})
        n = int(rng.integers(5, 25))
        taken: set[int] = set()
        for _ in range(n):
            # learners move up a level once they have finished courses at their level
            done_levels = lvl[list(taken)] if taken else np.array([], dtype=int)
            cur = min(2, skill + int((done_levels >= skill).sum() >= 3))
            util = (4 * interest[topic_idx] + 1.5 * interest[sec_idx] - 1.2 * np.abs(lvl - cur) + 0.5 * quality
                    + rng.gumbel(0, 0.6, n_courses))
            util[list(taken)] = -np.inf
            c = int(util.argmax())
            taken.add(c)
            t += 1
            finished = rng.random() < 0.55 + 0.1 * quality[c]
            rating = int(np.clip(round(3.4 + 1.5 * interest[topic_idx[c]] / interest.max() + 0.6 * quality[c] + rng.normal(0, 0.6)), 1, 5)) if finished else 0
            inter.append({"user_id": u, "item_id": c + 1, "rating": rating, "t": t})
    return items, pd.DataFrame(inter), pd.DataFrame(tastes)


CATEGORIES = {
    "electronics": ["smartphone", "laptop", "headphones", "smartwatch", "tablet", "camera"],
    "accessories": ["phone case", "laptop sleeve", "charger", "screen protector", "camera bag", "memory card"],
    "kitchen": ["coffee maker", "blender", "knife set", "frying pan", "kettle", "air fryer"],
    "home": ["desk lamp", "office chair", "bed sheets", "storage box", "curtains", "plant pot"],
    "sports": ["running shoes", "yoga mat", "dumbbells", "water bottle", "fitness tracker", "backpack"],
    "beauty": ["face cream", "shampoo", "perfume", "hair dryer", "sunscreen", "lip balm"],
    "toys": ["building blocks", "puzzle", "board game", "toy car", "doll", "drawing set"],
    "books": ["cookbook", "novel", "travel guide", "kids book", "biography", "notebook"],
}
ACCESSORY_FOR = {"smartphone": ["phone case", "screen protector", "charger"], "laptop": ["laptop sleeve", "charger"],
                 "camera": ["camera bag", "memory card"], "running shoes": ["water bottle", "fitness tracker"],
                 "coffee maker": ["kettle"], "yoga mat": ["water bottle"]}
BRANDS = ["Arcadia", "Brightline", "Corvo", "Duneway", "Elmstone", "Fennick", "Glimmer", "Hollow Oak"]


def products(n_users: int = 5000, per_type: int = 6, seed: int = 5) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns items, interactions (rating: 1 = viewed, 2 = added to cart, 3 = bought), and true shopper tastes."""
    rng = np.random.default_rng(seed)
    rows = []
    iid = 0
    for cat, types in CATEGORIES.items():
        for ty in types:
            for k in range(per_type):
                iid += 1
                tier = ["budget", "mid-range", "premium"][k % 3]
                base = {"budget": 15, "mid-range": 45, "premium": 140}[tier] * (4 if cat == "electronics" else 1)
                brand = rng.choice(BRANDS)
                rows.append({"item_id": iid, "title": f"{brand} {ty.title()} {['Lite', 'Plus', 'Pro'][k % 3]} {k // 3 + 1}",
                             "category": cat, "product_type": ty, "brand": brand, "price_tier": tier,
                             "price": round(float(base * rng.uniform(0.8, 1.25)), 2),
                             "tags": f"{cat} {ty.replace(' ', '-')} {tier} {brand.lower().replace(' ', '-')}",
                             "description": f"{tier.title()} {ty} from {brand} in our {cat} range."})
    items = pd.DataFrame(rows)
    cats = list(CATEGORIES)
    cat_idx = items["category"].map(cats.index).to_numpy()
    tier_idx = items["price_tier"].map(["budget", "mid-range", "premium"].index).to_numpy()
    pop = rng.normal(0, 0.5, len(items))
    by_type = {ty: items.index[items["product_type"] == ty].to_numpy() for ty in items["product_type"].unique()}
    inter, tastes = [], []
    t = 0
    for u in range(1, n_users + 1):
        aff = rng.dirichlet(np.full(len(cats), 0.3))
        budget = rng.choice(3, p=[0.4, 0.4, 0.2])
        tastes.append({"user_id": u, "top_category": cats[int(aff.argmax())], "price_tier": ["budget", "mid-range", "premium"][budget]})
        seen: set[int] = set()
        for _ in range(int(rng.integers(4, 18))):
            util = 3 * aff[cat_idx] - 0.9 * np.abs(tier_idx - budget) + pop + rng.gumbel(0, 0.7, len(items))
            util[list(seen)] = -np.inf
            i = int(util.argmax())
            seen.add(i)
            t += 1
            ev = rng.choice([1, 2, 3], p=[0.55, 0.2, 0.25])
            inter.append({"user_id": u, "item_id": int(items.at[i, "item_id"]), "rating": int(ev), "t": t})
            # bought something with accessories: often buys a matching accessory next
            ty = items.at[i, "product_type"]
            if ev == 3 and ty in ACCESSORY_FOR and rng.random() < 0.7:
                cand = np.concatenate([by_type[a] for a in ACCESSORY_FOR[ty]])
                cand = [c for c in cand if c not in seen]
                if cand:
                    j = int(rng.choice(cand))
                    seen.add(j)
                    t += 1
                    inter.append({"user_id": u, "item_id": int(items.at[j, "item_id"]), "rating": 3, "t": t})
    return items, pd.DataFrame(inter), pd.DataFrame(tastes)
