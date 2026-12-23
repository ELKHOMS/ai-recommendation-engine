"""Command line: python -m recommendiq <command>"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import pandas as pd


def main(argv: list[str] | None = None) -> None:
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser(prog="recommendiq")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare-data", help="Download goodbooks-10k and rebuild the books sample")
    sub.add_parser("datasets", help="List the demo datasets")
    e = sub.add_parser("evaluate", help="Compare all models on a time-ordered hold-out")
    e.add_argument("dataset")
    r = sub.add_parser("recommend", help="Recommendations for a user, with explanations")
    r.add_argument("dataset")
    r.add_argument("user_id", type=int)
    r.add_argument("--model", default="hybrid")
    r.add_argument("-n", type=int, default=10)
    r.add_argument("--diversity", type=float, default=0.0)
    s = sub.add_parser("similar", help="Items similar to one item")
    s.add_argument("dataset")
    s.add_argument("item_id", type=int)
    sub.add_parser("precompute", help="Cache evaluation results used by the dashboard")
    rep = sub.add_parser("report", help="Excel evaluation report")
    rep.add_argument("--out", type=Path, default=Path("reports"))
    sub.add_parser("load-db", help="Store items and interactions in the database")
    args = ap.parse_args(argv)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 90)

    from recommendiq import data, service

    if args.cmd == "prepare-data":
        from recommendiq import prepare
        prepare.download()
        print(prepare.build_books_sample())
    elif args.cmd == "datasets":
        for k in data.LOADERS:
            ds = data.load(k)
            tag = "SYNTHETIC" if ds.is_synthetic else "real"
            print(f"{k:9} {tag:9} {ds.n_items:5} items {ds.interactions['user_id'].nunique():6} users "
                  f"{len(ds.interactions):7} interactions  {ds.source} ({ds.licence})")
    elif args.cmd == "evaluate":
        from recommendiq import evaluate
        res, info = evaluate.evaluate(data.load(args.dataset))
        print(f"Time-ordered hold-out, {info['users']} users, k={info['k']}. Hybrid weights {info['tuned']['weights']}")
        print(res.drop(columns=["label"]).round(3).to_string(index=False))
        print("\nCold start (only 3 known interactions):")
        print(info["cold_start"].round(3).to_string(index=False))
    elif args.cmd == "recommend":
        ds = data.load(args.dataset)
        recs = service.recommend_for_user(ds, service.fitted(args.dataset), args.user_id, n=args.n, model=args.model,
                                          diversity=args.diversity)
        print(f"Last items of user {args.user_id}:")
        print(service.user_history(ds, args.user_id).tail(5)[["title", "rating"]].to_string(index=False))
        print("\nRecommended:")
        print(recs[["rank", "title", "why"]].to_string(index=False))
    elif args.cmd == "similar":
        ds = data.load(args.dataset)
        print(f"Similar to: {ds.title(args.item_id)}")
        print(service.similar_items(ds, service.fitted(args.dataset), args.item_id).round(3).to_string(index=False))
    elif args.cmd == "precompute":
        service.precompute()
        print(f"Wrote {service.CACHE}")
    elif args.cmd == "report":
        from recommendiq import reports
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "recommendiq_evaluation.xlsx").write_bytes(reports.excel_report())
        print(f"Wrote {args.out / 'recommendiq_evaluation.xlsx'}")
    elif args.cmd == "load-db":
        from recommendiq import db
        from recommendiq.config import DB_URL
        eng = db.make_engine(DB_URL)
        for k in data.LOADERS:
            db.load_dataset(eng, data.load(k))
        print(db.query(eng, db.TOP_BY_CATEGORY_SQL, ds="books", thr=4).head(15).to_string(index=False))
