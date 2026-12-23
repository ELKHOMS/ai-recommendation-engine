"""Excel evaluation report."""

from __future__ import annotations

import io

import pandas as pd

from recommendiq import service
from recommendiq.data import LOADERS, load


def excel_report(keys=tuple(LOADERS)) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        about = []
        for k in keys:
            ds = load(k)
            about.append({"dataset": k, "name": ds.name, "real_or_synthetic": "SYNTHETIC" if ds.is_synthetic else "real",
                          "source": ds.source, "licence": ds.licence, "items": ds.n_items,
                          "users": ds.interactions["user_id"].nunique(), "interactions": len(ds.interactions)})
        pd.DataFrame(about).to_excel(xw, sheet_name="Datasets", index=False)
        for k in keys:
            res, info = service.evaluation(k)
            res.to_excel(xw, sheet_name=f"{k} models"[:31], index=False)
            info["cold_start"].to_excel(xw, sheet_name=f"{k} cold start"[:31], index=False)
            pd.DataFrame([{k2: str(v) for k2, v in info["tuned"].items()}]).to_excel(xw, sheet_name=f"{k} tuning"[:31], index=False)
    return buf.getvalue()
