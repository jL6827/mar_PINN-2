#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collect the automatically selected good field-plot dates from every run."""
import os
from pathlib import Path
import pandas as pd

rows = []
for p in Path("outputs").rglob("field_good_dates.csv"):
    try:
        d = pd.read_csv(p)
    except Exception:
        continue
    d = d[d.get("selected", False) == True].copy()
    if len(d) == 0:
        continue
    run = str(p.parent.parent.relative_to("outputs"))
    for _, r in d.iterrows():
        rows.append({
            "run": run, "date": r["date"], "n": r.get("n"),
            "R2_u": r.get("R2_u"), "R2_v": r.get("R2_v"),
            "vector_MAE": r.get("vector_MAE"), "score": r.get("score"),
        })
out = pd.DataFrame(rows).sort_values(["run", "date"])
out.to_csv(os.path.join("outputs", "good_field_dates_summary.csv"), index=False)
print(out.to_string(index=False))
