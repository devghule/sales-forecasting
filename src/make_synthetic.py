"""Generate a fake dataset with the same columns as the Kaggle train.csv.

ONLY for testing the pipeline. Numbers produced from this data mean nothing.
Usage: python -m src.make_synthetic --out data/synthetic.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_synthetic(n_stores=10, n_items=50, start="2013-01-01", years=5, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, periods=int(365.25 * years), freq="D")
    t = np.arange(len(days))

    weekly = np.array([0.8, 0.85, 0.9, 0.95, 1.1, 1.3, 1.2])[days.dayofweek]
    yearly = 1 + 0.25 * np.sin(2 * np.pi * (days.dayofyear - 80) / 365.25)
    trend = 1 + 0.0002 * t

    frames = []
    for store in range(1, n_stores + 1):
        store_level = rng.uniform(0.7, 1.4)
        for item in range(1, n_items + 1):
            base = rng.uniform(8, 60) * store_level
            lam = base * weekly * yearly * trend
            sales = rng.poisson(lam)
            frames.append(
                pd.DataFrame({"date": days, "store": store, "item": item, "sales": sales})
            )
    df = pd.concat(frames, ignore_index=True)
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic.csv")
    ap.add_argument("--stores", type=int, default=10)
    ap.add_argument("--items", type=int, default=50)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    make_synthetic(args.stores, args.items).to_csv(out, index=False)
    print(f"wrote {out}")
