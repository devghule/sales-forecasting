"""Step 2: data cleaning. Every fix is counted so the report can show it."""
import numpy as np
import pandas as pd

KEYS = ["store", "item"]


def clean_sales(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return (clean_df, report).

    Steps (and why):
      1. Drop rows with missing keys: we cannot place them on a time series.
      2. Drop duplicate (store, item, date) rows: they would double count sales.
      3. Negative sales -> missing: sales cannot be negative, so it is bad data.
      4. Reindex to a complete daily grid: lag features need contiguous days.
      5. Interpolate gaps inside a series: keeps the series continuous.
      6. Cap outliers at Q3 + 3*IQR per series: spikes would distort rolling means.
         We cap instead of dropping so the daily grid stays complete.
    """
    report: dict = {"rows_in": int(len(df))}
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce")

    before = len(df)
    df = df.dropna(subset=["date", "store", "item"])
    report["dropped_missing_keys"] = int(before - len(df))

    before = len(df)
    df = df.drop_duplicates(subset=KEYS + ["date"], keep="last")
    report["dropped_duplicates"] = int(before - len(df))

    neg = df["sales"] < 0
    report["negative_sales_set_missing"] = int(neg.sum())
    df.loc[neg, "sales"] = np.nan

    # Complete daily grid for every store/item that appears in the data.
    full_days = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    grid = pd.MultiIndex.from_product(
        [np.sort(df["store"].unique()), np.sort(df["item"].unique()), full_days],
        names=["store", "item", "date"],
    )
    df = df.set_index(["store", "item", "date"]).reindex(grid).reset_index()
    report["missing_values_before_fill"] = int(df["sales"].isna().sum())

    # Series with no data at all cannot be filled: drop them.
    has_data = df.groupby(KEYS)["sales"].transform(lambda s: s.notna().any())
    report["dropped_empty_series"] = int((~has_data).sum() // len(full_days))
    df = df[has_data].sort_values(KEYS + ["date"]).reset_index(drop=True)

    df["sales"] = df.groupby(KEYS)["sales"].transform(
        lambda s: s.interpolate(limit_direction="both")
    )

    q = df.groupby(KEYS)["sales"].quantile([0.25, 0.75]).unstack()
    q.columns = ["q1", "q3"]
    upper = (q["q3"] + 3 * (q["q3"] - q["q1"])).rename("upper").reset_index()
    df = df.merge(upper, on=KEYS, how="left")
    too_high = df["sales"] > df["upper"]
    report["outliers_capped"] = int(too_high.sum())
    df.loc[too_high, "sales"] = df.loc[too_high, "upper"]
    df = df.drop(columns="upper")

    df["store"] = df["store"].astype("int16")
    df["item"] = df["item"].astype("int16")
    df["sales"] = df["sales"].astype("float32")
    report["rows_out"] = int(len(df))
    return df, report
