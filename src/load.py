"""Step 1: load the raw CSV into SQLite and read it back for analysis."""
import sqlite3
from pathlib import Path

import pandas as pd

from . import config

REQUIRED_COLUMNS = ["date", "store", "item", "sales"]


def build_calendar(start: str, end: str) -> pd.DataFrame:
    """One row per day with calendar attributes (used for SQL JOINs)."""
    days = pd.date_range(start, end, freq="D")
    return pd.DataFrame(
        {
            "date": days.strftime("%Y-%m-%d"),
            "year": days.year,
            "month": days.month,
            "day": days.day,
            "dow": days.dayofweek,
            "dow_name": days.day_name(),
            "week": days.isocalendar().week.astype(int).to_numpy(),
            "is_weekend": (days.dayofweek >= 5).astype(int),
        }
    )


def load_csv_to_sqlite(csv_path: Path, db_path: Path, chunksize: int = 250_000) -> int:
    """Stream the CSV into a `sales` table, then add a `calendar` table and indexes.

    Chunked reading keeps memory low. Dates are stored as ISO text so SQLite
    string comparison and ordering work like date comparison.
    """
    csv_path, db_path = Path(csv_path), Path(db_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Download train.csv from the Kaggle competition "
            "'demand-forecasting-kernels-only' and place it in data/."
        )
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    total = 0
    with sqlite3.connect(db_path) as con:
        for chunk in pd.read_csv(csv_path, chunksize=chunksize):
            missing = [c for c in REQUIRED_COLUMNS if c not in chunk.columns]
            if missing:
                raise ValueError(f"CSV is missing columns: {missing}")
            chunk = chunk[REQUIRED_COLUMNS].copy()
            chunk["date"] = pd.to_datetime(chunk["date"]).dt.strftime("%Y-%m-%d")
            chunk.to_sql("sales", con, if_exists="append", index=False)
            total += len(chunk)

        lo, hi = con.execute("SELECT MIN(date), MAX(date) FROM sales").fetchone()
        build_calendar(lo, hi).to_sql("calendar", con, if_exists="replace", index=False)
        con.execute("CREATE INDEX idx_sales_series ON sales(store, item, date)")
        con.execute("CREATE INDEX idx_sales_date ON sales(date)")
        con.execute("CREATE UNIQUE INDEX idx_calendar_date ON calendar(date)")
    return total


def read_sales(db_path: Path) -> pd.DataFrame:
    """Read the sales table back as a DataFrame with a real datetime column."""
    with sqlite3.connect(db_path) as con:
        df = pd.read_sql_query("SELECT date, store, item, sales FROM sales", con)
    df["date"] = pd.to_datetime(df["date"])
    return df
