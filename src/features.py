"""Step 3: feature engineering.

Leakage rule: a row for date t may only use information from t - HORIZON or
earlier. That is exactly what we would know when forecasting HORIZON days
ahead, so we never need to feed predictions back in as inputs.
"""
import pandas as pd

from . import config

KEYS = ["store", "item"]
CALENDAR_FEATURES = ["dow", "month", "day_of_month", "week_of_year", "year", "is_weekend"]


def lag_feature_names(lags=config.LAGS, windows=config.WINDOWS) -> list[str]:
    return [f"lag_{n}" for n in lags] + [f"roll_mean_{w}" for w in windows] + ["roll_std_28"]


def feature_columns(lags=config.LAGS, windows=config.WINDOWS) -> list[str]:
    return KEYS + CALENDAR_FEATURES + lag_feature_names(lags, windows)


def make_features(
    df: pd.DataFrame,
    horizon: int = config.HORIZON,
    lags=config.LAGS,
    windows=config.WINDOWS,
) -> pd.DataFrame:
    """Add calendar, lag and rolling features. Input must be a complete daily grid."""
    if min(lags) < horizon:
        raise ValueError(f"every lag must be >= horizon ({horizon}) to avoid leakage")

    df = df.sort_values(KEYS + ["date"]).reset_index(drop=True)
    d = df["date"].dt
    df["dow"] = d.dayofweek.astype("int8")
    df["month"] = d.month.astype("int8")
    df["day_of_month"] = d.day.astype("int8")
    df["week_of_year"] = d.isocalendar().week.astype("int8").to_numpy()
    df["year"] = d.year.astype("int16")
    df["is_weekend"] = (df["dow"] >= 5).astype("int8")

    by_series = df.groupby(KEYS)["sales"]
    for n in lags:
        df[f"lag_{n}"] = by_series.shift(n)

    # Shift first, then roll: the window ends at t - horizon, never later.
    shifted = by_series.shift(horizon)
    grouped = shifted.groupby([df["store"], df["item"]])
    for w in windows:
        df[f"roll_mean_{w}"] = grouped.transform(lambda s, w=w: s.rolling(w, min_periods=w).mean())
    df["roll_std_28"] = grouped.transform(lambda s: s.rolling(28, min_periods=28).std())

    return df


def drop_incomplete(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the first ~year of each series where long lags do not exist yet."""
    return df.dropna(subset=lag_feature_names()).reset_index(drop=True)
