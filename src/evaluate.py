"""Step 5: metrics and time-based splitting."""
import numpy as np
import pandas as pd

from . import config


# ---- metrics ---------------------------------------------------------------
def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def smape(y, p) -> float:
    """Symmetric MAPE in %. Plain MAPE explodes when sales are 0; SMAPE stays bounded.
    (This is also the metric the original Kaggle competition used.)"""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    denom = np.abs(y) + np.abs(p)
    ratio = np.where(denom == 0, 0.0, 2 * np.abs(y - p) / np.where(denom == 0, 1, denom))
    return float(100 * ratio.mean())


def wape(y, p) -> float:
    """Weighted absolute % error: total absolute error / total sales. Easy to explain to a business."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return float(100 * np.abs(y - p).sum() / np.abs(y).sum())


def all_metrics(y, p) -> dict:
    return {"MAE": mae(y, p), "RMSE": rmse(y, p), "SMAPE": smape(y, p), "WAPE": wape(y, p)}


# ---- time-based splits -----------------------------------------------------
def holdout_split(df: pd.DataFrame, horizon: int = config.HORIZON):
    """Last `horizon` days = test set. Everything before = train.

    The test set is exactly one forecast window, so no test feature can peek at
    other test days (every lag is >= horizon).
    """
    cutoff = df["date"].max() - pd.Timedelta(days=horizon)
    return df[df["date"] <= cutoff], df[df["date"] > cutoff]


def rolling_origin_folds(train: pd.DataFrame, horizon: int = config.HORIZON, n_folds: int = config.N_CV_FOLDS):
    """Yield (fold_train, fold_val) pairs, oldest first.

    Fold k trains on everything up to an origin and validates on the next
    `horizon` days. Origins step back by `horizon` days from the end of train.
    """
    last = train["date"].max()
    folds = []
    for k in range(n_folds):
        origin = last - pd.Timedelta(days=horizon * (k + 1))
        end = origin + pd.Timedelta(days=horizon)
        fold_train = train[train["date"] <= origin]
        fold_val = train[(train["date"] > origin) & (train["date"] <= end)]
        folds.append((fold_train, fold_val))
    return folds[::-1]
