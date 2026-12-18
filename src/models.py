"""Step 4: the models we compare, from simplest to strongest."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config
from .features import CALENDAR_FEATURES, KEYS, feature_columns, lag_feature_names

FEATURES = feature_columns()
# Columns the linear model treats as categories (one-hot) vs numbers (scaled).
LINEAR_CATEGORICAL = ["store", "item", "dow", "month"]
LINEAR_NUMERIC = [c for c in FEATURES if c not in LINEAR_CATEGORICAL]


class SeasonalNaive(BaseEstimator, RegressorMixin):
    """Baseline: predict the sales from the same weekday one year ago (lag_364).

    Any real model must beat this to justify its complexity.
    """

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.asarray(X["lag_364"], dtype=float)


def make_linear() -> Pipeline:
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", dtype=np.float32), LINEAR_CATEGORICAL),
            ("num", StandardScaler(), LINEAR_NUMERIC),
        ],
        sparse_threshold=1.0,  # keep the matrix sparse: one-hot columns are mostly zeros
    )
    return Pipeline([("prep", pre), ("model", LinearRegression())])


def make_random_forest(max_depth=14, min_samples_leaf=30) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=100,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_samples=0.3,  # each tree sees 30% of rows: much faster, still diverse
        n_jobs=-1,
        random_state=config.RANDOM_STATE,
    )


def make_hist_gbm(learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=20) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        max_iter=300,
        categorical_features=["store", "item"],
        random_state=config.RANDOM_STATE,
    )


# Small, explainable search spaces (kept tiny on purpose: cheap and defensible).
GRIDS = {
    "random_forest": [
        {"max_depth": d, "min_samples_leaf": leaf} for d in (10, 16) for leaf in (20, 100)
    ],
    "hist_gbm": [
        {"learning_rate": lr, "max_leaf_nodes": leaves, "min_samples_leaf": leaf}
        for lr in (0.05, 0.1)
        for leaves in (31, 63)
        for leaf in (20, 100)
    ],
}
FACTORIES = {"random_forest": make_random_forest, "hist_gbm": make_hist_gbm}
