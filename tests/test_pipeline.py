import sqlite3

import numpy as np
import pandas as pd
import pytest

from src import config, sql
from src.clean import clean_sales
from src.evaluate import holdout_split, rolling_origin_folds, smape, wape
from src.features import drop_incomplete, make_features
from src.load import load_csv_to_sqlite, read_sales
from src.make_synthetic import make_synthetic


@pytest.fixture(scope="module")
def tiny_df():
    return make_synthetic(n_stores=2, n_items=3, years=3, seed=1)


# ---------- cleaning ----------
def test_clean_removes_duplicates_negatives_and_fills_gaps():
    df = pd.DataFrame(
        {
            "date": ["2020-01-01", "2020-01-02", "2020-01-02", "2020-01-04", "2020-01-05"],
            "store": 1,
            "item": 1,
            "sales": [10, 12, 12, -5, 14],
        }
    )
    out, rep = clean_sales(df)
    assert rep["dropped_duplicates"] == 1
    assert rep["negative_sales_set_missing"] == 1
    assert len(out) == 5  # complete daily grid 01-01 .. 01-05
    assert out["sales"].notna().all()
    assert out.loc[out["date"] == "2020-01-03", "sales"].iloc[0] == pytest.approx(12 + (14 - 12) / 3 * 1, abs=1.5)


def test_clean_caps_outlier():
    sales = [10, 11, 9, 10, 12, 10, 11, 9, 10, 1000]
    df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=10), "store": 1, "item": 1, "sales": sales})
    out, rep = clean_sales(df)
    assert rep["outliers_capped"] == 1
    assert out["sales"].max() < 100


# ---------- features: the leakage guarantees ----------
def _linear_series(n=500):
    return pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n), "store": 1, "item": 1, "sales": np.arange(n, dtype=float)})


def test_lag_features_use_only_old_data():
    feat = make_features(_linear_series())
    row = feat.iloc[400]  # sales == 400 here
    assert row["lag_30"] == 400 - 30
    assert row["lag_364"] == 400 - 364


def test_rolling_mean_window_ends_at_horizon():
    feat = make_features(_linear_series())
    row = feat.iloc[200]
    # window of 7 ending at t-30: days 164..170 -> mean 167
    assert row["roll_mean_7"] == pytest.approx(np.mean(np.arange(164, 171)))


def test_features_do_not_cross_series():
    a = _linear_series(100).assign(item=1)
    b = _linear_series(100).assign(item=2, sales=lambda d: d["sales"] + 10_000)
    feat = make_features(pd.concat([a, b]), lags=[30], windows=[7])
    first_b = feat[(feat["item"] == 2)].iloc[0:30]
    assert first_b["lag_30"].isna().all()  # no leakage from item 1 into item 2


def test_features_reject_short_lag():
    with pytest.raises(ValueError):
        make_features(_linear_series(), lags=[7])


# ---------- splits ----------
def test_holdout_is_last_30_days_and_disjoint(tiny_df):
    df = drop_incomplete(make_features(clean_sales(tiny_df)[0]))
    train, test = holdout_split(df)
    assert train["date"].max() < test["date"].min()
    assert test["date"].nunique() == config.HORIZON


def test_rolling_folds_validate_on_the_future(tiny_df):
    df = drop_incomplete(make_features(clean_sales(tiny_df)[0]))
    train, _ = holdout_split(df)
    folds = rolling_origin_folds(train)
    assert len(folds) == config.N_CV_FOLDS
    for fold_train, fold_val in folds:
        assert fold_train["date"].max() < fold_val["date"].min()
        assert fold_val["date"].nunique() == config.HORIZON


# ---------- metrics ----------
def test_smape_handles_zero_sales():
    assert smape([0, 0], [0, 0]) == 0.0
    assert smape([10], [10]) == 0.0
    assert smape([10], [0]) == pytest.approx(200.0)


def test_wape():
    assert wape([10, 10], [8, 12]) == pytest.approx(20.0)


# ---------- SQL ----------
def test_sql_queries_run(tmp_path, tiny_df):
    csv = tmp_path / "t.csv"
    tiny_df.to_csv(csv, index=False)
    db = tmp_path / "t.db"
    assert load_csv_to_sqlite(csv, db) == len(tiny_df)
    assert len(read_sales(db)) == len(tiny_df)
    names = sql.load_queries()
    assert {"monthly_sales_by_store", "running_total_by_store", "store_rank_per_year", "yoy_growth_by_month"} <= set(names)
    for name in names:
        out = sql.run_query(name, db)
        assert len(out) > 0, name
    rank = sql.run_query("store_rank_per_year", db)
    assert rank["sales_rank"].min() == 1


def test_load_rejects_missing_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"date": ["2020-01-01"], "store": [1]}).to_csv(bad, index=False)
    with pytest.raises(ValueError):
        load_csv_to_sqlite(bad, tmp_path / "b.db")
