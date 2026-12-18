"""Run everything: load -> clean -> features -> models -> evaluate -> report.

python -m src.run_pipeline                       # uses data/train.csv
python -m src.run_pipeline --csv data/synthetic.csv --fast
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config, report
from .clean import clean_sales
from .evaluate import all_metrics, holdout_split
from .features import drop_incomplete, make_features
from .load import load_csv_to_sqlite, read_sales
from .models import FACTORIES, FEATURES, SeasonalNaive, make_linear
from .train import TARGET, fit_and_score, tune


def main(csv: Path, db: Path, fast: bool) -> dict:
    t0 = time.time()
    print(f"[1/6] loading {csv} into SQLite ...")
    n = load_csv_to_sqlite(csv, db)
    raw = read_sales(db)
    print(f"      {n:,} rows")

    print("[2/6] cleaning ...")
    df, cleaning = clean_sales(raw)
    if fast:  # small slice for quick smoke runs
        df = df[(df["store"] <= 3) & (df["item"] <= 10)].reset_index(drop=True)
    print("      " + ", ".join(f"{k}={v}" for k, v in cleaning.items()))
    report.eda_charts(df)

    print("[3/6] building features ...")
    feat = drop_incomplete(make_features(df))
    report.correlation_chart(feat.sample(min(len(feat), 100_000), random_state=0), FEATURES[2:])
    train, test = holdout_split(feat)
    print(f"      train {len(train):,} rows ({train['date'].min().date()} to {train['date'].max().date()}), "
          f"test {len(test):,} rows ({test['date'].min().date()} to {test['date'].max().date()})")

    results = {"data_source": str(csv), "cleaning": cleaning, "models": {}, "tuning": {}}
    preds: dict[str, np.ndarray] = {}

    print("[4/6] baseline + linear regression ...")
    base_pred = np.clip(SeasonalNaive().predict(test[FEATURES]), 0, None)
    preds["seasonal_naive"] = base_pred
    results["models"]["seasonal_naive"] = {"test": all_metrics(test[TARGET], base_pred)}
    r, preds["linear_regression"] = fit_and_score(make_linear(), train, test)
    results["models"]["linear_regression"] = r

    fitted = {}
    for name in ("random_forest", "hist_gbm"):
        print(f"[5/6] tuning + fitting {name} ...")
        best, rows = tune(name, train)
        results["tuning"][name] = rows
        model = FACTORIES[name](**best)
        r, preds[name] = fit_and_score(model, train, test)
        r["best_params"] = best
        results["models"][name] = r
        fitted[name] = model

    best_name = min(results["models"], key=lambda k: results["models"][k]["test"]["SMAPE"])
    results["best_model"] = best_name

    print("[6/6] reports ...")
    importance = None
    if best_name in fitted:
        sample = test.sample(min(len(test), 20_000), random_state=0)
        pi = permutation_importance(
            fitted[best_name], sample[FEATURES], sample[TARGET], n_repeats=3, random_state=0, n_jobs=1
        )
        importance = pd.Series(pi.importances_mean, index=FEATURES).nlargest(12)
        results["top_features"] = {k: float(v) for k, v in importance.items()}

    report.model_charts(test, preds, best_name, importance)
    report.model_comparison_chart(
        [{"model": k, "SMAPE": v["test"]["SMAPE"]} for k, v in results["models"].items()]
    )
    report.write_results(results)
    print(f"done in {time.time() - t0:.0f}s. best model: {best_name}. see reports/results.md")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=config.RAW_CSV)
    ap.add_argument("--db", type=Path, default=config.DB_PATH)
    ap.add_argument("--fast", action="store_true", help="use 3 stores x 10 items for a quick run")
    args = ap.parse_args()
    main(args.csv, args.db, args.fast)
