"""Step 6: tuning and training."""
import time

import numpy as np
import pandas as pd

from . import config
from .evaluate import all_metrics, rolling_origin_folds, smape
from .models import FACTORIES, FEATURES, GRIDS

TARGET = "sales"


def tune(name: str, train: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Grid search with rolling-origin CV. Returns (best_params, all_results).

    Normal random K-fold would let the model train on the future and test on the
    past. Here every fold trains on the past and validates on the next 30 days.
    To keep this fast we tune on a random sample of the training rows.
    """
    folds = rolling_origin_folds(train)
    results = []
    for params in GRIDS[name]:
        scores = []
        for fold_train, fold_val in folds:
            sample = fold_train.sample(frac=config.TUNE_SAMPLE_FRAC, random_state=config.RANDOM_STATE)
            model = FACTORIES[name](**params)
            model.fit(sample[FEATURES], sample[TARGET])
            scores.append(smape(fold_val[TARGET], model.predict(fold_val[FEATURES])))
        results.append({"params": params, "cv_smape": float(np.mean(scores)), "cv_std": float(np.std(scores))})
    best = min(results, key=lambda r: r["cv_smape"])
    return best["params"], results


def fit_and_score(model, train: pd.DataFrame, test: pd.DataFrame, train_eval_rows: int = 200_000) -> tuple[dict, np.ndarray]:
    """Fit on all training rows, then report test metrics and a train-vs-test gap.

    Train error is measured on a random sample of the training rows. A model that
    is much better on train than on test is overfitting.
    """
    t0 = time.time()
    model.fit(train[FEATURES], train[TARGET])
    fit_seconds = time.time() - t0

    test_pred = np.clip(model.predict(test[FEATURES]), 0, None)
    sample = train.sample(n=min(train_eval_rows, len(train)), random_state=config.RANDOM_STATE)
    train_pred = np.clip(model.predict(sample[FEATURES]), 0, None)

    out = {
        "test": all_metrics(test[TARGET], test_pred),
        "train_smape": smape(sample[TARGET], train_pred),
        "fit_seconds": round(fit_seconds, 1),
    }
    out["overfit_gap_smape"] = out["test"]["SMAPE"] - out["train_smape"]
    return out, test_pred
