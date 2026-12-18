# Results

Data: `/home/claude/sales-forecasting/data/train.csv`  |  forecast horizon: 30 days

## Data cleaning

- rows in: 913,000
- dropped missing keys: 0
- dropped duplicates: 0
- negative sales set missing: 0
- missing values before fill: 0
- dropped empty series: 0
- outliers capped: 3
- rows out: 913,000

## Holdout results (last 30 days, never used for tuning)

| Model | MAE | RMSE | SMAPE % | WAPE % | Train SMAPE % | Overfit gap | Fit s |
|---|---|---|---|---|---|---|---|
| seasonal_naive | 7.51 | 9.73 | 19.43 | 16.77 | nan | +nan | - |
| linear_regression | 7.09 | 9.02 | 22.76 | 15.83 | 15.29 | +7.48 | 2.1 |
| random_forest | 5.79 | 7.70 | 14.30 | 12.92 | 12.13 | +2.17 | 68.8 |
| hist_gbm | 5.43 | 7.03 | 13.81 | 12.12 | 12.34 | +1.47 | 10.1 |

Best model by holdout SMAPE: **hist_gbm**

## Tuning (rolling-origin CV)

### random_forest

| Params | CV SMAPE % | std |
|---|---|---|
| {'max_depth': 16, 'min_samples_leaf': 20} | 12.42 | 0.28 |
| {'max_depth': 10, 'min_samples_leaf': 20} | 12.80 | 0.29 |
| {'max_depth': 16, 'min_samples_leaf': 100} | 13.21 | 0.25 |
| {'max_depth': 10, 'min_samples_leaf': 100} | 13.24 | 0.24 |

### hist_gbm

| Params | CV SMAPE % | std |
|---|---|---|
| {'learning_rate': 0.1, 'max_leaf_nodes': 31, 'min_samples_leaf': 100} | 11.78 | 0.28 |
| {'learning_rate': 0.1, 'max_leaf_nodes': 31, 'min_samples_leaf': 20} | 11.80 | 0.27 |
| {'learning_rate': 0.1, 'max_leaf_nodes': 63, 'min_samples_leaf': 100} | 11.82 | 0.24 |
| {'learning_rate': 0.1, 'max_leaf_nodes': 63, 'min_samples_leaf': 20} | 11.83 | 0.26 |
| {'learning_rate': 0.05, 'max_leaf_nodes': 63, 'min_samples_leaf': 100} | 11.85 | 0.26 |
| {'learning_rate': 0.05, 'max_leaf_nodes': 63, 'min_samples_leaf': 20} | 11.86 | 0.27 |
| {'learning_rate': 0.05, 'max_leaf_nodes': 31, 'min_samples_leaf': 100} | 11.87 | 0.27 |
| {'learning_rate': 0.05, 'max_leaf_nodes': 31, 'min_samples_leaf': 20} | 11.88 | 0.27 |
