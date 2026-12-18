# Retail Sales Forecasting

Forecast the next 30 days of daily sales for 10 stores x 50 items (913,000 rows, 5 years) using SQL, Pandas and scikit-learn, and report what drives sales.

**Data:** [Kaggle Store Item Demand Forecasting Challenge](https://www.kaggle.com/competitions/demand-forecasting-kernels-only) (`train.csv`, see `data/README.md`).

## What this project answers

1. What are the sales patterns (trend, yearly season, weekday effect, store differences)?
2. Can a model forecast the next 30 days better than a simple rule?
3. Which inputs matter most, and how much can the forecast be trusted?

## Pipeline

```
train.csv
  -> load.py      CSV into SQLite (sales + calendar tables, indexes)
  -> sql/         6 analytical queries: JOIN, GROUP BY, window functions (RANK, LAG, running SUM)
  -> clean.py     duplicates, negatives, missing days, outliers (every fix is counted)
  -> features.py  calendar + lag + rolling features (leakage-safe)
  -> models.py    seasonal-naive baseline, Linear Regression, Random Forest, Gradient Boosting
  -> train.py     rolling-origin cross-validation + tuning
  -> evaluate.py  MAE, RMSE, SMAPE, WAPE on a 30-day holdout
  -> report.py    charts + reports/results.md
```

## How to run

Everything is plain Python and runs on a free Google Colab notebook (no card needed):

```bash
git clone https://github.com/devghule/sales-forecasting
cd sales-forecasting
pip install -r requirements-dev.txt
# put train.csv in data/ (see data/README.md)
pytest -q                      # 12 tests
python -m src.run_pipeline     # writes reports/results.md and reports/figures/*.png
```

Quick check on fake data (numbers mean nothing, it only proves the code runs):

```bash
python -m src.make_synthetic --out data/synthetic.csv
python -m src.run_pipeline --csv data/synthetic.csv --fast
```

The notebook `notebooks/analysis.ipynb` walks through the same steps with charts. Results of the run are in `reports/results.md`.

## Results (real Kaggle data, 913,000 rows)

Holdout = final 30 days (2-31 Dec 2017), never used for tuning. Full tables and tuning grids: [`reports/results.md`](reports/results.md). Charts: `reports/figures/`.

| Model | MAE | RMSE | SMAPE % | WAPE % | Train SMAPE % |
|---|---|---|---|---|---|
| Seasonal naive (same weekday last year) | 7.51 | 9.73 | 19.43 | 16.77 | - |
| Linear Regression | 7.09 | 9.02 | 22.76 | 15.83 | 15.29 |
| Random Forest (tuned) | 5.79 | 7.70 | 14.30 | 12.92 | 12.13 |
| **Gradient Boosting (tuned)** | **5.43** | **7.03** | **13.81** | **12.12** | 12.34 |

**What the results say**

- Gradient Boosting cuts error by about 28% against the baseline (MAE 7.51 to 5.43; SMAPE 19.43 to 13.81). Random Forest is close but takes about 7x longer to fit (69s vs 10s).
- Linear Regression beats the baseline on MAE, RMSE and WAPE but is worse on SMAPE, and its train-vs-test gap is large (+7.5 points). Sales effects are multiplicative (a weekday or season changes a big item by a lot and a small item by a little), and a linear model adds effects instead. On the lowest-volume quarter of series its SMAPE is 48.7% (predicts about 14.9 when actual is about 20.9). Trees capture the item x weekday x season interactions.
- Most important features (permutation importance): sales a year ago (`lag_364`), the 7-day average 30 days back, weekday, then item.
- Patterns in the data: strong yearly cycle (peak in summer, low in winter), steady growth (the yearly peak of the 28-day average rises from about 28k to about 37k units/day over 2013-2017), and a clear weekday effect (Sunday highest, Monday lowest).
- Tuning mattered little: all 8 Gradient Boosting settings landed within 0.1 SMAPE point in cross-validation, so the default region is already near the best.
- The holdout SMAPE (13.8) is higher than the cross-validation SMAPE (11.8). The holdout is December, which may be harder than the earlier validation windows. I have not investigated this further.

## Design decisions and why

| Decision | Why | Trade-off |
|---|---|---|
| **SQLite for storage and SQL** | Real SQL (JOIN, GROUP BY, window functions) with zero setup, one file | Not a production database, fine for analysis |
| **Complete daily grid before features** | Lag features assume "row n-30 = 30 days ago". A missing day silently breaks that | Gaps are filled by interpolation, which is an assumption |
| **Cap outliers at Q3 + 3 x IQR per series** | Spikes distort rolling means; capping keeps the daily grid complete | Real promotions would be flattened |
| **Every lag >= 30 days, rolling windows computed after shifting 30 days** | Features are only what we would know when forecasting 30 days ahead. No predictions are fed back in | We lose the most recent days as inputs, so accuracy is lower than a 1-day-ahead model |
| **Time-based holdout (last 30 days) and rolling-origin CV** | Random splits let the model train on the future and test on the past, which gives fake-good scores | Fewer validation rows |
| **Baseline first (same weekday last year)** | A model is only worth its complexity if it beats the simple rule | Needs one year of history, so the first year of each series is dropped |
| **Linear -> Random Forest -> Gradient Boosting** | Shows what extra complexity buys at each step. Trees capture non-linear and interaction effects | Trees are harder to explain, so we use permutation importance |
| **Tuning on a 25% sample with a small grid** | Fast and enough to pick sensible settings | Slightly noisy choices |
| **SMAPE and WAPE next to MAE and RMSE** | Plain MAPE breaks when sales are 0. WAPE is easy to explain to a business | SMAPE punishes under-forecasts a bit differently from over-forecasts |
| **Overfit check (train vs test SMAPE)** | A big gap means the model memorised the past | Train error is measured on a sample |

## Leakage in one example

To predict sales for 20 Dec, `lag_30` is the sales from 20 Nov and `roll_mean_7` is the average of 14-20 Nov. Nothing after 20 Nov is used, which is what a real forecast made on 20 Nov could know. The tests in `tests/test_pipeline.py` check this directly.

## Tests

12 tests cover cleaning, the leakage guarantees of every feature, splits that never overlap, metric edge cases (zero sales) and that every SQL query runs.

## Limitations

- Holdout is a single 30-day window (December), so results reflect that season. The rolling CV gives three more windows during tuning.
- No holidays or promotions are in the data, so spikes on those days are not predictable.
- Cleaning choices (interpolation, outlier capping) are simple on purpose and documented above.

## Built with AI assistance

This project was built with help from Claude. I reviewed the code and can explain each design decision above.
