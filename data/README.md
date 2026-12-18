# Data

The real data is not stored in git (it is large and belongs to Kaggle).

1. Open the Kaggle competition: https://www.kaggle.com/competitions/demand-forecasting-kernels-only
2. Go to the **Data** tab, accept the rules, download `train.csv`.
3. Put it here as `data/train.csv`.

Columns: `date, store, item, sales` (10 stores x 50 items, daily, 2013-01-01 to 2017-12-31, 913,000 rows).

For a quick test without Kaggle you can generate fake data (numbers from it mean nothing):

```
python -m src.make_synthetic --out data/synthetic.csv
python -m src.run_pipeline --csv data/synthetic.csv --fast
```
