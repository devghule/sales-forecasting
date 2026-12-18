"""Step 7: charts and the auto-generated results file."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from . import config  # noqa: E402

sns.set_theme(style="whitegrid")
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def eda_charts(df: pd.DataFrame) -> None:
    """Trend, seasonality, weekday pattern, store comparison, correlation heatmap."""
    daily = df.groupby("date")["sales"].sum()

    fig, ax = plt.subplots(figsize=(11, 4))
    daily.plot(ax=ax, lw=0.6, alpha=0.5, label="daily")
    daily.rolling(28).mean().plot(ax=ax, lw=2, label="28-day average")
    ax.set(title="Total daily sales: trend and yearly seasonality", ylabel="units")
    ax.legend()
    _save(fig, "01_trend.png")

    monthly = df.assign(month=df["date"].dt.month, year=df["date"].dt.year)
    pivot = monthly.groupby(["year", "month"])["sales"].sum().unstack(0)
    fig, ax = plt.subplots(figsize=(8, 4))
    pivot.plot(ax=ax, marker="o")
    ax.set(title="Seasonality: monthly sales by year", xlabel="month", ylabel="units")
    _save(fig, "02_seasonality.png")

    wk = df.assign(dow=df["date"].dt.dayofweek).groupby("dow")["sales"].mean()
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=[DOW[i] for i in wk.index], y=wk.values, ax=ax, color="#4c72b0")
    ax.set(title="Average sales by weekday", ylabel="units per store-item")
    _save(fig, "03_weekday.png")

    by_store = df.groupby("store")["sales"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=by_store.index.astype(str), y=by_store.values, ax=ax, color="#55a868")
    ax.set(title="Total sales by store", xlabel="store", ylabel="units")
    _save(fig, "04_stores.png")


def correlation_chart(feat: pd.DataFrame, cols: list[str]) -> None:
    corr = feat[cols + ["sales"]].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, cmap="vlag", center=0, annot=False, ax=ax)
    ax.set_title("Correlation of features with sales")
    _save(fig, "05_correlation.png")


def model_charts(test: pd.DataFrame, preds: dict[str, np.ndarray], best: str, importance: pd.Series | None) -> None:
    t = test[["date", "store", "dow", "sales"]].copy()
    t["pred"] = preds[best]
    t["resid"] = t["sales"] - t["pred"]

    daily = t.groupby("date")[["sales", "pred"]].sum()
    fig, ax = plt.subplots(figsize=(10, 4))
    daily["sales"].plot(ax=ax, marker="o", label="actual")
    daily["pred"].plot(ax=ax, marker="o", label=f"forecast ({best})")
    ax.set(title="30-day holdout: total actual vs forecast", ylabel="units")
    ax.legend()
    _save(fig, "06_forecast_vs_actual.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(t["pred"], t["resid"], s=3, alpha=0.2)
    axes[0].axhline(0, color="red", lw=1)
    axes[0].set(title="Residuals vs prediction", xlabel="predicted", ylabel="actual - predicted")
    sns.histplot(t["resid"], bins=60, ax=axes[1])
    axes[1].set(title="Residual distribution", xlabel="actual - predicted")
    _save(fig, "07_residuals.png")

    by_dow = t.assign(abs_err=t["resid"].abs()).groupby("dow")["abs_err"].mean()
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=[DOW[i] for i in by_dow.index], y=by_dow.values, ax=ax, color="#c44e52")
    ax.set(title="Mean absolute error by weekday", ylabel="MAE")
    _save(fig, "08_error_by_weekday.png")

    if importance is not None:
        imp = importance.sort_values()
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(imp.index, imp.values, color="#8172b2")
        ax.set(title="Permutation importance (drop in R2 when shuffled)")
        _save(fig, "09_feature_importance.png")


def model_comparison_chart(rows: list[dict]) -> None:
    df = pd.DataFrame(rows).sort_values("SMAPE")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=df, x="SMAPE", y="model", ax=ax, color="#4c72b0")
    ax.set(title="Holdout SMAPE by model (lower is better)", xlabel="SMAPE %")
    _save(fig, "10_model_comparison.png")


def write_results(results: dict) -> None:
    """Write reports/metrics.json and a readable reports/results.md."""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2))

    lines = ["# Results", "", f"Data: `{results['data_source']}`  |  forecast horizon: {config.HORIZON} days", ""]
    lines += ["## Data cleaning", ""]
    lines += [f"- {k.replace('_', ' ')}: {v:,}" for k, v in results["cleaning"].items()]
    lines += ["", "## Holdout results (last 30 days, never used for tuning)", ""]
    lines += ["| Model | MAE | RMSE | SMAPE % | WAPE % | Train SMAPE % | Overfit gap | Fit s |", "|---|---|---|---|---|---|---|---|"]
    for name, r in results["models"].items():
        m = r["test"]
        lines.append(
            f"| {name} | {m['MAE']:.2f} | {m['RMSE']:.2f} | {m['SMAPE']:.2f} | {m['WAPE']:.2f} "
            f"| {r.get('train_smape', float('nan')):.2f} | {r.get('overfit_gap_smape', float('nan')):+.2f} | {r.get('fit_seconds', '-')} |"
        )
    lines += ["", f"Best model by holdout SMAPE: **{results['best_model']}**", "", "## Tuning (rolling-origin CV)", ""]
    for name, rows in results["tuning"].items():
        lines += [f"### {name}", "", "| Params | CV SMAPE % | std |", "|---|---|---|"]
        for r in sorted(rows, key=lambda r: r["cv_smape"]):
            lines.append(f"| {r['params']} | {r['cv_smape']:.2f} | {r['cv_std']:.2f} |")
        lines.append("")
    (config.REPORTS_DIR / "results.md").write_text("\n".join(lines))
