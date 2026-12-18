"""Central settings. Every magic number in the project lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "train.csv"
DB_PATH = DATA_DIR / "sales.db"
SQL_FILE = ROOT / "sql" / "queries.sql"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Forecast horizon: we predict 30 days ahead from a single forecast origin.
HORIZON = 30

# Every lag is >= HORIZON, so a feature is always known at forecast time.
LAGS = [30, 60, 91, 364]
# Rolling windows are computed on the series shifted by HORIZON (same reason).
WINDOWS = [7, 28, 91]

# Rolling-origin cross-validation: number of 30-day validation windows.
N_CV_FOLDS = 3
# Share of training rows used while tuning (keeps tuning fast).
TUNE_SAMPLE_FRAC = 0.25

RANDOM_STATE = 42
