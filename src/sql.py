"""Run the named analytical queries stored in sql/queries.sql."""
import re
import sqlite3
from pathlib import Path

import pandas as pd

from . import config


def load_queries(path: Path = config.SQL_FILE) -> dict[str, str]:
    """Split the .sql file into {name: query} using '-- name: xyz' markers."""
    text = Path(path).read_text(encoding="utf-8")
    parts = re.split(r"^-- name:\s*(\w+)\s*$", text, flags=re.MULTILINE)
    # parts = [preamble, name1, body1, name2, body2, ...]
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def run_query(name: str, db_path: Path = config.DB_PATH) -> pd.DataFrame:
    queries = load_queries()
    if name not in queries:
        raise KeyError(f"Unknown query '{name}'. Available: {sorted(queries)}")
    with sqlite3.connect(db_path) as con:
        return pd.read_sql_query(queries[name], con)
