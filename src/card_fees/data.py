"""Read raw files without changing the source identifiers."""

from pathlib import Path

import pandas as pd

from .paths import DATA


def raw_folder() -> Path:
    """Read a complete set from one location, without mixing sources."""
    files = ("payments.csv.gz", "line_items.csv.gz", "merchants.csv")
    for folder in (DATA / "raw", DATA):
        if all((folder / name).is_file() for name in files):
            return folder
    raise FileNotFoundError(
        "Place payments.csv.gz, line_items.csv.gz and merchants.csv "
        "together in data/ or data/raw/."
    )


def load_payments() -> pd.DataFrame:
    """Read one row per payment, including split orders."""
    return pd.read_csv(raw_folder() / "payments.csv.gz")


def load_lines() -> pd.DataFrame:
    """Read each original receipt line."""
    return pd.read_csv(raw_folder() / "line_items.csv.gz")


def load_merchants() -> pd.DataFrame:
    """Keep the merchant codes as strings."""
    return pd.read_csv(raw_folder() / "merchants.csv", dtype=str)
