"""Read the three raw files as supplied."""

import pandas as pd

from .paths import RAW


def load_payments() -> pd.DataFrame:
    """Read one row per payment, including split orders."""
    return pd.read_csv(RAW / "payments.csv.gz")


def load_lines() -> pd.DataFrame:
    """Read each original receipt line."""
    return pd.read_csv(RAW / "line_items.csv.gz")


def load_merchants() -> pd.DataFrame:
    """Keep the merchant codes as strings."""
    return pd.read_csv(RAW / "merchants.csv", dtype=str)
