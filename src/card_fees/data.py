"""Read the three raw files, downloading any that are missing."""

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

from .paths import RAW

SOURCE = (
    "https://raw.githubusercontent.com/luluywang/predoc-card-fees-data"
    "/main/data/"
)


def raw_file(name: str) -> Path:
    """Return the path of a raw file. Download it first if it is missing."""
    path = RAW / name
    if not path.exists():
        print("downloading", name)
        RAW.mkdir(parents=True, exist_ok=True)
        # Rename at the end, so an interrupted download is never used.
        partial = path.with_suffix(".part")
        urlretrieve(SOURCE + name, partial)
        partial.replace(path)
    return path


def load_payments() -> pd.DataFrame:
    """Read one row per payment, including split orders."""
    return pd.read_csv(raw_file("payments.csv.gz"))


def load_lines() -> pd.DataFrame:
    """Read each original receipt line."""
    return pd.read_csv(raw_file("line_items.csv.gz"))


def load_merchants() -> pd.DataFrame:
    """Keep the merchant codes as strings."""
    return pd.read_csv(raw_file("merchants.csv"), dtype=str)
