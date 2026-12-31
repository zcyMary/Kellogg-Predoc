"""Shared project locations."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
BUILD = ROOT / "results" / "build"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
