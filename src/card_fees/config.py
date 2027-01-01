"""Load the analysis settings from config.yaml and check them once."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

from .paths import ROOT


@dataclass(frozen=True)
class Study:
    """Sample period and the weeks in which a practice can start."""

    start: date
    end: date
    first_break: int
    last_break: int


@dataclass(frozen=True)
class Surcharge:
    """Limit used to flag high surcharge rates."""

    rate_limit: float


@dataclass(frozen=True)
class DualPricing:
    """Rules for finding card premiums on the same item."""

    cutoff: float
    prior_cutoff: float
    max_price_gap: float
    min_lines: int
    min_lines_per_side: int


@dataclass(frozen=True)
class CardMinimum:
    """Rules for finding jumps in card use."""

    amounts: list[int]
    band: float
    min_orders: int
    cutoff: float
    near_cutoff: float


@dataclass(frozen=True)
class CardUse:
    """Windows used to compare card use around adoption."""

    weeks_before: int
    weeks_after: int
    min_orders: int


@dataclass(frozen=True)
class Robustness:
    """Settings for the checks on card minimums."""

    shuffles: int
    seed: int
    max_paid: float
    weak_below: float


@dataclass(frozen=True)
class Settings:
    """All settings, grouped as in config.yaml."""

    study: Study
    surcharge: Surcharge
    dual_pricing: DualPricing
    card_minimum: CardMinimum
    card_use: CardUse
    robustness: Robustness


def load_settings(path: Path = ROOT / "config.yaml") -> Settings:
    """Read the file. Missing or misspelled settings raise a TypeError."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings = Settings(
        study=Study(**raw["study"]),
        surcharge=Surcharge(**raw["surcharge"]),
        dual_pricing=DualPricing(**raw["dual_pricing"]),
        card_minimum=CardMinimum(**raw["card_minimum"]),
        card_use=CardUse(**raw["card_use"]),
        robustness=Robustness(**raw["robustness"]),
    )
    study, minimum = settings.study, settings.card_minimum
    if not study.start < study.end:
        raise ValueError("The study must start before it ends")
    if not 0 < study.first_break <= study.last_break:
        raise ValueError(
            "first_break must be positive and not after last_break"
        )
    if not minimum.amounts or min(minimum.amounts) <= minimum.band:
        raise ValueError("Every tested amount must be larger than the band")
    if min(settings.dual_pricing.cutoff, minimum.cutoff) <= 0:
        raise ValueError("Cutoffs must be positive")
    return settings


SETTINGS = load_settings()
DAY1 = pd.Timestamp(SETTINGS.study.start)
LAST_DAY = pd.Timestamp(SETTINGS.study.end)
# Weeks run from 0. The last one can be shorter than seven days.
WEEKS = range((LAST_DAY - DAY1).days // 7 + 1)
FULL_WEEKS = range(((LAST_DAY - DAY1).days + 1) // 7)
BREAKS = range(SETTINGS.study.first_break, SETTINGS.study.last_break + 1)
