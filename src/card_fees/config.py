"""Load the analysis settings from config.yaml."""

from types import SimpleNamespace

import pandas as pd
import yaml

from .paths import ROOT

raw = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))

STUDY = SimpleNamespace(**raw["study"])
DUAL_PRICING = SimpleNamespace(**raw["dual_pricing"])
CARD_MINIMUM = SimpleNamespace(**raw["card_minimum"])
CARD_USE = SimpleNamespace(**raw["card_use"])
ROBUSTNESS = SimpleNamespace(**raw["robustness"])

DAY1 = pd.Timestamp(STUDY.start)
LAST_DAY = pd.Timestamp(STUDY.end)
# Weeks run from 0. The last one has fewer than seven days.
WEEKS = range((LAST_DAY - DAY1).days // 7 + 1)
FULL_WEEKS = range(((LAST_DAY - DAY1).days + 1) // 7)
# Weeks in which a practice without a receipt line can start.
BREAKS = range(STUDY.first_break, STUDY.last_break + 1)
