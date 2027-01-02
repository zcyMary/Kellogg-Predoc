"""Tests of the surcharge and cash-discount rules."""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from card_fees import discount_audit, surcharge_audit, visible  # noqa: E402


class VisibleTests(unittest.TestCase):
    def test_service_fees_are_not_surcharges(self):
        text = pd.Series(["cc fee 3%", "service fee 3%", "coffee"])
        labels = surcharge_audit.classify(text)
        self.assertEqual(
            labels["pattern"].dropna().to_dict(), {"cc fee 3%": "cc fee"}
        )
        none = pd.Series(index=text.index, dtype=object)
        kinds = visible.label_lines(text, text.map(labels["pattern"]), none)
        self.assertEqual(kinds.to_list(), ["surcharge", "flat", "item"])

    def test_discounts_are_negative_and_never_on_card_orders(self):
        text = pd.Series(["blue 2%", "reward", "coffee"])
        counts = pd.DataFrame(
            {"credit": [0, 5, 5], "debit": 0, "prepaid": 0, "CASH": 5},
            index=text,
        )
        audit = discount_audit.discover(text, pd.Series([-1, -1, 3]), counts)
        chosen = audit["discount_pattern"].dropna()
        self.assertEqual(chosen.to_dict(), {"blue 2%": "blue"})


if __name__ == "__main__":
    unittest.main()
