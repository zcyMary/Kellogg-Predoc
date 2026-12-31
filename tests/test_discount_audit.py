import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from card_fees import discount_audit  # noqa: E402


class DiscountTests(unittest.TestCase):
    def test_unseen_labels_can_qualify_and_familiar_labels_can_fail(self):
        text = pd.Series(
            [
                "blue 2%",
                "blue 3.5%",
                "cash savings",
                "wine",
                "split",
                "mixed",
                "mixed",
            ]
        )
        amounts = pd.Series([-1, -2, -1, 4, -2, -1, 2])
        counts = pd.DataFrame(
            index=text.unique(),
            columns=["CASH", "credit", "debit", "prepaid"],
            data=0,
        )
        counts["CASH"] = 1
        counts.loc["cash savings", "debit"] = 1
        counts.loc["split", "CASH"] = 0
        result = discount_audit.discover(text, amounts, counts)
        self.assertEqual(
            result.discount_pattern.dropna().to_dict(),
            {"blue 2%": "blue", "blue 3.5%": "blue"},
        )

    def test_no_reductions(self):
        counts = pd.DataFrame(
            {"CASH": [1], "credit": [0], "debit": [0], "prepaid": [0]},
            index=["menu"],
        )
        result = discount_audit.discover(
            pd.Series(["menu"]), pd.Series([2]), counts
        )
        self.assertTrue(result.discount_pattern.isna().all())
