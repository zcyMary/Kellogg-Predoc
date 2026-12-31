import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from card_fees import surcharge_audit as audit  # noqa: E402


class SurchargeTests(unittest.TestCase):
    def test_find_omissions_and_count_orders_once(self):
        text = pd.Series(["cc fee 3%", "cc fee 4%", "coffee", "tip", "service fee 3%"])
        labels = audit.classify(text)
        self.assertFalse(labels.loc["coffee", "candidate"])
        self.assertTrue(pd.isna(labels.loc["service fee 3%", "pattern"]))
        lines = pd.DataFrame({"order_id": [1, 1, 1, 1, 2], "amount": [1, 2, 3, 4, 5]})
        orders = pd.DataFrame(
            {
                "order_id": [1, 2],
                "merchant_id": ["A", "A"],
                "tender": ["CARD", "CASH"],
                "funding": ["credit", None],
            }
        )
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(audit, "BUILD", Path(folder)),
        ):
            audit.compare(labels, lines, text, orders)
            counts = pd.read_csv(Path(folder) / "surcharge_patterns.csv")
            review = pd.read_csv(Path(folder) / "surcharge_review.csv")
            self.assertEqual(counts.credit.tolist(), [1])
            self.assertEqual(set(review.description), {"coffee", "tip"})

    def test_exclusion_retains_merchants_with_another_fee(self):
        lines = pd.DataFrame({"order_id": [1, 1, 2], "amount": [1, 2, 3]})
        pattern = pd.Series(["convenience fee", "cc fee", "convenience fee"])
        orders = pd.DataFrame(
            {
                "order_id": [1, 2, 3],
                "merchant_id": ["A", "B", "A"],
                "date": pd.to_datetime(["2025-04-02", "2025-04-02", "2025-04-03"]),
            }
        )
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(audit, "BUILD", Path(folder)),
        ):
            result = audit.sensitivity(
                lines, pattern, orders.iloc[:2], orders.iloc[2:], 4
            )
            self.assertEqual(result.percent.tolist(), [50, 25])
            cash = pd.read_csv(Path(folder) / "convenience_check.csv")
            self.assertEqual(cash.cash_orders.tolist(), [1, 0])
