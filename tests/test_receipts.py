"""Tests of the surcharge and cash-discount rules."""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from card_fees import receipts  # noqa: E402

DAY1 = pd.Timestamp("2025-04-01")


class ReceiptTests(unittest.TestCase):
    def test_labels_are_classified_by_name_sign_and_payment(self):
        rows = [
            # label, order, amount
            ("cc fee 3%", 1, 0.3),
            ("blue 2%", 2, -0.2),
            ("reward", 1, -1.0),
            ("reward", 2, -1.0),
            ("coffee", 1, 3.0),
            ("coffee", 2, 3.0),
            ("service fee 3%", 2, 0.3),
        ]
        lines = pd.DataFrame(rows, columns=["label", "order_id", "amount"])
        orders = pd.DataFrame(
            {
                "order_id": [1, 2],
                "tender": ["CARD", "CASH"],
                "funding": ["credit", None],
            }
        )
        labels = receipts.count_labels(lines, orders)
        self.assertEqual(labels.loc["reward", ["CASH", "credit"]].sum(), 2)
        self.assertEqual(
            receipts.classify(labels).to_dict(),
            {
                "blue 2%": "discount",
                "cc fee 3%": "surcharge",
                "coffee": "item",
                "reward": "item",
                "service fee 3%": "other",
            },
        )

    def test_debit_orders_do_not_date_a_credit_only_surcharge(self):
        card = pd.DataFrame(
            {
                "merchant_id": "A",
                "date": [DAY1, DAY1 + pd.Timedelta(days=5)],
                "funding": ["debit", "credit"],
                "surcharge": [0.0, 0.5],
            }
        )
        result = receipts.date_surcharges(card).loc["A"]
        self.assertEqual(result["start"], DAY1)
        self.assertEqual([result["credit"], result["debit"]], [1, 0])


if __name__ == "__main__":
    unittest.main()
