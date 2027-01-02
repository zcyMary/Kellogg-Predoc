"""Tests of the order and merchant links."""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from card_fees import linkage  # noqa: E402


class LinkageTests(unittest.TestCase):
    def test_colliding_references(self):
        with self.assertRaises(ValueError):
            linkage.order_ids(pd.DataFrame({"order_ref": ["ORD-01", "ORD-1"]}))

    def test_directory_conflict(self):
        raw = pd.DataFrame(
            {"merchant_id": [" a", "A"], "mcc": ["5499", "5812"]}
        )
        clean = linkage.resolve(linkage.standardise(raw))
        self.assertEqual(clean.values.tolist(), [["A", "5812"]])

    def test_split_payment(self):
        pay = pd.DataFrame(
            dict(
                payment_id=[1, 2],
                order_id=3,
                merchant_id="A",
                date="2025-04-01",
                hour=12,
                tender=["CARD", "CASH"],
                amount=[7, 3],
                card_funding=["credit", None],
            )
        )
        orders = linkage.aggregate(pay)
        self.assertEqual(orders.paid.tolist(), [10])
        self.assertEqual(orders.tender.tolist(), ["SPLIT"])
        pay.loc[1, "hour"] = 14
        with self.assertRaises(ValueError):
            linkage.aggregate(pay)


if __name__ == "__main__":
    unittest.main()
