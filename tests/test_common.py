"""Tests of the rules shared by several steps."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from card_fees import common  # noqa: E402
from card_fees.config import DAY1  # noqa: E402


class CommonTests(unittest.TestCase):
    def test_use_on_first_order_starts_on_day_one(self):
        first, later = pd.Timestamp("2025-05-01"), pd.Timestamp("2025-06-01")
        orders = pd.DataFrame(
            {"merchant_id": ["A", "A", "B", "B"], "date": [first, later] * 2}
        )
        used = orders.iloc[[0, 1, 3]]
        starts = common.start_dates(orders, used)
        self.assertEqual(starts.to_dict(), {"A": DAY1, "B": later})

    def test_jump_z(self):
        below = pd.DataFrame({"sum": [20, 0], "size": [100, 10]})
        above = pd.DataFrame({"sum": [60, 0], "size": [100, 10]})
        z = common.jump_z(below, above)
        self.assertAlmostEqual(z[0], 0.4 / np.sqrt(0.24 * 0.02))
        self.assertTrue(np.isnan(z[1]))

    def test_far_prices_are_dropped_before_centering(self):
        items = pd.DataFrame(
            {"item": "tea", "amount": [2.0, 4.0, 2.1, 9.0], "qty": [1, 2, 1, 1]}
        )
        prices = common.center_prices(items, ["item"], 0.1)["price"]
        self.assertEqual(list(prices.index), [0, 1, 2])
        self.assertAlmostEqual(prices.sum(), 0)


if __name__ == "__main__":
    unittest.main()
