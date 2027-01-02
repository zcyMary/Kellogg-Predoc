"""Tests of the card-minimum and dual-pricing searches."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from card_fees import card_minimum, dual_pricing  # noqa: E402


class MinimumTests(unittest.TestCase):
    def test_late_minimum_is_found_only_after_the_break(self):
        rows = []
        for week in range(26):
            for i in range(10):
                rows.append(("A", 8.0, week, week < 20 and i < 6))
                rows.append(("A", 11.0, week, i < 6))
        orders = pd.DataFrame(
            rows, columns=["merchant_id", "paid", "week", "by_card"]
        )
        table = card_minimum.scan(orders, 10)
        full = table.loc[table.week.eq(0), "z"].iloc[0]
        best = card_minimum.strongest(table).loc["A"]
        self.assertLess(full, card_minimum.RULES.cutoff)
        self.assertGreaterEqual(best.z, card_minimum.RULES.cutoff)
        self.assertEqual(best.week, 20)
        self.assertEqual(best.below, 0)

    def test_side_without_ten_orders_is_not_tested(self):
        orders = pd.DataFrame(
            {
                "merchant_id": "A",
                "paid": [8.0] * 9 + [11.0] * 30,
                "week": 0,
                "by_card": [False] * 9 + [True] * 30,
            }
        )
        self.assertTrue(card_minimum.scan(orders, 10).empty)


class DualTests(unittest.TestCase):
    def test_gap_before_a_break_is_kept(self):
        rng = np.random.default_rng(1)
        n = 2600
        x = pd.DataFrame(
            {
                "week": np.arange(n) % 26,
                "weekday": rng.integers(0, 7, n),
                "hour": rng.integers(10, 14, n),
                "card": rng.integers(0, 2, n).astype(float),
            }
        )
        x["price"] = 0.03 * x.card * (x.week < 20) + rng.normal(0, 0.02, n)
        result = dual_pricing.find_dual(x)
        self.assertLess(result["t"], 4)
        self.assertGreaterEqual(result["t_before"], 4)
        self.assertEqual(result["start"], dual_pricing.DAY1)


if __name__ == "__main__":
    unittest.main()
