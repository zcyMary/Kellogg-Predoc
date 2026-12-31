"""Test card shares around minimum purchase thresholds.

Adapted from zcyMary/card-fees, code/4_minimum.py.
"""

import numpy as np
import pandas as pd

from .paths import BUILD

DAY1 = pd.Timestamp("2025-04-01")


def fit(by_card: pd.Series) -> float:
    """How well one constant card share describes a group of orders."""
    n, k = len(by_card), by_card.sum()
    if k == 0 or k == n:
        return 0
    return k * np.log(k / n) + (n - k) * np.log(1 - k / n)


def main() -> None:
    """Test card shares around minimum purchase thresholds."""
    AMOUNTS = [5, 10, 15, 20, 25]
    orders = pd.read_parquet(BUILD / "orders.parquet")
    orders = orders[orders["paid"] > 0]
    orders["by_card"] = orders["tender"] == "CARD"

    def compare(amount: int) -> pd.DataFrame:
        """Share of card orders within $3 below and $3 above an amount, for every merchant."""
        below = orders[
            (orders["paid"] >= amount - 3) & (orders["paid"] < amount)
        ]
        above = orders[
            (orders["paid"] >= amount) & (orders["paid"] < amount + 3)
        ]
        a = below.groupby("merchant_id")["by_card"].agg(
            below="mean", n_below="size"
        )
        b = above.groupby("merchant_id")["by_card"].agg(
            above="mean", n_above="size"
        )
        both = a.join(b, how="inner")
        both = both[(both["n_below"] >= 10) & (both["n_above"] >= 10)]
        n = both["n_below"] + both["n_above"]
        p = (
            both["below"] * both["n_below"] + both["above"] * both["n_above"]
        ) / n
        se = np.sqrt(p * (1 - p) * (1 / both["n_below"] + 1 / both["n_above"]))
        both["z"] = (both["above"] - both["below"]) / se
        both["amount"] = amount
        return both

    table = pd.concat([compare(amount) for amount in AMOUNTS])
    table = table.sort_values("z", ascending=False)
    best = table[~table.index.duplicated()]
    best.to_csv(BUILD / "minimum_evidence.csv")
    minimum = best[best["z"] >= 5].copy()
    missed = (best["z"] >= 3.5) & (best["z"] < 5)
    print("card minimum:", len(minimum), "| just missed:", missed.sum())
    print(minimum["amount"].value_counts().sort_index())
    print(
        "card share below and above:",
        minimum[["below", "above"]].median().round(2).tolist(),
    )

    def find_start(merchant: str, amount: int) -> pd.Timestamp:
        """Compare two stories: always there, or starting in some week."""
        x = orders[orders["merchant_id"] == merchant]
        x = x[(x["paid"] >= amount - 3) & (x["paid"] < amount + 3)]
        above, below = x[x["paid"] >= amount], x[x["paid"] < amount]
        start = DAY1
        best = -2 * (
            fit(above["by_card"]) + fit(below["by_card"])
        ) + 2 * np.log(len(x))
        for w in range(2, 25):
            early, late = below[below["week"] < w], below[below["week"] >= w]
            if len(early) < 10 or len(late) < 10:
                continue
            normal = pd.concat([above["by_card"], early["by_card"]])
            score = -2 * (fit(normal) + fit(late["by_card"])) + 3 * np.log(
                len(x)
            )
            if score < best:
                best, start = score, DAY1 + pd.Timedelta(weeks=w)
        return start

    minimum["start"] = [find_start(m, a) for m, a in minimum["amount"].items()]
    print("new:", (minimum["start"] > DAY1).sum())
    minimum[["start"]].assign(practice="Card minimum").to_csv(
        BUILD / "starts_minimum.csv"
    )
