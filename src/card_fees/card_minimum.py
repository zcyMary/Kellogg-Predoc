"""Test card shares around minimum purchase thresholds.

Adapted from zcyMary/card-fees, code/4_minimum.py.
"""

import numpy as np
import pandas as pd

from .paths import BUILD

DAY1 = pd.Timestamp("2025-04-01")


AMOUNTS = [5, 10, 15, 20, 25]
CUTOFF = 5
BREAKS = range(2, 25)


def scan(orders: pd.DataFrame, amount: int) -> pd.DataFrame:
    """Compare card shares $3 either side, for all weeks and after each break."""
    near = orders[
        (orders["paid"] >= amount - 3) & (orders["paid"] < amount + 3)
    ]
    side = np.where(near["paid"] < amount, "below", "above")
    counts = near.groupby(["merchant_id", side, "week"])["by_card"].agg(
        ["sum", "size"]
    )
    grid = counts.unstack("week", fill_value=0).reindex(
        columns=pd.MultiIndex.from_product([["sum", "size"], range(27)]),
        fill_value=0,
    )
    tables = []
    for week in [0, *BREAKS]:
        kept = [w for w in range(27) if w >= week]
        cards = grid["sum"][kept].sum(axis=1).unstack(fill_value=0)
        size = grid["size"][kept].sum(axis=1).unstack(fill_value=0)
        enough = (size["below"] >= 10) & (size["above"] >= 10)
        cards, size = cards[enough], size[enough]
        share = cards / size
        p = cards.sum(axis=1) / size.sum(axis=1)
        se = np.sqrt(p * (1 - p) * (1 / size["below"] + 1 / size["above"]))
        gap = share["above"] - share["below"]
        tables.append(
            pd.DataFrame(
                {
                    "below": share["below"],
                    "n_below": size["below"],
                    "above": share["above"],
                    "n_above": size["above"],
                    "z": (gap / se).where(se > 0),
                    "amount": amount,
                    "week": week,
                }
            )
        )
    return pd.concat(tables)


def strongest(table: pd.DataFrame) -> pd.DataFrame:
    """Keep each merchant's largest jump."""
    table = table.sort_values("z", ascending=False, kind="stable")
    return table[~table.index.duplicated()]


def fit(by_card: pd.Series) -> float:
    """How well one constant card share describes a group of orders."""
    n, k = len(by_card), by_card.sum()
    if k == 0 or k == n:
        return 0
    return k * np.log(k / n) + (n - k) * np.log(1 - k / n)


def main() -> None:
    """Test card shares around minimum purchase thresholds."""
    orders = pd.read_parquet(BUILD / "orders.parquet")
    orders = orders[orders["paid"] > 0]
    orders["by_card"] = orders["tender"] == "CARD"

    table = pd.concat([scan(orders, amount) for amount in AMOUNTS])
    full = strongest(table[table["week"] == 0])
    late = strongest(table)
    # A pooled jump dilutes a practice that begins midway. Merchants that fail
    # the full-period screen can still qualify on the weeks after a break.
    added = (full["z"].reindex(late.index).fillna(0) < CUTOFF) & (
        late["z"] >= CUTOFF
    )
    best = pd.concat(
        [full[~full.index.isin(added.index[added])], late[added]]
    ).sort_values("z", ascending=False)
    best["screen"] = np.where(best["week"] > 0, "after break", "full period")
    best["z_full"] = full["z"]
    best.to_csv(BUILD / "minimum_evidence.csv")
    minimum = best[best["z"] >= CUTOFF].copy()
    missed = (best["z"] >= 3.5) & (best["z"] < CUTOFF)
    print(
        "card minimum:",
        len(minimum),
        "| found only after a break:",
        added.sum(),
        "| just missed:",
        missed.sum(),
    )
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
