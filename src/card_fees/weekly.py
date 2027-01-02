"""Repeat each test within single weeks, to see whether practices stop.

Each merchant and week is marked yes, no, or unknown when there are too few
orders to test. A yes followed by a no is an apparent exit.
"""

import pandas as pd

from .common import jump_z
from .config import CARD_MINIMUM, DUAL_PRICING, FULL_WEEKS
from .dual_pricing import enough_lines, premium, prepare_prices
from .paths import BUILD, TABLES

KEY = ["merchant_id", "week"]


def check_receipts(eligible: pd.DataFrame, practice: str) -> pd.Series:
    """Whether any eligible order in the week shows the practice."""
    return (eligible[practice] != 0).groupby([eligible[k] for k in KEY]).any()


def check_dual(orders: pd.DataFrame, items: pd.DataFrame) -> pd.Series:
    """Repeat the same-item price comparison in each week with enough lines."""
    items = prepare_prices(items, orders, [*KEY, "description"])
    t = pd.Series(
        {key: premium(x)[1] for key, x in items.groupby(KEY) if enough_lines(x)}
    )
    return (t >= DUAL_PRICING.cutoff).where(t.notna())


def check_minimum(orders: pd.DataFrame) -> pd.Series:
    """Repeat the card-minimum test in each week with enough orders."""
    orders = orders[orders["paid"] > 0]

    def count(low: float, high: float) -> pd.DataFrame:
        """Count card orders and all orders from low up to high dollars."""
        x = orders[(orders["paid"] >= low) & (orders["paid"] < high)]
        by_card = (x["tender"] == "CARD").groupby([x[k] for k in KEY])
        counts = by_card.agg(["sum", "size"])
        return counts[counts["size"] >= CARD_MINIMUM.min_orders]

    band = CARD_MINIMUM.band
    tests = [
        jump_z(count(amount - band, amount), count(amount, amount + band))
        for amount in CARD_MINIMUM.amounts
    ]
    z = pd.concat(tests, axis=1).max(axis=1)
    return (z >= CARD_MINIMUM.cutoff).where(z.notna())


def main(receipts: pd.DataFrame) -> None:
    """Count weeks with and without each practice, and apparent exits."""
    orders = pd.read_parquet(BUILD / "orders.parquet")
    items = pd.read_parquet(BUILD / "items.parquet")
    card = receipts[receipts["tender"] == "CARD"]
    cash = receipts[receipts["tender"] == "CASH"]
    results = {
        "Card surcharge": check_receipts(card, "surcharge"),
        "Cash discount": check_receipts(cash, "discount"),
        "Dual pricing": check_dual(orders, items),
        "Card minimum": check_minimum(orders),
    }
    panel = pd.MultiIndex.from_product(
        [orders["merchant_id"].unique(), FULL_WEEKS], names=KEY
    )
    weekly = pd.DataFrame(
        {
            name: x.astype("boolean").reindex(panel)
            for name, x in results.items()
        }
    )
    weekly.to_csv(BUILD / "merchant_week.csv")

    # An exit is a week without the practice right after a week with it.
    previous = weekly.groupby("merchant_id").shift()
    table = pd.DataFrame(
        {
            "yes": weekly.sum(),
            "no": (~weekly).sum(),
            "unknown": weekly.isna().sum(),
            "tested (%)": 100 * weekly.notna().mean(),
            "exits": (previous & ~weekly).sum(),
        }
    )
    table.to_csv(TABLES / "full_weeks.csv", index_label="practice")
    print(table.to_string())
