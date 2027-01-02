"""Repeat each test within single weeks, to see whether practices stop.

Each merchant and week is marked yes, no, or unknown when there are too few
orders to test. A yes followed by a no is an apparent exit.
"""

import pandas as pd

from .common import jump_z
from .config import (
    CARD_MINIMUM,
    DAY1,
    DUAL_PRICING,
    FULL_WEEKS,
    LAST_DAY,
    WEEKS,
)
from .dual_pricing import enough_lines, premium, prepare_prices
from .paths import BUILD, TABLES

KEY = ["merchant_id", "week"]
# Columns of the weekly results and the matching practices.
PRACTICES = {
    "surcharge": "Card surcharge",
    "discount": "Cash discount",
    "dual": "Dual pricing",
    "minimum": "Card minimum",
}


def count_used(eligible: pd.DataFrame, practice: str) -> pd.DataFrame:
    """Count eligible orders, and those that show the practice, each week."""
    used = (eligible[practice] != 0).groupby([eligible[k] for k in KEY])
    return pd.DataFrame(
        {f"{practice}_eligible": used.size(), f"{practice}_hits": used.sum()}
    )


def count_by_card(card: pd.DataFrame) -> pd.DataFrame:
    """Count each type of card, since some surcharges are only on credit."""
    counts = card.groupby([*KEY, "funding"]).size().unstack(fill_value=0)
    return counts.add_suffix("_orders")


def dual_t(orders: pd.DataFrame, items: pd.DataFrame) -> pd.Series:
    """Repeat the same-item price comparison in each week with enough lines."""
    items = prepare_prices(items, orders, [*KEY, "description"])
    t = {k: premium(x)[1] for k, x in items.groupby(KEY) if enough_lines(x)}
    return pd.Series(t, name="dual_t")


def minimum_z(orders: pd.DataFrame) -> pd.Series:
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
    return pd.concat(tests, axis=1).max(axis=1).rename("best_z")


def count_weeks(weekly: pd.DataFrame, starts: pd.DataFrame) -> pd.DataFrame:
    """Count the results by practice and week, next to the start dates."""
    merchants, weeks = (weekly.index.get_level_values(k) for k in KEY)
    week_end = DAY1 + pd.to_timedelta(7 * weeks + 6, unit="D")
    week_end = week_end.where(week_end <= LAST_DAY, LAST_DAY)
    tables = {}
    for name, practice in PRACTICES.items():
        now = weekly[name]
        before = now.groupby("merchant_id").shift()
        adopted = starts[practice].reindex(merchants).array <= week_end
        counts = pd.DataFrame(
            {
                "yes": now,
                "no": ~now,
                "unknown": now.isna(),
                "adopted": adopted,
                "adopted_unknown": adopted & now.isna(),
                "adopted_no": adopted & ~now,
                "yes_not_adopted": ~adopted & now,
                # An exit is a week without the practice after one with it.
                "exits": before & ~now,
                "yes_then_unknown": before & now.isna(),
            }
        )
        tables[name] = counts.fillna(False).groupby("week").sum()
    return pd.concat(tables, names=["practice"])


def main(receipts: pd.DataFrame) -> None:
    """Count weeks with and without each practice, and apparent exits."""
    orders = pd.read_parquet(BUILD / "orders.parquet")
    items = pd.read_parquet(BUILD / "items.parquet")
    starts = pd.read_csv(BUILD / "starts_all.csv", index_col=0)
    starts = starts.apply(pd.to_datetime)
    card = receipts[receipts["tender"] == "CARD"]
    cash = receipts[receipts["tender"] == "CASH"]

    weekly = pd.DataFrame(
        index=pd.MultiIndex.from_product([starts.index, WEEKS], names=KEY)
    )
    weekly = weekly.join(
        [
            count_by_card(card),
            count_used(card, "surcharge"),
            count_used(cash, "discount"),
            dual_t(orders, items).rename_axis(KEY),
            minimum_z(orders),
        ]
    )
    for name, evidence, cutoff in [
        ("surcharge", "surcharge_hits", 1),
        ("discount", "discount_hits", 1),
        ("dual", "dual_t", DUAL_PRICING.cutoff),
        ("minimum", "best_z", CARD_MINIMUM.cutoff),
    ]:
        found = (weekly[evidence] >= cutoff).astype("boolean")
        weekly[name] = found.where(weekly[evidence].notna())
    counts = weekly.columns[
        weekly.columns.str.contains("_(?:orders|eligible|hits)")
    ]
    weekly[counts] = weekly[counts].fillna(0).astype(int)
    weekly.to_csv(BUILD / "merchant_week.csv")

    summary = count_weeks(weekly, starts)
    summary.to_csv(BUILD / "weekly_summary.csv")
    full = summary[summary.index.get_level_values("week").isin(FULL_WEEKS)]
    table = full.groupby("practice", sort=False).sum().rename(PRACTICES)
    tested = table["yes"] + table["no"]
    table["tested (%)"] = 100 * tested / (tested + table["unknown"])
    table = table[["yes", "no", "unknown", "tested (%)", "exits"]]
    table.to_csv(TABLES / "full_weeks.csv")
    print(table.to_string())
