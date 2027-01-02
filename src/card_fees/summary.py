"""Summarise when merchants adopt each practice and how card use changes.

1. Combine the start dates of the four practices, with one row per merchant.
2. Count merchants by day, week, month and type.
3. Compare each new user's card share before and after its start, and subtract
   the change at merchants with no practice.
"""

import numpy as np
import pandas as pd

from .config import CARD_USE, DAY1, LAST_DAY, WEEKS
from .paths import BUILD, TABLES

PRACTICES = ["Dual pricing", "Card minimum", "Card surcharge", "Cash discount"]
TYPES = {
    "5812": "Restaurants",
    "5813": "Bars",
    "5814": "Fast food",
    "5462": "Bakeries",
}


def load_starts(merchants: pd.Index) -> pd.DataFrame:
    """Return one row per merchant and one start date per practice."""
    files = [
        BUILD / f"starts_{name}.csv" for name in ["dual", "minimum", "visible"]
    ]
    starts = pd.concat([pd.read_csv(f, parse_dates=["start"]) for f in files])
    table = starts.pivot(
        index="merchant_id", columns="practice", values="start"
    )
    table = table.reindex(index=merchants, columns=PRACTICES)
    table["Any practice"] = table.min(axis=1)
    return table


def count_merchants(starts: pd.DataFrame) -> pd.DataFrame:
    """Count merchants with each practice on the first and last day."""
    counts = pd.DataFrame(
        {
            "April 1": (starts == DAY1).sum(),
            "September 30": starts.notna().sum(),
            "New": (starts > DAY1).sum(),
        }
    )
    counts["April share (%)"] = 100 * counts["April 1"] / len(starts)
    counts["September share (%)"] = 100 * counts["September 30"] / len(starts)
    return counts


def new_by_month(starts: pd.DataFrame) -> pd.DataFrame:
    """Count new starts in each calendar month."""
    months = starts[starts > DAY1].apply(lambda s: s.dt.month.value_counts())
    months = months.fillna(0).astype(int)
    return months.set_axis(months.index.astype(int)).rename_axis("month")


def by_type(has_practice: pd.DataFrame, industry: pd.Series) -> pd.DataFrame:
    """Percentage of merchants using each practice, by type of merchant."""
    groups = has_practice.groupby(industry)
    table = (100 * groups.mean()).round(1)
    table.insert(0, "Merchants", groups.size())
    return table


def new_by_week(starts: pd.DataFrame) -> pd.DataFrame:
    """Count new starts in each week, numbered from 0 on the first day."""
    weeks = starts[starts > DAY1].apply(lambda s: (s - DAY1).dt.days // 7)
    counts = weeks.apply(lambda s: s.value_counts()).reindex(WEEKS)
    return counts.fillna(0).astype(int).rename_axis("week")


def daily_shares(starts: pd.DataFrame) -> pd.DataFrame:
    """Share of merchants that have started each practice by each day."""
    days = pd.date_range(DAY1, LAST_DAY, name="date")
    started = starts.apply(
        lambda s: s.value_counts().reindex(days, fill_value=0).cumsum()
    )
    return started * 100 / len(starts)


def september_card_share(orders: pd.DataFrame, users: pd.Index) -> float:
    """Percentage of September card dollars at merchants with a practice."""
    september = orders[orders["date"].dt.month == 9]
    by_users = september[september["merchant_id"].isin(users)]
    return 100 * by_users["card"].sum() / september["card"].sum()


def card_share_change(
    x: pd.DataFrame, others: pd.Series, start: int, before: int, after: int
) -> float:
    """Change in one merchant's card share around its start, in points.

    `x` has the merchant's card orders and all orders by week. `others` is the
    weekly card share of merchants with no practice. Its change over the same
    weeks is subtracted. The start week itself is left out.
    """
    early = x[(x.index >= start - before) & (x.index < start)]
    late = x[(x.index > start) & (x.index <= start + after)]
    if min(early["size"].sum(), late["size"].sum()) < CARD_USE.min_orders:
        return np.nan
    own = late["sum"].sum() / late["size"].sum()
    own -= early["sum"].sum() / early["size"].sum()
    normal = others[late.index].mean() - others[early.index].mean()
    return 100 * (own - normal)


def card_use_effect(
    orders: pd.DataFrame, starts: pd.DataFrame, before: int, after: int
) -> pd.DataFrame:
    """Average the change in card share over new users of each practice.

    `before` and `after` are the numbers of weeks compared.
    """
    orders = orders[orders["paid"] > 0]
    any_card = orders["tender"] != "CASH"
    weekly = any_card.groupby([orders["merchant_id"], orders["week"]])
    weekly = weekly.agg(["sum", "size"])
    never = starts.index[starts["Any practice"].isna()]
    others = weekly.loc[never].groupby("week").sum()
    others = others["sum"] / others["size"]

    rows = {}
    for practice in PRACTICES:
        new = starts.loc[starts[practice] > DAY1, practice]
        weeks = (new - DAY1).dt.days // 7
        changes = pd.Series(
            [
                card_share_change(
                    weekly.loc[merchant], others, week, before, after
                )
                for merchant, week in weeks.items()
            ]
        ).dropna()
        rows[practice] = {
            "merchants": len(changes),
            "change": changes.mean(),
            "standard error": changes.std() / np.sqrt(len(changes)),
        }
    effect = pd.DataFrame(rows).T.rename_axis("practice").round(1)
    return effect.astype({"merchants": int})


def main() -> None:
    """Save the adoption tables and the change in card use."""
    orders = pd.read_parquet(BUILD / "orders.parquet")
    industry = orders.groupby("merchant_id")["mcc"].first().map(TYPES)
    starts = load_starts(industry.index)
    starts.to_csv(BUILD / "starts_all.csv")
    has_practice = starts.notna()

    tables = {
        "summary": count_merchants(starts),
        "new_by_month": new_by_month(starts),
        "by_type": by_type(has_practice, industry),
        "new_by_week": new_by_week(starts),
        "daily_shares": daily_shares(starts),
    }
    tables["effect"] = card_use_effect(
        orders, starts, CARD_USE.weeks_before, CARD_USE.weeks_after
    )
    for name, table in tables.items():
        table.to_csv(TABLES / f"{name}.csv")
    print(tables["summary"].to_string())
    print(tables["effect"].to_string())

    two = starts.loc[has_practice[PRACTICES].sum(axis=1) == 2, PRACTICES]
    added = (two.max(axis=1) > two.min(axis=1)).sum()
    print("two practices:", len(two), "| added later:", added)
    users = starts.index[has_practice["Any practice"]]
    share = september_card_share(orders, users)
    print("share of September card dollars (%):", round(share, 1))
