"""Summarise when merchants adopt each practice and how card use changes."""

import numpy as np
import pandas as pd

from .config import DAY1, LAST_DAY, SETTINGS, WEEKS, CardUse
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
    x: pd.DataFrame,
    others: pd.Series,
    start: pd.Timestamp,
    window: CardUse,
) -> float:
    """Change in one merchant's card share around its start, in points.

    `x` has the merchant's weekly order counts. The change over the same weeks
    at merchants with no practice (`others`) is subtracted.
    """
    week = (start - DAY1).days // 7
    before = x[x["week"].between(week - window.weeks_before, week - 1)]
    after = x[x["week"].between(week + 1, week + window.weeks_after)]
    if min(before["size"].sum(), after["size"].sum()) < window.min_orders:
        return np.nan
    own_before = before["sum"].sum() / before["size"].sum()
    own_after = after["sum"].sum() / after["size"].sum()
    normal = others[after["week"]].mean() - others[before["week"]].mean()
    return (own_after - own_before - normal) * 100


def card_use_effect(
    orders: pd.DataFrame, starts: pd.DataFrame, window: CardUse
) -> pd.DataFrame:
    """Average the change in card share over new users of each practice."""
    orders = orders[orders["paid"] > 0]
    orders = orders.assign(by_card=orders["tender"] != "CASH")
    weekly = (
        orders.groupby(["merchant_id", "week"])["by_card"]
        .agg(["sum", "size"])
        .reset_index()
    )
    never = starts.index[starts["Any practice"].isna()]
    others = weekly[weekly["merchant_id"].isin(never)]
    others = others.groupby("week")[["sum", "size"]].sum()
    others = others["sum"] / others["size"]

    by_merchant = weekly.groupby("merchant_id")
    rows = []
    for practice in PRACTICES:
        new = starts.loc[starts[practice] > DAY1, practice]
        changes = pd.Series(
            [
                card_share_change(
                    by_merchant.get_group(m), others, start, window
                )
                for m, start in new.items()
            ]
        ).dropna()
        error = changes.std() / np.sqrt(len(changes))
        rows.append([practice, len(changes), changes.mean(), error])
    names = ["practice", "merchants", "change", "standard error"]
    return pd.DataFrame(rows, columns=names).round(1)


def main() -> None:
    """Save the adoption tables and the change in card use."""
    orders = pd.read_parquet(BUILD / "orders.parquet")
    industry = orders.groupby("merchant_id")["mcc"].first().map(TYPES)
    starts = load_starts(industry.index)
    starts.to_csv(BUILD / "starts_all.csv")
    has_practice = starts.notna()

    by_type = (has_practice.groupby(industry).mean() * 100).round(1)
    tables = {
        "summary": count_merchants(starts),
        "new_by_month": new_by_month(starts),
        "by_type": by_type,
        "new_by_week": new_by_week(starts),
        "daily_shares": daily_shares(starts),
    }
    for name, table in tables.items():
        table.to_csv(TABLES / f"{name}.csv")
    effect = card_use_effect(orders, starts, SETTINGS.card_use)
    effect.to_csv(TABLES / "effect.csv", index=False)
    for table in [*list(tables.values())[:3], effect]:
        print(table.to_string())

    two = starts.loc[has_practice[PRACTICES].sum(axis=1) == 2, PRACTICES]
    added = (two.max(axis=1) > two.min(axis=1)).sum()
    print("two practices:", len(two), "| added later:", added)
    users = starts.index[has_practice["Any practice"]]
    share = september_card_share(orders, users)
    print("share of September card dollars (%):", round(share, 1))
