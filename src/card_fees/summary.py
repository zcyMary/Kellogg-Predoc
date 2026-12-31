"""Summarise adoption and descriptive changes in card use.

Adapted from zcyMary/card-fees, code/5_summary.py.
"""

import numpy as np
import pandas as pd

from .config import DAY1, LAST_DAY, SETTINGS
from .paths import BUILD, TABLES

WINDOW = SETTINGS.card_use


def main() -> None:
    """Summarise adoption and descriptive changes in card use."""
    orders = pd.read_parquet(BUILD / "orders.parquet")
    files = [
        BUILD / "starts_dual.csv",
        BUILD / "starts_minimum.csv",
        BUILD / "starts_visible.csv",
    ]
    starts = pd.concat([pd.read_csv(f, parse_dates=["start"]) for f in files])

    merchants = orders.groupby("merchant_id")["mcc"].first()
    table = starts.pivot(
        index="merchant_id", columns="practice", values="start"
    )
    table = table.reindex(merchants.index)
    practices = [
        "Dual pricing",
        "Card minimum",
        "Card surcharge",
        "Cash discount",
    ]
    table = table[practices]
    table["Any practice"] = table.min(axis=1)

    summary = pd.DataFrame(
        {
            "April 1": (table == DAY1).sum(),
            "September 30": table.notna().sum(),
            "New": (table > DAY1).sum(),
        }
    )
    summary.to_csv(TABLES / "counts.csv")
    summary["April share (%)"] = 100 * summary["April 1"] / len(table)
    summary["September share (%)"] = 100 * summary["September 30"] / len(table)
    print(summary)
    summary.to_csv(TABLES / "summary.csv")

    months = (
        table[table > DAY1]
        .apply(lambda s: s.dt.month.value_counts())
        .fillna(0)
        .astype(int)
    )
    print(months.to_string())
    months.index = months.index.astype(int)
    months.index.name = "month"
    months.to_csv(TABLES / "new_by_month.csv")

    two = table[table[practices].notna().sum(axis=1) == 2][practices]
    print(
        "two practices:",
        len(two),
        "| added later:",
        (two.max(axis=1) > two.min(axis=1)).sum(),
    )

    NAMES = {
        "5812": "Restaurants",
        "5813": "Bars",
        "5814": "Fast food",
        "5462": "Bakeries",
    }
    by_type = table.notna().groupby(merchants.map(NAMES)).mean() * 100
    print(by_type.round(1).to_string())
    by_type.round(1).to_csv(TABLES / "by_type.csv")

    users = table.index[table["Any practice"].notna()]
    september = orders[orders["date"] >= "2025-09-01"]
    by_users = september[september["merchant_id"].isin(users)]
    share = by_users["card"].sum() / september["card"].sum()
    print("share of September card dollars (%):", round(share * 100, 1))

    orders = orders[orders["paid"] > 0]
    orders["by_card"] = orders["tender"] != "CASH"
    weekly = (
        orders.groupby(["merchant_id", "week"])["by_card"]
        .agg(["sum", "size"])
        .reset_index()
    )
    others = (
        weekly[~weekly["merchant_id"].isin(users)]
        .groupby("week")[["sum", "size"]]
        .sum()
    )
    others = others["sum"] / others["size"]

    def change(merchant: str, start: pd.Timestamp) -> float:
        """Change in card share after the start, minus the change at merchants with no practice."""
        week = (start - DAY1).days // 7
        x = weekly[weekly["merchant_id"] == merchant]
        before = x[x["week"].between(week - WINDOW.weeks_before, week - 1)]
        after = x[x["week"].between(week + 1, week + WINDOW.weeks_after)]
        if min(before["size"].sum(), after["size"].sum()) < WINDOW.min_orders:
            return np.nan
        own_before = before["sum"].sum() / before["size"].sum()
        own_after = after["sum"].sum() / after["size"].sum()
        normal = others[after["week"]].mean() - others[before["week"]].mean()
        return (own_after - own_before - normal) * 100

    rows = []
    for practice in practices:
        new = table.loc[table[practice] > DAY1, practice]
        changes = pd.Series([change(m, s) for m, s in new.items()]).dropna()
        error = changes.std() / np.sqrt(len(changes))
        rows.append([practice, len(changes), changes.mean(), error])
    names = ["practice", "merchants", "change", "standard error"]
    effect = pd.DataFrame(rows, columns=names).round(1)
    print(effect.to_string())
    effect.to_csv(TABLES / "effect.csv", index=False)
    table.to_csv(BUILD / "starts_all.csv")

    days = pd.date_range(DAY1, LAST_DAY, name="date")
    daily = pd.DataFrame(index=days)
    for practice in table:
        counts = table[practice].value_counts().reindex(days, fill_value=0)
        daily[practice] = counts.cumsum() * 100 / len(table)
    daily.to_csv(TABLES / "daily_shares.csv")
