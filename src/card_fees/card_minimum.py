"""Find card minimums from jumps in card use at round purchase amounts.

1. At $5, $10, $15, $20 and $25, compare the share of orders paid by card just
   below and just above the amount.
2. Repeat this on the weeks after each possible start, because a minimum that
   begins midway is diluted in the full period.
3. Keep merchants whose largest jump is at least five standard errors.
4. Date the start by the week that best fits the orders below the amount.
"""

import numpy as np
import pandas as pd

from .common import jump_z
from .config import BREAKS, DAY1, WEEKS
from .config import CARD_MINIMUM as RULES
from .paths import BUILD


def near(orders: pd.DataFrame, amount: int) -> pd.DataFrame:
    """Keep orders within the band around a tested amount."""
    paid = orders["paid"]
    return orders[(paid >= amount - RULES.band) & (paid < amount + RULES.band)]


def scan(orders: pd.DataFrame, amount: int) -> pd.DataFrame:
    """Compare card shares on either side, overall and after each break."""
    x = near(orders, amount)
    side = np.where(x["paid"] < amount, "below", "above")
    counts = x.groupby(["merchant_id", side, "week"])["by_card"].agg(
        ["sum", "size"]
    )
    # One row per merchant and side, one column per week.
    by_week = counts.unstack("week", fill_value=0).reindex(
        columns=pd.MultiIndex.from_product([["sum", "size"], WEEKS]),
        fill_value=0,
    )
    # Week 0 is the full period. The others start at each possible break.
    tables = []
    for first_week in [0, *BREAKS]:
        kept = [w for w in WEEKS if w >= first_week]
        totals = pd.DataFrame(
            {name: by_week[name][kept].sum(axis=1) for name in ["sum", "size"]}
        ).unstack(fill_value=0)
        totals = totals[totals["size"].min(axis=1) >= RULES.min_orders]
        below = totals.xs("below", axis=1, level=1)
        above = totals.xs("above", axis=1, level=1)
        tables.append(
            pd.DataFrame(
                {
                    "below": below["sum"] / below["size"],
                    "n_below": below["size"],
                    "above": above["sum"] / above["size"],
                    "n_above": above["size"],
                    "z": jump_z(below, above),
                    "amount": amount,
                    "week": first_week,
                }
            )
        )
    return pd.concat(tables)


def strongest(table: pd.DataFrame) -> pd.DataFrame:
    """Keep each merchant's largest jump."""
    table = table.sort_values("z", ascending=False, kind="stable")
    return table[~table.index.duplicated()]


def screen(orders: pd.DataFrame) -> pd.DataFrame:
    """Return each merchant's best evidence of a minimum.

    A pooled jump dilutes a practice that begins midway. Merchants that fail
    on the full period can still qualify on the weeks after a break.
    """
    table = pd.concat([scan(orders, amount) for amount in RULES.amounts])
    full = strongest(table[table["week"] == 0])
    late = strongest(table)
    full_z = full["z"].reindex(late.index)
    added = (full_z.fillna(0) < RULES.cutoff) & (late["z"] >= RULES.cutoff)
    best = pd.concat(
        [full.drop(added.index[added], errors="ignore"), late[added]]
    )
    best = best.sort_values("z", ascending=False)
    best["screen"] = np.where(best["week"] > 0, "after break", "full period")
    best["z_full"] = full["z"]
    best["z_any"] = late["z"]
    return best


def log_likelihood(by_card: pd.Series) -> float:
    """How well one constant card share describes a group of orders."""
    n, k = len(by_card), by_card.sum()
    if k == 0 or k == n:
        return 0
    return k * np.log(k / n) + (n - k) * np.log(1 - k / n)


def find_start(orders: pd.DataFrame, amount: int) -> pd.Timestamp:
    """Date one merchant's minimum by comparing two stories with the BIC.

    Either small orders always had their own card share, or they behaved like
    larger orders until some week.
    """
    x = near(orders, amount)
    penalty = np.log(len(x))
    above, below = x[x["paid"] >= amount], x[x["paid"] < amount]
    fit = log_likelihood(above["by_card"]) + log_likelihood(below["by_card"])
    # Story 1: small orders always had their own card share.
    start, best = DAY1, -2 * fit + 2 * penalty
    # Story 2: small orders were like larger ones until this week.
    for week in BREAKS:
        early, late = below[below["week"] < week], below[below["week"] >= week]
        if min(len(early), len(late)) < RULES.min_orders:
            continue
        normal = pd.concat([above["by_card"], early["by_card"]])
        fit = log_likelihood(normal) + log_likelihood(late["by_card"])
        score = -2 * fit + 3 * penalty
        if score < best:
            start, best = DAY1 + pd.Timedelta(weeks=week), score
    return start


def main() -> None:
    """Save the evidence for every tested merchant and the start dates."""
    orders = pd.read_parquet(BUILD / "orders.parquet")
    orders = orders[orders["paid"] > 0]
    orders["by_card"] = orders["tender"] == "CARD"
    best = screen(orders)
    best.to_csv(BUILD / "minimum_evidence.csv")

    minimum = best[best["z"] >= RULES.cutoff].copy()
    by_merchant = orders.groupby("merchant_id")
    minimum["start"] = [
        find_start(by_merchant.get_group(merchant), amount)
        for merchant, amount in minimum["amount"].items()
    ]
    minimum[["start"]].assign(practice="Card minimum").to_csv(
        BUILD / "starts_minimum.csv"
    )
