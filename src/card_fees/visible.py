"""Identify receipt fees and cash discounts from first observed use.

Adapted from zcyMary/card-fees, code/2_visible.py.
"""

import pandas as pd

from . import discount_audit, surcharge_audit
from .paths import BUILD, TABLES

DAY1 = pd.Timestamp("2025-04-01")


def find_start(
    eligible: pd.DataFrame, fee: str, dates: pd.Series | None = None
) -> pd.Series:
    """Save observed evidence separately from baseline-adjusted adoption dates."""
    used = eligible[eligible[fee] != 0]
    start = used.groupby("merchant_id")["date"].min()
    if dates is None:
        first_order = eligible.groupby("merchant_id")["date"].min()
        dates = start.mask(start.eq(first_order.reindex(start.index)), DAY1)
    elif not dates.index.equals(start.index):
        raise ValueError("Funding dates disagree with observed surcharge merchants.")
    after = eligible[eligible["date"] >= eligible["merchant_id"].map(start)]
    print(
        fee,
        "| merchants:",
        len(start),
        "| new:",
        (dates > DAY1).sum(),
        "| share of later orders with it:",
        (after[fee] != 0).mean(),
    )
    pd.DataFrame(
        {
            "first_hit": start,
            "eligible_after": after.groupby("merchant_id").size(),
            "adherence": after[fee].ne(0).groupby(after.merchant_id).mean(),
        }
    ).to_csv(BUILD / f"{fee}_evidence.csv")
    return dates


def main() -> pd.DataFrame:
    """Identify receipt fees and cash discounts from first observed use."""
    orders = pd.read_parquet(BUILD / "orders.parquet")
    lines = pd.read_parquet(BUILD / "lines.parquet")

    merchant_count = orders["merchant_id"].nunique()
    FLAT = "service fee [0-9]|wellness fee|kitchen appreciation fee"
    OTHER = "^tax$|^sales tax$|^tip$|^service charge"

    text = lines["description"].str.strip().str.lower()
    print("Raw descriptions:", lines["description"].nunique())
    labels = surcharge_audit.classify(text)
    counts, rows = surcharge_audit.compare(labels, lines, text, orders)
    discounts = discount_audit.discover(text, lines.amount, counts)
    discount_audit.compare(discounts, rows, surcharge_audit.payment_counts)
    del rows
    pattern = text.map(labels.pattern)
    lines["type"] = "item"
    lines.loc[text.str.contains(OTHER), "type"] = "other"
    lines.loc[text.str.contains(FLAT), "type"] = "flat"
    lines.loc[text.map(discounts.discount_pattern).notna(), "type"] = "discount"
    lines.loc[pattern.notna(), "type"] = "surcharge"
    print(lines["type"].value_counts())

    amounts = lines.pivot_table(
        index="order_id",
        columns="type",
        values="amount",
        aggfunc="sum",
        fill_value=0,
    )
    orders = orders.merge(amounts, on="order_id")
    on_cash = orders[orders["tender"] == "CASH"]
    on_card = orders[orders["tender"] == "CARD"]
    print("surcharges on cash orders:", (on_cash["surcharge"] != 0).sum())
    print("cash discounts on card orders:", (on_card["discount"] != 0).sum())

    cash_dates = discount_audit.check_orders(orders, DAY1)
    orders = orders[(orders["tender"] != "SPLIT") & (orders["item"] > 0)]
    card = orders[orders["tender"] == "CARD"]
    cash = orders[orders["tender"] == "CASH"]
    funding = surcharge_audit.funding_check(card, DAY1)
    surcharge = find_start(card, "surcharge", funding.any_start.dropna())
    print(
        "Additional merchants:",
        funding.additional.sum(),
        "| earlier starts:",
        funding.earlier.sum(),
    )
    sensitivity = surcharge_audit.sensitivity(
        lines, pattern, card, cash, merchant_count
    )
    if sensitivity.loc[0, "merchants"] != len(surcharge):
        raise ValueError("Surcharge audit disagrees with the adoption list.")
    print(sensitivity.to_string(index=False))
    discount = find_start(cash, "discount")
    if not discount.equals(cash_dates):
        raise ValueError("Discount audit disagrees with adoption dates.")
    find_start(orders, "flat")

    starts = pd.concat(
        [
            pd.DataFrame({"practice": "Card surcharge", "start": surcharge}),
            pd.DataFrame({"practice": "Cash discount", "start": discount}),
        ]
    )
    starts.to_csv(BUILD / "starts_visible.csv")
    late = discount[(discount >= "2025-08-06") & (discount <= "2025-09-01")]
    print("cash discounts started Aug 6 to Sep 1:", len(late))

    charged = card[card["surcharge"] > 0]
    rate = charged["surcharge"] / charged["item"] * 100
    rate = rate.groupby(charged["merchant_id"]).median().round(1)
    debit = charged.loc[charged["funding"].isin(["debit", "prepaid"])]
    on_debit = rate.index.isin(debit["merchant_id"])
    above = rate > 3
    rules = pd.Series(
        {
            "Surcharging merchants": len(rate),
            "Charge debit or prepaid cards": on_debit.sum(),
            "Median rate above 3%": above.sum(),
            "Both": (on_debit & above).sum(),
            "Either": (on_debit | above).sum(),
        },
        name="merchants",
    )
    rules.index.name = "group"
    rules.to_csv(TABLES / "surcharge_rules.csv")
    print(rules.to_string())
    print("surcharge rates:", rate.value_counts().sort_index().to_dict())

    items = lines[(lines["type"] == "item") & (lines["amount"] > 0)]
    items.to_parquet(BUILD / "items.parquet")
    return orders[["merchant_id", "week", "tender", "funding", "surcharge", "discount"]]
