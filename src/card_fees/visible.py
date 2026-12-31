"""Identify receipt fees and cash discounts from first observed use.

Adapted from zcyMary/card-fees, code/2_visible.py.
"""

import pandas as pd

from . import surcharge_audit
from .paths import BUILD

DAY1 = pd.Timestamp("2025-04-01")


def find_start(eligible: pd.DataFrame, fee: str) -> pd.Series:
    """First day each merchant uses the fee. Day 1 if it is there from the first order."""
    used = eligible[eligible[fee] != 0]
    start = used.groupby("merchant_id")["date"].min()
    first_order = eligible.groupby("merchant_id")["date"].min()
    in_place = start == first_order.reindex(start.index)
    after = eligible[eligible["date"] >= eligible["merchant_id"].map(start)]
    print(
        fee,
        "| merchants:",
        len(start),
        "| new:",
        (~in_place).sum(),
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
    return start.mask(in_place, DAY1)


def main() -> None:
    """Identify receipt fees and cash discounts from first observed use."""
    orders = pd.read_parquet(BUILD / "orders.parquet")
    lines = pd.read_parquet(BUILD / "lines.parquet")

    merchant_count = orders["merchant_id"].nunique()
    DISCOUNT = "cash discount|cash savings|pay cash & save"
    FLAT = "service fee [0-9]|wellness fee|kitchen appreciation fee"
    OTHER = "^tax$|^sales tax$|^tip$|^service charge"

    text = lines["description"].str.strip().str.lower()
    print("Raw descriptions:", lines["description"].nunique())
    labels = surcharge_audit.classify(text)
    surcharge_audit.compare(labels, lines, text, orders)
    pattern = text.map(labels.pattern)
    lines["type"] = "item"
    lines.loc[text.str.contains(OTHER), "type"] = "other"
    lines.loc[text.str.contains(FLAT), "type"] = "flat"
    lines.loc[text.str.contains(DISCOUNT), "type"] = "discount"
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

    orders = orders[(orders["tender"] != "SPLIT") & (orders["item"] > 0)]
    card = orders[orders["tender"] == "CARD"]
    cash = orders[orders["tender"] == "CASH"]
    credit = card[card["funding"] == "credit"]

    surcharge = find_start(credit, "surcharge")
    sensitivity = surcharge_audit.sensitivity(
        lines, pattern, credit, cash, merchant_count
    )
    if sensitivity.loc[0, "merchants"] != len(surcharge):
        raise ValueError("Surcharge audit disagrees with the adoption list.")
    print(sensitivity.to_string(index=False))
    discount = find_start(cash, "discount")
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
    on_debit = charged.loc[charged["funding"] == "debit", "merchant_id"].nunique()
    print("surcharge on debit cards:", on_debit, "| above 3%:", (rate > 3).sum())

    items = lines[(lines["type"] == "item") & (lines["amount"] > 0)]
    items.to_parquet(BUILD / "items.parquet")
