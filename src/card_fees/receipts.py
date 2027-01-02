"""Find and date the practices printed on receipts.

1. Count every receipt description by payment type.
2. Choose surcharges by name. The counts confirm that none is on a cash order.
3. Choose cash discounts from the counts: negative lines that appear on cash
   orders and never on card orders.
4. Date each practice by the first day that its line appears.
"""

import pandas as pd

from .common import start_dates
from .paths import BUILD, TABLES

FUNDING = ["credit", "debit", "prepaid"]
# A wide net for reading by hand. It includes tips, taxes and some menu items.
CANDIDATES = (
    r"\b(?:fee|charge|surcharge|adjustment|processing|credit|service|card|"
    r"debit|payment|levy|gratuity|tip|tax|discount|save|savings)\b|%"
)
SURCHARGES = (
    "surcharge|cc fee|card processing fee|svc fee - card"
    "|convenience fee|non-cash adjustment"
)
# Lines that are neither products nor specific to cards or cash.
OTHER = (
    "^tax$|^sales tax$|^tip$|^service charge|^service fee"
    "|^wellness fee|^kitchen appreciation fee"
)


def count_labels(lines: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    """Count the orders that show each description, by payment type."""
    payment = orders["funding"].where(
        orders["tender"] == "CARD", orders["tender"]
    )
    payment = pd.Series(payment.to_numpy(), index=orders["order_id"])
    used = lines[lines["amount"] != 0].drop_duplicates(["label", "order_id"])
    counts = pd.crosstab(used["label"], used["order_id"].map(payment))
    counts = counts.reindex(
        index=lines["label"].unique(),
        columns=["CASH", *FUNDING, "SPLIT"],
        fill_value=0,
    )
    counts["negative"] = (lines["amount"] < 0).groupby(lines["label"]).sum()
    counts["positive"] = (lines["amount"] > 0).groupby(lines["label"]).sum()
    return counts.sort_index()


def classify(labels: pd.DataFrame) -> pd.Series:
    """Give each description one type."""
    name = labels.index.to_series()
    on_card = labels[FUNDING].sum(axis=1) > 0
    only_negative = (labels["negative"] > 0) & (labels["positive"] == 0)
    kind = pd.Series("item", index=labels.index)
    kind[name.str.contains(OTHER)] = "other"
    kind[only_negative & (labels["CASH"] > 0) & ~on_card] = "discount"
    kind[name.str.contains(SURCHARGES)] = "surcharge"
    return kind


def add_amounts(orders: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
    """Add the total of each line type. Orders without a receipt drop out."""
    totals = lines.pivot_table(
        index="order_id",
        columns="type",
        values="amount",
        aggfunc="sum",
        fill_value=0,
    )
    return orders.merge(totals, on="order_id")


def date_surcharges(card: pd.DataFrame) -> pd.DataFrame:
    """Date each merchant's surcharge and count the orders that show it.

    Each type of card is dated separately, because debit orders without a fee
    cannot show that a credit-only surcharge is new.
    """
    result = {}
    for kind in FUNDING:
        eligible = card[card["funding"] == kind]
        used = eligible[eligible["surcharge"] != 0]
        result[kind] = used.groupby("merchant_id").size()
        result[kind + "_start"] = start_dates(eligible, used)
    result = pd.DataFrame(result)
    result[FUNDING] = result[FUNDING].fillna(0).astype(int)
    starts = [kind + "_start" for kind in FUNDING]
    result["start"] = result[starts].min(axis=1)
    return result.drop(columns=starts)


def count_checks(
    labels: pd.DataFrame,
    lines: pd.DataFrame,
    surcharges: pd.DataFrame,
    card: pd.DataFrame,
    cash: pd.DataFrame,
) -> pd.Series:
    """Count what the memo says about receipt labels and who uses them."""
    chosen = labels.index[labels["type"] == "surcharge"]
    without = lines[
        lines["label"].isin(chosen) & (lines["label"].str[:11] != "convenience")
    ]
    keeps = card[card["order_id"].isin(without["order_id"])]
    only_credit = (surcharges[["debit", "prepaid"]] == 0).all(axis=1)
    discounted = cash[cash["discount"] != 0]
    first = discounted.groupby("merchant_id")["date"].min()
    later = card[card["date"] >= card["merchant_id"].map(first)]
    return pd.Series(
        {
            "Descriptions": len(labels),
            "Descriptions read by hand": labels["candidate"].sum(),
            "Surcharge labels": len(chosen),
            "Cash orders with a surcharge label": labels.loc[
                chosen, "CASH"
            ].sum(),
            "Merchants with a surcharge": len(surcharges),
            "Without convenience fees": keeps["merchant_id"].nunique(),
            "Only on credit cards": only_credit.sum(),
            "On every type of card": (surcharges[FUNDING] > 0)
            .all(axis=1)
            .sum(),
            "Merchants with a cash discount": len(first),
            "Card orders after the first discount": len(later),
            "Of these, with a discount": (later["discount"] != 0).sum(),
        },
        name="count",
    ).rename_axis("check")


def main() -> pd.DataFrame:
    """Save the evidence and start dates, and return the eligible orders."""
    orders = pd.read_parquet(BUILD / "orders.parquet")
    lines = pd.read_parquet(BUILD / "lines.parquet")
    lines["label"] = lines["description"].str.strip().str.lower()

    labels = count_labels(lines, orders)
    labels["candidate"] = labels.index.str.contains(CANDIDATES)
    labels["type"] = classify(labels)
    labels.to_csv(BUILD / "labels.csv")
    lines["type"] = lines["label"].map(labels["type"])
    items = lines[(lines["type"] == "item") & (lines["amount"] > 0)]
    items.to_parquet(BUILD / "items.parquet")

    # Group discount labels that differ only in their rate.
    discounts = labels[labels["type"] == "discount"]
    group = discounts.index.str.replace(r" [\d.]+%$", "", regex=True)
    discounts = discounts.groupby(group)[["CASH", *FUNDING, "SPLIT"]].sum()
    discounts.loc["loyalty reward"] = labels.loc["loyalty reward"]
    discounts.to_csv(TABLES / "discount_labels.csv")

    # A fee can only show on orders with products that are paid one way.
    orders = add_amounts(orders, lines)
    orders = orders[(orders["tender"] != "SPLIT") & (orders["item"] > 0)]
    card = orders[orders["tender"] == "CARD"]
    cash = orders[orders["tender"] == "CASH"]
    surcharges = date_surcharges(card)
    surcharges.to_csv(BUILD / "surcharges.csv")
    checks = count_checks(labels, lines, surcharges, card, cash)
    checks.to_csv(TABLES / "receipt_checks.csv")
    print(checks.to_string())

    starts = {
        "Card surcharge": surcharges["start"],
        "Cash discount": start_dates(cash, cash[cash["discount"] != 0]),
    }
    starts = pd.concat(starts, names=["practice"]).rename("start")
    starts.to_csv(BUILD / "starts_receipts.csv")
    return orders
