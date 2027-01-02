"""Date the practices printed on receipts: surcharges and cash discounts.

1. Give each receipt line a type, using the two label audits.
2. Add up each type within an order, and keep orders on which a fee could show.
3. Date each practice by the first day that its line appears.
"""

import pandas as pd

from . import discount_audit, surcharge_audit
from .paths import BUILD

# Fees that every customer pays, so they say nothing about cards.
FLAT = "service fee [0-9]|wellness fee|kitchen appreciation fee"
# Taxes, tips and service charges, which are not products.
OTHER = "^tax$|^sales tax$|^tip$|^service charge"


def save_evidence(eligible: pd.DataFrame, fee: str) -> None:
    """Save each merchant's first use and how often it is used afterwards."""
    first = eligible[eligible[fee] != 0].groupby("merchant_id")["date"].min()
    after = eligible[eligible["date"] >= eligible["merchant_id"].map(first)]
    used = (after[fee] != 0).groupby(after["merchant_id"])
    pd.DataFrame(
        {
            "first_hit": first,
            "eligible_after": used.size(),
            "adherence": used.mean(),
        }
    ).to_csv(BUILD / f"{fee}_evidence.csv")


def label_lines(
    text: pd.Series, surcharge: pd.Series, discount: pd.Series
) -> pd.Series:
    """Give each receipt line one type. Later rules replace earlier ones."""
    kind = pd.Series("item", index=text.index)
    kind[text.str.contains(OTHER)] = "other"
    kind[text.str.contains(FLAT)] = "flat"
    kind[discount.notna()] = "discount"
    kind[surcharge.notna()] = "surcharge"
    return kind


def add_amounts(orders: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
    """Add one column per line type. Orders without a receipt drop out."""
    amounts = lines.pivot_table(
        index="order_id",
        columns="type",
        values="amount",
        aggfunc="sum",
        fill_value=0,
    )
    orders = orders.merge(amounts, on="order_id")
    on_cash = orders.loc[orders["tender"] == "CASH", "surcharge"]
    on_card = orders.loc[orders["tender"] == "CARD", "discount"]
    print("surcharges on cash orders:", (on_cash != 0).sum())
    print("cash discounts on card orders:", (on_card != 0).sum())
    return orders


def main() -> pd.DataFrame:
    """Date surcharges and cash discounts, and return the eligible orders."""
    orders = pd.read_parquet(BUILD / "orders.parquet")
    lines = pd.read_parquet(BUILD / "lines.parquet")
    merchant_count = orders["merchant_id"].nunique()

    # Decide which descriptions are surcharges and which are cash discounts.
    text = lines["description"].str.strip().str.lower()
    print("Raw descriptions:", lines["description"].nunique())
    labels = surcharge_audit.classify(text)
    counts, rows = surcharge_audit.compare(labels, lines, text, orders)
    discounts = discount_audit.discover(text, lines["amount"], counts)
    discount_audit.compare(discounts, rows)
    pattern = text.map(labels["pattern"])
    lines["type"] = label_lines(
        text, pattern, text.map(discounts["discount_pattern"])
    )
    print(lines["type"].value_counts())

    # Keep orders paid one way, with a positive amount that a fee could apply to.
    orders = add_amounts(orders, lines)
    discount = discount_audit.check_orders(orders)
    orders = orders[(orders["tender"] != "SPLIT") & (orders["item"] > 0)]
    card = orders[orders["tender"] == "CARD"]
    cash = orders[orders["tender"] == "CASH"]

    funding = surcharge_audit.funding_check(card)
    print(
        "Additional merchants:",
        funding["additional"].sum(),
        "| earlier starts:",
        funding["earlier"].sum(),
    )
    surcharge = funding["any_start"].dropna()
    sensitivity = surcharge_audit.sensitivity(
        lines, pattern, card, merchant_count
    )
    print(sensitivity.to_string(index=False))
    surcharge_audit.convenience_check(
        lines[pattern == "convenience fee"], card, cash
    )

    # Evidence for each fee. Flat fees are only shown for comparison.
    save_evidence(card, "surcharge")
    save_evidence(cash, "discount")
    save_evidence(orders, "flat")

    # One start date per merchant and practice, used by the later steps.
    starts = pd.concat(
        [
            pd.DataFrame({"practice": "Card surcharge", "start": surcharge}),
            pd.DataFrame({"practice": "Cash discount", "start": discount}),
        ]
    )
    starts.to_csv(BUILD / "starts_visible.csv")
    items = lines[(lines["type"] == "item") & (lines["amount"] > 0)]
    items.to_parquet(BUILD / "items.parquet")
    return orders[
        [
            "merchant_id",
            "date",
            "week",
            "tender",
            "funding",
            "surcharge",
            "discount",
        ]
    ]
