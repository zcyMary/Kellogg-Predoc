"""Identify receipt fees and cash discounts from first observed use."""

import pandas as pd

from . import discount_audit, surcharge_audit
from .common import start_dates
from .config import DAY1, SETTINGS
from .paths import BUILD, TABLES

FLAT = "service fee [0-9]|wellness fee|kitchen appreciation fee"
OTHER = "^tax$|^sales tax$|^tip$|^service charge"


def find_start(
    eligible: pd.DataFrame, fee: str, dates: pd.Series | None = None
) -> pd.Series:
    """Save the evidence after first use and return the adoption dates."""
    used = eligible[eligible[fee] != 0]
    start = used.groupby("merchant_id")["date"].min()
    if dates is None:
        dates = start_dates(eligible, used)
    elif not dates.index.equals(start.index):
        raise ValueError(
            "Funding dates disagree with observed surcharge merchants."
        )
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


def check_network_rules(card: pd.DataFrame) -> None:
    """Count surcharging merchants that may exceed card-network limits."""
    charged = card[card["surcharge"] > 0]
    rate = charged["surcharge"] / charged["item"] * 100
    rate = rate.groupby(charged["merchant_id"]).median().round(1)
    debit = charged[charged["funding"].isin(["debit", "prepaid"])]
    on_debit = rate.index.isin(debit["merchant_id"])
    limit = SETTINGS.surcharge.rate_limit
    above = rate > limit
    rules = pd.Series(
        {
            "Surcharging merchants": len(rate),
            "Charge debit or prepaid cards": on_debit.sum(),
            f"Median rate above {limit:g}%": above.sum(),
            "Both": (on_debit & above).sum(),
            "Either": (on_debit | above).sum(),
        },
        name="merchants",
    )
    rules.to_csv(TABLES / "surcharge_rules.csv", index_label="group")
    print(rules.to_string())
    print("surcharge rates:", rate.value_counts().sort_index().to_dict())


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
    discount_audit.compare(discounts, rows, surcharge_audit.payment_counts)
    pattern = text.map(labels["pattern"])
    lines["type"] = label_lines(
        text, pattern, text.map(discounts["discount_pattern"])
    )
    print(lines["type"].value_counts())

    # Keep orders paid one way, with a positive amount that a fee could apply to.
    orders = add_amounts(orders, lines)
    cash_dates = discount_audit.check_orders(orders)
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
    surcharge = find_start(card, "surcharge", funding["any_start"].dropna())
    discount = find_start(cash, "discount")
    find_start(orders, "flat")

    # The separate audits must agree with the dates used below.
    sensitivity = surcharge_audit.sensitivity(
        lines, pattern, card, cash, merchant_count
    )
    print(sensitivity.to_string(index=False))
    if sensitivity.loc[0, "merchants"] != len(surcharge):
        raise ValueError("Surcharge audit disagrees with the adoption list.")
    if not discount.equals(cash_dates):
        raise ValueError("Discount audit disagrees with adoption dates.")
    check_network_rules(card)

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
