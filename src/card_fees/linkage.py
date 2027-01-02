"""Build one row per paid order, link the three files and test the links."""

import pandas as pd

from .config import DAY1
from .data import load_lines, load_merchants, load_payments
from .paths import BUILD, TABLES


def order_ids(pay: pd.DataFrame) -> pd.Series:
    """Turn references such as ORD-000000001 into the receipts' numbers."""
    ids = pay.order_ref.str.extract(r"^ORD-([0-9]+)$", expand=False).astype(
        "int64"
    )
    if ids.nunique() != pay.order_ref.nunique():
        raise ValueError("Distinct references collapse to one order ID")
    return ids


def standardise(directory: pd.DataFrame) -> pd.DataFrame:
    """Clean IDs and codes. Keep the original ID to show conflicts."""
    return directory.assign(
        raw_id=directory.merchant_id,
        merchant_id=directory.merchant_id.str.strip().str.upper(),
        mcc=directory.mcc.str.strip(),
    )


def resolve(directory: pd.DataFrame) -> pd.DataFrame:
    """Keep one code per merchant, preferring a specific one over 5499."""
    repeated = directory.merchant_id.duplicated(keep=False)
    keep = ~(repeated & directory.mcc.eq("5499"))
    clean = directory.loc[keep, ["merchant_id", "mcc"]]
    if (
        not clean.merchant_id.is_unique
        or len(clean) != directory.merchant_id.nunique()
    ):
        raise ValueError("Unresolved directory conflict")
    return clean


def aggregate(pay: pd.DataFrame) -> pd.DataFrame:
    """Add split payments up to one row per order."""
    if not pay.payment_id.is_unique or pay.payment_id.isna().any():
        raise ValueError("Invalid payment key")
    repeated = pay[pay.order_id.duplicated(keep=False)]
    checks = repeated.groupby("order_id")[
        ["merchant_id", "date", "hour"]
    ].nunique()
    if checks.gt(1).any().any():
        raise ValueError("Inconsistent split payment")
    pay = pay.assign(
        date=pd.to_datetime(pay.date),
        merchant_id=pay.merchant_id.str.strip().str.upper(),
        card=pay.amount.where(pay.tender.eq("CARD"), 0),
        cash=pay.amount.where(pay.tender.eq("CASH"), 0),
    )
    orders = pay.groupby("order_id", as_index=False).agg(
        merchant_id=("merchant_id", "first"),
        date=("date", "first"),
        hour=("hour", "first"),
        payments=("amount", "size"),
        card=("card", "sum"),
        cash=("cash", "sum"),
        funding=("card_funding", "first"),
        tender=("tender", "first"),
        methods=("tender", "nunique"),
    )
    orders.loc[orders.pop("methods") > 1, "tender"] = "SPLIT"
    orders["paid"] = (orders.card + orders.cash).round(2)
    orders["week"] = (orders.date - DAY1).dt.days // 7
    return orders


def receipt_totals(lines: pd.DataFrame) -> pd.Series:
    """Add up every line of each receipt, including taxes and tips."""
    fields = ["order_id", "line_no"]
    if lines[fields].isna().any().any() or lines.duplicated(fields).any():
        raise ValueError("Invalid receipt-line key")
    return lines.groupby("order_id").amount.sum().round(2).rename("receipt")


def link_receipts(orders: pd.DataFrame, receipt: pd.Series) -> pd.DataFrame:
    """Add receipt totals. Orders without a receipt stay in."""
    return orders.join(receipt, on="order_id", validate="one_to_one")


def link_directory(
    orders: pd.DataFrame, directory: pd.DataFrame
) -> pd.DataFrame:
    """Add industry codes. Merchants without one stay in."""
    result = orders.merge(
        directory, how="left", on="merchant_id", validate="many_to_one"
    )
    result["mcc"] = result.mcc.fillna("unknown")
    return result


def validate(
    pay: pd.DataFrame, orders: pd.DataFrame, receipt: pd.Series
) -> pd.DataFrame:
    """Check that nothing is lost and that receipts equal payments.

    Shifting the order IDs by one shows how often a wrong link would agree.
    """
    both = orders.dropna(subset=["receipt"])
    same = (both.paid - both.receipt).abs().lt(0.005)
    wrong = orders.order_id.add(1).map(receipt)
    shifted = (orders.paid - wrong).dropna().abs().lt(0.005)
    if (
        not orders.order_id.is_unique
        or len(orders) != pay.order_ref.nunique()
        or round(orders.paid.sum(), 2) != round(pay.amount.sum(), 2)
        or both.empty
        or not same.all()
    ):
        raise ValueError("Order reconciliation failed")
    return pd.Series(
        {
            "Paid orders": len(orders),
            "Matched": len(both),
            "Payment only": orders.receipt.isna().sum(),
            "Receipt only": (~receipt.index.isin(orders.order_id)).sum(),
            "Equal to the cent": same.sum(),
            "Shifted matches": len(shifted),
            "Shifted equal": shifted.sum(),
            "Merchants without MCC": orders.loc[
                orders.mcc.eq("unknown"), "merchant_id"
            ].nunique(),
        }
    ).to_frame("Count")


def save(
    orders: pd.DataFrame, lines: pd.DataFrame, audit: pd.DataFrame
) -> None:
    """Save the linked orders, the receipt lines and the checks."""
    BUILD.mkdir(exist_ok=True, parents=True)
    TABLES.mkdir(exist_ok=True, parents=True)
    orders.to_parquet(BUILD / "orders.parquet", index=False)
    lines.to_parquet(BUILD / "lines.parquet", index=False)
    audit.to_csv(TABLES / "linkage.csv")


def main() -> None:
    """Link the raw files and save the results, as the notebook does."""
    pay, lines, raw = load_payments(), load_lines(), load_merchants()
    pay["order_id"] = order_ids(pay)
    receipt = receipt_totals(lines)
    orders = link_receipts(aggregate(pay), receipt)
    orders = link_directory(orders, resolve(standardise(raw)))
    save(orders, lines, validate(pay, orders, receipt))
