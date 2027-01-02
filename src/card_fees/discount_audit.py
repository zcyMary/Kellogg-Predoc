"""Find cash-discount labels and test them against how orders were paid.

1. Select labels from the data, not by name: always negative, seen on cash
   orders, and never seen on card orders.
2. Save the decision for every label, including those that were rejected.
3. Check card orders after the first discount, and count merchants under three
   versions of the rule.
"""

import pandas as pd

from .common import start_dates
from .config import DAY1
from .paths import BUILD
from .surcharge_audit import payment_counts


def discover(
    text: pd.Series, amount: pd.Series, counts: pd.DataFrame
) -> pd.DataFrame:
    """Select exact labels by sign and tender, then group trailing rate variants."""
    signs = pd.DataFrame(
        {"negative_lines": amount.lt(0), "positive_lines": amount.gt(0)}
    )
    audit = signs.groupby(text).sum().join(counts)
    audit.index.name = "description"
    audit["card_orders"] = audit[["credit", "debit", "prepaid"]].sum(axis=1)
    # Counts refer to nonzero lines. Split orders do not decide either test.
    # Later rules replace earlier ones.
    audit["decision"] = "selected"
    audit.loc[audit.card_orders.gt(0), "decision"] = "also on pure card"
    audit.loc[audit.CASH.eq(0), "decision"] = "no pure cash evidence"
    audit.loc[audit.positive_lines.gt(0), "decision"] = (
        "positive amount present"
    )
    audit.loc[audit.negative_lines.eq(0), "decision"] = "no negative amount"
    selected = audit.decision.eq("selected")
    # Group labels that differ only in their rate, such as "cash discount 3%".
    names = audit.index.to_series().where(selected)
    audit["discount_pattern"] = names.str.replace(
        r"\s*\(?\d+(?:\.\d+)?\s*%\)?\s*$", "", regex=True
    ).str.strip()
    return audit


def compare(audit: pd.DataFrame, rows: pd.DataFrame) -> None:
    """Save every decision, including rejected reductions and cash-only items."""
    audit.to_csv(BUILD / "discount_candidates.csv")
    patterns = audit.discount_pattern.dropna()
    matches = rows[rows.description.isin(patterns.index)].copy()
    matches["discount_pattern"] = matches.description.map(patterns)
    payment_counts(matches, "discount_pattern").to_csv(
        BUILD / "discount_patterns.csv"
    )
    # Labels that came close but were not selected, for reading by hand.
    cash_only = audit.CASH.gt(0) & audit.card_orders.eq(0)
    review = audit.discount_pattern.isna() & (
        cash_only | audit.negative_lines.gt(0)
    )
    audit[review].to_csv(BUILD / "discount_review.csv")
    print(
        "All labels, negative labels, selected labels, patterns:",
        len(audit),
        audit.negative_lines.gt(0).sum(),
        len(patterns),
        patterns.nunique(),
    )
    print(patterns.to_string())


def check_orders(orders: pd.DataFrame) -> pd.Series:
    """Date cash discounts under three rules and return the main one."""
    eligible = orders[orders["item"].gt(0)]
    cash = eligible[eligible.tender.eq("CASH")]
    mixed = eligible[eligible.tender.isin(["CASH", "SPLIT"])]
    card = eligible[eligible.tender.eq("CARD")]
    # After its first cash discount, a merchant should never give it on card.
    first = cash[cash.discount.ne(0)].groupby("merchant_id").date.min()
    after = card[card.date.ge(card.merchant_id.map(first))]
    check = first.rename("first_hit").to_frame()
    check["card_orders"] = after.groupby("merchant_id").size()
    check["card_with_discount"] = (
        after[after.discount.ne(0)].groupby("merchant_id").size()
    )
    check = check.fillna(0).astype(
        {"card_orders": int, "card_with_discount": int}
    )
    check.to_csv(BUILD / "discount_card_check.csv")
    print("card orders after the first discount:", check["card_orders"].sum())

    # The first rule is the one used. The others show that it hardly matters.
    results = []
    for rule, sample, hit in [
        ("Cash, nonzero", cash, cash.discount.ne(0)),
        ("Cash, negative", cash, cash.discount.lt(0)),
        ("Cash or split, nonzero", mixed, mixed.discount.ne(0)),
    ]:
        dates = start_dates(sample, sample[hit])
        if not results:
            baseline = dates
        common = baseline.index.intersection(dates.index)
        changed = dates.loc[common].ne(baseline.loc[common]).sum()
        results.append(
            [
                rule,
                hit.sum(),
                len(dates),
                (dates > DAY1).sum(),
                len(dates.index.difference(baseline.index)),
                len(baseline.index.difference(dates.index)),
                changed,
            ]
        )
    summary = pd.DataFrame(
        results,
        columns=[
            "rule",
            "orders",
            "merchants",
            "new",
            "added",
            "lost",
            "changed_starts",
        ],
    )
    summary.to_csv(BUILD / "discount_sensitivity.csv", index=False)
    print(summary.to_string(index=False))
    return baseline
