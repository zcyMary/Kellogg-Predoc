"""Validate the receipt dictionary without using payment type to define a fee."""

import pandas as pd

from .paths import BUILD


def classify(text):
    """Steps 1–2. Inventory the vocabulary and flag broad candidates for review."""
    labels = text.value_counts().rename("lines").rename_axis("description").to_frame()
    descriptions = labels.index.to_series()
    terms = r"\b(?:fee|charge|surcharge|adjustment|processing|credit|service|card|debit|payment|levy|gratuity|tip|tax|discount|save|savings)\b|%"
    labels["candidate"] = descriptions.str.contains(terms)

    # These are analyst choices. Payment comparisons below test their fit.
    patterns = "surcharge|cc fee|card processing fee|svc fee - card"
    patterns += "|convenience fee|non-cash adjustment"
    labels["pattern"] = descriptions.str.extract(f"({patterns})", expand=False)
    return labels


def payment_counts(rows, key):
    """Count each nonzero label or group once per order, including split tenders."""
    unique = rows.drop_duplicates([key, "order_id"])
    counts = pd.crosstab(unique[key], unique["payment"])
    counts = counts.reindex(
        columns=["credit", "debit", "prepaid", "CASH", "SPLIT"], fill_value=0
    )
    counts["merchants"] = unique.groupby(key)["merchant_id"].nunique()
    return counts


def compare(labels, lines, text, orders):
    """Steps 3–5. Compare tenders, consolidate variants and search for omissions."""
    rows = lines.loc[lines.amount.ne(0), ["order_id"]].copy()
    rows["description"] = text.loc[rows.index]
    payments = orders[["order_id", "merchant_id", "tender", "funding"]].copy()
    payments["payment"] = payments.funding.where(
        payments.tender.eq("CARD"), payments.tender
    )
    rows = rows.merge(payments[["order_id", "merchant_id", "payment"]], on="order_id")
    counts = payment_counts(rows, "description").reindex(labels.index, fill_value=0)
    inventory = labels.join(counts)
    inventory.to_csv(BUILD / "description_audit.csv")
    inventory[inventory.candidate].to_csv(BUILD / "fee_candidates.csv")

    rows["pattern"] = rows.description.map(labels.pattern)
    matched = rows.dropna(subset=["pattern"])
    payment_counts(matched, "pattern").to_csv(BUILD / "surcharge_patterns.csv")

    # Search the entire vocabulary, even labels missed by the broad text screen.
    outside = inventory.pattern.isna() & inventory.credit.gt(0) & inventory.CASH.eq(0)
    inventory[outside].to_csv(BUILD / "surcharge_review.csv")
    print(
        "Normalized labels, candidates, matched labels, review:",
        len(labels),
        labels.candidate.sum(),
        labels.pattern.count(),
        outside.sum(),
    )


def sensitivity(lines, pattern, credit, cash, merchant_count):
    """Step 6. Reapply the nonzero order rule with and without convenience fees."""
    rows = []
    for rule, keep in [
        ("All patterns", pattern.notna()),
        ("Without convenience fee", pattern.notna() & pattern.ne("convenience fee")),
    ]:
        fees = lines[keep].groupby("order_id").amount.sum()
        hit = credit.order_id.map(fees).fillna(0).ne(0)
        n = credit.loc[hit, "merchant_id"].nunique()
        rows.append([rule, n, merchant_count, 100 * n / merchant_count])
    result = pd.DataFrame(rows, columns=["rule", "merchants", "denominator", "percent"])
    result.to_csv(BUILD / "surcharge_sensitivity.csv", index=False)

    convenience = lines[pattern.eq("convenience fee")].groupby("order_id").amount.sum()
    first = (
        credit[credit.order_id.map(convenience).fillna(0).ne(0)]
        .groupby("merchant_id")
        .date.min()
    )
    after = cash[cash.date.ge(cash.merchant_id.map(first))]
    check = first.rename("first_hit").to_frame()
    check["cash_orders"] = (
        after.groupby("merchant_id").size().reindex(first.index, fill_value=0)
    )
    charged = after[after.order_id.map(convenience).fillna(0).ne(0)]
    check["cash_with_fee"] = (
        charged.groupby("merchant_id").size().reindex(first.index, fill_value=0)
    )
    check.to_csv(BUILD / "convenience_check.csv")
    return result
