"""Validate the receipt dictionary without using payment type to define a fee."""

import pandas as pd

from .paths import BUILD


def classify(text: pd.Series) -> pd.DataFrame:
    """Steps 1–2. Inventory the vocabulary and flag broad candidates for review."""
    labels = (
        text.value_counts()
        .rename("lines")
        .rename_axis("description")
        .to_frame()
    )
    descriptions = labels.index.to_series()
    terms = r"\b(?:fee|charge|surcharge|adjustment|processing|credit|service|card|debit|payment|levy|gratuity|tip|tax|discount|save|savings)\b|%"
    labels["candidate"] = descriptions.str.contains(terms)

    # These are analyst choices. Payment comparisons below test their fit.
    patterns = "surcharge|cc fee|card processing fee|svc fee - card"
    patterns += "|convenience fee|non-cash adjustment"
    labels["pattern"] = descriptions.str.extract(f"({patterns})", expand=False)
    return labels


def payment_counts(rows: pd.DataFrame, key: str) -> pd.DataFrame:
    """Count each nonzero label or group once per order, including split tenders."""
    unique = rows.drop_duplicates([key, "order_id"])
    counts = pd.crosstab(unique[key], unique["payment"])
    counts = counts.reindex(
        columns=["credit", "debit", "prepaid", "CASH", "SPLIT"], fill_value=0
    )
    counts["merchants"] = unique.groupby(key)["merchant_id"].nunique()
    return counts


def compare(
    labels: pd.DataFrame,
    lines: pd.DataFrame,
    text: pd.Series,
    orders: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Steps 3–5. Compare tenders, consolidate variants and search for omissions."""
    rows = lines.loc[lines.amount.ne(0), ["order_id"]].copy()
    rows["description"] = text.loc[rows.index]
    payments = orders[["order_id", "merchant_id", "tender", "funding"]].copy()
    payments["payment"] = payments.funding.where(
        payments.tender.eq("CARD"), payments.tender
    )
    rows = rows.merge(
        payments[["order_id", "merchant_id", "payment"]], on="order_id"
    )
    counts = payment_counts(rows, "description").reindex(
        labels.index, fill_value=0
    )
    inventory = labels.join(counts)
    inventory.to_csv(BUILD / "description_audit.csv")
    inventory[inventory.candidate].to_csv(BUILD / "fee_candidates.csv")

    rows["pattern"] = rows.description.map(labels.pattern)
    matched = rows.dropna(subset=["pattern"])
    payment_counts(matched, "pattern").to_csv(BUILD / "surcharge_patterns.csv")

    # Search the entire vocabulary, even labels missed by the broad text screen.
    on_card = inventory[["credit", "debit", "prepaid"]].sum(axis=1).gt(0)
    outside = inventory.pattern.isna() & on_card & inventory.CASH.eq(0)
    inventory[outside].to_csv(BUILD / "surcharge_review.csv")
    print(
        "Normalized labels, candidates, matched labels, review:",
        len(labels),
        labels.candidate.sum(),
        labels.pattern.count(),
        outside.sum(),
    )
    return counts, rows


def sensitivity(
    lines: pd.DataFrame,
    pattern: pd.Series,
    card: pd.DataFrame,
    cash: pd.DataFrame,
    merchant_count: int,
) -> pd.DataFrame:
    """Step 6. Reapply the nonzero order rule with and without convenience fees."""
    rows = []
    for rule, keep in [
        ("All patterns", pattern.notna()),
        (
            "Without convenience fee",
            pattern.notna() & pattern.ne("convenience fee"),
        ),
    ]:
        fees = lines[keep].groupby("order_id").amount.sum()
        hit = card.order_id.map(fees).fillna(0).ne(0)
        n = card.loc[hit, "merchant_id"].nunique()
        rows.append([rule, n, merchant_count, 100 * n / merchant_count])
    result = pd.DataFrame(
        rows, columns=["rule", "merchants", "denominator", "percent"]
    )
    result.to_csv(BUILD / "surcharge_sensitivity.csv", index=False)

    convenience = (
        lines[pattern.eq("convenience fee")].groupby("order_id").amount.sum()
    )
    first = (
        card[card.order_id.map(convenience).fillna(0).ne(0)]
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


def funding_check(card: pd.DataFrame, day1: pd.Timestamp) -> pd.DataFrame:
    """Estimate starts by funding type and retain the earliest for each merchant."""
    kinds = ["credit", "debit", "prepaid"]
    if not card.funding.isin(kinds).all():
        raise ValueError(
            "Review unclassified card funding before comparing starts."
        )
    detail = pd.DataFrame(index=card.groupby("merchant_id").size().index)
    for kind in kinds:
        x = card.loc[card.funding == kind, ["merchant_id", "date", "surcharge"]]
        hit = x[x.surcharge.ne(0)]
        first = x.groupby("merchant_id").date.min()
        observed = hit.groupby("merchant_id").date.min()
        detail[kind + "_eligible"] = (
            x.groupby("merchant_id").size().reindex(detail.index, fill_value=0)
        )
        detail[kind + "_hits"] = (
            hit.groupby("merchant_id")
            .size()
            .reindex(detail.index, fill_value=0)
        )
        detail[kind + "_first_hit"] = observed
        detail[kind + "_start"] = observed.mask(
            observed.eq(first.reindex(observed.index)), day1
        )

    # A fee-free debit order cannot rule out an existing credit-only fee.
    detail["any_start"] = detail[[k + "_start" for k in kinds]].min(axis=1)
    detail["additional"] = detail.credit_start.isna() & detail.any_start.notna()
    detail["earlier"] = detail.any_start.lt(detail.credit_start)
    after = card[card.date.ge(card.merchant_id.map(detail.any_start))]
    counts = (
        after.groupby(["merchant_id", "funding"]).size().unstack(fill_value=0)
    )
    for kind in kinds:
        detail[kind + "_eligible_after"] = counts.reindex(
            index=detail.index, columns=kinds, fill_value=0
        )[kind]
    combinations = pd.MultiIndex.from_product([[False, True]] * 3, names=kinds)
    flags = detail[[k + "_hits" for k in kinds]].gt(0)
    flags.columns = kinds
    detail["observed_types"] = flags.apply(
        lambda row: " + ".join(row.index[row]) or "none", axis=1
    )
    summary = (
        flags.value_counts()
        .reindex(combinations, fill_value=0)
        .rename("merchants")
    )
    summary.to_csv(BUILD / "surcharge_combinations.csv")
    print(summary.to_string())
    detail.to_csv(BUILD / "surcharge_funding.csv")
    return detail
