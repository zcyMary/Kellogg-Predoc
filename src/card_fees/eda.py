"""Small inspection tables for the exploratory notebook."""

import pandas as pd


def inventory(**tables: pd.DataFrame) -> pd.DataFrame:
    """Show full dimensions and source headers."""
    return pd.DataFrame(
        [
            {
                "File": name,
                "Rows": len(df),
                "Columns": len(df.columns),
                "Column names": ", ".join(df.columns),
            }
            for name, df in tables.items()
        ]
    ).set_index("File")


def column_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Describe each field before recoding."""
    return pd.DataFrame(
        {
            "Type": df.dtypes.astype(str),
            "Missing": df.isna().sum(),
            "Distinct": df.nunique(),
            "Minimum": df.min(),
            "Maximum": df.max(),
        }
    )


def key_check(df: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    """Count missing keys, repeated keys and identical rows separately."""
    return pd.DataFrame(
        [
            {
                "Key": " + ".join(fields),
                "Rows": len(df),
                "Incomplete": df[fields].isna().any(axis=1).sum(),
                "Extra keys": df.duplicated(fields).sum(),
                "Extra identical rows": df.duplicated().sum(),
            }
        ]
    )


def signs(df: pd.DataFrame) -> pd.DataFrame:
    """Count recorded amounts by sign."""
    amounts = df["amount"]
    return pd.DataFrame(
        [
            {
                "Negative": amounts.lt(0).sum(),
                "Zero": amounts.eq(0).sum(),
                "Positive": amounts.gt(0).sum(),
            }
        ]
    )


def frequencies(df: pd.DataFrame, field: str) -> pd.DataFrame:
    """Count distinct values, keeping missing categories visible."""
    return df[field].value_counts(dropna=False).to_frame("Rows")


def funding_table(pay: pd.DataFrame) -> pd.DataFrame:
    """Distinguish missing cash funding from missing card funding."""
    return pd.crosstab(
        pay.tender, pay.card_funding.fillna("Missing"), margins=True
    )


def payment_counts(pay: pd.DataFrame) -> pd.DataFrame:
    """Count orders by the number of payment records."""
    counts = pay.groupby("order_ref").size()
    return (
        counts.value_counts()
        .sort_index()
        .rename_axis("Payments per order")
        .to_frame("Orders")
    )


def repeated_rows(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Keep all members of each repeated group."""
    return df[df[key].duplicated(keep=False)].sort_values(key, kind="stable")


def payment_mix(repeated: pd.DataFrame) -> pd.DataFrame:
    """Check whether repeated references represent mixed tenders."""
    pairs = repeated.groupby("order_ref").tender.agg(
        lambda x: " + ".join(sorted(x))
    )
    return pairs.value_counts().to_frame("Orders")


def negative_lines(lines: pd.DataFrame) -> pd.DataFrame:
    """Identify the actual descriptions behind negative amounts."""
    return frequencies(lines.loc[lines.amount < 0], "description")


def merchant_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Separate distinct identifier counts from padded records."""
    ids = df.merchant_id
    return pd.Series(
        {
            "Records": len(ids),
            "Padded IDs": ids.ne(ids.str.strip()).sum(),
            "Original IDs": ids.nunique(),
            "Standardised IDs": ids.str.strip().str.upper().nunique(),
        }
    ).to_frame("Count")


def conflicts(pairs: pd.DataFrame, merchants: pd.DataFrame) -> pd.DataFrame:
    """Compare the two original records with the selected industry code."""
    rows = pairs.set_index("merchant_id")[["raw_id", "mcc"]].copy()
    rows["raw_id"] = rows.raw_id.str.replace(" ", "␠", regex=False)
    groups = rows.groupby(level=0)
    audit = groups.first().join(groups.last(), lsuffix="_1", rsuffix="_2")
    return audit.join(merchants.set_index("merchant_id").mcc.rename("kept_mcc"))


def matching_rates(orders: pd.DataFrame) -> pd.DataFrame:
    """Show how receipt coverage differs by tender."""
    counts = orders.groupby("tender").receipt.agg(
        orders="size", matched="count"
    )
    counts["matched_pct"] = (100 * counts.matched / counts.orders).round(2)
    return counts


def quantity_check(lines: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    """Compare two interpretations of amount on multi-unit orders."""
    ids = lines.loc[lines.qty > 1, "order_id"].unique()
    check = orders.loc[orders.order_id.isin(ids) & orders.receipt.notna()]
    alternative = (lines.amount * lines.qty).groupby(lines.order_id).sum()
    wrong = check.order_id.map(alternative)
    return pd.Series(
        {
            "Matched multi-unit orders": len(check),
            "Sum of amounts agrees": (check.paid - check.receipt)
            .abs()
            .lt(0.005)
            .sum(),
            "Sum of amount times quantity agrees": (check.paid - wrong)
            .abs()
            .lt(0.005)
            .sum(),
        }
    ).to_frame("Count")


def directory_coverage(
    orders: pd.DataFrame, merchants: pd.DataFrame
) -> pd.DataFrame:
    """Compare unique sets without duplicating payment rows."""
    paid = set(orders.merchant_id)
    listed = set(merchants.merchant_id)
    return pd.Series(
        {
            "Both": len(paid & listed),
            "Payments only": len(paid - listed),
            "Directory only": len(listed - paid),
        }
    ).to_frame("Merchants")


def save_frequencies(df: pd.DataFrame, name: str) -> None:
    """Keep full counts outside the displayed tables."""
    from .paths import BUILD

    folder = BUILD / "frequencies" / name
    folder.mkdir(parents=True, exist_ok=True)
    for field in df:
        counts = frequencies(df, field)
        assert counts.Rows.sum() == len(df)
        counts.to_parquet(folder / f"{field}.parquet", index=True)
