"""Estimate weekly indicators independently for memo Table 4."""

import numpy as np
import pandas as pd

from .config import DAY1, LAST_DAY, SETTINGS
from .paths import BUILD, TABLES

KEY = ["merchant_id", "week"]
DUAL = SETTINGS.dual_pricing
MINIMUM = SETTINGS.card_minimum


def receipt_checks(panel: pd.DataFrame, orders: pd.DataFrame) -> None:
    """Use all eligible card orders for surcharges and cash orders for discounts."""
    card = orders[orders.tender.eq("CARD")]
    counts = card.groupby(KEY + ["funding"]).size().unstack(fill_value=0)
    for kind in ["credit", "debit", "prepaid"]:
        panel[kind + "_orders"] = counts[kind].reindex(
            panel.index, fill_value=0
        )
    for name, tender in [("surcharge", "CARD"), ("discount", "CASH")]:
        y = orders.loc[orders.tender.eq(tender), KEY + [name]].copy()
        y["hit"] = y[name].ne(0)
        g = (
            y.groupby(KEY)
            .hit.agg(["sum", "size"])
            .reindex(panel.index, fill_value=0)
        )
        panel[name + "_eligible"] = g["size"]
        panel[name + "_hits"] = g["sum"]
        for n in [1, 5]:
            flag = (g["sum"] > 0).astype("Int8").where(g["size"] >= n)
            panel[name if n == 1 else name + "_5"] = flag


def minimum_check(panel: pd.DataFrame, orders: pd.DataFrame) -> None:
    """Repeat the card-minimum test within each week."""
    x = orders[orders.paid > 0].copy()
    x["pure"] = x.tender.eq("CARD")
    tests = []
    for amount in MINIMUM.amounts:

        def side(lo: float, hi: float) -> pd.DataFrame:
            return (
                x[(x.paid >= lo) & (x.paid < hi)]
                .groupby(KEY)
                .pure.agg(["sum", "size"])
            )

        a, b = (
            side(amount - MINIMUM.band, amount),
            side(amount, amount + MINIMUM.band),
        )
        rate = (a["sum"] + b["sum"]) / (a["size"] + b["size"])
        se = np.sqrt(rate * (1 - rate) * (1 / a["size"] + 1 / b["size"]))
        gap = b["sum"] / b["size"] - a["sum"] / a["size"]
        tests.append(
            (gap / se).where(
                (a["size"] >= MINIMUM.min_orders)
                & (b["size"] >= MINIMUM.min_orders)
                & (se > 0)
            )
        )
    z = pd.concat(tests, axis=1).max(axis=1).reindex(panel.index)
    panel["best_z"] = z
    panel["minimum"] = z.ge(MINIMUM.cutoff).astype("Int8").where(z.notna())


def dual_check(
    panel: pd.DataFrame, orders: pd.DataFrame, items: pd.DataFrame
) -> None:
    """Repeat the same-item price comparison within each week."""
    x = items.merge(
        orders[KEY + ["date", "order_id", "hour", "tender"]], on="order_id"
    )
    x = x[x.tender != "SPLIT"].copy()
    x["logprice"] = np.log(x.amount / x.qty)
    groups = KEY + ["description"]
    med = x.groupby(groups).logprice.transform("median")
    x = x[(x.logprice - med).abs() <= DUAL.max_price_gap].copy()
    x["price"] = x.logprice - x.groupby(groups).logprice.transform("mean")
    x["card"] = x.tender.eq("CARD").astype(float)
    counts = x.groupby(KEY).card.agg(["sum", "size"])
    valid = counts[
        (counts["sum"] >= DUAL.min_lines)
        & (counts["size"] - counts["sum"] >= DUAL.min_lines)
    ]
    panel["dual_t"] = np.nan
    for key, g in x.merge(valid.reset_index()[KEY], on=KEY).groupby(KEY):
        time = pd.get_dummies(g.date.dt.dayofweek, drop_first=True, dtype=float)
        hours = pd.get_dummies(g.hour, drop_first=True, dtype=float)
        X = np.column_stack([np.ones(len(g)), time, hours, g.card])
        y = g.price.to_numpy()
        coef, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
        if rank != X.shape[1] or rank >= len(g):
            continue
        var = np.sum((y - X @ coef) ** 2) / (len(g) - rank)
        se = np.sqrt(var * np.linalg.inv(X.T @ X)[-1, -1])
        if se > 1e-12:
            panel.loc[key, "dual_t"] = coef[-1] / se
    t = panel.dual_t
    panel["dual"] = t.ge(DUAL.cutoff).astype("Int8").where(t.notna())


def report(panel: pd.DataFrame, starts: pd.DataFrame) -> None:
    """Count weekly results and changes from detected to not detected."""
    data = panel.reset_index()
    data["start"] = DAY1 + pd.to_timedelta(data.week * 7, unit="D")
    data["end"] = (data.start + pd.Timedelta(days=6)).clip(upper=LAST_DAY)
    data.to_csv(BUILD / "merchant_week.csv", index=False, na_rep="NA")
    rows = []
    for name, label in [
        ("surcharge", "Card surcharge"),
        ("discount", "Cash discount"),
        ("dual", "Dual pricing"),
        ("minimum", "Card minimum"),
        ("surcharge_5", "Card surcharge"),
        ("discount_5", "Cash discount"),
    ]:
        baseline = pd.to_datetime(data.merchant_id.map(starts[label])).le(
            data.end
        )
        last = data.groupby("merchant_id")[name].shift()
        for week, g in data.groupby("week"):
            y = g[name]
            previous = last.loc[g.index]
            fitted = baseline.loc[g.index]
            rows.append(
                dict(
                    practice=name,
                    week=week,
                    days=(g.end.iloc[0] - g.start.iloc[0]).days + 1,
                    yes=y.eq(1).sum(),
                    no=y.eq(0).sum(),
                    unknown=y.isna().sum(),
                    pct_observed=100 * y.mean() if y.count() else np.nan,
                    original_yes=fitted.sum(),
                    original_yes_unknown=(fitted & y.isna()).sum(),
                    original_yes_weekly_no=(fitted & y.eq(0)).sum(),
                    weekly_yes_original_no=(~fitted & y.eq(1)).sum(),
                    transitions_10=(previous.eq(1) & y.eq(0)).sum(),
                    transitions_1NA=(previous.eq(1) & y.isna()).sum(),
                )
            )
    result = pd.DataFrame(rows)
    assert (result.yes + result.no + result.unknown == len(starts)).all()
    result.to_csv(BUILD / "weekly_summary.csv", index=False, na_rep="NA")
    total = result[result.days == 7].groupby("practice").sum(numeric_only=True)
    total = total.drop(columns=["week", "days", "pct_observed"])
    total["coverage_pct"] = (
        100 * (total.yes + total.no) / (total.yes + total.no + total.unknown)
    )
    total.to_csv(TABLES / "full_weeks.csv")
    print(total.to_string())


def main(receipts: pd.DataFrame) -> None:
    """Combine within-week tests with the primary dates for comparison only."""
    orders = pd.read_parquet(BUILD / "orders.parquet")
    items = pd.read_parquet(BUILD / "items.parquet")
    starts = pd.read_csv(BUILD / "starts_all.csv", index_col=0)
    panel = pd.DataFrame(
        index=pd.MultiIndex.from_product([starts.index, range(27)], names=KEY)
    )
    receipt_checks(panel, receipts)
    minimum_check(panel, orders)
    dual_check(panel, orders, items)
    report(panel, starts)
