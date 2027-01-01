"""Repeat each test within single weeks, for memo Table 5."""

import numpy as np
import pandas as pd

from .common import center_prices, jump_z
from .config import DAY1, LAST_DAY, SETTINGS, WEEKS
from .paths import BUILD, TABLES

KEY = ["merchant_id", "week"]
DUAL = SETTINGS.dual_pricing
MINIMUM = SETTINGS.card_minimum
# Panel columns and the matching practice names.
LABELS = {
    "surcharge": "Card surcharge",
    "discount": "Cash discount",
    "dual": "Dual pricing",
    "minimum": "Card minimum",
}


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
        used = (g["sum"] > 0).astype("Int8")
        panel[name] = used.where(g["size"] > 0)


def minimum_check(panel: pd.DataFrame, orders: pd.DataFrame) -> None:
    """Repeat the card-minimum test within each week."""
    x = orders[orders.paid > 0]
    x = x.assign(by_card=x.tender.eq("CARD"))

    def count(low: float, high: float) -> pd.DataFrame:
        """Count card orders and all orders from low up to high dollars."""
        kept = x[(x.paid >= low) & (x.paid < high)]
        counts = kept.groupby(KEY).by_card.agg(["sum", "size"])
        return counts[counts["size"] >= MINIMUM.min_orders]

    tests = [
        jump_z(
            count(amount - MINIMUM.band, amount),
            count(amount, amount + MINIMUM.band),
        )
        for amount in MINIMUM.amounts
    ]
    z = pd.concat(tests, axis=1).max(axis=1).reindex(panel.index)
    panel["best_z"] = z
    panel["minimum"] = z.ge(MINIMUM.cutoff).astype("Int8").where(z.notna())


def weekly_premium_t(x: pd.DataFrame) -> float:
    """Return the t statistic of the card premium in one merchant's week."""
    weekday = pd.get_dummies(x.date.dt.dayofweek, drop_first=True, dtype=float)
    hour = pd.get_dummies(x.hour, drop_first=True, dtype=float)
    X = np.column_stack([np.ones(len(x)), weekday, hour, x.card])
    y = x.price.to_numpy()
    coef, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank != X.shape[1] or rank >= len(x):
        return np.nan
    variance = np.sum((y - X @ coef) ** 2) / (len(x) - rank)
    error = np.sqrt(variance * np.linalg.inv(X.T @ X)[-1, -1])
    return coef[-1] / error if error > 1e-12 else np.nan


def dual_check(
    panel: pd.DataFrame, orders: pd.DataFrame, items: pd.DataFrame
) -> None:
    """Repeat the same-item price comparison within each week."""
    x = items.merge(
        orders[KEY + ["date", "order_id", "hour", "tender"]], on="order_id"
    )
    x = x[x.tender != "SPLIT"]
    x = center_prices(x, KEY + ["description"], DUAL.max_price_gap)
    x["card"] = x.tender.eq("CARD").astype(float)
    panel["dual_t"] = np.nan
    for key, group in x.groupby(KEY):
        if min(group.card.sum(), (1 - group.card).sum()) >= DUAL.min_lines:
            panel.loc[key, "dual_t"] = weekly_premium_t(group)
    t = panel.dual_t
    panel["dual"] = t.ge(DUAL.cutoff).astype("Int8").where(t.notna())


def compare_week(g: pd.DataFrame) -> dict[str, float]:
    """Compare one practice's weekly results with its start dates."""
    yes, no, unknown = g.result.eq(1), g.result.eq(0), g.result.isna()
    was_yes = g.previous.eq(1)
    return {
        "days": (g.end.iloc[0] - g.start.iloc[0]).days + 1,
        "yes": yes.sum(),
        "no": no.sum(),
        "unknown": unknown.sum(),
        "pct_observed": 100 * g.result.mean() if g.result.count() else np.nan,
        "original_yes": g.started.sum(),
        "original_yes_unknown": (g.started & unknown).sum(),
        "original_yes_weekly_no": (g.started & no).sum(),
        "weekly_yes_original_no": (~g.started & yes).sum(),
        "transitions_10": (was_yes & no).sum(),
        "transitions_1NA": (was_yes & unknown).sum(),
    }


def report(panel: pd.DataFrame, starts: pd.DataFrame) -> None:
    """Count weekly results and changes from detected to not detected."""
    data = panel.reset_index()
    data["start"] = DAY1 + pd.to_timedelta(data.week * 7, unit="D")
    data["end"] = (data.start + pd.Timedelta(days=6)).clip(upper=LAST_DAY)
    data.to_csv(BUILD / "merchant_week.csv", index=False, na_rep="NA")
    rows = []
    for name, label in LABELS.items():
        x = data[["week", "start", "end"]].assign(
            result=data[name],
            previous=data.groupby("merchant_id")[name].shift(),
            started=data.merchant_id.map(starts[label]).le(data.end),
        )
        for week, g in x.groupby("week"):
            rows.append({"practice": name, "week": week, **compare_week(g)})
    result = pd.DataFrame(rows)
    result.to_csv(BUILD / "weekly_summary.csv", index=False, na_rep="NA")

    total = result[result.days == 7].groupby("practice").sum()
    total = total.drop(columns=["week", "days", "pct_observed"])
    tested = total.yes + total.no
    total["coverage_pct"] = 100 * tested / (tested + total.unknown)
    total.to_csv(TABLES / "full_weeks.csv")
    print(total.to_string())


def main(receipts: pd.DataFrame) -> None:
    """Combine within-week tests with the primary dates for comparison only."""
    orders = pd.read_parquet(BUILD / "orders.parquet")
    items = pd.read_parquet(BUILD / "items.parquet")
    starts = pd.read_csv(BUILD / "starts_all.csv", index_col=0)
    starts = starts.apply(pd.to_datetime)
    panel = pd.DataFrame(
        index=pd.MultiIndex.from_product([starts.index, WEEKS], names=KEY)
    )
    receipt_checks(panel, receipts)
    minimum_check(panel, orders)
    dual_check(panel, orders, items)
    report(panel, starts)
