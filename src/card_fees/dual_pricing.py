"""Fit merchant price premiums after removing time effects.

Adapted from zcyMary/card-fees, code/3_dual.py.
"""

import numpy as np
import pandas as pd

from .config import BREAKS, DAY1, SETTINGS
from .paths import BUILD

RULES = SETTINGS.dual_pricing


def remove_time(x: pd.DataFrame, columns: np.ndarray) -> tuple[np.ndarray, int]:
    """Take out the part explained by weekday, hour and week."""
    time = pd.get_dummies(
        x[["weekday", "hour", "week"]].astype(str), drop_first=True
    )
    time = np.column_stack([np.ones(len(x)), time.astype(float)])
    fit, _, rank, _ = np.linalg.lstsq(time, columns, rcond=None)
    return columns - time @ fit, len(x) - rank


def regress(price: np.ndarray, X: np.ndarray, df: int) -> tuple:
    """Regression of price on X. Returns coefficients, t-statistics and squared errors."""
    inverse = np.linalg.inv(X.T @ X)
    b = inverse @ X.T @ price
    sse = ((price - X @ b) ** 2).sum()
    se = np.sqrt(np.diag(inverse) * sse / (df - X.shape[1]))
    return b, b / se, sse


def premium(x: pd.DataFrame) -> tuple[float, float]:
    """How much more card customers pay at one merchant, and the t-statistic."""
    clean, df = remove_time(x, x[["price", "card"]].to_numpy())
    b, t, _ = regress(clean[:, 0], clean[:, 1:], df)
    return b[0], t[0]


def find_dual(x: pd.DataFrame) -> dict:
    """Compare three stories: never, always, or starting in some week."""
    n, card, week = len(x), x["card"].to_numpy(), x["week"].to_numpy()
    weeks = [
        w
        for w in BREAKS
        if min(card[week < w].sum(), card[week >= w].sum())
        >= RULES.min_lines_per_side
    ]
    before = [card * (week < w) for w in weeks]
    after = [card * (week >= w) for w in weeks]
    clean, df = remove_time(
        x, np.column_stack([x["price"], card] + before + after)
    )
    price = clean[:, 0]
    b, t, sse = regress(price, clean[:, [1]], df)
    result = {
        "premium": b[0],
        "t": t[0],
        "t_all": t[0],
        "t_before": np.nan,
        "cash_after": np.nan,
        "start": DAY1,
    }
    never = n * np.log((price**2).sum() / n)
    best = n * np.log(sse / n) + np.log(n)
    if never < best:
        best, result["t"] = never, 0
    for i, w in enumerate(weeks):
        b2, t2, sse2 = regress(price, clean[:, [2 + i, 2 + len(weeks) + i]], df)
        score = n * np.log(sse2 / n) + 2 * np.log(n)
        if score < best:
            best = score
            start = (
                DAY1 + pd.Timedelta(weeks=w)
                if t2[0] < RULES.prior_cutoff
                else DAY1
            )
            result.update(
                premium=b2[1],
                t=t2[1],
                t_before=t2[0],
                cash_after=(1 - card[week >= w]).sum(),
                start=start,
            )
    return result


def main() -> None:
    """Fit merchant price premiums after removing time effects."""
    orders = pd.read_parquet(BUILD / "orders.parquet")
    items = pd.read_parquet(BUILD / "items.parquet")
    visible = pd.read_csv(BUILD / "starts_visible.csv", parse_dates=["start"])

    columns = ["order_id", "merchant_id", "date", "hour", "week", "tender"]
    items = items.merge(orders[columns], on="order_id")
    items = items[items["tender"] != "SPLIT"]
    items["price"] = np.log(items["amount"] / items["qty"])
    items["card"] = (items["tender"] == "CARD").astype(float)
    items["weekday"] = items["date"].dt.day_of_week

    same_item = ["merchant_id", "description"]
    middle = items.groupby(same_item)["price"].transform("median")
    items = items[(items["price"] - middle).abs() <= RULES.max_price_gap]
    items["price"] = items["price"] - items.groupby(same_item)[
        "price"
    ].transform("mean")
    print("item lines kept:", len(items))

    results = {}
    for merchant, x in items.groupby("merchant_id"):
        if min(x["card"].sum(), (1 - x["card"]).sum()) >= RULES.min_lines:
            results[merchant] = find_dual(x)
    results = pd.DataFrame(results).T
    results.index.name = "merchant_id"

    results.to_csv(BUILD / "dual_evidence.csv")
    # Practices are carried forward, so a clear gap before a break also counts.
    earlier = (results["t_before"] >= RULES.cutoff) & (
        results["t"] < RULES.cutoff
    )
    dual = results[(results["t"] >= RULES.cutoff) | earlier]
    print("dual pricing:", len(dual), "| new:", (dual["start"] > DAY1).sum())
    print("median premium (%):", round(dual["premium"].median() * 100, 2))

    check = results[results.index.isin(visible["merchant_id"])]
    print(
        "check group:",
        len(check),
        "| also flagged:",
        (check["t"] >= RULES.cutoff).sum(),
    )

    faded = results[earlier]
    faded.to_csv(BUILD / "dual_weaker_after_break.csv")
    print("weaker after a break, still counted:")
    print(faded.astype({"t": float, "t_before": float}).to_string())

    swapped = []
    for row in visible[visible["start"] > DAY1].itertuples():
        x = items[
            (items["merchant_id"] == row.merchant_id)
            & (items["date"] < row.start)
        ]
        if x["card"].sum() >= 15 and (1 - x["card"]).sum() >= 15:
            swapped.append(premium(x)[1] >= 3)
    print("tested for a swap:", len(swapped), "| swapped:", sum(swapped))

    dual = dual[["start"]].assign(practice="Dual pricing")
    dual.to_csv(BUILD / "starts_dual.csv")
