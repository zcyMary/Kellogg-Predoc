"""Find merchants that charge more for the same item when paid by card."""

import numpy as np
import pandas as pd

from .common import center_prices
from .config import BREAKS, DAY1, SETTINGS
from .paths import BUILD

RULES = SETTINGS.dual_pricing
# The check for merchants that switched to a receipt fee has less data.
SWITCH_MIN_LINES = 15
SWITCH_CUTOFF = 3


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
    """Compare three stories for one merchant with the BIC.

    Card customers never pay more, always pay the same premium, or pay a
    different premium from some week onward.
    """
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


def prepare_prices(items: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    """Link item lines to payments and centre prices on the merchant's item."""
    columns = ["order_id", "merchant_id", "date", "hour", "week", "tender"]
    items = items.merge(orders[columns], on="order_id")
    items = items[items["tender"] != "SPLIT"]
    items["card"] = (items["tender"] == "CARD").astype(float)
    items["weekday"] = items["date"].dt.day_of_week
    return center_prices(
        items, ["merchant_id", "description"], RULES.max_price_gap
    )


def enough_lines(x: pd.DataFrame, minimum: int) -> bool:
    """Check that both card and cash have enough item lines."""
    return min(x["card"].sum(), (1 - x["card"]).sum()) >= minimum


def check_switchers(items: pd.DataFrame, visible: pd.DataFrame) -> None:
    """Test whether new receipt fees replaced an earlier card premium."""
    switched = []
    for row in visible[visible["start"] > DAY1].itertuples():
        x = items[
            (items["merchant_id"] == row.merchant_id)
            & (items["date"] < row.start)
        ]
        if enough_lines(x, SWITCH_MIN_LINES):
            switched.append(premium(x)[1] >= SWITCH_CUTOFF)
    print("tested for a switch:", len(switched), "| switched:", sum(switched))


def main() -> None:
    """Save the evidence for every tested merchant and the estimated starts."""
    orders = pd.read_parquet(BUILD / "orders.parquet")
    items = pd.read_parquet(BUILD / "items.parquet")
    visible = pd.read_csv(BUILD / "starts_visible.csv", parse_dates=["start"])

    items = prepare_prices(items, orders)
    print("item lines kept:", len(items))
    results = pd.DataFrame(
        {
            merchant: find_dual(x)
            for merchant, x in items.groupby("merchant_id")
            if enough_lines(x, RULES.min_lines)
        }
    ).T
    results.index.name = "merchant_id"
    results.to_csv(BUILD / "dual_evidence.csv")

    # Practices are carried forward, so a clear gap before a break also counts.
    clear = results["t"] >= RULES.cutoff
    faded = (results["t_before"] >= RULES.cutoff) & ~clear
    dual = results[clear | faded]
    print("dual pricing:", len(dual), "| new:", (dual["start"] > DAY1).sum())
    print("median premium (%):", round(dual["premium"].median() * 100, 2))
    results[faded].to_csv(BUILD / "dual_weaker_after_break.csv")
    print("weaker after a break, still counted:", faded.sum())

    check = clear[clear.index.isin(visible["merchant_id"])]
    print("check group:", len(check), "| also flagged:", check.sum())
    check_switchers(items, visible)

    dual[["start"]].assign(practice="Dual pricing").to_csv(
        BUILD / "starts_dual.csv"
    )
