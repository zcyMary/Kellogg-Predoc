"""Find merchants that charge more for the same item when paid by card.

1. Compare the unit price of each item with that item's average price at the
   same merchant.
2. Remove differences explained by weekday, hour and week.
3. Measure how much more card customers pay. Compare no premium, a constant
   premium, and a premium that changes in some week.
4. Keep merchants whose premium is at least four standard errors above zero.
"""

import numpy as np
import pandas as pd

from .common import center_prices
from .config import BREAKS, DAY1
from .config import DUAL_PRICING as RULES
from .paths import BUILD


def remove_time(x: pd.DataFrame, columns: np.ndarray) -> tuple[np.ndarray, int]:
    """Take out the part explained by weekday, hour and week."""
    time = pd.get_dummies(
        x[["weekday", "hour", "week"]].astype(str), drop_first=True
    )
    time = np.column_stack([np.ones(len(x)), time.astype(float)])
    fit, _, rank, _ = np.linalg.lstsq(time, columns, rcond=None)
    return columns - time @ fit, len(x) - rank


def regress(
    price: np.ndarray, X: np.ndarray, df: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Regress price on X. Return coefficients, t-statistics and the SSE."""
    inverse = np.linalg.inv(X.T @ X)
    b = inverse @ X.T @ price
    sse = ((price - X @ b) ** 2).sum()
    se = np.sqrt(np.diag(inverse) * sse / (df - X.shape[1]))
    return b, b / se, sse


def premium(x: pd.DataFrame) -> tuple[float, float]:
    """Return how much more card customers pay, in logs, and its t-statistic."""
    clean, df = remove_time(x, x[["price", "card"]].to_numpy())
    b, t, _ = regress(clean[:, 0], clean[:, 1:], df)
    return b[0], t[0]


def find_dual(x: pd.DataFrame) -> dict:
    """Compare three stories for one merchant with the BIC.

    Card customers never pay more, always pay the same premium, or pay a
    different premium from some week onward. The lowest score wins, and each
    extra premium adds a penalty of log(n).
    """
    n, card, week = len(x), x["card"].to_numpy(), x["week"].to_numpy()
    # Weeks with enough card lines on both sides to test for a change.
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

    # Story 1: the same premium in every week.
    b, t, sse = regress(price, clean[:, [1]], df)
    result = {
        "premium": b[0],
        "t": t[0],
        "t_all": t[0],
        "t_before": np.nan,
        "cash_after": np.nan,
        "start": DAY1,
    }

    # Story 2: no premium at all.
    never = n * np.log((price**2).sum() / n)
    best = n * np.log(sse / n) + np.log(n)
    if never < best:
        best, result["t"] = never, 0

    # Story 3: the premium changes in week w.
    for i, w in enumerate(weeks):
        b2, t2, sse2 = regress(price, clean[:, [2 + i, 2 + len(weeks) + i]], df)
        score = n * np.log(sse2 / n) + 2 * np.log(n)
        if score < best:
            best = score
            # A clear premium before the break means the practice is not new.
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


def prepare_prices(
    items: pd.DataFrame, orders: pd.DataFrame, groups: list[str]
) -> pd.DataFrame:
    """Add payment details to item lines and centre prices within groups."""
    columns = ["order_id", "merchant_id", "date", "hour", "week", "tender"]
    items = items.merge(orders[columns], on="order_id")
    items = items[items["tender"] != "SPLIT"]
    items["card"] = (items["tender"] == "CARD").astype(float)
    items["weekday"] = items["date"].dt.day_of_week
    return center_prices(items, groups, RULES.max_price_gap)


def enough_lines(x: pd.DataFrame) -> bool:
    """Check that both card and cash have enough item lines."""
    return min(x["card"].sum(), (1 - x["card"]).sum()) >= RULES.min_lines


def main() -> None:
    """Save the evidence for every tested merchant and the start dates."""
    orders = pd.read_parquet(BUILD / "orders.parquet")
    items = pd.read_parquet(BUILD / "items.parquet")
    items = prepare_prices(items, orders, ["merchant_id", "description"])
    results = pd.DataFrame(
        {
            merchant: find_dual(x)
            for merchant, x in items.groupby("merchant_id")
            if enough_lines(x)
        }
    ).T
    results.index.name = "merchant_id"
    results.to_csv(BUILD / "dual_evidence.csv")

    # A clear premium before a break also counts, even if it fades later.
    clear = results["t"] >= RULES.cutoff
    faded = (results["t_before"] >= RULES.cutoff) & ~clear
    results[faded].to_csv(BUILD / "dual_weaker_after_break.csv")
    dual = results[clear | faded]
    dual[["start"]].assign(practice="Dual pricing").to_csv(
        BUILD / "starts_dual.csv"
    )

    printed = pd.read_csv(BUILD / "starts_receipts.csv")["merchant_id"]
    print("merchants tested for dual pricing:", len(results))
    print("median premium (%):", round(dual["premium"].median() * 100, 2))
    print("premium faded but still counted:", list(results.index[faded]))
    print(
        "dual pricing at merchants with a receipt practice:",
        dual.index.isin(printed).sum(),
    )
