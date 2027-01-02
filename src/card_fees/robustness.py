"""Check the card-minimum rule and the card-use comparison.

Card minimums: how many merchants pass by chance, with other amounts, with the
bill before tip and tax, and once card use may rise with order size.
Card use: trends before adoption, changes in orders and sales, and other
window lengths.
"""

import numpy as np
import pandas as pd

from .card_minimum import scan, screen, strongest
from .config import CARD_MINIMUM, CARD_USE, DAY1, FULL_WEEKS
from .config import ROBUSTNESS as RULES
from .paths import BUILD, TABLES
from .summary import card_use_effect

AMOUNTS = CARD_MINIMUM.amounts
BAND = CARD_MINIMUM.band
CUTOFF = CARD_MINIMUM.cutoff
# Weeks just before a start, and just after it, used for the trends.
RECENT = 4


def amount_check(orders: pd.DataFrame) -> pd.Series:
    """Repeat the screen on the bill before the tip, and before tip and tax.

    A rule shows up most sharply in the amount that it applies to. All three
    versions use the same orders, those with a receipt.
    """
    lines = pd.read_parquet(BUILD / "lines.parquet")
    name = lines["description"].str.strip().str.lower()
    orders = orders[orders["receipt"].notna()]
    found = {}
    for version, removed in [
        ("With a receipt, total paid", []),
        ("With a receipt, before the tip", ["tip"]),
        ("With a receipt, before tip and tax", ["tip", "tax", "sales tax"]),
    ]:
        extra = lines[name.isin(removed)].groupby("order_id")["amount"].sum()
        extra = orders["order_id"].map(extra).fillna(0)
        bill = orders.assign(paid=(orders["paid"] - extra).round(2))
        found[version] = (screen(bill)["z"] >= CUTOFF).sum()
    return pd.Series(found)


def other_amounts(orders: pd.DataFrame, found: pd.Index) -> int:
    """Count merchants that only qualify at some other whole-dollar amount."""
    others = [
        amount
        for amount in range(BAND + 1, RULES.highest_amount + 1)
        if amount not in AMOUNTS
    ]
    best = strongest(pd.concat([scan(orders, amount) for amount in others]))
    return len(best.index[best["z"] >= CUTOFF].difference(found))


def false_alarms(orders: pd.DataFrame, evidence: pd.DataFrame) -> pd.Series:
    """Shuffle weeks within merchants that fail the full-period screen.

    Shuffling keeps each merchant's order sizes and tenders but removes any
    true break, so merchants that then qualify are chance findings.
    """
    failed = evidence.index[~(evidence["z_full"] >= CUTOFF)]
    x = orders[orders["merchant_id"].isin(failed)].copy()
    lowest, highest = min(AMOUNTS) - BAND, max(AMOUNTS) + BAND
    x = x[x["paid"].between(lowest, highest, inclusive="left")]
    rng = np.random.default_rng(RULES.seed)
    counts = []
    for _ in range(RULES.shuffles):
        order = np.lexsort((rng.random(len(x)), x["merchant_id"]))
        shuffled = x.sort_values("merchant_id", kind="stable")
        shuffled["week"] = x["week"].to_numpy()[order]
        best = strongest(pd.concat([scan(shuffled, a) for a in AMOUNTS]))
        counts.append((best["z"] >= CUTOFF).sum())
    return pd.Series(counts, name="merchants")


def logit_likelihood(X: np.ndarray, y: np.ndarray) -> float:
    """Maximised logit likelihood with a very small ridge for separation."""
    b, ridge = np.zeros(X.shape[1]), 1e-3 * np.eye(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        hessian = X.T @ (X * (p * (1 - p))[:, None]) + ridge
        step = np.linalg.solve(hessian, X.T @ (y - p) - ridge @ b)
        b = b + step
        if np.abs(step).max() < 1e-8:
            break
    p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return (y * np.log(p) + (1 - y) * np.log(1 - p)).sum()


def size_check(
    orders: pd.DataFrame, evidence: pd.DataFrame, starts: pd.Series
) -> pd.DataFrame:
    """Test for a jump after letting card use rise smoothly with order size."""
    rows = []
    x = orders[orders["paid"] <= RULES.max_paid]
    groups = dict(list(x.groupby("merchant_id")))
    for merchant, start in starts.dropna().items():
        g, amount = groups[merchant], evidence.loc[merchant, "amount"]
        size = np.log(g["paid"].to_numpy())
        size = size - size.mean()
        smooth = np.column_stack([np.ones(len(g)), size, size**2])
        active = (g["paid"] < amount) & (g["date"] >= start)
        y = g["by_card"].to_numpy(dtype=float)
        jump = np.column_stack([smooth, active.to_numpy(dtype=float)])
        ratio = 2 * (logit_likelihood(jump, y) - logit_likelihood(smooth, y))
        rows.append([merchant, amount, start, ratio])
    names = ["merchant_id", "amount", "start", "likelihood_ratio"]
    result = pd.DataFrame(rows, columns=names).set_index("merchant_id")
    result["weak"] = result["likelihood_ratio"] < RULES.weak_below
    return result


def weekly_totals(orders: pd.DataFrame) -> pd.DataFrame:
    """Orders, card orders and dollars by merchant for full weeks only."""
    x = orders[orders["week"].isin(FULL_WEEKS)].assign(
        any_card=lambda d: d["tender"] != "CASH"
    )
    return x.groupby(["merchant_id", "week"]).agg(
        orders=("paid", "size"),
        any_card=("any_card", "sum"),
        card_dollars=("card", "sum"),
        sales=("paid", "sum"),
    )


def merchant_response(
    x: pd.DataFrame, pool: pd.DataFrame, week: int
) -> dict[str, float]:
    """Compare one merchant with the pool of merchants without a practice.

    `prior` is the change in card share before the start, and `first` the
    change in the first weeks after it. Both are in points. The others are
    changes in weekly volume after the start, in log points.
    """
    share = x["any_card"] / x["orders"]
    gap = 100 * (share - pool["any_card"] / pool["orders"])
    before = [w for w in x.index if week - CARD_USE.weeks_before <= w < week]
    after = [w for w in x.index if week < w <= week + CARD_USE.weeks_after]
    early = [w for w in before if w < week - RECENT]
    late = [w for w in before if w >= week - RECENT]
    values = {}
    if early and late:
        values["prior"] = gap[late].mean() - gap[early].mean()
    if late:
        values["first"] = gap[after[:RECENT]].mean() - gap[late].mean()
    for name in ["orders", "card_dollars", "sales"]:
        own = x[name][after].mean() / x[name][before].mean()
        usual = pool[name][after].mean() / pool[name][before].mean()
        values[name] = 100 * np.log(own / usual)
    return values


def response(orders: pd.DataFrame, starts: pd.DataFrame) -> pd.DataFrame:
    """Average prior trends and business volume over new users."""
    weekly = weekly_totals(orders)
    never = starts.index[starts["Any practice"].isna()]
    pool = weekly[weekly.index.get_level_values(0).isin(never)]
    pool = pool.groupby("week").sum()
    rows = []
    for practice in starts.columns.drop("Any practice"):
        new = starts.loc[starts[practice] > DAY1, practice]
        values = pd.DataFrame(
            [
                merchant_response(
                    weekly.loc[merchant], pool, (start - DAY1).days // 7
                )
                for merchant, start in new.items()
            ]
        )
        row = {"practice": practice, "merchants": len(values)}
        for name in ["prior", "first", "orders", "card_dollars", "sales"]:
            v = values[name].dropna()
            row[name] = v.mean()
            row[name + "_se"] = v.std() / np.sqrt(len(v))
        rows.append(row)
    return pd.DataFrame(rows).set_index("practice").round(1)


def window_check(orders: pd.DataFrame, starts: pd.DataFrame) -> pd.DataFrame:
    """Repeat the change in card share with shorter and longer windows."""
    changes = {
        weeks: card_use_effect(orders, starts, weeks, weeks)["change"]
        for weeks in RULES.windows
    }
    return pd.DataFrame(changes).T.rename_axis("weeks")


def main() -> None:
    """Save every check quoted in the memo."""
    orders = pd.read_parquet(BUILD / "orders.parquet")
    orders = orders[orders["paid"] > 0]
    orders["by_card"] = orders["tender"] == "CARD"
    evidence = pd.read_csv(BUILD / "minimum_evidence.csv", index_col=0)
    starts = pd.read_csv(BUILD / "starts_all.csv", index_col=0)
    starts = starts.apply(pd.to_datetime)

    size = size_check(orders, evidence, starts["Card minimum"])
    size.to_csv(BUILD / "minimum_size.csv")
    found = evidence[evidence["z"] >= CUTOFF]
    chance = false_alarms(orders, evidence)
    near = evidence["z_any"].between(
        RULES.near_cutoff, CUTOFF, inclusive="left"
    )
    checks = pd.Series(
        {
            "Found over the full period": (found["week"] == 0).sum(),
            "Found only after a break": (found["week"] > 0).sum(),
            "Chance findings per shuffled sample": chance.mean(),
            "Largest number in a shuffled sample": chance.max(),
            "Weak once order size is controlled for": size["weak"].sum(),
            f"Added by a cutoff of {RULES.near_cutoff}": near.sum(),
            "Added by other whole-dollar amounts": other_amounts(
                orders, found.index
            ),
        }
    )
    tables = {
        "minimum_checks": pd.concat([checks, amount_check(orders)])
        .rename("merchants")
        .rename_axis("check")
        .to_frame(),
        "response": response(orders, starts),
        "effect_windows": window_check(orders, starts),
    }
    for name, table in tables.items():
        table.to_csv(TABLES / f"{name}.csv")
        print(table.to_string())
