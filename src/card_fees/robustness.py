"""Stress-test the card-minimum rule and the card-use comparison."""

from dataclasses import replace

import numpy as np
import pandas as pd

from .card_minimum import AMOUNTS, BAND, CUTOFF, scan, strongest
from .config import DAY1, FULL_WEEKS, SETTINGS
from .paths import BUILD, TABLES
from .summary import card_use_effect

RULES = SETTINGS.robustness
WINDOW = SETTINGS.card_use
# The last weeks before a start, used to split earlier trends in two.
RECENT = 4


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


def log_likelihood(X: np.ndarray, y: np.ndarray) -> float:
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
        ratio = 2 * (log_likelihood(jump, y) - log_likelihood(smooth, y))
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

    `prior` is the change in card share before the start, `first` the change
    in the first weeks after it. Both are in points. The others are changes
    in weekly volume, in log points.
    """
    share = x["any_card"] / x["orders"]
    gap = 100 * (share - pool["any_card"] / pool["orders"])
    before = [w for w in x.index if week - WINDOW.weeks_before <= w < week]
    after = [w for w in x.index if week < w <= week + WINDOW.weeks_after]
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
    changes = {}
    for weeks in RULES.windows:
        window = replace(WINDOW, weeks_before=weeks, weeks_after=weeks)
        effect = card_use_effect(orders, starts, window)
        changes[weeks] = effect.set_index("practice")["change"]
    return pd.DataFrame(changes).T.rename_axis("weeks")


def main() -> None:
    """Save every robustness number quoted in the memo."""
    orders = pd.read_parquet(BUILD / "orders.parquet")
    orders = orders[orders["paid"] > 0].copy()
    orders["by_card"] = orders["tender"] == "CARD"
    evidence = pd.read_csv(BUILD / "minimum_evidence.csv", index_col=0)
    starts = pd.read_csv(BUILD / "starts_all.csv", index_col=0)
    starts = starts.apply(pd.to_datetime)

    chance = false_alarms(orders, evidence)
    size = size_check(orders, evidence, starts["Card minimum"])
    size.sort_values("likelihood_ratio").to_csv(BUILD / "minimum_size.csv")
    found = evidence["z"] >= CUTOFF
    late = found & evidence["screen"].eq("after break")
    checks = pd.Series(
        {
            "Qualify over the full period": (found & ~late).sum(),
            "Qualify only after a break": late.sum(),
            "Chance findings per shuffled sample": chance.mean(),
            "Largest number in a shuffled sample": chance.max(),
            "Weak once order size is controlled for": size["weak"].sum(),
        },
        name="merchants",
    )
    checks.index.name = "check"
    checks.to_csv(TABLES / "minimum_checks.csv")
    print(checks.to_string())
    print("weak:", list(size.index[size["weak"]]))

    table = response(orders, starts)
    table.to_csv(TABLES / "response.csv")
    print(table.to_string())

    windows = window_check(orders, starts)
    windows.to_csv(TABLES / "effect_windows.csv")
    print(windows.to_string())
