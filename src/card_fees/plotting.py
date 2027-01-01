"""Plot prevalence, monthly starts and one merchant's surcharge."""

from calendar import month_abbr

import matplotlib.dates as dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from .config import DAY1, LAST_DAY
from .paths import FIGURES, TABLES

COLORS = ["#1565a2", "#b54d18", "#00836d", "#7549a8"]
# A merchant that starts to surcharge every type of card midway.
EXAMPLE = "M6479"


def show_months(ax: Axes) -> None:
    """Label the study period by month."""
    ax.xaxis.set_major_formatter(dates.DateFormatter("%b"))
    ax.xaxis.set_major_locator(dates.MonthLocator())
    ax.set_xlim(DAY1, LAST_DAY)


def draw_prevalence(ax: Axes, daily: pd.DataFrame) -> None:
    """Draw the share of merchants using each practice on each day."""
    for practice, color in zip(daily, COLORS, strict=True):
        ax.step(
            daily.index,
            daily[practice],
            where="post",
            label=practice,
            color=color,
            lw=2.3,
        )
    show_months(ax)
    ax.set_ylim(0, 15)
    ax.set_ylabel("Share of all merchants (%)")


def draw_starts(ax: Axes, monthly: pd.DataFrame) -> None:
    """Draw the number of new starts in each month."""
    monthly.plot.bar(ax=ax, color=COLORS, width=0.8)
    ax.set_xticklabels([month_abbr[m] for m in monthly.index], rotation=0)
    ax.set_xlabel("")
    ax.set_ylabel("Merchants with a new start")
    ax.set_ylim(0, 20)


def draw_surcharge(ax: Axes, card: pd.DataFrame) -> None:
    """Draw every card order at one merchant, with and without a surcharge."""
    kinds = ["credit", "debit", "prepaid"]
    # Spread the dots vertically so that orders on one day do not overlap.
    spread = np.random.default_rng(0).uniform(-0.26, 0.26, len(card))
    height = card["funding"].map(kinds.index) + spread
    charged = card["surcharge"] > 0
    for label, color, kept in [
        ("No surcharge", "#9aa5ab", ~charged),
        ("Surcharge", COLORS[1], charged),
    ]:
        ax.scatter(
            card["date"][kept],
            height[kept],
            s=14,
            color=color,
            lw=0,
            clip_on=False,
            label=label,
        )
    start = card["date"][charged].min()
    ax.axvline(start, color="#3c474c", lw=1, ls="--")
    day = f"{start:%B} {start.day}"
    ax.annotate(
        f"First surcharge: {day}",
        (start, 2.55),
        xytext=(5, 0),
        textcoords="offset points",
    )
    show_months(ax)
    ax.set_yticks(range(len(kinds)), [kind.capitalize() for kind in kinds])
    ax.set_ylim(-0.5, 3.2)


def finish(ax: Axes, title: str, name: str) -> None:
    """Apply the shared style and save the chart."""
    ax.set_title(title + "  |  2025", loc="left", pad=14, weight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(ncol=4, loc="upper left", frameon=False)
    ax.figure.savefig(FIGURES / f"{name}.png", dpi=200)
    plt.close(ax.figure)


def main(receipts: pd.DataFrame) -> None:
    """Save one chart per file."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    daily = pd.read_csv(
        TABLES / "daily_shares.csv", index_col="date", parse_dates=True
    ).drop(columns="Any practice")
    monthly = pd.read_csv(TABLES / "new_by_month.csv", index_col="month")
    size = {"figsize": (9, 4.8), "layout": "constrained"}

    _, ax = plt.subplots(**size)
    draw_prevalence(ax, daily)
    finish(ax, "Estimated share using each practice", "prevalence")

    _, ax = plt.subplots(**size)
    draw_starts(ax, monthly[daily.columns])
    finish(ax, "New starts by month, excluding baseline users", "starts")

    card = receipts[
        (receipts["merchant_id"] == EXAMPLE) & (receipts["tender"] == "CARD")
    ]
    _, ax = plt.subplots(figsize=(9, 3.1), layout="constrained")
    draw_surcharge(ax, card)
    finish(ax, f"Card orders at merchant {EXAMPLE}", "surcharge_example")
