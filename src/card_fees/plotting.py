"""Plot cumulative prevalence and monthly starts separately."""

from calendar import month_abbr

import matplotlib.dates as dates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes

from .paths import FIGURES, TABLES

COLORS = ["#1565a2", "#b54d18", "#00836d", "#7549a8"]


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
    ax.xaxis.set_major_formatter(dates.DateFormatter("%b"))
    ax.xaxis.set_major_locator(dates.MonthLocator())
    ax.set_xlim(daily.index.min(), daily.index.max())
    ax.set_ylim(0, 15)
    ax.set_ylabel("Share of all merchants (%)")


def draw_starts(ax: Axes, monthly: pd.DataFrame) -> None:
    """Draw the number of new starts in each month."""
    monthly.plot.bar(ax=ax, color=COLORS, width=0.8)
    ax.set_xticklabels([month_abbr[m] for m in monthly.index], rotation=0)
    ax.set_xlabel("")
    ax.set_ylabel("Merchants with a new start")
    ax.set_ylim(0, 20)


def finish(ax: Axes, title: str, name: str) -> None:
    """Apply the shared style and save the chart."""
    ax.set_title(title + "  |  2025", loc="left", pad=14, weight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(ncol=4, loc="upper left", frameon=False)
    ax.figure.savefig(FIGURES / f"{name}.png", dpi=200)
    plt.close(ax.figure)


def main() -> None:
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
