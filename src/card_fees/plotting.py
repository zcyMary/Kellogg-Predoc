"""Plot cumulative prevalence and monthly starts separately."""

import matplotlib.dates as dates
import matplotlib.pyplot as plt
import pandas as pd

from .paths import FIGURES, TABLES

COLORS = ["#1565a2", "#b54d18", "#00836d", "#7549a8"]


def main() -> None:
    """Save one chart per file."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    daily = pd.read_csv(
        TABLES / "daily_shares.csv", index_col="date", parse_dates=True
    )
    practices = daily.columns.drop("Any practice")
    monthly = pd.read_csv(TABLES / "new_by_month.csv", index_col=0)
    for kind in ["prevalence", "starts"]:
        fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
        if kind == "prevalence":
            for label, color in zip(practices, COLORS, strict=True):
                ax.step(
                    daily.index,
                    daily[label],
                    where="post",
                    label=label,
                    color=color,
                    lw=2.3,
                )
            ax.xaxis.set_major_formatter(dates.DateFormatter("%b"))
            ax.xaxis.set_major_locator(dates.MonthLocator())
            ax.set_xlim(daily.index.min(), daily.index.max())
            ax.set_ylim(0, 15)
            ax.set_ylabel("Share of all merchants (%)")
            title = "Estimated share using each practice"
        else:
            monthly[practices].plot.bar(ax=ax, color=COLORS, width=0.8)
            ax.set_xticklabels(
                ["Apr", "May", "Jun", "Jul", "Aug", "Sep"], rotation=0
            )
            ax.set_xlabel("")
            ax.set_ylabel("Merchants with a new start")
            ax.set_ylim(0, 20)
            title = "New starts by month, excluding baseline users"
        ax.set_title(title + "  |  2025", loc="left", pad=14, weight="bold")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.22)
        ax.legend(ncol=4, loc="upper left", frameon=False)
        fig.savefig(FIGURES / f"{kind}.png", dpi=200)
        plt.close(fig)
