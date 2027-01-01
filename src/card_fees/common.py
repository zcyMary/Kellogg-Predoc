"""Rules shared by several steps, so that each is written only once."""

import numpy as np
import pandas as pd

from .config import DAY1


def start_dates(eligible: pd.DataFrame, used: pd.DataFrame) -> pd.Series:
    """Date each merchant's first use of a practice seen on receipts.

    A merchant whose first eligible order already shows the practice used it
    before the sample began, so its start is the first day of the study.
    """
    first_order = eligible.groupby("merchant_id")["date"].min()
    first_use = used.groupby("merchant_id")["date"].min()
    return first_use.mask(
        first_use.eq(first_order.reindex(first_use.index)), DAY1
    )


def jump_z(below: pd.DataFrame, above: pd.DataFrame) -> pd.Series:
    """Standard errors between two card shares.

    Each table needs the number of card orders in `sum` and of all orders in
    `size`, with one row per group.
    """
    gap = above["sum"] / above["size"] - below["sum"] / below["size"]
    pooled = (below["sum"] + above["sum"]) / (below["size"] + above["size"])
    variance = pooled * (1 - pooled) * (1 / below["size"] + 1 / above["size"])
    error = np.sqrt(variance)
    return (gap / error).where(error > 0)


def center_prices(
    items: pd.DataFrame, groups: list[str], max_gap: float
) -> pd.DataFrame:
    """Express log unit prices relative to the average within each group.

    Lines further than `max_gap` from the group's median price are dropped.
    """
    items = items.assign(price=np.log(items["amount"] / items["qty"]))
    median = items.groupby(groups)["price"].transform("median")
    items = items[(items["price"] - median).abs() <= max_gap]
    mean = items.groupby(groups)["price"].transform("mean")
    return items.assign(price=items["price"] - mean)
