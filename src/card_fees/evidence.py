"""Save the evidence behind the surcharge and cash-discount rules.

These tables are for checking the rules by hand. Nothing here feeds into the
results: every step of the analysis runs without this file.
"""

import pandas as pd

from .common import start_dates
from .config import DAY1
from .paths import BUILD
from .receipts import FUNDING, SURCHARGES, add_amounts

PAYMENTS = [*FUNDING, "CASH", "SPLIT"]
# Fees that every customer pays, however the order is paid.
FLAT = "service fee [0-9]|wellness fee|kitchen appreciation fee"


def save(table: pd.DataFrame, name: str) -> None:
    """Save one evidence table."""
    table.to_csv(BUILD / f"{name}.csv")


def count_orders(lines: pd.DataFrame, key: str) -> pd.DataFrame:
    """Count orders by payment type, and merchants, for each label or group."""
    used = lines[lines["amount"] != 0].drop_duplicates([key, "order_id"])
    counts = pd.crosstab(used[key], used["payment"])
    counts = counts.reindex(columns=PAYMENTS, fill_value=0)
    counts["merchants"] = used.groupby(key)["merchant_id"].nunique()
    return counts


def surcharge_labels(lines: pd.DataFrame, labels: pd.DataFrame) -> None:
    """Show every description and how the surcharge labels were chosen."""
    table = lines["description"].value_counts().rename("lines").to_frame()
    table["candidate"] = labels["candidate"]
    table["pattern"] = labels["pattern"]
    counts = count_orders(lines, "description")
    table = table.join(counts.reindex(table.index, fill_value=0))
    save(table, "description_audit")
    save(table[table["candidate"]], "fee_candidates")
    save(count_orders(lines, "pattern"), "surcharge_patterns")

    # Labels that were not chosen although they never appear on cash orders.
    on_card = table[FUNDING].sum(axis=1) > 0
    missed = table["pattern"].isna() & on_card & (table["CASH"] == 0)
    save(table[missed], "surcharge_review")


def discount_labels(lines: pd.DataFrame) -> None:
    """Show the decision for every description and the discounts chosen."""
    amount = lines["amount"]
    signs = {"negative_lines": amount < 0, "positive_lines": amount > 0}
    table = pd.DataFrame(signs).groupby(lines["description"]).sum()
    table = table.join(count_orders(lines, "description"))
    table["card_orders"] = table[FUNDING].sum(axis=1)
    # Later rules replace earlier ones.
    table["decision"] = "selected"
    for decision, rejected in [
        ("also on pure card", table["card_orders"] > 0),
        ("no pure cash evidence", table["CASH"] == 0),
        ("positive amount present", table["positive_lines"] > 0),
        ("no negative amount", table["negative_lines"] == 0),
    ]:
        table.loc[rejected, "decision"] = decision
    chosen = table.index.to_series()[table["decision"] == "selected"]
    groups = chosen.str.replace(r" [\d.]+%$", "", regex=True)
    table["discount_pattern"] = groups
    save(table, "discount_candidates")
    groups = lines["description"].map(groups)
    lines = lines.assign(discount_pattern=groups)
    save(count_orders(lines, "discount_pattern"), "discount_patterns")

    cash_only = (table["CASH"] > 0) & (table["card_orders"] == 0)
    close = cash_only | (table["negative_lines"] > 0)
    missed = table["discount_pattern"].isna()
    save(table[close & missed], "discount_review")


def later_orders(
    eligible: pd.DataFrame, used: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return each merchant's first use, and eligible orders from then on."""
    first = used.groupby("merchant_id")["date"].min()
    later = eligible[eligible["date"] >= eligible["merchant_id"].map(first)]
    return first.rename("first_hit").to_frame(), later


def adherence(eligible: pd.DataFrame, fee: str) -> None:
    """Save the share of eligible orders with the line after its first use."""
    table, later = later_orders(eligible, eligible[eligible[fee] != 0])
    used = (later[fee] != 0).groupby(later["merchant_id"])
    table["eligible_after"] = used.size()
    table["adherence"] = used.mean()
    save(table, f"{fee}_evidence")


def surcharges_by_card(card: pd.DataFrame) -> None:
    """Show which types of card each merchant surcharges, and since when."""
    table = pd.DataFrame(index=sorted(card["merchant_id"].unique()))
    table.index.name = "merchant_id"
    for kind in FUNDING:
        x = card[card["funding"] == kind]
        used = x[x["surcharge"] != 0]
        table[f"{kind}_eligible"] = x.groupby("merchant_id").size()
        table[f"{kind}_hits"] = used.groupby("merchant_id").size()
        table[f"{kind}_first_hit"] = used.groupby("merchant_id")["date"].min()
        table[f"{kind}_start"] = start_dates(x, used)
    starts = table[[f"{kind}_start" for kind in FUNDING]]
    table["any_start"] = starts.min(axis=1)
    # Merchants found, or dated earlier, because of debit or prepaid cards.
    no_credit = table["credit_start"].isna()
    table["additional"] = no_credit & table["any_start"].notna()
    table["earlier"] = table["any_start"] < table["credit_start"]
    later = card[card["date"] >= card["merchant_id"].map(table["any_start"])]
    after = later.groupby(["merchant_id", "funding"]).size().unstack()
    for kind in FUNDING:
        table[f"{kind}_eligible_after"] = after[kind]
    counts = table.columns[table.columns.str.contains("eligible|hits")]
    table[counts] = table[counts].fillna(0).astype(int)

    charged = table[[f"{kind}_hits" for kind in FUNDING]] > 0
    charged.columns = FUNDING
    table["observed_types"] = [
        " + ".join(charged.columns[row]) or "none" for row in charged.to_numpy()
    ]
    save(table, "surcharge_funding")
    every = pd.MultiIndex.from_product([[False, True]] * 3, names=FUNDING)
    totals = charged.value_counts().reindex(every, fill_value=0)
    save(totals.rename("merchants").to_frame(), "surcharge_combinations")


def convenience_fees(
    lines: pd.DataFrame, card: pd.DataFrame, cash: pd.DataFrame, merchants: int
) -> None:
    """Count surcharges without convenience fees, and test them on cash."""
    convenience = lines["pattern"] == "convenience fee"
    other = lines[lines["pattern"].notna() & ~convenience]["order_id"]
    convenience = lines[convenience]["order_id"]
    used = {
        "All patterns": card[card["surcharge"] != 0],
        "Without convenience fee": card[card["order_id"].isin(other)],
    }
    table = pd.DataFrame(
        {"merchants": {k: x["merchant_id"].nunique() for k, x in used.items()}}
    ).rename_axis("rule")
    table["denominator"] = merchants
    table["percent"] = 100 * table["merchants"] / merchants
    save(table, "surcharge_sensitivity")

    used = card[card["order_id"].isin(convenience)]
    table, later = later_orders(cash, used)
    charged = later["order_id"].isin(convenience).groupby(later["merchant_id"])
    table["cash_orders"] = charged.size()
    table["cash_with_fee"] = charged.sum()
    save(table, "convenience_check")


def discount_rules(orders: pd.DataFrame) -> None:
    """Check discounts on card orders, and try other ways to count them."""
    card = orders[orders["tender"] == "CARD"]
    cash = orders[orders["tender"] == "CASH"]
    mixed = orders[orders["tender"] != "CARD"]
    table, later = later_orders(card, cash[cash["discount"] != 0])
    shown = (later["discount"] != 0).groupby(later["merchant_id"])
    table["card_orders"] = shown.size()
    table["card_with_discount"] = shown.sum()
    save(table, "discount_card_check")

    rules = {
        "Cash, nonzero": (cash, cash["discount"] != 0),
        "Cash, negative": (cash, cash["discount"] < 0),
        "Cash or split, nonzero": (mixed, mixed["discount"] != 0),
    }
    starts = {k: start_dates(x, x[used]) for k, (x, used) in rules.items()}
    main = starts["Cash, nonzero"]
    rows = {}
    for rule, dates in starts.items():
        both = main.index.intersection(dates.index)
        rows[rule] = {
            "orders": rules[rule][1].sum(),
            "merchants": len(dates),
            "new": (dates > DAY1).sum(),
            "added": len(dates.index.difference(main.index)),
            "lost": len(main.index.difference(dates.index)),
            "changed_starts": (dates[both] != main[both]).sum(),
        }
    save(pd.DataFrame(rows).T.rename_axis("rule"), "discount_sensitivity")


def main() -> None:
    """Save every evidence table."""
    orders = pd.read_parquet(BUILD / "orders.parquet")
    lines = pd.read_parquet(BUILD / "lines.parquet")
    labels = pd.read_csv(BUILD / "labels.csv", index_col="label")
    labels["pattern"] = labels.index.str.extract(f"({SURCHARGES})")[0].array

    lines["description"] = lines["description"].str.strip().str.lower()
    lines["pattern"] = lines["description"].map(labels["pattern"])
    lines["type"] = lines["description"].map(labels["type"])
    lines.loc[lines["description"].str.contains(FLAT), "type"] = "flat"

    payment = orders["funding"].where(
        orders["tender"] == "CARD", orders["tender"]
    )
    payments = orders[["order_id", "merchant_id"]].assign(payment=payment)
    paid = lines.merge(payments, on="order_id", how="left")
    surcharge_labels(paid, labels)
    discount_labels(paid)

    eligible = add_amounts(orders, lines)
    eligible = eligible[eligible["item"] > 0]
    discount_rules(eligible)
    eligible = eligible[eligible["tender"] != "SPLIT"]
    card = eligible[eligible["tender"] == "CARD"]
    cash = eligible[eligible["tender"] == "CASH"]
    surcharges_by_card(card)
    convenience_fees(lines, card, cash, orders["merchant_id"].nunique())
    adherence(card, "surcharge")
    adherence(cash, "discount")
    adherence(eligible, "flat")
