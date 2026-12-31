# Kellogg Predoc

This project links payments, receipt lines and merchant categories from April through September 2025. It estimates when merchants adopted four payment practices and measures changes in card use.

Read the [research memo](memo/main.pdf) or its [LaTeX source](memo/main.tex).

## 1. Set up the project

Copy the original `data/` directory from the [exercise files](https://github.com/luluywang/predoc-card-fees-data) next to `run_all.py`. Keep `payments.csv.gz`, `line_items.csv.gz` and `merchants.csv` as supplied. A complete set in `data/raw/` takes precedence.

### Set up and run the project with Pixi

1. **Install [Pixi](https://github.com/prefix-dev/pixi#installation) if needed.** Run the command for your operating system, then reopen your terminal.
   - macOS or Linux: `curl -fsSL https://pixi.sh/install.sh | sh`
   - Windows (PowerShell): `winget install prefix-dev.pixi`
2. **Set up the project environment.** Run `pixi install --locked` from the folder containing `pixi.toml`.
3. **Run the project.** From the same folder, use the second row below to reproduce the full analysis. The [notebook](notebook/exploratory_analysis_and_linkage.ipynb) and tests are optional.

| Step | Command | Reads | Writes |
| --- | --- | --- | --- |
| Explore and link | `pixi run --locked notebook` | Three raw files and the notebook | Refreshed notebook, full frequency tables and linked orders, receipt lines and linkage checks |
| Identify practices and analyse card use | `pixi run --locked analysis` | Three raw files | The linked orders, receipt lines and linkage checks, classification evidence, adoption dates, summary tables and figures |
| Test the linkage rules | `pixi run --locked test` | Small examples defined in the tests | Test status in the terminal only |

### Alternative setup with pip

To run the analysis alone with Python 3.12 in a fresh environment, use the following commands. They produce the same analysis outputs as the Pixi analysis task.

```sh
python -m pip install -r requirements.txt
python run_all.py
```

## 2. Read the results

The 52 files below are grouped by purpose. Paths are relative to `results/`. The 15 frequency tables are listed together under one directory.

| Path | What it contains |
| --- | --- |
| **Data and linkage** | |
| `build/frequencies/` | Value counts for each of the 15 raw fields, grouped by source table |
| `build/orders.parquet` | One row per paid order, with card and cash amounts, receipt total and merchant category |
| `build/lines.parquet` | Original receipt lines, including products, taxes, tips and adjustments |
| `build/items.parquet` | Positive-value product lines used to compare card and cash prices |
| `tables/linkage.csv` | Order matches, amount checks, shifted-ID comparisons and merchants without a category |
| **Evidence for each practice** | |
| `build/description_audit.csv` | All normalized receipt labels, line frequencies, candidate flags, pattern assignments and payment counts |
| `build/fee_candidates.csv` | Broad text screen, including possible false positives such as general service fees |
| `build/surcharge_patterns.csv` | Distinct orders by payment type and merchants for each surcharge pattern |
| `build/surcharge_review.csv` | Unmatched descriptions seen on any pure card orders but never on pure cash orders, for manual review |
| `build/surcharge_sensitivity.csv` | Merchant prevalence with and without convenience fees |
| `build/convenience_check.csv` | Eligible cash orders and convenience fees at the same merchants from first card fee onward |
| `build/surcharge_combinations.csv` | Counts for all seven combinations of card types with observed surcharges, plus merchants with no observed surcharge among those with eligible card orders |
| `build/surcharge_funding.csv` | Eligible orders, surcharge hits and timing by credit, debit and prepaid card, with flags for additional merchants and earlier starts |
| `build/merchant_week.csv` | Weekly detections, test statistics and missing evidence by merchant for Table 4 |
| `build/weekly_summary.csv` | Weekly counts and changes in detection status, including the one-day final week |
| `tables/full_weeks.csv` | Coverage and transitions across 26 complete weeks. The suffix _5 requires five eligible orders |
| `build/surcharge_evidence.csv` | First observed surcharge and how often it appeared on eligible card orders across all funding types from that date |
| `build/discount_candidates.csv` | All normalized descriptions, amount signs, payment counts, decision reasons and inferred discount groups |
| `build/discount_patterns.csv` | Distinct nonzero orders and merchants for each cash-discount pattern |
| `build/discount_review.csv` | Unmatched labels with negative lines or cash orders but no pure card orders |
| `build/discount_card_check.csv` | Same-store card orders from the first observed cash discount onward |
| `build/discount_sensitivity.csv` | Changes in orders, merchants and dates under negative-only and split-payment alternatives |
| `build/discount_evidence.csv` | First observed cash discount and how often it appeared on eligible cash orders from that date |
| `build/flat_evidence.csv` | General fees checked separately to avoid counting them as card surcharges |
| `build/dual_evidence.csv` | Estimated card price premium, test statistics and candidate start date for each merchant assessed |
| `build/minimum_evidence.csv` | Best candidate minimum, order counts and card shares on each side, and the size of the jump in standard errors |
| **Adoption dates** | |
| `build/starts_visible.csv` | Estimated start dates for card surcharges and cash discounts |
| `build/starts_dual.csv` | Estimated first week of dual pricing for each qualifying merchant |
| `build/starts_minimum.csv` | Estimated first week of a card minimum for each qualifying merchant |
| `build/starts_all.csv` | One row per merchant, with dates for all four practices and the earliest date across them |
| **Prevalence and card use** | |
| `tables/counts.csv` | Merchant counts on April 1 and September 30, plus new users during the sample |
| `tables/summary.csv` | The same counts with the percentage of merchants using each practice at both dates |
| `tables/new_by_month.csv` | Monthly starts by practice and merchants adopting their first practice each month |
| `tables/daily_shares.csv` | Daily share of merchants using each practice or at least one practice |
| `tables/by_type.csv` | September 30 prevalence by merchant category |
| `tables/effect.csv` | Changes in card use relative to non-adopters, with sample sizes and standard errors |
| **Figures** | |
| `figures/prevalence.png` | Daily prevalence of the four practices from April through September |
| `figures/starts.png` | New users of each practice by month, excluding April 1 users |

The [tables](results/tables) and [figures](results/figures) are included in the repository. The intermediate files in `results/build/` are generated locally and ignored by Git.

## 3. Interpret the results

Paid orders define the sample. Orders without receipts remain in the data. A missing merchant category stays unknown. For conflicting category pairs, the more specific code takes precedence over 5499.

The identification rules follow [card-fees](https://github.com/zcyMary/card-fees). Receipt adjustments identify surcharges and cash discounts. Within-item price differences and jumps in card use around candidate payment totals provide weekly estimates for dual pricing and card minimums. The minimum test uses the total paid, including any tax and tip. Estimated starts assume continued adoption. Merchants may use several practices. Changes in card use are descriptive.

### Checking the surcharge dictionary

The analysis runs all six checks in `surcharge_audit.py` through `visible.py`. It inventories normalized labels, screens broadly for potential fees, compares payment types, groups variants under six analyst-selected patterns, searches outside the dictionary and reruns the count without convenience fees. The raw distinct count prints in the analysis log. The inventory counts all receipt lines. Payment columns count distinct matched orders with a nonzero line, including split payments separately. The sensitivity check uses the main eligible card orders and all payment merchants as its denominator. A label absent from cash orders may still be a tip or a rarely purchased item. The review list is evidence to inspect, not an automatic classification.

### Checking the cash-discount dictionary

The analysis starts with every normalized receipt description. It keeps labels with negative amounts, no positive amounts, at least one nonzero pure cash order and no nonzero pure card order. Zero amounts and split payments do not establish payment specificity. Only after selection does it remove trailing percentages to group variants. The main analysis looks up the exact selected labels. No discount phrase is supplied in advance. A label shared by unrelated merchants could fail this conservative screen. The review file lists rejected reductions and other cash-only labels. The sensitivity table checks negative totals and split payments separately.

### Checking debit and prepaid cards

For each funding type, apply the same nonzero fee rule to matched, single-tender orders with positive merchandise subtotals. The first observed fee is recorded separately from the estimated start. A fee on the first eligible day for that card type is assigned to April 1. The main surcharge date is the earliest of these estimates (`any_start`). Earlier debit orders without fees cannot rule out an existing credit-only surcharge. Counts ending in `_eligible_after` include the start day and show whether each type was observed after adoption. Compare these counts with the corresponding hits. The flags `additional` and `earlier` compare the main all-card estimate with the credit-only benchmark.

### Reading the tables

- `linkage.csv` checks whether receipt totals equal payments to the cent. Shifting each order ID by one provides a comparison for accidental matches.
- `summary.csv` and `daily_shares.csv` use all payment merchants as the denominator. April 1 includes merchants classified as already using a practice. A new start in `new_by_month.csv` excludes those baseline users. “Any practice” counts each merchant once at its first start.
- `by_type.csv` restricts the comparison to the four named merchant categories.
- `effect.csv` reports percentage-point changes in the share of positive orders paid at least partly by card. It compares up to eight prior weeks with seven subsequent weeks, excluding the adoption week and requiring 30 orders on each side. It subtracts the change in average weekly card share among never-users. Standard errors measure dispersion across adopters and do not account for uncertainty in adoption dates.
