# Kellogg Predoc

Chengyi Zhou

This project links payments, receipt lines and merchant categories from April through September 2025. It estimates when merchants adopted four payment practices and measures changes in card use.

## 1. Set up the project

The three raw files are included in `data/raw/`, so there is nothing to download. They are unchanged copies of the [exercise files](https://github.com/luluywang/predoc-card-fees-data).

### Set up and run the project with Pixi

1. **If you do not have [Pixi](https://github.com/prefix-dev/pixi#installation), install it.** Run the command for your operating system, then reopen your terminal. You can skip step 2.
   - macOS or Linux: `curl -fsSL https://pixi.sh/install.sh | sh`
   - Windows (PowerShell): `winget install prefix-dev.pixi`
2. **If you already had Pixi, check its version.** Run `pixi --version`. Version 0.40 or later works as it is. Only an older version needs an update:
   - macOS or Linux: `pixi self-update`
   - macOS with Homebrew: `brew upgrade pixi`
   - Windows (PowerShell): `winget upgrade prefix-dev.pixi`
3. **Set up the project environment.** Run `pixi install --locked` from the folder containing `pixi.toml`.
4. **Run the project.** From the same folder, use the second command below to reproduce the full analysis. The [notebook](notebook/exploratory_analysis_and_linkage.ipynb) and tests are optional.

| Step | Command | Writes |
| --- | --- | --- |
| Explore and link the files | `pixi run --locked notebook` | The notebook with fresh outputs |
| Run the full analysis | `pixi run --locked analysis` | Everything in `results/` |
| Test the main rules | `pixi run --locked test` | Nothing, the result is shown in the terminal |

### Alternative setup with pip

To run the analysis without Pixi, use Python 3.12 or later in a fresh environment and run the following commands. They produce the same analysis outputs as the Pixi analysis task.

```sh
python -m pip install -r requirements.txt
python run_all.py
```

## 2. Read the results

`run_all.py` writes everything to `results/`. The table follows the order of the analysis and shows where each file is used in the memo. Files in `build/` are intermediate evidence. They are created on your computer and are not stored on GitHub.

| File in `results/` | What it contains | In the memo |
| --- | --- | --- |
| **Linking the files** | | |
| `tables/linkage.csv` | Matched orders, unmatched payments and receipts, and the shifted-ID check | Section 1 |
| `build/orders.parquet` | One row per paid order, with its receipt total and industry code | |
| `build/lines.parquet` | One row per receipt line | |
| **Surcharges and cash discounts** | | |
| `tables/receipt_checks.csv` | Number of labels, merchants and orders behind each rule | Section 1 |
| `tables/discount_labels.csv` | Orders showing each discount label, by payment type | Table 6 |
| `build/labels.csv` | Every receipt description, its type and the orders that show it, by payment type | Section 1 |
| `build/surcharges.csv` | Each surcharging merchant's start date and orders with the fee, by type of card | |
| `build/items.parquet` | Receipt lines for products only | |
| **Evidence for the surcharge rule** | | |
| `build/description_audit.csv`, `build/fee_candidates.csv` | Every receipt description, and those that could be fees | |
| `build/surcharge_patterns.csv` | The six kinds of surcharge label, counted by payment type | |
| `build/surcharge_review.csv` | Other descriptions that never appear on cash orders | |
| `build/surcharge_funding.csv`, `build/surcharge_combinations.csv` | Surcharges on credit, debit and prepaid cards, by merchant and in total | |
| `build/surcharge_sensitivity.csv`, `build/convenience_check.csv` | Counts with and without convenience fees, and the check on cash orders | |
| `build/surcharge_evidence.csv`, `build/flat_evidence.csv` | First use and later use of surcharges, and of fees charged to everyone | |
| **Evidence for the discount rule** | | |
| `build/discount_candidates.csv`, `build/discount_patterns.csv` | The decision for every description, and the labels selected | |
| `build/discount_review.csv` | Negative or cash-only descriptions that were not selected | |
| `build/discount_card_check.csv`, `build/discount_sensitivity.csv` | Card orders after the first discount, and counts under three rules | |
| `build/discount_evidence.csv` | First use and later use of each merchant's discount | |
| **Dual pricing** | | |
| `build/dual_evidence.csv` | Card premium, test statistics and start date of each tested merchant | Section 1 |
| `build/dual_weaker_after_break.csv` | Merchants whose premium faded but are still counted | Section 2 |
| **Card minimums** | | |
| `tables/minimum_checks.csv` | Merchants found by each version of the test, chance findings and weak cases | Section 1 |
| `build/minimum_evidence.csv` | Largest jump in card use of each tested merchant | Section 1 |
| `build/minimum_size.csv` | Whether the jump remains after controlling for order size | |
| **Adoption** | | |
| `build/starts_receipts.csv`, `build/starts_dual.csv`, `build/starts_minimum.csv` | Start dates by practice | |
| `build/starts_all.csv` | Start dates of every practice for all 1,000 merchants | Source of Tables 1 to 4 |
| `tables/summary.csv` | Merchants using each practice on April 1 and September 30 | Table 1 |
| `tables/new_by_month.csv`, `figures/starts.png` | New starts by month | Table 2, Figure 2 |
| `tables/new_by_week.csv` | New starts by week | Section 2 |
| `tables/by_type.csv` | Share of merchants using each practice, by merchant type | Table 3 |
| `tables/daily_shares.csv`, `figures/prevalence.png` | Share of merchants using each practice on each day | Figure 1 |
| `figures/surcharge_example.png` | Card orders at one merchant before and after its first surcharge | |
| **Did merchants stop?** | | |
| `tables/full_weeks.csv` | Results of the weekly tests, by practice | Table 5 |
| `build/merchant_week.csv`, `build/weekly_summary.csv` | The same tests by merchant and week, and by practice and week | |
| **Card use after adoption** | | |
| `tables/effect.csv` | Change in the share of card orders after adoption | Table 4 |
| `tables/response.csv` | Trend before adoption, and changes in orders, sales and card dollars | Table 4 |
| `tables/effect_windows.csv` | The change with windows of three to twelve weeks | Section 3 |

The median card premium and the share of September card dollars are printed while the analysis runs. `pixi run --locked notebook` also writes `build/frequencies/`, which counts every value in the raw files.

## 3. Repository structure

```text
run_all.py           Runs every step in order
config.yaml          Cutoffs, dates and windows
data/raw/            The three original files
src/card_fees/
  config.py          Reads config.yaml
  paths.py           Folder locations
  common.py          Rules shared by several steps
  data.py            Reads the three raw files
  eda.py             Summary tables shown in the notebook
  linkage.py         Links payments, receipts and merchant categories
  receipts.py        Finds and dates surcharges and cash discounts
  evidence.py        Extra tables for checking the receipt rules by hand
  dual_pricing.py    Finds and dates dual pricing
  card_minimum.py    Finds and dates card minimums
  summary.py         Adoption tables and changes in card use
  weekly.py          Repeats each test week by week
  robustness.py      Checks on card minimums and card use
  plotting.py        Draws the three figures
notebook/            Data exploration and linkage
tests/               Tests of the main rules
results/             Tables and figures
```
