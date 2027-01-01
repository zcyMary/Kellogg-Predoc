# Kellogg Predoc

Chengyi Zhou

This project links payments, receipt lines and merchant categories from April through September 2025. It estimates when merchants adopted four payment practices and measures changes in card use.

## 1. Set up the project

Copy the original `data/` directory from the [exercise files](https://github.com/luluywang/predoc-card-fees-data) next to `run_all.py`. Keep `payments.csv.gz`, `line_items.csv.gz` and `merchants.csv` as supplied. A complete set in `data/raw/` takes precedence.

### Set up and run the project with Pixi

1. **If you do not have [Pixi](https://github.com/prefix-dev/pixi#installation), install it.** Run the command for your operating system, then reopen your terminal. You can skip step 2.
   - macOS or Linux: `curl -fsSL https://pixi.sh/install.sh | sh`
   - Windows (PowerShell): `winget install prefix-dev.pixi`
2. **If you already had Pixi, check its version.** Run `pixi --version`. Version 0.40 or later works as it is. Only an older version needs an update, using the command that matches how you installed it:
   - Installed with the macOS or Linux command in step 1: `pixi self-update`
   - Installed with Homebrew: `brew upgrade pixi`
   - Installed with winget on Windows: `winget upgrade prefix-dev.pixi`
3. **Set up the project environment.** Run `pixi install --locked` from the folder containing `pixi.toml`.
4. **Run the project.** From the same folder, use the second row below to reproduce the full analysis. The [notebook](notebook/exploratory_analysis_and_linkage.ipynb) and tests are optional.

| Step | Command | Reads | Writes |
| --- | --- | --- | --- |
| Explore and link | `pixi run --locked notebook` | Three raw files and the notebook | Refreshed notebook, full frequency tables and linked orders, receipt lines and linkage checks |
| Identify practices and analyse card use | `pixi run --locked analysis` | Three raw files | The linked orders, receipt lines and linkage checks, classification evidence, adoption dates, summary tables and figures |
| Test the main rules | `pixi run --locked test` | Small examples defined in the tests | Test status in the terminal only |

The lock file covers Windows, macOS (Intel and Apple silicon) and Linux (x86-64 and ARM). It was tested with Pixi 0.40 to 0.87.

- An error such as ``unknown field `workspace` `` means that Pixi is too old. Update it as in step 2.
- Recent versions may suggest upgrading the lock file. The message is harmless and needs no action.
- If you cannot update Pixi, use the setup with pip below.

### Alternative setup with pip

To run the analysis without Pixi, use Python 3.12 or later in a fresh environment and run the following commands. They produce the same analysis outputs as the Pixi analysis task.

```sh
python -m pip install -r requirements.txt
python run_all.py
```

### Change a setting

Cutoffs, sample dates and comparison windows are in [config.yaml](config.yaml), with a comment for each. `src/card_fees/config.py` reads the file and stops the run if a setting is missing, misspelled or out of range. The memo is not regenerated, so its numbers match the settings supplied here.

## 2. Read the results

`run_all.py` writes everything to `results/`. The table follows the order of the analysis and shows where each file is used in the memo. Files in `build/` are intermediate evidence. They are created on your computer and are not stored on GitHub.

| File in `results/` | What it contains | In the memo |
| --- | --- | --- |
| **Linking the files** | | |
| `tables/linkage.csv` | Matched orders, unmatched payments and receipts, and the shifted-ID check | Section 1 |
| `build/orders.parquet` | One row per paid order, with its receipt total and industry code | |
| `build/lines.parquet` | One row per receipt line | |
| `build/items.parquet` | Receipt lines for products only, without fees, discounts, taxes and tips | |
| **Card surcharges** | | |
| `build/description_audit.csv` | Every receipt description, counted by payment type | Section 1 |
| `build/fee_candidates.csv` | The descriptions that could be fees | Section 1 |
| `build/surcharge_patterns.csv` | The six kinds of surcharge label, counted by payment type | |
| `build/surcharge_review.csv` | Other descriptions that never appear on cash orders | |
| `build/surcharge_funding.csv`, `build/surcharge_combinations.csv` | Surcharges on credit, debit and prepaid cards, by merchant and in total | Section 1 |
| `build/surcharge_sensitivity.csv`, `build/convenience_check.csv` | Counts with and without convenience fees, and the check on cash orders | Section 1 |
| `build/surcharge_evidence.csv`, `build/flat_evidence.csv` | First use and later use of surcharges, and of fees charged to everyone | |
| **Cash discounts** | | |
| `build/discount_candidates.csv`, `build/discount_patterns.csv` | The decision for every description, and the labels selected | Table 6 |
| `build/discount_review.csv` | Negative or cash-only descriptions that were not selected | |
| `build/discount_card_check.csv`, `build/discount_sensitivity.csv` | Card orders after the first discount, and counts under three rules | Section 1 |
| `build/discount_evidence.csv` | First use and later use of each merchant's discount | |
| **Dual pricing** | | |
| `build/dual_evidence.csv` | Card premium, test statistics and start date for each tested merchant | Section 1 |
| `build/dual_weaker_after_break.csv` | Merchants whose premium faded but are still counted | Section 2 |
| **Card minimums** | | |
| `build/minimum_evidence.csv` | Largest jump in card use for each tested merchant | Section 1 |
| `build/minimum_size.csv` | Check that the jump remains after controlling for order size | |
| `tables/minimum_checks.csv` | Merchants found before and after the break search, chance findings and weak cases | Section 1 |
| **Adoption** | | |
| `build/starts_visible.csv`, `build/starts_dual.csv`, `build/starts_minimum.csv` | Start dates by practice | |
| `build/starts_all.csv` | Start dates of all practices for all 1,000 merchants | Source of Tables 1 to 4 |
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
src/card_fees/
  config.py          Reads config.yaml
  paths.py           Folder locations
  common.py          Rules shared by several steps
  data.py            Reads the three raw files
  eda.py             Summary tables shown in the notebook
  linkage.py         Links payments, receipts and merchant categories
  surcharge_audit.py Finds and tests surcharge labels
  discount_audit.py  Finds and tests cash-discount labels
  visible.py         Dates surcharges and cash discounts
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
