# Kellogg Predoc

This project links payments, receipt lines and merchant categories from April through September 2025. It estimates when merchants adopted four payment practices and measures changes in card use. The full run takes about one minute.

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
| Test the main rules | `pixi run --locked test` | Small examples defined in the tests | Test status in the terminal only |

The lock file covers Windows, macOS (Intel and Apple silicon) and Linux (x86-64 and ARM). It installs with Pixi 0.40 or later, tested up to 0.87. Recent versions may suggest upgrading the lock file. The message is harmless and needs no action.

### Alternative setup with pip

To run the analysis without Pixi, use Python 3.12 or later in a fresh environment and run the following commands. They produce the same analysis outputs as the Pixi analysis task.

```sh
python -m pip install -r requirements.txt
python run_all.py
```

### Change a setting

Cutoffs, sample dates and comparison windows are in [config.yaml](config.yaml), with a comment for each. `src/card_fees/config.py` reads the file and stops the run if a setting is missing, misspelled or out of range. The memo is not regenerated, so its numbers match the settings supplied here.

## 2. Find the memo's numbers

`run_all.py` prints a log and writes everything to `results/`.

| Memo | File |
| --- | --- |
| Linkage counts | `tables/linkage.csv` |
| Table 1 | `tables/summary.csv` |
| Table 2 | `tables/new_by_month.csv` |
| New starts by week | `tables/new_by_week.csv` |
| Table 3 | `tables/by_type.csv` |
| Table 4 | `tables/response.csv` (before, sales, card dollars) and `tables/effect.csv` (after) |
| Table 5 | `tables/full_weeks.csv` |
| Table 6 | `build/discount_patterns.csv`, `build/discount_candidates.csv` (Loyalty Reward) |
| Windows of three to twelve weeks | `tables/effect_windows.csv` |
| Minimum robustness: chance findings and order size | `tables/minimum_checks.csv` |
| Figures 1 and 2 | `figures/prevalence.png`, `figures/starts.png` (from `tables/daily_shares.csv` and `tables/new_by_month.csv`) |
| Merchant examples | `build/minimum_evidence.csv`, `build/dual_evidence.csv` |
| Start dates for every merchant | `build/starts_all.csv` |

`figures/surcharge_example.png` is not in the memo. It shows how the receipts of one merchant, M6479, reveal its start date.

Files in `results/build/` are created locally and ignored by Git. The median card premium and the share of September card dollars appear in the log.

## 3. How each practice is identified

All shares use the 1,000 merchants with payments as the denominator. Practices are carried forward from their estimated start.

- **Card surcharge** (`visible.py`, `surcharge_audit.py`): a fee label that appears on card orders and never on cash orders.
- **Cash discount** (`visible.py`, `discount_audit.py`): a negative line that appears on cash orders and never on card orders.
- **Dual pricing** (`dual_pricing.py`): a card premium of at least four standard errors for the same item at the same merchant, over the whole period or on one side of a break. Merchants whose premium weakens after a break stay in the count and are listed in `build/dual_weaker_after_break.csv`.
- **Card minimum** (`card_minimum.py`): a jump in card use of at least five standard errors at $5, $10, $15, $20 or $25. The test runs on the whole period, then on the weeks after each possible break, so that minimums introduced midway are not diluted.

`robustness.py` shuffles weeks to count chance minimums, controls for order size, and checks card use, orders and sales around adoption. `weekly.py` repeats each test week by week.

Changes in card use are descriptive, not causal.

## 4. Repository structure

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
memo/                Research memo
results/             Tables and figures
```

## Author

Chengyi Zhou (GitHub: [zcyMary](https://github.com/zcyMary))
