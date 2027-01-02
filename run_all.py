"""Run every step from the raw files, or refresh the notebook."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
# Draw charts without a display, and use one thread so results are identical.
os.environ["MPLBACKEND"] = "Agg"
for library in ["OPENBLAS_NUM", "OMP_NUM", "VECLIB_MAXIMUM", "MKL_NUM"]:
    os.environ[f"{library}_THREADS"] = "1"


def run_analysis() -> None:
    """Link the files, find each practice, then summarise and check."""
    from card_fees import (
        card_minimum,
        dual_pricing,
        evidence,
        linkage,
        plotting,
        receipts,
        robustness,
        summary,
        weekly,
    )

    # Link payments, receipts and merchant codes into one row per order.
    linkage.main()

    # Question 1: which merchants use each practice, and since when?
    eligible = receipts.main()  # card surcharges and cash discounts
    dual_pricing.main()
    card_minimum.main()

    # Questions 2 and 3: new starts over time, and card use after adoption.
    summary.main()

    # Do merchants stop, and do the results depend on my choices?
    weekly.main(eligible)
    robustness.main()

    # Extra tables for checking the receipt rules by hand, and the charts.
    evidence.main()
    plotting.main(eligible)


def refresh_notebook() -> None:
    """Run every cell of the notebook and save the new outputs."""
    import nbformat
    from nbclient import NotebookClient

    path = ROOT / "notebook" / "exploratory_analysis_and_linkage.ipynb"
    book = nbformat.read(path, as_version=4)
    NotebookClient(book, timeout=300, record_timing=False).execute(
        cwd=str(path.parent)
    )
    nbformat.write(book, path)


if __name__ == "__main__":
    if "--notebook" in sys.argv:
        refresh_notebook()
    else:
        run_analysis()
