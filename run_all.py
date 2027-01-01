"""Run the analysis or refresh the single exploratory notebook."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "results/.cache"))
for thread_var in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]:
    os.environ[thread_var] = "1"


def refresh_notebook() -> None:
    """Run every cell and check its single table before replacing the file."""
    import nbformat
    from nbclient import NotebookClient

    path = ROOT / "notebook/exploratory_analysis_and_linkage.ipynb"
    book = nbformat.read(path, as_version=4)
    NotebookClient(book, timeout=300, kernel_name="python3").execute(
        cwd=str(path.parent)
    )
    for cell in book.cells:
        if cell.cell_type != "code":
            continue
        cell.metadata.pop("execution", None)
        if len(cell.outputs) != 1 or "text/html" not in cell.outputs[0].get(
            "data", {}
        ):
            raise ValueError(cell.source)
    nbformat.validate(book)
    nbformat.write(book, path)


def main() -> None:
    """Build orders first, then estimate practices and chart their timing."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--notebook", action="store_true")
    args = parser.parse_args()
    if args.notebook:
        refresh_notebook()
        return
    from card_fees import linkage

    linkage.prepare()
    from card_fees import (
        card_minimum,
        dual_pricing,
        plotting,
        robustness,
        summary,
        visible,
        weekly,
    )

    receipts = visible.main()
    dual_pricing.main()
    card_minimum.main()
    summary.main()
    weekly.main(receipts)
    robustness.main()
    plotting.main(receipts)


if __name__ == "__main__":
    main()
