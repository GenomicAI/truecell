"""Draw truecell's figures for the multi-sample SCTransform tutorial.

Writes to ``tutorials/figures_sct_integration/``, beside the ``r_*.png`` that
``ifnb_sct_integration_verify.R`` writes:

* ``py_01_before_by_sample.png``: UMAP before integration, by sample
* ``py_02_after_by_sample.png``: UMAP after integration, by sample
* ``py_03_after_by_celltype.png``: the same, by published cell type
* ``py_04_markers.png``: the two strongest markers of each cluster

    python tutorials/generate_sct_integration_plots.py [--data-dir PATH]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from truecell.plotting import dim_plot, dot_plot
from tutorials.ifnb_sct_integration_tutorial import BATCH, CELLTYPE, FIGURES, run_full


def _save(fig, name):
    import matplotlib.pyplot as plt

    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved {name}")


def main(data_dir=None):
    obj, summary = run_full(data_dir=data_dir, verbose=False, do_umap=True)
    for name, reduction, by, title, label in (
            ("py_01_before_by_sample.png", "umap.pca", BATCH,
             "Before integration, by sample", False),
            ("py_02_after_by_sample.png", "umap.cca", BATCH,
             "After integration, by sample", False),
            ("py_03_after_by_celltype.png", "umap.cca", CELLTYPE,
             "After integration, by published cell type", True)):
        _save(dim_plot(obj, reduction=reduction, group_by=by, label=label, repel=label,
                       pt_size=1, label_size=7, title=title), name)
    genes = list(dict.fromkeys(g for c in sorted(summary["top"], key=int)
                               for g in summary["top"][c][:2]))
    fig = dot_plot(obj, features=genes, assay="SCT")
    fig.set_size_inches(12, 6)
    _save(fig, "py_04_markers.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="figures of the multi-sample SCTransform tutorial")
    parser.add_argument("--data-dir", default=None)
    main(data_dir=parser.parse_args().data_dir)
