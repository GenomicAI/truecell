"""Draw truecell's figures for the SCT-integrated reference tutorial.

Writes to ``tutorials/figures_sct_reference/``, beside the ``r_*.png`` that
``panc8_sct_reference_verify.R`` writes:

* ``py_01_reference_by_tech.png``: the reference's UMAP, by technology
* ``py_02_reference_by_celltype.png``: the same, by published cell type
* ``py_03_query_by_prediction.png``: the query in that UMAP, by predicted cell type
* ``py_04_scores.png``: prediction scores of the cells labelled rightly and wrongly

    python tutorials/generate_sct_reference_plots.py [--data-dir PATH]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from truecell.plotting import _palette, dim_plot
from tutorials.panc8_sct_reference_tutorial import CELLTYPE, FIGURES, TECH, run_full


def _save(fig, name):
    import matplotlib.pyplot as plt

    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved {name}")


def score_bars(predictions, truth):
    """How many cells of each prediction score were labelled rightly, on a log scale."""
    import matplotlib.pyplot as plt

    right = predictions["predicted.id"].to_numpy() == np.asarray(truth)
    score = np.minimum(predictions["prediction.score.max"].to_numpy(float), 1)   # 1 + rounding
    edges = np.linspace(0.2, 1, 17)
    counts = [np.histogram(score[which], edges)[0] for which in (right, ~right)]
    middle, width = (edges[:-1] + edges[1:]) / 2, np.diff(edges)[0] * 0.42
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, (label, n) in enumerate(zip(("right", "wrong"), counts)):
        ax.bar(middle + (k - 0.5) * width, n, width, color=_palette(2)[1 - k],
               label=f"{label} ({n.sum():,} cells)")
    ax.set_yscale("log")
    ax.set_xlabel("prediction score")
    ax.set_ylabel("cells (log scale)")
    ax.set_title("Prediction score, against the published cell type")
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def main(data_dir=None):
    reference, summary = run_full(data_dir=data_dir, verbose=False, do_umap=True)
    query = summary["query"]
    for obj, name, reduction, by, title, label in (
            (reference, "py_01_reference_by_tech.png", "umap", TECH,
             "Reference, by technology", False),
            (reference, "py_02_reference_by_celltype.png", "umap", CELLTYPE,
             "Reference, by cell type", True),
            (query, "py_03_query_by_prediction.png", "ref.umap", "predicted.id",
             "Query, by predicted type", True)):
        _save(dim_plot(obj, reduction=reduction, group_by=by, label=label, repel=label,
                       pt_size=2, label_size=7, title=title), name)
    _save(score_bars(summary["predictions"], query.meta_data[CELLTYPE]), "py_04_scores.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="figures of the SCT-integrated reference tutorial")
    parser.add_argument("--data-dir", default=None)
    main(data_dir=parser.parse_args().data_dir)
