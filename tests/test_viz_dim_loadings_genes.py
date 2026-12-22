"""viz_dim_loadings draws the genes VizDimLoadings draws, in its order (#281).

Seurat's VizDimLoadings takes ``TopFeatures(reduction, dim, nfeatures = 30,
balanced = FALSE)``: the 30 genes largest by magnitude, whatever their sign, in
ascending order of their loading. truecell drew the 15 most positive and the 15
most negative, which is Seurat's ``balanced = TRUE`` and which a PC whose large
loadings are mostly of one sign shows with other genes.

The gene orders below are ``levels(p$data$feature)`` of each panel of
``VizDimLoadings(obj, dims = 1:2, nfeatures = nf, balanced = bal, combine = FALSE)``
in Seurat 6.0.1 / SeuratObject 5.4.0, on a DimReduc built with
``CreateDimReducObject`` from the loadings ``_loadings()`` makes (R:
``i <- 1:40; cbind(((i * 17) %% 41) - 12, ((i * 23) %% 41) - 30) / 10``, rows
``g1`` to ``g40``). The first level sits at the bottom of ggplot's y axis.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell import DimReduc

R_LEVELS = {
    (30, False): (
        ["g29", "g17", "g5", "g34", "g22", "g10", "g39", "g30", "g18", "g6", "g35", "g23",
         "g11", "g40", "g28", "g16", "g4", "g33", "g21", "g9", "g38", "g26", "g14", "g2",
         "g31", "g19", "g7", "g36", "g24", "g12"],
        ["g25", "g9", "g34", "g18", "g2", "g27", "g11", "g36", "g20", "g4", "g29", "g13",
         "g38", "g22", "g6", "g31", "g15", "g40", "g24", "g8", "g33", "g17", "g1", "g26",
         "g14", "g39", "g23", "g7", "g32", "g16"],
    ),
    (30, True): (
        ["g12", "g24", "g36", "g7", "g19", "g31", "g2", "g14", "g26", "g38", "g9", "g21",
         "g33", "g4", "g16", "g29", "g17", "g5", "g34", "g22", "g10", "g39", "g27", "g15",
         "g3", "g32", "g20", "g8", "g37", "g25"],
        ["g16", "g32", "g7", "g23", "g39", "g14", "g30", "g5", "g21", "g37", "g12", "g28",
         "g3", "g19", "g35", "g25", "g9", "g34", "g18", "g2", "g27", "g11", "g36", "g20",
         "g4", "g29", "g13", "g38", "g22", "g6"],
    ),
    # round(9 / 2) is 4 in R and Python alike: eight genes.
    (9, True): (
        ["g12", "g24", "g36", "g7", "g29", "g17", "g5", "g34"],
        ["g16", "g32", "g7", "g23", "g25", "g9", "g34", "g18"],
    ),
    # round(39 / 2) is 20: all forty genes.
    (39, True): (
        ["g12", "g24", "g36", "g7", "g19", "g31", "g2", "g14", "g26", "g38", "g9", "g21",
         "g33", "g4", "g16", "g28", "g40", "g11", "g23", "g35", "g29", "g17", "g5", "g34",
         "g22", "g10", "g39", "g27", "g15", "g3", "g32", "g20", "g8", "g37", "g25", "g13",
         "g1", "g30", "g18", "g6"],
        ["g16", "g32", "g7", "g23", "g39", "g14", "g30", "g5", "g21", "g37", "g12", "g28",
         "g3", "g19", "g35", "g10", "g26", "g1", "g17", "g33", "g25", "g9", "g34", "g18",
         "g2", "g27", "g11", "g36", "g20", "g4", "g29", "g13", "g38", "g22", "g6", "g31",
         "g15", "g40", "g24", "g8"],
    ),
}


def _loadings() -> np.ndarray:
    i = np.arange(1, 41)
    return np.column_stack([(i * 17) % 41 - 12, (i * 23) % 41 - 30]) / 10


def _object(projected: bool = False):
    genes = [f"g{i}" for i in range(1, 41)]
    cells = [f"c{i}" for i in range(1, 11)]
    obj = tc.create_truecell_object(
        counts=sp.csc_matrix(np.ones((40, 10))), assay="RNA",
        feature_names=genes, cell_names=cells, project="loadings")
    emb = np.random.default_rng(0).standard_normal((10, 2))
    if projected:
        # Unprojected loadings that would pick other genes: the projected must win.
        dr = DimReduc(cell_embeddings=emb, cell_names=cells,
                      feature_loadings=-_loadings(), feature_names=genes,
                      feature_loadings_projected=_loadings(),
                      feature_names_projected=genes, assay_used="RNA", key="PC_")
    else:
        dr = DimReduc(cell_embeddings=emb, cell_names=cells, feature_loadings=_loadings(),
                      feature_names=genes, assay_used="RNA", key="PC_")
    obj.reductions["pca"] = dr
    return obj


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _drawn(fig) -> list[list[str]]:
    """Each panel's genes, bottom of the y axis first, as ggplot's factor levels."""
    out = []
    for ax in fig.axes:
        if not ax.has_data():
            continue
        ticks = sorted(zip(ax.get_yticks(), (t.get_text() for t in ax.get_yticklabels())))
        out.append([label for _, label in ticks])
    return out


@pytest.mark.parametrize(("nf", "balanced"), list(R_LEVELS))
def test_the_genes_and_their_order_are_vizdimloadings(nf, balanced):
    fig = tc.viz_dim_loadings(_object(), dims=[1, 2], n_features=nf, balanced=balanced)
    assert _drawn(fig) == [list(R_LEVELS[nf, balanced][0]), list(R_LEVELS[nf, balanced][1])]


def test_the_default_is_30_genes_by_magnitude():
    fig = tc.viz_dim_loadings(_object(), dims=[1, 2])
    assert _drawn(fig) == [list(R_LEVELS[30, False][0]), list(R_LEVELS[30, False][1])]
    # PC 1's large loadings are mostly positive: by magnitude it shows 7 negative
    # genes, where 15 from each end showed 15.
    bars = next(ax for ax in fig.axes if ax.has_data()).patches
    assert sum(b.get_width() < 0 for b in bars) == 7


def test_the_bars_are_the_genes_loadings():
    fig = tc.viz_dim_loadings(_object(), dims=2, balanced=True)
    ax = next(ax for ax in fig.axes if ax.has_data())
    widths = [b.get_width() for b in sorted(ax.patches, key=lambda b: b.get_y())]
    rows = [int(g[1:]) - 1 for g in R_LEVELS[30, True][1]]
    np.testing.assert_allclose(widths, _loadings()[rows, 1])


def test_projected_draws_the_projected_loadings():
    fig = tc.viz_dim_loadings(_object(projected=True), dims=[1, 2], projected=True)
    assert _drawn(fig) == [list(R_LEVELS[30, False][0]), list(R_LEVELS[30, False][1])]


def test_projected_without_projected_loadings_says_so():
    with pytest.raises(ValueError, match="no projected loadings"):
        tc.viz_dim_loadings(_object(), dims=1, projected=True)
