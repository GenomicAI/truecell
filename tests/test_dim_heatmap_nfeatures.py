"""dim_heatmap draws DimHeatmap's genes, in its order, and takes its nfeatures (#301).

truecell drew 10 genes from each end of every PC whatever ``balanced`` said, with
no ``nfeatures``; Seurat's ``DimHeatmap(nfeatures = 30, balanced = TRUE)`` draws
``TopFeatures(..., nfeatures, balanced)``, 15 from each end.

``R`` below holds ``levels(p$data$Feature)`` and ``levels(p$data$Cell)`` of each
panel of ``DimHeatmap(obj, dims = 1:2, fast = FALSE, combine = FALSE, ...)`` in
Seurat 6.0.1 / SeuratObject 5.4.0, on an object whose "pca" is
``CreateDimReducObject`` of the loadings and embeddings ``_loadings()`` and
``_embeddings()`` make (R: ``i <- 1:40; j <- 1:12;
L <- cbind(((i * 17) %% 41) - 12, ((i * 23) %% 41) - 30) / 10;
E <- cbind(((j * 5) %% 13) - 6, ((j * 7) %% 13) - 3) / 4``, genes ``g1`` to
``g40``, cells ``c1`` to ``c12``). A feature's first level is the bottom row, a
cell's the left column.

With ``balanced = FALSE`` Seurat 6.0.1 draws two genes, ``g29`` and ``g17`` on
PC 1: DimHeatmap reads TopFeatures' unbalanced vector as the balanced pair. That
is a bug, not copied: truecell draws all ``nfeatures``, which are
``TopFeatures(balanced = FALSE)``'s (``UNBALANCED_GENES``, from Seurat 6.0.1's
``unlist(TopFeatures(dr, dim, 30))`` on the same loadings).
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

R = {
    (): {
        "features": (
            ["g12", "g24", "g36", "g7", "g19", "g31", "g2", "g14", "g26", "g38", "g9",
             "g21", "g33", "g4", "g16", "g25", "g37", "g8", "g20", "g32", "g3", "g15",
             "g27", "g39", "g10", "g22", "g34", "g5", "g17", "g29"],
            ["g16", "g32", "g7", "g23", "g39", "g14", "g30", "g5", "g21", "g37", "g12",
             "g28", "g3", "g19", "g35", "g6", "g22", "g38", "g13", "g29", "g4", "g20",
             "g36", "g11", "g27", "g2", "g18", "g34", "g9", "g25"]),
        "cells": (
            ["c5", "c10", "c2", "c7", "c12", "c4", "c9", "c1", "c6", "c11", "c3", "c8"],
            ["c11", "c9", "c7", "c5", "c3", "c1", "c12", "c10", "c8", "c6", "c4", "c2"]),
    },
    # round(9 / 2) and round(5 / 2) are 4 and 2, in R and Python alike.
    (("nfeatures", 9), ("cells", 5)): {
        "features": (["g12", "g24", "g36", "g7", "g34", "g5", "g17", "g29"],
                     ["g16", "g32", "g7", "g23", "g18", "g34", "g9", "g25"]),
        "cells": (["c5", "c10", "c3", "c8"], ["c11", "c9", "c4", "c2"]),
    },
    (("nfeatures", 10), ("cells", ("c3", "c1", "c2"))): {
        "features": (["g12", "g24", "g36", "g7", "g19", "g22", "g34", "g5", "g17", "g29"],
                     ["g16", "g32", "g7", "g23", "g39", "g2", "g18", "g34", "g9", "g25"]),
        "cells": (["c3", "c1", "c2"], ["c3", "c1", "c2"]),
    },
}

R_UNBALANCED_CELLS_7 = (["c8", "c3", "c11", "c7", "c2", "c10", "c5"],
                        ["c12", "c1", "c3", "c5", "c7", "c9", "c11"])
UNBALANCED_GENES = (
    ["g29", "g17", "g5", "g34", "g22", "g10", "g39", "g30", "g18", "g6", "g35", "g23",
     "g11", "g40", "g28", "g16", "g4", "g33", "g21", "g9", "g38", "g26", "g14", "g2",
     "g31", "g19", "g7", "g36", "g24", "g12"],
    ["g25", "g9", "g34", "g18", "g2", "g27", "g11", "g36", "g20", "g4", "g29", "g13",
     "g38", "g22", "g6", "g31", "g15", "g40", "g24", "g8", "g33", "g17", "g1", "g26",
     "g14", "g39", "g23", "g7", "g32", "g16"],
)

GENES = [f"g{i}" for i in range(1, 41)]
CELLS = [f"c{j}" for j in range(1, 13)]


def _loadings() -> np.ndarray:
    i = np.arange(1, 41)
    return np.column_stack([(i * 17) % 41 - 12, (i * 23) % 41 - 30]) / 10


def _embeddings() -> np.ndarray:
    j = np.arange(1, 13)
    return np.column_stack([(j * 5) % 13 - 6, (j * 7) % 13 - 3]) / 4


@pytest.fixture(scope="module")
def obj():
    counts = np.random.default_rng(1).poisson(3.0, size=(40, 12)).astype(float)
    o = tc.create_truecell_object(counts=sp.csc_matrix(counts), assay="RNA",
                                  feature_names=GENES, cell_names=CELLS, project="dh")
    tc.normalize_data(o)
    tc.scale_data(o, features=GENES)
    o.reductions["pca"] = DimReduc(cell_embeddings=_embeddings(), cell_names=CELLS,
                                   feature_loadings=_loadings(), feature_names=GENES,
                                   assay_used="RNA", key="PC_")
    return o


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _scaled(o) -> np.ndarray:
    m = o.assays["RNA"].layers["scale.data"]
    return np.asarray(m.toarray() if sp.issparse(m) else m)


def _panels(fig):
    return [ax for ax in fig.axes if ax.images]


def _check(o, fig, features, cells):
    """Each panel draws ``features`` bottom-up and ``cells`` left to right."""
    scaled = _scaled(o)
    panels = _panels(fig)
    assert len(panels) == len(features)
    for ax, genes, names in zip(panels, features, cells):
        top_down = [t.get_text() for t in ax.get_yticklabels()]
        assert top_down == list(genes)[::-1]
        want = scaled[np.ix_([GENES.index(g) for g in top_down],
                             [CELLS.index(c) for c in names])]
        np.testing.assert_allclose(ax.images[0].get_array(), np.clip(want, -2.5, 2.5))


@pytest.mark.parametrize("args", list(R))
def test_the_genes_cells_and_order_are_dimheatmaps(obj, args):
    kwargs = {k: list(v) if isinstance(v, tuple) else v for k, v in args}
    fig = tc.dim_heatmap(obj, dims=[1, 2], **kwargs)
    _check(obj, fig, R[args]["features"], R[args]["cells"])


def test_the_default_draws_30_genes(obj):
    fig = tc.dim_heatmap(obj, dims=1)
    assert len(_panels(fig)[0].get_yticklabels()) == 30


def test_unbalanced_draws_every_gene_not_seurats_two(obj):
    fig = tc.dim_heatmap(obj, dims=[1, 2], cells=7, balanced=False)
    # Bottom-up, as R's levels: TopFeatures' ascending order reversed, the most
    # positive at the bottom and the most negative at the top, as when balanced.
    _check(obj, fig, [g[::-1] for g in UNBALANCED_GENES], R_UNBALANCED_CELLS_7)


def test_a_list_of_names_per_pc(obj):
    fig = tc.dim_heatmap(obj, dims=[1, 2], cells=[["c2", "c4"], ["c9"]])
    _check(obj, fig, R[()]["features"], (["c2", "c4"], ["c9"]))


def test_a_float_number_of_cells_is_a_number(obj):
    """``cells=n / 2`` is a float in Python 3."""
    by_int, by_float = (_panels(tc.dim_heatmap(obj, dims=1, cells=n))[0].images[0].get_array()
                        for n in (10, 10.0))
    assert by_int.shape[1] == 10
    np.testing.assert_array_equal(by_float, by_int)


def test_cells_it_cannot_read_are_refused(obj):
    with pytest.raises(TypeError, match="not one name"):
        tc.dim_heatmap(obj, dims=1, cells="c1")
    with pytest.raises(TypeError, match="one list of names per PC"):
        tc.dim_heatmap(obj, dims=[1, 2], cells=[["c1"]])
    with pytest.raises(ValueError, match="1 of the cells named are not in the default assay"):
        tc.dim_heatmap(obj, dims=1, cells=["c1", "nope"])


def test_projected_ranks_by_the_projected_loadings(obj):
    o = obj.copy() if hasattr(obj, "copy") else obj
    dr = o.reductions["pca"]
    with pytest.raises(ValueError, match="no projected loadings"):
        tc.dim_heatmap(o, dims=1, projected=True)
    flipped = DimReduc(cell_embeddings=_embeddings(), cell_names=CELLS,
                       feature_loadings=-_loadings(), feature_names=GENES,
                       feature_loadings_projected=_loadings(),
                       feature_names_projected=GENES, assay_used="RNA", key="PC_")
    o.reductions["pca"] = flipped
    try:
        fig = tc.dim_heatmap(o, dims=1, projected=True)
        top_down = [t.get_text() for t in _panels(fig)[0].get_yticklabels()]
        assert top_down == R[()]["features"][0][::-1]
    finally:
        o.reductions["pca"] = dr


def test_genes_scale_data_lacks_are_named_or_refused(obj):
    """They were left out without a word, and a PC with none left was an empty space.
    Seurat stops in both cases: "undefined columns selected"."""
    o = tc.create_truecell_object(counts=obj.assays["RNA"].layers["counts"], assay="RNA",
                                  feature_names=GENES, cell_names=CELLS)
    tc.normalize_data(o)
    tc.scale_data(o, features=GENES[:20])
    o.reductions["pca"] = obj.reductions["pca"]
    with pytest.warns(UserWarning, match="omitted .* scale.data layer for the RNA assay: ") as heard:
        fig = tc.dim_heatmap(o, dims=[1, 2])
    (message,) = [str(w.message) for w in heard if "omitted" in str(w.message)]
    named = set(message.split("assay: ")[1].split(", "))
    drawn = {t.get_text() for ax in _panels(fig) for t in ax.get_yticklabels()}
    every = {t.get_text() for ax in _panels(tc.dim_heatmap(obj, dims=[1, 2]))
             for t in ax.get_yticklabels()}
    assert named and drawn and named == every - drawn

    plt.close("all")
    tc.scale_data(o, features=["g1"])                       # among no PC's top four
    with pytest.raises(ValueError, match="none of the genes of dimension 1 of 'pca'"):
        tc.dim_heatmap(o, dims=1, nfeatures=4)
    o.assays["ADT"] = tc.create_assay5_object(sp.csc_matrix(np.ones((2, 12))),
                                              feature_names=["p1", "p2"], cell_names=CELLS)
    o.active_assay = "ADT"
    tc.normalize_data(o)
    tc.scale_data(o, features=["p1", "p2"])
    with pytest.raises(ValueError, match="active assay, 'ADT'; 'pca' was run on 'RNA'"):
        tc.dim_heatmap(o, dims=1)
    assert plt.get_fignums() == []


def test_elbow_plot_needs_standard_deviations(obj):
    """Seurat: "No standard deviation info stored for umap". An empty plot was drawn."""
    obj.reductions["umap"] = DimReduc(cell_embeddings=_embeddings(), cell_names=CELLS,
                                      assay_used="RNA", key="umap_")
    with pytest.raises(ValueError, match="No standard deviations are stored for reduction 'umap'"):
        tc.elbow_plot(obj, reduction="umap")
