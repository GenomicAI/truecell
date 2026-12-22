"""What reads a reduction or a graph takes each cell's own row, by name (#291).

Seurat puts a reduction in the object's order when it is assigned, so with the
same embedding stored in reverse (Seurat 6.0.1, SeuratObject 5.4.0:
``obj[["pca"]] <- CreateDimReducObject(emb[80:1, ])``, ``Embeddings`` then start
at ``c0``) every cell keeps its own coordinates. truecell read the rows by
position and named them with the object's cells, so each cell got another cell's
neighbours, clusters or coordinates. The same embedding stored in reverse now
gives the same results as stored in order.

On a reduction over 60 of 80 cells (stored shuffled), Seurat 6.0.1 builds
``RNA_nn`` and ``RNA_snn`` over those 60 cells, in the object's order;
``FindClusters`` then leaves the other 20 cells NA; ``RunUMAP(dims = 1:3)``
embeds the 60; ``RunTSNE`` stops ("subscript out of bounds").
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc

CELLS = [f"c{i}" for i in range(80)]


def _object(order):
    rng = np.random.default_rng(0)
    counts = sp.csc_matrix(rng.poisson(2, (30, 80)) + 1.0)
    # Group A sits near 0 and group B near 100: two clusters far apart.
    emb = np.r_[np.zeros((30, 3)), np.full((50, 3), 100.0)] + rng.normal(0, 1, (80, 3))
    obj = tc.create_truecell_object(counts, feature_names=[f"G{i}" for i in range(30)],
                                    cell_names=CELLS)
    obj.meta_data["batch"] = ["a" if i % 2 else "b" for i in range(80)]
    rows = np.asarray(order)
    obj.reductions["pca"] = tc.DimReduc(cell_embeddings=emb[rows].copy(),
                                        cell_names=[CELLS[i] for i in rows], key="PC_",
                                        assay_used="RNA")
    return obj


IN_ORDER = list(range(80))
REVERSED = IN_ORDER[::-1]
SHUFFLED = list(np.random.default_rng(3).permutation(80))


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize("order", [REVERSED, SHUFFLED])
def test_neighbours_and_clusters_are_each_cells_own(order):
    want, got = _object(IN_ORDER), _object(order)
    for o in (want, got):
        tc.find_neighbors(o, dims=range(3), k_param=10)
        tc.find_clusters(o, resolution=0.5)
    for name in ("RNA_nn", "RNA_snn"):
        assert got.graphs[name].cells() == CELLS
        np.testing.assert_array_equal(got.graphs[name].toarray(), want.graphs[name].toarray())
    assert list(got.idents) == list(want.idents)
    ident = pd.Series([str(i) for i in got.idents], index=CELLS)
    assert not set(ident[CELLS[:30]]) & set(ident[CELLS[30:]])   # A and B stay apart


@pytest.mark.parametrize("order", [REVERSED, SHUFFLED])
def test_tsne_and_harmony_give_each_cell_its_own_row(order):
    want, got = _object(IN_ORDER), _object(order)
    for o in (want, got):
        tc.run_tsne(o, dims=range(3), seed=1, perplexity=10)
    assert got.reductions["tsne"].cells() == CELLS
    np.testing.assert_allclose(got.reductions["tsne"].cell_embeddings,
                               want.reductions["tsne"].cell_embeddings)
    pytest.importorskip("harmonypy")
    for o in (want, got):
        tc.run_harmony(o, group_by="batch", dims=range(3))
    np.testing.assert_allclose(got.reductions["harmony"].cell_embeddings,
                               want.reductions["harmony"].cell_embeddings)


def test_umap_keeps_the_groups_apart_on_a_reversed_reduction():
    obj = _object(REVERSED)
    tc.run_umap(obj, dims=range(3), seed=1, n_neighbors=10)
    umap = pd.DataFrame(obj.reductions["umap"].cell_embeddings,
                        index=obj.reductions["umap"].cells())
    assert list(umap.index) == CELLS
    # The issue's measure: A's centre to 20 cells of B, 4.4 in the object's order
    # and 1.2 on the reversed reduction before the fix.
    gap = np.linalg.norm(umap.loc[CELLS[:30]].mean() - umap.loc[CELLS[30:50]].mean())
    assert gap > 3


def test_wnn_and_dim_plot_read_by_cell_name():
    want, got = _object(IN_ORDER), _object(REVERSED)
    for o in (want, got):
        o.reductions["pca2"] = o.reductions["pca"]
        tc.find_multi_modal_neighbors(o, reduction_list=["pca", "pca2"],
                                      dims_list=[range(3), range(2)], k_nn=10)
    np.testing.assert_allclose(got.graphs["wsnn"].toarray(), want.graphs["wsnn"].toarray())
    a = tc.dim_plot(want, reduction="pca", group_by="batch")
    b = tc.dim_plot(got, reduction="pca", group_by="batch")
    for pa, pb in zip(a.axes[0].collections, b.axes[0].collections):
        np.testing.assert_allclose(pa.get_offsets(), pb.get_offsets())


def test_a_graph_in_another_order_clusters_each_cell_by_its_own_row():
    want = _object(IN_ORDER)
    tc.find_neighbors(want, dims=range(3), k_param=10)
    got = _object(IN_ORDER)
    g = want.graphs["RNA_snn"]
    back = np.arange(80)[::-1]
    got.graphs["RNA_snn"] = tc.Graph(g.toarray()[np.ix_(back, back)], [CELLS[i] for i in back],
                                     assay_used="RNA")
    tc.find_clusters(want, resolution=0.5)
    tc.find_clusters(got, resolution=0.5)
    ident = pd.Series([str(i) for i in got.idents], index=CELLS)
    assert not set(ident[CELLS[:30]]) & set(ident[CELLS[30:]])
    tc.run_umap(got, graph="RNA_snn", seed=1)
    assert got.reductions["umap"].cells() == CELLS


def test_a_reduction_over_some_cells_is_seurats():
    keep = [i for i in SHUFFLED if i < 20 or i >= 40]            # 60 cells, shuffled
    obj = _object(keep)
    tc.find_neighbors(obj, dims=range(3), k_param=10)
    on_them = [c for c in CELLS if int(c[1:]) < 20 or int(c[1:]) >= 40]
    for name in ("RNA_nn", "RNA_snn"):
        assert obj.graphs[name].cells() == on_them                # in the object's order
    tc.find_clusters(obj, resolution=0.5)
    clusters = pd.Series(obj.idents, index=CELLS)
    assert clusters.isna().sum() == 20                            # Seurat leaves 20 NA
    assert clusters[on_them].notna().all()
    tc.run_umap(obj, dims=range(3), seed=1, n_neighbors=10)
    assert obj.reductions["umap"].cells() == on_them
    with pytest.raises(ValueError, match="run_tsne needs a reduction over every cell"):
        tc.run_tsne(obj, dims=range(3), perplexity=10)


def test_a_reduction_with_cells_the_object_lacks_stops():
    obj = _object(IN_ORDER)
    pca = obj.reductions["pca"]
    obj.reductions["pca"] = tc.DimReduc(cell_embeddings=pca.cell_embeddings,
                                        cell_names=["x"] + CELLS[1:], key="PC_")
    with pytest.raises(ValueError, match="holds 1 cells the object does not have"):
        tc.find_neighbors(obj, dims=range(3), k_param=10)


def test_as_anndata_places_each_graph_by_cell_name():
    """obsp is row for row with obs_names, as obsm is: a graph over some of the
    cells gets empty rows for the rest, and one in another order is reordered."""
    pytest.importorskip("anndata")
    from truecell.compat.anndata import as_anndata

    keep = [i for i in SHUFFLED if i < 20 or i >= 40]
    obj = _object(keep)
    tc.find_neighbors(obj, dims=range(3), k_param=10)
    on_them = [CELLS.index(c) for c in obj.graphs["RNA_snn"].cells()]
    want = obj.graphs["RNA_snn"].toarray()
    back = np.arange(80)[::-1]
    full = _object(IN_ORDER)
    tc.find_neighbors(full, dims=range(3), k_param=10)
    g = full.graphs["RNA_snn"]
    obj.graphs["reversed"] = tc.Graph(g.toarray()[np.ix_(back, back)],
                                      [CELLS[i] for i in back], assay_used="RNA")
    ad = as_anndata(obj)
    assert list(ad.obs_names) == CELLS
    snn = ad.obsp["RNA_snn"].toarray()
    np.testing.assert_array_equal(snn[np.ix_(on_them, on_them)], want)
    missing = sorted(set(range(80)) - set(on_them))
    assert not snn[missing].any() and not snn[:, missing].any()
    np.testing.assert_array_equal(ad.obsp["reversed"].toarray(), g.toarray())


def test_by_cell_name_is_the_one_lookup():
    """Reductions and graphs share ``_layers``' lookup by name (#291, #250)."""
    from truecell._layers import by_cell_name

    assert by_cell_name(["a", "b", "c"], ["a", "b", "c"], "x") == (None, ["a", "b", "c"])
    assert by_cell_name(["c", "a"], ["a", "b", "c"], "x") == ([1, 0], ["a", "c"])
    with pytest.raises(ValueError, match=r"Graph 'g' holds 1 cells the object does not have"):
        by_cell_name(["a", "z"], ["a", "b"], "Graph 'g'")
