"""run_umap(graph=) follows Seurat 6.0.1's RunUMAP.Graph (#274).

RunUMAP.Graph zeroes the graph's diagonal, passes it to umap-learn's
``simplicial_set_embedding`` as both ``data`` and ``graph``, as given, with
``n_epochs = n.epochs %||% 0``, ``init = "spectral"`` and
``random_state = check_random_state(seed.use)``, and centres the embedding
(``scale(center = TRUE, scale = FALSE)``). truecell laid out ``max(G, Gᵀ)`` for
200 epochs and did not centre.

The reference is that call made from Python, not through R: Seurat 6.0.1's own
call does not run on umap-learn 0.5.12 (it passes ``approx_pow``, which 0.5.12
does not take, and ``metric_kwds = NULL``, which fails on graphs of more than
four components). ``_seurats_call`` makes it with those two arguments fixed,
read from ``Seurat:::RunUMAP.Graph`` with RunUMAP.Seurat's defaults
(``metric = "cosine"``, ``min.dist = 0.3``, ``seed.use = 42``).
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc

pytest.importorskip("umap")


@pytest.fixture
def obj():
    rng = np.random.default_rng(274)
    n_genes, n_cells = 60, 90
    group = np.repeat([0, 1, 2], 30)
    mean = np.full((n_genes, n_cells), 2.0)
    for k in range(3):
        mean[k * 15:(k + 1) * 15, group == k] = 9.0
    o = tc.create_truecell_object(
        counts=sp.csc_matrix(rng.poisson(mean).astype(float)),
        feature_names=[f"g{i}" for i in range(n_genes)],
        cell_names=[f"c{i}" for i in range(n_cells)])
    tc.normalize_data(o)
    tc.find_variable_features(o, nfeatures=40)
    tc.scale_data(o)
    tc.run_pca(o, n_pcs=6)
    tc.find_neighbors(o, dims=range(5), k_param=10)
    return o


def _seurats_call(g, n_epochs, seed=42, min_dist=0.3, metric="cosine"):
    """RunUMAP.Graph's simplicial_set_embedding call, approx_pow dropped and
    metric_kwds given as {}; then its centring."""
    from sklearn.utils import check_random_state
    from umap.umap_ import find_ab_params, simplicial_set_embedding

    data = sp.csr_matrix(g, dtype=float)
    data.setdiag(0)
    data.eliminate_zeros()
    a, b = find_ab_params(spread=1.0, min_dist=min_dist)
    emb, _ = simplicial_set_embedding(
        data=data, graph=sp.coo_matrix(data), n_components=2, initial_alpha=1.0,
        a=a, b=b, gamma=1.0, negative_sample_rate=5, n_epochs=n_epochs,
        random_state=check_random_state(seed), init="spectral", metric=metric,
        metric_kwds={}, verbose=False, densmap=False, densmap_kwds={},
        output_dens=False)
    emb = np.asarray(emb, dtype=float)
    return emb - emb.mean(axis=0)


def _seurats_layout(g, n_epochs):
    """The call's layout, if it has one.

    With SciPy 1.13 (the oldest supported) the spectral start of an asymmetric graph
    mostly differs when the same call is made twice, whatever the seed: ``eigsh`` is
    for symmetric matrices. SciPy 1.18 repeats it. Without a layout that repeats
    there is nothing to compare with.
    """
    want = _seurats_call(g, n_epochs)
    if np.abs(_seurats_call(g, n_epochs) - want).max() > 1e-6:
        pytest.skip("umap-learn's own call does not repeat with this SciPy")
    return want


@pytest.mark.parametrize("graph", ["RNA_snn", "RNA_nn"])
def test_zero_epochs_is_seurats_layout(obj, graph):
    tc.run_umap(obj, graph=graph, n_epochs=0)
    np.testing.assert_allclose(obj.reductions["umap"].cell_embeddings,
                               _seurats_layout(obj.graphs[graph].toarray(), 0),
                               rtol=0, atol=1e-6)


@pytest.mark.parametrize("graph", ["RNA_snn", "RNA_nn"])
def test_the_default_is_seurats_call_optimised_for_200_epochs(obj, graph):
    """The asymmetric RNA_nn is laid out as given, not as max(G, Gᵀ)."""
    tc.run_umap(obj, graph=graph)
    np.testing.assert_allclose(obj.reductions["umap"].cell_embeddings,
                               _seurats_layout(obj.graphs[graph].toarray(), 200),
                               rtol=0, atol=1e-6)


def test_the_embedding_is_centred(obj):
    tc.run_umap(obj, graph="RNA_snn")
    np.testing.assert_allclose(
        np.asarray(obj.reductions["umap"].cell_embeddings).mean(axis=0), 0, atol=1e-9)


def test_an_edgeless_graph_says_so(obj):
    obj.graphs["empty"] = tc.Graph(sp.identity(90, format="csr"),
                                   cell_names=obj.cell_names())
    with pytest.raises(ValueError, match="graph 'empty' has no edges"):
        tc.run_umap(obj, graph="empty")
