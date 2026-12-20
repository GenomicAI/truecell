"""run_umap(graph=...) is fixed by `seed` on a graph of many components (#200).

With more components than twice `n_components`, umap-learn lays the
components out from their centroids in the data it is given. truecell gave it
none, so it placed them with numpy's global random state: two runs with the
same seed differed, and numpy's global state moved. Seurat's RunUMAP.Graph
passes the graph itself as the data (`data <- object`), with RunUMAP's metric,
and so does truecell now. Seurat 6.0.1's RunUMAP.Graph code does not run on
umap-learn 0.5.12 as shipped (it passes `approx_pow`, which that version does
not take, and a NULL `metric_kwds`); with those two arguments fixed, and run
through reticulate on the same graph bits with Seurat's epochs, it gives
exactly the layout these inputs give. With data=None the components were
placed 5 to 11 away.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.graph import Graph


def _object(parts, singletons=0):
    rng = np.random.default_rng(0)
    blocks = []
    for _ in range(parts):
        b = (rng.random((40, 40)) < 0.4) * rng.random((40, 40))
        b = np.maximum(b, b.T)
        np.fill_diagonal(b, 1)
        blocks.append(sp.csr_matrix(b))
    blocks += [sp.csr_matrix(np.ones((1, 1)))] * singletons
    g = sp.block_diag(blocks, format="csc")
    n = g.shape[0]
    obj = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(1, (30, n)).astype(float)),
        feature_names=[f"g{i}" for i in range(30)],
        cell_names=[f"c{i}" for i in range(n)])
    obj.graphs["G"] = Graph(g, cell_names=obj.cell_names())
    return obj


def _umap(obj, **kw):
    tc.run_umap(obj, graph="G", **kw)
    return np.asarray(obj.reductions["umap"].cell_embeddings).copy()


@pytest.mark.parametrize("parts, singletons", [(5, 0), (9, 0), (9, 3)])
def test_the_same_seed_gives_the_same_layout(parts, singletons):
    obj = _object(parts, singletons)
    np.random.seed(1)
    first = _umap(obj, seed=42)
    np.random.seed(2)  # numpy's global state must not matter
    second = _umap(obj, seed=42)
    np.testing.assert_array_equal(first, second)
    assert np.isfinite(first).all()
    assert np.abs(first - _umap(obj, seed=7)).max() > 1


def test_numpys_global_random_state_is_left_alone():
    obj = _object(9)
    np.random.seed(3)
    np.random.random(5)  # the generator's position, not only its key, must stay
    before = np.random.get_state()
    _umap(obj, seed=42)
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_the_data_is_the_zero_diagonal_graph_unshared_with_graph(monkeypatch):
    """RunUMAP.Graph's `data` is the graph with its diagonal zeroed, kept apart
    from the `graph` argument that umap-learn prunes in place."""
    import umap.umap_ as umap_

    seen = {}
    real = umap_.simplicial_set_embedding

    def spy(*args, **kw):
        seen["data"] = kw["data"].copy()
        seen["shares"] = np.shares_memory(kw["data"].data, kw["graph"].data)
        return real(*args, **kw)

    monkeypatch.setattr(umap_, "simplicial_set_embedding", spy)
    obj = _object(9, singletons=3)
    _umap(obj, seed=42)
    want = obj.graphs["G"]
    want = sp.csr_matrix(want.tocsr() if hasattr(want, "tocsr") else want)
    want.setdiag(0)
    want.eliminate_zeros()
    assert not seen["shares"]
    assert (abs(seen["data"] - want) > 0).nnz == 0


def test_the_metric_places_the_components_as_runumap_graph_does():
    """RunUMAP.Graph hands RunUMAP's metric (cosine) to umap-learn, which uses
    it between component centroids; a different metric places them elsewhere."""
    obj = _object(9)
    np.random.seed(0)
    cosine = _umap(obj, seed=42)
    np.random.seed(0)  # so that a run ignoring the metric would repeat itself
    euclidean = _umap(obj, seed=42, metric="euclidean")
    assert np.abs(cosine - euclidean).max() > 1
