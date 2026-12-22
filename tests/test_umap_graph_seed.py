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

The data is the graph as given, with its diagonal zeroed but not symmetrized,
as RunUMAP.Graph passes it (#307). On an asymmetric graph, such as a kNN
graph, the symmetrized data moved the component centroids, and with a metric
other than cosine the layout moved by up to 24.6.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.graph import Graph


def _object(parts, singletons=0, symmetric=True):
    rng = np.random.default_rng(0)
    blocks = []
    for _ in range(parts):
        b = (rng.random((40, 40)) < 0.4) * rng.random((40, 40))
        if symmetric:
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
    from umap import umap_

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


def _spy(monkeypatch):
    from umap import umap_

    seen = {}
    real = umap_.simplicial_set_embedding

    def spy(*args, **kw):
        seen["data"] = sp.csr_matrix(kw["data"]).copy()
        seen["graph"] = sp.csr_matrix(kw["graph"]).copy()
        seen["data_object"] = kw["data"]
        seen["graph_object"] = kw["graph"]
        return real(*args, **kw)

    monkeypatch.setattr(umap_, "simplicial_set_embedding", spy)
    return seen


def _zero_diagonal(g):
    g = sp.csr_matrix(g.tocsr() if hasattr(g, "tocsr") else g)
    g.setdiag(0)
    g.eliminate_zeros()
    return g


def test_the_data_of_an_asymmetric_graph_is_not_symmetrized(monkeypatch):
    """RunUMAP.Graph: `diag(object) <- 0; data <- object`, with no
    symmetrization (#307), and the graph laid out is that graph too (#274)."""
    seen = _spy(monkeypatch)
    obj = _object(9, singletons=3, symmetric=False)
    _umap(obj, seed=42)
    want = _zero_diagonal(obj.graphs["G"])
    assert (abs(want - want.T) > 0).nnz > 0  # the input is asymmetric
    assert (abs(seen["data"] - want) > 0).nnz == 0
    assert (abs(seen["graph"] - want) > 0).nnz == 0


def test_pruning_the_graph_laid_out_leaves_the_data_whole(monkeypatch):
    """`data` is passed without a copy: umap-learn prunes the weak edges of
    `graph` in place, and that must not reach `data`, whose centroids place
    the components from the unpruned graph, as in Seurat (#307)."""
    seen = _spy(monkeypatch)
    obj = _object(9, singletons=3, symmetric=False)
    _umap(obj, seed=42, metric="euclidean")
    # umap-learn did prune the graph it was given ...
    pruned = sp.csr_matrix(seen["graph_object"])
    pruned.eliminate_zeros()
    assert pruned.nnz < seen["graph"].nnz
    # ... and the data, read after the call, is the graph as given, unpruned.
    after = sp.csr_matrix(seen["data_object"])
    assert after.nnz == seen["data"].nnz
    assert (abs(after - _zero_diagonal(obj.graphs["G"])) > 0).nnz == 0


def test_an_asymmetric_graph_places_its_components_from_the_graph_as_given():
    """With a metric other than cosine the component centroids of the graph as
    given place the components; those of the symmetrized graph put them up to
    24.6 away (#307)."""
    from sklearn.utils import check_random_state
    from umap import umap_

    obj = _object(9, symmetric=False)
    ours = _umap(obj, seed=42, metric="euclidean")

    given = _zero_diagonal(obj.graphs["G"])
    sym = given.maximum(given.T).tocsr()
    a, b = umap_.find_ab_params(1.0, 0.3)
    kw = {"n_components": 2, "initial_alpha": 1.0, "a": a, "b": b,
          "gamma": 1.0, "negative_sample_rate": 5, "n_epochs": 200,
          "init": "spectral", "metric": "euclidean", "metric_kwds": {},
          "densmap": False, "densmap_kwds": {}, "output_dens": False,
          "output_metric": "euclidean", "output_metric_kwds": {}}

    def layout(data):
        coords, _ = umap_.simplicial_set_embedding(
            data=data, graph=given.tocoo(copy=True),
            random_state=check_random_state(42), **kw)
        coords = np.asarray(coords, dtype=float)
        return coords - coords.mean(axis=0)     # centred, as RunUMAP.Graph (#274)

    np.testing.assert_array_equal(ours, layout(given.copy()))
    assert np.abs(ours - layout(sym.copy())).max() > 1
