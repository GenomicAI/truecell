"""run_spca uses the graph as given, as Seurat's RunSPCA does (#311).

Seurat 6.0.1's ``RunSPCA.default`` forms ``HSIC <- object %*% graph %*%
t(object)`` and takes ``irlba(A = HSIC, nv = npcs)``: the loadings are the left
singular vectors ``u``, the embeddings ``t(object) %*% u`` and the stdev
``d / sqrt(max(1, nrow(HSIC) - 1))``. run_spca used to symmetrise the graph,
``(G + Gᵀ) / 2``, and take eigenvectors; on a directed KNN graph that gave other
components, and the stdev was the spread of the embeddings.

The reference is Seurat 6.0.1's ``RunSPCA`` on a Seurat object holding this
file's scaled matrix and graphs (tests/data/make_spca_r_reference.R): the
directed ``RNA_nn`` from find_neighbors, a weighted directed graph, and the
symmetric ``RNA_snn``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.graph import Graph

GRAPHS = ("RNA_nn", "weighted", "RNA_snn")


def _r():
    return json.loads((Path(__file__).parent / "data" / "spca_r_reference.json").read_text())


def _object(use_v5=True):
    """120 cells in four planted types of unequal size, 60 variable genes."""
    rng = np.random.default_rng(311)
    n_cells, n_genes = 120, 150
    props = np.array([0.40, 0.30, 0.20, 0.10])
    kind = rng.choice(len(props), n_cells, p=props)
    mean = rng.gamma(0.8, 1.0, n_genes) + 0.2
    marker = np.arange(n_genes)[:, None] // 20 == kind[None, :]
    mean = mean[:, None] * np.where(marker, 6.0, 1.0)
    obj = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(mean).astype(float)),
        feature_names=[f"g{i}" for i in range(n_genes)],
        cell_names=[f"c{i}" for i in range(n_cells)], use_v5=use_v5)
    tc.normalize_data(obj)
    tc.find_variable_features(obj, nfeatures=60)
    tc.scale_data(obj)
    tc.run_pca(obj, n_pcs=10)
    tc.find_neighbors(obj, dims=range(10), k_param=10)
    # A weighted directed graph: each cell's ten nearest neighbours with
    # random weights, so no edge has the weight of its reverse.
    nn = obj.graphs["RNA_nn"].tocsr().astype(float)
    nn.data = rng.uniform(0.1, 1.0, nn.nnz)
    obj.graphs["weighted"] = Graph(nn.tocsc(), cell_names=obj.cell_names(),
                                   assay_used="RNA")
    return obj


def _features(obj):
    return list(obj.get_assay().variable_features)


def _scaled(obj):
    """The scaled matrix (features × cells) the reference was made from."""
    a = obj.get_assay()
    feats = _features(obj)
    if hasattr(a, "_layer_features"):  # v5
        x, rows = a.layers["scale.data"], list(a._layer_features["scale.data"])
    else:  # v3
        x, rows = a.scale_data, list(a.features("scale_data"))
    x = np.asarray(x.todense() if sp.issparse(x) else x)
    return x[[rows.index(f) for f in feats]]


def write_inputs(out_dir):
    """Write the scaled matrix and the graphs for make_spca_r_reference.R."""
    import scipy.io
    out = Path(out_dir)
    obj = _object()
    feats = _features(obj)
    x = _scaled(obj)
    with open(out / "spca_scaled.csv", "w") as fh:
        fh.write("," + ",".join(obj.cell_names()) + "\n")
        fh.writelines(name + "," + ",".join(repr(float(v)) for v in row) + "\n"
                      for name, row in zip(feats, x))
    for name in GRAPHS:
        scipy.io.mmwrite(str(out / f"{name}.mtx"), obj.graphs[name].tocsc().astype(float))


def _signed(a, b):
    """``a`` with each column's sign matched to ``b``'s."""
    return a * np.sign(np.sum(a * b, axis=0))


def test_the_reference_is_seurat_6():
    assert _r()["versions"]["Seurat"] == "6.0.1"


def test_the_nn_graph_is_directed():
    """Otherwise this file would not test #311."""
    obj = _object()
    for name in ("RNA_nn", "weighted"):
        g = obj.graphs[name].tocsr()
        assert abs(g - g.T).max() > 0.5


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("graph", GRAPHS)
def test_run_spca_matches_seurat(graph, use_v5):
    ref = _r()["graphs"][graph]
    obj = _object(use_v5)
    assert _features(obj) == _r()["features"]
    tc.run_spca(obj, graph=graph, npcs=10)
    dr = obj.reductions["spca"]
    assert list(dr.features()) == ref["features"]
    load_r = np.array(ref["loadings"]).T                    # features × npcs
    emb_r = np.array(ref["embeddings"]).T                   # cells × npcs
    load = np.asarray(dr.feature_loadings)
    emb = np.asarray(dr.cell_embeddings)
    assert load.shape == load_r.shape and emb.shape == emb_r.shape
    # irlba stops at its own tolerance: against an exact SVD of HSIC its tenth
    # vector is up to 3e-8 off on these graphs, where run_spca's is 4e-15 off.
    np.testing.assert_allclose(_signed(load, load_r), load_r, atol=1e-6)
    np.testing.assert_allclose(_signed(emb, emb_r), emb_r,
                               atol=1e-6 * np.abs(emb_r).max())
    np.testing.assert_allclose(dr.stdev, ref["stdev"], rtol=1e-10)


def test_symmetrising_the_graph_would_miss_seurat():
    """The test above has teeth: the old (G + Gᵀ)/2 lands far from RunSPCA."""
    ref = _r()["graphs"]["RNA_nn"]
    obj = _object()
    g = obj.graphs["RNA_nn"].tocsc()
    obj.graphs["sym"] = Graph(((g + g.T) * 0.5).tocsc(),
                              cell_names=obj.cell_names(), assay_used="RNA")
    tc.run_spca(obj, graph="sym", npcs=10)
    load = np.asarray(obj.reductions["spca"].feature_loadings)
    load_r = np.array(ref["loadings"]).T
    assert np.abs(_signed(load, load_r) - load_r).max() > 1e-2
