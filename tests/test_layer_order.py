"""A layer computed from another is named by that layer's own cells and genes (#250).

A v5 layer may hold the assay's cells in another order, or only some of them.
The functions that compute one layer from another wrote it back without names,
so values in the source layer's order were stored under the old layer's names.

Seurat 6.0.1's NormalizeData copies the source layer's cells and features to
the layer it saves, and ScaleData names its result by the matrix it scaled.
"""
import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.assay5 import create_assay5_object

GENES = ["g1", "g2", "g3"]
CELLS = ["c1", "c2", "c3", "c4"]
COUNTS = np.array([[4, 1, 0, 7],
                   [0, 5, 3, 1],
                   [6, 2, 3, 2]], dtype=float)


def _object():
    obj = tc.create_truecell_object(sp.csc_matrix(COUNTS), feature_names=GENES,
                                    cell_names=CELLS)
    tc.normalize_data(obj)
    return obj, obj.assays["RNA"]


def _reverse(assay, layer):
    """Store ``layer`` again with its cells and features in the opposite order."""
    cells, features = assay.cells(layer)[::-1], assay.features(layer)[::-1]
    assay.set_layer_data(layer, sp.csc_matrix(assay.layers[layer])[::-1, ::-1],
                         cell_names=cells, feature_names=features)


def _values(assay, layer, cells=None, features=None):
    """The layer as a dense array, its rows and columns picked by name."""
    held_f, held_c = assay.features(layer), assay.cells(layer)
    mat = sp.csc_matrix(assay.layers[layer]).toarray()
    return mat[np.ix_([held_f.index(f) for f in features or assay.features()],
                      [held_c.index(c) for c in cells or assay.cells()])]


@pytest.mark.parametrize("method", ["LogNormalize", "CLR", "RC"])
@pytest.mark.parametrize("reversed_layer", ["data", "counts"])
def test_normalize_data_names_the_layer_by_the_counts(method, reversed_layer):
    obj, assay = _object()
    tc.normalize_data(obj, normalization_method=method)
    want = _values(assay, "data")

    _reverse(assay, reversed_layer)
    tc.normalize_data(obj, normalization_method=method)
    np.testing.assert_allclose(_values(assay, "data"), want, rtol=1e-12)


def test_normalize_data_of_a_partial_counts_layer():
    # R: b <- CreateAssay5Object(data = full)
    #    LayerData(b, "counts", features = c("g1", "g3"), cells = c("c2", "c4")) <- m
    #    LayerData(NormalizeData(b), "data")
    obj, assay = _object()
    part = create_assay5_object(data=assay.layers["data"], feature_names=GENES,
                                cell_names=CELLS)
    part.set_layer_data("counts", sp.csc_matrix(COUNTS[np.ix_([0, 2], [1, 3])]),
                        feature_names=["g1", "g3"], cell_names=["c2", "c4"])
    obj.assays["RNA"] = part
    tc.normalize_data(obj)
    assert part.features("data") == ["g1", "g3"]
    assert part.cells("data") == ["c2", "c4"]
    np.testing.assert_allclose(part.layers["data"].toarray(),
                               [[8.112028038, 8.959154507],
                                [8.805025253, 7.706712874]], rtol=1e-9)


@pytest.mark.parametrize("reversed_layer", ["data", "scale.data"])
def test_scale_data_names_the_layer_by_the_data(reversed_layer):
    obj, assay = _object()
    tc.scale_data(obj, features=GENES)
    want = _values(assay, "scale.data")

    _reverse(assay, reversed_layer)
    tc.scale_data(obj, features=GENES)
    np.testing.assert_allclose(_values(assay, "scale.data"), want, rtol=1e-12)


def test_scale_data_of_a_partial_data_layer():
    # R: LayerData(s, "data") <- full[, c("c4", "c2", "c1")]
    #    LayerData(ScaleData(s, features = rownames(m)), "scale.data")
    # over a scale.data that already held all four cells.
    obj, assay = _object()
    tc.scale_data(obj, features=GENES)
    assay.set_layer_data("data", assay.layers["data"][:, [3, 1, 0]],
                         cell_names=["c4", "c2", "c1"])
    tc.scale_data(obj, features=GENES)
    assert sorted(assay.cells("scale.data")) == ["c1", "c2", "c4"]
    np.testing.assert_allclose(
        _values(assay, "scale.data", cells=["c1", "c2", "c4"]),
        [[0.2288396024, -1.0945852603, 0.8657456579],
         [-1.1316776346, 0.7645327993, 0.3671448354],
         [1.1331929345, -0.3744888673, -0.7587040672]], rtol=1e-9)


def _counts(seed, n_genes=60, n_cells=80):
    rng = np.random.default_rng(seed)
    depth = rng.uniform(0.5, 2.0, n_cells)
    return rng.poisson(np.outer(rng.gamma(2.0, 2.0, n_genes), depth)).astype(float)


def _sct_object(seed, prefix, scale=1):
    counts = _counts(seed) * scale
    return tc.create_truecell_object(
        sp.csc_matrix(counts), feature_names=[f"g{i}" for i in range(counts.shape[0])],
        cell_names=[f"{prefix}{i}" for i in range(counts.shape[1])])


def test_sctransform_names_its_layers_by_the_counts():
    straight, turned = _sct_object(0, "c"), _sct_object(0, "c")
    _reverse(turned.assays["RNA"], "counts")
    for obj in (straight, turned):
        tc.sctransform(obj, verbose=False)
    want, got = straight.assays["SCT"], turned.assays["SCT"]
    assert got.cells() == want.cells()
    genes = sorted(want.features())
    assert sorted(got.features()) == genes
    for layer in ("counts", "data"):
        np.testing.assert_allclose(_values(got, layer, features=genes),
                                   _values(want, layer, features=genes), rtol=1e-6)


@pytest.mark.parametrize("assay,layer", [("RNA", "counts"), ("SCT", "counts"), ("SCT", "data")])
def test_prep_sct_find_markers_keeps_values_with_their_cells(assay, layer):
    def merged():
        parts = [_sct_object(1, "a"), _sct_object(2, "b", scale=3)]
        for part in parts:
            tc.sctransform(part, verbose=False)
        return parts[0].merge(parts[1])

    straight, turned = merged(), merged()
    # One layer to read from or write to, whatever the merge made of them.
    for obj in (straight, turned):
        obj.assays["RNA"].join_layers()
    _reverse(turned.assays[assay], layer)
    for obj in (straight, turned):
        tc.prep_sct_find_markers(obj, verbose=False)
    for name in ("counts", "data"):
        np.testing.assert_allclose(_values(turned.assays["SCT"], name),
                                   _values(straight.assays["SCT"], name), rtol=1e-12)


@pytest.mark.parametrize("scale", [True, False])
def test_integrate_data_keeps_values_with_their_cells(scale):
    def integrated(turn):
        objects = [_sct_object(3, "a"), _sct_object(4, "b")]
        for obj in objects:
            tc.normalize_data(obj)
            tc.find_variable_features(obj, nfeatures=40)
        if turn:
            for obj in objects:
                _reverse(obj.assays["RNA"], "data")
        if not scale:
            for obj in objects:
                tc.scale_data(obj, features=obj.assays["RNA"].features())
        anchors = tc.find_integration_anchors(objects, anchor_features=40, dims=10,
                                              scale=scale)
        return tc.integrate_data(anchors, k_weight=10).assays["integrated"]

    want, got = integrated(False), integrated(True)
    assert got.cells() == want.cells() and got.features() == want.features()
    np.testing.assert_allclose(np.asarray(got.data), np.asarray(want.data), rtol=1e-6)
