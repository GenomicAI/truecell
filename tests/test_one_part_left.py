"""A split layer with one part left is read as the layer (#398).

Split an object by sample, subset it to one sample, and ``counts.a`` and ``data.a``
are left. Seurat 6.0.1 runs each of these on them, with the joined object's results,
and stops with two parts.
"""
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell import generics

matplotlib.use("Agg")
N = 120


def _object():
    rng = np.random.default_rng(3)
    counts = rng.poisson(rng.gamma(1.5, 2.0, (40, 1)), (40, N)).astype(float)
    counts[:10, ::2] *= 3
    obj = tc.create_truecell_object(
        counts=sp.csc_matrix(counts), feature_names=[f"g{i}" for i in range(40)],
        cell_names=[f"c{i}" for i in range(N)])
    obj.meta_data["sample"] = ["a", "b", "b"] * (N // 3)
    obj.meta_data["kind"] = ["k0", "k1"] * (N // 2)
    obj.idents = obj.meta_data["kind"]
    return obj


@pytest.fixture
def left():
    """``(one part left, the same cells never split, both parts)``."""
    whole, split = _object(), _object()
    split.assays["RNA"] = split.assays["RNA"].split_layers(split.meta_data["sample"])
    for obj in (whole, split):
        tc.normalize_data(obj)
    cells = [c for c, s in zip(whole.cell_names(), whole.meta_data["sample"]) if s == "a"]
    part = split.subset(cells=cells)
    assert list(part.assays["RNA"].layers) == ["counts.a", "data.a"]
    return part, whole.subset(cells=cells), split


@pytest.mark.parametrize("test_use", ["wilcox", "negbinom"])
def test_find_markers(left, test_use):
    part, whole, split = left
    pd.testing.assert_frame_equal(tc.find_markers(part, "k0", "k1", test_use=test_use),
                                  tc.find_markers(whole, "k0", "k1", test_use=test_use))
    with pytest.raises(ValueError, match="not joined"):
        tc.find_markers(split, "k0", "k1", test_use=test_use)


def test_find_all_markers(left):
    part, whole, _ = left
    found = tc.find_all_markers(part)
    assert len(found)
    pd.testing.assert_frame_equal(found, tc.find_all_markers(whole))


def test_the_layer_itself(left):
    part, whole, split = left
    want = whole.assays["RNA"].layer_data("data").toarray()
    tc.scale_data(part, features=part.feature_names())      # its name has "data" in it too
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for got in (part.assays["RNA"].layer_data("data"), part.assays["RNA"].layer_data(),
                    generics.get_assay_data(part), generics.layer_data(part)):
            np.testing.assert_array_equal(got.toarray(), want)
    with pytest.raises(KeyError, match="split into"):
        split.assays["RNA"].layer_data("data")


@pytest.mark.filterwarnings("ignore")
def test_sctransform_heatmap_and_leverage(left):
    part, whole, split = left
    np.testing.assert_allclose(tc.leverage_score(part, features=part.feature_names()),
                               tc.leverage_score(whole, features=whole.feature_names()), rtol=1e-12)
    tc.do_heatmap(part, features=["g0", "g1"], layer="data")
    with pytest.raises(ValueError, match=r"obj\.assays\['RNA'\]\.join_layers"):
        tc.do_heatmap(split, features=["g0", "g1"], layer="data")
    for obj in (part, whole):
        tc.sctransform(obj, verbose=False)
    got, want = (np.asarray(o.assays["SCT"].layer_data("data").todense()) for o in (part, whole))
    np.testing.assert_array_equal(got, want)


def test_a_part_that_lacks_cells_is_not_the_layer(left):
    split = left[2]
    assay = split.assays["RNA"]
    for name in ("counts.b", "data.b"):
        assay._drop_layer(name)
    with pytest.raises(KeyError, match="split into"):
        assay.layer_data("data")


@pytest.mark.filterwarnings("ignore")
def test_prep_sct_find_markers_reads_split_raw_counts():
    """Seurat joins them itself; this stopped and asked for join_layers()."""
    first, second = _object(), _object().rename_cells([f"d{i}" for i in range(N)])
    for obj in (first, second):
        tc.sctransform(obj, verbose=False)
    merged = first.merge(second)
    split = first.merge(second)
    split.assays["RNA"] = split.assays["RNA"].split_layers(["x", "y"] * N, layer="counts")
    for obj in (merged, split):
        tc.prep_sct_find_markers(obj, verbose=False)
    for layer in ("counts", "data"):
        np.testing.assert_array_equal(split.assays["SCT"].layers[layer].toarray(),
                                      merged.assays["SCT"].layers[layer].toarray())
