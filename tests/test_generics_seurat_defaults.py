"""LayerData, GetAssayData, Loadings and Features read what Seurat's read (#259).

The rules were run in Seurat 6.0.1 / SeuratObject 5.4.0 on ``pbmc_small``:

* ``LayerData(obj)`` and ``GetAssayData(obj)`` read the default assay's ``data``, also
  when ``DefaultLayer`` is ``counts``; without ``data`` they warn and read ``counts``.
* on a split layer ``LayerData`` warns and reads the first part, ``GetAssayData`` stops;
* ``Loadings(projected = NULL)`` and ``Features(dr)`` take the projected loadings when the
  reduction has them; ``Loadings(dr)`` never does;
* without loadings ``Loadings`` is 0×0, and ``DimHeatmap`` stops.
"""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell import generics as g

GENES = [f"g{i}" for i in range(30)]
CELLS = [f"c{i}" for i in range(20)]


def _counts(seed=0):
    return sp.csc_matrix(np.random.default_rng(seed).poisson(1.5, (30, 20)).astype(float))


@pytest.fixture
def obj():
    o = tc.create_truecell_object(_counts(), feature_names=GENES, cell_names=CELLS)
    tc.normalize_data(o)
    o.assays["ADT"] = tc.create_assay5_object(_counts(1), feature_names=[f"p{i}" for i in range(30)],
                                              cell_names=CELLS)
    return o


def _reduction(projected=False):
    rng = np.random.default_rng(3)
    kw = {"feature_loadings_projected": rng.normal(size=(30, 4)),
          "feature_names_projected": GENES} if projected else {}
    return tc.DimReduc(rng.normal(size=(20, 4)), CELLS, feature_loadings=rng.normal(size=(6, 4)),
                       feature_names=GENES[:6], assay_used="RNA", key="PC_", **kw)


# ---------------------------------------------------------------------------
# layer_data and get_assay_data on the object
# ---------------------------------------------------------------------------

def test_layer_data_reads_the_default_assay(obj):
    assert (g.layer_data(obj, "counts") != _counts()).nnz == 0
    assert (g.layer_data(obj, "counts", assay="ADT") != _counts(1)).nnz == 0
    obj.default_assay = "ADT"
    assert (g.layer_data(obj, "counts") != _counts(1)).nnz == 0
    assert (g.get_assay_data(obj, "counts") != _counts(1)).nnz == 0


def test_layer_data_takes_cells_and_features(obj):
    part = g.layer_data(obj, "data", cells=["c3", "c1"], features=["g2"])
    want = obj.get_assay().layers["data"][[2], :][:, [3, 1]]
    np.testing.assert_array_equal(part.toarray(), want.toarray())


@pytest.mark.parametrize("generic", [g.layer_data, g.get_assay_data])
def test_an_assay_the_object_lacks_is_named(obj, generic):
    with pytest.raises(KeyError, match=r"'SCT' not found\. The object has \['RNA', 'ADT'\]"):
        generic(obj, "data", assay="SCT")


@pytest.mark.parametrize("generic", [g.layer_data, g.get_assay_data])
@pytest.mark.parametrize("of", [lambda o: o, lambda o: o.get_assay()], ids=["object", "assay"])
def test_without_a_layer_it_is_the_data(obj, generic, of):
    assert obj.get_assay().default_layer == "counts"
    assert (generic(of(obj)) != obj.get_assay().layers["data"]).nnz == 0


def test_without_a_data_layer_the_counts_are_read_with_a_warning(obj):
    for generic in (g.layer_data, g.get_assay_data):
        with pytest.warns(UserWarning, match="data layer is not found and counts layer is used"):
            assert (generic(obj, assay="ADT") != _counts(1)).nnz == 0


def test_a_split_layer_gives_its_first_part_or_stops(obj):
    obj.assays["RNA"] = obj.get_assay().split_layers(["a", "b"] * 10, layer="data")
    assert "data" not in obj.get_assay().layers
    with pytest.warns(UserWarning, match=r"split into \['data.a', 'data.b'\]"):
        assert g.layer_data(obj).shape == (30, 10)
    with pytest.raises(ValueError, match="run join_layers"):
        g.get_assay_data(obj)


def test_a_v3_assay_reads_data_too():
    o = tc.create_truecell_object(_counts(), feature_names=GENES, cell_names=CELLS, use_v5=False)
    tc.normalize_data(o)
    for generic in (g.layer_data, g.get_assay_data):
        assert (generic(o) != o.get_assay().data).nnz == 0


# ---------------------------------------------------------------------------
# projected=None, and a reduction without loadings
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("projected", [False, True])
def test_projected_none_asks_the_reduction(obj, projected):
    dr = obj.reductions["pca"] = _reduction(projected)
    want = dr.feature_loadings_projected if projected else dr.feature_loadings
    for loadings in (dr.loadings(None), g.loadings(dr, projected=None),
                     g.loadings(obj, projected=None)):
        assert loadings is want
    assert g.loadings(obj) is g.loadings(dr) is dr.feature_loadings
    names = GENES if projected else GENES[:6]
    assert g.features(dr) == dr.features() == g.features(dr, projected=None) == names
    assert g.features(dr, projected=False) == GENES[:6]


def test_set_loadings_sets_the_projected_ones():
    """``Loadings(d) <- m * 10`` on a CreateDimReducObject with loadings ``m`` (R 4.6.1,
    SeuratObject 5.4.0): ``feature.loadings`` stays ``m`` and ``feature.loadings.projected``
    is ``m * 10``. With ``projected = FALSE`` it is the other way round, 0x0 projected."""
    m = pd.DataFrame(np.arange(1.0, 7).reshape(3, 2, order="F"), index=["g1", "g2", "g3"])

    def new():
        return tc.DimReduc(np.arange(8.0).reshape(4, 2), CELLS[:4], feature_loadings=m.to_numpy(),
                           feature_names=list(m.index), key="PC_")
    dr = new()
    g.set_loadings(dr, m * 10)
    np.testing.assert_array_equal(dr.loadings(), m)
    np.testing.assert_array_equal(dr.loadings(projected=True), m * 10)
    assert g.features(dr) == dr.features(projected=True) == ["g1", "g2", "g3"]
    dr = new()
    g.set_loadings(dr, m * 10, projected=False)
    np.testing.assert_array_equal(dr.loadings(), m * 10)
    assert dr.loadings(projected=True).shape == (0, 0)
    # R: "New feature loadings must have the dimensions as currently calculated"
    with pytest.raises(ValueError, match="one column for each"):
        g.set_loadings(dr, m.iloc[:, :1])


def test_set_loadings_does_not_keep_names_that_are_not_the_rows():
    dr = tc.DimReduc(np.ones((4, 2)), CELLS[:4], feature_loadings=np.ones((3, 2)),
                     feature_names=["g1", "g2", "g3"])
    dr.set_loadings(np.zeros((3, 2)), projected=False)
    assert dr.features(projected=False) == ["g1", "g2", "g3"]
    dr.set_loadings(np.zeros((2, 2)), projected=False)
    assert dr.features(projected=False) == []
    with pytest.raises(ValueError, match="1 feature_names for 2"):
        dr.set_loadings(np.zeros((2, 2)), feature_names=["g1"])


def test_loadings_are_0_by_0_when_there_are_none(obj):
    obj.reductions["umap"] = tc.DimReduc(np.zeros((20, 2)), CELLS, key="umap_")
    obj.reductions["pca"] = _reduction()
    for projected in (False, True, None):
        assert g.loadings(obj, "umap", projected=projected).shape == (0, 0)
    assert g.loadings(obj, "pca", projected=True).shape == (0, 0)
    kept = obj.subset(cells=CELLS[:5])
    assert g.loadings(kept, "umap").shape == g.loadings(kept, "pca", projected=True).shape == (0, 0)


def test_subset_keeps_the_same_dims_of_both_loadings():
    dr = _reduction(projected=True)
    kept = dr.subset(dims=[2, 0])
    np.testing.assert_array_equal(kept.loadings(None), dr.feature_loadings_projected[:, [2, 0]])
    np.testing.assert_array_equal(kept.loadings(), dr.feature_loadings[:, [2, 0]])


def test_a_reader_of_the_pca_loadings_does_not_take_the_projected_names(obj):
    """JackStraw reads Loadings(projected = FALSE), so it needs those genes."""
    from truecell.jackstraw import _scaled_matrix_for_reduction

    tc.scale_data(obj, features=GENES)
    matrix, features = _scaled_matrix_for_reduction(obj, _reduction(projected=True), "scale.data")
    assert features == GENES[:6]
    assert matrix.shape == (6, 20)


def test_dim_heatmap_says_the_reduction_has_no_loadings(obj):
    pytest.importorskip("matplotlib").use("Agg")
    tc.scale_data(obj, features=GENES)
    obj.reductions["umap"] = tc.DimReduc(np.zeros((20, 2)), CELLS, key="umap_")
    with pytest.raises(ValueError, match="'umap' has no loadings"):
        tc.dim_heatmap(obj, dims=1, reduction="umap")
