import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from truecell import Assay, Assay5, create_assay5_object, create_assay_object


def test_create(small_assay5):
    assert len(small_assay5.cells()) == 20
    assert len(small_assay5.features()) == 50


def test_layers_list(small_assay5):
    names = small_assay5.layers_list()
    assert "counts" in names


def test_default_layer(small_assay5):
    assert small_assay5.default_layer == "counts"


def test_set_default_layer(small_assay5):
    new_data = sp.csc_matrix(np.ones((50, 20)))
    small_assay5.layers["data"] = new_data
    small_assay5.default_layer = "data"
    assert small_assay5.default_layer == "data"


def test_layer_data(small_assay5):
    mat = small_assay5.layer_data("counts")
    assert mat.shape == (50, 20)


def test_layer_data_subset(small_assay5):
    cells = [f"cell_{i}" for i in range(5)]
    feats = [f"gene-{i}" for i in range(10)]
    sub = small_assay5.layer_data("counts", cells=cells, features=feats)
    assert sub.shape == (10, 5)


def test_variable_features(small_assay5):
    feats = [f"gene-{i}" for i in range(5)]
    small_assay5.variable_features = feats
    assert small_assay5.variable_features == feats


def test_subset(small_assay5):
    cells = [f"cell_{i}" for i in range(5)]
    feats = [f"gene-{i}" for i in range(10)]
    sub = small_assay5.subset(cells=cells, features=feats)
    assert len(sub.cells()) == 5
    assert len(sub.features()) == 10


def test_cast_assay_to_dense(small_assay5):
    dense = small_assay5.cast_assay(to_sparse=False)
    for mat in dense.layers.values():
        assert isinstance(mat, np.ndarray)


def test_repr(small_assay5):
    assert "Assay5" in repr(small_assay5)


# ----------------------------------------------------------------------
# split / join layers — R fidelity
#
# Found by the object-internals tutorial (T-obj). Before it, `split_layers`
# and `join_layers` had no call sites and no tests anywhere in the package,
# and the round trip was not the identity in three separate ways.
# ----------------------------------------------------------------------


def _ordered_assay():
    """4 features x 6 cells whose values encode their position, so a permuted
    column is visible by inspection rather than only by a checksum."""
    mat = sp.csc_matrix(np.arange(1, 25, dtype=float).reshape(4, 6))
    return create_assay5_object(
        counts=mat,
        feature_names=[f"g{i}" for i in range(4)],
        cell_names=[f"c{i}" for i in range(6)],
        key="rna_",
    )


def test_split_layers_uses_seurats_dot_separator():
    # Seurat names the parts `counts.batch1`; users match on that spelling.
    split = _ordered_assay().split_layers(["a", "b"] * 3, layer="counts")
    assert sorted(split.layers_list()) == ["counts.a", "counts.b"]


def test_join_layers_restores_the_original_layer_name():
    split = _ordered_assay().split_layers(["a", "b"] * 3, layer="counts")
    assert split.join_layers().layers_list() == ["counts"]


def test_join_layers_restores_the_original_cell_order():
    # The interleaved split is the point: joining in layer order would give
    # c0 c2 c4 c1 c3 c5 while the assay's own cell vector never moved, so the
    # matrix would be silently transposed against the metadata indexing it.
    #
    # Binds to whatever layer the join produced rather than naming "counts":
    # `cells()` returns the assay's full cell vector for a layer that does not
    # exist, so asking for "counts" after a join that produced "joined"
    # compares the object against itself and passes on the broken code.
    assay = _ordered_assay()
    split = assay.split_layers(["a", "b"] * 3, layer="counts")
    joined = split.join_layers()
    (name,) = joined.layers_list()
    assert joined.cells(name) == assay.cells()


def test_split_join_round_trip_is_the_identity():
    # Same reasoning: read back the layer that exists, so this fails on the
    # matrix's contents rather than on a KeyError for a differently-named one.
    assay = _ordered_assay()
    before = assay.layer_data("counts").toarray()
    joined = assay.split_layers(["a", "b"] * 3, layer="counts").join_layers()
    (name,) = joined.layers_list()
    assert np.array_equal(joined.layer_data(name).toarray(), before)


def test_join_layers_leaves_unsplit_layers_alone():
    # The no-argument call is R's idiom, and a prepared assay always carries
    # layers of differing feature counts. Blindly hstacking them raised
    # ValueError; `scale.data` must come through untouched — and must not be
    # mistaken for layer `scale` split into group `data`.
    assay = _ordered_assay()
    assay._add_layer("scale.data", np.ones((2, 6)),
                     feature_names=["g0", "g1"],
                     cell_names=assay.cells())
    joined = assay.split_layers(["a", "b"] * 3, layer="counts").join_layers()
    assert set(joined.layers_list()) == {"counts", "scale.data"}
    assert joined.layer_data("scale.data").shape == (2, 6)


def test_split_layers_generic_is_registered():
    # `split_layers` was declared in truecell.generics but never registered for
    # any type, so the documented generic raised NotImplementedError while the
    # method it should dispatch to worked fine.
    from truecell import generics as G
    split = G.split_layers(_ordered_assay(), ["a", "b"] * 3)
    assert sorted(split.layers_list()) == ["counts.a", "counts.b"]


def test_subset_keeps_the_split_provenance():
    # Without this, a subset of a split assay can never be rejoined:
    # `join_layers` finds no stems, returns the object unchanged, and reports
    # no error — the layers stay split forever.
    assay = _ordered_assay()
    split = assay.split_layers(["a", "b"] * 3, layer="counts")
    sub = split.subset(cells=["c0", "c2", "c4"])
    joined = sub.join_layers()
    assert joined.layers_list() == ["counts"]
    assert joined.cells("counts") == ["c0", "c2", "c4"]


# ----------------------------------------------------------------------
# set_layer_data on a layer over only some cells or features (#250).
# Expected values are SeuratObject 5.4.0's: `LayerData<-` on the assay below,
# made with CreateAssay5Object and split(f = c("x","x","x","y","y","y")).
# ----------------------------------------------------------------------


def _split_assay():
    counts = np.arange(1.0, 13.0).reshape(6, 2).T        # g1: 1 3 5 .., g2: 2 4 6 ..
    assay = create_assay5_object(sp.csc_matrix(counts), feature_names=["g1", "g2"],
                                 cell_names=[f"c{i}" for i in range(1, 7)])
    return assay.split_layers(list("xxxyyy")), counts


def _state(assay):
    return (
        {k: v.toarray().tolist() for k, v in assay.layers.items()},
        list(assay.layers), assay.default_layer,
        dict(assay._layer_cells), dict(assay._layer_features), dict(assay._split_stems),
        {k: v.tolist() for k, v in assay._cells.items()},
        {k: v.tolist() for k, v in assay._features.items()},
    )


def test_a_data_frame_layer_is_matched_by_its_names():
    """As Seurat's `LayerData<-`: any order, and some of the genes and cells will do."""
    assay, counts = _split_assay()
    frame = pd.DataFrame(counts, index=["g1", "g2"], columns=[f"c{i}" for i in range(1, 7)])
    assay.set_layer_data("data", frame.iloc[::-1, ::-1])
    np.testing.assert_array_equal(assay.layer_data("data"), counts)
    assay.set_layer_data("data", frame.loc[["g2"], ["c6", "c2"]])
    assert (assay.features("data"), assay.cells("data")) == (["g2"], ["c2", "c6"])
    np.testing.assert_array_equal(assay.layer_data("data"), [[4, 12]])
    frame = pd.DataFrame(counts.copy())                                     # without names
    assay.set_layer_data("data", frame)
    frame.loc[0] = 1000                                     # the assay has a copy of its own
    np.testing.assert_array_equal(assay.layer_data("data"), counts)
    with pytest.raises(ValueError, match="Cannot find 1 of the 2 feature names given, e.g. zz"):
        assay.set_layer_data("data", frame.set_axis(["g1", "zz"]))


@pytest.mark.filterwarnings("ignore:Feature names cannot have underscores")
def test_a_data_frame_with_the_names_the_assay_was_made_from():
    """The assay turned HLA_A into HLA-A; the table the user has still says HLA_A."""
    frame = pd.DataFrame([[1.0, 2], [3, 4]], index=["HLA_A", "g2"], columns=["c1", "c2"])
    assay = create_assay5_object(frame)
    assay.set_layer_data("data", frame.iloc[::-1])
    np.testing.assert_array_equal(assay.layer_data("data"), frame)


@pytest.mark.filterwarnings("ignore:Feature names cannot have underscores")
@pytest.mark.parametrize("make", [create_assay5_object, create_assay_object])
@pytest.mark.parametrize("genes, cells, message", [
    (["A", "A", "B"], ["w", "x"], "Feature names must be unique. 1 repeated: A"),
    (["HLA_A", "HLA-A", "B"], ["w", "x"], "Feature names must be unique. 1 repeated: HLA-A"),
    (["A", "B", "C"], ["w", "w"], "Cell names must be unique. 1 repeated: w"),
])
def test_a_repeated_name_is_refused(make, genes, cells, message):
    """Seurat 6.0.1 stops on all three for a v5 assay: "Duplicate rownames not allowed"."""
    with pytest.raises(ValueError, match=message):
        make(np.ones((3, 2)), feature_names=genes, cell_names=cells)


def test_a_layer_cannot_name_a_cell_twice():
    assay, counts = _split_assay()
    with pytest.raises(ValueError, match="Cell names must be unique"):
        assay.set_layer_data("data", counts[:, :2], cell_names=["c1", "c1"])


@pytest.mark.parametrize("make", [create_assay5_object, create_assay_object])
def test_indexing_takes_names_in_any_list(make):
    assay = make(np.ones((3, 2)), feature_names=["a", "b", "c"], cell_names=["w", "x"])
    for one in (["b"], "b", np.array(["b"]), pd.Index(["b"]), pd.Series(["b"])):
        assert assay[one].features() == ["b"] and assay[one].cells() == ["w", "x"]
    assert assay[:, "x"].cells() == ["x"] and assay[:, "x"].features() == ["a", "b", "c"]
    assert assay[0:2].features() == ["a", "b"]                 # by position (#454)
    with pytest.raises(TypeError, match="features are given by name"):
        assay[1]


@pytest.mark.parametrize("make", [create_assay5_object, create_assay_object])
@pytest.mark.parametrize("kind", [sp.csc_matrix, sp.csr_matrix, sp.coo_matrix])
def test_entries_stored_in_parts_are_added_up(make, kind):
    """Variable genes were picked from a variance over the parts."""
    values, rows = np.array([1.0, 2, 4, 1]), np.array([0, 0, 1, 1])
    parts = kind((values, (rows, rows)) if kind is sp.coo_matrix else
                 (values, rows, np.array([0, 2, 4])), shape=(2, 2))
    whole = kind(parts.toarray())
    kwargs = {"feature_names": ["a", "b"], "cell_names": ["w", "x"]}
    for assay in (make(parts, **kwargs), Assay5({"counts": parts}, **kwargs), Assay(parts, **kwargs)):
        counts = assay.layer_data("counts")
        assert counts.nnz == 2 and (counts != whole).nnz == 0
    assert parts.nnz == 4                                           # the caller's is as it was


@pytest.mark.parametrize("layer", ["counts.x", "counts.y"])
def test_a_partial_layer_can_be_replaced_by_one_over_every_cell(layer):
    assay, counts = _split_assay()
    assay.set_layer_data(layer, sp.csc_matrix(counts * 10))
    assert assay.layers_list() == ["counts.x", "counts.y"]
    assert assay.cells(layer) == ["c1", "c2", "c3", "c4", "c5", "c6"]
    assert assay._cells[layer].all()
    np.testing.assert_array_equal(assay.layer_data(layer).toarray(), counts * 10)


def test_a_feature_subset_layer_can_be_replaced_by_one_over_every_feature():
    assay, counts = _split_assay()
    assay.set_layer_data("scale.data", counts[:1], feature_names=["g2"])
    assay.set_layer_data("scale.data", counts)
    assert assay.features("scale.data") == ["g1", "g2"]


def test_a_replacement_that_fits_the_layers_own_span_keeps_it():
    # Seurat gives nameless columns the assay's first cells, c1 to c3 here, which
    # labels a replaced counts.y with counts.x's cells. truecell keeps c4 to c6.
    assay, counts = _split_assay()
    assay.set_layer_data("counts.y", sp.csc_matrix(counts[:, 3:] * 10))
    assert assay.cells("counts.y") == ["c4", "c5", "c6"]


@pytest.mark.parametrize("value, kwargs", [
    (np.ones((2, 5)), {}),
    (np.ones((3, 3)), {}),
    (np.ones((2, 6)), {"cell_names": ["c1", "c2"]}),
    (np.ones((2, 3)), {"feature_names": ["g1"]}),
])
def test_a_refused_layer_changes_nothing(value, kwargs):
    assay, _ = _split_assay()
    before = _state(assay)
    with pytest.raises(ValueError, match="were supplied"):
        assay.set_layer_data("counts.x", value, **kwargs)
    assert _state(assay) == before


def test_replacing_the_default_layer_keeps_it_first_and_default():
    counts = np.ones((2, 3))
    assay = create_assay5_object(sp.csc_matrix(counts), feature_names=["g1", "g2"],
                                 cell_names=["a", "b", "c"])
    assay.set_layer_data("data", counts)
    assay.set_layer_data("counts", sp.csc_matrix(counts * 2))
    assert assay.layers_list() == ["counts", "data"]
    assert assay.default_layer == "counts"


@pytest.mark.parametrize("layer, first_row", [
    ("counts.x", [10, 30, 50, 70, 90, 110]),    # every cell is in counts.x, which is first
    ("counts.y", [1, 3, 5, 70, 90, 110]),       # c1 to c3 are in counts.x first
])
def test_a_cell_in_two_split_layers_joins_with_the_first_ones_values(layer, first_row):
    assay, counts = _split_assay()
    assay.set_layer_data(layer, sp.csc_matrix(counts * 10))
    joined = assay.join_layers()
    assert joined.layers_list() == ["counts"]
    np.testing.assert_array_equal(joined.layer_data("counts").toarray()[0], first_row)
