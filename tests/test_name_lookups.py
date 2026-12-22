"""Reading an assay by cell and feature name, the same way in both classes (#255).

``Assay5.layer_data`` and the v3 ``Assay.subset`` looked each name up with
``list.index``: a scan per name, and a ``ValueError`` where the v3
``Assay.layer_data`` raised a ``KeyError`` naming what was missing.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import truecell as tc
from truecell.transfer import _data_rows

FEATURES = ["g1", "g2", "g3", "g4"]
CELLS = [f"c{i}" for i in range(1, 7)]
COUNTS = np.arange(1.0, 25.0).reshape(6, 4).T


def _dense(m):
    return m.toarray() if sp.issparse(m) else np.asarray(m)


def _object(use_v5, scaled=("g3", "g1")):
    """Counts 1 to 24 down the columns, ``data`` a tenth of them, and a scaled
    layer over two genes, as in the R snippets the expected values come from."""
    obj = tc.create_truecell_object(sp.csc_matrix(COUNTS), feature_names=FEATURES,
                                    cell_names=CELLS, use_v5=use_v5)
    assay = obj.get_assay()
    rows = COUNTS[[FEATURES.index(g) for g in scaled]]
    if use_v5:
        assay.set_layer_data("data", sp.csc_matrix(COUNTS / 10))
        assay.set_layer_data("scale.data", rows, feature_names=list(scaled))
    else:
        assay.data = sp.csc_matrix(COUNTS / 10)
        assay._set_layer("scale_data", rows, list(scaled))
    return obj


both = pytest.mark.parametrize("use_v5", [True, False])


@both
def test_rows_and_columns_come_in_the_order_asked(use_v5):
    assay = _object(use_v5).get_assay()
    got = _dense(assay.layer_data("counts", features=(g for g in ["g3", "g1", "g3"]),
                                  cells=["c5", "c2"]))
    np.testing.assert_array_equal(got, [[19, 7], [17, 5], [19, 7]])


@both
@pytest.mark.parametrize("asked, message", [
    ({"features": ["g3", "zz"]}, r"1 feature\(s\) not in layer 'counts', e.g. \['zz'\]"),
    ({"cells": ["c1", "zz"]}, r"1 cell\(s\) not in layer 'counts', e.g. \['zz'\]"),
])
def test_a_missing_name_is_the_same_key_error_in_both_classes(use_v5, asked, message):
    with pytest.raises(KeyError, match=message):
        _object(use_v5).get_assay().layer_data("counts", **asked)


@both
def test_subset_leaves_out_names_the_assay_lacks(use_v5):
    # SeuratObject 5.4.0: subset(assay, features = c("g1", "zz")) is 1 x 6 and
    # subset(assay, cells = c("c1", "zz")) is 4 x 1, for both classes. With none
    # found it stops, except that the v3 class returns no cells.
    assay = _object(use_v5).get_assay()
    assert assay.subset(features=["g1", "zz"]).features() == ["g1"]
    assert assay.subset(cells=["c1", "zz"]).cells() == ["c1"]
    with pytest.raises(KeyError, match="None of the features provided"):
        assay.subset(features=["zz"])
    with pytest.raises(KeyError, match="None of the cells provided"):
        assay.subset(cells=["zz"])
    assert assay.subset(features=[]).features() == []


class _Counted(str):
    """A name that counts how often it is compared with another."""

    compared = 0
    __hash__ = str.__hash__

    def __eq__(self, other):
        _Counted.compared += 1
        return str.__eq__(self, other)


@both
@pytest.mark.parametrize("read", [
    lambda a, cells, genes: a.layer_data("counts", cells=cells, features=genes),
    lambda a, cells, genes: a.subset(cells=cells, features=genes),
], ids=["layer_data", "subset"])
def test_a_lookup_does_not_scan_the_names(use_v5, read):
    """Counted, not timed: ``list.index`` compares about n * n / 2 names."""
    n = 600
    make = tc.create_assay5_object if use_v5 else tc.create_assay_object
    assay = make(counts=sp.csc_matrix(np.ones((n, n))),
                 feature_names=[f"g{i}" for i in range(n)],
                 cell_names=[f"c{i}" for i in range(n)])
    cells = [_Counted(f"c{i}") for i in range(n)]
    genes = [_Counted(f"g{i}") for i in range(n)]
    _Counted.compared = 0
    read(assay, cells, genes)
    assert _Counted.compared <= 20 * n


def test_mapping_names_a_missing_gene_rather_than_a_missing_layer():
    obj = _object(True)
    with pytest.raises(KeyError, match="zz"):
        _data_rows(obj, ["g1", "zz"])
    obj.get_assay()._drop_layer("data")
    with pytest.raises(ValueError, match="normalize_data"):
        _data_rows(obj, ["g1"])


@both
def test_features_stops_for_a_layer_the_assay_does_not_have(use_v5):
    assay = _object(use_v5).get_assay()
    assert assay.features("scale.data") == ["g3", "g1"]
    assert assay.features("data") == FEATURES
    for read in (assay.features, assay.layer_data):
        with pytest.raises(KeyError, match="Layer 'nope' not found"):
            read("nope")


def test_features_and_layer_data_agree_on_the_v3_spelling():
    # "scale_data" is the v3 slot. The v5 layer is "scale.data" only, as in Seurat;
    # features() used to answer with every gene.
    v5, v3 = _object(True).get_assay(), _object(False).get_assay()
    for read in (v5.features, v5.layer_data):
        with pytest.raises(KeyError, match="'scale_data' not found.*'scale.data'"):
            read("scale_data")
    assert v3.features("scale_data") == ["g3", "g1"]


@both
def test_layers_lists_what_the_assay_holds(use_v5):
    # Layers(assay) and Layers(object) in SeuratObject 5.4.0, for both classes.
    obj = _object(use_v5)
    for x in (obj, obj.get_assay()):
        assert tc.generics.layers(x) == ["counts", "data", "scale.data"]
        assert tc.generics.layers(x, pattern="^c") == ["counts"]
    unscaled = tc.create_truecell_object(sp.csc_matrix(COUNTS), feature_names=FEATURES,
                                         cell_names=CELLS, use_v5=use_v5)
    assert "scale.data" not in tc.generics.layers(unscaled)


# FetchData on the object above, SeuratObject 5.4.0; both classes give the same.

@both
def test_fetch_data_leaves_out_a_gene_the_layer_lacks(use_v5):
    with pytest.warns(UserWarning, match=r"not found in .*'scale.data'.*: g2$"):
        got = _object(use_v5).fetch_data(["g3", "g2"], layer="scale.data")
    assert list(got.columns) == ["g3"]
    assert got["g3"].tolist() == [3, 7, 11, 15, 19, 23]


@both
def test_fetch_data_leaves_out_a_name_found_nowhere(use_v5):
    with pytest.warns(UserWarning, match="requested variables were not found.*: zz$") as seen:
        got = _object(use_v5).fetch_data(["g1", "zz", "nCount_RNA"])
    assert len(seen) == 1 and seen[0].filename == __file__
    assert list(got.columns) == ["g1", "nCount_RNA"]
    np.testing.assert_allclose(got["g1"], [0.1, 0.5, 0.9, 1.3, 1.7, 2.1])
    with pytest.warns(UserWarning, match=r"z10 \(10 of 12 shown\)$"):
        _object(use_v5).fetch_data(["g1", *(f"z{i}" for i in range(1, 13))])


@both
@pytest.mark.parametrize("asked, layer", [
    (["zz", "yy"], None),
    (["g2"], "scale.data"),
    (["nCount_RNA", "g2"], "scale.data"),   # Seurat stops, though nCount_RNA is there
])
def test_fetch_data_stops_when_nothing_is_found(use_v5, asked, layer):
    with pytest.raises(KeyError, match="None of the requested variables were found"):
        _object(use_v5).fetch_data(asked, layer=layer)


@both
def test_fetch_data_with_every_name_present_does_not_warn(use_v5, recwarn):
    assert list(_object(use_v5).fetch_data(["g2", "nCount_RNA"]).columns) == ["g2", "nCount_RNA"]
    assert not recwarn.list


def test_fetch_data_reads_a_split_layer_and_leaves_out_what_no_part_holds():
    # features() now stops for a layer the assay lacks, and a split "data" is one.
    obj = _object(True)
    obj.get_assay()._drop_layer("scale.data")
    obj.assays["RNA"] = obj.get_assay().split_layers(list("aabbab"))
    with pytest.raises(KeyError, match="'data' not found. It is split into"):
        obj.get_assay().features("data")
    with pytest.warns(UserWarning, match=": zz$"):
        got = obj.fetch_data(["g1", "zz"])
    np.testing.assert_allclose(got["g1"], [0.1, 0.5, 0.9, 1.3, 1.7, 2.1])


# FetchData on counts 1 to 24 (assay RNA) and an ADT assay of p1 and g1, 100 times the
# first two rows; identities x and y in turn. SeuratObject 5.4.0; v3 and v5 agree.

def _two_assays(use_v5):
    obj = tc.create_truecell_object(sp.csc_matrix(COUNTS), feature_names=FEATURES,
                                    cell_names=CELLS, use_v5=use_v5)
    make = tc.create_assay5_object if use_v5 else tc.create_assay_object
    adt = sp.csc_matrix(COUNTS[:2] * 100)
    obj.assays["ADT"] = make(counts=adt, feature_names=["p1", "g1"],
                             cell_names=CELLS, key="adt_")
    obj.idents = ["x", "y"] * 3
    return obj


@both
def test_fetch_data_gives_the_identities(use_v5, recwarn):
    got = _two_assays(use_v5).fetch_data(["ident", "g1"], cells=["c4", "c1"], layer="counts")
    assert list(got.columns) == ["ident", "g1"] and list(got.index) == ["c4", "c1"]
    assert got["ident"].tolist() == ["y", "x"] and got["g1"].tolist() == [13, 1]
    assert list(got["ident"].cat.categories) == ["x", "y"]
    assert not recwarn.list


@both
@pytest.mark.parametrize("asked, first", [
    (["rna_g1", "g2"], [1, 2]), (["adt_g1", "g1"], [200, 1]), (["adt_p1", "rna_g3"], [100, 3])])
def test_fetch_data_reads_a_keyed_name_from_its_assay(use_v5, asked, first, recwarn):
    got = _two_assays(use_v5).fetch_data(asked, layer="counts")
    assert list(got.columns) == asked and got.iloc[0].tolist() == first
    assert not recwarn.list


@both
def test_fetch_data_looks_in_the_other_assay_and_says_so(use_v5):
    with pytest.warns(UserWarning, match="'p1' in the default .* found in 'ADT' assay") as seen:
        got = _two_assays(use_v5).fetch_data(["p1", "g1"], layer="counts")
    assert list(got.columns) == ["adt_p1", "g1"] and got.iloc[0].tolist() == [100, 1]
    assert len(seen) == 1 and seen[0].filename == __file__


def test_fetch_data_leaves_out_a_gene_two_other_assays_have():
    obj = _two_assays(True)
    obj.assays["HTO"] = tc.create_assay5_object(
        counts=sp.csc_matrix(COUNTS[:1]), feature_names=["p1"], cell_names=CELLS, key="hto_")
    with pytest.warns(UserWarning) as seen:
        got = obj.fetch_data(["p1", "g1"], layer="counts")
    assert list(got.columns) == ["g1"]
    assert "more than one assay (ADT, HTO)" in str(seen[0].message)
    assert "not found" in str(seen[1].message)


@both
def test_fetch_data_leaves_out_a_keyed_name_its_assay_lacks(use_v5):
    with pytest.warns(UserWarning, match=": rna_zz$"):
        got = _two_assays(use_v5).fetch_data(["rna_zz", "g1"], layer="counts")
    assert list(got.columns) == ["g1"]


def test_a_gene_of_another_assay_can_be_a_covariate():
    rng = np.random.default_rng(0)
    obj = tc.create_truecell_object(sp.csc_matrix(rng.poisson(2.0, (5, 60)).astype(float)),
                                    feature_names=[f"g{i}" for i in range(5)],
                                    cell_names=[f"c{i}" for i in range(60)])
    tc.normalize_data(obj)
    protein = rng.random((1, 60))
    obj.assays["ADT"] = tc.create_assay5_object(
        data=sp.csc_matrix(protein), feature_names=["p1"], cell_names=obj.cell_names(), key="adt_")
    obj.idents = ["x", "y"] * 30
    obj.meta_data["same"] = protein[0]
    ask = {"test_use": "LR", "min_pct": 0, "logfc_threshold": 0}
    want = tc.find_markers(obj, "x", "y", latent_vars="same", **ask)["p_val"]
    got = tc.find_markers(obj, "x", "y", latent_vars="adt_p1", **ask)["p_val"]
    np.testing.assert_allclose(got[want.index], want)
    with pytest.warns(UserWarning, match="found in 'ADT' assay"):
        got = tc.find_markers(obj, "x", "y", latent_vars="p1", **ask)["p_val"]
    np.testing.assert_allclose(got[want.index], want)
