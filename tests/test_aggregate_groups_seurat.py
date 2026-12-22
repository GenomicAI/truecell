"""aggregate_expression and average_expression form Seurat's groups (#212).

``tests/data/r_aggregate_groups_reference.json`` is written by
``tests/data/make_aggregate_groups_reference.R``: Seurat 6.0.1's
``AggregateExpression`` and ``AverageExpression`` on 12 cells with an RNA and an
ADT assay. It records which assays come back, the groups each holds in order,
the sums or averages, and every message. Only the active assay was read, one
missing group value raised a ``TypeError``, a value that starts with a number
kept its name, an ``_`` in a value was kept, a column with one value was not
ignored, and the groups were sorted as text whatever the column's levels.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.assay5 import create_assay5_object

REF = json.loads((Path(__file__).parent / "data" / "r_aggregate_groups_reference.json").read_text())
CASES = REF["cases"]

# What each case asks for, in truecell's words.
CALLS = {
    "default": (tc.aggregate_expression, {}),
    "donor": (tc.aggregate_expression, {"group_by": "donor"}),
    "type_donor": (tc.aggregate_expression, {"group_by": ["type", "donor"]}),
    "ident_one": (tc.aggregate_expression, {"group_by": ["ident", "one"]}),
    "num": (tc.aggregate_expression, {"group_by": "num"}),
    "fac": (tc.aggregate_expression, {"group_by": "fac"}),
    "assays_missing": (tc.aggregate_expression, {"assays": ["ADT", "nope"]}),
    "features": (tc.aggregate_expression, {"features": ["g3", "g1", "p2", "nope"]}),
    "only_one": (tc.aggregate_expression, {"group_by": "one"}),
    "odd": (tc.aggregate_expression, {"group_by": "odd"}),
    "average_donor": (tc.average_expression, {"group_by": "donor"}),
}
# What R says that is not Seurat's grouping: FetchData's own count of the cells
# it drops, and AverageExpression's advice to use AggregateExpression.
R_ONLY = ("Removing 1 cells missing data for vars requested",
          "As of Seurat v5, we recommend using AggregateExpression")


def _list(value):
    """jsonlite writes a vector of one as a scalar."""
    if value is None or value == {}:
        return []
    return value if isinstance(value, list) else [value]


def _obj():
    cells = list(REF["cells"])
    obj = tc.create_truecell_object(sp.csc_matrix(np.asarray(REF["rna"], dtype=float)),
                                    feature_names=[f"g{i}" for i in range(1, 9)],
                                    cell_names=cells)
    obj.assays["ADT"] = create_assay5_object(
        counts=sp.csc_matrix(np.asarray(REF["adt"], dtype=float)),
        feature_names=[f"p{i}" for i in range(1, 4)], cell_names=cells, key="adt_")
    tc.normalize_data(obj)
    tc.normalize_data(obj, assay="ADT")
    md = obj.meta_data
    md["donor"] = pd.Series(REF["donor"], index=cells, dtype=object)
    md["type"] = REF["type"]
    md["num"] = np.asarray(REF["num"], dtype=float)
    md["fac"] = pd.Categorical(REF["fac"], categories=REF["fac_levels"])
    md["one"] = "same"
    md["odd"] = REF["odd"]
    obj.idents = pd.Categorical(REF["idents"], categories=REF["ident_levels"])
    return obj


def _run(name):
    fn, kwargs = CALLS[name]
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = fn(_obj(), **kwargs)
    if isinstance(out, pd.DataFrame):
        asked = kwargs.get("assays")
        out = {asked[0] if isinstance(asked, list) else (asked or "RNA"): out}
    return out, [str(w.message) for w in seen]


@pytest.mark.parametrize("name", list(CASES))
def test_the_same_assays_groups_and_values_as_seurat(name):
    out, _ = _run(name)
    ref = CASES[name]["assays"]
    assert list(out) == list(ref)
    for assay, r in ref.items():
        got = out[assay]
        groups = _list(r["groups"])
        if name == "only_one":
            assert groups == [] and list(got.columns) == ["all"]   # R loses the name "all"
        else:
            assert list(got.columns) == groups
        assert list(got.index) == _list(r["features"])
        want = np.asarray(r["values"], dtype=float).reshape(got.shape)
        np.testing.assert_allclose(got.to_numpy(), want, rtol=1e-12)


@pytest.mark.parametrize("name", list(CASES))
def test_the_same_messages_as_seurat(name):
    """Seurat's messages, said once each where R says some once per assay."""
    _, said = _run(name)
    r_said = {m for m in _list(CASES[name]["said"]) if not m.startswith(R_ONLY)}
    assert sorted(set(said)) == sorted(r_said)
    assert len(said) == len(set(said))


def test_the_old_behaviour_is_gone():
    """The issue's three points, on main: one assay, a TypeError, names kept."""
    obj = _obj()
    assert isinstance(tc.aggregate_expression(obj), dict)
    with pytest.warns(UserWarning) as seen:
        got = tc.aggregate_expression(obj, group_by="donor")
    assert list(got["RNA"].columns) == ["g1", "g2", "d-3"]
    assert any("Removing cells with NA" in str(w.message) for w in seen)


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA])
def test_any_kind_of_missing_value_drops_the_cell(missing):
    obj = _obj()
    values = pd.Series(["a", "b", "a", "b"] * 3, index=obj.cell_names(), dtype=object)
    values.iloc[0] = missing
    obj.meta_data["grp"] = values
    with pytest.warns(UserWarning, match="Removing cells with NA"):
        got = tc.aggregate_expression(obj, group_by="grp", assays="RNA")
    rna = np.asarray(REF["rna"], dtype=float)
    keep = np.arange(12) != 0
    np.testing.assert_array_equal(got["a"], rna[:, keep & (np.arange(12) % 2 == 0)].sum(axis=1))


def test_a_missing_number_is_a_missing_value_and_numbers_are_named_as_r_writes_them():
    obj = _obj()
    obj.meta_data["dose"] = [0.5, 1.0, np.nan, 1.0] * 3
    with pytest.warns(UserWarning) as seen:
        got = tc.aggregate_expression(obj, group_by="dose", assays="RNA")
    assert list(got.columns) == ["g0.5", "g1"]                    # not "0.5", "1.0"
    assert any("Removing cells with NA" in str(w.message) for w in seen)


def test_true_and_false_are_named_as_in_r():
    obj = _obj()
    obj.meta_data["flag"] = [True, False] * 6
    got = tc.aggregate_expression(obj, group_by="flag", assays="RNA")
    assert list(got.columns) == ["FALSE", "TRUE"]


def test_a_v5_assay_without_the_layer_averages_to_zeros_as_in_seurat():
    """An assay that was never normalised has no data layer to average. It was
    read from counts instead, and expm1 was applied to counts. Seurat 6.0.1's
    AverageExpression warns and returns zeros for a v5 assay (its
    PseudobulkExpression.StdAssay sums no layer), and skips a v3 assay whose
    layer is empty (PseudobulkExpression.Assay)."""
    obj = _obj()
    obj.assays["RAW"] = create_assay5_object(
        counts=sp.csc_matrix(np.ones((2, 12))), feature_names=["r1", "r2"],
        cell_names=obj.cell_names(), key="raw_")
    with pytest.warns(UserWarning, match="^No layers found matching search pattern provided$"):
        got = tc.average_expression(obj)
    assert list(got) == ["RNA", "ADT", "RAW"]
    assert list(got["RAW"].index) == ["r1", "r2"]
    assert list(got["RAW"].columns) == ["t3", "t1", "t2"]
    assert (got["RAW"].to_numpy() == 0).all()


def test_a_v3_assay_with_the_layer_empty_is_skipped_with_seurats_warning():
    obj = _obj()
    obj.assays["RAW"] = tc.create_assay_object(
        counts=sp.csc_matrix(np.ones((2, 12))), feature_names=["r1", "r2"],
        cell_names=obj.cell_names())
    with pytest.warns(UserWarning, match="^The scale.data layer for the RAW assay is empty. "
                                         "Skipping assay.$"):
        got = tc.aggregate_expression(obj, layer="scale.data")
    assert "RAW" not in got


def test_nothing_left_to_aggregate_is_an_error():
    with pytest.raises(ValueError, match="None of the requested assays"):
        tc.aggregate_expression(_obj(), assays="nope")
    with pytest.warns(UserWarning) as seen, pytest.raises(ValueError, match="No assay had"):
        tc.aggregate_expression(_obj(), features=["nope"])
    assert {str(w.message) for w in seen} >= {
        "None of the features specified were found in the RNA assay.",
        "None of the features specified were found in the ADT assay."}


def test_return_object_holds_every_assay_and_the_kept_cells_groups():
    with pytest.warns(UserWarning) as seen:
        out = tc.aggregate_expression(_obj(), group_by=["type", "donor"], return_object=True)
    assert any("Removing cells with NA" in str(w.message) for w in seen)
    ref = CASES["type_donor"]["assays"]
    assert set(out.assays) == {"RNA", "ADT"}
    assert out.cell_names() == ref["RNA"]["groups"]
    counts = out.assays["ADT"].layers["counts"]
    np.testing.assert_array_equal(np.asarray(counts.toarray() if sp.issparse(counts) else counts),
                                  np.asarray(ref["ADT"]["values"], dtype=float))
    assert list(out.meta_data["type"]) == ["A", "A", "A", "B", "B", "B"]
    # Seurat 6.0.1 splits each name at "_" for its metadata, so the "_" in "d_3"
    # comes back as "-"; the identities keep the groups' order.
    assert list(out.meta_data["donor"]) == ["1", "2", "d-3"] * 2
    assert list(out.idents.categories) == ref["RNA"]["groups"]


# Seurat 6.0.1, LC_COLLATE=C, on 12 cells (5 genes of rpois(5)):
#   obj$fac <- factor(rep(c("x","z","y"), each=4), levels=c("z","y","x"))
#   obj$num <- rep(c(10, 2, 1, 0), 3); obj$d <- rep(c("a_1", "b"), 6)
#   Idents(obj) <- factor(rep(c("t2", "t1"), 6), levels=c("t2", "t1"))
#   p <- AggregateExpression(obj, group.by=<group_by>, return.seurat=TRUE)
#   levels(Idents(p)); p$orig.ident; p[[<group_by column>]]
# The identities keep the groups' order; each group_by column other than the
# identities is the name's field ("g0", "a-1"); the identities get none.
PSEUDOBULK_OBJECT_R = {
    ("fac", "num"): {
        "idents": [f"{f}_{n}" for f in "zyx" for n in (0, 1, 2, 10)],
        "orig.ident": [f"{f}_{n}" for f in "zyx" for n in (0, 1, 2, 10)],
        "fac": [f for f in "zyx" for _ in range(4)],
        "num": ["0", "1", "2", "10"] * 3,
    },
    ("num", "ident", "d"): {
        "idents": ["g0_t1_b", "g1_t2_a-1", "g2_t1_b", "g10_t2_a-1"],
        "orig.ident": ["t1", "t2", "t1", "t2"],
        "num": ["g0", "g1", "g2", "g10"],
        "d": ["b", "a-1", "b", "a-1"],
    },
}


@pytest.mark.parametrize("group_by", list(PSEUDOBULK_OBJECT_R))
@pytest.mark.parametrize("fn", [tc.aggregate_expression, tc.average_expression])
def test_the_pseudobulk_objects_names_and_metadata_are_seurats(group_by, fn):
    cells = [f"c{i:02d}" for i in range(1, 13)]
    obj = tc.create_truecell_object(
        sp.csc_matrix(np.random.default_rng(1).poisson(5, (5, 12)).astype(float)),
        feature_names=[f"g{i}" for i in range(1, 6)], cell_names=cells)
    tc.normalize_data(obj)
    obj.meta_data["fac"] = pd.Categorical(np.repeat(["x", "z", "y"], 4),
                                          categories=["z", "y", "x"])
    obj.meta_data["num"] = [10.0, 2.0, 1.0, 0.0] * 3
    obj.meta_data["d"] = ["a_1", "b"] * 6
    obj.idents = pd.Categorical(["t2", "t1"] * 6, categories=["t2", "t1"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = fn(obj, group_by=list(group_by), return_object=True)
    want = PSEUDOBULK_OBJECT_R[group_by]
    assert out.cell_names() == want["idents"]
    assert list(out.idents.categories) == want["idents"]
    assert [str(i) for i in out.idents] == want["idents"]
    for col in [c for c in group_by if c != "ident"] + ["orig.ident"]:
        assert list(out.meta_data[col]) == want[col], col
    assert "ident" not in out.meta_data.columns


# Split v5 layers. Seurat 6.0.1, on 8 cells, groups a (c1-c4) and b (c5-c8):
#   m <- matrix(c(1,0,3,2,5,1,0,4, 2,2,0,1,3,0,6,1, 0,4,1,1,2,7,3,0,
#                 3,1,2,0,0,2,1,5), 4, byrow=TRUE)   # g1..g4 x c1..c8
#   obj <- NormalizeData(CreateSeuratObject(counts=as(m, "dgCMatrix")))
#   obj$grp <- rep(c("a","b"), each=4); obj$b <- rep(c("x","y"), 4)
#   obj[["RNA"]] <- split(obj[["RNA"]], f=obj$b)    # counts.x, counts.y, data.x, data.y
#   AggregateExpression(obj, group.by="grp")$RNA
#   AverageExpression(obj, group.by="grp", layer="counts")$RNA
#   AggregateExpression(obj, group.by="grp", features=c("g3","g1"))$RNA   # rows g1, g3
# Layers(search=) finds every part and PseudobulkExpression.StdAssay sums them.
# AverageExpression on the split data layers gives 6.113, 5.930, ... (the log1p
# values averaged, as it back-transforms only a layer named "data"); joined it
# gives 2916.67, 2500, ....
SPLIT_COUNTS = [[1, 0, 3, 2, 5, 1, 0, 4], [2, 2, 0, 1, 3, 0, 6, 1],
                [0, 4, 1, 1, 2, 7, 3, 0], [3, 1, 2, 0, 0, 2, 1, 5]]
SPLIT_AGGREGATE_R = [[6, 10], [5, 10], [6, 12], [6, 8]]
SPLIT_AVERAGE_COUNTS_R = [[1.5, 2.5], [1.25, 2.5], [1.5, 3.0], [1.5, 2.0]]


def _split(layers=("counts",)):
    cells = [f"c{i}" for i in range(1, 9)]
    obj = tc.create_truecell_object(sp.csc_matrix(np.asarray(SPLIT_COUNTS, dtype=float)),
                                    feature_names=["g1", "g2", "g3", "g4"], cell_names=cells)
    tc.normalize_data(obj)
    obj.meta_data["grp"] = ["a"] * 4 + ["b"] * 4
    f = ["x", "y"] * 4
    assay = obj.assays["RNA"]
    for layer in layers:
        assay = assay.split_layers(f, layer=layer)
    obj.assays["RNA"] = assay
    return obj


@pytest.mark.parametrize("layers", [("counts",), ("counts", "data")])
def test_split_layers_are_summed_as_seurat_sums_them(layers):
    """Split layers were read as no layer: zeros, with "No layers found"."""
    obj = _split(layers)
    assert "counts" not in obj.assays["RNA"].layers
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = tc.aggregate_expression(obj, group_by="grp")
        avg = tc.average_expression(obj, group_by="grp", layer="counts")
        some = tc.aggregate_expression(obj, group_by="grp", features=["g3", "g1"])
    np.testing.assert_array_equal(got.to_numpy(), SPLIT_AGGREGATE_R)
    assert list(got.columns) == ["a", "b"]
    np.testing.assert_allclose(avg.to_numpy(), SPLIT_AVERAGE_COUNTS_R, rtol=1e-12)
    assert list(some.index) == ["g1", "g3"]
    np.testing.assert_array_equal(some.to_numpy(), [SPLIT_AGGREGATE_R[0], SPLIT_AGGREGATE_R[2]])


def test_averaging_split_data_layers_stops_and_says_to_join_them():
    obj = _split(("counts", "data"))
    with pytest.raises(ValueError, match=r"split into \['data.x', 'data.y'\]; join them first"):
        tc.average_expression(obj, group_by="grp")
    obj.assays["RNA"] = obj.assays["RNA"].join_layers()
    got = tc.average_expression(obj, group_by="grp")
    np.testing.assert_allclose(got.loc["g1"], [2916.66666666667, 2500], rtol=1e-12)


def test_a_search_that_finds_another_layer_stops():
    """Seurat's Layers(search = "data") finds scale.data ("data$") when there is
    no data layer, and would average it in data's place."""
    obj = _split()
    obj.assays["RNA"] = obj.assays["RNA"].join_layers()
    assay = obj.assays["RNA"]
    assay.set_layer_data("scale.data", sp.csc_matrix(np.ones((4, 8))))
    del assay.layers["data"]
    with pytest.raises(ValueError, match=r"finds \['scale.data'\] and would read them"):
        tc.average_expression(obj, group_by="grp")


def test_a_v3_assay_gives_the_features_in_the_order_asked():
    # Seurat 6.0.1, the same counts in a v3 Assay
    # (options(Seurat.object.assay.version = "v3")):
    # AggregateExpression(v3, group.by="grp", features=c("g3","g1"))$RNA -> rows g3, g1.
    cells = [f"c{i}" for i in range(1, 9)]
    obj = tc.create_truecell_object(sp.csc_matrix(np.asarray(SPLIT_COUNTS, dtype=float)),
                                    feature_names=["g1", "g2", "g3", "g4"], cell_names=cells)
    obj.assays["RNA"] = tc.create_assay_object(
        counts=sp.csc_matrix(np.asarray(SPLIT_COUNTS, dtype=float)),
        feature_names=["g1", "g2", "g3", "g4"], cell_names=cells)
    obj.meta_data["grp"] = ["a"] * 4 + ["b"] * 4
    got = tc.aggregate_expression(obj, group_by="grp", features=["g3", "g1"])
    assert list(got.index) == ["g3", "g1"]
    np.testing.assert_array_equal(got.to_numpy(), [[6, 12], [6, 10]])
