"""A number stands for the identity of that name, as in Seurat (#359).

``find_markers(obj, ident_1=1)`` stopped with "'int' object is not iterable".

The expected values were recorded with Seurat 6.0.1 / SeuratObject 5.4.0 on an object
with the same identities as ``_toy`` (20 cells each of "0", "1", "2" and "10", in that
order; ``cond`` alternating "a" and "b"; ``int``, ``dbl`` and ``half`` metadata columns).
In R::

    identical(FindMarkers(o, ident.1 = 1), FindMarkers(o, ident.1 = "1"))     # TRUE
    identical(FindMarkers(o, ident.1 = c(0, 1), ident.2 = 2),
              FindMarkers(o, ident.1 = c("0", "1"), ident.2 = "2"))           # TRUE
    FindMarkers(o, ident.1 = 7)               # Cannot find the following identities
                                              # in the object: 7
    FindMarkers(o, ident.1 = 1, ident.2 = c(2, 7))                            # the same
    lengths(CellsByIdentities(o, idents = c(10, 1)))    # `10` 20, `1` 20
    lengths(CellsByIdentities(o, idents = c(1, 7)))     # `1` 20
    CellsByIdentities(o, idents = 7)          # None of the provided identity class
                                              # levels were found
    table(Idents(RenameIdents(o, `1` = 5)))             # 5 20, 0 20, 2 20, 10 20
    table(Idents(RenameIdents(o, `1` = 2)))             # 2 40, 0 20, 10 20
    RenameIdents(o, list(`1` = "B", `7` = "X"))         # warning: Cannot find identity 7
    RenameIdents(o, `7` = "X")                # Cannot find any of the provided identities
    table(Idents(SetIdent(o, cells = c("c1", "c2"), value = 5)))
                                              # 5 2, 0 18, 1 20, 2 20, 10 20
    levels(`Idents<-`(o, value = "dbl"))      # "0" "1" "2" "10"; "half": "0.5" ... "10.5"

No function took the number as a position. ``FindConservedMarkers`` was run in an
environment where ``requireNamespace("metap")`` is TRUE, with Tippett's formula as
``meta.method``: 1 and "1" give identical tables, and a level that lacks one of the
identities is skipped ("Identity: 10 not present in group b. Skipping b").
"""
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell._utils import ident_name, ident_names

NAMES = ["0", "1", "2", "10"]


def _toy() -> tc.Truecell:
    rng = np.random.default_rng(4)
    names = np.repeat(NAMES, 20)
    counts = rng.poisson(3, size=(30, 80))
    for k, name in enumerate(NAMES[:3]):
        counts[5 * k:5 * k + 5, names == name] += 6
    obj = tc.create_truecell_object(
        sp.csc_matrix(counts.astype(float)), min_cells=0, min_features=0,
        feature_names=[f"g{i}" for i in range(1, 31)],
        cell_names=[f"c{i}" for i in range(1, 81)])
    tc.normalize_data(obj)
    obj.meta_data["int"] = names.astype(int)
    obj.meta_data["dbl"] = names.astype(float)
    obj.meta_data["half"] = names.astype(int) + 0.5
    obj.meta_data["cond"] = ["a", "b"] * 40
    obj.idents = pd.Categorical(names, categories=NAMES)
    return obj


def _sizes(obj) -> dict:
    return dict(Counter(obj.idents))


@pytest.mark.parametrize("value, name", [
    (1, "1"), (1.0, "1"), (np.int64(1), "1"), (np.float32(1), "1"), (-1, "-1"),
    (1.5, "1.5"), (123456, "123456"), ("1", "1"), ("CD4 T", "CD4 T"),
])
def test_a_number_has_the_name_r_gives_it(value, name):
    assert ident_name(value) == name
    assert ident_names(value) == [name]
    assert ident_names([value]) == ident_names(np.array([value])) == [name]


# ---------------------------------------------------------------------------
# Marker functions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ident_1, ident_2, as_text", [
    (1, None, ("1", None)),
    (1.0, None, ("1", None)),
    (np.int64(10), None, ("10", None)),
    ([0, 1], 2, (["0", "1"], "2")),
    (np.array([0, 1]), np.int32(2), (["0", "1"], "2")),
    (["0", 1], [2, 10.0], (["0", "1"], ["2", "10"])),
])
def test_find_markers_takes_numbers(ident_1, ident_2, as_text):
    obj = _toy()
    want = tc.find_markers(obj, *as_text)
    assert len(want)
    pd.testing.assert_frame_equal(tc.find_markers(obj, ident_1, ident_2), want)
    pd.testing.assert_frame_equal(
        tc.find_markers(obj, ident_1, ident_2, max_cells_per_ident=10),
        tc.find_markers(obj, *as_text, max_cells_per_ident=10))


@pytest.mark.parametrize("ident_1, ident_2, named", [
    (7, None, "7"), ([1, 7, 8], None, "7, 8"), (1, 7, "7"), (1, [2, 7], "7"),
    ("typo", None, "typo"),
    (["1", "typo"], None, "typo"),
])
def test_find_markers_names_an_identity_that_does_not_exist(ident_1, ident_2, named):
    """``["1", "typo"]`` used to test "1" alone without a word."""
    with pytest.raises(ValueError, match=f"identities in the object: {named}$"):
        tc.find_markers(_toy(), ident_1, ident_2)


@pytest.mark.parametrize("nothing", [None, []])
def test_find_markers_needs_an_ident_1(nothing):
    with pytest.raises(ValueError, match="At least 1 ident must be specified"):
        tc.find_markers(_toy(), nothing)


def test_find_conserved_markers_takes_numbers():
    obj = _toy()
    pd.testing.assert_frame_equal(
        tc.find_conserved_markers(obj, [0, 1], "cond", ident_2=2),
        tc.find_conserved_markers(obj, ["0", "1"], "cond", ident_2="2"))
    with pytest.raises(ValueError, match="identities in the object: 7$"):
        tc.find_conserved_markers(obj, 1, "cond", ident_2=[2, 7])


@pytest.mark.parametrize("ident_1, ident_2", [(10, None), ([1, 10], None), (1, [2, 10])])
def test_a_level_without_one_of_the_identities_is_skipped(ident_1, ident_2):
    """``[1, 10]`` used to test level b with "1" alone."""
    obj = _toy()
    in_b = (np.asarray(obj.idents) == "10") & (obj.meta_data["cond"] == "b").to_numpy()
    obj.idents = list(np.where(in_b, "2", np.asarray(obj.idents)))
    with pytest.warns(RuntimeWarning, match="Skipping cond='b': it has no cells with ident 10"):
        got = tc.find_conserved_markers(obj, ident_1, "cond", ident_2=ident_2)
    assert list(got) == ["a_p_val", "a_avg_log2FC", "a_pct.1", "a_pct.2", "a_p_val_adj"]


def test_find_all_markers_has_no_cluster_for_cells_without_an_identity():
    """R: ``sort(unique(Idents(o)))`` leaves NA out. It was a cluster called "nan"."""
    obj = _toy()
    obj.idents = [None if i == "10" else i for i in obj.idents]
    assert set(tc.find_all_markers(obj)["cluster"].astype(str)) == {"0", "1", "2"}


# ---------------------------------------------------------------------------
# Selecting and changing identities
# ---------------------------------------------------------------------------

def test_which_cells_and_subset_take_numbers():
    obj = _toy()
    assert obj.which_cells(1) == obj.which_cells("1") == [f"c{i}" for i in range(21, 41)]
    assert obj.which_cells(np.array([0, 10])) == obj.which_cells(["0", "10"])
    assert _sizes(obj.subset(idents=[0, 10])) == {"0": 20, "10": 20}
    for call in (obj.which_cells, lambda i: obj.subset(idents=i)):
        with pytest.raises(KeyError, match="identities in the object: 7, 8"):
            call([1, 7, 8])


def test_cells_by_identities_takes_numbers():
    obj = _toy()
    got = tc.cells_by_identities(obj, idents=[10, 1])
    assert {k: len(v) for k, v in got.items()} == {"10": 20, "1": 20}
    assert list(got) == ["10", "1"]
    assert list(tc.cells_by_identities(obj, idents=[1, 7, "1"])) == ["1"]
    # One identity, alone; the text was read letter by letter.
    assert list(tc.cells_by_identities(obj, idents=10)) == ["10"]
    assert list(tc.cells_by_identities(obj, idents="10")) == ["10"]
    with pytest.raises(ValueError, match="None of the provided identity class levels"):
        tc.cells_by_identities(obj, idents=7)


@pytest.mark.parametrize("mapping, sizes", [
    ({1: 5}, {"5": 20, "0": 20, "2": 20, "10": 20}),
    ({1: 2}, {"2": 40, "0": 20, "10": 20}),
    ({0.0: 1, np.int64(1): "B"}, {"1": 20, "B": 20, "2": 20, "10": 20}),
])
def test_rename_idents_takes_numbers(mapping, sizes):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _sizes(_toy().rename_idents(mapping)) == sizes


def test_rename_idents_with_identities_that_do_not_exist():
    with pytest.warns(UserWarning, match="Cannot find identity 7"):
        got = _toy().rename_idents({1: "B", 7: "X"})
    assert _sizes(got) == {"B": 20, "0": 20, "2": 20, "10": 20}
    with pytest.raises(KeyError, match="Cannot find any of the provided identities: 7, 8"):
        _toy().rename_idents({7: "X", 8: "Y"})
    with pytest.raises(ValueError, match="Can only rename identity classes to one value"):
        _toy().rename_idents({1: ["X", "Y"]})


def test_set_ident_takes_numbers():
    obj = _toy()
    obj.set_ident(["c1", "c2"], 5)
    assert _sizes(obj) == {"5": 2, "0": 18, "1": 20, "2": 20, "10": 20}
    obj = _toy()
    obj.set_ident(["c1"], 1)
    assert _sizes(obj) == {"1": 21, "0": 19, "2": 20, "10": 20}
    obj.idents = {"c2": 1.0}
    assert _sizes(obj) == {"1": 22, "0": 18, "2": 20, "10": 20}


# ---------------------------------------------------------------------------
# Identities from a column of numbers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("column, levels", [
    ("int", NAMES), ("dbl", NAMES), ("half", ["0.5", "1.5", "2.5", "10.5"]),
])
@pytest.mark.parametrize("categorical", [False, True])
def test_a_column_of_numbers_matches_numbers_and_text(column, levels, categorical):
    obj = _toy()
    values = obj.meta_data[column]
    obj.idents = pd.Categorical(values) if categorical else values
    assert list(obj.idents.categories) == levels
    second = values.iloc[20]
    assert obj.which_cells(second) == obj.which_cells(levels[1]) == [f"c{i}" for i in range(21, 41)]
    pd.testing.assert_frame_equal(tc.find_markers(obj, second), tc.find_markers(_toy(), "1"))
    assert set(tc.find_all_markers(obj)["cluster"].astype(str)) <= set(levels)
    assert list(obj.reorder_ident("dbl", reverse=True).idents.categories) == levels[::-1]
    assert not pd.isna(np.asarray(obj.idents, dtype=object)).any()


def test_a_missing_number_stays_missing():
    obj = _toy()
    obj.idents = obj.meta_data["dbl"].where(obj.meta_data["dbl"] != 10)
    assert list(obj.idents.categories) == ["0", "1", "2"]
    assert pd.isna(obj.idents).sum() == 20
    obj.rename_idents({0: "A"})
    assert list(obj.idents.categories) == ["1", "2", "A"]


@pytest.mark.parametrize("column", ["int", "dbl"])
def test_regroup_idents_by_a_column_of_numbers(column):
    obj = _toy()
    obj.rename_idents({0: "A", 1: "B", 2: "C", 10: "D"})
    assert _sizes(tc.regroup_idents(obj, column)) == {"10": 20, "2": 20, "1": 20, "0": 20}


# ---------------------------------------------------------------------------
# Label transfer
# ---------------------------------------------------------------------------

def test_transferred_numbers_are_named_as_r_names_them():
    """R's predicted.id is ``as.character(prediction.ids)``; 1.0 came back as "1.0"."""
    from truecell.transfer import _transfer_labels

    ref = _toy()
    cells = np.array([0, 20, 40, 60])
    want = None
    for refdata in ("int", "dbl", list(ref.meta_data["dbl"])):
        got = _transfer_labels(ref, refdata, cells, np.eye(4), list("wxyz"))
        assert list(got["predicted.id"]) == NAMES
        want = got if want is None else want
        pd.testing.assert_frame_equal(got, want)


def test_projected_numbers_are_named_as_r_names_them():
    from truecell.sketch import _vote

    ref = _toy()
    nearest = np.array([[0], [20], [40], [60]])
    out = _vote(ref, [("int", "int"), ("dbl", "dbl")], np.ones((4, 1)), nearest)
    assert list(out["int"]) == list(out["dbl"]) == NAMES


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def test_mixscape_heatmap_takes_numbers():
    pytest.importorskip("matplotlib")
    from truecell.plotting import mixscape_heatmap

    obj = _toy()
    tc.scale_data(obj, features=list(obj.assays["RNA"].features()))
    rows = []
    for one, two in ((0, 1), ("0", "1"), ([0], None), ("0", None)):
        fig = mixscape_heatmap(obj, one, two, mixscape_class="dbl", max_genes=5,
                               order_by_prob=False)
        rows.append([t.get_text() for t in fig.axes[1].get_yticklabels()])
    assert rows[0] and rows[0] == rows[1]
    assert rows[2] and rows[2] == rows[3]
