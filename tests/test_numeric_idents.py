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

    # with Idents(o) <- "int", whose levels are 0 1 2 10:
    levels(SetIdent(o, cells = "c1", value = 1))        # 1 0 2 10; value = 5: 5 0 1 2 10
    levels(SetIdent(o, cells = paste0("c", 61:80), value = 0))              # 0 1 2
    Idents(o, cells = c("c1", "c2", "c3")) <- c(5, 10, 5)                   # 5 10 0 1 2
    # with o$b <- Idents(o) == "0", in Idents, RegroupIdents, VlnPlot(group.by = ),
    # names(split(o[["RNA"]], f = o$b)) and FindConservedMarkers' columns:
    "TRUE" "FALSE"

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
    (0, "0"), (-0.0, "0"), (True, "TRUE"), (np.bool_(False), "FALSE"),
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


@pytest.mark.parametrize("change, levels", [
    (lambda o: o.set_ident(["c1"], 1), ["1", "0", "2", "10"]),
    (lambda o: o.set_ident(["c1"], 5), ["5", "0", "1", "2", "10"]),
    (lambda o: o.set_ident([f"c{i}" for i in range(61, 81)], 0), ["0", "1", "2"]),
    (lambda o: setattr(o, "idents", {"c1": 5, "c2": 10, "c3": 5}), ["5", "10", "0", "1", "2"]),
])
def test_an_identity_given_to_some_cells_comes_first_and_the_rest_keep_their_order(change, levels):
    """The levels were sorted as text, which put "10" before "2"."""
    obj = _toy()
    obj.idents = obj.meta_data["int"]
    change(obj)
    assert list(obj.idents.categories) == levels
    assert not pd.isna(obj.idents).any()


def test_identities_for_cells_the_object_lacks_are_announced():
    """Seurat warns too ("Cannot find cells provided"). They were left out without a word."""
    obj = _toy()
    obj.idents = obj.meta_data["int"]
    with pytest.warns(UserWarning, match="1 of the 2 cells given are not in the object.*nope"):
        obj.idents = {"c1": 5, "nope": 7}
    assert list(obj.idents.categories) == ["5", *NAMES]
    with pytest.warns(UserWarning, match="1 of the 1 cells given"):
        obj.idents = {"no such cell": 9}
    assert list(obj.idents.categories) == ["5", *NAMES]


def test_set_ident_stops_on_a_cell_the_object_lacks():
    with pytest.raises(ValueError, match="nope"):
        _toy().set_ident(["c1", "nope"], 1)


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
    assert list(obj.idents.categories) == ["A", "1", "2"]


@pytest.mark.parametrize("column", ["int", "dbl"])
def test_regroup_idents_by_a_column_of_numbers(column):
    obj = _toy()
    obj.rename_idents({0: "A", 1: "B", 2: "C", 10: "D"})
    assert _sizes(tc.regroup_idents(obj, column)) == {"10": 20, "2": 20, "1": 20, "0": 20}


def test_regroup_idents_by_numbers_stored_as_objects():
    """They were "0.0" ... "10.0"; numbers tie in number order, 2 before 10."""
    obj = _toy()
    obj.meta_data["object"] = [None, *obj.meta_data["dbl"].iloc[1:]]
    obj.meta_data["object"] = obj.meta_data["object"].astype(object)
    obj.idents = np.where(np.isin(np.asarray(obj.idents), ["2", "10"]), "tie", np.asarray(obj.idents))
    assert _sizes(tc.regroup_idents(obj, "object")) == {"0": 20, "1": 20, "2": 40}


def test_reorder_ident_and_merge_leave_a_missing_identity_missing():
    """``reorder_ident`` made it a level called "nan"."""
    obj = _toy()
    obj.idents = obj.meta_data["dbl"].where(obj.meta_data["dbl"] != 10)
    assert list(obj.reorder_ident("int").idents.categories) == ["0", "1", "2"]
    merged = obj.merge(_toy(), add_cell_ids=["x", "y"])
    assert list(merged.idents.categories) == NAMES
    assert pd.isna(merged.idents).sum() == 20


# ---------------------------------------------------------------------------
# Booleans
# ---------------------------------------------------------------------------

def _with_booleans():
    obj = _toy()
    obj.meta_data["b"] = np.asarray(obj.idents) == "0"
    return obj


def test_booleans_have_rs_names():
    obj = _with_booleans()
    assert _sizes(tc.regroup_idents(obj, "b")) == {"TRUE": 20, "FALSE": 60}
    obj = _with_booleans()
    obj.idents = obj.meta_data["b"]
    assert obj.which_cells(True) == obj.which_cells("TRUE") == [f"c{i}" for i in range(1, 21)]
    assert list(tc.split_object(obj, "b")) == list(tc.split_object(obj)) == ["TRUE", "FALSE"]
    split = obj.assays["RNA"].split_layers(obj.meta_data["b"], layer="counts")
    assert [n for n in split.layers if n.startswith("counts")] == ["counts.TRUE", "counts.FALSE"]


@pytest.mark.parametrize("values, prefixes", [
    (lambda c: c == "a", {"FALSE", "TRUE"}), (lambda c: np.where(c == "a", 1.0, 2.0), {"1", "2"}),
])
def test_conserved_markers_name_the_levels_as_r(values, prefixes):
    obj = _toy()
    obj.meta_data["level"] = values(obj.meta_data["cond"])
    got = tc.find_conserved_markers(obj, 1, "level")
    assert {c.split("_")[0] for c in got if c.endswith("_p_val")} == prefixes | {"minimump"}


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

@pytest.mark.parametrize("column, names", [("dbl", NAMES), ("b", ["FALSE", "TRUE"])])
def test_plots_name_groups_as_r(column, names):
    from truecell.plotting import _get_groups, _group_levels, _split_levels

    obj = _with_booleans()
    groups = _get_groups(obj, column)
    assert _group_levels(obj, column, groups) == names
    kept, labels, levels = _split_levels(obj, column)
    assert levels == names and list(labels) == list(groups) and len(kept) == len(groups)
    obj.idents = obj.meta_data[column]
    assert list(_get_groups(obj, None)) == list(groups)


def test_mixscape_and_spatial_labels_may_be_numbers():
    from truecell.spatial import local_neighborhood, nearest_neighbor_distance

    obj = _toy()
    genes = list(obj.assays["RNA"].features())
    tc.scale_data(obj, features=genes)
    tc.run_pca(obj, features=genes, n_pcs=5)
    tc.calc_perturb_sig(obj, labels="dbl", nt_class=0, num_neighbors=5, ndims=5)
    tc.run_mixscape(obj, labels="dbl", nt_class=0, min_de_genes=1)
    assert set(obj.meta_data["mixscape_class.global"]) >= {"0"}      # nt.class.name, as in Seurat
    assert (np.asarray(obj.meta_data["mixscape_class"])[:20] == "0").all()

    rng = np.random.default_rng(0)
    obj.images["fov"] = tc.create_fov(pd.DataFrame(
        {"x": rng.random(80), "y": rng.random(80), "cell": obj.cell_names()}), type_="centroids")
    near = nearest_neighbor_distance(obj, "dbl", 1, target=np.int64(2))
    assert len(near) == 20 and set(near["reference"]) == {"1"} and set(near["target"]) == {"2"}
    around = local_neighborhood(obj, "dbl", reference=10)
    assert len(around) == 20 and {f"n_{n}" for n in NAMES} <= set(around)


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
