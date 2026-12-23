import copy
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from truecell import (
    DimReduc,
    create_assay5_object,
    create_assay_object,
    create_truecell_object,
    find_markers,
    normalize_data,
    split_object,
)


def test_create(small_seurat):
    assert len(small_seurat) == 20


def test_cell_names(small_seurat, cell_names):
    assert small_seurat.cell_names() == cell_names


def test_feature_names(small_seurat, feature_names):
    assert small_seurat.feature_names() == feature_names


def test_active_assay(small_seurat):
    assert small_seurat.active_assay == "RNA"


def test_meta_data_has_ncount(small_seurat):
    assert "nCount_RNA" in small_seurat.meta_data.columns


def test_add_meta_data(small_seurat):
    series = pd.Series(range(20), index=small_seurat.cell_names())
    small_seurat.add_meta_data(series, col_name="batch")
    assert "batch" in small_seurat.meta_data.columns


def test_idents_set_and_get(small_seurat, cell_names):
    small_seurat.idents = ["A"] * 10 + ["B"] * 10
    assert "A" in list(small_seurat.idents)
    assert "B" in list(small_seurat.idents)


def test_stash_ident(small_seurat):
    small_seurat.stash_ident("old_ident")
    assert "old_ident" in small_seurat.meta_data.columns


def test_rename_idents(small_seurat):
    small_seurat.idents = ["A"] * 20
    small_seurat.rename_idents({"A": "B"})
    assert all(x == "B" for x in small_seurat.idents)


def test_which_cells(small_seurat, cell_names):
    small_seurat.idents = ["A"] * 10 + ["B"] * 10
    a_cells = small_seurat.which_cells(ident="A")
    assert len(a_cells) == 10
    assert all(c in cell_names[:10] for c in a_cells)


def test_fetch_data(small_seurat, feature_names, cell_names):
    df = small_seurat.fetch_data([feature_names[0]], cells=cell_names[:5])
    assert feature_names[0] in df.columns
    assert len(df) == 5


def test_fetch_meta(small_seurat, cell_names):
    df = small_seurat.fetch_data(["nCount_RNA"], cells=cell_names[:3])
    assert "nCount_RNA" in df.columns


def test_subset_cells(small_seurat, cell_names):
    sub = small_seurat.subset(cells=cell_names[:5])
    assert len(sub) == 5


def test_subset_idents(small_seurat):
    small_seurat.idents = ["A"] * 10 + ["B"] * 10
    sub = small_seurat.subset(idents="A")
    assert len(sub) == 10


def test_rename_cells(small_seurat, cell_names):
    new_names = [f"new_{i}" for i in range(20)]
    renamed = small_seurat.rename_cells(new_names)
    assert renamed.cell_names() == new_names
    assert small_seurat.cell_names() == cell_names  # immutable


def test_merge(small_seurat, feature_names):
    other = create_truecell_object(
        counts=sp.csc_matrix(np.ones((50, 10))),
        assay="RNA",
        feature_names=feature_names,
        cell_names=[f"other_{i}" for i in range(10)],
        project="OtherProject",
    )
    merged = small_seurat.merge(other, add_cell_ids=["orig", "other"])
    assert len(merged) == 30


def test_add_reduction(small_seurat, cell_names):
    rng = np.random.default_rng(3)
    emb = rng.standard_normal((20, 5))
    pca = DimReduc(cell_embeddings=emb, cell_names=cell_names, key="PC_", assay_used="RNA")
    small_seurat.reductions["pca"] = pca
    assert "pca" in small_seurat.reduction_names()


def test_embeddings(small_seurat, cell_names):
    rng = np.random.default_rng(3)
    emb = rng.standard_normal((20, 5))
    pca = DimReduc(cell_embeddings=emb, cell_names=cell_names, key="PC_", assay_used="RNA")
    small_seurat.reductions["pca"] = pca
    result = small_seurat.embeddings("pca")
    assert result.shape == (20, 5)


def test_default_assay_setter(small_seurat):
    with pytest.raises(KeyError):
        small_seurat.default_assay = "ATAC"


def test_repr(small_seurat):
    r = repr(small_seurat)
    assert "Truecell" in r
    assert "TestProject" in r


def test_getattr_metadata(small_seurat):
    small_seurat.add_meta_data(
        pd.Series([1] * 20, index=small_seurat.cell_names()), col_name="batch"
    )
    col = small_seurat.batch
    assert len(col) == 20


# ----------------------------------------------------------------------
# FetchData / metadata — R fidelity
#
# Found by the object-internals tutorial (T-obj). `test_fetch_data` above
# passed throughout: it asserts the column name and the row count, which a
# column of identical sparse-matrix objects satisfies perfectly.
# ----------------------------------------------------------------------


def _prepared(small_seurat):
    """The fixture with a `data` layer and a two-component reduction."""
    from truecell import normalize_data
    normalize_data(small_seurat)
    emb = np.arange(40, dtype=float).reshape(20, 2)
    small_seurat.reductions["pca"] = DimReduc(
        cell_embeddings=emb,
        key="PC_",
        assay_used="RNA",
        cell_names=small_seurat.cell_names(),
    )
    return small_seurat


def test_fetch_data_returns_numbers_for_a_feature(small_seurat, feature_names):
    obj = _prepared(small_seurat)
    column = obj.fetch_data([feature_names[0]])[feature_names[0]]

    # `np.asarray(sparse)` yields a 0-d object array wrapping the matrix, so
    # the old `.flatten()` broadcast one csc_matrix down all 20 rows.
    assert column.dtype != object
    assert len(column) == 20
    expected = obj.get_assay().layer_data(
        layer="data", features=[feature_names[0]], cells=obj.cell_names())
    assert np.allclose(column.to_numpy(), expected.toarray().ravel())


def test_fetch_data_reads_the_data_layer_not_counts(small_seurat, feature_names):
    # R's FetchData defaults to `data`; deferring to the layered assay's own
    # default picked `counts`, so a fetched gene came back as raw integers.
    obj = _prepared(small_seurat)
    column = obj.fetch_data([feature_names[0]])[feature_names[0]].to_numpy()
    counts = obj.get_assay().layer_data(
        layer="counts", features=[feature_names[0]], cells=obj.cell_names())
    assert not np.allclose(column, counts.toarray().ravel())


def test_fetch_data_falls_back_to_counts_with_a_warning(small_seurat, feature_names):
    # Seurat: "data layer is not found and counts layer is used".
    with pytest.warns(UserWarning, match="counts layer is used"):
        small_seurat.fetch_data([feature_names[0]])


def test_fetch_data_addresses_an_embedding_by_its_key(small_seurat):
    # `FetchData(obj, "PC_1")` is how every vignette asks for a component;
    # truecell accepted only the reduction name and raised KeyError on this.
    obj = _prepared(small_seurat)
    got = obj.fetch_data(["PC_1"])["PC_1"].to_numpy()
    assert np.array_equal(got, obj.reductions["pca"].cell_embeddings[:, 0])


def test_fetch_data_names_reduction_columns_by_key(small_seurat):
    # Not `pca_1`: R names embedding columns from the reduction's Key(), which
    # is the same name the branch above resolves.
    obj = _prepared(small_seurat)
    assert list(obj.fetch_data(["pca"]).columns) == ["PC_1", "PC_2"]


def test_object_has_orig_ident(small_seurat):
    # The first column of every Seurat object's metadata, and the default
    # identity class; scripts group and split on it.
    assert small_seurat.meta_data.columns[0] == "orig.ident"
    # The fixture's cells are cell_0 .. cell_19, and Seurat 6.0.1 takes the
    # text before the first "_" (names.field = 1): "cell", not the project.
    assert set(small_seurat.meta_data["orig.ident"]) == {"cell"}


def test_add_meta_data_accepts_a_plain_vector(small_seurat):
    # R's AddMetaData documents "a vector, list, or data.frame"; truecell raised
    # TypeError on the vector, which is the form the vignettes use.
    small_seurat.add_meta_data(np.arange(20), "depth")
    assert small_seurat.meta_data["depth"].tolist() == list(range(20))


def test_add_meta_data_rejects_a_wrong_length_vector(small_seurat):
    with pytest.raises(ValueError, match="entries but the object"):
        small_seurat.add_meta_data(np.arange(5), "depth")


def test_underscores_in_supplied_feature_names_become_dashes():
    """Seurat rewrites feature names containing '_' and warns; so do we.

    `CreateAssayObject` emits "Feature names cannot have underscores ('_'),
    replacing with dashes ('-')" and rewrites the names. Without this the same
    gene carries two names across the two tools -- R's `Y-RNA` against a
    `Y_RNA` here -- so a script selecting that feature by name silently misses
    it. Real data hits this: 21 features in the 10x PBMC 3k reference and every
    Xenium control probe (`NegControlProbe_1`) contain underscores.
    """
    counts = sp.csc_matrix(np.arange(1, 10, dtype=float).reshape(3, 3))
    names = ["Y_RNA", "Metazoa_SRP", "ACTB"]

    with pytest.warns(UserWarning, match="underscores"):
        obj = create_truecell_object(
            counts=counts, feature_names=names, cell_names=["c1", "c2", "c3"]
        )

    assert obj.assays["RNA"].features() == ["Y-RNA", "Metazoa-SRP", "ACTB"]
    # The renamed feature is reachable under the name Seurat would use.
    assert "Y-RNA" in obj.assays["RNA"].features()


@pytest.mark.parametrize("use_v5", [True, False], ids=["Assay5", "Assay"])
def test_pipes_in_supplied_feature_names_become_dashes_too(use_v5):
    """`CheckFeaturesNames` rewrites `|` as well as `_`, underscores first.

    R: both `CreateAssayObject` and `CreateAssay5Object` call it, and on these
    names it warns "Feature names cannot have underscores ('_'), ..." then
    "Feature names cannot have pipe characters ('|'), ...". Parametrized over the
    two factories because each has its own call site.
    """
    counts = sp.csc_matrix(np.arange(1, 10, dtype=float).reshape(3, 3))
    with pytest.warns(UserWarning) as caught:
        obj = create_truecell_object(
            counts=counts, feature_names=["ENSG1|GAPDH", "HLA_A|B", "ACTB"],
            cell_names=["c1", "c2", "c3"], use_v5=use_v5,
        )

    assert obj.assays["RNA"].features() == ["ENSG1-GAPDH", "HLA-A-B", "ACTB"]
    messages = [str(w.message) for w in caught
                if str(w.message).startswith("Feature names cannot have")]
    assert messages == [
        "Feature names cannot have underscores ('_'), replacing with dashes ('-')",
        "Feature names cannot have pipe characters ('|'), replacing with dashes ('-')",
    ]


def test_generated_feature_names_are_left_alone():
    """The `feature_{i}` fallback is internal and has no Seurat counterpart.

    Sanitizing it too would rename every unnamed assay's features to
    `feature-0`, a change Seurat never makes because R always carries rownames.
    """
    counts = sp.csc_matrix(np.arange(1, 10, dtype=float).reshape(3, 3))
    obj = create_truecell_object(counts=counts, cell_names=["c1", "c2", "c3"])
    assert obj.assays["RNA"].features() == ["feature_0", "feature_1", "feature_2"]


# ----------------------------------------------------------------------
# Values given with names go to the cells they name; the rest go by position.
# ----------------------------------------------------------------------


def _labelled(obj):
    """20 cells, A then B, in a shuffled table as one read from a file is."""
    labels = pd.Series(["A"] * 10 + ["B"] * 10, index=obj.cell_names())
    return labels, labels.sample(frac=1, random_state=0)


def test_idents_from_a_series_go_to_the_cells_it_names(small_seurat):
    """Seurat's `Idents<-` reads names(value): sum(Idents(o) == labels) is every cell."""
    labels, shuffled = _labelled(small_seurat)
    for value in (shuffled, pd.Series(pd.Categorical(shuffled, categories=["B", "A"]),
                                      index=shuffled.index)):
        small_seurat.idents = value
        assert list(small_seurat.idents) == list(labels)
    assert list(small_seurat.idents.categories) == ["B", "A"]
    small_seurat.idents = labels.reset_index(drop=True)           # no names: by position
    assert list(small_seurat.idents) == list(labels)


def test_a_series_naming_some_cells_changes_those(small_seurat, cell_names):
    """Seurat 6.0.1: `Idents(o) <- factor(c(c5="z", c2="y"), levels=c("y", "z"))` puts the
    new levels first and leaves the other cells."""
    small_seurat.idents = ["A", "B"] * 10
    some = pd.Series(pd.Categorical(["z", "y"], categories=["y", "z"]),
                     index=[cell_names[4], cell_names[1]])
    small_seurat.idents = some
    assert list(small_seurat.idents[:6]) == ["A", "y", "A", "B", "z", "B"]
    assert list(small_seurat.idents.categories) == ["y", "z", "A", "B"]


def test_names_the_object_lacks_and_wrong_lengths_are_refused(small_seurat, cell_names):
    """With one unknown name Seurat gives the other cells the wrong values."""
    before = list(small_seurat.idents)
    for index, message in (([cell_names[0], "zz"], "Cannot find 1 of the 2 cell names given, e.g. zz"),
                           ([cell_names[0]] * 2, "given more than once")):
        with pytest.raises(ValueError, match=message):
            small_seurat.idents = pd.Series(["U", "V"], index=index)
    for value in (["A"] * 15, np.array(["A"] * 21), pd.Series(["A"] * 15), []):
        with pytest.raises(ValueError, match=f"{len(value)} given for 20 cells"):
            small_seurat.idents = value
    assert list(small_seurat.idents) == before


@pytest.mark.parametrize("names", [list(range(20)), list(range(5, 25)), [str(i) for i in range(20)]])
def test_cells_named_with_numbers(names):
    obj = create_truecell_object(sp.csc_matrix(np.ones((3, 20))), feature_names=list("xyz"),
                                 cell_names=names)
    labels, shuffled = _labelled(obj)
    for value in (shuffled, shuffled.set_axis([int(i) for i in shuffled.index]),
                  labels.reset_index(drop=True)):
        obj.idents = ["C"] * 20
        obj.idents = value
        assert list(obj.idents) == list(labels)


@pytest.mark.parametrize("in_place", [False, True])
def test_identities_stay_with_their_cells_when_the_metadata_is_sorted(small_seurat, in_place):
    normalize_data(small_seurat)
    small_seurat.idents = ["A"] * 10 + ["B"] * 10
    small_seurat.meta_data["truth"] = list(small_seurat.idents)
    small_seurat.meta_data["n"] = np.arange(20)[::-1]
    a, markers = small_seurat.which_cells("A"), find_markers(small_seurat, "A", "B")
    truth = small_seurat.meta_data["truth"].copy()
    if in_place:                    # the only way the object's cells change order
        small_seurat.meta_data.sort_values("n", inplace=True)
        with pytest.warns(UserWarning, match="meta_data was sorted in place"):
            assert list(small_seurat.idents) == ["B"] * 10 + ["A"] * 10
        a = a[::-1]
    else:
        small_seurat.meta_data = small_seurat.meta_data.sort_values("n")
    assert list(small_seurat.idents) == list(small_seurat.meta_data["truth"])
    assert small_seurat.which_cells("A") == a
    pd.testing.assert_frame_equal(find_markers(small_seurat, "A", "B"), markers)
    assert split_object(small_seurat)["A"].cell_names() == a
    labels = small_seurat.idents
    if in_place:
        labels = pd.Series(labels, index=small_seurat.cell_names())
    split = small_seurat.get_assay().split_layers(labels)
    assert set(truth[split.cells("counts.A")]) == {"A"}


def test_a_sort_in_place_can_be_undone(small_seurat):
    """A table in the matrices' order was put back into the sorted one."""
    cells = small_seurat.cell_names()
    small_seurat.meta_data.index.name = "barcode"
    small_seurat.idents = ["A"] * 10 + ["B"] * 10
    for undo in ("assign", "in place"):
        small_seurat.meta_data.sort_index(key=lambda i: -i.map(cells.index), inplace=True)
        with pytest.warns(UserWarning, match="To put them back"):
            assert small_seurat.idents[0] == "B"
        if undo == "assign":
            meta = small_seurat.meta_data
            small_seurat.meta_data = meta.sample(frac=1, random_state=1)
            assert small_seurat.cell_names() == list(meta.index)           # any other order
            small_seurat.meta_data = meta.loc[small_seurat.get_assay().cells()]
        else:
            small_seurat.meta_data.sort_index(key=lambda i: i.map(cells.index), inplace=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert list(small_seurat.idents) == ["A"] * 10 + ["B"] * 10
        assert small_seurat.cell_names() == cells
        assert small_seurat.meta_data.index.name == "barcode"


@pytest.mark.parametrize("own", [slice(None, None, -1), slice(0, 12)])
def test_a_sort_is_undone_by_the_assay_that_holds_every_cell(small_seurat, own):
    """An `ADT` assay in another order, or over some of the cells, is not the one to follow."""
    cells, counts = small_seurat.cell_names(), small_seurat.get_assay().layer_data("counts")
    small_seurat.assays["ADT"] = create_assay5_object(
        counts[:, own], feature_names=small_seurat.feature_names(), cell_names=cells[own])
    small_seurat.active_assay = "ADT"
    small_seurat.idents = ["A"] * 10 + ["B"] * 10
    small_seurat.meta_data.sort_index(key=lambda i: -i.map(cells.index), inplace=True)
    with pytest.warns(UserWarning, match=r"obj.assays\['RNA'\].cells\(\)"):
        assert list(small_seurat.idents) == ["B"] * 10 + ["A"] * 10
    small_seurat.meta_data = small_seurat.meta_data.loc[small_seurat.assays["RNA"].cells()]
    assert small_seurat.cell_names() == cells
    assert list(small_seurat.idents) == ["A"] * 10 + ["B"] * 10


def test_one_name_can_be_given_as_a_string(small_seurat):
    cell, gene = small_seurat.cell_names()[3], small_seurat.feature_names()[2]
    assert small_seurat.subset(cells=cell).cell_names() == [cell]
    assert small_seurat.which_cells(cells=cell) == [cell]
    assert small_seurat.which_cells(cells=[cell, "no such cell"]) == [cell]
    assert small_seurat.get_assay().subset(cells=cell, features=gene).cells() == [cell]
    v3 = create_assay_object(small_seurat.get_assay().layer_data("counts"),
                             feature_names=small_seurat.feature_names(),
                             cell_names=small_seurat.cell_names())
    assert v3.subset(cells=cell, features=gene).features() == [gene]


def test_metadata_over_other_cells_is_refused(small_seurat):
    meta = small_seurat.meta_data
    meta["s"] = ["p", "q"] * 10
    other = pd.DataFrame({"s": ["p", "q"], "age": [1, 2]})
    for value in (meta.iloc[:15], meta.merge(other, on="s"), meta.iloc[[0, *range(19)]]):
        with pytest.raises(ValueError, match="must keep the object's 20 cells as its index"):
            small_seurat.meta_data = value
    with pytest.raises(TypeError, match="must be a DataFrame, not dict"):
        small_seurat.meta_data = {}
    assert small_seurat.meta_data is meta
    small_seurat.meta_data = meta.join(other.set_index("s"), on="s")
    assert list(small_seurat.meta_data["age"][:2]) == [1, 2]


@pytest.mark.parametrize("again", [copy.copy, copy.deepcopy, lambda o: pickle.loads(pickle.dumps(o))])
def test_a_copy_and_an_older_pickle_keep_the_identities(small_seurat, again):
    small_seurat.idents = ["A"] * 10 + ["B"] * 10
    new = again(small_seurat)
    # What an object pickled before `meta_data` was a property has in its state.
    state = {name: getattr(small_seurat, name) for name in type(small_seurat).__slots__
             if name not in ("_meta_data", "_ident_values", "_ident_cells")}
    old = type(small_seurat).__new__(type(small_seurat))
    for name, value in {"_assays": state.pop("_assays"), "meta_data": small_seurat.meta_data.copy(),
                        "_active_ident": small_seurat.idents, **state}.items():
        setattr(old, name, value)
    for obj in (new, old):
        cells = obj.cell_names()
        obj.meta_data = obj.meta_data.iloc[::-1]
        assert obj.cell_names() == cells and list(obj.idents) == ["A"] * 10 + ["B"] * 10


def test_missing_text_in_a_list_stays_missing(small_seurat):
    """Seurat: AddMetaData(o, rep(c("a", NA), 10), "x") leaves 10 missing."""
    small_seurat.add_meta_data(["a", np.nan] * 10, "x")
    assert small_seurat.meta_data["x"].isna().sum() == 10
    assert list(split_object(small_seurat, "x")) == ["a"]


def test_fetching_no_cells_is_refused(small_seurat, feature_names):
    with pytest.raises(ValueError, match="cells is empty"):
        small_seurat.fetch_data([feature_names[0]], cells=[], layer="counts")


@pytest.mark.parametrize("make", [create_assay5_object, create_assay_object])
def test_an_assay_with_cells_the_object_lacks_is_refused(small_seurat, cell_names, make):
    """Seurat: "Cannot add new cells with [[<-"."""
    fewer = small_seurat.subset(cells=cell_names[:15])
    adt = make(np.ones((2, 20)), feature_names=["p1", "p2"], cell_names=cell_names)
    with pytest.raises(ValueError, match="Cannot add new cells: assay 'ADT' has 5 cell"):
        fewer.assays["ADT"] = adt
    with pytest.raises(ValueError, match="Cannot add new cells"):
        fewer.assays = {**fewer.assays, "ADT": adt}
    with pytest.raises(ValueError, match=r"has 20 cell.*Create it with the object's cell names"):
        fewer.assays["ADT"] = make(np.ones((2, 20)), cell_names=[f"x{i}" for i in range(20)])
    assert list(fewer.assays) == ["RNA"]
    fewer.assays["ADT"] = adt.subset(cells=fewer.cell_names())      # what the message says to do
    fewer.assays["part"] = adt.subset(cells=cell_names[:3])
    assert [len(a.cells()) for a in fewer.assays.values()] == [15, 15, 3]


def test_a_subset_of_features_counts_a_v3_assay_again():
    """Seurat's subset recalculates nCount and nFeature for its v3 assays only."""
    counts = np.arange(1.0, 13).reshape(3, 4)
    for use_v5, expected in ((False, counts[0]), (True, counts.sum(axis=0))):
        obj = create_truecell_object(sp.csc_matrix(counts), feature_names=["g1", "g2", "g3"],
                                     cell_names=list("abcd"), use_v5=use_v5)
        assert list(obj.subset(features=["g1"]).meta_data["nCount_RNA"]) == list(expected)
        assert list(obj.subset(cells=["b", "c"]).meta_data["nCount_RNA"]) == [18, 21]
        # An assay with none of the features keeps its counts, as when Seurat drops it.
        obj.assays["ADT"] = create_assay_object(np.ones((2, 4)), feature_names=["p1", "p2"],
                                                cell_names=list("abcd"))
        obj.meta_data["nCount_ADT"] = 2.0
        assert list(obj.subset(features=["g1"]).meta_data["nCount_ADT"]) == [2] * 4


@pytest.mark.parametrize("use_v5", [True, False])
def test_features_that_empty_the_default_assay_are_refused(use_v5):
    obj = create_truecell_object(np.ones((2, 3)), feature_names=["g1", "g2"], cell_names=list("abc"),
                                 use_v5=use_v5)
    obj.assays["ADT"] = create_assay5_object(np.ones((1, 3)), feature_names=["p1"],
                                             cell_names=list("abc"))
    with pytest.raises(ValueError, match="default assay, 'RNA', has none of the features"):
        obj.subset(features=["p1"])
    with pytest.raises(ValueError, match="features is empty"):          # a pattern no gene has
        obj.subset(features=[])
    obj.active_assay = "ADT"
    assert obj.subset(features="p1").feature_names() == ["p1"]
