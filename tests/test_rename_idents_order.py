"""The order ``rename_idents`` leaves, and what follows it, against Seurat 6.0.1 (#364).

It sorted the new names as text. Seurat puts them first in the order given, then the
identities not renamed.

Every expected order was recorded with Seurat 6.0.1 / SeuratObject 5.4.0 on an object
with the same identities as ``_toy``, 20 cells each of "0", "1", "2" and "10" in that
order: ``levels(RenameIdents(o, ...))`` for the renamings below, and for ``r``, the one
to T, B, NK and Mono::

    levels(DimPlot(r)$data$ident)           # and DotPlot, VlnPlot, RidgePlot,
                                            # FeatureScatter, DoHeatmap
    colnames(AverageExpression(r)$RNA)      # and AggregateExpression
    unique(FindAllMarkers(r)$cluster)       # and test.use = "t"
    names(CellsByIdentities(r)); levels(StashIdent(r, "kept")$kept)

all give T, B, NK, Mono, and DimPlot's colours are #F8766D #7CAE00 #00BFC4 #C77CFF in
that order. ``levels(subset(r, idents = c("NK", "T")))`` is T, NK, and
``levels(merge(r, o))`` is T, B, NK, Mono, 0, 1, 2, 10.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc

NAMES = ["0", "1", "2", "10"]
TYPES = {0: "T", 1: "B", 2: "NK", 10: "Mono"}
ORDER = ["T", "B", "NK", "Mono"]
FIGURES = pytest.mark.filterwarnings("ignore:Scaling data with a low number of groups")


def _toy(idents=None, levels=NAMES) -> tc.Truecell:
    rng = np.random.default_rng(4)
    names = np.repeat(NAMES, 20)
    counts = rng.poisson(3, size=(30, 80))
    for k, name in enumerate(NAMES):
        counts[5 * k:5 * k + 5, names == name] += 6
    obj = tc.create_truecell_object(
        sp.csc_matrix(counts.astype(float)), min_cells=0, min_features=0,
        feature_names=[f"g{i}" for i in range(1, 31)],
        cell_names=[f"c{i}" for i in range(1, 81)])
    tc.normalize_data(obj)
    obj.idents = pd.Categorical(names if idents is None else idents, categories=levels)
    return obj


def _missing(name="10"):
    """The object with no identity where it was ``name``."""
    return _toy([None if n == name else n for n in np.repeat(NAMES, 20)],
                [n for n in NAMES if n != name])


@pytest.fixture
def renamed():
    return _toy().rename_idents(TYPES)


@pytest.mark.parametrize("mapping, levels, sizes", [
    (TYPES, ORDER, [20, 20, 20, 20]),
    ({10: "Mono", 0: "T"}, ["Mono", "T", "1", "2"], [20, 20, 20, 20]),
    ({1: 5}, ["5", "0", "2", "10"], [20, 20, 20, 20]),
    ({2: "2"}, ["2", "0", "1", "10"], [20, 20, 20, 20]),
    # A new name given more than once.
    ({0: "A", 1: "B", 2: "A"}, ["A", "B", "10"], [40, 20, 20]),
    ({2: "B", 1: "B"}, ["B", "0", "10"], [40, 20, 20]),
    ({0: "A", 1: "B", 2: "C", 10: "B"}, ["A", "B", "C"], [20, 40, 20]),
    # A new name another identity has.
    ({0: 2}, ["2", "1", "10"], [40, 20, 20]),
    ({10: 0, 1: "X"}, ["0", "X", "2"], [40, 20, 20]),
    ({0: 1, 1: 0}, ["1", "0", "2", "10"], [20, 20, 20, 20]),
    ({0: 2, 2: "X"}, ["2", "X", "1", "10"], [20, 20, 20, 20]),
    ({2: "X", 0: 2}, ["X", "2", "1", "10"], [20, 20, 20, 20]),
    # The same identity twice: the first counts.
    ({0: "A", "0": "B"}, ["A", "1", "2", "10"], [20, 20, 20, 20]),
    # To nothing.
    ({1: None, 0: "Z"}, ["Z", "2", "10"], [20, 20, 20]),
])
def test_the_levels_are_seurats(mapping, levels, sizes):
    obj = _toy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert obj.rename_idents(mapping) is obj
    assert list(obj.idents.categories) == levels
    assert obj.idents.value_counts().reindex(levels).tolist() == sizes
    assert not obj.idents.ordered


def test_a_series_renames_as_a_dict_does():
    got = _toy().rename_idents(pd.Series({"10": "Mono", "0": "T"}))
    assert list(got.idents.categories) == ["Mono", "T", "1", "2"]


def test_unknown_identities_are_skipped_with_a_warning():
    with pytest.warns(UserWarning) as said:
        got = _toy().rename_idents({7: "Z", 2: "X", 8: "Y", 0: "W"})
    assert [str(w.message) for w in said] == ["Cannot find identity 7", "Cannot find identity 8"]
    assert list(got.idents.categories) == ["X", "W", "1", "10"]


def test_an_ordered_factor_comes_back_unordered():
    obj = _toy()
    obj.idents = pd.Categorical(obj.idents, categories=NAMES, ordered=True)
    obj.rename_idents({1: "B"})
    assert list(obj.idents.categories) == ["B", "0", "2", "10"] and not obj.idents.ordered


def test_cells_without_an_identity_stay_without_one():
    got = _missing().rename_idents({1: "B"})
    assert list(got.idents.categories) == ["B", "0", "2"]
    assert pd.isna(got.idents).sum() == 20


def test_na_names_the_cells_without_an_identity_beside_another():
    got = _missing().rename_idents({1: "B", "NA": "M"})
    assert list(got.idents.categories) == ["B", "M", "0", "2"]
    assert got.which_cells("M") == [f"c{i}" for i in range(61, 81)]
    with pytest.raises(KeyError, match="Cannot find any of the provided identities"):
        _missing().rename_idents({"NA": "M"})


def test_identities_with_no_levels_have_nothing_to_rename():
    obj = _toy([None] * 80, [])
    with pytest.raises(KeyError, match="Cannot find any of the provided identities: 0"):
        obj.rename_idents({0: "A"})


def test_levels_sorted_as_text_are_put_in_number_order_first():
    """``pd.Categorical`` sorts "10" before "2", which no one asked for."""
    for change in (lambda o: o.rename_idents({0: "T"}), lambda o: o.set_ident(["c1"], "T")):
        obj = _toy()
        obj.idents = list(np.repeat(NAMES, 20))
        assert list(obj.idents.categories) == ["0", "1", "10", "2"]
        change(obj)
        assert [x for x in obj.idents.categories if x != "0"] == ["T", "1", "2", "10"]


@pytest.mark.parametrize("name", ["0_T cells", "+T", "(unknown)"])
@pytest.mark.parametrize("clusters", [["0", "1", "2"], NAMES])
@FIGURES
def test_a_new_name_that_sorts_before_the_numbers_stays_first(name, clusters):
    """These levels are in text order by chance, and still the order asked for."""
    obj = _toy().subset(idents=clusters)
    obj.rename_idents({0: name})
    expected = [name, *clusters[1:]]
    assert list(obj.idents.categories) == expected
    violin = tc.vln_plot(obj, ["g1"])
    assert [t.get_text() for t in violin.axes[0].get_xticklabels()] == expected
    markers = tc.find_all_markers(obj, logfc_threshold=0, min_pct=0, return_thresh=1.1)
    assert list(dict.fromkeys(markers["cluster"])) == expected
    assert list(tc.cells_by_identities(obj)) == expected
    obj.rename_idents({2: "X"})
    assert list(obj.idents.categories) == ["X", name, *[c for c in clusters[1:] if c != "2"]]


def test_a_level_no_cell_has_is_not_renamed():
    unused = ["9", *NAMES]
    with pytest.warns(UserWarning, match="No cell has identity 9"):
        got = _toy(levels=unused).rename_idents({9: "A", 1: "B", 2: "A"})
    assert list(got.idents.categories) == ["B", "A", "0", "10"]
    with pytest.warns(UserWarning, match="No cell has identity 9"):
        got = _toy(levels=unused).rename_idents({9: "A"})
    assert list(got.idents.categories) == unused


# ---------------------------------------------------------------------------
# What takes its order from the identities
# ---------------------------------------------------------------------------

def _legend(fig):
    legends = [*fig.legends, *[a.get_legend() for a in fig.axes if a.get_legend()]]
    return [t.get_text() for t in legends[0].get_texts()]


def test_dim_plot_legend_and_colours(renamed):
    genes = list(renamed.assays["RNA"].features())
    tc.scale_data(renamed, features=genes)
    tc.run_pca(renamed, features=genes, n_pcs=5)
    fig = tc.dim_plot(renamed, reduction="pca")
    assert _legend(fig) == ORDER
    from matplotlib.colors import to_hex

    drawn = {c.get_label(): to_hex(c.get_facecolor()[0]).upper()
             for c in fig.axes[0].collections if c.get_label() in ORDER}
    plain = tc.dim_plot(_with_pca(_toy()), reduction="pca")
    first = {c.get_label(): to_hex(c.get_facecolor()[0]).upper()
             for c in plain.axes[0].collections if c.get_label() in NAMES}
    # The colours stay with the clusters: T is what 0 was.
    assert [drawn[n] for n in ORDER] == [first[n] for n in NAMES]
    assert [drawn[n] for n in ORDER] == ["#F8766D", "#7CAE00", "#00BFC4", "#C77CFF"]


def _with_pca(obj):
    genes = list(obj.assays["RNA"].features())
    tc.scale_data(obj, features=genes)
    tc.run_pca(obj, features=genes, n_pcs=5)
    return obj


@FIGURES
def test_dot_violin_ridge_and_heatmap(renamed):
    dot = tc.dot_plot(renamed, ["g1", "g6"])
    assert [t.get_text() for t in dot.axes[0].get_yticklabels()] in (ORDER, ORDER[::-1])
    violin = tc.vln_plot(renamed, ["g1"])
    assert [t.get_text() for t in violin.axes[0].get_xticklabels()] == ORDER
    ridge = tc.ridge_plot(renamed, ["g1"])
    assert [t.get_text() for t in ridge.axes[0].get_yticklabels()] in (ORDER, ORDER[::-1])
    tc.scale_data(renamed, features=["g1", "g6"])
    heat = tc.do_heatmap(renamed, ["g1", "g6"])
    assert [t.get_text() for a in heat.axes for t in a.texts if t.get_text() in ORDER] == ORDER


def test_image_dim_plot(renamed):
    rng = np.random.default_rng(0)
    renamed.images["fov"] = tc.create_fov(pd.DataFrame(
        {"x": rng.random(80), "y": rng.random(80), "cell": renamed.cell_names()}),
        type_="centroids")
    assert _legend(tc.image_dim_plot(renamed)) == ORDER


def test_average_and_aggregate_expression(renamed):
    assert list(tc.average_expression(renamed).columns) == ORDER
    assert list(tc.aggregate_expression(renamed).columns) == ORDER
    pseudobulk = tc.aggregate_expression(renamed, return_object=True)
    assert pseudobulk.cell_names() == list(pseudobulk.idents.categories) == ORDER


@pytest.mark.parametrize("test_use", ["wilcox", "t"])
def test_find_all_markers(renamed, test_use):
    got = tc.find_all_markers(renamed, test_use=test_use)
    assert list(dict.fromkeys(got["cluster"])) == ORDER
    before = tc.find_all_markers(_toy(), test_use=test_use)
    before["cluster"] = before["cluster"].map({str(k): v for k, v in TYPES.items()})
    pd.testing.assert_frame_equal(got, before)


def test_find_all_markers_follows_declared_levels():
    obj = _toy(levels=["10", "0", "2", "1"])
    assert list(dict.fromkeys(tc.find_all_markers(obj)["cluster"])) == ["10", "0", "2", "1"]
    obj.idents = pd.Categorical(np.repeat(NAMES, 20))         # sorted as text by pandas alone
    assert list(dict.fromkeys(tc.find_all_markers(obj)["cluster"])) == NAMES


def test_cells_by_identities_subset_and_merge(renamed):
    assert list(tc.cells_by_identities(renamed)) == ORDER
    assert list(renamed.subset(idents=["NK", "T"]).idents.categories) == ["T", "NK"]
    merged = renamed.merge(_toy(), add_cell_ids=["a", "b"])
    assert list(merged.idents.categories) == ORDER + NAMES


def test_stash_ident_writes_the_levels(renamed):
    """R writes a factor. A list of names lost the order, and with it the plots'."""
    renamed.stash_ident("kept")
    renamed.meta_data["same"] = renamed.idents
    renamed.idents = pd.Categorical(np.repeat(NAMES, 20), categories=NAMES)
    for column in ("kept", "same"):
        assert list(renamed.meta_data[column].cat.categories) == ORDER
        assert list(tc.average_expression(renamed, group_by=column).columns) == ORDER
        renamed.idents = renamed.meta_data[column]
        assert list(renamed.idents.categories) == ORDER
        renamed.idents = pd.Categorical(np.repeat(NAMES, 20), categories=NAMES)


def test_a_stashed_column_is_text_after_astype(renamed):
    """What the changelog says to write where the categorical raises."""
    renamed.stash_ident("old")
    meta = renamed.meta_data
    with pytest.raises(TypeError):
        meta["old"] + "_x"
    with pytest.raises(TypeError):
        meta.loc["c1", "old"] = "new"
    meta["old"] = meta["old"].astype(str)
    assert (meta["old"] + "_x").iloc[0] == "T_x"
    meta.loc["c1", "old"] = "new"
    assert meta["old"].iloc[0] == "new"


def test_stashed_identities_are_a_copy(renamed):
    renamed.stash_ident("kept")
    renamed.set_ident(["c1"], "other")
    assert renamed.meta_data["kept"].iloc[0] == "T"


def test_the_order_survives_anndata(renamed, tmp_path):
    anndata = pytest.importorskip("anndata")
    from truecell.compat.anndata import as_anndata, from_anndata

    renamed.stash_ident("kept")
    adata = as_anndata(renamed)
    adata.write_h5ad(tmp_path / "x.h5ad")

    for back in (from_anndata(adata), from_anndata(anndata.read_h5ad(tmp_path / "x.h5ad"))):
        assert list(back.idents.categories) == ORDER
        assert list(back.meta_data["kept"].cat.categories) == ORDER


def test_mixscape_heatmap_gives_the_identities_back_in_order(renamed):
    from truecell.plotting import mixscape_heatmap

    tc.scale_data(renamed, features=list(renamed.assays["RNA"].features()))
    renamed.meta_data["type"] = np.asarray(renamed.idents)
    mixscape_heatmap(renamed, "T", "B", mixscape_class="type", max_genes=3, order_by_prob=False)
    assert list(renamed.idents.categories) == ORDER
