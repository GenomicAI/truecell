"""Split layers (``counts.x``, ``counts.y``) are read as Seurat 6.0.1 reads them (#191).

After ``split_layers`` on ``counts``, normalising and fetching raised a ``KeyError``,
vst picked its genes from ``data`` and ``vln_plot(layer="counts")`` drew ``data``.
Seurat normalises, picks variable features and scores part by part, and reads the
parts together for scaling, percentages, ``FetchData`` and the plots over it.

The constants are from Seurat 6.0.1 / SeuratObject 5.4.0 (R 4.6.1) on the matrix
`_counts` builds, with ``o[["RNA"]] <- split(o[["RNA"]], f = b)`` and then
``NormalizeData``, ``FindVariableFeatures(nfeatures = 12)``, ``ScaleData``,
``RunPCA(npcs = 3, approx = FALSE)``, ``PercentageFeatureSet("^g1")``,
``AddModuleScore(ctrl = 60, nbin = 1)`` and ``FetchData``, printed to 10 digits.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.compat.anndata import as_anndata
from truecell.dimreduc import DimReduc
from truecell.lazy import open_lazy_matrix, write_lazy_matrix
from truecell.plotting import _dot_plot_data, _get_expression

GENES = [f"g{i}" for i in range(1, 61)]
CELLS = [f"c{i}" for i in range(1, 61)]
BATCH = np.array(["y", "x", "y"] * 20)

DATA_G2 = [5.172972921, 4.741765063, 3.713572067, 5.271965432, 6.526228619, 4.768406757]
COUNTS_G2 = [4, 4, 1, 5, 24, 3]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _counts():
    """``((31g + 17c + 3gc^2) %% 23 * (1 + g %% 7)) %/% 10``, g1-g10 fourfold in x."""
    g, c = np.arange(1, 61)[:, None], np.arange(1, 61)[None, :]
    m = ((g * 31 + c * 17 + 3 * g * c * c) % 23 * (1 + g % 7)) // 10
    m[np.ix_(np.arange(10), np.flatnonzero(BATCH == "x"))] *= 4
    return m.astype(float)


def _obj():
    o = tc.create_truecell_object(sp.csc_matrix(_counts()), feature_names=GENES, cell_names=CELLS)
    o.meta_data["b"] = BATCH
    o.idents = pd.Categorical(BATCH)
    return o


def _split(o, layer="counts"):
    o.assays["RNA"] = o.assays["RNA"].split_layers(BATCH, layer=layer)
    return o


def _split_obj():
    o = _split(_obj())
    tc.normalize_data(o)
    return o


def _layers(o):
    return list(o.get_assay().layers), o.get_assay().default_layer


# ---------------------------------------------------------------------------
# Values, against Seurat
# ---------------------------------------------------------------------------

def test_normalize_data_normalises_each_part():
    o = _split(_obj())
    assert _layers(o) == (["counts.y", "counts.x"], "counts.y")
    tc.normalize_data(o)
    assert _layers(o) == (["counts.y", "counts.x", "data.y", "data.x"], "counts.y")
    np.testing.assert_allclose(o.fetch_data(["g2"])["g2"][:6], DATA_G2, rtol=1e-9)
    np.testing.assert_allclose(o.fetch_data(["g2"], layer="counts")["g2"][:6], COUNTS_G2)


def test_clr_takes_each_features_mean_within_a_part():
    o = _split(_obj())
    tc.normalize_data(o, normalization_method="CLR")
    np.testing.assert_allclose(
        o.fetch_data(["g2"])["g2"][:6],
        [0.7968329497, 0.3438575248, 0.265916348, 0.9255000348, 1.241923307, 0.649131424],
        rtol=1e-9)   # joined, Seurat gives 0.6139806636, 0.6139806636, 0.1922248853, ...


VARIABLE = {
    "vst": "g19 g17 g58 g16 g12 g55 g7 g26 g3 g50 g39 g30",
    "mvp": "g19 g40 g12 g17 g3 g55 g34 g39 g50 g7 g16",
    "disp": "g19 g55 g40 g12 g34 g4 g6 g10 g5 g3 g39 g53",
}
# HVFInfo(v)["g2", ]: the first part's statistics
HVF_INFO = {
    "vst": {"mean": 2.7, "variance": 3.087179487, "variance.expected": 3.833182903,
            "variance.standardized": 0.805382776},
    "mvp": {"mvp.mean": 4.712387873, "mvp.dispersion": 3.800658734,
            "mvp.dispersion.scaled": -1.786521696},
}
HVF_INFO["disp"] = HVF_INFO["mvp"]


@pytest.mark.parametrize("method", VARIABLE)
def test_variable_features_are_picked_part_by_part(method):
    """Joined, the batch effect wins: vst gives g10 g3 g7 g1 g8 g4 g9 g2 g19 ..."""
    o = _split_obj()
    tc.find_variable_features(o, selection_method=method, nfeatures=12)
    assay = o.get_assay()
    assert assay.variable_features == VARIABLE[method].split()
    assert set(assay.meta_data.index[assay.meta_data["highly_variable"]]) == set(assay.variable_features)
    for column, value in HVF_INFO[method].items():
        assert assay.meta_data.loc["g2", column] == pytest.approx(value, rel=1e-8)
    tc.variable_feature_plot(o)


THREE = np.repeat(["p", "q", "r"], 20)


@pytest.mark.parametrize("batch, method, nfeatures, want", [
    (THREE, "vst", 15, "g9 g7 g3 g4 g8 g2 g19 g10 g1 g16 g58 g17 g39 g37 g12"),
    (THREE, "disp", 7, "g6 g5 g4 g3 g10 g9 g12"),
    (THREE, "mvp", 8, "g3 g10 g9 g8 g1 g17 g12 g13"),
    (BATCH, "mvp", 5, "g19 g40 g12 g3 g55"),
])
def test_each_parts_list_is_cut_and_the_count_of_parts_ranks_first(batch, method, nfeatures, want):
    """VariableFeatures' own ranking, which is not SelectIntegrationFeatures': there a
    gene in two of three lists can come before one in all three."""
    o = _obj()
    o.assays["RNA"] = o.get_assay().split_layers(batch)
    tc.normalize_data(o)
    tc.find_variable_features(o, selection_method=method, nfeatures=nfeatures)
    assert o.get_assay().variable_features == want.split()


def test_scale_data_and_pca_run_on_every_cell():
    o = _split_obj()
    tc.scale_data(o, features=GENES)
    assay = o.get_assay()
    assert assay.cells("scale.data") == CELLS
    np.testing.assert_allclose(
        assay.layer_data("scale.data").toarray()[1, :6],
        [0.3707812385, 0.0458296056, -0.729000879, 0.4453804782, 1.390573993, 0.06590637759],
        rtol=1e-8)
    tc.run_pca(o, n_pcs=3, features=GENES)
    np.testing.assert_allclose(o.reductions["pca"].stdev, [2.828666943, 2.669591491, 2.382425321],
                               rtol=1e-8)


def test_scale_data_regresses_over_every_cell():
    o = _split_obj()
    tc.scale_data(o, features=["g2", "g3"], vars_to_regress="nCount_RNA")
    np.testing.assert_allclose(
        o.get_assay().layer_data("scale.data").toarray()[0, :6],
        [0.884857194, -0.5865694806, -0.5544244384, 0.7020921347, 0.9337863327, 0.2819656997],
        rtol=1e-8)


def test_percentage_feature_set_reads_every_part():
    o = _split_obj()
    tc.percentage_feature_set(o, "^g1", col_name="p")
    np.testing.assert_allclose(
        o.meta_data["p"][:6],
        [24.56140351, 11.36363636, 14.4, 17.44186047, 17.32954545, 15.17509728], rtol=1e-9)


SCORE = [0.1574913216, -0.9874542918, 0.4295899554, 0.4877749306, 1.728948662, 0.6795819901]


def test_scores_with_one_bin_match_seurat():
    """One bin and every gene as a control, so no random draw is involved."""
    o = _split_obj()
    tc.add_module_score(o, [["g1", "g2", "g3"]], ctrl=60, nbin=1, name="P")
    np.testing.assert_allclose(o.meta_data["P1"][:6], SCORE, rtol=1e-8)
    tc.cell_cycle_scoring(o, ["g1", "g2", "g3"], ["g4", "g5", "g6"], nbin=1, ctrl=60)
    np.testing.assert_allclose(o.meta_data["S.Score"][:6], SCORE, rtol=1e-8)
    assert [str(p) for p in o.meta_data["Phase"][:6]] == ["G2M"] * 6


def test_each_part_is_scored_as_an_object_of_its_own():
    """With every gene a control: the draws of `y` go on from `x`'s (test_seurat_draws.py)."""
    o = _split_obj()
    kw = {"ctrl": 60, "nbin": 1, "name": "P"}
    tc.add_module_score(o, [["g1", "g2", "g3"], ["g20"]], **kw)
    for batch in "xy":
        own = [c for c, b in zip(CELLS, BATCH) if b == batch]
        alone = _obj().subset(cells=own)
        tc.normalize_data(alone)
        tc.add_module_score(alone, [["g1", "g2", "g3"], ["g20"]], **kw)
        for column in ("P1", "P2"):
            np.testing.assert_allclose(o.meta_data.loc[own, column], alone.meta_data.loc[own, column])


# ---------------------------------------------------------------------------
# Reading and drawing
# ---------------------------------------------------------------------------

def test_fetch_data_does_not_read_counts_when_only_data_is_split():
    """`data` split and `counts` joined gave the counts, with a warning."""
    o = _obj()
    tc.normalize_data(o)
    _split(o, "data")
    np.testing.assert_allclose(o.fetch_data(["g2"])["g2"][:6], DATA_G2, rtol=1e-9)
    some = ["c5", "c2", "c1"]
    np.testing.assert_allclose(o.fetch_data(["g2"], cells=some)["g2"],
                               [DATA_G2[4], DATA_G2[1], DATA_G2[0]], rtol=1e-9)


def test_fetch_data_with_split_counts_alone_warns_and_reads_them():
    o = _split(_obj())
    with pytest.warns(UserWarning, match="data layer is not found and counts layer is used"):
        assert list(o.fetch_data(["g2"])["g2"][:6]) == COUNTS_G2


def test_one_part_by_name_is_that_part():
    got = _split_obj().fetch_data(["g2"], layer="data.x")["g2"]
    assert list(got.notna()) == list(BATCH == "x")


def test_plots_read_every_part():
    o = _split_obj()
    np.testing.assert_allclose(_get_expression(o, "g2")[:6], DATA_G2, rtol=1e-9)
    np.testing.assert_allclose(_get_expression(o, "g2", layer="counts")[:6], COUNTS_G2)
    _, avg, *_ = _dot_plot_data(o, ["g2"], None, None, None, True, -2.5, 2.5)
    # DotPlot(s, "g2")$data$avg.exp: 305.353867968 in x, 110.317655168 in y
    np.testing.assert_allclose(sorted(np.ravel(avg)), [110.317655168, 305.353867968], rtol=1e-9)


@pytest.mark.parametrize("draw", [
    lambda o, **kw: tc.feature_plot(o, ["g2"], **kw),
    lambda o, **kw: tc.ridge_plot(o, ["g2"], **kw),
    lambda o, **kw: tc.vln_plot(o, ["g2"], **kw),
    lambda o, **kw: tc.feature_scatter(o, "g2", "g3", **kw),
])
def test_the_plots_draw_split_layers_as_joined_ones(draw):
    def pixels(o, **kw):
        o.reductions["umap"] = DimReduc(np.column_stack([np.arange(60.0), np.arange(60.0) % 7]),
                                        cell_names=CELLS, key="UMAP_")
        fig = draw(o, **kw)
        fig = fig if hasattr(fig, "canvas") else fig.figure
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba()).copy()

    joined = _obj()
    tc.normalize_data(joined)
    assert np.array_equal(pixels(_split_obj()), pixels(joined))


@pytest.mark.parametrize("ncells, cells", [
    (6, [2, 4, 5, 19, 20, 27, 29, 49, 50, 55, 58, 59]),
    (25, [1, 2, 3, 4, 5, 7, 8, 11, 13, 14, 17, 19, 20, 21, 23, 25, 26, 27, 28, 29, 31, 32, 33,
          34, 35, 36, 37, 38, 40, 41, 42, 44, 47, 48, 49, 50, 52, 53, 54, 55, 56, 57, 58, 59, 60]),
])
def test_a_uniform_sketch_takes_ncells_from_each_part(ncells, cells):
    """``SketchData(method = "Uniform")``, whose seed starts again for each part, and
    which takes a part of fewer cells whole. ``ncells`` was drawn from all of them."""
    sketch = tc.sketch_data(_split_obj(), ncells=ncells, method="Uniform")
    assert sketch.cell_names() == [f"c{i}" for i in cells]
    assert sketch.misc["sketch"]["ncells"] == len(cells)


# ---------------------------------------------------------------------------
# Where Seurat stops, or truecell asks for a join
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("call", [
    lambda o: tc.do_heatmap(o, features=["g2"], layer="data"),
    lambda o: tc.hto_demux(o, assay="RNA"),
    lambda o: tc.sctransform(o),
    lambda o: tc.leverage_score(o, features=GENES),
    lambda o: tc.glm_pca(o, features=GENES, n_components=2),
])
def test_the_rest_stops_and_says_to_join(call):
    with pytest.raises(ValueError, match=r"is split into \[.*\]; join them first"):
        call(_split_obj())


def test_pca_of_a_split_scale_data_stops():
    """Seurat reduces the first part's cells alone, with a warning."""
    o = _split_obj()
    tc.scale_data(o, features=GENES)
    _split(o, "scale.data")
    with pytest.raises(ValueError, match=r"'scale\.data' is split into"):
        tc.run_pca(o, n_pcs=2, features=GENES)


def test_layer_data_of_a_split_layer_names_the_parts():
    with pytest.raises(KeyError, match=r"split into \['counts\.y', 'counts\.x'\].*join_layers"):
        _split_obj().get_assay().layer_data("counts")


def test_layers_that_share_cells_are_not_parts():
    o = _obj()
    assay = o.get_assay()
    for name in ("counts.raw", "counts.clean"):
        assay.set_layer_data(name, assay.layers["counts"])
    assay._drop_layer("counts")
    with pytest.raises(ValueError, match="needs the 'counts' layer"):
        tc.normalize_data(o)


# ---------------------------------------------------------------------------
# The layer list
# ---------------------------------------------------------------------------

def test_the_default_layer_survives_split_and_join():
    """It is stored as a position: after a split of `counts` it was `data`."""
    o = _obj()
    tc.normalize_data(o)
    o.assays["RNA"] = _split(o).get_assay().join_layers()
    assert _layers(o) == (["counts", "data"], "counts")
    _split(o, "data")
    assert _layers(o) == (["counts", "data.y", "data.x"], "counts")


def test_split_layers_takes_counts_and_data():
    """`split()`'s `layers = c("counts", "data")`; only the default layer was split."""
    o = _obj()
    tc.normalize_data(o)
    tc.scale_data(o, features=GENES)
    assay = o.get_assay().split_layers(BATCH)
    assert list(assay.layers) == ["counts.y", "counts.x", "data.y", "data.x", "scale.data"]
    assert assay.default_layer == "counts.y"
    with pytest.raises(ValueError, match=r"already split: \['counts\.y', 'counts\.x', 'data"):
        assay.split_layers(BATCH)
    joined = assay.join_layers(["counts"])
    assert list(joined.layers) == ["counts", "data.y", "data.x", "scale.data"]


def test_a_layer_in_another_cell_order_is_split_by_cell():
    o = _obj()
    assay = o.get_assay()
    assay.set_layer_data("data", sp.csc_matrix(_counts()[:, ::-1]), cell_names=CELLS[::-1])
    split = assay.split_layers(BATCH)
    assert split.cells("data.x") == split.cells("counts.x")
    np.testing.assert_array_equal(split.layers["data.x"].toarray(), split.layers["counts.x"].toarray())


def test_a_subset_to_one_sample_drops_the_other_parts():
    """The empty part stopped `find_variable_features` and `add_module_score`."""
    s = _split_obj()
    s.get_assay().default_layer = "counts.y"
    s = s.subset(cells=[c for c, b in zip(CELLS, BATCH) if b == "x"])
    assert _layers(s) == (["counts.x", "data.x"], "counts.x")
    tc.find_variable_features(s, nfeatures=12)
    assert s.get_assay().variable_features == [
        "g19", "g7", "g16", "g3", "g17", "g12", "g39", "g58", "g35", "g55", "g40", "g34"]
    tc.add_module_score(s, [["g1", "g2", "g3"]], ctrl=60, nbin=1, name="P")
    np.testing.assert_allclose(s.meta_data["P1"][:4],
                               [-0.9874542918, 1.7289486621, -0.4517947016, 1.2995248275], rtol=1e-8)
    assert list(s.get_assay().join_layers().layers) == ["counts", "data"]


def _built_with_parts():
    """Parts given to the constructor, which records no split: g1-g40 in c1-c20,
    g21-g60 in the other cells."""
    m = _counts()
    return tc.Assay5(
        layers={"counts.a": sp.csc_matrix(m[:40, :20]), "counts.b": sp.csc_matrix(m[20:, 20:])},
        feature_names=GENES, cell_names=CELLS,
        layer_features={"counts.a": GENES[:40], "counts.b": GENES[20:]},
        layer_cells={"counts.a": CELLS[:20], "counts.b": CELLS[20:]})


def test_parts_given_to_the_constructor_join_with_zeros():
    """`join_layers` returned such an assay as it was, or refused the unequal genes."""
    joined = _built_with_parts().join_layers()
    assert (list(joined.layers), joined.features("counts")) == (["counts"], GENES)
    want = _counts()
    want[40:, :20] = want[:20, 20:] = 0
    np.testing.assert_array_equal(joined.layers["counts"].toarray(), want)
    assert want.sum() == 10322     # sum(LayerData(JoinLayers(a), "counts"))


def test_merging_assays_built_with_parts_keeps_their_counts():
    first = _built_with_parts()
    merged = first.merge(first.rename_cells([f"{c}_2" for c in CELLS]))
    assert list(merged.layers) == ["counts"]
    assert merged.layers["counts"].sum() == 2 * 10322


def test_a_subset_to_one_parts_genes_drops_the_other_part():
    assert list(_built_with_parts().subset(features=GENES[:10]).layers) == ["counts.a"]


def test_normalising_again_keeps_the_layer_order():
    """As Seurat's: `data` moved behind `scale.data`, and with it the default."""
    o = _obj()
    tc.normalize_data(o)
    tc.scale_data(o, features=GENES)
    o.get_assay().default_layer = "data"
    tc.normalize_data(o)
    assert _layers(o) == (["counts", "data", "scale.data"], "data")


def test_normalising_leaves_no_older_data():
    """Seurat keeps the `data` made before the split, and FetchData reads it."""
    o = _obj()
    tc.normalize_data(o)
    _split(o)
    tc.normalize_data(o, scale_factor=100)
    assert "data" not in o.get_assay().layers
    fresh = _obj()
    tc.normalize_data(fresh, scale_factor=100)
    np.testing.assert_allclose(o.fetch_data(["g2"])["g2"], fresh.fetch_data(["g2"])["g2"])
    o.assays["RNA"] = o.get_assay().join_layers(["counts.y", "counts.x"])
    tc.normalize_data(o)
    assert _layers(o)[0] == ["counts", "data"]


def test_ncount_diet_and_anndata_take_every_part():
    o = _split_obj()
    whole = _obj().get_assay().calc_n()
    pd.testing.assert_frame_equal(o.get_assay().calc_n(), whole)
    assert _layers(tc.diet_truecell(o, layers=["counts"]))[0] == ["counts.y", "counts.x"]
    pytest.importorskip("anndata")
    adata = as_anndata(o)
    np.testing.assert_array_equal(adata.X.toarray().T, _counts())
    assert "data" in adata.layers


def test_merge_joins_split_layers_first():
    """Only layers of the same name were kept, so split counts were lost."""
    second = _obj()
    second = second.rename_cells([f"{c}_2" for c in CELLS])
    merged = _split(_obj()).merge(second)
    assert _layers(merged) == (["counts"], "counts")
    np.testing.assert_array_equal(merged.get_assay().layers["counts"].toarray(),
                                  np.hstack([_counts(), _counts()]))


def test_splitting_a_merge_by_sample_gives_the_per_sample_features():
    """The route the docs give to what Seurat does after merge()."""
    x, y = (_obj().subset(cells=[c for c, b in zip(CELLS, BATCH) if b == s]) for s in "xy")
    merged = y.merge(x)
    merged.assays["RNA"] = merged.get_assay().split_layers(list(merged.meta_data["b"]), layer="counts")
    tc.normalize_data(merged)
    tc.find_variable_features(merged, nfeatures=12)
    assert merged.get_assay().variable_features == VARIABLE["vst"].split()


def test_split_parts_may_be_on_disk(tmp_path):
    o = _split(_obj())
    for part in ("counts.x", "counts.y"):
        write_lazy_matrix(o.get_assay().layers[part], tmp_path / part)
        o.get_assay().layers[part] = open_lazy_matrix(tmp_path / part)
    tc.normalize_data(o)
    tc.percentage_feature_set(o, "^g1", col_name="p")
    np.testing.assert_allclose(o.fetch_data(["g2"])["g2"][:6], DATA_G2, rtol=1e-9)
    np.testing.assert_allclose(o.fetch_data(["g2"], layer="counts")["g2"][:6], COUNTS_G2)
    assert o.meta_data["p"].iloc[0] == pytest.approx(24.56140351)


def test_a_series_splits_by_cell_name():
    """`split(f = )` reads names(f): f[cells]."""
    o = _obj()
    held = o.get_assay().subset(cells=CELLS[10:50])                 # not every cell of f
    f = o.meta_data["b"].iloc[::-1]
    split = held.split_layers(f, layer="counts")
    for name in ("counts.x", "counts.y"):
        assert set(o.meta_data["b"][split.cells(name)]) == {name[-1]}
    np.testing.assert_array_equal(split.join_layers().layers["counts"].toarray(), _counts()[:, 10:50])
    with pytest.raises(ValueError, match="Cannot find 60 of the 60 cell names"):
        held.split_layers(f.set_axis([f"zz{i}" for i in range(60)]))


def test_missing_values_make_one_group():
    """Seurat 6.0.1: split(f = c("x", NA, "y", NA, ..)) gives counts.x, counts.y, counts.na."""
    assay = _obj().get_assay()
    split = assay.split_layers(["x", None, "y", np.nan, "x", "x"] * 10)
    assert list(split.layers) == ["counts.x", "counts.y", "counts.na"]
    assert split.cells("counts.na")[:3] == ["c2", "c4", "c8"]
    some = assay.split_layers(pd.Series(["p", "q"], index=["c3", "c1"]))
    assert list(some.layers) == ["counts.q", "counts.p", "counts.na"]
    assert len(some.cells("counts.na")) == 58


def test_joining_named_parts():
    """`counts` and `data` parts named together became one layer, `counts.x`, or lost their name."""
    o = _obj()
    tc.normalize_data(o)
    whole = o.get_assay()
    split = whole.split_layers(BATCH)
    joined = split.join_layers(["data.x", "counts.x", "data.y", "counts.y"])
    assert list(joined.layers) == ["counts", "data"]
    for layer in joined.layers:
        np.testing.assert_array_equal(joined.layers[layer].toarray(), whole.layers[layer].toarray())
    with pytest.raises(ValueError, match=r"not all the parts of 'counts': \['counts.x'\] would be"):
        split.join_layers(["counts.y"])
    assert list(split.join_layers(["none"]).layers) == list(split.layers)
    built = tc.Assay5({f"{n}.s{i}": _counts()[:, 30 * i:30 * i + 30] for n in ("counts", "own")
                       for i in range(2)}, GENES, CELLS,
                      layer_cells={f"{n}.s{i}": CELLS[30 * i:30 * i + 30] for n in ("counts", "own")
                                   for i in range(2)})
    assert list(built.join_layers(["counts.s0", "counts.s1"]).layers) == ["counts", "own.s0", "own.s1"]
    assert list(built.join_layers(["own.s0", "own.s1"]).layers) == ["counts.s0", "counts.s1", "own"]


@pytest.mark.parametrize("names, whole", [
    (("counts1", "counts2"), "counts"), (("own_a", "own_b"), "own"), (("own1", "own2"), "own"),
    (("counts_ctrl", "counts_cd3"), "counts"), (("counts_day1", "counts_day7"), "counts"),
    (("counts_B", "counts_Bcell"), "counts"), (("scale.data_a", "scale.data_b"), "scale.data"),
    (("H3K27_ctrl", "H3K27_cd3"), "H3K27"), (("dataset1", "dataset2"), "dataset"),
    (("own", "own_b"), "own"), (("raw_counts1", "raw_counts2"), "raw_counts")])
def test_joining_parts_named_without_a_dot(names, whole):
    """Seurat finds a layer's parts by the start of their names. Letters the groups' names
    share by chance (`counts_c`) are no part of the layer's."""
    split = tc.Assay5(dict(zip(names, (_counts()[:, :30], _counts()[:, 30:]))), GENES, CELLS,
                      layer_cells=dict(zip(names, (CELLS[:30], CELLS[30:]))))
    joined = split.join_layers(list(names))
    assert list(joined.layers) == [whole]
    np.testing.assert_array_equal(joined.layer_data(whole), _counts())


@pytest.mark.parametrize("names, whole", [
    (("counts.spliced.s1", "counts.spliced.s2"), "counts.spliced"),
    (("data_scaled_a", "data_scaled_b"), "data_scaled")])
def test_parts_beside_a_whole_layer_keep_their_own_name(names, whole):
    split = tc.Assay5(dict(zip(("counts", "data", *names),
                               (_counts(), _counts(), _counts()[:, :30], _counts()[:, 30:]))),
                      GENES, CELLS, layer_cells=dict(zip(names, (CELLS[:30], CELLS[30:]))))
    assert list(split.join_layers(list(names)).layers) == ["counts", "data", whole]


@pytest.mark.parametrize("names, cells, message", [
    (("one", "two"), (CELLS[:30], CELLS[30:]), "no beginning in common"),
    (("own1", "own2"), (CELLS[:30], CELLS[:30]), "more than one of them"),
    (("own1", "own2", "own"), (CELLS[:30], CELLS[30:], CELLS[:30]), "a layer 'own' already"),
])
def test_named_parts_that_cannot_be_joined_are_refused(names, cells, message):
    split = tc.Assay5({n: _counts()[:, :30] for n in names}, GENES, CELLS,
                      layer_cells=dict(zip(names, cells)))
    with pytest.raises(ValueError, match=message):
        split.join_layers(list(names[:2]))
