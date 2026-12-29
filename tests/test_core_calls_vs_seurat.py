"""The most used functions on awkward input, against Seurat 6.0.1 (#496).

The tutorials run these calls on clean data, and the other tests against Seurat look at one
option or one rule each. Here the plain pipeline runs on 510 cells of which one is empty and
three are a type of their own, with a gene no cell has and one that hardly varies. The numbers
are in ``tests/data/core_calls_r_reference.json``.

Regenerate with:

    Rscript tests/data/make_core_calls_r_reference.R
"""
import numpy as np
import pandas as pd
import pytest
from _core_calls import R, awkward, table, without_labels

import truecell as tc

CORE = R["core"]


@pytest.fixture(scope="module")
def normalized():
    """For functions that only read it, or whose result is taken from a copy."""
    return awkward()


@pytest.fixture(scope="module")
def reduced():
    obj = awkward()
    tc.find_variable_features(obj, nfeatures=60)
    tc.scale_data(obj)
    tc.run_pca(obj, n_pcs=12)
    return obj


def _copy(obj):
    return obj.subset(cells=obj.cell_names())


def _dense(x):
    return np.asarray(x.todense()) if hasattr(x, "todense") else np.asarray(x)


def _layer(obj, layer):
    assay = obj.assays["RNA"]
    return pd.DataFrame(_dense(assay.layer_data(layer)), index=assay.features(layer), columns=assay.cells())


def _same(ours, stored, atol=1e-10):
    want = table(stored)
    pd.testing.assert_frame_equal(ours.loc[want.index, want.columns].astype(float), want,
                                  check_names=False, rtol=1e-9, atol=atol)


def _same_columns_up_to_sign(ours, stored, atol=1e-8):
    want = table(stored).to_numpy()
    ours = ours * np.sign((ours * want).sum(axis=0))
    np.testing.assert_allclose(ours, want, rtol=1e-8, atol=atol)


def test_the_reference_was_recorded_on_seurat_6_0_1():
    assert R["versions"]["Seurat"] == "6.0.1"


def test_the_input_is_as_awkward_as_it_says(normalized):
    counts = _layer(normalized, "counts")
    given = R["input"]
    assert counts[given["empty_cell"]].sum() == 0 and counts.loc[given["absent_gene"]].sum() == 0
    assert set(counts.loc[given["constant_gene"]].drop(given["empty_cell"])) == {2}
    assert (normalized.meta_data["type"] == "rare").sum() == 3


@pytest.mark.parametrize("name,options", [
    ("log_normalize", {}),
    ("clr_1", {"normalization_method": "CLR", "margin": 1}),
    ("clr_2", {"normalization_method": "CLR", "margin": 2}),
])
def test_normalize_data(normalized, name, options):
    obj = _copy(normalized)
    tc.normalize_data(obj, **options)
    _same(_layer(obj, "data"), CORE[name])


def test_percentage_feature_set(normalized):
    obj = _copy(normalized)
    tc.percentage_feature_set(obj, "1$", col_name="1")
    _same(obj.meta_data[["1"]], CORE["percentage"])


def test_normalize_data_of_a_dense_layer(normalized):
    """Dense counts, which only ``set_layer_data`` leaves dense, take their own way through."""
    obj = _copy(normalized)
    assay = obj.assays["RNA"]
    assay.set_layer_data("counts", _dense(assay.layer_data("counts")))
    tc.normalize_data(obj)
    assert isinstance(assay.layer_data("data"), np.ndarray)
    _same(_layer(obj, "data"), CORE["log_normalize"])


@pytest.mark.parametrize("method", ["vst", "mvp", "disp"])
def test_find_variable_features(normalized, method):
    obj = _copy(normalized)
    tc.find_variable_features(obj, selection_method=method, nfeatures=50)
    assert list(obj.assays["RNA"].variable_features) == CORE[f"variable_{method}"]


@pytest.mark.parametrize("name,options", [
    ("scale", {}), ("scale_centre_only", {"do_scale": False}), ("scale_no_centre", {"do_center": False}),
    ("scale_max", {"scale_max": 1.5}),
])
def test_scale_data(normalized, name, options):
    obj = _copy(normalized)
    tc.scale_data(obj, features=obj.assays["RNA"].features(), **options)
    _same(_layer(obj, "scale.data"), CORE[name])


def test_run_pca(reduced):
    pca, want = reduced.reductions["pca"], CORE["pca"]
    np.testing.assert_allclose(pca.stdev, want["stdev"], rtol=1e-9)
    rows = pd.Index(pca.cells()).get_indexer(want["embeddings"]["rows"])
    _same_columns_up_to_sign(pca.cell_embeddings[rows], want["embeddings"])
    assert list(pca.features()) == want["loadings"]["rows"]
    _same_columns_up_to_sign(pca.feature_loadings, want["loadings"])


def test_run_pca_leaves_out_a_gene_the_object_lacks(reduced):
    obj, want = _copy(reduced), CORE["pca_features"]
    with pytest.warns(RuntimeWarning, match="not_a_gene"):
        tc.run_pca(obj, features=want["features"], n_pcs=5)
    pca = obj.reductions["pca"]
    np.testing.assert_allclose(pca.stdev, want["stdev"], rtol=1e-9)
    rows = pd.Index(pca.cells()).get_indexer(want["embeddings"]["rows"])
    _same_columns_up_to_sign(pca.cell_embeddings[rows], want["embeddings"])


def _graph(obj):
    return pd.DataFrame(_dense(obj.graphs["RNA_snn"]), index=obj.cell_names(), columns=obj.cell_names())


def test_neighbors_on_chosen_dimensions_and_clusters(reduced):
    obj, want = _copy(reduced), CORE["neighbors"]
    tc.find_neighbors(obj, dims=[0, 2, 4], k_param=15)              # Seurat's dims = c(1, 3, 5)
    graph = _graph(obj)
    assert (graph.to_numpy() != 0).sum() == want["edges"]
    assert graph.to_numpy().sum() == pytest.approx(want["sum"], rel=1e-12)
    _same(graph, want["part"])
    tc.find_clusters(obj, resolution=[0.4, 1.2])
    for resolution, clusters in CORE["clusters"].items():
        assert list(obj.meta_data[f"RNA_snn_res.{resolution}"].astype(str)) == clusters


def test_neighbors_when_there_are_fewer_cells_than_neighbors(reduced):
    obj = reduced.subset(cells=reduced.cell_names()[:16])
    tc.find_neighbors(obj, dims=range(5))                           # k_param is 20
    _same(_graph(obj), CORE["neighbors_of_16_cells"])


@pytest.mark.parametrize("layer", ["data", "counts", "scale.data"])
def test_average_expression(reduced, layer):
    ours = tc.average_expression(reduced, group_by=["type", "batch"], layer=layer)
    assert list(ours.columns) == CORE[f"average_{layer}"]["columns"]
    _same(ours, CORE[f"average_{layer}"])


def test_average_expression_leaves_out_cells_without_a_label(reduced):
    ours = tc.average_expression(without_labels(reduced), group_by="type")
    assert list(ours.columns) == CORE["average_missing_labels"]["columns"]
    _same(ours, CORE["average_missing_labels"])


def test_aggregate_expression(reduced):
    _same(tc.aggregate_expression(reduced, group_by="type"), CORE["aggregate"])
    _same(_layer(tc.aggregate_expression(reduced, group_by="type", return_object=True), "data"),
          CORE["aggregate_normalized"])


def test_module_and_cell_cycle_scores(reduced):
    obj, genes = _copy(reduced), reduced.assays["RNA"].features()
    tc.add_module_score(obj, features=[genes[19:30]], ctrl=5, nbin=10)
    _same(obj.meta_data[["Cluster1"]], CORE["module_score"])
    tc.cell_cycle_scoring(obj, s_features=genes[19:32], g2m_features=genes[39:55], ctrl=5, nbin=10)
    _same(obj.meta_data[["S.Score", "G2M.Score"]], CORE["cell_cycle"])
    assert list(obj.meta_data["Phase"].astype(str)) == CORE["phase"]


def test_fetch_data_and_subset(reduced):
    asked, meta = CORE["fetch"]["columns"], reduced.meta_data
    _same(reduced.fetch_data(asked), CORE["fetch"])
    for name, part in (
        ("subset_idents", reduced.subset(idents=["Mono", "rare"])),
        ("subset_expression", reduced.subset(cells=list(
            meta.index[(meta["type"] != "Tc") & (meta["nCount_RNA"] > 60)]))),
    ):
        assert part.cell_names() == CORE[name]["rows"]
        _same(part.fetch_data(asked), CORE[name])
    tc.find_variable_features(part, nfeatures=30)
    assert list(part.assays["RNA"].variable_features) == CORE["subset_variable"]
