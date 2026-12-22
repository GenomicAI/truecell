"""merge keeps the union (#189): the cases the Seurat comparison does not reach.

tests/test_merge_union_vs_seurat.py checks names, shapes and values against
Seurat 6.0.1 for v5 assays. These check the same rules on v3 assays, on-disk
layers, an assay the middle object lacks or only a later object has, the SCT
model tables under renamed cells, and the integration weight step, which
merges a reference and a query that may share barcodes.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.anchors import _pair_weight_embedding
from truecell.spatial.centroids import create_centroids
from truecell.spatial.fov import FOV
from truecell.spatial.segmentation import create_segmentation
from truecell.spatial.visium import VisiumV2


def _counts(n_genes, n_cells, seed):
    return sp.csc_matrix(np.random.default_rng(seed).poisson(1.5, (n_genes, n_cells)).astype(float))


def _obj(genes, cells, seed=0, **kwargs):
    return tc.create_truecell_object(_counts(len(genes), len(cells), seed),
                                     feature_names=list(genes), cell_names=list(cells), **kwargs)


def _dense(m):
    return m.toarray() if sp.issparse(m) else np.asarray(m)


@pytest.mark.parametrize("use_v5", [True, False])
def test_genes_are_the_union_and_zero_where_an_object_lacks_one(use_v5):
    a = _obj([f"g{i}" for i in range(6)], ["a0", "a1", "a2"], seed=1, use_v5=use_v5)
    b = _obj([f"g{i}" for i in range(3, 9)], ["b0", "b1"], seed=2, use_v5=use_v5)
    m = a.merge(b)
    rna = m.get_assay()
    assert list(rna.features()) == [f"g{i}" for i in range(9)]
    counts = _dense(rna.layer_data("counts"))
    np.testing.assert_array_equal(counts[:6, :3], _dense(a.get_assay().layer_data("counts")))
    np.testing.assert_array_equal(counts[3:, 3:], _dense(b.get_assay().layer_data("counts")))
    assert not counts[6:, :3].any() and not counts[:3, 3:].any()


@pytest.mark.parametrize("use_v5", [True, False])
def test_the_variable_features_are_the_last_objects_that_has_any(use_v5):
    """v5: the last object's that has any, as Seurat 6.0.1's merge. v3: none,
    as Seurat's merge.Assay keeps no variable features (checked in R)."""
    genes = [f"g{i}" for i in range(6)]
    a, b, c = (_obj(genes, [f"{p}{i}" for i in range(3)], seed=s, use_v5=use_v5)
               for p, s in (("a", 1), ("b", 2), ("c", 3)))
    a.get_assay().variable_features = ["g0", "g1"]
    b.get_assay().variable_features = ["g4", "g2"]
    assert tc.generics.variable_features(a.merge([b, c])) == (["g4", "g2"] if use_v5 else [])
    assert tc.generics.variable_features(b.merge(a)) == (["g0", "g1"] if use_v5 else [])


def test_no_variable_features_are_made_up_from_genes_an_object_lacks():
    """The flags are reindexed onto the union of genes; a missing flag read as
    True, so a merge of objects with no variable features reported some."""
    a = _obj([f"g{i}" for i in range(80)], [f"a{i}" for i in range(20)], seed=1)
    b = _obj([f"g{i}" for i in range(30, 110)], [f"b{i}" for i in range(15)], seed=2)
    for obj in (a, b):
        tc.normalize_data(obj)
        tc.find_variable_features(obj, nfeatures=10)
    a2 = a.subset(features=[g for g in a.get_assay().features()
                            if g not in tc.generics.variable_features(a)])
    b2 = b.subset(features=[g for g in b.get_assay().features()
                            if g not in tc.generics.variable_features(b)])
    assert tc.generics.variable_features(a2) == [] and tc.generics.variable_features(b2) == []
    m = a2.merge(b2)
    assert tc.generics.variable_features(m) == []
    assert m.get_assay().meta_data["highly_variable"].dtype == bool


def test_a_layer_not_every_object_has_is_dropped_and_made_again_by_the_next_step():
    """A normalised and scaled object merged with a raw one: Seurat keeps
    data.1 and scale.data.1; truecell drops them with a warning, since a layer
    over some cells broke normalize_data and scale_data on the merge, and those
    make them again over every cell, as Seurat's do."""
    genes = [f"g{i}" for i in range(80)]
    a = _obj(genes, [f"a{i}" for i in range(12)], seed=1)
    b = _obj(genes, [f"b{i}" for i in range(10)], seed=2)
    tc.normalize_data(a)
    tc.find_variable_features(a, nfeatures=10)
    tc.scale_data(a)
    with pytest.warns(UserWarning, match=r"\['data', 'scale.data'\] are not in every assay"):
        m = a.merge(b)
    assert list(m.get_assay().layers) == ["counts"]
    tc.normalize_data(m)
    tc.find_variable_features(m, nfeatures=10)
    tc.scale_data(m)
    assert m.get_assay().cells("data") == m.cell_names()
    expected = tc.create_truecell_object(m.get_assay().layer_data("counts"),
                                         feature_names=genes, cell_names=m.cell_names())
    tc.normalize_data(expected)
    np.testing.assert_allclose(_dense(m.get_assay().layer_data("data")),
                               _dense(expected.get_assay().layer_data("data")))
    assert _dense(m.get_assay().layer_data("scale.data")).shape == (10, 22)


@pytest.mark.parametrize("use_v5", [True, False])
def test_an_assay_merged_with_no_other_keeps_everything(use_v5):
    """Seurat keeps an assay only one object has whole: its scale.data and
    variable features too (checked in R for v3)."""
    genes = [f"g{i}" for i in range(10)]
    a = _obj(genes, [f"a{i}" for i in range(6)], seed=1, use_v5=use_v5)
    b = _obj(genes, [f"b{i}" for i in range(4)], seed=2, use_v5=use_v5)
    adt = _obj(["P1", "P2", "P3"], a.cell_names(), seed=3, use_v5=use_v5)
    tc.normalize_data(adt)
    adt.get_assay().variable_features = ["P1", "P3"]
    tc.scale_data(adt)
    a.assays["ADT"] = adt.get_assay()
    m = a.merge(b)
    merged = m.assays["ADT"]
    assert tc.generics.variable_features(m, assay="ADT") == ["P1", "P3"]
    assert merged.cells() == a.cell_names()
    layer = "scale.data" if use_v5 else "scale_data"
    np.testing.assert_array_equal(_dense(merged.layer_data(layer)),
                                  _dense(adt.get_assay().layer_data(layer)))


def test_sct_assays_keep_the_genes_every_object_scaled_and_no_variable_features():
    """merge.SCTAssay keeps the scale.data genes every object has (a residual
    is not 0 where a model did not scale a gene), leaves the merge without
    variable features, and renames a repeated model name with make.unique."""
    def sct(prefix, scaled, seed):
        genes = [f"g{i}" for i in range(10)]
        cells = [f"{prefix}{i}" for i in range(4)]
        counts = _counts(10, 4, seed)
        rng = np.random.default_rng(seed)
        assay = tc.Assay5(layers={"counts": counts, "data": counts.copy(),
                                  "scale.data": rng.normal(size=(len(scaled), 4))},
                          feature_names=genes, cell_names=cells,
                          layer_features={"scale.data": scaled},
                          misc={"SCTModel.list": {"model1": {
                              "cell_attributes": pd.DataFrame({"umi": 1.0}, index=cells)}}})
        assay.variable_features = list(scaled)
        return assay

    a, b = sct("a", ["g1", "g2", "g3", "g5"], 1), sct("b", ["g5", "g2", "g7"], 2)
    m = a.merge(b)
    assert m.features("scale.data") == ["g2", "g5"]
    sd = np.asarray(m.layer_data("scale.data"))
    np.testing.assert_array_equal(sd[:, :4], np.asarray(a.layer_data("scale.data"))[[1, 3]])
    np.testing.assert_array_equal(sd[:, 4:], np.asarray(b.layer_data("scale.data"))[[1, 0]])
    assert m.variable_features == []
    assert list(m.misc["SCTModel.list"]) == ["model1", "model1.1"]


def test_the_counts_keep_their_dtype_when_the_genes_differ():
    """10x h5 files store int32 counts; placing rows went through float64."""
    a = tc.Assay5(layers={"counts": sp.csc_matrix(np.arange(12, dtype=np.int32).reshape(4, 3))},
                  feature_names=["g0", "g1", "g2", "g3"], cell_names=["a0", "a1", "a2"])
    b = tc.Assay5(layers={"counts": sp.csc_matrix(np.ones((3, 2), dtype=np.int32))},
                  feature_names=["g2", "g4", "g0"], cell_names=["b0", "b1"])
    m = a.merge(b)
    assert m.layer_data("counts").dtype == np.int32
    np.testing.assert_array_equal(_dense(m.layer_data("counts"))[:, 3:],
                                  [[1, 1], [0, 0], [1, 1], [0, 0], [1, 1]])


def test_the_identity_levels_are_each_objects_in_turn():
    """Seurat's merge unions the levels in order; sorting put "10" before "2"."""
    a = _obj(["g0", "g1"], ["a0", "a1", "a2"], seed=1)
    b = _obj(["g0", "g1"], ["b0", "b1"], seed=2)
    a.idents = pd.Categorical(["2", "10", "2"], categories=["2", "10"])
    b.idents = pd.Categorical(["3", "1"], categories=["3", "1"])
    m = a.merge(b)
    assert list(m.idents.categories) == ["2", "10", "3", "1"]
    assert list(m.idents) == ["2", "10", "2", "3", "1"]


def test_an_assay_a_later_or_middle_object_lacks_covers_the_cells_that_have_it():
    genes = [f"g{i}" for i in range(5)]
    a, b, c = (_obj(genes, [f"{p}{i}" for i in range(3)], seed=s) for p, s in (("a", 1), ("b", 2), ("c", 3)))
    for obj, seed in ((a, 4), (c, 5)):
        obj.assays["ADT"] = tc.create_assay5_object(
            counts=_counts(2, 3, seed), feature_names=["P1", "P2"], cell_names=obj.cell_names())
    b.assays["HTO"] = tc.create_assay5_object(
        counts=_counts(2, 3, 6), feature_names=["H1", "H2"], cell_names=b.cell_names())
    m = a.merge([b, c])
    assert list(m.assays) == ["RNA", "ADT", "HTO"]
    assert m.active_assay == "RNA"
    assert m.assays["ADT"].cells() == a.cell_names() + c.cell_names()
    assert m.assays["HTO"].cells() == b.cell_names()
    np.testing.assert_array_equal(_dense(m.assays["HTO"].layer_data("counts")),
                                  _dense(b.assays["HTO"].layer_data("counts")))


def test_on_disk_layers_merge_like_in_memory_ones(tmp_path):
    genes = [f"g{i}" for i in range(6)]
    a = _obj(genes, ["a0", "a1", "a2"], seed=1)
    b = _obj(genes[2:], ["b0", "b1"], seed=2)
    lazy = tc.write_lazy_matrix(a.get_assay().layers["counts"], tmp_path / "a")
    on_disk = _obj(genes, ["a0", "a1", "a2"], seed=1)
    on_disk.get_assay().layers["counts"] = lazy
    np.testing.assert_array_equal(
        _dense(on_disk.merge(b).get_assay().layer_data("counts")),
        _dense(a.merge(b).get_assay().layer_data("counts")))


def test_sct_model_cells_follow_the_renamed_cells():
    genes = [f"g{i}" for i in range(5)]
    a, b = _obj(genes, ["x0", "x1"], seed=1), _obj(genes, ["x0", "x1"], seed=2)
    for obj in (a, b):
        obj.get_assay().misc["SCTModel.list"] = {
            "model1": {"cell_attributes": pd.DataFrame({"umi": [1.0, 2.0]}, index=obj.cell_names())}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = a.merge(b)
    models = m.get_assay().misc["SCTModel.list"]
    assert [list(v["cell_attributes"].index) for v in models.values()] == \
        [["x0_1", "x1_1"], ["x0_2", "x1_2"]]
    assert m.cell_names() == ["x0_1", "x1_1", "x0_2", "x1_2"]


def test_add_cell_ids_and_repeated_names_together():
    """Seurat applies add.cell.ids first, then renames whatever still repeats."""
    genes = [f"g{i}" for i in range(4)]
    a, b = _obj(genes, ["x0", "x1"], seed=1), _obj(genes, ["x0", "x1"], seed=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                  # distinct after the prefix
        assert a.merge(b, add_cell_ids=["p", "q"]).cell_names() == ["p_x0", "p_x1", "q_x0", "q_x1"]
    with pytest.warns(UserWarning, match="Renaming to enforce unique cell names"):
        m = a.merge(b, add_cell_ids=["p", "p"])
    assert m.cell_names() == ["p_x0_1", "p_x1_1", "p_x0_2", "p_x1_2"]


def test_the_weight_embedding_does_not_depend_on_shared_barcodes():
    """integrate_data merges reference and query for the weight PCA; a barcode
    both use must not change, or break, the query's rows."""
    genes = [f"g{i}" for i in range(40)]
    ref = _obj(genes, [f"c{i}" for i in range(30)], seed=1)
    query = _obj(genes, [f"q{i}" for i in range(20)], seed=2)
    twin = _obj(genes, [f"c{i}" for i in range(20)], seed=2)   # same counts, ref's names
    for o in (ref, query, twin):
        tc.normalize_data(o)
    features = genes[:30]
    np.testing.assert_allclose(
        _pair_weight_embedding(ref, twin, features, dims=5, seed=0),
        _pair_weight_embedding(ref, query, features, dims=5, seed=0), rtol=1e-10, atol=1e-12)


def test_an_assay_merged_with_no_other_gains_nothing_and_stays_joinable():
    """Rebuilt layer by layer, it forgot which layers were split from which,
    so join_layers did nothing, and it gained a highly_variable column."""
    genes = [f"g{i}" for i in range(10)]
    a, b = _obj(genes, [f"a{i}" for i in range(6)]), _obj(genes, [f"b{i}" for i in range(4)])
    whole = _obj(["P1", "P2", "P3"], a.cell_names(), seed=3).get_assay()
    adt = whole.split_layers(["s1", "s1", "s1", "s2", "s2", "s2"])
    a.assays["ADT"] = adt
    merged = a.merge(b).assays["ADT"]
    assert list(merged.layers) == list(adt.layers) == ["counts.s1", "counts.s2"]
    assert "highly_variable" not in merged.meta_data.columns
    joined = merged.join_layers()
    assert list(joined.layers) == ["counts"]
    np.testing.assert_array_equal(_dense(joined.layer_data("counts")),
                                  _dense(whole.layer_data("counts")))


def test_changing_a_merge_does_not_change_the_object_an_assay_came_from():
    genes = [f"g{i}" for i in range(10)]
    a, b = _obj(genes, [f"a{i}" for i in range(6)]), _obj(genes, [f"b{i}" for i in range(4)])
    adt = _obj(["P1", "P2", "P3"], a.cell_names(), seed=3).get_assay()
    adt.variable_features = ["P1"]
    a.assays["ADT"] = adt
    before = _dense(adt.layer_data("counts")).copy()
    merged = a.merge(b).assays["ADT"]
    merged.layers["counts"].data[:] = -1
    merged.meta_data["mine"] = 1
    merged.variable_features = ["P2", "P3"]
    np.testing.assert_array_equal(_dense(adt.layer_data("counts")), before)
    assert "mine" not in adt.meta_data.columns
    assert adt.variable_features == ["P1"]


def _warned_files(call, match):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [w.filename for w in caught if match in str(w.message)]


def test_merge_warnings_point_at_the_callers_line():
    """However deep the merge is: a line inside truecell helps nobody."""
    genes = [f"g{i}" for i in range(40)]
    a = _obj(genes, [f"c{i}" for i in range(30)], seed=1)
    b = _obj(genes, [f"c{i}" for i in range(30)], seed=2)
    for o in (a, b):
        tc.normalize_data(o)
        tc.find_variable_features(o, nfeatures=30)
    tc.scale_data(a)
    dropped, repeated = "are not in every assay", "cell names are duplicated"
    assert _warned_files(lambda: a.merge(b), dropped) == [__file__]
    assert _warned_files(lambda: a.merge(b), repeated) == [__file__]
    x, y = a.get_assay(), b.get_assay()
    assert _warned_files(lambda: x.merge(y, add_cell_ids=["x", "y"]), dropped) == [__file__]
    anchors = tc.find_integration_anchors([a, b], dims=5, anchor_features=genes[:30],
                                          k_filter=10, k_score=10)
    assert _warned_files(lambda: tc.integrate_data(anchors, k_weight=10), dropped) == [__file__]
    assert _warned_files(lambda: tc.integrate_data(anchors, k_weight=10), repeated) == [__file__]


def test_the_weight_embedding_does_not_warn_about_a_layer_it_makes_again():
    """integrate_data's weight step scales the pair itself, so a scale.data
    only one object has is nothing to tell the user about."""
    genes = [f"g{i}" for i in range(40)]
    ref = _obj(genes, [f"c{i}" for i in range(30)], seed=1)
    query = _obj(genes, [f"q{i}" for i in range(20)], seed=2)
    for o in (ref, query):
        tc.normalize_data(o)
    want = _pair_weight_embedding(ref, query, genes[:30], dims=5, seed=0)
    tc.scale_data(ref, features=genes)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        got = _pair_weight_embedding(ref, query, genes[:30], dims=5, seed=0)
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12)


def test_merge_renames_the_cells_only_an_images_outlines_hold():
    """A segmentation may hold cells the centroids do not; they are prefixed
    too, or the outline would no longer belong to a cell of the merge."""
    genes = [f"g{i}" for i in range(10)]
    a, b = _obj(genes, [f"c{i}" for i in range(6)]), _obj(genes, [f"d{i}" for i in range(4)])
    points = pd.DataFrame({"x": np.arange(6.0), "y": np.arange(6.0), "cell": a.cell_names()})
    ring = pd.concat([points.assign(x=points.x + dx, y=points.y + dy)
                      for dx, dy in ((0, 0), (0.4, 0), (0.4, 0.4))], ignore_index=True)
    a.images["fov"] = FOV(boundaries={"centroids": create_centroids(points.iloc[:4]),
                                      "segmentation": create_segmentation(ring)})
    fov = a.merge(b, add_cell_ids=["x", "y"]).images["fov"]
    assert fov.boundaries["centroids"].cells() == [f"x_c{i}" for i in range(4)]
    assert sorted(fov.boundaries["segmentation"].cells()) == [f"x_c{i}" for i in range(6)]


def test_dense_layers_are_zero_where_an_assay_lacks_a_gene():
    a = tc.Assay5(layers={"scale.data": np.full((3, 2), 7.0)}, feature_names=["g0", "g1", "g2"],
                  cell_names=["a0", "a1"])
    b = tc.Assay5(layers={"scale.data": np.full((2, 2), 9.0)}, feature_names=["g2", "g3"],
                  cell_names=["b0", "b1"])
    merged = a.merge(b)
    np.testing.assert_array_equal(_dense(merged.layer_data("scale.data")), [
        [7.0, 7.0, 0.0, 0.0],
        [7.0, 7.0, 0.0, 0.0],
        [7.0, 7.0, 9.0, 9.0],
        [0.0, 0.0, 9.0, 9.0]])


def test_renaming_or_subsetting_a_fov_keeps_its_default_boundary():
    """Seurat's RenameCells, subset and merge leave DefaultBoundary alone (#249).

    SeuratObject 5.4.0 on a FOV of centroids and a segmentation, with
    ``DefaultBoundary(fov) <- "segmentation"``: ``DefaultBoundary`` of
    ``RenameCells(fov, ...)``, ``subset(fov, cells = ...)`` and of the image in
    ``merge(a, b, add.cell.ids = c("x", "y"))`` is "segmentation" each time.
    """
    genes = [f"g{i}" for i in range(10)]
    a, b = _obj(genes, [f"c{i}" for i in range(6)]), _obj(genes, [f"d{i}" for i in range(4)])
    points = pd.DataFrame({"x": np.arange(6.0), "y": np.arange(6.0), "cell": a.cell_names()})
    ring = pd.concat([points.assign(x=points.x + dx, y=points.y + dy)
                      for dx, dy in ((0, 0), (0.4, 0), (0.4, 0.4))], ignore_index=True)
    fov = FOV(boundaries={"centroids": create_centroids(points),
                          "segmentation": create_segmentation(ring)})
    fov.set_default_boundary("segmentation")
    renamed = fov.rename_cells([f"x_c{i}" for i in range(6)])
    assert renamed.default_boundary() == "segmentation"
    assert fov.crop((0.0, 2.0), (0.0, 2.0)).default_boundary() == "segmentation"
    assert fov.subset(["c0", "c1"]).default_boundary() == "segmentation"
    a.images["fov"] = fov
    assert a.merge(b, add_cell_ids=["x", "y"]).images["fov"].default_boundary() == "segmentation"
    assert a.merge(a).images["fov"].default_boundary() == "segmentation"
    # A VisiumV2 wraps the FOV it is built from, and has no methods of its own in R.
    visium = VisiumV2.from_fov(fov)
    assert visium.default_boundary() == "segmentation"
    assert visium.rename_cells([f"x_c{i}" for i in range(6)]).default_boundary() == "segmentation"
    assert visium.subset(["c0", "c1"]).default_boundary() == "segmentation"
    assert visium.crop((0.0, 2.0), (0.0, 2.0)).default_boundary() == "segmentation"
