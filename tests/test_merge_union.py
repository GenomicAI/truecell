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
    genes = [f"g{i}" for i in range(6)]
    a, b, c = (_obj(genes, [f"{p}{i}" for i in range(3)], seed=s, use_v5=use_v5)
               for p, s in (("a", 1), ("b", 2), ("c", 3)))
    a.get_assay().variable_features = ["g0", "g1"]
    b.get_assay().variable_features = ["g4", "g2"]
    assert tc.generics.variable_features(a.merge([b, c])) == ["g4", "g2"]
    assert tc.generics.variable_features(b.merge(a)) == ["g0", "g1"]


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
