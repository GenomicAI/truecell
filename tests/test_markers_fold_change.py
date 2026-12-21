"""find_markers' fold-change layer and averaging, unit by unit (#176).

The comparison with Seurat is tests/test_markers_fold_change_vs_seurat.py; these
pin the rules case by case on small planted data.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.markers import _fold_change_mean


def _toy(n_cells=300, n_genes=120, seed=0, boost=4.0):
    """Counts with three planted cell types (A, B, C), 40 marker genes each
    (``boost`` times their mean in their own type; 1 plants none)."""
    rng = np.random.default_rng(seed)
    kind = np.arange(n_cells) % 3
    mean = np.random.default_rng(1).gamma(0.6, 1.2, n_genes) + 0.05
    mean = mean[:, None] * np.where(np.arange(n_genes)[:, None] // 40 == kind, boost, 1.0)
    obj = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(mean).astype(float)),
        feature_names=[f"g{i}" for i in range(n_genes)],
        cell_names=[f"c{i}" for i in range(n_cells)])
    obj.idents = pd.Categorical(np.array(["A", "B", "C"])[kind])
    return obj


def _standard(obj, nfeatures=60):
    tc.normalize_data(obj)
    tc.find_variable_features(obj, nfeatures=nfeatures)
    tc.scale_data(obj)
    return obj


def _dense(m):
    return np.asarray(m.todense() if sp.issparse(m) else m, dtype=float)


def _group(obj, label):
    return np.flatnonzero(np.asarray(obj.idents.astype(str)) == label)


def test_the_issues_clr_example_follows_seurats_formula():
    """The issue's reproduction: CLR protein data, averaged without expm1."""
    rng = np.random.default_rng(0)
    counts = rng.poisson(np.where(np.arange(6)[:, None] == 0, [[30] * 100 + [8] * 100], 10))
    adt = tc.create_truecell_object(sp.csc_matrix(counts.astype(float)),
                                    feature_names=[f"P{i}" for i in range(6)],
                                    cell_names=[f"c{i}" for i in range(200)])
    adt.idents = pd.Categorical(["x"] * 100 + ["y"] * 100)
    tc.normalize_data(adt, normalization_method="CLR", margin=2)
    fc = tc.find_markers(adt, "x", "y", logfc_threshold=0, min_pct=0)["avg_log2FC"]
    d = _dense(adt.get_assay().layer_data("data"))
    seurat = np.log2((d[:, :100].sum(1) + 1) / 100) - np.log2((d[:, 100:].sum(1) + 1) / 100)
    np.testing.assert_allclose(fc.reindex([f"P{i}" for i in range(6)]), seurat, rtol=1e-12)
    assert abs(fc["P0"] - 1.078) < 5e-4          # 1.605 before, through expm1


@pytest.mark.parametrize("layer", [None, "data", "counts", "scale.data"])
def test_the_fold_change_and_percentages_come_from_data_whatever_is_tested(layer):
    obj = _standard(_toy())
    genes = list(obj.get_assay().variable_features)
    on_data = tc.find_markers(obj, "A", "B", features=genes, logfc_threshold=0, min_pct=0)
    other = tc.find_markers(obj, "A", "B", layer=layer, features=genes, logfc_threshold=0,
                            min_pct=0)
    assert sorted(other.index) == sorted(on_data.index)
    pd.testing.assert_frame_equal(other.loc[on_data.index, ["avg_log2FC", "pct.1", "pct.2"]],
                                  on_data[["avg_log2FC", "pct.1", "pct.2"]])
    if layer == "counts":
        assert not np.allclose(other.loc[on_data.index, "p_val"], on_data["p_val"])


def test_a_tested_layer_without_every_gene_tests_the_ones_it_holds_and_says_so():
    obj = _standard(_toy(), nfeatures=60)
    scaled = set(obj.get_assay().variable_features)
    with pytest.warns(UserWarning, match=r"not in the 'scale.data' layer tested .*Seurat stops") as w:
        out = tc.find_markers(obj, "A", "B", layer="scale.data", logfc_threshold=0, min_pct=0)
    assert set(out.index) <= scaled and len(out) > 0
    assert w[0].filename == __file__
    # Bonferroni over the layer's genes, as Seurat's: the 60 scaled ones.
    small = out["p_val_adj"] < 1
    np.testing.assert_allclose((out["p_val_adj"] / out["p_val"])[small], 60)


def test_fc_layer_scale_data_gives_avg_diff_the_difference_of_the_means():
    obj = _standard(_toy())
    genes = list(obj.get_assay().variable_features)
    out = tc.find_markers(obj, "A", "B", fc_layer="scale.data", features=genes,
                          logfc_threshold=0, min_pct=0)
    assert "avg_diff" in out.columns and "avg_log2FC" not in out.columns
    assay = obj.get_assay()
    scaled = _dense(assay.layer_data("scale.data"))
    rows = [list(assay.features("scale.data")).index(g) for g in out.index]
    a, b = _group(obj, "A"), _group(obj, "B")
    expected = scaled[rows][:, a].mean(1) - scaled[rows][:, b].mean(1)
    np.testing.assert_allclose(out["avg_diff"], expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(out["pct.1"], np.round((scaled[rows][:, a] > 0).mean(1), 3))


def test_fc_layer_counts_is_not_unlogged():
    obj = _standard(_toy())
    out = tc.find_markers(obj, "A", "B", fc_layer="counts", logfc_threshold=0, min_pct=0)
    counts = _dense(obj.get_assay().layer_data("counts"))
    rows = [obj.get_assay().features().index(g) for g in out.index]
    a, b = _group(obj, "A"), _group(obj, "B")
    expected = (np.log2((counts[rows][:, a].sum(1) + 1) / len(a))
                - np.log2((counts[rows][:, b].sum(1) + 1) / len(b)))
    np.testing.assert_allclose(out["avg_log2FC"], expected, rtol=1e-12)


def test_the_latest_normalisation_is_the_one_that_counts():
    """Re-running NormalizeData replaces Seurat's record; truecell appends, so
    the latest entry wins."""
    obj = _toy()
    tc.normalize_data(obj, normalization_method="CLR", margin=2)
    tc.normalize_data(obj)
    out = tc.find_markers(obj, "A", "B", logfc_threshold=0, min_pct=0)
    data = obj.get_assay().layer_data("data")
    rows = [obj.get_assay().features().index(g) for g in out.index]
    a, b = _group(obj, "A"), _group(obj, "B")
    d = _dense(data)
    expected = (np.log2((np.expm1(d[rows][:, a]).sum(1) + 1) / len(a))
                - np.log2((np.expm1(d[rows][:, b]).sum(1) + 1) / len(b)))
    np.testing.assert_allclose(out["avg_log2FC"], expected, rtol=1e-12)


@pytest.mark.parametrize(("fc_layer", "norm", "expected"), [
    ("data", None, "log1p"), ("data", "LogNormalize", "log1p"), ("data", "CLR", "plain"),
    ("data", "RC", "plain"), ("counts", None, "plain"), ("counts", "LogNormalize", "plain"),
    ("scale.data", None, "mean"), ("scale.data", "LogNormalize", "mean"),
    ("scale.data", "CLR", "plain"), ("other", None, "log1p"), ("other", "LogNormalize", "plain"),
])
def test_the_mean_follows_seurats_foldchange_rule(fc_layer, norm, expected):
    """FoldChange.Assay, Seurat 6.0.1, branch by branch."""
    assert _fold_change_mean(fc_layer, norm) == expected


def test_a_nan_fold_change_is_filtered_out_even_at_threshold_0():
    """CLR data's scale.data averaged without un-logging (Seurat's rule for any
    method but LogNormalize) can take the log of a negative sum. Seurat's
    `abs(fc) >= logfc.threshold` is NA there and `which()` drops the gene. With
    no planted types, some genes' sums stay above -1 in both groups."""
    obj = _toy(boost=1.0)
    tc.normalize_data(obj, normalization_method="CLR", margin=2)
    tc.scale_data(obj, features=obj.get_assay().features())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = tc.find_markers(obj, "A", "B", fc_layer="scale.data", logfc_threshold=0,
                              min_pct=0)
    assert len(out) > 0
    assert np.isfinite(out["avg_diff"].to_numpy(float)).all()
    scaled = _dense(obj.get_assay().layer_data("scale.data"))
    a, b = _group(obj, "A"), _group(obj, "B")
    finite = (scaled[:, a].sum(1) > -1) & (scaled[:, b].sum(1) > -1)
    assert 0 < finite.sum() < len(finite)
    names = np.asarray(obj.get_assay().features("scale.data"))
    assert set(out.index) <= set(names[finite])


def test_an_fc_layer_the_assay_lacks_is_refused():
    obj = _toy()
    tc.normalize_data(obj)
    with pytest.raises(ValueError, match=r"fc_layer='scale.data' is not a layer"):
        tc.find_markers(obj, "A", "B", fc_layer="scale.data")


def test_roc_with_avg_diff_as_the_fold_change_is_refused():
    obj = _standard(_toy())
    with pytest.raises(ValueError, match="two 'avg_diff' columns"):
        tc.find_markers(obj, "A", "B", test_use="roc", fc_layer="scale.data")


@pytest.mark.parametrize("call", ["find_all_markers", "find_conserved_markers"])
@pytest.mark.parametrize("kwargs, message", [
    ({"fc_layer": "nonexistent"}, "is not a layer"),
    ({"test_use": "roc", "fc_layer": "scale.data"}, "two 'avg_diff' columns"),
])
def test_the_callers_refuse_the_same_arguments_once(call, kwargs, message, capsys):
    """They used to catch the error cluster by cluster, print it, and return an
    empty table (find_all_markers) or a misleading 'no level yielded markers'."""
    obj = _standard(_toy())
    obj.meta_data["half"] = np.where(np.arange(len(obj.cell_names())) < 150, "h1", "h2")
    extra = {"ident_1": "A", "grouping_var": "half"} if call == "find_conserved_markers" else {}
    with pytest.raises(ValueError, match=message):
        getattr(tc, call)(obj, **extra, **kwargs)
    assert "failed" not in capsys.readouterr().out


def test_find_all_markers_and_find_conserved_markers_pass_fc_layer_on():
    obj = _standard(_toy())
    genes = list(obj.get_assay().variable_features)
    every = tc.find_all_markers(obj, fc_layer="scale.data", return_thresh=None)
    assert "avg_diff" in every.columns and "avg_log2FC" not in every.columns
    one = tc.find_markers(obj, "A", fc_layer="scale.data")
    mine = every[every["cluster"] == "A"].set_index("gene")
    pd.testing.assert_series_equal(mine["avg_diff"], one["avg_diff"], check_names=False)
    obj.meta_data["half"] = np.where(np.arange(len(obj.cell_names())) < 150, "h1", "h2")
    conserved = tc.find_conserved_markers(obj, "A", grouping_var="half", ident_2="B",
                                          fc_layer="scale.data", features=genes)
    assert {"h1_avg_diff", "h2_avg_diff"} <= set(conserved.columns)
