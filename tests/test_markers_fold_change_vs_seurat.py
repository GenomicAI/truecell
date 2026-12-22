"""find_markers' fold change and percentages against Seurat 6.0.1 (#176).

Seurat's ``FindMarkers`` takes ``avg_log2FC``, ``pct.1`` and ``pct.2`` from
``fc.slot`` ("data" by default) whichever layer it tests, and averages each group
as the recorded ``NormalizeData`` method says: log-normalised data un-logged
(``expm1``) first, CLR and RC data as they are, ``scale.data`` by its plain mean
(the column is then ``avg_diff``). truecell took all three from the tested layer,
always through ``expm1``.

On the transfer bundle's 510 cells, Tc against Mono, at Seurat's defaults:
log-normalised data tested on ``data``, ``counts`` and ``scale.data``; the fold
change from ``scale.data`` and from ``counts``; the negative-binomial test with
``slot = "scale.data"`` (it runs on counts, as Seurat's count-based tests do);
CLR and RC data; DESeq2 with ``only.pos`` (the fold-change filter, ``fc >= 0``,
decides which genes DESeq2 fits); and FindAllMarkers on the CLR data and on
``scale.data``. The ROC test's own ``avg_diff`` (#180) is checked on the
log-normalised, scaled and CLR layers.

Regenerate with:

    python tests/data/make_transfer_bundle.py
    Rscript tests/data/make_markers_fc_r_reference.R
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import truecell as tc
from truecell.io import read_10x

DATA = Path(__file__).parent / "data"
D = DATA / "transfer"
R = json.loads((DATA / "markers_fc_r_reference.json").read_text())


@pytest.fixture(scope="module")
def objects():
    counts, genes, cells = read_10x(D)
    meta = pd.read_csv(D / "metadata.csv", index_col=0).loc[cells]
    variable = R["variable_features"]

    def make(method, **kw):
        obj = tc.create_truecell_object(counts=counts, feature_names=genes,
                                        cell_names=cells, meta_data=meta)
        tc.normalize_data(obj, normalization_method=method, **kw)
        tc.scale_data(obj, features=variable)
        obj.idents = pd.Categorical(obj.meta_data["type"])
        return obj

    return {"lognormalize": make("LogNormalize"), "clr": make("CLR", margin=2),
            "rc": make("RC")}


def _call(run, objects):
    """The run as a truecell call, from the R arguments recorded with it."""
    params = R["runs"][run]["params"] or {}
    obj = objects[{"clr": "clr", "rc": "rc"}.get(run, "lognormalize")]
    kwargs = {}
    if "slot" in params:
        kwargs["layer"] = params["slot"]
    if "fc.slot" in params:
        kwargs["fc_layer"] = params["fc.slot"]
    if "features" in params:
        kwargs["features"] = list(params["features"])
    if "test.use" in params:
        kwargs["test_use"] = {"DESeq2": "deseq2"}.get(params["test.use"], params["test.use"])
    if "only.pos" in params:
        kwargs["only_pos"] = bool(params["only.pos"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return tc.find_markers(obj, "Tc", "Mono", **kwargs)


SINGLE = [r for r in R["runs"] if not r.startswith("all_")]


def test_the_reference_was_recorded_on_seurat_6_0_1():
    assert R["seurat_version"] == "6.0.1"
    assert R["normalization"] == {"lognormalize": "LogNormalize", "clr": "CLR", "rc": "RC"}


def test_truecell_records_the_same_normalisation(objects):
    from truecell.markers import _normalization_method

    recorded = {k: _normalization_method(o, "RNA") for k, o in objects.items()}
    assert recorded == R["normalization"]


@pytest.mark.parametrize("run", SINGLE)
def test_the_genes_and_the_fold_change_are_seurats(objects, run):
    ref = R["runs"][run]
    ours = _call(run, objects)
    assert ref["fc_name"] in ours.columns
    assert sorted(ours.index) == sorted(ref["genes"])
    theirs = pd.DataFrame({"fc": ref["fc"], "pct.1": ref["pct.1"], "pct.2": ref["pct.2"]},
                          index=ref["genes"]).loc[ours.index]
    np.testing.assert_allclose(ours[ref["fc_name"]], theirs["fc"], rtol=1e-9, atol=1e-11)
    np.testing.assert_array_equal(ours["pct.1"], theirs["pct.1"])
    np.testing.assert_array_equal(ours["pct.2"], theirs["pct.2"])


WILCOX = [r for r in SINGLE if "test.use" not in (R["runs"][r]["params"] or {})]


@pytest.mark.parametrize("run", SINGLE)
def test_the_bonferroni_n_is_seurats(objects, run):
    """p_val_adj multiplies by the genes of the layer tested: the 70 variable
    features of scale.data, and the 90 genes of counts for the negative
    binomial, whatever layer is asked for."""
    ref = R["runs"][run]
    ours = _call(run, objects)
    theirs = pd.DataFrame({"p": ref["p_val"], "adj": ref["p_val_adj"]},
                          index=ref["genes"]).loc[ours.index]
    small = (theirs["adj"] < 1) & (theirs["p"] > 0) & (ours["p_val_adj"] < 1) & (ours["p_val"] > 0)
    n_ours = (ours["p_val_adj"] / ours["p_val"])[small].round(6).unique()
    n_theirs = (theirs["adj"] / theirs["p"])[small].round(6).unique()
    assert len(n_theirs) == 1
    assert list(n_ours) == list(n_theirs)


@pytest.mark.parametrize("run", WILCOX)
def test_the_wilcoxon_p_values_are_seurats(objects, run):
    """Seurat runs the test through presto, whose p-values differ from base R's
    wilcox.test, which truecell follows, where values tie (#236): G044 is
    3.2180e-12 here, 3.2179e-12 in wilcox.test and 3.2296e-12 in presto, 0.36 %.
    RC data are Seurat's bit for bit (#237), and on them, as on CLR data, the
    p-values agree to 1e-11."""
    ref = R["runs"][run]
    ours = _call(run, objects)
    theirs = pd.Series(ref["p_val"], index=ref["genes"]).loc[ours.index]
    rtol = {"clr": 1e-11, "rc": 1e-11}.get(run, 5e-3)
    np.testing.assert_allclose(ours["p_val"], theirs, rtol=rtol, atol=0)


def test_the_negative_binomial_runs_on_counts_whatever_layer_is_asked(objects):
    """DEmethods_counts: Seurat tests counts for negbinom whatever `slot` says.
    truecell read counts but indexed them by the asked layer's rows, so with
    scale.data it tested other genes. The p-values against Seurat's glm.nb are
    #235; here they must be those of the same test asked on data."""
    on_scale = _call("negbinom_scale", objects)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        on_data = tc.find_markers(objects["lognormalize"], "Tc", "Mono", test_use="negbinom",
                                  features=list(R["runs"]["negbinom_scale"]["params"]["features"]))
    pd.testing.assert_frame_equal(on_scale.sort_index(), on_data.sort_index())


def test_clr_differs_from_the_log1p_formula(objects):
    """The case the issue was opened on: CLR data averaged through expm1 is
    several tenths of a log2 unit off."""
    ref = R["runs"]["clr"]
    ours = _call("clr", objects)
    theirs = pd.Series(ref["fc"], index=ref["genes"]).loc[ours.index]
    from truecell.markers import _group_means

    obj = objects["clr"]
    data = obj.get_assay().layer_data("data")
    cells = obj.cell_names()
    tc_cells = [i for i, c in enumerate(cells) if obj.meta_data.loc[c, "type"] == "Tc"]
    mono = [i for i, c in enumerate(cells) if obj.meta_data.loc[c, "type"] == "Mono"]
    rows = [obj.get_assay().features().index(g) for g in ours.index]
    as_log1p = (_group_means(data[:, tc_cells], "log1p") - _group_means(data[:, mono], "log1p"))[rows]
    assert np.abs(as_log1p - theirs.to_numpy()).max() > 0.2
    np.testing.assert_allclose(ours["avg_log2FC"], theirs, rtol=1e-9)


def test_find_all_markers_on_clr_data_is_seurats(objects):
    ref = R["runs"]["all_clr"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ours = tc.find_all_markers(objects["clr"])
    theirs = pd.DataFrame({"cluster": ref["cluster"], "gene": ref["gene"], "fc": ref["fc"],
                           "pct.1": ref["pct.1"], "pct.2": ref["pct.2"]})
    key = ["cluster", "gene"]
    merged = ours.reset_index(drop=True).merge(theirs, on=key, how="outer", indicator=True)
    assert (merged["_merge"] == "both").all()
    np.testing.assert_allclose(merged["avg_log2FC"], merged["fc"], rtol=1e-9)
    np.testing.assert_array_equal(merged["pct.1_x"], merged["pct.1_y"])


def test_deseq2_with_only_pos_fits_the_genes_seurat_fits(objects):
    """With only.pos Seurat's fold-change filter keeps fc >= 0 before DESeq2
    runs, so the genes it fits, and with them its size factors and dispersions,
    are those. truecell used to pass every gene, which put its p-values a median
    47 orders of magnitude from Seurat's. pydeseq2 is not R's DESeq2, so the
    p-values agree to a median 0.1 %, not to rounding."""
    pytest.importorskip("pydeseq2")
    ref = R["runs"]["deseq2_pos"]
    ours = _call("deseq2_pos", objects)
    theirs = pd.Series(ref["p_val"], index=ref["genes"]).loc[ours.index]
    ratio = np.abs(np.log10(ours["p_val"].to_numpy(float) / theirs.to_numpy(float)))
    assert np.median(ratio) < 0.01


def test_find_all_markers_on_clr_data_is_seurats_p_values_too(objects):
    ref = R["runs"]["all_clr"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ours = tc.find_all_markers(objects["clr"])
    theirs = pd.DataFrame({"cluster": ref["cluster"], "gene": ref["gene"], "p": ref["p_val"],
                           "pct.2": ref["pct.2"]})
    merged = ours.reset_index(drop=True).merge(theirs, on=["cluster", "gene"])
    assert len(merged) == len(ref["gene"])
    np.testing.assert_array_equal(merged["pct.2_x"], merged["pct.2_y"])
    # FindAllMarkers tests through presto (#236): 3 of the 142 differ, by 7e-6 at most.
    np.testing.assert_allclose(merged["p_val"], merged["p"], rtol=1e-4, atol=0)


def test_find_all_markers_on_scale_data_is_seurats(objects):
    """Seurat 6.0.1's FindAllMarkers goes through presto for the default test:
    it tests only the 70 genes scale.data holds, runs no fold-change filter on
    scale.data, and keeps logfc.threshold = 1 from removing every row. It does
    this without a word; truecell used to warn three times and filter."""
    ref = R["runs"]["all_scale"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        ours = tc.find_all_markers(objects["lognormalize"], layer="scale.data",
                                   logfc_threshold=1)
    theirs = pd.DataFrame({"cluster": ref["cluster"], "gene": ref["gene"], "fc": ref["fc"],
                           "p": ref["p_val"], "pct.1": ref["pct.1"], "pct.2": ref["pct.2"]})
    merged = ours.reset_index(drop=True).merge(theirs, on=["cluster", "gene"], how="outer",
                                               indicator=True)
    assert (merged["_merge"] == "both").all()
    np.testing.assert_allclose(merged["avg_log2FC"], merged["fc"], rtol=1e-9, atol=1e-11)
    np.testing.assert_array_equal(merged["pct.1_x"], merged["pct.1_y"])
    np.testing.assert_array_equal(merged["pct.2_x"], merged["pct.2_y"])
    np.testing.assert_allclose(merged["p_val"], merged["p"], rtol=1e-2, atol=0)   # presto, #236


@pytest.mark.parametrize("run", list(R["roc"]))
def test_the_roc_avg_diff_is_seurats(objects, run):
    """MarkerTest takes ``ExpMean``, log(mean(expm1(x)) + 1), of each group in the
    layer tested, scale.data and CLR data included. truecell took the plain mean
    of the values, which gave some genes the opposite sign."""
    ref = R["roc"][run]
    obj = objects["clr" if run == "clr" else "lognormalize"]
    kwargs = ({"layer": "scale.data", "features": R["variable_features"]}
              if run == "scale_data" else {})
    ours = tc.find_markers(obj, "Tc", "Mono", test_use="roc", **kwargs)
    theirs = pd.DataFrame({k: ref[k] for k in ("myAUC", "avg_diff", "avg_log2FC")},
                          index=ref["genes"])
    assert sorted(ours.index) == sorted(theirs.index)
    theirs = theirs.loc[ours.index]
    np.testing.assert_allclose(ours["avg_diff"], theirs["avg_diff"], rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(ours["avg_log2FC"], theirs["avg_log2FC"], rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(ours["myAUC"], theirs["myAUC"], atol=5.0001e-4)   # R rounds


def test_find_all_markers_carries_the_same_roc_avg_diff(objects):
    obj = objects["lognormalize"]
    every = tc.find_all_markers(obj, test_use="roc", return_thresh=None)
    one = tc.find_markers(obj, "Tc", test_use="roc")
    mine = every[every["cluster"] == "Tc"].set_index("gene")["avg_diff"].loc[one.index]
    np.testing.assert_array_equal(mine, one["avg_diff"])


def test_roc_on_large_counts_does_not_warn():
    """expm1 overflows past 709: R gives Inf for one group, NaN for both, silently."""
    import scipy.sparse as sp

    m = np.array([[800., 900, 1, 2, 3, 1], [800, 900, 1, 800, 3, 1]])
    obj = tc.create_truecell_object(sp.csc_matrix(m), feature_names=["one", "both"],
                                    cell_names=[f"c{i}" for i in range(6)])
    tc.normalize_data(obj)
    obj.idents = ["A"] * 3 + ["B"] * 3
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = tc.find_markers(obj, "A", test_use="roc", layer="counts",
                              min_pct=0, logfc_threshold=0)
    assert out.loc["one", "avg_diff"] == np.inf
    assert np.isnan(out.loc["both", "avg_diff"])
