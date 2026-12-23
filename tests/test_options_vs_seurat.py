"""Options that no test used to set, each against Seurat 6.0.1.

An option can be ignored for a long time without a sign: `batch_size` was, and every test of
its function passed, because none of them set it. Each case below sets one option to a value
that changes Seurat's answer, so none can pass without using it. The panel is
made up: 80 genes, 160 cells in four types.

Regenerate with:

    Rscript tests/data/make_options_r_reference.R
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.dimreduc import DimReduc
from truecell.jackstraw import JackStrawData

R = json.loads((Path(__file__).parent / "data" / "options_r_reference.json").read_text())
SEURAT = R["results"]
GENES = [f"g{i:02d}" for i in range(1, 81)]
CELLS = [f"c{i:03d}" for i in range(1, 161)]
TYPES = np.repeat(["t1", "t2", "t3", "t4"], 40)


def _object():
    obj = tc.create_truecell_object(sp.csc_matrix(np.array(R["counts"], float)),
                                    feature_names=GENES, cell_names=CELLS)
    obj.meta_data["type"] = TYPES
    obj.idents = list(TYPES)
    tc.normalize_data(obj)
    obj.reductions["space"] = DimReduc(np.array(R["space"]), CELLS, key="S_", assay_used="RNA")
    return obj


@pytest.fixture(scope="module")
def obj():
    """For functions that only read it."""
    return _object()


@pytest.fixture(scope="module")
def tagged(obj):
    tags = tc.create_assay5_object(counts=sp.csc_matrix(np.array(R["tags"], float)),
                                   feature_names=[f"Tag{x}" for x in "ABCDE"], cell_names=CELLS)
    out = obj.subset(cells=CELLS)
    out.assays["HTO"] = tags
    tc.normalize_data(out, assay="HTO", normalization_method="CLR")
    return out


def _numbers(values):
    """R's NA and Inf, which jsonlite writes as text among numbers."""
    return np.array([np.nan if v in (None, "NA") else v for v in values], dtype=float)


@pytest.mark.parametrize("group", ["bins", "hto", "multiseq", "jackstraw", "leverage", "sct",
                                   "cycle", "fvf_nfeatures"])
def test_each_option_changes_seurats_answer(group):
    answers = {k: v for k, v in SEURAT[group].items() if k != "p"}
    if group == "sct":
        assert answers["seed"] != answers["n_cells"]       # the seed draws those cells
    assert all(answers[k] != answers["default"] for k in answers if k != "default")
    if group == "multiseq":
        assert answers["maxiter"] != answers["five_rounds"]


def test_reference_was_recorded_on_seurat_6_0_1():
    assert R["versions"]["Seurat"] == "6.0.1"


def test_scale_data_scale_max():
    obj = _object()
    tc.scale_data(obj, features=GENES, scale_max=1.2)
    ours = obj.get_assay().layer_data("scale.data").toarray()
    np.testing.assert_allclose(ours[:4], SEURAT["scale_max"], rtol=1e-12)
    assert ours.max() == 1.2


@pytest.mark.parametrize("case, options", [
    ("default", {}), ("num_bin", {"num_bin": 7}),
    ("equal_frequency", {"num_bin": 9, "binning_method": "equal_frequency"})])
def test_find_variable_features_bins(case, options):
    obj = _object()
    tc.find_variable_features(obj, selection_method="mean.var.plot",
                              dispersion_cutoff=(0.4, np.inf), **options)
    scaled = tc.hvf_info(obj)["mvp.dispersion.scaled"].to_numpy()
    np.testing.assert_allclose(scaled, _numbers(SEURAT["bins"][case]["scaled"]), rtol=1e-10)
    assert obj.get_assay().variable_features == SEURAT["bins"][case]["chosen"]


def test_find_neighbors_prune_snn():
    obj = _object()
    tc.find_neighbors(obj, reduction="space", dims=range(4), k_param=10, prune_snn=0.3)
    snn, r = obj.graphs["RNA_snn"].tocsr(), SEURAT["prune_snn"]
    assert snn.nnz == r["edges"]
    assert snn.sum() == pytest.approx(r["sum"], rel=1e-12)
    np.testing.assert_allclose(snn[0].toarray()[0], r["row"], atol=1e-12)


@pytest.mark.parametrize("case, options", [
    ("min_pct", {"min_pct": 0.9, "logfc_threshold": 0}),
    ("logfc_threshold", {"logfc_threshold": 1}),
    ("max_cells", {"max_cells_per_ident": 15}),
    ("random_seed", {"max_cells_per_ident": 15, "random_seed": 7})])
def test_find_all_markers(obj, case, options):
    ours, r = tc.find_all_markers(obj, return_thresh=1.1, **options), SEURAT["all_markers"][case]
    assert list(ours["cluster"].astype(str)) == r["cluster"]
    assert list(ours["gene"]) == r["gene"]
    np.testing.assert_allclose(ours["p_val"], r["p_val"], rtol=1e-10)
    np.testing.assert_allclose(ours["avg_log2FC"], r["avg_log2FC"], atol=1e-10)


def test_find_markers_random_seed(obj):
    ours = tc.find_markers(obj, "t1", "t2", max_cells_per_ident=15, random_seed=7)
    r = SEURAT["markers_random_seed"]
    assert list(ours.index) == r["gene"]
    np.testing.assert_allclose(ours["p_val"], r["p_val"], rtol=1e-10)
    other = tc.find_markers(obj, "t1", "t2", max_cells_per_ident=15)
    assert list(other["p_val"]) != list(ours["p_val"])


@pytest.mark.parametrize("case, options", [
    ("default", {}), ("positive_quantile", {"positive_quantile": 0.8}), ("init", {"init": 3}),
    ("nsamples", {"nsamples": 1})])
def test_hto_demux(tagged, case, options):
    out = tc.hto_demux(tagged.subset(cells=CELLS), **options)
    assert list(out.meta_data["HTO_classification"]) == SEURAT["hto"][case]


@pytest.mark.parametrize("case, options", [
    ("default", {}), ("quantile", {"quantile": 0.4}),
    ("maxiter", {"autothresh": True, "maxiter": 1}), ("five_rounds", {"autothresh": True})])
def test_multiseq_demux(tagged, case, options):
    out = tc.multiseq_demux(tagged.subset(cells=CELLS), **options)
    assert list(out.meta_data["MULTI_ID"].astype(str)) == SEURAT["multiseq"][case]


@pytest.mark.parametrize("case, options", [("default", {}), ("score_thresh", {"score_thresh": 0.05})])
def test_score_jackstraw(obj, case, options):
    r = SEURAT["jackstraw"]
    out = obj.subset(cells=CELLS)
    # Under another name, with nothing called "pca" to fall back on.
    out.reductions["mine"] = DimReduc(np.array(R["space"])[:, :3], CELLS, key="M_",
                                      assay_used="RNA")
    out.reductions["mine"].jackstraw = JackStrawData(empirical_p_values=np.array(r["p"]))
    ours = tc.score_jackstraw(out, reduction="mine", dims=3, **options)
    np.testing.assert_allclose(ours, r[case], rtol=1e-10)


@pytest.mark.parametrize("case, options", [
    ("default", {}), ("eps", {"eps": 0.9}), ("ndims", {"ndims": 120}), ("seed", {"seed": 5})])
def test_leverage_score(obj, case, options):
    ours = tc.leverage_score(obj, nsketch=100, features=GENES[:40], **options)
    np.testing.assert_allclose(ours, SEURAT["leverage"][case], rtol=1e-10)


@pytest.mark.parametrize("case, options", [
    ("default", {}), ("n_cells", {"n_cells": 90}), ("seed", {"n_cells": 90, "seed": 5}),
    ("n_genes", {"n_genes": 45}), ("bw_adjust", {"bw_adjust": 1.2})])
def test_sctransform(case, options):
    obj = _object()
    tc.sctransform(obj, min_cells=0, **options)
    model = obj.assays["SCT"].misc["SCTModel.list"]["model1"]["feature_attributes"].loc[GENES]
    r = SEURAT["sct"][case]
    np.testing.assert_allclose(model["theta"], _numbers(r["theta"]), rtol=1e-8)
    np.testing.assert_allclose(model["(Intercept)"], _numbers(r["intercept"]), rtol=1e-8)


@pytest.mark.parametrize("case, options", [
    ("default", {}), ("seed", {"seed": 5}), ("set_ident", {"set_ident": True})])
def test_cell_cycle_scoring(case, options):
    obj, r = _object(), SEURAT["cycle"][case]
    tc.cell_cycle_scoring(obj, GENES[:8], GENES[8:16], ctrl=5, nbin=6, **options)
    np.testing.assert_allclose(obj.meta_data["S.Score"], r["s"], atol=1e-10)
    np.testing.assert_allclose(obj.meta_data["G2M.Score"], r["g2m"], atol=1e-10)
    assert list(obj.meta_data["Phase"]) == r["phase"]
    assert [str(x) for x in obj.idents] == r["ident"]


@pytest.mark.parametrize("case, nfeatures", [("default", 2000), ("fewer", 25)])
def test_select_integration_features_fvf_nfeatures(obj, case, nfeatures):
    halves = [obj.subset(cells=CELLS[:80]), obj.subset(cells=CELLS[80:])]
    ours = tc.select_integration_features(halves, nfeatures=30, fvf_nfeatures=nfeatures)
    assert ours == SEURAT["fvf_nfeatures"][case]
