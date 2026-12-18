"""The object helpers against Seurat 6.0.1, on the planted dataset in tests/data/object_helpers.

`tests/data/make_object_helper_r_reference.R` built a Seurat object from the same
files and recorded what `SplitObject`, `CellsByIdentities`, `RegroupIdents`,
`TopFeatures`, `TopCells`, `TopNeighbors` and `HVFInfo` returned. Everything but
the variable-feature statistics is a choice of names and an order, so it must
match exactly. The statistics are floating point and compare to 1e-9; SCT's
residual variances, which truecell reproduces closely but not exactly (see
docs/fidelity.md), compare by rank.

Regenerate with:

    python tests/data/make_object_helper_bundle.py
    Rscript tests/data/make_object_helper_r_reference.R
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import truecell as tc
from truecell.dimreduc import DimReduc
from truecell.io import read_10x
from truecell.neighbor import Neighbor

DATA = Path(__file__).parent / "data"
D = DATA / "object_helpers"
R = json.loads((DATA / "object_helper_r_reference.json").read_text())
LEVELS = ["Tc", "Bc", "Mono"]


def make_object():
    counts, genes, cells = read_10x(D)
    meta = pd.read_csv(D / "metadata.csv", index_col=0, keep_default_na=False,
                       na_values=["NA"])
    obj = tc.create_truecell_object(counts, feature_names=genes, cell_names=cells,
                                    meta_data=meta)
    obj.meta_data["tier"] = pd.Categorical(meta["tier"], categories=["low", "mid", "high"])
    obj.idents = pd.Categorical(meta["ident"], categories=LEVELS)
    return obj


def matrix(name):
    frame = pd.read_csv(D / name, index_col=0)
    return frame.to_numpy(), list(frame.index)


@pytest.fixture(scope="module")
def reduction():
    emb, cells = matrix("embeddings.csv")
    load, genes = matrix("loadings.csv")
    proj, _ = matrix("loadings_projected.csv")
    return DimReduc(cell_embeddings=emb, cell_names=cells, feature_loadings=load,
                    feature_names=genes, feature_loadings_projected=proj,
                    feature_names_projected=genes, key="PC_")


@pytest.fixture(scope="module")
def neighbor():
    idx = np.loadtxt(D / "nn_idx.csv", delimiter=",", dtype=int) - 1  # R is 1-based
    return Neighbor(nn_idx=idx, nn_dist=np.zeros(idx.shape, dtype=float),
                    cell_names=make_object().cell_names())


def test_reference_is_from_seurat_6_0_1():
    assert R["seurat"] == "6.0.1"


def _pieces(result):
    return {name: {"cells": o.cell_names(),
                   "levels": [str(x) for x in o.idents.categories],
                   "idents": [str(x) for x in o.idents]}
            for name, o in result.items()}


# ---------------------------------------------------------------------------
# SplitObject
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("split_by", ["ident", "sample", "batch"])
def test_split_object_matches_seurat(split_by):
    result = tc.split_object(make_object(), split_by=split_by)
    assert list(result) == R["split_object_order"][split_by], "group order"
    assert _pieces(result) == R["split_object"][split_by]


def test_split_object_order_is_first_appearance_not_levels():
    """The fixture's first cell is Bc, so this fails for level or alphabetical order."""
    assert list(tc.split_object(make_object())) == ["Bc", "Tc", "Mono"]


# ---------------------------------------------------------------------------
# CellsByIdentities
# ---------------------------------------------------------------------------

def test_cells_by_identities_matches_seurat():
    want = R["cells_by_identities"]
    obj = make_object()
    assert tc.cells_by_identities(obj) == want["all"]
    some = tc.cells_by_identities(obj, idents=["Mono", "Tc", "nope"])
    assert some == want["some_idents"] and list(some) == ["Mono", "Tc"]
    cells = tc.cells_by_identities(obj, cells=["C010", "C002", "C001", "zz"])
    assert cells == want["some_cells"]
    assert list(cells) == want["some_cells_order"]
    assert tc.cells_by_identities(obj, cells=["zz"], return_null=True) is None
    with pytest.raises(ValueError, match=want["no_cells_error"]):
        tc.cells_by_identities(obj, cells=["zz"])
    with pytest.raises(ValueError, match=want["no_idents_error"]):
        tc.cells_by_identities(obj, idents=["nope"])


def test_cells_by_identities_keeps_the_order_the_cells_were_given_in():
    got = tc.cells_by_identities(make_object(), cells=["C010", "C001"])
    assert got["Bc"] == ["C010", "C001"]


# ---------------------------------------------------------------------------
# RegroupIdents
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("column", ["condition", "batch", "tier"])
def test_regroup_idents_matches_seurat(column):
    obj = tc.regroup_idents(make_object(), column)
    want = R["regroup_idents"][column]
    assert [str(x) for x in obj.idents.categories] == want["levels"]
    assert [str(x) for x in obj.idents] == want["idents"]


def test_regroup_idents_follows_seuratss_sequential_loop():
    """Tc's majority is "Bc", a later level; Bc's own cells alone tie, ctrl winning,
    but counted together with Tc's they go to stim. A loop over a fixed snapshot of
    the identities would leave Bc as ctrl."""
    obj = tc.regroup_idents(make_object(), "condition")
    assert set(obj.idents) == {"stim"}


def test_regroup_idents_breaks_a_categorical_tie_by_category_order():
    """Bc is 15 low and 15 high; alphabetical order would choose high."""
    obj = tc.regroup_idents(make_object(), "tier")
    bc = [str(i) for i, raw in zip(obj.idents, make_object().idents) if raw == "Bc"]
    assert set(bc) == {"low"}


def test_regroup_idents_raises_seurats_error_when_a_cluster_is_all_missing():
    obj = make_object()
    obj.meta_data["gone"] = np.where(np.asarray(obj.idents) == "Mono", None, "x")
    with pytest.raises(ValueError, match=R["regroup_idents"]["all_na_error"].replace(".", r"\.")):
        tc.regroup_idents(obj, "gone")


# ---------------------------------------------------------------------------
# TopFeatures / TopCells / TopNeighbors
# ---------------------------------------------------------------------------

TOP_FEATURES = {
    "d1": {"dim": 1},
    "d2_n7": {"dim": 2, "nfeatures": 7},
    "d1_balanced": {"dim": 1, "balanced": True},
    "d3_balanced_5": {"dim": 3, "nfeatures": 5, "balanced": True},
    "d1_balanced_1": {"dim": 1, "nfeatures": 1, "balanced": True},
    "d2_balanced_all": {"dim": 2, "nfeatures": 500, "balanced": True},
    "d4_all": {"dim": 4, "nfeatures": 500},
    "d1_projected": {"dim": 1, "projected": True},
    "d2_projected_balanced": {"dim": 2, "nfeatures": 10, "projected": True, "balanced": True},
}
TOP_CELLS = {
    "d1": {"dim": 1},
    "d2_balanced": {"dim": 2, "ncells": 12, "balanced": True},
    "d1_balanced_all": {"dim": 1, "ncells": 500, "balanced": True},
    "d3_n1": {"dim": 3, "ncells": 1},
    "d4_balanced_1": {"dim": 4, "ncells": 1, "balanced": True},
}


def test_every_recorded_top_case_is_checked():
    assert set(TOP_FEATURES) == set(R["top_features"])
    assert set(TOP_CELLS) == set(R["top_cells"])


@pytest.mark.parametrize("case", sorted(TOP_FEATURES))
def test_top_features_matches_seurat(case, reduction):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        assert tc.top_features(reduction, **TOP_FEATURES[case]) == R["top_features"][case]


@pytest.mark.parametrize("case", sorted(TOP_CELLS))
def test_top_cells_matches_seurat(case, reduction):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        assert tc.top_cells(reduction, **TOP_CELLS[case]) == R["top_cells"][case]


def test_balanced_ends_that_meet_drop_the_shared_item(reduction):
    """123 features asked for in full: round(61.5) = 62 from each end, which meet."""
    with pytest.warns(UserWarning, match="larger than the number of available items"):
        got = tc.top_features(reduction, dim=2, nfeatures=500, balanced=True)
    assert len(got["positive"]) == 62 and len(got["negative"]) == 61
    assert not set(got["positive"]) & set(got["negative"])


def test_dim_heatmap_takes_one_cell_balanced_as_seurat_does():
    """It used to switch balancing off only for a one-item reduction, so one cell
    asked for balanced gave round(1/2) = 0 cells. Seurat's Top checks num == 1."""
    from truecell.plotting import _dim_heatmap_cells
    scores = np.array([0.5, -2.0, 1.0])
    assert list(_dim_heatmap_cells(scores, 1, balanced=True)) == [1]


def test_top_neighbors_matches_seurat(neighbor):
    want = R["top_neighbors"]
    assert tc.top_neighbors(neighbor, "C007", n=4) == want["by_name"]
    assert tc.top_neighbors(neighbor, "C091") == want["default"]
    with pytest.raises(IndexError):
        tc.top_neighbors(neighbor, "C007", n=9)
    with pytest.raises(TypeError, match="cell name"):
        tc.top_neighbors(neighbor, 7, n=4)


# ---------------------------------------------------------------------------
# HVFInfo
# ---------------------------------------------------------------------------

def _hvf_object(method, nfeatures=25):
    obj = make_object()
    tc.normalize_data(obj)
    tc.find_variable_features(obj, selection_method=method, nfeatures=nfeatures)
    return obj


def _r_numbers(values) -> np.ndarray:
    """jsonlite writes a missing number as the string "NA"."""
    return np.array([np.nan if v is None or v == "NA" else v for v in values], dtype=float)


def _check_table(got: pd.DataFrame, want: dict, rtol: float = 1e-9, skip=()):
    assert list(got.index) == want["features"]
    assert list(got.columns) == want["columns"]
    for col in want["columns"]:
        if col in skip:
            continue
        np.testing.assert_allclose(got[col].to_numpy(dtype=float), _r_numbers(want["values"][col]),
                                   rtol=rtol, atol=0, equal_nan=True, err_msg=col)


@pytest.mark.parametrize("method", ["mvp", "disp"])
def test_hvf_info_matches_seurat(method):
    """mvp and disp are exact all the way through: statistics, selection and rank."""
    obj = _hvf_object(method, nfeatures=25)
    assert obj.get_assay().variable_features == R["hvf_info"][f"{method}_variable"]
    _check_table(tc.hvf_info(obj, status=True), R["hvf_info"][f"{method}_status"])
    _check_table(tc.hvf_info(obj, method=method, status=True), R["hvf_info"][f"{method}_status"])


#: vst's expected variance comes from loess. truecell fits each point directly and
#: R's loess interpolates over a kd-tree, a documented difference
#: (tutorials/lazy_vignette.md): up to 2.5e-2 on pbmc3k, 4.7e-2 on this 123-feature
#: fixture, where interpolation weighs more. Measured, with headroom.
VST_LOESS_RTOL = 0.06


def test_hvf_info_vst_matches_seurat_up_to_the_loess():
    obj = _hvf_object("vst", nfeatures=25)
    want = R["hvf_info"]["vst_status"]
    got = tc.hvf_info(obj, status=True)
    loess_cols = ("variance.expected", "variance.standardized")
    _check_table(got, want, skip=(*loess_cols, "variable", "rank"))
    for col in loess_cols:
        np.testing.assert_allclose(got[col].to_numpy(float), _r_numbers(want["values"][col]),
                                   rtol=VST_LOESS_RTOL, err_msg=col)
    # The status columns describe truecell's own selection, rank by rank.
    selected = obj.get_assay().variable_features
    assert list(got.index[got["variable"]]) == [f for f in got.index if f in set(selected)]
    assert got.loc[selected, "rank"].tolist() == list(range(1, 26))
    assert got["rank"].isna().sum() == len(got) - 25
    overlap = len(set(selected) & set(R["hvf_info"]["vst_variable"]))
    assert overlap >= 24, overlap


def test_hvf_info_without_status_is_seurats_four_columns():
    got = tc.hvf_info(_hvf_object("vst"))
    _check_table(got, R["hvf_info"]["vst"], skip=("variance.expected", "variance.standardized"))


def test_hvf_info_refuses_a_method_it_no_longer_holds():
    obj = _hvf_object("mvp")
    with pytest.raises(ValueError, match="keeps only the most recent"):
        tc.hvf_info(obj, method="vst")
    with pytest.raises(ValueError, match="keeps only the most recent"):
        tc.hvf_info(obj, method="disp")
    assert list(tc.hvf_info(obj, method="mean.var.plot").columns) == [
        "mvp.mean", "mvp.dispersion", "mvp.dispersion.scaled"]


def test_hvf_info_on_an_sct_assay():
    """Seurat's columns and status column; gmean and variance to 1e-9, and
    residual_variance by rank, which is as close as truecell's SCT gets."""
    want = R["hvf_info"]["sct_status"]
    assert R["hvf_info"]["sct_variance_is_row_var"]
    obj = make_object()
    tc.sctransform(obj, n_features=25)
    got = tc.hvf_info(obj, status=True)
    assert list(got.index) == want["features"]
    assert list(got.columns) == want["columns"]
    for col in ("gmean", "variance"):
        np.testing.assert_allclose(got[col].to_numpy(float), want["values"][col], rtol=1e-9,
                                   err_msg=col)
    rho = pd.Series(got["residual_variance"].to_numpy(float)).corr(
        pd.Series(want["values"]["residual_variance"]), method="spearman")
    assert rho > 0.99, rho
    assert got["variable"].sum() == 25
    assert set(got.index[got["variable"]]) == set(obj.get_assay().variable_features)
