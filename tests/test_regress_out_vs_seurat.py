"""scale_data(vars_to_regress=...) against Seurat 6.0.1's ScaleData (#183).

A covariate with one missing value used to turn the regression off for every
gene, silently: each gene's fit failed and the gene was kept unregressed. A text
column (a batch label) raised a conversion error. Seurat stops on the missing
value and fits text and factors as one indicator per level.

On the planted transfer bundle (510 cells), the first 20 variable features
regressed on a number, a text column, both, two text columns, a logical column
and a factor with a level no cell has; then on a near copy of a number (R's QR
drops it), a number of size 1e-18 and a date in seconds since 1970 (R keeps
both, whatever their scale), and a gene being scaled (ScaleData fits its data).

Regenerate with:

    Rscript tests/data/make_regress_out_r_reference.R
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.io import read_10x

DATA = Path(__file__).parent / "data"
D = DATA / "transfer"
R = json.loads((DATA / "regress_out_r_reference.json").read_text())


def _object():
    counts, genes, cells = read_10x(D)
    meta = pd.read_csv(D / "metadata.csv", index_col=0).loc[cells]
    obj = tc.create_truecell_object(counts=counts, feature_names=genes, cell_names=cells,
                                    meta_data=meta)
    tc.normalize_data(obj)
    md = obj.meta_data
    md["type_unused"] = pd.Categorical(md["type"],
                                       categories=[*sorted(md["type"].unique()), "unused"])
    md["score_na"] = np.array([np.nan if v is None else v for v in R["score_na"]], dtype=float)
    n_count = md["nCount_RNA"].to_numpy(float)
    md["near"] = n_count + 1e-9 * n_count.std(ddof=1) * np.sin(np.arange(1, len(md) + 1))
    md["tiny"] = n_count * 1e-18
    md["stamp"] = pd.to_datetime(1.7e9 + 10 * n_count, unit="s", utc=True)
    md["score_inf"] = n_count.copy()
    md.iloc[6, md.columns.get_loc("score_inf")] = np.inf
    md["one"] = "a"
    return obj


def _scaled(obj):
    m = obj.get_assay().layer_data("scale.data", features=R["features"])
    return np.asarray(m.todense() if sp.issparse(m) else m)


@pytest.fixture(scope="module")
def obj():
    return _object()


def test_the_reference_was_recorded_on_seurat_6_0_1():
    assert R["versions"]["Seurat"] == "6.0.1"
    assert R["features"] and len(R["cells"]) == 510


@pytest.mark.parametrize("run", list(R["runs"]))
def test_regressed_scale_data_is_seurats(obj, run):
    """A gene regressed on itself leaves rounding noise, which scaling blows up
    to z-scores, in R as here: that one row is left out. The date is a column
    of 1.7e9 seconds, ill-conditioned beside the intercept, and R's Householder
    QR rounds it differently, by 3e-9."""
    ref = R["runs"][run]
    variables = [ref["vars"]] if isinstance(ref["vars"], str) else list(ref["vars"])
    tc.scale_data(obj, features=R["features"], vars_to_regress=variables)
    rows = [i for i, f in enumerate(R["features"]) if f not in variables]
    atol = 1e-8 if run == "posixct" else 1e-9
    np.testing.assert_allclose(_scaled(obj)[rows], np.array(ref["scale_data"])[rows],
                               rtol=1e-9, atol=atol)


def test_the_regression_changes_the_data(obj):
    """So the comparisons above are not passing on unregressed values."""
    plain = np.array(R["unregressed"])
    for run in ("numeric", "text", "two_texts", "logical"):
        assert np.abs(np.array(R["runs"][run]["scale_data"]) - plain).max() > 0.05, run


def test_a_missing_value_stops_as_seurat_does(obj):
    assert R["missing_value_error"] == "'qr' and 'y' must have the same number of rows"
    with pytest.raises(ValueError, match=r"'score_na' has 1 missing value among 510 cells"):
        tc.scale_data(obj, features=R["features"], vars_to_regress=["score_na"])


def test_a_missing_value_stops_sctransform_too():
    obj = _object()
    with pytest.raises(ValueError, match=r"'score_na' has 1 missing value"), \
            warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tc.sctransform(obj, vars_to_regress=["score_na"], n_features=20)


def test_sctransform_regresses_a_text_column_as_its_indicators():
    """sctransform shares the regression: a text column must give what its
    indicator columns, given as numbers, give."""
    text, numbers = _object(), _object()
    for level in ("Mono", "Tc"):
        numbers.meta_data[f"is_{level}"] = (numbers.meta_data["type"] == level).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tc.sctransform(text, vars_to_regress=["type"], n_features=20)
        tc.sctransform(numbers, vars_to_regress=["is_Mono", "is_Tc"], n_features=20)
    a = text.get_assay("SCT").layer_data("scale.data")
    b = numbers.get_assay("SCT").layer_data("scale.data")
    np.testing.assert_allclose(np.asarray(a.todense()), np.asarray(b.todense()), atol=1e-9)


def test_absent_columns_are_skipped_with_a_warning_and_all_absent_raises(obj):
    with pytest.warns(UserWarning, match="not in the meta data: no_such_column") as w:
        tc.scale_data(obj, features=R["features"], vars_to_regress=["type", "no_such_column"])
    assert w[0].filename == __file__
    np.testing.assert_allclose(_scaled(obj), np.array(R["runs"]["text"]["scale_data"]),
                               rtol=1e-9, atol=1e-9)
    with pytest.raises(ValueError, match="None of the requested variables"):
        tc.scale_data(obj, features=R["features"], vars_to_regress=["no_such_column"])


def test_a_collinear_covariate_adds_nothing(obj):
    """R's lm drops a covariate collinear with another (its coefficient is NA),
    so the residuals are those of the number alone."""
    obj.meta_data["nCount_twice"] = 2.0 * obj.meta_data["nCount_RNA"].to_numpy(float)
    tc.scale_data(obj, features=R["features"], vars_to_regress=["nCount_RNA", "nCount_twice"])
    np.testing.assert_allclose(_scaled(obj), np.array(R["runs"]["numeric"]["scale_data"]),
                               rtol=1e-9, atol=1e-9)


def test_the_rank_cases_are_what_they_claim():
    """R dropped the near copy and kept the 1e-18 column: both give the number's
    residuals. The rule truecell used before (singular values against the
    largest) kept the copy and dropped the small column and the date."""
    numeric = np.array(R["runs"]["numeric"]["scale_data"])
    for run in ("near_copy", "tiny_scale"):
        np.testing.assert_allclose(np.array(R["runs"][run]["scale_data"]), numeric,
                                   rtol=1e-9, atol=1e-9)
    plain = np.array(R["unregressed"])
    assert np.abs(np.array(R["runs"]["posixct"]["scale_data"]) - plain).max() > 0.05


@pytest.mark.parametrize("call", ["scale_data", "sctransform"])
def test_an_infinite_value_stops_as_seurat_does(call):
    assert R["infinite_value_error"] == "NA/NaN/Inf in 'x'"
    obj = _object()
    kw = {"features": R["features"]} if call == "scale_data" else {"n_features": 20}
    with pytest.raises(ValueError, match=r"'score_inf' has 1 infinite value among 510"), \
            warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        getattr(tc, call)(obj, vars_to_regress=["score_inf"], **kw)


def test_a_text_column_with_one_value_stops_as_seurat_does(obj):
    assert R["one_value_error"].startswith("contrasts can be applied only to factors")
    with pytest.raises(ValueError, match="has one value, 'a', in every cell"):
        tc.scale_data(obj, features=R["features"], vars_to_regress=["one"])


def test_sctransform_stops_on_an_absent_column_before_fitting(monkeypatch):
    """SCTransform checks its covariates before the model; ScaleData only warns."""
    assert R["sct_absent_error"].startswith("problem with second non-regularized")
    import sys

    sct_module = sys.modules["truecell.sctransform"]

    def fitted(*a, **k):
        raise AssertionError("the model was fitted before the check")

    monkeypatch.setattr(sct_module, "_row_gmean", fitted)
    with pytest.raises(ValueError, match="no_such, not in the meta data"):
        tc.sctransform(_object(), vars_to_regress=["nCount_RNA", "no_such"], n_features=20)


def test_one_name_may_be_given_as_a_string(obj):
    tc.scale_data(obj, features=R["features"], vars_to_regress="nCount_RNA")
    np.testing.assert_allclose(_scaled(obj), np.array(R["runs"]["numeric"]["scale_data"]),
                               rtol=1e-9, atol=1e-9)


def test_covariates_are_matched_to_cells_by_name():
    """Seurat reads latent.data[colnames(object), ]; meta data in another row
    order must give the same fit, not another cell's covariates."""
    obj = _object()
    obj.meta_data = obj.meta_data.sort_values("type")
    tc.scale_data(obj, features=R["features"], vars_to_regress=["type", "nCount_RNA"])
    np.testing.assert_allclose(_scaled(obj),
                               np.array(R["runs"]["text_and_numeric"]["scale_data"]),
                               rtol=1e-9, atol=1e-9)


def test_a_factor_with_one_level_in_use_stops_too(obj):
    """R's model.frame drops unused levels first, so a factor whose cells all
    share one level stops ScaleData whatever other levels it lists."""
    obj.meta_data["one_used"] = pd.Categorical(["a"] * len(obj.meta_data), categories=["a", "b"])
    with pytest.raises(ValueError, match="has one value, 'a'"):
        tc.scale_data(obj, features=R["features"], vars_to_regress=["one_used"])


@pytest.mark.parametrize("block", [1, 3, 7, 1024])
def test_the_residuals_do_not_depend_on_the_block_of_genes(block):
    from truecell.preprocessing import _regress_out

    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(40), rng.normal(size=(40, 2))])
    data = rng.normal(size=(10, 40))
    expected = data - (np.linalg.lstsq(X, data.T, rcond=None)[0].T @ X.T)
    np.testing.assert_allclose(_regress_out(data.copy(), X, block=block), expected, atol=1e-12)
