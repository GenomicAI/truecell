"""``find_markers(latent_vars=)`` against Seurat 6.0.1, for each kind of covariate (#382).

Text and categorical covariates used to be read as numbers, or to fail when they were not.
``tests/data/make_latent_vars_r_reference.R`` records what Seurat gives.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from truecell import create_truecell_object, find_markers, normalize_data, scale_data
from truecell.preprocessing import _polynomial_contrasts

R = json.loads((Path(__file__).parent / "data" / "latent_vars_r_reference.json").read_text())
RUNS = {(r["test"].replace("MAST", "mast"), "+".join(r["latent"])): r for r in R["runs"]}
TESTS = ["LR", "negbinom", "poisson", "mast"]
#: MAST's optimiser stops short of its maximum (docs/fidelity.md). Without a covariate these
#: 20 genes differ as much; another first level moves a p-value by 1e-2.
RTOL = {"LR": 1e-6, "negbinom": 1e-6, "poisson": 1e-6, "mast": 2e-4}
STOPS = {"one_value": "has one value", "number_missing": "1 missing value",
         "text_missing": "1 missing value"}
#: Seurat's count models leave the cell out here, and stop when `text_missing` is alone.
TWO_WITH_ONE_MISSING = "number+text_missing"
#: Seurat returns p-values here that say nothing of the gene.
MEANINGLESS = [*((t, "donor") for t in TESTS), ("LR", "same_as_group")]


@pytest.fixture
def obj():
    obj = create_truecell_object(
        sp.csc_matrix(np.array(R["counts"], dtype=float)), feature_names=R["genes"],
        cell_names=[f"c{i}" for i in range(len(R["group"]))])
    normalize_data(obj)
    obj.idents = R["group"]
    for name, values in R["meta"].items():
        obj.meta_data[name] = values
    for name, levels in R["factors"].items():
        obj.meta_data[name] = pd.Categorical(
            R["meta"]["text_only_c" if name == "only_c" else "text"], levels,
            ordered=name.startswith("ordered"))
    days = pd.Timestamp("2024-01-01") + pd.to_timedelta(R["meta"]["number"], unit="D")
    obj.meta_data["time"] = days
    obj.meta_data["date"] = list(days.date)
    obj.meta_data["minutes"] = (pd.Timestamp("2024-01-01")
                                + pd.to_timedelta(R["meta"]["number"], unit="min"))
    return obj


def p_values(obj, test, latent, **kw):
    return find_markers(obj, "a", "b", test_use=test, latent_vars=latent, min_pct=0,
                        logfc_threshold=0, **kw)["p_val"]


@pytest.mark.parametrize("test, latent", [
    key for key, run in RUNS.items()
    if key not in MEANINGLESS and not (key[1] in STOPS and (key[0] != "LR" or "error" in run))
    and (key[0] == "LR" or key[1] != TWO_WITH_ONE_MISSING)])
@pytest.mark.filterwarnings("ignore:.*(missing value|exactly as the two groups|minutes apart)")
def test_p_values_are_seurats(obj, test, latent):
    run = RUNS[test, latent]
    p = p_values(obj, test, latent.split("+"))
    assert set(p.index) == set(run["gene"])
    np.testing.assert_allclose(p[run["gene"]], run["p_val"], rtol=RTOL[test])


@pytest.mark.parametrize("test, latent", [
    (t, name) for t in TESTS for name in STOPS if t != "LR" or name == "one_value"])
def test_where_seurat_stops_it_says_why(obj, test, latent):
    # glm.nb's error is caught in Seurat, which then returns no gene.
    assert "error" in RUNS[test, latent] or not RUNS[test, latent]["gene"]
    with pytest.raises(ValueError, match=f"latent_vars column '{latent}' .*{STOPS[latent]}"):
        p_values(obj, test, [latent])


@pytest.mark.parametrize("test", ["negbinom", "poisson", "mast"])
def test_a_missing_value_beside_another_covariate_is_an_error(obj, test):
    assert ("error" in RUNS[test, TWO_WITH_ONE_MISSING]) == (test == "mast")
    with pytest.raises(ValueError, match="1 missing value among 50 cells. Fill them in"):
        p_values(obj, test, ["number", "text_missing"])


@pytest.mark.parametrize("test", TESTS)
@pytest.mark.parametrize("twice", ["tech+respelled", "tech+dataset", "dataset+tech"])
def test_a_covariate_that_another_gives_adds_nothing(obj, test, twice):
    """statsmodels gave p = 0 or 1 for these, without a warning."""
    if test == "mast" and twice == "tech+dataset":
        pytest.skip("dataset's own first level is not the one it has after tech")
    once = "tech" if twice == "tech+respelled" else "dataset"
    np.testing.assert_allclose(p_values(obj, test, twice.split("+")), p_values(obj, test, once),
                               rtol=1e-7)


def test_mast_leaves_out_times_minutes_apart(obj):
    with pytest.warns(UserWarning, match="'minutes' varies by less than 1e-7 of its size"):
        p = p_values(obj, "mast", "minutes")
    pd.testing.assert_series_equal(p, p_values(obj, "mast", None))


@pytest.mark.parametrize("test, latent", MEANINGLESS)
def test_covariates_that_tell_the_groups_apart_are_an_error(obj, test, latent):
    if test == "LR":
        assert min(RUNS[test, latent]["p_val"]) > 0.9999
    with pytest.raises(ValueError, match="tells the two groups apart"):
        p_values(obj, test, [latent])


def test_lr_with_a_number_that_separates_the_groups_is_an_error(obj):
    """No combination of columns is the groups, but the model needs no gene."""
    obj.meta_data["split"] = np.arange(75.0)
    with pytest.raises(ValueError, match="tells the two groups apart"):
        p_values(obj, "LR", ["split"])


@pytest.mark.parametrize("test", ["negbinom", "poisson", "mast"])
def test_a_covariate_that_is_the_groups_is_left_out(obj, test):
    with pytest.warns(UserWarning, match="'same_as_group' splits the cells exactly"):
        same = p_values(obj, test, ["same_as_group", "text"])
    pd.testing.assert_series_equal(same, p_values(obj, test, ["text"]))


@pytest.mark.filterwarnings("ignore:.*missing value")
def test_lr_with_no_cell_left_says_so(obj):
    obj.meta_data["none"] = np.nan
    with pytest.raises(ValueError, match=r"latent_vars \(none\) has a missing value in every cell,"):
        p_values(obj, "LR", "none")
    obj.meta_data["half"] = np.where(np.array(R["group"]) == "a", np.nan, 1.0)
    with pytest.raises(ValueError, match=r"missing value in every cell of one group,"):
        p_values(obj, "LR", "half")


def test_missing_values_leave_cells_out_of_lr(obj):
    with pytest.warns(UserWarning, match=r"1 of the 50 cells .* \(text_missing\)"):
        p_values(obj, "LR", ["number", "text_missing"])
    obj.meta_data["none_in_a"] = np.where(np.arange(75) < 25, np.nan, 1.0)
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="every cell of one group"):
        p_values(obj, "LR", ["none_in_a"])


@pytest.mark.parametrize("test", TESTS)
def test_infinite_values_stop(obj, test):
    obj.meta_data["number"] = np.where(np.arange(75) == 2, np.inf, 1.0)
    with pytest.raises(ValueError, match="'number' has 1 infinite value"):
        p_values(obj, test, "number")


@pytest.mark.parametrize("test", TESTS)
def test_number_categories_are_not_numbers(obj, test):
    """The case of #382: batches 1, 2, 3 stored as categories."""
    obj.meta_data["code"] = pd.Categorical(obj.meta_data["number"].astype(int))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pd.testing.assert_series_equal(p_values(obj, test, "code"), p_values(obj, test, ["text"]))
    assert not np.allclose(p_values(obj, test, "code"), p_values(obj, test, "number"))


def test_names_no_formula_could_hold(obj):
    """Seurat pastes the names into a formula: "a-b" stops it and "group" is ignored."""
    for name in ("a-b", "group"):
        obj.meta_data[name] = obj.meta_data["number"]
        pd.testing.assert_series_equal(p_values(obj, "LR", name), p_values(obj, "LR", "number"))
    with pytest.raises(KeyError, match="nowhere"):
        p_values(obj, "LR", ["number", "nowhere"])


def test_downsampled_groups_keep_their_covariates(obj):
    p = p_values(obj, "LR", ["text"], max_cells_per_ident=20)
    assert np.isfinite(p).all() and not np.allclose(p, p_values(obj, "LR", ["text"])[p.index])


@pytest.mark.parametrize("n, last", [
    (2, [0.7071067811865475]), (3, [0.7071067811865475, 0.4082482904638630]),
    (4, [0.6708203932499369, 0.5, 0.2236067977499790])])
def test_ordered_levels_are_coded_as_contr_poly(n, last):
    contrasts = _polynomial_contrasts(n)
    np.testing.assert_allclose(contrasts[-1], last, rtol=1e-12)
    np.testing.assert_allclose(contrasts.T @ contrasts, np.eye(n - 1), atol=1e-12)


def test_scale_data_reads_date_objects_as_numbers(obj):
    """``_latent_design`` shares the code; it took ``datetime.date`` objects for text."""
    scaled = []
    for name in ("date", "number"):
        scale_data(obj, features=R["genes"], vars_to_regress=[name])
        scaled.append(obj.assays["RNA"].layers["scale.data"].toarray())
    np.testing.assert_allclose(*scaled, atol=1e-6)
