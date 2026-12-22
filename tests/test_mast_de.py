"""Tests for the MAST two-part hurdle branch of find_markers (test_use='mast')."""
import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from truecell import create_truecell_object, find_markers
from truecell._mast import hurdle_pvalues, variance_prior
from truecell.preprocessing import normalize_data

R = json.loads((Path(__file__).parent / "data" / "mast_r_reference.json").read_text())
ALL = {"min_pct": 0.0, "logfc_threshold": 0.0}
#: What each run in the reference passes to find_markers.
RUNS = {
    "all": ALL, "defaults": {}, "latent": {**ALL, "latent_vars": ["depth", "batch"]},
    "pair": {**ALL, "features": ["G1", "G2"]},
}


@pytest.fixture
def r_obj():
    data = sp.csc_matrix(np.array(R["data"], dtype=float))
    obj = create_truecell_object(data, feature_names=R["genes"], cell_names=R["cells"])
    obj.assays["RNA"].layers["data"] = data
    obj.idents = R["group"]
    for name, values in R["latent"].items():
        obj.meta_data[name] = values
    return obj


@pytest.fixture
def hurdle_obj():
    """80 cells (A=40, B=40), 20 genes with planted signals of different kinds.

    g0  magnitude up in A          g2  detection up in A (present A / mostly-absent B)
    g1  magnitude up in B          g3  up in A among always-detected genes (continuous only)
    g8  null
    """
    rng = np.random.default_rng(0)
    n, G = 40, 20
    A = rng.poisson(1.0, size=(G, n)).astype(float)
    B = rng.poisson(1.0, size=(G, n)).astype(float)
    A[0] += 8                                    # g0 magnitude ↑ in A
    B[1] += 8                                    # g1 magnitude ↑ in B
    A[2], B[2] = rng.poisson(3.0, n), rng.poisson(0.1, n)      # g2 detection ↑ in A (non-perfect)
    A[3], B[3] = rng.poisson(5.0, n) + 5, rng.poisson(5.0, n)  # g3 always-detected, ↑ in A
    obj = create_truecell_object(
        counts=sp.csc_matrix(np.hstack([A, B])),
        feature_names=[f"g{i}" for i in range(G)],
        cell_names=[f"c{i}" for i in range(2 * n)],
    )
    normalize_data(obj)
    obj.idents = ["A"] * n + ["B"] * n
    return obj


def test_mast_columns_and_marker_direction(hurdle_obj):
    res = find_markers(hurdle_obj, ident_1="A", test_use="mast",
                       min_pct=0.0, logfc_threshold=0.0)

    assert list(res.columns) == ["p_val", "avg_log2FC", "pct.1", "pct.2", "p_val_adj"]
    # g0 up in A, g1 up in B (down in A) — both significant with the right sign.
    assert res.loc["g0", "p_val_adj"] < 0.05 and res.loc["g0", "avg_log2FC"] > 0
    assert res.loc["g1", "p_val_adj"] < 0.05 and res.loc["g1", "avg_log2FC"] < 0
    # A null gene survives Bonferroni as non-significant.
    assert res.loc["g8", "p_val_adj"] > 0.05
    # A planted marker ranks first; output sorted by p_val.
    assert res.index[0] in {"g0", "g1", "g2", "g3"}
    assert res["p_val"].is_monotonic_increasing


def test_mast_detects_detection_only_difference(hurdle_obj):
    """The hurdle's discrete component flags a gene that differs mainly in
    *detection rate* (present in A, mostly absent in B)."""
    res = find_markers(hurdle_obj, ident_1="A", test_use="mast",
                       min_pct=0.0, logfc_threshold=0.0)
    assert res.loc["g2", "pct.1"] > 0.8 and res.loc["g2", "pct.2"] < 0.3
    assert res.loc["g2", "p_val_adj"] < 0.05


def test_mast_detects_continuous_only_difference(hurdle_obj):
    """A gene detected in ~all cells but higher in A is caught by the continuous
    (Gaussian) component when detection carries no signal."""
    res = find_markers(hurdle_obj, ident_1="A", test_use="mast",
                       min_pct=0.0, logfc_threshold=0.0)
    assert res.loc["g3", "pct.1"] > 0.95 and res.loc["g3", "pct.2"] > 0.95
    assert res.loc["g3", "p_val_adj"] < 0.05 and res.loc["g3", "avg_log2FC"] > 0


def test_mast_accepts_latent_vars(hurdle_obj):
    """Cellular detection rate as a latent covariate (Seurat's CDR default)."""
    counts = hurdle_obj.assays["RNA"].layers["counts"]
    detected = (counts > 0)
    cdr = np.asarray(detected.mean(axis=0)).ravel()
    hurdle_obj.meta_data["cdr"] = cdr
    res = find_markers(hurdle_obj, ident_1="A", test_use="mast", latent_vars=["cdr"],
                       min_pct=0.0, logfc_threshold=0.0)
    assert res.loc["g0", "p_val_adj"] < 0.05


def test_mast_unknown_test_still_errors(hurdle_obj):
    with pytest.raises(ValueError, match="mast"):
        find_markers(hurdle_obj, ident_1="A", test_use="not_a_test")


@pytest.mark.parametrize("run", RUNS)
def test_p_values_are_seurat_s(r_obj, run):
    """Up to where MAST's optimiser stops: at most 6e-6 of a p-value here."""
    ours = find_markers(r_obj, "a", "b", test_use="mast", **RUNS[run])["p_val"]
    theirs = dict(zip(R["runs"][run]["gene"], R["runs"][run]["p_val"]))
    assert set(ours.index) == set(theirs)
    np.testing.assert_allclose(ours, [theirs[g] for g in ours.index], rtol=2e-5)


def test_a_gene_in_three_cells_is_not_significant(r_obj):
    """#374: 3e-7 when three values were a sample with one residual degree of freedom."""
    res = find_markers(r_obj, "a", "b", test_use="mast", **ALL)
    assert res.loc["THREE", "p_val"] == pytest.approx(0.55, abs=0.01)


def test_rare_genes_in_a_random_split_give_no_tiny_p():
    rng = np.random.default_rng(0)
    expr = np.zeros((3000, 200))
    for row in expr:
        k = rng.integers(3, 8)
        row[rng.choice(200, k, replace=False)] = rng.normal(1.6, 0.3, k)
    p = hurdle_pvalues(expr[:, :100], expr[:, 100:])
    assert p.min() > 1e-4
    assert np.mean(p < 0.05) < 0.05


def test_the_variance_prior_is_recovered():
    rng = np.random.default_rng(1)
    d0, s02, df = 8.0, 0.25, 12
    precision = rng.gamma(d0 / 2, 2 / (d0 * s02), 20000)
    variance, weight = variance_prior(rng.chisquare(df, 20000) / precision, np.full(20000, df))
    assert variance == pytest.approx(s02, rel=0.02)
    assert weight == pytest.approx(d0, rel=0.05)


def test_the_genes_tested_together_share_the_prior(r_obj):
    alone = find_markers(r_obj, "a", "b", test_use="mast", features=["G1"], **ALL)
    together = find_markers(r_obj, "a", "b", test_use="mast", **ALL)
    assert abs(alone.loc["G1", "p_val"] / together.loc["G1", "p_val"] - 1) > 0.01


@pytest.mark.parametrize("equal", [1.5, 1.7])
def test_a_gene_of_equal_values_does_not_move_the_prior(equal):
    """Its sum of squares is 0 or, for some values, about 1e-31 (#375)."""
    rng = np.random.default_rng(2)
    expr = np.maximum(rng.normal(2, rng.gamma(4, 0.1, (30, 1)), (30, 40)), 0.1)
    flat = np.where(np.arange(40) % 2, equal, 0.0)
    both = np.vstack([expr, flat])
    np.testing.assert_allclose(hurdle_pvalues(both[:, :20], both[:, 20:])[:-1],
                               hurdle_pvalues(expr[:, :20], expr[:, 20:]), rtol=1e-9)
    flat = flat[None]
    assert np.isfinite(hurdle_pvalues(flat[:, :20], flat[:, 20:])).all()  # no spread anywhere


@pytest.mark.parametrize("unit", [100, 0.01])
def test_the_unit_of_the_data_does_not_matter(unit):
    """In Seurat it does: MAST's optimiser stops at another prior when the values are small."""
    rng = np.random.default_rng(4)
    expr = np.maximum(rng.normal(1, rng.gamma(4, 0.1, (200, 1)), (200, 60)), 0)
    np.testing.assert_allclose(hurdle_pvalues(expr[:, :30] * unit, expr[:, 30:] * unit),
                               hurdle_pvalues(expr[:, :30], expr[:, 30:]), rtol=1e-5)


@pytest.mark.parametrize("covariates", [0, 1])
def test_genes_are_worked_on_in_slices_that_count_the_cells(monkeypatch, covariates):
    """On PBMC 8k every gene was taken at once: 8.4 GB, for matrices of 2.3 GB."""
    import tracemalloc

    import truecell._mast as module

    rng = np.random.default_rng(3)
    expr = np.maximum(rng.normal(0, 1, (600, 2000)), 0)
    latent = rng.normal(size=(2000, covariates)) if covariates else None
    whole = hurdle_pvalues(expr[:, :900], expr[:, 900:], latent)
    monkeypatch.setattr(module, "_CHUNK", 100_000)
    hurdle_pvalues(expr[:20, :900], expr[:20, 900:], latent)        # its imports
    tracemalloc.start()
    sliced = hurdle_pvalues(expr[:, :900], expr[:, 900:], latent)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    # The fit stops at steps of 1e-9, and rounding depends on how many genes share a call.
    np.testing.assert_allclose(sliced, whole, rtol=1e-9)
    assert peak < (1 if covariates else 0.5) * expr.nbytes


def test_covariates_that_add_nothing_change_nothing(r_obj):
    plain = find_markers(r_obj, "a", "b", test_use="mast", **ALL)["p_val"]
    r_obj.meta_data["constant"] = 3.0
    r_obj.meta_data["group"] = [float(g == "a") for g in R["group"]]
    with pytest.warns(UserWarning, match="'group' splits the cells"):
        same = find_markers(r_obj, "a", "b", test_use="mast", latent_vars=["constant", "group"],
                            **ALL)
    np.testing.assert_allclose(same["p_val"][plain.index], plain, rtol=1e-6)
    r_obj.meta_data["constant"] = np.nan
    with pytest.raises(ValueError, match="missing value"):
        find_markers(r_obj, "a", "b", test_use="mast", latent_vars=["constant"], **ALL)
