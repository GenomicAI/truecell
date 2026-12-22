"""find_markers' negbinom and poisson p-values against Seurat 6.0.1's GLMDETest (#235).

Seurat fits ``MASS::glm.nb`` (or ``glm(family = poisson)``) per gene and keeps
whatever the fit returns. On zero-heavy genes ``glm.nb``'s theta.ml walks theta
out to 1e4 or more and stops at its iteration limit, and the Wald p-value is the
one at that point. truecell maximised the likelihood properly instead and was up
to 1e8-fold away on the transfer bundle's rare genes (G082: 0.186 against R's
1.11e-09); its Poisson fit, through statsmodels, started and stopped IRLS by
other rules and was up to 1.5 % away (G007).

What remains is rounding. At large theta the score that theta's Newton steps divide
is a small difference of large terms, so last-bit differences show: on PBMC 3k
theta above 1000 agrees with R's to 2e-6, and the p-values, which hardly depend on
it, far better.

R values, as hex floats where they are exact, were produced with R 4.6.1, Seurat
6.0.1 and MASS 7.3-65:

* the transfer bundle's negbinom run is ``negbinom_scale`` in
  ``markers_fc_r_reference.json`` (``tests/data/make_markers_fc_r_reference.R``);
  the Poisson constants are
  ``summary(glm(y ~ grp, family = poisson))$coef[2, 4]`` on the same counts, Tc
  (Group1) against Mono;
* the synthetic genes below were drawn in R with ``set.seed(235)`` and run
  through ``Seurat:::GLMDETest(X, cells.1 = 1:40, cells.2 = 41:90, min.cells =
  3, latent.vars = NULL or data.frame(lat), test.use = ...)``; genes it drops
  are absent from the constants.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import truecell as tc
from truecell import _glm_nb
from truecell.io import read_10x
from truecell.markers import _negbinom_pvalue, _poisson_pvalue

DATA = Path(__file__).parent / "data"
D = DATA / "transfer"
R = json.loads((DATA / "markers_fc_r_reference.json").read_text())

#: ``glm(family = poisson)`` p-values where statsmodels' fit was furthest off.
POISSON_BUNDLE = {
    "G007": "0x1.84d7fa16eeee8p-128",
    "G025": "0x1.ff2c8a2431c0ep-877",
    "G020": "0x1.60f4674ee1abep-103",
    "G001": "0x1.1a525898fd39bp-223",
}

SYNTH = {
    "rare_a": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 9, 11, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6],
    "rare_b": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 3],
    "two_each": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 6],
    "overdisp": [9, 0, 1, 0, 0, 9, 0, 15, 0, 0, 6, 5, 6, 0, 4, 0, 2, 0, 13, 6, 0, 0, 7, 0, 1, 3, 0, 1, 6, 3, 0, 7, 0, 3, 0, 0, 2, 0, 0, 2, 3, 0, 3, 0, 0, 0, 0, 0, 3, 2, 1, 1, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 10, 0, 0, 2, 0, 2, 0, 5, 4, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "poislike": [2, 4, 6, 1, 3, 3, 5, 4, 2, 6, 1, 5, 2, 2, 6, 2, 3, 1, 4, 4, 5, 8, 2, 3, 2, 6, 2, 6, 5, 5, 6, 4, 7, 6, 3, 3, 3, 2, 9, 4, 2, 1, 0, 1, 2, 3, 1, 1, 1, 2, 2, 2, 1, 1, 0, 1, 0, 6, 3, 6, 2, 2, 2, 2, 1, 2, 4, 2, 2, 4, 2, 3, 1, 2, 2, 3, 4, 0, 4, 4, 2, 2, 0, 3, 2, 4, 0, 4, 5, 2],
    "sep": [6, 4, 7, 2, 9, 7, 4, 4, 2, 9, 4, 6, 5, 6, 5, 8, 5, 8, 7, 5, 4, 3, 6, 8, 2, 6, 5, 4, 5, 5, 4, 9, 9, 8, 3, 11, 5, 11, 4, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "one_big": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 40],
    "latdriv": [20, 2, 4, 10, 3, 0, 1, 2, 2, 0, 3, 4, 5, 1, 7, 11, 1, 9, 4, 0, 2, 7, 0, 0, 0, 3, 4, 3, 3, 7, 1, 3, 6, 0, 2, 7, 1, 3, 1, 6, 1, 6, 2, 5, 6, 7, 6, 0, 11, 12, 2, 11, 0, 5, 5, 4, 2, 6, 4, 4, 1, 0, 2, 1, 5, 1, 1, 3, 5, 0, 0, 1, 5, 7, 2, 1, 1, 0, 3, 2, 2, 1, 2, 3, 4, 3, 7, 2, 1, 0],
    "sparse3": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1],
    "const": [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
}
LAT = np.array([2.138, 0.272, -0.675, 1.782, -0.125, -1.439, -1.506, -0.159, -0.705, -0.401, -0.601, -0.58, -0.277, -2.138, 1.688, 1.469, 0.201, 1.419, 0.964, -0.947, 0.403, 1.316, -0.901, -0.9, -0.726, -0.193, 0.457, -0.025, 0.019, 1.624, -0.682, 0.055, 1.024, -2.197, -0.775, 0.59, -1.998, -0.051, -1.89, 1.046, 0.363, 0.684, -0.16, 0.935, 1.073, 0.532, 0.203, -2.767, 1.542, 1.451, -1.37, 0.672, 0.06, 0.722, -0.017, 0.332, -1.217, 1.789, 0.964, -0.279, 0.067, -0.468, -0.105, -0.297, 0.461, 0.045, -1.946, 1.003, 1.512, -0.082, -2.189, -0.54, 0.695, 0.242, -0.06, -0.397, -0.886, -1.228, 0.753, -0.227, 0.202, -0.655, -0.578, 0.325, 0.543, 0.254, 0.809, -0.615, -0.268, -0.06])

#: GLMDETest's p-values; genes it drops (two_each, one_big: under 3 cells in
#: both groups; const: no variance) are left out.
SEURAT = {
    "nb": {
        "rare_a": "0x1.a00d9f438cf5bp-3",
        "rare_b": "0x1.9481e2a377ce8p-1",
        "overdisp": "0x1.ed00eb135df43p-9",
        "poislike": "0x1.dd6707ab661dfp-20",
        "sep": "0x1.fd669f66550cbp-1",
        "latdriv": "0x1.24f87a332a257p-1",
        "sparse3": "0x1.91bb4a409b4f7p-1",
    },
    "nb_lat": {
        "rare_a": "0x1.ec9e41b3d9d86p-3",
        "rare_b": "0x1.980c6da7335aep-1",
        "overdisp": "0x1.9495d81d4973fp-9",
        "poislike": "0x1.14e0a957a990ap-19",
        "sep": "0x1.fd666cf6a7199p-1",
        "latdriv": "0x1.46513815a67bp-1",
        "sparse3": "0x1.a7257bee22afcp-1",
    },
    "pois": {
        "rare_a": "0x1.50587bc06c435p-16",
        "rare_b": "0x1.6324445e0e56p-1",
        "overdisp": "0x1.317f2f924e3b9p-34",
        "poislike": "0x1.dc6fe23c8528dp-20",
        "sep": "0x1.fbe691ba2ef2ap-1",
        "latdriv": "0x1.3fb70cf24ef13p-2",
        "sparse3": "0x1.91baaa34b9b9bp-1",
    },
    "pois_lat": {
        "rare_a": "0x1.b3aa6317df0dfp-15",
        "rare_b": "0x1.5c90d17603032p-1",
        "overdisp": "0x1.8ea2a5748003p-34",
        "poislike": "0x1.1459abacba0f6p-19",
        "sep": "0x1.fbe640fa37186p-1",
        "latdriv": "0x1.44cbca4974eb6p-1",
        "sparse3": "0x1.a724ed882dd12p-1",
    },
}


@pytest.fixture(scope="module")
def bundle():
    counts, genes, cells = read_10x(D)
    meta = pd.read_csv(D / "metadata.csv", index_col=0).loc[cells]
    obj = tc.create_truecell_object(counts=counts, feature_names=genes,
                                    cell_names=cells, meta_data=meta)
    tc.normalize_data(obj)
    obj.idents = pd.Categorical(obj.meta_data["type"])
    return obj


def _markers(obj, test):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return tc.find_markers(obj, "Tc", "Mono", test_use=test,
                               features=R["variable_features"])


def test_negbinom_p_values_are_seurats_on_the_bundle(bundle):
    ref = R["runs"]["negbinom_scale"]
    ours = _markers(bundle, "negbinom")
    theirs = pd.Series(ref["p_val"], index=ref["genes"])
    assert sorted(ours.index) == sorted(theirs.index)
    np.testing.assert_allclose(ours["p_val"], theirs.loc[ours.index], rtol=1e-7, atol=0)


def test_the_rare_genes_are_where_glm_nb_stopped(bundle):
    """The three genes of the issue, 1e8-fold off before."""
    ref = R["runs"]["negbinom_scale"]
    theirs = pd.Series(ref["p_val"], index=ref["genes"])
    ours = _markers(bundle, "negbinom")["p_val"]
    for gene in ("G082", "G084", "G085"):
        assert ours[gene] == pytest.approx(theirs[gene], rel=1e-9, abs=0)


def test_poisson_p_values_are_glms(bundle):
    ours = _markers(bundle, "poisson")["p_val"]
    for gene, p in POISSON_BUNDLE.items():
        assert ours[gene] == pytest.approx(float.fromhex(p), rel=1e-10, abs=0)


@pytest.mark.parametrize("run", ["nb", "nb_lat", "pois", "pois_lat"])
def test_synthetic_genes_match_glmdetest(run):
    fn = _negbinom_pvalue if run.startswith("nb") else _poisson_pvalue
    latent = LAT[:, None] if run.endswith("_lat") else None
    group = np.r_[np.ones(40), np.zeros(50)]
    for gene, counts in SYNTH.items():
        p = fn(np.array(counts, dtype=float), group, latent)
        if gene in SEURAT[run]:
            # poislike's theta runs to 1e4, where last-bit differences show.
            assert p == pytest.approx(float.fromhex(SEURAT[run][gene]), rel=1e-8, abs=0), gene
        else:
            assert p == 1.0, gene


K = np.full(90, 3.7)
IN_2 = np.r_[np.zeros(40), np.ones(50)]
#: Covariates with a column that depends on others, and the run it leaves unchanged.
#: GLMDETest with each of these gives the constants of ``SEURAT`` to the last bit.
DEPENDENT = {
    "constant": ([K], ""),
    "batch is group 2": ([IN_2], ""),
    "batch is group 1": ([1 - IN_2], ""),
    "constant, covariate": ([K, LAT], "_lat"),
    "covariate, constant": ([LAT, K], "_lat"),
    "covariate twice": ([LAT, 2 * LAT + 1], "_lat"),
}


@pytest.mark.parametrize("test", ["nb", "pois"])
@pytest.mark.parametrize("name", DEPENDENT)
def test_a_dependent_covariate_changes_nothing(name, test):
    """R leaves out a column that depends on earlier ones. truecell solved the singular
    system instead, and its p-value was whatever rounding made of it."""
    columns, run = DEPENDENT[name]
    fn = _negbinom_pvalue if test == "nb" else _poisson_pvalue
    for gene, want in SEURAT[test + run].items():
        p = fn(np.array(SYNTH[gene], dtype=float), 1 - IN_2, np.column_stack(columns))
        assert p == pytest.approx(float.fromhex(want), rel=1e-8, abs=0), gene


@pytest.mark.parametrize("before, run", [([K], ""), ([K, LAT], "_lat"), ([LAT, 2 * LAT], "_lat")])
def test_a_dependent_column_before_the_group_is_left_out_too(before, run):
    """R's glm.nb and glm with the group last in the formula: the values of ``SEURAT``
    again, to 1e-12 for these three genes."""
    X = np.column_stack([np.ones(90), *before, IN_2])
    group = X.shape[1] - 1
    for gene in ("overdisp", "rare_a", "sep"):
        y = np.array(SYNTH[gene], dtype=float)
        for p, test in ((_glm_nb.wald_pvalue(y, X, group), "nb"),
                        (_glm_nb.poisson_wald_pvalue(y, X, group), "pois")):
            want = float.fromhex(SEURAT[test + run][gene])
            assert p == pytest.approx(want, rel=1e-8, abs=0), (gene, test)


def test_a_left_out_column_has_no_p_value():
    """R prints NA for it: the second of two columns that say the same."""
    X = np.column_stack([np.ones(90), IN_2, 1 - IN_2])
    y = np.array(SYNTH["overdisp"], dtype=float)
    fit = _glm_nb.glm_fit(y, X)
    assert np.isnan(fit.coef[2]) and np.isnan(fit.se[2]) and np.isfinite(fit.coef[:2]).all()
    assert np.isnan(_glm_nb.poisson_wald_pvalue(y, X, 2))


def test_a_repeated_column_is_found_when_a_group_has_no_counts():
    """CACNA2D3 of the glm.nb reference data is zero throughout one group, whose weights
    fall to 1e-9. Judged on the weighted columns alone, rounding makes the repeated
    column look independent and the standard errors 1e13."""
    data = json.loads((DATA / "negbinom_reference_counts.json").read_text())
    y = np.array(data["counts"][data["genes"].index("CACNA2D3")], dtype=float)
    group = np.array(data["group"], dtype=float)
    ones = np.ones(group.size)
    for g in (group, 1 - group):
        plain = _glm_nb.glm_fit(y, np.column_stack([ones, g]))
        for extra in (g, 1 - g):
            fit = _glm_nb.glm_fit(y, np.column_stack([ones, g, extra]))
            assert fit.rank == 2
            np.testing.assert_allclose(fit.se[:2], plain.se, rtol=1e-9)


#: Drawn in R (set.seed(235), rnbinom); 20 cells a group, two covariates like
#: nCount_RNA and percent.mt. GLMDETest(test.use = "negbinom") drops the first two genes,
#: whose fits stop with an error, and gives the third the p-value below.
DIVERGING = {
    "weights": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 22, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
    "deviance": [9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 37, 0, 0, 0],
    "fits": [0, 1, 1, 1, 5, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 1, 0, 0, 0, 4, 0, 8, 0, 0, 0, 2, 0, 0, 7, 3, 3, 0, 0, 0, 1, 0, 7],
}
DIVERGING_LATENT = np.array([
    [4699, 2228, 1526, 4076, 1901, 1124, 1094, 1875, 1507, 1702, 1571, 1584, 1788, 850, 3926, 3596, 2165, 3525, 2939, 1368, 2348, 3382, 1394, 1394, 1495, 1850, 2399, 1978, 2013, 3826, 1521, 2043, 3010, 830, 1465, 2530, 899, 1958, 938, 3037],
    [3.21, 2.04, 3.77, 4.86, 2.18, 2.07, 4.13, 0.29, 4.29, 2.15, 3.51, 4.63, 2.9, 2.68, 0.01, 0.63, 4.69, 0.38, 4.63, 4.41, 0.43, 4.66, 3.75, 2.96, 2.62, 1.6, 3.82, 4.23, 2.47, 1.18, 3.15, 3.49, 0.56, 0.48, 4.82, 3.07, 4.16, 3.6, 1.95, 3.78],
]).T


@pytest.mark.parametrize("gene", ["weights", "deviance"])
def test_a_diverging_fit_fails_cleanly(gene):
    """With covariates, the means of a rare gene can overflow. Nine of PBMC 3k's genes did
    with nCount_RNA and percent.mt (CXCL3, MVD), Seurat drops the same nine, and
    find_markers crashed on them with "array must not contain infs or NaNs"."""
    group = np.r_[np.ones(20), np.zeros(20)]
    y = np.array(DIVERGING[gene], dtype=float)
    with pytest.raises(_glm_nb.FitFailed):
        _glm_nb.fit(y, np.column_stack([np.ones(40), 1 - group, DIVERGING_LATENT]))
    assert _negbinom_pvalue(y, group, DIVERGING_LATENT) == 1.0


def test_a_gene_beside_the_diverging_ones_is_fitted():
    group = np.r_[np.ones(20), np.zeros(20)]
    p = _negbinom_pvalue(np.array(DIVERGING["fits"], dtype=float), group, DIVERGING_LATENT)
    assert p == pytest.approx(float.fromhex("0x1.98706ab56fcb6p-4"), rel=1e-8, abs=0)


def test_glm_nb_errors_where_r_does():
    """A constant gene has no Pearson variance to start theta from; R stops with an error."""
    X = np.column_stack([np.ones(90), np.r_[np.zeros(40), np.ones(50)]])
    with pytest.raises(_glm_nb.FitFailed):
        _glm_nb.fit(np.full(90, 2.0), X)


def test_theta_where_glm_nb_left_it():
    """rare_a: glm.nb returns theta 0x1.6c368493a1744p-6 (0.0222)."""
    X = np.column_stack([np.ones(90), np.r_[np.zeros(40), np.ones(50)]])
    fit = _glm_nb.fit(np.array(SYNTH["rare_a"], dtype=float), X)
    assert fit.theta == pytest.approx(float.fromhex("0x1.6c368493a1744p-6"), rel=1e-12, abs=0)
