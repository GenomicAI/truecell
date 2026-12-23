"""SCTransform fidelity against R's sctransform / MASS.

Every ``R = ...`` constant below was produced by running R 4.6.1 (sctransform
0.4.3, MASS 7.3) on the *exact* arrays ``_fixtures()`` builds. The inputs come
from ``numpy.random.default_rng``, whose PCG64 stream is stable across NumPy
versions and platforms, so the fixtures regenerate identically without shipping
data files and without needing R at test time. To refresh them, dump the arrays
to text and feed them to the matching R function.

Why this file exists: truecell's SCT model was silently wrong. Its Poisson GLM was
faithful (intercept and slope matched R at Spearman 1.0), but a moment estimator
stood in for ``theta.ml``, the regularization was smoothed against the arithmetic
rather than the geometric gene mean and targeted log(theta) rather than the
overdispersion factor, and residual variance was computed from residuals clipped
at sqrt(N/30) instead of sqrt(N). Together those flattened every residual: on
PBMC 3k the regularized theta came out *anti*-correlated with R's (Spearman
-0.89), residual variance ranked essentially at random against R (-0.07), and
only 414 of 3,000 variable features agreed. The tutorial's SCT run resolved 9
clusters where R found 12 and — the tell — fewer than the 11 from plain
log-normalization, inverting the vignette's whole point.

The end-to-end numbers are not asserted here: they need the cached PBMC 3k
download and take minutes (see tests/test_tutorial_smoke.py). What these pin are
the numerical primitives that made the model wrong, each against R directly.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from truecell.preprocessing import percentage_feature_set
from truecell.reduction import run_pca
from truecell.sctransform import (
    _bw_nrd,
    _bw_sj,
    _dispersion_par,
    _fit_nb_offset,
    _fit_poisson,
    _ksmooth_normal,
    _row_gmean,
    _row_mean_var,
    _theta_from_dispersion_par,
    _theta_ml,
    sctransform,
)
from truecell.truecell import create_truecell_object


def _fixtures():
    """Regenerate the exact arrays R was run on.

    The draw *order* is load-bearing: these all share one PCG64 stream, so
    reproducing R's inputs means reproducing this sequence. Keep it in sync with
    whatever script last generated the constants below.
    """
    rng = np.random.default_rng(0)
    f = {}
    f["x_norm"] = rng.normal(0, 1, 200)
    f["x_bimodal"] = np.concatenate([rng.normal(0, 1, 150), rng.normal(4, 0.5, 50)])
    f["x_gamma"] = rng.gamma(2.0, 1.0, 300)
    f["kx"] = np.sort(rng.uniform(0, 10, 100))
    f["ky"] = np.sin(f["kx"]) + rng.normal(0, 0.2, 100)
    f["mu1"] = np.repeat([0.5, 2.0, 10.0], 100)
    f["y1"] = rng.negative_binomial(1.5, 1.5 / (1.5 + f["mu1"])).astype(float)
    f["mu2"] = np.repeat([0.2, 1.0, 5.0], 100)
    f["y2"] = rng.negative_binomial(0.4, 0.4 / (0.4 + f["mu2"])).astype(float)
    f["mat"] = rng.poisson(1.5, size=(50, 20)).astype(float)
    return f


FIX = _fixtures()


# ----------------------------------------------------------------------
# bw.SJ / bw.nrd — bandwidth selection
# ----------------------------------------------------------------------


def test_bw_sj_matches_r():
    """R's bw.SJ, which SciPy has no equivalent of.

    The bandwidth sets how hard each gene's fitted parameters are pulled toward
    the trend, so a "close enough" substitute would shift every residual;
    Silverman's rule on the normal sample gives 0.354 against bw.SJ's 0.391.

    R stops uniroot at tol=0.1*lower, well short of the exact root, and that
    stopping point is the bandwidth (#263: solving tightly instead moved it by
    up to 0.3 %). Above 500 points R bins the points before counting pairs;
    the 700-point sample takes that path. R values from ``bw.SJ`` on the same
    arrays, R 4.6.1.
    """
    assert _bw_sj(FIX["x_norm"]) == pytest.approx(0.39102976823982527, rel=1e-12)
    # bimodal: the solve-the-equation step must find the *right* root, so a
    # bracketing bug shows here and not on the unimodal samples.
    assert _bw_sj(FIX["x_bimodal"]) == pytest.approx(0.366574506835, rel=5e-3)
    assert _bw_sj(FIX["x_gamma"]) == pytest.approx(0.26069552355527065, rel=1e-12)
    x700 = np.random.default_rng(263).normal(0, 1, 700)
    assert _bw_sj(x700) == pytest.approx(0.27464555231813043, rel=1e-12)


def test_bw_nrd_matches_r():
    """R's bw.nrd — weights the step-1 gene sample toward the sparse tails.

    The gamma sample is here on purpose: bw.nrd divides the IQR by 1.34 while
    bw.SJ uses 1.349, and the two only diverge when the IQR term wins the min().
    On the normal sample sd() wins either way, so it cannot see the difference —
    this pair caught exactly that bug during the port.
    """
    assert _bw_nrd(FIX["x_norm"]) == pytest.approx(0.353991260460, rel=1e-9)
    assert _bw_nrd(FIX["x_gamma"]) == pytest.approx(0.384197300833, rel=1e-9)


# ----------------------------------------------------------------------
# ksmooth — the regularizing smoother
# ----------------------------------------------------------------------


def test_ksmooth_normal_matches_r():
    """R's ksmooth(kernel="normal"), which replaced a lowess call.

    R scales the kernel so its quartiles land at +/-0.25*bandwidth (sd =
    0.3706506*bandwidth) and truncates at 4 sd. Passing the bandwidth straight in
    as a standard deviation would silently over-smooth by ~2.7x.
    """
    got = _ksmooth_normal(FIX["kx"], FIX["ky"], np.array([0.5, 2.5, 5.0, 7.5, 9.5]),
                          bandwidth=1.5)
    assert got == pytest.approx([0.765303001477, 0.512248191167, -0.898102318480,
                                 0.892481226545, 0.403320441329], rel=1e-9)


# ----------------------------------------------------------------------
# theta.ml — the NB dispersion MLE
# ----------------------------------------------------------------------


def test_theta_ml_matches_r():
    """MASS::theta.ml, which replaced a method-of-moments estimator.

    This is the defect that mattered most. The moment estimator ranked genes
    almost independently of the MLE (Spearman 0.18 against R on PBMC 3k) and its
    denominator went negative on a third of genes, pinning them at the theta
    ceiling.
    """
    assert _theta_ml(FIX["y1"][None, :], FIX["mu1"][None, :])[0] == pytest.approx(
        1.266822522075, rel=1e-6)
    assert _theta_ml(FIX["y2"][None, :], FIX["mu2"][None, :])[0] == pytest.approx(
        0.348714279929, rel=1e-6)


def test_theta_ml_is_vectorised_over_genes():
    """Rows must stay independent — the batched form is not a shared fit."""
    rng = np.random.default_rng(3)
    mu = np.repeat([1.0, 4.0], 150)
    Y = np.stack([rng.negative_binomial(s, s / (s + mu)) for s in (0.5, 2.0, 8.0)])
    Y = Y.astype(float)
    MU = np.stack([mu, mu, mu])

    together = _theta_ml(Y, MU)
    apart = np.array([_theta_ml(Y[i:i + 1], MU[i:i + 1])[0] for i in range(3)])
    assert together == pytest.approx(apart, rel=1e-12)
    # and it recovers the ordering of the true dispersions
    assert together[0] < together[1] < together[2]


# ----------------------------------------------------------------------
# od_factor — what gets smoothed
# ----------------------------------------------------------------------


def test_dispersion_par_round_trips_through_theta():
    """The smoothed quantity must invert back to theta exactly.

    R smooths log10(1 + gmean/theta) and then recovers theta as
    gmean/(10^disp - 1). If the pair ever drift apart, every regularized theta is
    silently wrong while everything still runs.
    """
    log10_gmean = np.log10(np.array([0.001, 0.01, 0.1, 1.0, 10.0, 100.0]))
    theta = np.array([0.05, 0.3, 1.0, 4.0, 25.0, 500.0])
    disp = _dispersion_par(log10_gmean, theta)
    assert _theta_from_dispersion_par(log10_gmean, disp) == pytest.approx(theta, rel=1e-9)


def test_dispersion_par_is_the_od_factor_not_log_theta():
    """Pins R's theta_regularization="od_factor" against the "log_theta" option.

    truecell used to smooth log10(theta). The two agree only in the limit where
    gmean/theta dominates, so a fixture with a *low* gmean separates them — which
    is most genes in a real count matrix.
    """
    log10_gmean = np.log10(np.array([0.01, 0.01]))
    theta = np.array([0.5, 50.0])
    got = _dispersion_par(log10_gmean, theta)
    assert got == pytest.approx(np.log10(1.0 + 0.01 / theta), rel=1e-12)
    assert not np.allclose(got, np.log10(theta)), "this is log_theta, not od_factor"


def test_dispersion_par_is_monotone_decreasing_in_theta():
    """More overdispersion (smaller theta) => larger od factor.

    The property the smoother relies on; inverting it is what turned R's
    Spearman +0.96 into truecell's -0.89.
    """
    theta = np.array([0.01, 0.1, 1.0, 10.0, 100.0])
    disp = _dispersion_par(np.full(5, np.log10(0.5)), theta)
    assert np.all(np.diff(disp) < 0)


# ----------------------------------------------------------------------
# gene summaries
# ----------------------------------------------------------------------


def test_row_gmean_matches_r():
    """sctransform's row_gmean. The regularization x-axis is log10 of *this*.

    truecell previously smoothed against the arithmetic mean, which on sparse
    counts is a different quantity entirely (median log10 -1.59 vs -1.77 on
    PBMC 3k) and so put every gene in the wrong neighbourhood.
    """
    got = _row_gmean(sp.csr_matrix(FIX["mat"]), eps=1.0)
    assert got[:5] == pytest.approx(
        [1.069360948862, 1.391111754785, 0.988368502418,
         0.898148223767, 1.062694036697], rel=1e-9)
    assert got.sum() == pytest.approx(59.655085846863, rel=1e-9)


def test_row_gmean_differs_from_arithmetic_mean_on_sparse_counts():
    """Why it matters: on sparse counts the two are not interchangeable."""
    counts = np.zeros((2, 100))
    counts[0, :5] = 40.0     # rare and bright
    counts[1, :] = 2.0       # ubiquitous and dim
    gm = _row_gmean(sp.csr_matrix(counts), eps=1.0)
    am = counts.mean(axis=1)
    assert gm[0] < am[0] / 5          # sparsity crushes the geometric mean
    assert gm[1] == pytest.approx(am[1])   # a constant row: the two agree


def test_row_mean_and_var_match_dense():
    rng = np.random.default_rng(4)
    m = rng.poisson(0.7, size=(30, 80)).astype(float)
    mean, var = _row_mean_var(sp.csr_matrix(m))
    np.testing.assert_array_equal(mean, m.sum(axis=1) / 80)
    assert var == pytest.approx(m.var(axis=1, ddof=1), rel=1e-10)


def _tied_counts():
    """200 genes whose variance equals their mean exactly, and 100 overdispersed ones."""
    rng, n, tied = np.random.default_rng(263), 30, []
    while len(tied) < 200:
        x = rng.poisson(np.exp(rng.uniform(-1.0, 1.8, 5000))[:, None], (5000, n))
        total, squares = x.sum(axis=1), (x * x).sum(axis=1)
        tied += list(x[(n * squares == total * (total + n - 1)) & ((x > 0).sum(axis=1) > 5)])
    mean = np.exp(rng.uniform(0.0, 3.0, 100))[:, None] * rng.lognormal(0.0, 0.3, n)
    return np.vstack([*tied[:200], rng.negative_binomial(1.0, 1.0 / (1.0 + mean))]).astype(float)


def test_genes_whose_variance_equals_their_mean():
    """v2 models a gene as Poisson unless its variance is above its mean. For these the
    last bit decides, so the sums are rounded as R rounds them (#263)."""
    r = json.loads((Path(__file__).parent / "data" / "sct_ties_r_reference.json").read_text())
    counts = _tied_counts()
    mean, var = _row_mean_var(sp.csr_matrix(counts))
    np.testing.assert_array_equal(var[:200], [float.fromhex(v) for v in r["variance"][:200]])
    above = var[:200] > mean[:200]
    assert 50 < above.sum() < 150
    obj = create_truecell_object(
        counts=sp.csc_matrix(counts), assay="RNA", min_cells=0, min_features=0,
        feature_names=[f"g{i}" for i in range(300)], cell_names=[f"c{i}" for i in range(30)])
    sctransform(obj, min_cells=0)
    theta = np.array([float(v) for v in r["theta"]])
    np.testing.assert_allclose(obj.assays["SCT"].meta_data["theta"], theta, rtol=1e-6)
    np.testing.assert_array_equal(np.isinf(theta[:200]), ~above)


# ----------------------------------------------------------------------
# v2 offset fit
# ----------------------------------------------------------------------


def test_fit_nb_offset_matches_r_glm_nb():
    """v2's per-gene fit is R's glm.nb(y ~ 1 + offset(log_umi)).

    Reference generated with the same arrays this rebuilds (R prints 12
    digits). Before #263 the fit stopped by its own rules and agreed to 1e-3.
    """
    rng = np.random.default_rng(7)
    n = 400
    umi = np.round(np.exp(rng.normal(np.log(3000), 0.4, n)))
    mu = np.exp(np.log(2e-4) + np.log(umi))
    y = rng.negative_binomial(1.2, 1.2 / (1.2 + mu)).astype(float)

    b0, theta = _fit_nb_offset(y[None, :], np.log10(umi), gene_chunk=500)
    assert b0[0] == pytest.approx(-8.707863138517, rel=1e-11)
    assert theta[0] == pytest.approx(2.215043455562, rel=1e-10)


# ----------------------------------------------------------------------
# the two clip ranges — the defect that cost 3 clusters
# ----------------------------------------------------------------------


def _object(n_cells=300, n_genes=60, seed=5):
    rng = np.random.default_rng(seed)
    counts = rng.poisson(1.0, size=(n_genes, n_cells)).astype(float)
    counts[0, :] = 0.0
    counts[0, :10] = 3000.0          # a rare, bright marker
    return create_truecell_object(
        counts=sp.csr_matrix(counts), assay="RNA", min_cells=0, min_features=0,
        project="spike", feature_names=[f"g{i}" for i in range(n_genes)],
        cell_names=[f"c{i}" for i in range(n_cells)],
    )


def _row_range(x):
    return x.max(axis=1) - x.min(axis=1)


def _recomputed_scale_data(obj, flavor, clip, centre=True):
    """scale.data rebuilt from the stored model: Pearson residuals of the
    counts under each gene's fitted NB, clipped at +/-clip, then centred.

    Exact, so a wrong clip or order of steps shows however small the data."""
    sct = obj.assays["SCT"]
    counts = obj.assays["RNA"].layers["counts"].tocsr()
    rows = list(sct._layer_features["scale.data"])
    genes = list(obj.assays["RNA"]._all_feature_names)
    y = counts[[genes.index(g) for g in rows]].toarray()
    log_umi = sct.misc["SCTModel.list"]["model1"]["cell_attributes"]["log_umi"].to_numpy()
    md = sct.meta_data.loc[rows]
    mu = np.exp(np.clip(md["(Intercept)"].to_numpy()[:, None]
                        + md["log_umi"].to_numpy()[:, None] * log_umi, -30, 30))
    var = mu + mu ** 2 / md["theta"].to_numpy()[:, None]
    if flavor == "v2":  # sctransform's v2 variance floor
        var = np.maximum(var, (np.median(counts.data) / 5) ** 2)
    r = np.clip((y - mu) / np.sqrt(var), -clip, clip)
    return r - r.mean(axis=1, keepdims=True) if centre else r


def _scale_data(obj):
    sd = obj.assays["SCT"].layers["scale.data"]
    return sd.toarray() if sp.issparse(sd) else np.asarray(sd)


@pytest.mark.parametrize("flavor", ["v1", "v2"])
def test_residual_variance_ignores_the_scale_data_clip(flavor):
    """R uses two different clips; using the tighter one for both is the bug.

    Residual *variance* — which ranks the variable features — is computed from
    residuals clipped at sqrt(N). Only the stored scale.data is clipped to the
    much tighter sqrt(N/30) (or a caller's clip_range). So residual variance must
    be *invariant* to clip_range.

    truecell previously fed clip_range into both, capping residual variance at 8.05
    on PBMC 3k where R reached 71.75 and leaving the ranking uncorrelated with
    R's (Spearman -0.07). Under that code this test fails: res_var tracks the
    clip. Asserting invariance pins the two clips apart without depending on any
    particular dataset.
    """
    tight, wide = _object(), _object()
    sctransform(tight, n_features=20, min_cells=0, seed=0, vst_flavor=flavor,
                clip_range=(-1.0, 1.0))
    sctransform(wide, n_features=20, min_cells=0, seed=0, vst_flavor=flavor,
                clip_range=(-40.0, 40.0))

    rv_tight = tight.assays["SCT"].meta_data["residual_variance"]
    rv_wide = wide.assays["SCT"].meta_data["residual_variance"]
    assert rv_tight.values == pytest.approx(rv_wide.values, rel=1e-12), (
        "residual_variance changed with clip_range — it must come from the "
        "sqrt(N) clip, not the scale.data clip"
    )
    # and the clip really was in force for scale.data, so the above is not
    # vacuously true because clip_range was ignored altogether.
    for obj, clip in ((tight, 1.0), (wide, 40.0)):
        assert np.abs(_scale_data(obj) - _recomputed_scale_data(obj, flavor, clip)).max() < 1e-10
    assert _row_range(_scale_data(wide)).max() > 2.0


@pytest.mark.parametrize("flavor", ["v1", "v2"])
def test_scale_data_defaults_to_the_tight_seurat_clip(flavor):
    """The other half: scale.data defaults to sqrt(N/30), as Seurat does."""
    obj = _object()
    n = len(obj.cell_names())
    sctransform(obj, n_features=20, min_cells=0, seed=0, vst_flavor=flavor)
    expected = _recomputed_scale_data(obj, flavor, np.sqrt(n / 30.0))
    assert np.abs(_scale_data(obj) - expected).max() < 1e-10
    # and the default is not the sqrt(N) clip used to rank features
    wider = _recomputed_scale_data(obj, flavor, np.sqrt(n))
    assert np.abs(_scale_data(obj) - wider).max() > 1e-3


@pytest.mark.parametrize("flavor", ["v1", "v2"])
def test_scale_data_is_centred_after_the_clip(flavor):
    """Seurat's SCTransform centres the clipped residuals (do.center = TRUE);
    run_pca does not centre, so uncentred residuals gave PCA an extra
    component. On PBMC 3k, Seurat 6.0.1's largest gene mean is 9e-15, and 5,315
    stored values pass the sqrt(N/30) clip by their gene's mean."""
    obj = _object()
    n = len(obj.cell_names())
    sctransform(obj, n_features=20, min_cells=0, seed=0, vst_flavor=flavor)
    sd = _scale_data(obj)
    assert np.abs(sd.mean(axis=1)).max() < 1e-12
    # clipped first, then centred: values pass the clip by their gene's mean,
    # and the stored matrix is exactly the clip-then-centre one
    clip = np.sqrt(n / 30.0)
    assert np.abs(sd).max() > clip
    assert np.abs(sd - _recomputed_scale_data(obj, flavor, clip)).max() < 1e-10


@pytest.mark.parametrize("flavor", ["v1", "v2"])
def test_do_center_false_keeps_the_clipped_residuals_uncentred(flavor):
    """Seurat's do.center = FALSE: the clipped residuals as they are."""
    obj = _object()
    n = len(obj.cell_names())
    sctransform(obj, n_features=20, min_cells=0, seed=0, vst_flavor=flavor, do_center=False)
    sd = _scale_data(obj)
    clip = np.sqrt(n / 30.0)
    assert np.abs(sd).max() <= clip + 1e-12
    assert np.abs(sd.mean(axis=1)).max() > 1e-3
    assert np.abs(sd - _recomputed_scale_data(obj, flavor, clip, centre=False)).max() < 1e-10


def _planted_counts():
    """300 genes x 450 cells, three planted cell types (30 markers each)."""
    rng = np.random.default_rng(184)
    n_genes, n_cells = 300, 450
    kind = np.arange(n_cells) % 3
    depth = rng.lognormal(0.0, 0.35, n_cells)
    base = rng.gamma(0.7, 1.5, n_genes) + 0.05
    boost = np.where(np.arange(n_genes)[:, None] // 30 == kind[None, :], 4.0, 1.0)
    return rng.poisson(base[:, None] * boost * depth[None, :]).astype(float)


def test_pca_on_default_sct_has_no_extra_component():
    """Seurat 6.0.1 SCTransform (v2, no vars.to.regress) then RunPCA on
    `_planted_counts()`: tests/data/make_sct_centre_reference.R. Two planted
    components, then noise at about 1.6. Uncentred residuals put the gene means
    in as a third component of 3.76. Until #263 PCs 1 and 2 were 8 to 11 % off
    Seurat's, from the regularized theta of some genes."""
    r_stdev = np.array([5.97813082263815, 5.55340013603475, 1.59678888861538,
                        1.58836669496526, 1.57188492865947, 1.56678649930669])
    counts = _planted_counts()
    obj = create_truecell_object(
        counts=sp.csc_matrix(counts), assay="RNA", min_cells=0, min_features=0,
        feature_names=[f"g{i}" for i in range(counts.shape[0])],
        cell_names=[f"c{i}" for i in range(counts.shape[1])])
    sctransform(obj, vst_flavor="v2", min_cells=0)
    run_pca(obj, n_pcs=10)
    stdev = obj.reductions["pca"].stdev[:6]
    np.testing.assert_allclose(stdev, r_stdev, rtol=1e-6)


def test_scale_data_is_centred_with_vars_to_regress_too():
    obj = _object()
    obj.meta_data["noise"] = np.random.default_rng(3).normal(size=len(obj.cell_names()))
    sctransform(obj, n_features=20, min_cells=0, seed=0, vars_to_regress=["noise"])
    assert np.abs(_scale_data(obj).mean(axis=1)).max() < 1e-12


# ----------------------------------------------------------------------
# flavors
# ----------------------------------------------------------------------


def test_v2_marks_non_overdispersed_genes_poisson():
    """v2 excludes genes with variance <= mean and models them as pure Poisson.

    v1 regularizes every gene, so the same gene keeps a finite theta there. This
    is what R's "excluding poisson genes" v2 message refers to.
    """
    rng = np.random.default_rng(9)
    n_cells = 300
    counts = rng.poisson(3.0, size=(40, n_cells)).astype(float)  # var ~= mean
    counts[1] = rng.negative_binomial(0.3, 0.3 / (0.3 + 5.0), n_cells)

    def build():
        return create_truecell_object(
            counts=sp.csr_matrix(counts), assay="RNA", min_cells=0, min_features=0,
            project="p", feature_names=[f"g{i}" for i in range(40)],
            cell_names=[f"c{i}" for i in range(n_cells)])

    v2 = build()
    sctransform(v2, n_features=10, min_cells=0, seed=0, vst_flavor="v2")
    assert np.isinf(v2.assays["SCT"].meta_data["theta"]["g0"]), \
        "a Poisson gene should get theta=inf under v2"

    v1 = build()
    sctransform(v1, n_features=10, min_cells=0, seed=0, vst_flavor="v1")
    assert np.isfinite(v1.assays["SCT"].meta_data["theta"]["g0"]), \
        "v1 regularizes every gene"


def test_default_flavor_is_v2_matching_seurat5():
    """Seurat 5's SCTransform defaults to vst.flavor="v2"; so do we.

    Pinned because the default silently decides which algorithm users get, and
    the two give materially different models.
    """
    default, v2 = _object(), _object()
    sctransform(default, n_features=20, min_cells=0, seed=0)
    sctransform(v2, n_features=20, min_cells=0, seed=0, vst_flavor="v2")
    assert default.assays["SCT"].meta_data["theta"].equals(
        v2.assays["SCT"].meta_data["theta"])


def test_unknown_flavor_raises():
    with pytest.raises(ValueError, match="vst_flavor"):
        sctransform(_object(), min_cells=0, vst_flavor="v3")


def test_vars_to_regress_still_removes_the_covariate():
    """The regression step survives the model rewrite."""
    rng = np.random.default_rng(12)
    n_cells, n_genes = 200, 40
    depth = rng.uniform(0.5, 2.0, n_cells)
    counts = rng.poisson(2.0 * depth[None, :], size=(n_genes, n_cells)).astype(float)
    obj = create_truecell_object(
        counts=sp.csr_matrix(counts), assay="RNA", min_cells=0, min_features=0,
        project="p", feature_names=[f"g{i}" for i in range(n_genes)],
        cell_names=[f"c{i}" for i in range(n_cells)])
    percentage_feature_set(obj, pattern=r"^g0$", col_name="pct")
    sctransform(obj, vars_to_regress=["pct"], n_features=10, min_cells=0, seed=0)

    sd = _scale_data(obj)
    pct = obj.meta_data["pct"].values
    assert pct.std() > 1e-9, "fixture must vary the covariate for this to mean anything"
    corr = [abs(np.corrcoef(row, pct)[0, 1]) for row in sd if row.std() > 1e-9]
    assert np.nanmax(corr) < 0.05


# ----------------------------------------------------------------------
# The per-gene model table — Seurat's SCTModel feature.attributes
# ----------------------------------------------------------------------


def test_model_table_carries_seurats_feature_attribute_columns():
    """The SCT assay exposes the fitted model, under Seurat's own column names.

    These are what `obj[["SCT"]]@SCTModel.list[[1]]@feature.attributes` holds,
    and the tutorial's `--report` pass reads them straight across. Before this,
    truecell stored only three of them, so the fitted intercept and slope — the
    model itself — could not be inspected or compared at all.
    """
    obj = _object()
    sctransform(obj, n_features=20, min_cells=0, seed=0, verbose=False)
    md = obj.assays["SCT"].meta_data
    for col in ("detection_rate", "gmean", "residual_mean", "residual_variance",
                "theta", "(Intercept)", "log_umi"):
        assert col in md.columns, f"{col!r} missing from the SCT model table"
        assert len(md[col]) == len(obj.assays["SCT"]._all_feature_names)


def test_detection_rate_is_the_fraction_of_cells_expressing():
    """Computed independently from the counts, not from the model."""
    obj = _object()
    counts = obj.assays["RNA"].layers["counts"]
    dense = counts.toarray() if sp.issparse(counts) else np.asarray(counts)
    expected = (dense > 0).sum(axis=1) / dense.shape[1]

    sctransform(obj, n_features=20, min_cells=0, seed=0, verbose=False)
    got = obj.assays["SCT"].meta_data["detection_rate"].to_numpy()
    assert got == pytest.approx(expected, abs=1e-12)
    # g0 is zero in all but 10 of the 300 cells, so a wrong axis or a
    # nnz-vs-nonzero slip would show up here rather than averaging out.
    assert got[0] == pytest.approx(10 / 300, abs=1e-12)


def test_v2_pins_the_depth_slope_at_log10():
    """v2 fixes the slope, so `log_umi` is log(10) for every gene — v1 does not.

    Both halves matter: without the v1 arm this would pass on an implementation
    that hard-coded the constant instead of fitting it.
    """
    v2, v1 = _object(), _object()
    sctransform(v2, n_features=20, min_cells=0, seed=0, vst_flavor="v2", verbose=False)
    sctransform(v1, n_features=20, min_cells=0, seed=0, vst_flavor="v1", verbose=False)

    assert v2.assays["SCT"].meta_data["log_umi"].to_numpy() == pytest.approx(
        np.log(10.0), abs=1e-12)
    assert v1.assays["SCT"].meta_data["log_umi"].std() > 1e-6, (
        "v1 fits a free slope, so it must not be constant")


def test_reported_residual_moments_match_residuals_rebuilt_from_the_model():
    """The table must describe the residuals the model actually produces.

    Rebuilds mu from the stored `(Intercept)` and `log_umi`, forms the Pearson
    residual with the stored theta, clips at sqrt(N) as the variance path does,
    and checks the reported mean and variance fall out. This ties the summary
    columns to the coefficients rather than letting the two drift apart.

    The fixture is *not* `_object()`: on that one the largest residual is 6.2
    against a clip of 17.3, so clipped and unclipped agree and the assertion
    says nothing about the clip. Mutation-testing caught that. `g1` here is a
    near-Poisson gene carrying one enormous single-cell spike, which the
    depth-only model cannot absorb, so residuals run past sqrt(N) and the clip
    is load-bearing.
    """
    rng = np.random.default_rng(5)
    n_genes, n_cells = 60, 300
    counts = rng.poisson(1.0, size=(n_genes, n_cells)).astype(float)
    counts[0, :] = 0.0
    counts[0, :10] = 3000.0        # a rare, bright marker, as in _object()
    counts[1, :] = rng.poisson(1.0, size=n_cells)
    counts[1, 0] = 400.0           # one spike the depth model cannot explain
    obj = create_truecell_object(
        counts=sp.csr_matrix(counts), assay="RNA", min_cells=0, min_features=0,
        project="spike", feature_names=[f"g{i}" for i in range(n_genes)],
        cell_names=[f"c{i}" for i in range(n_cells)],
    )
    sctransform(obj, n_features=20, min_cells=0, seed=0, vst_flavor="v1",
                verbose=False)
    md = obj.assays["SCT"].meta_data
    y = counts
    n = y.shape[1]

    log10_umi = np.log10(y.sum(axis=0))
    b0 = md["(Intercept)"].to_numpy()[:, None]
    b1 = md["log_umi"].to_numpy()[:, None]
    theta = md["theta"].to_numpy()[:, None]
    mu = np.exp(b0 + b1 * log10_umi[None, :])
    raw = (y - mu) / np.sqrt(mu + mu * mu / theta)
    z = np.clip(raw, -np.sqrt(n), np.sqrt(n))
    # Without this the clip is untested: if nothing reaches sqrt(N), an
    # implementation that skipped clipping entirely would pass.
    assert np.abs(raw).max() > np.sqrt(n), (
        f"fixture never reaches the clip (max |z| {np.abs(raw).max():.2f} "
        f"vs sqrt(N) {np.sqrt(n):.2f}) — the assertions below would be vacuous")

    assert md["residual_variance"].to_numpy() == pytest.approx(
        z.var(axis=1, ddof=1), rel=1e-8)
    assert md["residual_mean"].to_numpy() == pytest.approx(
        z.mean(axis=1), abs=1e-10)


# ----------------------------------------------------------------------
# #263: the v2 model on structured counts, stage by stage
# ----------------------------------------------------------------------

# sctransform 0.4.3 vst(vst.flavor = "v2") as Seurat 6.0.1's SCTransform runs it
# (glmGamPoi not installed), on `_planted_counts()` written with scipy.io.mmwrite:
# set.seed(1448145); v <- sctransform::vst(m, cell_attr = data.frame(umi =
# colSums(m), log_umi = log10(colSums(m))), vst.flavor = "v2", n_cells = 450,
# return_gene_attr = TRUE, residual_type = "none"); then v$model_pars (step 1),
# v$model_pars_fit and SCTransform's residual_variance. Seurat's SCTransform
# returns the same theta, identical().
R_PLANTED = {
    #        regularized theta    (Intercept)            step-1 theta
    "g3":   (4.181691309572828, -5.178721449469317, 1.8071882061255156),
    "g4":   (4.073743239139218, -5.142378349339407, 1.9020463129939655),
    "g100": (7.498364356694062, -5.668658690450171, 22845.22314570431),
    "g150": (2.4016115008101737, -7.929861199668408, 6.884231374156469),
    "g299": (4.229925505130849, -5.1934998761110505, np.inf),
}
R_PLANTED_RESIDUAL_VARIANCE = {"g3": 1.7182822822813484, "g200": 0.8560127709857479}


def _planted_object():
    counts = _planted_counts()
    return create_truecell_object(
        counts=sp.csc_matrix(counts), assay="RNA", min_cells=0, min_features=0,
        feature_names=[f"g{i}" for i in range(counts.shape[0])],
        cell_names=[f"c{i}" for i in range(counts.shape[1])])


def test_v2_model_on_planted_counts_matches_sctransform():
    """#263: the regularized theta of g3 and g4 was 7.7 and 7.6 against R's 4.2
    and 4.1, and 83 of 300 genes were more than 30 % off. The fit stopped by its
    own rules and capped theta at mean/1e-4, the genes whose moment estimate is under 1e-3 of the fitted theta
    were not set to Inf, and the bandwidth was solved past where R's uniroot
    stops. g299 has an infinite step-1 theta (the moment rule) and a finite
    regularized one: it is overdispersed, so it is smoothed, not Poisson."""
    obj = _planted_object()
    sctransform(obj, vst_flavor="v2")
    md = obj.assays["SCT"].meta_data
    for gene, (theta, intercept, _) in R_PLANTED.items():
        assert md.loc[gene, "theta"] == pytest.approx(theta, rel=1e-7), gene
        assert md.loc[gene, "(Intercept)"] == pytest.approx(intercept, abs=1e-9), gene
    for gene, rv in R_PLANTED_RESIDUAL_VARIANCE.items():
        assert md.loc[gene, "residual_variance"] == pytest.approx(rv, rel=1e-8), gene
    assert np.isinf(md["theta"]).sum() == 38


def test_v2_step1_fit_on_planted_counts_matches_glm_nb():
    """Step 1 alone: glm.nb per gene, then theta = Inf where the moment
    estimate amean^2 / (var - amean) is below 1e-3 of it (g299 and g90). With
    a single such gene sctransform changes none, so the test fits two."""
    counts = _planted_counts()
    log10_umi = np.log10(counts.sum(axis=0))
    rows = [int(g[1:]) for g in R_PLANTED] + [90]
    _, theta = _fit_nb_offset(counts[rows], log10_umi, gene_chunk=500)
    from truecell.sctransform import _theta_inf_by_moments
    amean = counts[rows].mean(axis=1)
    var = counts[rows].var(axis=1, ddof=1)
    alone = _theta_inf_by_moments(theta[:-1], amean[:-1], var[:-1])
    np.testing.assert_array_equal(alone, theta[:-1])
    theta = _theta_inf_by_moments(theta, amean, var)
    assert np.isinf(theta[-1])
    for got, (_, _, want) in zip(theta, R_PLANTED.values()):
        if np.isinf(want):
            assert np.isinf(got)
        else:
            assert got == pytest.approx(want, rel=1e-5)


def test_depth_counts_every_gene_before_the_min_cells_filter():
    """sctransform takes each cell's log_umi from the matrix it is given, then
    drops genes in fewer than min_cells cells (#263: truecell summed only the
    kept genes, which moved PBMC 3k's theta by up to 0.1 %)."""
    obj = _planted_object()
    counts = _planted_counts()
    counts[0] = 0.0
    counts[0, :3] = 50.0                     # in 3 cells: dropped at min_cells=5
    obj = create_truecell_object(
        counts=sp.csc_matrix(counts), assay="RNA", min_cells=0, min_features=0,
        feature_names=[f"g{i}" for i in range(counts.shape[0])],
        cell_names=[f"c{i}" for i in range(counts.shape[1])])
    sctransform(obj, vst_flavor="v2")
    cell_attr = obj.assays["SCT"].misc["SCTModel.list"]["model1"]["cell_attributes"]
    assert "g0" not in obj.assays["SCT"].meta_data.index
    np.testing.assert_allclose(cell_attr["log_umi"].to_numpy(),
                               np.log10(counts.sum(axis=0)), rtol=0, atol=1e-15)


def test_r_sample_matches_r():
    """Step 1's cells and genes are drawn as R's sample() draws them after
    set.seed(seed.use). R 4.6.1: set.seed(1448145); sample(1000, 8) - 1, and
    sample(12, 6, prob = p) - 1 after set.seed(1448145) and set.seed(7). The
    repeated probabilities test the heapsort's order among ties."""
    from truecell._r_random import RRandom

    assert RRandom(1448145).sample(1000, 8).tolist() == [492, 590, 192, 525, 300, 942, 707, 52]
    p = [3, 1, 2, 2, 5, 1, 2, 4, 1, 3, 2, 2]
    assert RRandom(1448145).sample_prob(p, 6).tolist() == [4, 3, 1, 7, 9, 5]
    assert RRandom(7).sample_prob(p, 6).tolist() == [1, 9, 4, 7, 2, 11]


def test_step1_gene_weights_match_r_density():
    """The step-1 gene weights are 1 / R's binned density(bw = "nrd") at each
    gene. R: d <- density(x, bw = "nrd"); approx(d$x, d$y, xout = x[1:5])$y on
    the gamma sample. Agreement is to the rounding of two different FFTs."""
    from truecell._r_random import density_at

    x = FIX["x_gamma"]
    got = density_at(x, _bw_nrd(x))[:5]
    assert got == pytest.approx([0.39450619105555146, 0.25147605589454608, 0.27023308802667118,
                                 0.31477232878616518, 0.39641763133570967], rel=1e-12)


def test_step1_fits_do_not_depend_on_the_genes_beside_them():
    """Genes are fitted together for speed, but each stops on its own. A gene with
    no overdispersion to fit keeps its Poisson intercept and an infinite theta."""
    counts = _planted_counts()
    counts[1] = 2.0
    log10_umi = np.log10(counts.sum(axis=0))
    b0, theta = _fit_nb_offset(counts[:80], log10_umi, gene_chunk=500)
    alone = [_fit_nb_offset(counts[[i]], log10_umi, gene_chunk=1) for i in range(80)]
    np.testing.assert_array_equal(b0, [b[0] for b, _ in alone])
    np.testing.assert_array_equal(theta, [t[0] for _, t in alone])
    flat = np.full((1, 60), 3.0)              # variance 0 at equal depth: no theta
    b0, theta = _fit_nb_offset(flat, np.full(60, 3.0), gene_chunk=500)
    assert np.isinf(theta[0])
    assert b0[0] == pytest.approx(np.log(3.0 / 1000.0), rel=1e-10)


def _counts_with_a_gap():
    """Two cell types and 150 genes: 80 marker genes, 30 raised in every cell and 40 low
    ones, so expression has wide gaps between the groups."""
    rng = np.random.default_rng(0)
    for shift in (0.0, 4.0):                  # the second batch is the one with the gap
        counts = np.zeros((150, 260))
        for c in range(260):
            base = rng.gamma(0.3, size=150) + 0.05
            base[slice(0, 40) if c < 130 else slice(40, 80)] += 5.0
            base[80:110] += shift
            counts[:, c] = rng.poisson(base * 2000.0 / base.sum())
    return counts


def test_genes_out_of_the_smoothers_reach_get_an_interpolated_model():
    """No marker gene is left to inform the smoother, and it does not reach them from the
    others. Seurat 6.0.1 gives those 80 genes no model, and then no gene has corrected
    counts, residuals or a place among the variable features; truecell interpolates."""
    obj = create_truecell_object(
        counts=sp.csc_matrix(_counts_with_a_gap()), assay="RNA", min_cells=0, min_features=0,
        feature_names=[f"g{i}" for i in range(150)], cell_names=[f"c{i}" for i in range(260)])
    with pytest.warns(UserWarning, match=r"^80 gene.*model is interpolated"):
        sctransform(obj)
    sct = obj.assays["SCT"]
    table = sct.meta_data
    assert np.isfinite(table[["(Intercept)", "residual_variance"]].to_numpy()).all()
    assert (table["theta"] > 0).all()
    assert np.isfinite(sct.layers["counts"].toarray()).all()


# ----------------------------------------------------------------------
# v1, the 2019 model
# ----------------------------------------------------------------------


def _v1_counts():
    """154 genes x 800 cells of very unequal depth. The first three have a few counts in the
    deepest cells and one in a shallow cell, and no theta to speak of. Then come 60 Poisson
    genes, whose theta grows with every step of theta.ml, 20 overdispersed genes, and 71
    that are far more so."""
    rng, n = np.random.default_rng(4), 800
    depth = np.sort(rng.lognormal(0.0, 0.5, n))

    def genes(mean, theta):
        return rng.poisson(mean[:, None] * depth * rng.gamma(theta, 1 / theta, (len(mean), n)))

    counts = np.vstack([rng.poisson(np.exp(rng.normal(1.5, 1.0, 60))[:, None] * depth),
                        genes(np.exp(rng.normal(0.0, 1.0, 20)), 0.5),
                        genes(np.exp(rng.normal(-1.0, 1.0, 80)), 0.002)])
    order = np.argsort(counts.sum(axis=0), kind="stable")
    few = np.zeros((3, n), dtype=int)
    for row, shallow in zip(few, (0, 40, 100)):
        row[order[[-1, -2, -3, -4, shallow]]] = 400, 20, 2, 1, 1
    counts = np.vstack([few, counts])
    return counts[(counts > 0).sum(axis=1) >= 5].astype(float)


def test_v1_model_matches_sctransform():
    """v1 took one step more than ``theta.ml``, kept thetas down to 1e-10 where sctransform's
    lowest is 1e-7, and raised every regularized theta under 0.01 to 0.01. On PBMC 8k it
    shared 2,947 of Seurat's 3,000 variable features; here a theta was 14 times Seurat's and
    a residual variance 7.6 times."""
    r = json.loads((Path(__file__).parent / "data" / "sct_v1_r_reference.json").read_text())
    counts = _v1_counts()
    _, _, theta = _fit_poisson(counts, np.log10(counts.sum(axis=0)), gene_chunk=500)
    np.testing.assert_allclose(theta, r["step1_theta"], rtol=1e-6)
    assert (theta[:3] == 1e-7).all()
    obj = create_truecell_object(
        counts=sp.csc_matrix(counts), assay="RNA", min_cells=0, min_features=0,
        feature_names=[f"g{i}" for i in range(counts.shape[0])],
        cell_names=[f"c{i}" for i in range(counts.shape[1])])
    sctransform(obj, vst_flavor="v1", min_cells=0)
    model = obj.assays["SCT"].meta_data
    for column in ("theta", "(Intercept)", "log_umi", "residual_variance"):
        np.testing.assert_allclose(model[column], r[column], rtol=1e-8, err_msg=column)
    assert min(r["theta"]) < 0.005
    assert obj.assays["SCT"].variable_features == r["variable_features"]


@pytest.mark.parametrize("spread", [0.0, 1e-6])
def test_v1_on_cells_of_one_depth(spread):
    """Counts downsampled to one total have no slope on depth. The equations of the fit were
    singular, so it wandered off and gave means far from the genes' averages, without a word.
    The slope is now 0. A tiny difference in depth is enough for a slope again."""
    rng = np.random.default_rng(0)
    counts = rng.poisson(np.exp(rng.normal(-0.5, 1.0, 80))[:, None], (80, 200)).astype(float)
    log10_umi = 3 + spread * rng.normal(size=200)
    b0, b1, _ = _fit_poisson(counts, log10_umi, gene_chunk=500)
    fitted = np.exp(b0[:, None] + b1[:, None] * log10_umi).mean(axis=1)
    np.testing.assert_allclose(fitted, counts.mean(axis=1), rtol=1e-6)
    assert (b1 == 0).all() == (spread == 0)


def test_v1_says_when_a_fit_did_not_settle():
    counts = _v1_counts()[:10]
    log10_umi = np.log10(_v1_counts().sum(axis=0))
    with pytest.warns(UserWarning, match=r"The v1 model of 10 gene\(s\) had not settled after 2"):
        _fit_poisson(counts, log10_umi, gene_chunk=500, n_iter=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _fit_poisson(counts, log10_umi, gene_chunk=500)


# ----------------------------------------------------------------------
# ties and storage
# ----------------------------------------------------------------------


def test_genes_with_equal_residual_variance_keep_the_assays_order():
    """As R's order() leaves them. Reversing an ascending sort put them the other way round."""
    counts = _planted_counts()[:60]
    counts[41], counts[57] = counts[3], counts[3]
    obj = create_truecell_object(
        counts=sp.csc_matrix(counts), assay="RNA", min_cells=0, min_features=0,
        feature_names=[f"g{i}" for i in range(60)], cell_names=[f"c{i}" for i in range(450)])
    sctransform(obj)
    ranked = obj.assays["SCT"].variable_features
    first = ranked.index("g3")
    assert ranked[first:first + 3] == ["g3", "g41", "g57"]


def test_single_precision_counts_give_the_same_model():
    tables = []
    for dtype in (np.float32, np.float64):
        obj = create_truecell_object(
            counts=sp.csc_matrix(_planted_counts().astype(dtype)), assay="RNA", min_cells=0,
            min_features=0, feature_names=[f"g{i}" for i in range(300)],
            cell_names=[f"c{i}" for i in range(450)])
        assert obj.assays["RNA"].layers["counts"].dtype == dtype
        sctransform(obj)
        tables.append(obj.assays["SCT"].meta_data)
    np.testing.assert_array_equal(tables[0].to_numpy(), tables[1].to_numpy())
