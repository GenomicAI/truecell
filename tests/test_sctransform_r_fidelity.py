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
    _ksmooth_normal,
    _row_gmean,
    _row_var,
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
    """R's bw.SJ, ported because SciPy has no equivalent.

    The bandwidth sets how hard each gene's fitted parameters are pulled toward
    the trend, so a "close enough" substitute would shift every residual;
    Silverman's rule on the normal sample gives 0.354 against bw.SJ's 0.391.

    Tolerance: R stops uniroot at tol=0.1*lower, so R's own value is only defined
    to a few tenths of a percent. We solve the same equation tightly, which lands
    inside that band (and in fact agrees to ~1e-12 on the two samples where R's
    uniroot happens to converge fully).
    """
    assert _bw_sj(FIX["x_norm"]) == pytest.approx(0.391029768240, rel=5e-3)
    # bimodal: the solve-the-equation step must find the *right* root, so a
    # bracketing bug shows here and not on the unimodal samples.
    assert _bw_sj(FIX["x_bimodal"]) == pytest.approx(0.366574506835, rel=5e-3)
    assert _bw_sj(FIX["x_gamma"]) == pytest.approx(0.260695523555, rel=5e-3)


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


def test_row_var_matches_dense_ddof1():
    rng = np.random.default_rng(4)
    m = rng.poisson(0.7, size=(30, 80)).astype(float)
    assert _row_var(sp.csr_matrix(m)) == pytest.approx(m.var(axis=1, ddof=1), rel=1e-10)


# ----------------------------------------------------------------------
# v2 offset fit
# ----------------------------------------------------------------------


def test_fit_nb_offset_matches_r_glm_nb():
    """v2's per-gene fit is R's glm.nb(y ~ 1 + offset(log_umi)).

    Reference generated with the same arrays this rebuilds; tolerance reflects
    that R alternates IRLS and theta.ml to its own convergence threshold rather
    than to machine precision.
    """
    rng = np.random.default_rng(7)
    n = 400
    umi = np.round(np.exp(rng.normal(np.log(3000), 0.4, n)))
    mu = np.exp(np.log(2e-4) + np.log(umi))
    y = rng.negative_binomial(1.2, 1.2 / (1.2 + mu)).astype(float)

    b0, theta = _fit_nb_offset(y[None, :], np.log10(umi), gene_chunk=500)
    assert b0[0] == pytest.approx(-8.707863138517, rel=1e-4)
    assert theta[0] == pytest.approx(2.215043455562, rel=1e-3)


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
    in as a third component of 3.76. PCs 1 and 2 differ from Seurat's by 8 to
    11% for a separate reason, a theta difference on some marker genes (#263),
    so they are not asserted here."""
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
    np.testing.assert_allclose(stdev[2:], r_stdev[2:], rtol=0.02)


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
