"""Options of the analysis functions that no test used to set, or whose tests passed without them.

Seurat has no answer to compare with here, because the option is truecell's own, names
something, or is handed to a library. So each is checked against what it means: the library
called directly with it, the same data put where the default looks, or the two steps the
function makes in one.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.dimreduc import DimReduc

N_GENES, N_CELLS = 60, 120
GENES = [f"g{i}" for i in range(N_GENES)]
CELLS = [f"c{i}" for i in range(N_CELLS)]
GROUP = np.repeat(["a", "b", "c"], 40)


def _object(assay="RNA", seed=0):
    rng = np.random.default_rng(seed)
    mean = np.repeat(rng.gamma(2.0, 1.5, (N_GENES, 1)), N_CELLS, axis=1)
    for k, name in enumerate("abc"):
        mean[10 * k:10 * k + 10, GROUP == name] *= 3
    mean *= rng.uniform(0.6, 1.6, N_CELLS)
    obj = tc.create_truecell_object(sp.csc_matrix(rng.poisson(mean).astype(float)),
                                    feature_names=GENES, cell_names=CELLS, assay=assay)
    obj.meta_data["group"] = GROUP
    obj.meta_data["batch"] = np.tile(["x", "y"], N_CELLS // 2)
    obj.idents = list(GROUP)
    tc.normalize_data(obj)
    obj.get_assay().variable_features = list(GENES)
    tc.scale_data(obj)
    space = rng.normal(size=(N_CELLS, 6))
    space[:, 0] += 3 * (GROUP == "a")
    space[:, 1] += 3 * (GROUP == "b")
    space[:, 2] += 2 * (obj.meta_data["batch"] == "x")
    obj.reductions["pca"] = DimReduc(space, CELLS, key="PC_", assay_used=assay)
    return obj


@pytest.fixture()
def obj():
    return _object()


@pytest.fixture(scope="module")
def fixed():
    """For functions that only read it."""
    return _object()


def _dense(matrix):
    return matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)


def _emb(obj, name):
    return np.asarray(obj.reductions[name].cell_embeddings)


def _with_second_layer(obj, layer):
    """`obj` with other values in a layer called "extra", and a copy with them in `layer`."""
    assay = obj.get_assay()
    values = _dense(assay.layer_data(layer)).copy()
    values = values[:, np.random.default_rng(5).permutation(N_CELLS)]
    assay.set_layer_data("extra", values)
    other = obj.subset(cells=CELLS)
    other.get_assay().set_layer_data(layer, values)
    return obj, other


# Harmony -----------------------------------------------------------------------------

@pytest.mark.parametrize("options", [
    {}, {"theta": 6.0}, {"lambda_": 20.0}, {"sigma": 0.5}, {"nclust": 9}, {"max_iter_harmony": 0},
    {"dims": [0, 2, 4]}])
def test_harmony_options_reach_harmonypy(fixed, options):
    """No round at all for `max_iter_harmony`: on data this small one round is the last."""
    harmonypy = pytest.importorskip("harmonypy")
    obj = fixed.subset(cells=CELLS)
    tc.run_harmony(obj, "batch", seed=3, reduction_name="mine", reduction_key="mine_", **options)
    direct = {"lamb" if k == "lambda_" else k: v for k, v in options.items()}
    space = _emb(fixed, "pca")[:, direct.pop("dims", range(6))]
    nclust = direct.pop("nclust", 4)
    np.random.seed(3)
    out = harmonypy.run_harmony(
        space, obj.meta_data, ["batch"], random_state=3, nclust=nclust,
        sigma=np.repeat(direct.pop("sigma", 0.1), nclust),
        **{"max_iter_harmony": 10, **direct})
    expected = np.asarray(out.Z_corr)
    expected = expected if expected.shape[0] == N_CELLS else expected.T
    np.testing.assert_allclose(_emb(obj, "mine"), expected, atol=1e-10)
    assert obj.reductions["mine"].key == "mine_"
    if options:
        tc.run_harmony(obj, "batch", seed=3)
        assert _emb(obj, "harmony").shape != expected.shape \
            or abs(_emb(obj, "harmony") - expected).max() > 1e-6


def test_integrate_layers_orig_reduction(obj):
    pytest.importorskip("harmonypy")
    obj.reductions["other"] = DimReduc(_emb(obj, "pca")[:, :4] * 2, CELLS, key="O_",
                                       assay_used="RNA")
    tc.integrate_layers(obj, method="harmony", group_by="batch", orig_reduction="other")
    tc.run_harmony(obj, "batch", reduction="other", reduction_name="direct")
    np.testing.assert_array_equal(_emb(obj, "harmony"), _emb(obj, "direct"))


@pytest.mark.parametrize("run, name", [
    (lambda o, **k: tc.run_harmony(o, "batch", **k), "harmony"),
    (lambda o, **k: tc.run_tsne(o, dims=range(3), **k), "tsne"),
    (lambda o, **k: tc.run_umap(o, dims=range(3), **k), "umap")])
def test_assay_is_the_reductions_own_when_it_has_one(obj, run, name):
    """As in Seurat, which records DefaultAssay(object[[reduction]])."""
    pytest.importorskip({"harmony": "harmonypy", "umap": "umap", "tsne": "sklearn"}[name])
    run(obj, assay="ADT")
    assert obj.reductions[name].assay_used == "RNA"
    obj.reductions["pca"].assay_used = None
    run(obj, assay="ADT")
    assert obj.reductions[name].assay_used == "ADT"


# t-SNE and UMAP ----------------------------------------------------------------------

@pytest.mark.parametrize("options", [
    {"n_components": 3}, {"perplexity": 8.0}, {"seed": 7}])
def test_run_tsne_options(obj, options, monkeypatch):
    """The seed is only seen to arrive: from a PCA start, t-SNE draws nothing at random."""
    import sklearn.manifold

    direct = {"random_state" if k == "seed" else k: v for k, v in options.items()}
    direct = {"n_components": 2, "perplexity": 30.0, "random_state": 42, "init": "pca", **direct}
    expected = sklearn.manifold.TSNE(**direct).fit_transform(_emb(obj, "pca")[:, :3])
    asked = {}

    class Spy(sklearn.manifold.TSNE):
        def fit_transform(self, *args, **kwargs):
            asked.update(self.get_params())
            return super().fit_transform(*args, **kwargs)

    monkeypatch.setattr(sklearn.manifold, "TSNE", Spy)
    tc.run_tsne(obj, dims=range(3), reduction_name="mine", reduction_key="M_", **options)
    np.testing.assert_allclose(_emb(obj, "mine"), expected, rtol=1e-5)
    assert obj.reductions["mine"].key == "M_"
    assert {k: asked[k] for k in direct} == direct


@pytest.mark.parametrize("options", [{"n_components": 3}, {"min_dist": 0.9}])
def test_run_umap_options(obj, options):
    umap = pytest.importorskip("umap")
    tc.run_umap(obj, dims=range(4), **options)
    expected = umap.UMAP(**{"n_components": 2, "min_dist": 0.3, **options}, n_neighbors=30,
                         metric="cosine", random_state=42).fit_transform(_emb(obj, "pca")[:, :4])
    np.testing.assert_allclose(_emb(obj, "umap"), expected, rtol=1e-5)


# PCA, ICA, supervised PCA ------------------------------------------------------------

def _spca(obj, **options):
    tc.run_spca(obj, "RNA_snn", npcs=3, **options)


@pytest.mark.parametrize("run, name", [
    (lambda o, **k: tc.run_ica(o, nics=3, **k), "ica"), (_spca, "spca")])
def test_layer_and_names_of_a_reduction(obj, run, name):
    tc.find_neighbors(obj, dims=range(4))
    obj, other = _with_second_layer(obj, "scale.data")
    run(obj)
    usual = _emb(obj, name).copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run(obj, layer="extra", reduction_key="M_")
        run(other)
    np.testing.assert_allclose(_emb(obj, name), _emb(other, name), rtol=1e-6, atol=1e-8)
    assert abs(_emb(obj, name) - usual).max() > 1e-3
    assert obj.reductions[name].key == "M_"


def test_run_ica_tol_and_reduction_name(obj):
    """A tolerance every step meets ends the ICA after the first, as max_iter=1 does."""
    tc.run_ica(obj, nics=3, tol=10.0, reduction_name="loose")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                 # it says it has not converged
        tc.run_ica(obj, nics=3, max_iter=1)
    np.testing.assert_allclose(_emb(obj, "loose"), _emb(obj, "ica"), rtol=1e-8)
    tc.run_ica(obj, nics=3)
    assert abs(_emb(obj, "loose") - _emb(obj, "ica")).max() > 1e-4


def test_embeddings_dims(fixed):
    np.testing.assert_array_equal(fixed.embeddings("pca", dims=[3, 1]), _emb(fixed, "pca")[:, [3, 1]])


# GLM-PCA -----------------------------------------------------------------------------

def _glm(obj, n_components=2, **options):
    tc.glm_pca(obj, n_components=n_components, **options)
    return obj.reductions["glmpca"]


def _poisson_parts(obj, fit):
    counts = _dense(obj.get_assay().layer_data("counts"))
    totals = counts.sum(axis=0)
    slab = np.asarray(fit.feature_loadings) @ np.asarray(fit.cell_embeddings).T
    mean = np.exp(fit.misc["intercept"][:, None] + np.log(totals / totals.mean()) + slab)
    return counts, mean, slab


@pytest.mark.parametrize("penalty", [1.0, 25.0])
def test_glm_pca_penalty(obj, penalty):
    """At the optimum the score of each factor equals the ridge's pull on it.

    With U V' = P S Q', and the ridge sharing the scale evenly between U and V, that is
    (Y - mu) Q = penalty * P, whatever rotation the factors were stored in.
    """
    fit = _glm(obj, penalty=penalty, tol=1e-13, max_iter=3000, learning_rate=1.0)
    counts, mean, slab = _poisson_parts(obj, fit)
    p, _, q = np.linalg.svd(slab, full_matrices=False)
    np.testing.assert_allclose((counts - mean) @ q[:2].T, penalty * p[:, :2], atol=1e-3 * penalty)


def test_glm_pca_stopping_options(obj):
    """Without a ridge the deviance is all the fit lowers, and `misc` keeps it."""
    loose = _glm(obj, tol=0.02, penalty=0.0).misc
    steps = -np.diff(loose["deviance"]) / (loose["deviance"][:-1] + 0.1)
    assert loose["converged"] and steps[-1] < 0.02 and (steps[:-1] >= 0.02).all()
    with pytest.warns(RuntimeWarning, match=r"after 2 rounds \(max_iter\)"):
        short = _glm(obj, max_iter=2, tol=0.0).misc
    assert len(short["deviance"]) == 3 and not short["converged"]


@pytest.mark.parametrize("family", ["poisson", "nb"])
def test_glm_pca_says_how_it_ended(obj, family):
    """Out of rounds, with a warning on the caller's line, or done, when no step is left."""
    with pytest.warns(RuntimeWarning, match="Raise max_iter") as seen:
        tc.glm_pca(obj, n_components=2, family=family, max_iter=2, tol=0.0)
    assert [w.filename for w in seen if "max_iter" in str(w.message)] == [__file__]
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="glm_pca")
        fit = _glm(obj, family=family, optimize_theta=False, theta=5.0, max_iter=20000, tol=0.0,
                   learning_rate=1.0)
    assert fit.misc["converged"] and len(fit.misc["deviance"]) < 20000


def test_glm_pca_learning_rate(obj):
    falls = []
    for rate in (1e-4, 1e-3):
        with pytest.warns(RuntimeWarning):
            fit = _glm(obj, max_iter=1, tol=0.0, learning_rate=rate, reduction_key="G_")
        falls.append(-np.diff(fit.misc["deviance"])[0])
    assert falls[1] == pytest.approx(10 * falls[0], rel=0.02)       # a step 10 times as long
    assert fit.key == "G_"


@pytest.mark.parametrize("options", [
    {"family": "poisson"}, {"family": "nb"},
    {"family": "nb", "theta": 5.0, "optimize_theta": False}])
def test_glm_pca_survives_a_gene_seen_in_one_cell(options):
    """It sent the starting factors, and so the whole fit, far off.

    On PBMC 3k the Poisson deviance began at 7.5e14 and was 2.7e14 after the 100 rounds,
    where a model without factors has 2.1e6; the negative-binomial fit expected more than
    1e60 counts in a cell. Here both expected more than 1e40, of at most 30.
    """
    rng = np.random.default_rng(0)
    group = np.repeat([0, 1, 2], 200)
    mean = np.repeat(rng.gamma(2.0, 0.5, (300, 1)), 600, axis=1)
    for k in range(3):
        mean[20 * k:20 * k + 20, group == k] *= 4
    counts = rng.poisson(mean).astype(float)
    counts[-1], counts[-1, 0] = 0, 30
    obj = tc.create_truecell_object(sp.csc_matrix(counts), feature_names=[f"g{i}" for i in range(300)],
                                    cell_names=[f"c{i}" for i in range(600)])
    obj.get_assay().variable_features = obj.feature_names()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tc.glm_pca(obj, n_components=3, **options)
    fit = obj.reductions["glmpca"]
    _, expected, _ = _poisson_parts(obj, fit)
    assert expected.max() < 2 * counts.max()
    from sklearn.metrics import silhouette_score

    assert silhouette_score(np.asarray(fit.cell_embeddings), group) > 0.3


def test_glm_pca_of_counts_with_no_structure():
    """Rounding error in the residuals, 4e-16, was blown up to a structure."""
    obj = tc.create_truecell_object(sp.csc_matrix(np.full((20, 30), 3.0)),
                                    feature_names=[f"g{i}" for i in range(20)],
                                    cell_names=[f"c{i}" for i in range(30)])
    obj.get_assay().variable_features = obj.feature_names()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="glm_pca")
        tc.glm_pca(obj, n_components=2)
    fit = obj.reductions["glmpca"]
    assert fit.misc["converged"] and fit.misc["deviance"][-1] == pytest.approx(0, abs=1e-6)


def test_glm_pca_theta(obj):
    fit = _glm(obj, family="nb", theta=3.0, optimize_theta=False)
    assert fit.misc["theta"] == 3.0
    y, mean, _ = _poisson_parts(obj, fit)
    with np.errstate(divide="ignore", invalid="ignore"):
        first = np.where(y > 0, y * np.log(y / mean), 0.0)
    deviance = 2 * (first - (y + 3) * np.log((y + 3) / (mean + 3))).sum()
    assert fit.misc["deviance"][-1] == pytest.approx(deviance, rel=1e-8)


def test_glm_pca_starts_without_arpack(obj, monkeypatch):
    """ARPACK gives up on equal singular values: cells whose only gene no other cell has."""
    import scipy.sparse.linalg as sla

    def slab(fit):
        return np.asarray(fit.feature_loadings) @ np.asarray(fit.cell_embeddings).T

    usual = slab(_glm(obj, max_iter=5, tol=1.0))

    def gives_up(*args, **kwargs):
        raise sla.ArpackNoConvergence("No convergence", np.empty(0), np.empty((0, 0)))

    monkeypatch.setattr(sla, "svds", gives_up)
    np.testing.assert_allclose(slab(_glm(obj, max_iter=5, tol=1.0)), usual, atol=1e-6)


def _nb_loss(y, mean, theta):
    from scipy.stats import nbinom

    return -nbinom.logpmf(y, theta, theta / (theta + mean)).sum()


def test_glm_pca_theta_is_the_most_likely_one():
    """The search stopped at its first guess where the likelihood was not concave.

    That guess, the method of moments, is far off when a few counts are far from their
    means: on PBMC 3k it was 5.5, and the most likely value 1.65.
    """
    rng = np.random.default_rng(4)
    mean = np.exp(rng.normal(0, 1, (60, 1)) + rng.normal(0, 0.3, (1, 150)))
    counts = rng.negative_binomial(0.5, 0.5 / (0.5 + mean)).astype(float)
    counts = counts[:, counts.sum(axis=0) > 0]
    obj = tc.create_truecell_object(sp.csc_matrix(counts), feature_names=[f"g{i}" for i in range(60)],
                                    cell_names=[f"c{i}" for i in range(counts.shape[1])])
    obj.get_assay().variable_features = obj.feature_names()
    fit = _glm(obj, family="nb", n_components=5, max_iter=300)
    y, expected, _ = _poisson_parts(obj, fit)
    ours = fit.misc["theta"]
    around = np.geomspace(1e-2, 1e6, 400)
    best = min(around, key=lambda theta: _nb_loss(y, expected, theta))
    assert ours == pytest.approx(best, rel=0.05)
    assert _nb_loss(y, expected, ours) <= _nb_loss(y, expected, best) + 1e-6


def test_glm_pca_penalty_with_a_moving_theta(obj):
    """The optimum's condition again, with each count weighted down by its overdispersion."""
    fit = _glm(obj, family="nb", penalty=25.0, tol=1e-13, max_iter=3000, learning_rate=1.0)
    counts, mean, slab = _poisson_parts(obj, fit)
    p, _, q = np.linalg.svd(slab, full_matrices=False)
    residual = (counts - mean) / (1 + mean / fit.misc["theta"])
    np.testing.assert_allclose(residual @ q[:2].T, 25.0 * p[:, :2], atol=0.05)


def test_glm_pca_names_an_impossible_mean():
    """The negative-binomial likelihood hardly minds one, so the caller is told."""
    rng = np.random.default_rng(0)
    counts = rng.poisson(rng.gamma(2.0, 0.5, (100, 1)), (100, 200)).astype(float)
    counts[:, 7], counts[3, 7] = 0, 2000
    obj = tc.create_truecell_object(sp.csc_matrix(counts), feature_names=[f"g{i}" for i in range(100)],
                                    cell_names=[f"c{i}" for i in range(200)])
    obj.get_assay().variable_features = obj.feature_names()
    with pytest.warns(RuntimeWarning, match="counts of g3 in cell c7, where .* 2000,.*poisson"):
        tc.glm_pca(obj, n_components=5, family="nb", theta=0.5, optimize_theta=False)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="glm_pca: the fit expects")
        warnings.filterwarnings("ignore", message=".*max_iter")
        tc.glm_pca(obj, n_components=5)


# Normalisation, QC, sketches ---------------------------------------------------------

def test_percentage_feature_set_assay_and_layer(obj):
    obj.assays["ADT"] = tc.create_assay5_object(
        counts=sp.csc_matrix(np.vstack([np.ones(N_CELLS), np.arange(N_CELLS)])),
        feature_names=["g1", "other"], cell_names=CELLS)
    obj.assays["ADT"].set_layer_data("data", np.tile([[1.0], [3.0]], N_CELLS))
    tc.percentage_feature_set(obj, "^g1$", "p", assay="ADT")
    np.testing.assert_allclose(obj.meta_data["p"], 100 / (1 + np.arange(N_CELLS)))
    tc.percentage_feature_set(obj, "^g1$", "p", assay="ADT", layer="data")
    np.testing.assert_allclose(obj.meta_data["p"], 25)


def test_hvf_info_assay(obj):
    obj.assays["sub"] = obj.get_assay().subset(features=GENES[:30])
    for assay in ("RNA", "sub"):
        tc.find_variable_features(obj, nfeatures=10, assay=assay)
    assert len(tc.hvf_info(obj)) == N_GENES
    assert list(tc.hvf_info(obj, assay="sub").index) == GENES[:30]


def test_sctransform_gene_chunk_and_set_default(obj):
    """`gene_chunk` only saves memory, so all there is to see is the same result."""
    small, usual = obj.subset(cells=CELLS), obj.subset(cells=CELLS)
    tc.sctransform(small, gene_chunk=7, set_default=False)
    tc.sctransform(usual)
    assert (small.active_assay, usual.active_assay) == ("RNA", "SCT")
    for layer in ("counts", "data", "scale.data"):
        np.testing.assert_allclose(_dense(small.assays["SCT"].layer_data(layer)),
                                   _dense(usual.assays["SCT"].layer_data(layer)), rtol=1e-10)


def test_prep_sct_find_markers_assay_and_umi_assay():
    deep, shallow = _object(assay="Raw"), _object(assay="Raw", seed=1)
    shallow.get_assay().set_layer_data(
        "counts", sp.csc_matrix(_dense(shallow.get_assay().layer_data("counts")) // 2))
    parts = []
    for part, prefix in ((deep, "d"), (shallow, "s")):
        part = part.rename_cells([prefix + c for c in CELLS])
        parts.append(tc.sctransform(part, assay="Raw", new_assay_name="Res", min_cells=0))
    merged = parts[0].merge(parts[1])
    before = _dense(merged.assays["Res"].layer_data("counts"))
    usual = merged.subset(cells=merged.cell_names())
    tc.prep_sct_find_markers(usual, assay="Res", verbose=False)
    expected = _dense(usual.assays["Res"].layer_data("counts"))
    assert abs(expected - before).max() > 0.5
    # The raw counts under another name than the one the models recorded.
    merged.assays["Moved"] = merged.assays["Raw"]
    merged.active_assay = "Moved"
    del merged.assays["Raw"]
    with pytest.raises(KeyError, match="'Raw'"):
        tc.prep_sct_find_markers(merged, assay="Res", verbose=False)
    tc.prep_sct_find_markers(merged, assay="Res", umi_assay="Moved", verbose=False)
    np.testing.assert_allclose(_dense(merged.assays["Res"].layer_data("counts")), expected)


def test_leverage_score_var_name(obj):
    scores = tc.leverage_score(obj, var_name="mine")
    np.testing.assert_array_equal(obj.meta_data["mine"], scores)
    assert "leverage.score" not in obj.meta_data


def test_sketch_data_layer(obj):
    obj, other = _with_second_layer(obj, "data")
    ours = tc.sketch_data(obj, ncells=30, layer="extra")
    assert ours.cell_names() == tc.sketch_data(other, ncells=30).cell_names()
    assert ours.cell_names() != tc.sketch_data(obj, ncells=30).cell_names()


def test_project_data_names(obj):
    pytest.importorskip("umap")
    sketch = tc.sketch_data(obj, ncells=60)
    tc.scale_data(sketch, features=GENES)
    tc.run_pca(sketch, n_pcs=4)
    tc.run_umap(sketch, dims=range(4), n_neighbors=10)
    usual = tc.project_data(obj.subset(cells=CELLS), sketch, k_weight=10)
    for old, new in (("pca", "mine"), ("umap", "map")):
        sketch.reductions[new] = sketch.reductions.pop(old)
    named = tc.project_data(obj.subset(cells=CELLS), sketch, k_weight=10, reduction="mine",
                            full_reduction="wide", umap_reduction="map", full_umap_reduction="flat")
    np.testing.assert_array_equal(_emb(named, "wide"), _emb(usual, "pca.full"))
    np.testing.assert_array_equal(_emb(named, "flat"), _emb(usual, "ref.umap"))
    assert {"pca.full", "ref.umap"}.isdisjoint(named.reductions)


# Reference mapping -------------------------------------------------------------------

def test_project_umap_and_map_query_names(obj):
    pytest.importorskip("umap")
    reference, query = obj, _object(seed=2).rename_cells(["q" + c for c in CELLS])
    tc.run_pca(reference, n_pcs=5)
    tc.run_umap(reference, dims=range(5))
    tc.project_umap(query, reference)
    tc.map_query(tc.find_transfer_anchors(reference, query, reference_reduction="pca",
                                          dims=range(5)),
                 reference_reduction="pca", reduction_name="mapped", reduction_key="Mapped_")
    assert query.reductions["mapped"].key == "Mapped_"
    usual = _emb(query, "ref.umap")
    for old, new in (("pca", "mine"), ("umap", "map")):
        reference.reductions[new] = reference.reductions.pop(old)
    out = tc.project_umap(query, reference, reduction="mine", umap_reduction="map",
                          reduction_name="placed", reduction_key="Placed_")
    np.testing.assert_array_equal(_emb(query, "placed"), usual)
    assert out.key == query.reductions["placed"].key == "Placed_"


def test_select_integration_features_assay(obj):
    obj.assays["sub"] = obj.get_assay().subset(features=GENES[:30])
    other = _object(seed=3)
    other.assays["sub"] = other.get_assay().subset(features=GENES[:30])
    for part in (obj, other):
        part.assays["sub"].variable_features = GENES[5:25]
    ours = tc.select_integration_features([obj, other], nfeatures=20, assay=["sub", "sub"])
    assert sorted(ours) == sorted(GENES[5:25])


# Hashtags, WNN, JackStraw, spatial ---------------------------------------------------

@pytest.fixture()
def tagged(obj):
    rng = np.random.default_rng(4)
    tags = rng.poisson(5, (3, N_CELLS)) + 80.0 * (GROUP == np.array([["a"], ["b"], ["c"]])) \
        * rng.uniform(0.5, 1.5, N_CELLS).round(1)
    depth = rng.choice([1, 4], N_CELLS)                 # what a margin of 2 takes out
    obj.assays["HTO"] = tc.create_assay5_object(
        counts=sp.csc_matrix(np.floor(tags) * depth), feature_names=["A", "B", "C"], cell_names=CELLS)
    return obj


@pytest.mark.parametrize("call, column", [
    (tc.hto_demux, "HTO_margin"), (tc.multiseq_demux, "MULTI_classification")])
def test_demux_margin(tagged, call, column):
    """The margin of the CLR it does first: the same as doing that one before it."""
    ours, by_hand, usual = (tagged.subset(cells=CELLS) for _ in range(3))
    options = {} if call is tc.hto_demux else {"quantile": 0.4}
    call(ours, margin=2, **options)
    tc.normalize_data(by_hand, assay="HTO", normalization_method="CLR", margin=2)
    call(by_hand, normalize=False, **options)
    call(usual, **options)
    assert list(ours.meta_data[column]) == list(by_hand.meta_data[column])
    assert list(ours.meta_data[column]) != list(usual.meta_data[column])


def test_hto_demux_kmeans_nstarts_and_seed(tagged, monkeypatch):
    import sklearn.cluster

    asked = []

    class Spy(sklearn.cluster.KMeans):
        def fit_predict(self, *args, **kwargs):
            asked.append((self.n_init, self.random_state))
            return super().fit_predict(*args, **kwargs)

    monkeypatch.setattr(sklearn.cluster, "KMeans", Spy)
    tc.hto_demux(tagged, kfunc="kmeans", nstarts=3, seed=8)
    assert asked == [(3, 8)]


def test_find_multi_modal_neighbors_names(obj):
    obj.reductions["apca"] = DimReduc(_emb(obj, "pca")[:, ::-1], CELLS, key="AP_", assay_used="ADT")
    options = {"dims_list": [range(4), range(4)], "k_nn": 10, "knn_range": 30}
    tc.find_multi_modal_neighbors(obj, **options)
    tc.find_multi_modal_neighbors(obj, knn_graph_name="near", snn_graph_name="shared", **options)
    for usual, mine in (("wknn", "near"), ("wsnn", "shared")):
        assert (obj.graphs[usual].tocsc() != obj.graphs[mine].tocsc()).nnz == 0
    assert obj.graphs["wknn"].nnz != obj.graphs["wsnn"].nnz


def test_jack_straw_layer_and_seed(obj):
    tc.run_pca(obj, n_pcs=4)
    obj, other = _with_second_layer(obj, "scale.data")
    options = {"dims": 3, "num_replicate": 10, "prop_freq": 0.1}
    draw = lambda o, **k: tc.jack_straw(o, **options, **k).fake_reduction_scores
    usual = draw(obj)
    np.testing.assert_array_equal(draw(obj), usual)
    assert (draw(obj, seed=1) != usual).any()
    np.testing.assert_array_equal(draw(obj, layer="extra"), draw(other))
    assert (draw(obj, layer="extra") != usual).any()


@pytest.fixture()
def placed(obj):
    rng = np.random.default_rng(6)
    obj.images["fov"] = tc.create_fov(pd.DataFrame({
        "x": rng.uniform(0, 100, N_CELLS), "y": rng.uniform(0, 100, N_CELLS), "cell": CELLS}))
    return obj


def test_find_spatially_variable_features_k_and_assay(placed):
    placed.assays["other"] = tc.create_assay5_object(
        counts=placed.get_assay().layer_data("counts"), feature_names=[f"o{g}" for g in GENES],
        cell_names=CELLS)
    tc.normalize_data(placed, assay="other")
    tc.scale_data(placed, assay="other", features=[f"o{g}" for g in GENES])
    options = {"method": "moransi", "weights": "knn"}
    usual = tc.find_spatially_variable_features(placed, **options)
    other = tc.find_spatially_variable_features(placed, assay="other", **options)
    assert list(other.index) == [f"o{g}" for g in usual.index]
    fewer = tc.find_spatially_variable_features(placed, k=3, **options)
    assert not np.allclose(fewer.loc[usual.index].iloc[:, 0], usual.iloc[:, 0])


def test_build_niche_assay_seed(placed, monkeypatch):
    import sklearn.cluster

    asked = []

    class Spy(sklearn.cluster.KMeans):
        def fit(self, *args, **kwargs):
            asked.append(self.random_state)
            return super().fit(*args, **kwargs)

    monkeypatch.setattr(sklearn.cluster, "KMeans", Spy)
    tc.build_niche_assay(placed, "group", seed=8)
    assert asked == [8]


# Conserved markers -------------------------------------------------------------------

@pytest.mark.parametrize("options", [
    {}, {"layer": "counts"}, {"only_pos": True}, {"min_pct": 0.95}])
def test_find_conserved_markers_options(fixed, options):
    """Each group's columns are find_markers on that group's cells, with the same options."""
    ours = tc.find_conserved_markers(fixed, "a", "batch", ident_2="b", **options)
    kept = None
    for level in ("x", "y"):
        part = fixed.subset(cells=list(fixed.meta_data.index[fixed.meta_data["batch"] == level]))
        alone = tc.find_markers(part, "a", "b", **options)
        kept = set(alone.index) if kept is None else kept & set(alone.index)
        for column in ("p_val", "avg_log2FC", "pct.1"):
            np.testing.assert_allclose(ours[f"{level}_{column}"], alone.loc[ours.index, column],
                                       rtol=1e-12)
    assert set(ours.index) == kept
    usual = tc.find_conserved_markers(fixed, "a", "batch", ident_2="b")
    if options:
        assert not usual.equals(ours)
