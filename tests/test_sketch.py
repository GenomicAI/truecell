"""Tests for leverage-score sketching (v0.8.0 Scale).

  * leverage_score  (sketch.py)
  * sketch_data     (sketch.py)
  * project_data    (sketch.py)

Builds small clustered datasets (each cell type has its own elevated gene block)
and checks that leverage scores match the textbook definition, that sketching
draws a leverage-weighted subset that over-represents the rare states, and that
``project_data`` places every full-dataset cell back into the sketch's PCA/UMAP
and transfers the sketch's labels to the full data. Network-free.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from truecell.truecell import create_truecell_object  # noqa: E402
from truecell.preprocessing import (  # noqa: E402
    normalize_data,
    find_variable_features,
    scale_data,
)
from truecell.reduction import run_pca, _default_features  # noqa: E402
from truecell.umap import run_umap  # noqa: E402
from truecell.sketch import (  # noqa: E402
    _leverage_exact,
    leverage_score,
    project_data,
    sketch_data,
)
from truecell.dimreduc import DimReduc
from sklearn.neighbors import NearestNeighbors


def _clustered_object(sizes=(60, 60, 60), seed=0, G=150, nfeatures=100):
    """Cells in K clusters; cluster k carries an elevated gene block."""
    rng = np.random.default_rng(seed)
    K = len(sizes)
    block = G // (K + 1)
    cols, celltype, cells = [], [], []
    c = 0
    for k, nk in enumerate(sizes):
        for _ in range(nk):
            base = rng.gamma(0.3, size=G) + 0.05
            base[k * block:(k + 1) * block] += 5.0
            cols.append(rng.poisson(base * 3000.0 / base.sum()))
            celltype.append(f"T{k}")
            cells.append(f"c{c}")
            c += 1

    mat = np.array(cols).T  # (G features × n cells)
    meta = pd.DataFrame({"celltype": celltype}, index=cells)
    obj = create_truecell_object(
        counts=sp.csc_matrix(mat), assay="RNA",
        feature_names=[f"g{i}" for i in range(G)], cell_names=cells,
        meta_data=meta,
    )
    normalize_data(obj)
    find_variable_features(obj, selection_method="vst", nfeatures=nfeatures)
    scale_data(obj)
    return obj, np.array(celltype)


# ----------------------------------------------------------------------
# leverage_score
# ----------------------------------------------------------------------


def test_leverage_score_matches_seurats_truncated_svd():
    """Seurat's definition, not the textbook one — see the regression test below."""
    obj, _ = _clustered_object()

    # R's small-data branch is rowSums(irlba(data, nv = 50)$v ^ 2): the leading 50
    # right singular vectors of the (features × cells) *data* layer, uncentered.
    assay = obj.get_assay()
    feats = _default_features(assay, None)
    A = assay.layer_data("data")
    idx = [assay.features().index(f) for f in feats]
    A = np.asarray(A[idx, :].todense() if sp.issparse(A) else np.asarray(A)[idx, :],
                   dtype=float)
    _, _, vt = np.linalg.svd(A, full_matrices=False)
    k = min(50, min(A.shape) - 1)
    expected = (vt[:k] ** 2).sum(axis=0)

    scores = leverage_score(obj)

    assert np.allclose(scores, expected, atol=1e-8)
    assert scores.min() >= -1e-9
    # Also written back to metadata.
    assert "leverage.score" in obj.meta_data.columns


def test_leverage_scores_sum_to_the_truncation_not_the_rank():
    """The regression test for the defect this tutorial found.

    Seurat truncates at 50 components, so the scores sum to 50. Truecell used to
    whiten against the *full* rank, which sums to the rank instead — on a matrix
    with more features than 50 that is a completely different, and far flatter,
    distribution. Asserting the sum pins the truncation directly.
    """
    obj, _ = _clustered_object(sizes=(200, 200), G=600, nfeatures=400)

    scores = leverage_score(obj)

    assert scores.sum() == pytest.approx(50.0, abs=1e-6)
    assert scores.sum() != pytest.approx(400.0, abs=1.0)   # the old, wrong answer


def test_leverage_scores_are_not_flat():
    """The defect's *symptom*: near-uniform weights make sketching pointless.

    The old full-rank scores on a realistic matrix had a max/median of about 1.3
    against R's 6.5 — a spread so small that leverage sampling was uniform
    sampling with extra steps. Any implementation that saturates fails here.

    Thresholds are placed in the *gap*, not on either value. Measured on this
    fixture, whose 400 cells and 400 features make the old failure mode maximal
    (full rank saturates every score at exactly 1):

        ================  ==========  ============
                          max/median  CV
        ================  ==========  ============
        old (full rank)   1.000       0.0000
        fixed (rank 50)   1.525       0.1627
        ================  ==========  ============

    An earlier version of this test asserted ``> 1.5``, which sat directly on the
    fixed value and duly failed at 1.4956 on what was then the Python 3.10 leg
    while passing on 3.11 and 3.12. The cause was not the interpreter, as
    originally recorded here: `>=` dependency floors let that leg resolve numpy
    2.2.6 / scipy 1.15.3 where the others got 2.4.6 / 1.18.0, and the SVD differs
    by ~2 % between them. Measured across the current 3.12-3.14 matrix, where all
    three legs resolve identical versions, the value agrees to four decimals
    (1.5246 everywhere) — so the margin buys nothing *today*. Keep it: the floors
    are still `>=`, and the next leg to resolve something different will not
    announce itself. If this ever fails, check that the *sum* test above still
    passes before touching the number: a genuine regression shows up there first.
    """
    obj, _ = _clustered_object(sizes=(200, 200), G=600, nfeatures=400)

    scores = leverage_score(obj)

    assert scores.max() / np.median(scores) > 1.25
    assert scores.std() / scores.mean() > 0.08


def test_leverage_score_picks_the_regime_the_way_seurat_does():
    """R switches to the sketched branch at ``ncells >= nsketch * 1.5``."""
    # Many more cells than features: sketching needs the matrix to be tall, and
    # the sketched branch additionally needs nsketch above 1.1x the feature count,
    # so a square fixture cannot reach that branch at all.
    obj, _ = _clustered_object(sizes=(500, 500), G=150, nfeatures=100)
    n = len(obj)                                     # 1000 cells, 100 features

    # ncells < nsketch * 1.5 → exact, so the scores sum to 50.
    exact = leverage_score(obj, nsketch=n, var_name=None)
    assert exact.sum() == pytest.approx(50.0, abs=1e-6)

    # ncells >= nsketch * 1.5 → the CountSketch/QR/JL path, which is on its own
    # scale (Seurat leaves the JL projection unscaled) and must *not* sum to 50.
    sketched = leverage_score(obj, nsketch=200, var_name=None)
    assert sketched.shape == exact.shape
    assert np.all(np.isfinite(sketched)) and sketched.min() >= 0
    assert sketched.sum() != pytest.approx(50.0, abs=1.0)


def test_leverage_score_bumps_nsketch_like_seurat():
    """Below 1.1x the feature count Seurat raises nsketch and warns, not errors."""
    obj, _ = _clustered_object(sizes=(500, 500), G=150, nfeatures=100)

    with pytest.warns(UserWarning, match="too close to the number of features"):
        scores = leverage_score(obj, nsketch=105, var_name=None)

    assert np.all(np.isfinite(scores)) and scores.min() >= 0


def test_leverage_score_refuses_a_square_matrix():
    obj, _ = _clustered_object(sizes=(60, 60), G=200, nfeatures=150)
    with pytest.raises(ValueError, match="too square"):
        leverage_score(obj, nsketch=50, var_name=None)


def test_leverage_score_flags_rare_cells():
    # 120 common cells, 6 rare cells in a distinct state.
    obj, ct = _clustered_object(sizes=(120, 6), G=120, nfeatures=80)
    scores = leverage_score(obj)

    assert scores[ct == "T1"].mean() > scores[ct == "T0"].mean()


def test_leverage_score_defaults_to_the_data_layer():
    """Seurat scores the log-normalized data, not scale.data.

    Worth pinning: the two give materially different geometries, and the default
    silently deciding which one you get is exactly how the original defect stayed
    invisible.
    """
    obj, _ = _clustered_object()

    default = leverage_score(obj, var_name=None)
    explicit = leverage_score(obj, layer="data", var_name=None)
    scaled = leverage_score(obj, layer="scale.data", var_name=None)

    assert np.allclose(default, explicit)
    assert not np.allclose(default, scaled)


# ----------------------------------------------------------------------
# sketch_data
# ----------------------------------------------------------------------


def test_sketch_data_returns_subset():
    obj, _ = _clustered_object()
    sk = sketch_data(obj, ncells=40, seed=0)

    assert len(sk) == 40
    assert set(sk.cell_names()) <= set(obj.cell_names())
    # Scores stashed on the source object; the sketch's assay is renamed.
    assert "leverage.score" in obj.meta_data.columns
    assert sk.active_assay == "sketch"
    assert "sketch" in sk.assays
    assert sk.misc["sketch"]["ncells"] == 40


def test_sketch_data_draws_towards_high_leverage_cells():
    """The mechanism, tested where it is actually deterministic.

    Deliberately *not* "the sketch over-represents rare cell type T1". Synthetic
    Poisson clusters do not reproduce that: real rare types (pDC, erythrocytes)
    are transcriptionally extreme, not merely scarce, and on ifnb they do get
    2-3x the average leverage — which is where the tutorial's smoke test checks
    it. What is true on any data is that sampling *proportional to leverage*
    favours high-leverage cells, and that is what this pins, averaged over seeds
    so a single unlucky draw cannot flip it.
    """
    obj, _ = _clustered_object(sizes=(300, 300), G=400, nfeatures=300)
    scores = leverage_score(obj, var_name=None)
    order = {c: i for i, c in enumerate(obj.cell_names())}
    n = len(obj)

    def mean_leverage(method):
        got = []
        for seed in range(20):
            sk = sketch_data(obj, ncells=n // 10, method=method, seed=seed)
            got.append(scores[[order[c] for c in sk.cell_names()]].mean())
        return float(np.mean(got))

    weighted = mean_leverage("LeverageScore")
    uniform = mean_leverage("Uniform")

    assert weighted > uniform
    assert weighted > scores.mean()
    # Uniform must land on the population mean — if it does not, the sampling
    # itself is biased and the comparison above proves nothing.
    assert uniform == pytest.approx(scores.mean(), rel=0.02)


def test_sketch_data_uniform_method_ignores_leverage():
    obj, _ = _clustered_object(sizes=(100, 100))
    sk = sketch_data(obj, ncells=50, method="Uniform", var_name="lev", seed=0)

    assert len(sk) == 50
    assert np.allclose(obj.meta_data["lev"].to_numpy(), 1.0)


def test_sketch_data_rejects_unknown_method():
    obj, _ = _clustered_object(sizes=(40, 40))
    with pytest.raises(ValueError, match="Uniform"):
        sketch_data(obj, ncells=10, method="Nonsense")


def test_sketch_data_caps_at_available_cells():
    obj, _ = _clustered_object(sizes=(30, 30))
    sk = sketch_data(obj, ncells=10_000, seed=0)

    assert len(sk) == len(obj)


# ----------------------------------------------------------------------
# project_data
# ----------------------------------------------------------------------


def test_project_data_projects_full_into_sketch_pca():
    obj, _ = _clustered_object(sizes=(80, 80, 80))
    sk = sketch_data(obj, ncells=60, seed=0)
    run_pca(sk, n_pcs=20)

    project_data(obj, sk, project_umap=False)

    assert "pca.full" in obj.reductions
    full_emb = obj.reductions["pca.full"].cell_embeddings
    assert full_emb.shape == (len(obj), 20)

    # Projecting the sketch cells through the sketch's own loadings reproduces
    # their sketch-PCA coordinates (up to a per-PC offset → correlation ≈ 1).
    idx = [obj.cell_names().index(c) for c in sk.cell_names()]
    sk_emb = sk.reductions["pca"].cell_embeddings
    for d in range(3):
        r = abs(np.corrcoef(full_emb[idx, d], sk_emb[:, d])[0, 1])
        assert r > 0.99


def test_project_data_transfers_labels():
    obj, ct = _clustered_object(sizes=(80, 80, 80))
    sk = sketch_data(obj, ncells=90, seed=0)
    run_pca(sk, n_pcs=20)

    project_data(obj, sk, refdata={"predicted": "celltype"}, project_umap=False)

    assert "predicted" in obj.meta_data.columns
    assert "predicted.score" in obj.meta_data.columns
    acc = np.mean(obj.meta_data["predicted"].to_numpy() == ct)
    assert acc > 0.85


def test_project_data_votes_over_neighbours_not_anchors():
    """Seurat's ``ProjectData`` transfers by weighted kNN, not integration anchors.

    Pinned because the anchor route this replaced was *more* accurate on ifnb
    (0.936 vs R's 0.905) while being the wrong algorithm — and unusable at the
    scale sketching targets, since anchor finding against the full dataset is the
    cost sketching removes. Matching R took accuracy *down* to 0.903, at 98.1 %
    per-cell agreement. A regression would most likely look like an improvement,
    so the check is structural: no anchor object is built, and the scores are a
    normalized vote (bounded by 1) over exactly ``k_weight`` neighbours.
    """
    import truecell.transfer as transfer_mod

    obj, ct = _clustered_object(sizes=(80, 80, 80))
    sk = sketch_data(obj, ncells=90, seed=0)
    run_pca(sk, n_pcs=20)

    calls = []
    original = transfer_mod.find_transfer_anchors
    transfer_mod.find_transfer_anchors = lambda *a, **k: calls.append(1)
    try:
        project_data(obj, sk, refdata={"predicted": "celltype"}, project_umap=False)
    finally:
        transfer_mod.find_transfer_anchors = original

    assert calls == [], "project_data must not build transfer anchors"
    scores = obj.meta_data["predicted.score"].to_numpy()
    assert scores.min() > 0.0 and scores.max() <= 1.0 + 1e-9
    acc = np.mean(obj.meta_data["predicted"].to_numpy() == ct)
    assert acc > 0.85


def _with_categorical_celltype(obj, ordered):
    """Replace ``celltype`` by a categorical whose order is not alphabetical and
    which carries a level no cell has, the two things Seurat 5.5.1 lost."""
    present = list(dict.fromkeys(obj.meta_data["celltype"].astype(str)))
    levels = list(reversed(sorted(present))) + ["unused"]
    obj.meta_data["celltype"] = pd.Categorical(
        obj.meta_data["celltype"].astype(str), categories=levels, ordered=ordered)
    return levels


@pytest.mark.parametrize("ordered", [False, True])
def test_project_data_keeps_the_levels_of_a_categorical_label(ordered):
    """Seurat 6.0.0: "ProjectData and TransferSketchLabels preserve factor levels and
    ordering in projected labels". On 5.5.1 the result was plain strings; on 6.0.1 it is
    a factor with the source's levels, in the source's order, unused levels included,
    and ``ordered`` carried over (``TransferLablesNN``: ``factor(levels = levels(ref),
    ordered = is.ordered(ref))``). Recorded from R on pbmc3k:
    ``levels(o$lab)`` is ``zeta,beta,alpha,unused`` for a source of the same levels."""
    obj, _ = _clustered_object(sizes=(80, 80, 80))
    levels = _with_categorical_celltype(obj, ordered)
    sk = sketch_data(obj, ncells=90, seed=0)
    run_pca(sk, n_pcs=20)

    project_data(obj, sk, refdata={"predicted": "celltype"}, project_umap=False)

    out = obj.meta_data["predicted"]
    assert isinstance(out.dtype, pd.CategoricalDtype)
    assert list(out.cat.categories) == levels
    assert out.cat.ordered is ordered
    assert out.isna().sum() == 0


def test_project_data_maps_integer_and_boolean_categories_back():
    """The vote runs on the labels as strings; each must come back as its own
    category, not NaN, when the categories are integers or booleans."""
    obj, _ = _clustered_object(sizes=(60, 60, 60))
    sk = sketch_data(obj, ncells=90, seed=0)
    run_pca(sk, n_pcs=10)
    codes = sk.meta_data["celltype"].astype(str).map(
        {c: i for i, c in enumerate(sorted(set(sk.meta_data["celltype"].astype(str))))})
    sk.meta_data["number"] = pd.Categorical(codes.to_numpy())
    sk.meta_data["flag"] = pd.Categorical(codes.to_numpy() == 0)

    project_data(obj, sk, refdata={"n": "number", "f": "flag", "c": "celltype"},
                 project_umap=False)

    numbers, flags = obj.meta_data["n"], obj.meta_data["f"]
    assert numbers.isna().sum() == 0 and flags.isna().sum() == 0
    assert list(numbers.cat.categories) == list(sk.meta_data["number"].cat.categories)
    names = sorted(set(sk.meta_data["celltype"].astype(str)))
    assert (numbers.map(lambda i: names[i]).astype(str) == obj.meta_data["c"].astype(str)).all()
    assert (flags.astype(bool) == (numbers.astype(int) == 0)).all()


def test_project_data_leaves_a_plain_label_a_plain_label():
    """The factor rule is conditional: a character source stays character, as in R."""
    obj, _ = _clustered_object(sizes=(60, 60))
    sk = sketch_data(obj, ncells=60, seed=0)
    run_pca(sk, n_pcs=10)

    project_data(obj, sk, refdata={"predicted": "celltype"}, project_umap=False)

    assert not isinstance(obj.meta_data["predicted"].dtype, pd.CategoricalDtype)


def test_project_data_accepts_a_bare_column_name():
    """R expands a bare string to {col: col}; a raw array is not accepted."""
    obj, _ = _clustered_object(sizes=(60, 60))
    sk = sketch_data(obj, ncells=60, seed=0)
    run_pca(sk, n_pcs=10)

    project_data(obj, sk, refdata="celltype", project_umap=False)

    assert "celltype.score" in obj.meta_data.columns
    with pytest.raises(KeyError, match="not found in the sketch"):
        project_data(obj, sk, refdata="no_such_column", project_umap=False)


def test_project_data_projects_umap_when_model_present():
    obj, _ = _clustered_object(sizes=(80, 80, 80))
    sk = sketch_data(obj, ncells=90, seed=0)
    run_pca(sk, n_pcs=20)
    run_umap(sk, dims=range(20), min_dist=0.3, seed=42)

    project_data(obj, sk)  # project_umap=True by default

    assert "ref.umap" in obj.reductions
    assert obj.reductions["ref.umap"].cell_embeddings.shape == (len(obj), 2)


def test_project_data_places_from_as_many_neighbours_as_the_model_was_trained_with():
    import warnings

    obj, _ = _clustered_object(sizes=(80, 80, 80))
    sk = sketch_data(obj, ncells=90, seed=0)
    run_pca(sk, n_pcs=20)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="n_jobs value")
        run_umap(sk, dims=range(20), n_neighbors=15, min_dist=0.3, seed=42)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", message="n_jobs value")
        project_data(obj, sk)
    assert obj.reductions["ref.umap"].misc["neighbors"].shape == (len(obj), 15)


def test_project_data_missing_sketch_pca_raises():
    obj, _ = _clustered_object(sizes=(40, 40))
    sk = sketch_data(obj, ncells=40, seed=0)  # no run_pca on the sketch
    with pytest.raises(KeyError, match=r"run run_pca\(sketch\) first"):
        project_data(obj, sk)


# ----------------------------------------------------------------------
# project_data follows ProjectData (#205)
# ----------------------------------------------------------------------


def _normalised_only(sizes=(60, 60, 60), seed=0):
    """A full object as the at-scale skill has it: normalised, never scaled."""
    obj, ct = _clustered_object(sizes=sizes, seed=seed)
    obj.get_assay().layers.pop("scale.data", None)
    return obj, ct


def _analysed_sketch(obj, ncells=90, n_pcs=10, umap=False, n_neighbors=30):
    sk = sketch_data(obj, ncells=ncells, seed=0)
    scale_data(sk)
    run_pca(sk, n_pcs=n_pcs)
    if umap:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="n_jobs value")
            run_umap(sk, dims=range(n_pcs), n_neighbors=n_neighbors, seed=42)
    return sk


def _by_hand(full, sketch, dims):
    """The full data scaled with the sketch's means and SDs (n - 1), clipped at 10."""
    pca = sketch.reductions["pca"]
    feats = list(pca.features())
    ref = sketch.get_assay().layer_data("data", features=feats)
    ref = np.asarray(ref.todense() if sp.issparse(ref) else ref, dtype=float)
    x = full.get_assay().layer_data("data", features=feats)
    x = np.asarray(x.todense() if sp.issparse(x) else x, dtype=float)
    mean, sd = ref.mean(axis=1), ref.std(axis=1, ddof=1)
    sd[sd == 0] = 1.0
    z = np.minimum((x - mean[:, None]) / sd[:, None], 10.0)
    return z.T @ np.asarray(pca.feature_loadings)[:, dims]


def test_project_data_needs_no_scale_data_on_the_full_object():
    """The at-scale skill's example: the full object is normalised, not scaled."""
    obj, ct = _normalised_only()
    assert "scale.data" not in obj.get_assay().layers
    sk = _analysed_sketch(obj)
    project_data(obj, sk, refdata={"predicted": "celltype"}, project_umap=False)
    np.testing.assert_allclose(obj.reductions["pca.full"].cell_embeddings,
                               _by_hand(obj, sk, list(range(10))), atol=1e-10)
    assert np.mean(obj.meta_data["predicted"].to_numpy() == ct) > 0.85


def test_the_sketchs_cells_land_on_their_own_pca_coordinates():
    """Scaled with the full data's statistics they landed several % away (#205)."""
    obj, _ = _clustered_object(sizes=(80, 80, 80))     # scaled on the full data
    sk = _analysed_sketch(obj)
    project_data(obj, sk, project_umap=False)
    rows = [obj.cell_names().index(c) for c in sk.cell_names()]
    np.testing.assert_allclose(obj.reductions["pca.full"].cell_embeddings[rows],
                               sk.reductions["pca"].cell_embeddings, atol=1e-10)


def test_a_cells_projection_does_not_depend_on_the_rest_of_the_full_object():
    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj)
    keep = obj.cell_names()[::2] + [c for c in sk.cell_names() if c not in obj.cell_names()[::2]]
    part = obj.subset(cells=keep)
    project_data(obj, sk, project_umap=False)
    project_data(part, sk, project_umap=False)
    rows = [obj.cell_names().index(c) for c in part.cell_names()]
    np.testing.assert_allclose(part.reductions["pca.full"].cell_embeddings,
                               obj.reductions["pca.full"].cell_embeddings[rows], atol=1e-12)


def test_dims_choose_the_projected_dimensions():
    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj)
    dims = [0, 2, 5]
    project_data(obj, sk, dims=dims, refdata="celltype", project_umap=False)
    dr = obj.reductions["pca.full"]
    np.testing.assert_allclose(dr.cell_embeddings, _by_hand(obj, sk, dims), atol=1e-10)
    np.testing.assert_allclose(dr.feature_loadings,
                               np.asarray(sk.reductions["pca"].feature_loadings)[:, dims])
    with pytest.raises(ValueError, match="0-based dimensions"):
        project_data(obj, sk, dims=[0, 10], project_umap=False)


def test_layer_is_deprecated():
    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj)
    with pytest.warns(FutureWarning, match=r"project_data\(layer=\.\.\.\) is ignored"):
        project_data(obj, sk, layer="scale.data", project_umap=False)


def test_an_sctransform_sketch_is_refused():
    from truecell.sctransform import sctransform

    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj)
    sctransform(sk, verbose=False)
    run_pca(sk, n_pcs=10)
    with pytest.raises(ValueError, match="The sketch's active assay .* is an SCTransform"):
        project_data(obj, sk, project_umap=False)


def test_an_sctransform_full_object_is_refused():
    """Seurat's ProjectData projects from assay = "RNA"; an SCT full object's
    'data' is not log-normalised expression."""
    from truecell.sctransform import sctransform

    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj)
    sctransform(obj, verbose=False)
    reductions = set(obj.reductions)
    with pytest.raises(ValueError, match="The full object's active assay .* is an SCTransform"):
        project_data(obj, sk, project_umap=False)
    assert set(obj.reductions) == reductions


def test_a_sketch_pca_from_another_assay_is_refused():
    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj)
    sk.reductions["pca"].assay_used = "ADT"
    with pytest.raises(ValueError, match="was run on assay 'ADT', but its active assay is 'sketch'"):
        project_data(obj, sk, project_umap=False)


def test_k_weight_is_at_least_2_and_at_most_the_sketchs_cells():
    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj, ncells=90)
    with pytest.raises(ValueError, match="at least 2"):
        project_data(obj, sk, k_weight=1, refdata="celltype", project_umap=False)
    with pytest.raises(ValueError, match=r"k_weight \(91\) is more than the sketch's 90 cells"):
        project_data(obj, sk, k_weight=91, project_umap=False)
    project_data(obj, sk, k_weight=90, refdata="celltype", project_umap=False)
    assert obj.meta_data["celltype.score"].between(0, 1).all()
    # A whole number given as a float is taken, as R takes any number.
    scores = obj.meta_data["celltype.score"].copy()
    project_data(obj, sk, k_weight=90.0, refdata="celltype", project_umap=False)
    np.testing.assert_array_equal(obj.meta_data["celltype.score"], scores)
    with pytest.raises(ValueError, match="whole number"):
        project_data(obj, sk, k_weight=20.5, project_umap=False)


def test_sketch_pca_genes_missing_from_the_full_object_warn():
    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj)
    gone = list(sk.reductions["pca"].features())[:3]
    part = obj.subset(features=[f for f in obj.get_assay().features() if f not in gone])
    with pytest.warns(UserWarning, match="3 of the") as rec:
        project_data(part, sk, project_umap=False)
    assert {r.filename for r in rec if "3 of the" in str(r.message)} == {__file__}


def _umap_from(obj, sk, idx, dist, model):
    import copy

    k = idx.shape[1]
    graph = sp.csr_matrix((dist.ravel(), idx.ravel(), np.arange(0, idx.size + 1, k)),
                          shape=(len(obj), len(sk)))
    placer = copy.copy(model)
    placer.metric = "precomputed"
    placer.n_neighbors = placer._n_neighbors = k
    placer._disconnection_distance = np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return placer.transform(graph)


def test_the_umap_is_placed_from_the_label_votes_neighbours():
    """TransferSketchLabels: the k_weight nearest sketch cells (Euclidean, in the
    projection), cut to as many as the model was trained with, no warning."""
    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj, umap=True, n_neighbors=15)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", message="n_jobs value")
        project_data(obj, sk, k_weight=50)
    emb = obj.reductions["pca.full"].cell_embeddings
    rows = [obj.cell_names().index(c) for c in sk.cell_names()]
    dist, idx = NearestNeighbors(n_neighbors=15).fit(emb[rows]).kneighbors(emb)
    dr = obj.reductions["ref.umap"]
    assert dr.misc["neighbors"].shape == (len(obj), 15)
    assert all(set(a) == set(b) for a, b in zip(dr.misc["neighbors"].tolist(), idx.tolist()))
    np.testing.assert_allclose(dr.misc["neighbor_distances"], dist, atol=1e-6)
    # umap-learn's placement is chaotic (a 1e-7 change in a distance can move a
    # cell by whole units), so it is checked on the very neighbours it was given.
    model = sk.reductions["umap"].misc["umap_model"]
    np.testing.assert_allclose(
        dr.cell_embeddings,
        _umap_from(obj, sk, dr.misc["neighbors"], dr.misc["neighbor_distances"], model),
        atol=1e-6)


def test_fewer_neighbours_than_the_model_warns_as_seurat_does():
    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj, umap=True, n_neighbors=30)
    with pytest.warns(UserWarning, match="trained with 30 neighbours") as rec:
        project_data(obj, sk, k_weight=20)
    assert {r.filename for r in rec if "neighbours" in str(r.message)} == {__file__}
    assert obj.reductions["ref.umap"].misc["neighbors"].shape == (len(obj), 20)


def test_umap_neighbours_are_positions_in_the_sketch_whatever_the_umaps_order():
    import umap

    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj)
    cells = sk.cell_names()
    order = np.random.default_rng(5).permutation(len(sk))
    pca = np.asarray(sk.reductions["pca"].cell_embeddings)
    model = umap.UMAP(n_neighbors=30, random_state=42, n_jobs=1).fit(pca[order])
    sk.reductions["umap"] = DimReduc(cell_embeddings=model.embedding_,
                                     cell_names=[cells[i] for i in order], key="UMAP_",
                                     misc={"umap_model": model})
    project_data(obj, sk)
    emb = obj.reductions["pca.full"].cell_embeddings
    rows = [obj.cell_names().index(c) for c in cells]
    dist, idx = NearestNeighbors(n_neighbors=30).fit(emb[rows]).kneighbors(emb)
    dr = obj.reductions["ref.umap"]
    assert all(set(a) == set(b) for a, b in zip(dr.misc["neighbors"].tolist(), idx.tolist()))
    np.testing.assert_allclose(dr.misc["neighbor_distances"], dist, atol=1e-6)
    to_model = np.argsort(order)          # sketch position -> model row
    placed = _umap_from(obj, sk, to_model[dr.misc["neighbors"]],
                        dr.misc["neighbor_distances"], model)
    np.testing.assert_allclose(dr.cell_embeddings, placed, atol=1e-6)
    # Placed from the sketch positions as if they were model rows, it is not.
    wrong = _umap_from(obj, sk, dr.misc["neighbors"], dr.misc["neighbor_distances"], model)
    assert np.abs(dr.cell_embeddings - wrong).max() > 1.0


def test_sketch_neighbours_are_exact_far_from_the_origin():
    """Far from the origin scikit-learn's brute search loses the order and the
    distances (at 1e4 it puts most rows out of order); centred first and with
    the distances computed again, they are the exact ones."""
    from truecell.sketch import _sketch_neighbours

    rng = np.random.default_rng(0)
    ref = 1e4 + rng.standard_normal((40, 5)) * 1e-3
    query = 1e4 + rng.standard_normal((30, 5)) * 1e-3
    exact = np.linalg.norm(query[:, None] - ref[None], axis=2)
    dist, idx = _sketch_neighbours(query, ref, 10)
    np.testing.assert_array_equal(idx, np.argsort(exact, axis=1, kind="stable")[:, :10])
    np.testing.assert_allclose(dist, np.sort(exact, axis=1)[:, :10], rtol=1e-12, atol=0)
    _, at_self = _sketch_neighbours(ref, ref, 1)
    np.testing.assert_array_equal(at_self[:, 0], np.arange(40))
    assert (_sketch_neighbours(ref, ref, 3)[0][:, 0] == 0).all()


@pytest.mark.parametrize("centre, spread", [(1e4, 1e-3), (1e4, 1e-4), (1e3, 1e-5)])
def test_sketch_neighbours_are_exact_in_clusters_far_from_the_mean(centre, spread):
    """Two tight clusters far apart: centring cannot bring both near the origin,
    so scikit-learn alone returns the wrong neighbours for some or all rows. The
    rows it cannot be trusted on are searched again over the whole sketch."""
    from sklearn.neighbors import NearestNeighbors

    from truecell.sketch import _sketch_neighbours

    rng = np.random.default_rng(0)
    ref = np.vstack([centre + rng.standard_normal((20, 5)) * spread,
                     -centre + rng.standard_normal((20, 5)) * spread])
    query = np.vstack([centre + rng.standard_normal((15, 5)) * spread,
                       -centre + rng.standard_normal((15, 5)) * spread])
    exact = np.linalg.norm(query[:, None] - ref[None], axis=2)
    expected = np.argsort(exact, axis=1, kind="stable")[:, :10]
    centred = ref - ref.mean(axis=0)
    _, alone = NearestNeighbors(n_neighbors=10, algorithm="brute").fit(centred).kneighbors(
        query - ref.mean(axis=0))
    assert any(set(a) != set(b) for a, b in zip(alone.tolist(), expected.tolist()))
    dist, idx = _sketch_neighbours(query, ref, 10)
    np.testing.assert_array_equal(idx, expected)
    np.testing.assert_allclose(dist, np.sort(exact, axis=1)[:, :10], rtol=1e-12, atol=0)


def test_sketch_neighbours_resolve_ties_to_the_earlier_sketch_cell():
    """More identical sketch cells than candidates: the row is searched in full and
    the earliest of the tied cells come back."""
    from truecell.sketch import _sketch_neighbours

    rng = np.random.default_rng(1)
    ref = np.vstack([rng.standard_normal((30, 4)), np.zeros((25, 4))])
    dist, idx = _sketch_neighbours(np.zeros((2, 4)), ref, 5)
    np.testing.assert_array_equal(idx, [[30, 31, 32, 33, 34]] * 2)
    assert (dist == 0).all()


def test_sketch_neighbours_do_not_trust_a_search_within_its_rounding_error(monkeypatch):
    """scikit-learn's distances are good only to its rounding error. A search that
    misses each row's nearest cell, and puts its last candidate no further than
    that error beyond the k-th cell kept, proves nothing: those rows are searched
    again over the whole sketch."""
    import sklearn.neighbors

    from truecell.sketch import _sketch_neighbours

    rng = np.random.default_rng(2)
    ref = rng.standard_normal((40, 4))
    query = rng.standard_normal((3, 4))
    exact = np.linalg.norm(query[:, None] - ref[None], axis=2)
    truth = np.argsort(exact, axis=1, kind="stable")

    class MissesTheNearest:
        def __init__(self, n_neighbors, **_):
            self.n = n_neighbors

        def fit(self, _ref):
            return self

        def kneighbors(self, _query):
            idx = truth[:, 1:self.n + 1]
            dist = np.take_along_axis(exact, idx, axis=1)
            kth_kept = exact[np.arange(len(exact)), truth[:, 5]]
            dist[:, -1] = kth_kept * (1 + 1e-14)
            return dist, idx

    monkeypatch.setattr(sklearn.neighbors, "NearestNeighbors", MissesTheNearest)
    _, idx = _sketch_neighbours(query, ref, 5)
    np.testing.assert_array_equal(idx, truth[:, :5])


def test_sketch_neighbours_come_back_nearest_first(monkeypatch):
    """Whatever order the search hands back, each row is sorted by exact distance."""
    import sklearn.neighbors

    from truecell.sketch import _sketch_neighbours

    real = sklearn.neighbors.NearestNeighbors

    class Reversed(real):
        def kneighbors(self, X):
            d, i = super().kneighbors(X)
            return d[:, ::-1], i[:, ::-1]

    monkeypatch.setattr(sklearn.neighbors, "NearestNeighbors", Reversed)
    rng = np.random.default_rng(1)
    ref, query = rng.standard_normal((25, 4)), rng.standard_normal((12, 4))
    dist, idx = _sketch_neighbours(query, ref, 6)
    exact = np.linalg.norm(query[:, None] - ref[None], axis=2)
    np.testing.assert_array_equal(idx, np.argsort(exact, axis=1)[:, :6])
    assert (np.diff(dist, axis=1) >= 0).all()


def test_the_projection_clips_above_only():
    """ProjectCellEmbeddings clips the scaled data at 10 from above and leaves the
    lower tail: a gene steady in the sketch and off in other cells scales far
    below -10."""
    obj, _ = _normalised_only()
    sk = sketch_data(obj, ncells=90, seed=0)
    gene = next(iter(sk.get_assay().variable_features))
    rng = np.random.default_rng(3)
    steady = 3.0 + 0.01 * rng.standard_normal(90)
    for o, values in ((sk, steady), (obj, np.zeros(len(obj)))):
        data = o.get_assay().layers["data"]
        dense = data.toarray() if hasattr(data, "toarray") else np.array(data)
        row = list(o.get_assay().features()).index(gene)
        dense[row] = values
        if o is obj:
            cols = [obj.cell_names().index(c) for c in sk.cell_names()]
            dense[row, cols] = steady
        o.get_assay().layers["data"] = type(data)(dense) if hasattr(data, "toarray") else dense
    scale_data(sk)
    run_pca(sk, n_pcs=10)
    project_data(obj, sk, project_umap=False)
    feats = list(sk.reductions["pca"].features())
    ref = sk.get_assay().layer_data("data", features=feats)
    ref = ref.toarray() if hasattr(ref, "toarray") else np.asarray(ref)
    full = obj.get_assay().layer_data("data", features=feats)
    full = full.toarray() if hasattr(full, "toarray") else np.asarray(full)
    z = (full - ref.mean(axis=1, keepdims=True)) / ref.std(axis=1, ddof=1, keepdims=True)
    assert z.min() < -100
    loadings = np.asarray(sk.reductions["pca"].feature_loadings)
    np.testing.assert_allclose(obj.reductions["pca.full"].cell_embeddings,
                               np.minimum(z, 10).T @ loadings, atol=1e-9)


def _split(obj, by=2):
    assay = obj.get_assay().split_layers([f"b{i % by}" for i in range(len(obj))], layer="data")
    obj.assays[obj.active_assay] = assay
    return assay


def test_split_layers_that_do_not_hold_each_cell_once_are_refused():
    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj)
    whole = obj.get_assay().layer_data("data")
    assay = _split(obj, by=3)
    del assay.layers["data.b2"]
    with pytest.raises(ValueError, match=r"The full object's 'data' is split into data\.b0, "
                       r"data\.b1, which lack 60 of its cells"):
        project_data(obj, sk, project_umap=False)
    assay._add_layer("data.all", whole, feature_names=assay.features(),
                     cell_names=obj.cell_names())
    with pytest.raises(ValueError, match="hold some of its cells more than once"):
        project_data(obj, sk, project_umap=False)


def _relayer_data(obj, cells):
    """Store ``data`` again for ``cells`` only, in that order."""
    assay = obj.get_assay()
    at = [obj.cell_names().index(c) for c in cells]
    assay._add_layer("data", assay.layer_data("data")[:, at],
                     feature_names=assay.features(), cell_names=cells)


@pytest.mark.parametrize("role", ["full object", "sketch"])
def test_a_data_layer_that_lacks_cells_is_refused(role):
    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj)
    target = obj if role == "full object" else sk
    _relayer_data(target, target.cell_names()[7:])
    with pytest.raises(ValueError, match=f"The {role}'s 'data' layer lacks 7 of its cells"):
        project_data(obj, sk, project_umap=False)


def test_a_data_layer_in_another_cell_order_projects_each_cell_as_itself():
    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj)
    project_data(obj, sk, project_umap=False)
    expected = obj.reductions["pca.full"].cell_embeddings.copy()
    _relayer_data(obj, obj.cell_names()[::-1])
    project_data(obj, sk, project_umap=False)
    np.testing.assert_allclose(obj.reductions["pca.full"].cell_embeddings, expected, atol=1e-10)


def test_a_gene_one_split_layer_lacks_is_left_out_with_a_warning():
    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj)
    gone = next(iter(sk.reductions["pca"].features()))
    kept = [f for f in obj.get_assay().features() if f != gone]
    part = obj.subset(features=kept)
    assay = _split(obj)
    cells = assay.cells(layer="data.b1")
    lacking = assay.layer_data("data.b1", features=kept)
    assay._drop_layer("data.b1")
    assay._add_layer("data.b1", lacking, feature_names=kept, cell_names=cells)
    with pytest.warns(UserWarning, match=f"^1 of the .* genes of the sketch's 'pca' are not in "
                      f"the 'data' of the full object .*: {gone}\\.$"):
        project_data(obj, sk, project_umap=False)
    with pytest.warns(UserWarning, match="1 of the"):
        project_data(part, sk, project_umap=False)
    np.testing.assert_allclose(obj.reductions["pca.full"].cell_embeddings,
                               part.reductions["pca.full"].cell_embeddings, atol=1e-12)


def test_dims_as_a_number_is_refused():
    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj)
    with pytest.raises(TypeError, match=r"dims must be a list or range of 0-based dimensions, "
                       r"not 5; the first 5 are range\(5\)\."):
        project_data(obj, sk, dims=5, project_umap=False)


def test_refdata_takes_a_list_of_columns():
    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj)
    sk.meta_data["half"] = ["x", "y"] * (len(sk) // 2)
    project_data(obj, sk, refdata=["celltype", "half"], project_umap=False)
    got = obj.meta_data[["celltype", "celltype.score", "half", "half.score"]].copy()
    project_data(obj, sk, refdata={"celltype": "celltype", "half": "half"}, project_umap=False)
    pd.testing.assert_frame_equal(got, obj.meta_data[list(got.columns)])
    with pytest.raises(KeyError, match="refdata column 'nope' not found in the sketch"):
        project_data(obj, sk, refdata=["celltype", "nope"], project_umap=False)
    labels = sk.meta_data["celltype"]
    for raw in (labels, labels.to_numpy(), {"new": list(labels)}):
        with pytest.raises(TypeError, match="refdata must be the name of a column in the sketch"):
            project_data(obj, sk, refdata=raw, project_umap=False)


@pytest.mark.parametrize("sd_weight", [0, -1.0, float("nan"), float("inf"), "1", True])
def test_sd_weight_must_be_positive(sd_weight):
    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj)
    with pytest.raises(ValueError, match="sd_weight must be a positive number, not"):
        project_data(obj, sk, refdata="celltype", sd_weight=sd_weight, project_umap=False)


def test_projected_loadings_do_not_change_the_projection():
    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj)
    project_data(obj, sk, project_umap=False)
    want = obj.reductions["pca.full"]
    pca = sk.reductions["pca"]
    genes = [f"EXTRA{i}" for i in range(3)] + pca.features()   # as project_dim leaves it
    pca.set_loadings(np.ones((len(genes), pca.cell_embeddings.shape[1])), feature_names=genes)
    project_data(obj, sk, project_umap=False)
    np.testing.assert_array_equal(obj.reductions["pca.full"].cell_embeddings,
                                  want.cell_embeddings)
    assert obj.reductions["pca.full"].features() == want.features()


def test_project_data_speaks_of_the_sketch_and_the_full_object():
    """Its checks are shared with the mapping functions, whose messages say query,
    reference and reference mapping."""
    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj, umap=True, n_neighbors=30)

    def said(full=obj, sketch=sk, **kwargs):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                project_data(full, sketch, **kwargs)
            except (ValueError, KeyError, TypeError) as err:
                return str(err)
        return " ".join(str(w.message) for w in caught if "n_jobs" not in str(w.message))

    def without(source, change):
        copy = source.subset(cells=source.cell_names())
        change(copy)
        return copy

    genes = list(sk.reductions["pca"].features())
    others = [f for f in obj.get_assay().features() if f not in genes]

    def no_data(o):
        o.get_assay().layers.pop("data")

    shorter = sk.subset(cells=sk.cell_names()[:60])
    messages = {
        "dimensions of the sketch's 'pca'": said(dims=[99]),
        "the full object has none; run normalize_data()": said(full=without(obj, no_data)),
        "the sketch has none; run normalize_data()": said(sketch=without(sk, no_data)),
        "Use run_pca(sketch)": said(sketch=without(
            sk, lambda o: o.reductions["pca"].set_loadings(
                np.empty((0, 10)), projected=False))),
        "genes of the sketch's 'pca' are not in": said(
            full=obj.subset(features=genes[1:] + others)),
        "The full object shares none of": said(full=obj.subset(features=others)),
        "the sketch was subset after run_umap. Run run_umap(sketch": said(sketch=shorter),
        "from their 20 nearest sketch cells": said(k_weight=20),
    }
    for expected, message in messages.items():
        assert expected in message, message
        assert not any(word in message.lower() for word in
                       ("query", "reference", "mapping")), message


def test_a_failing_project_data_leaves_the_full_object_as_it_was():
    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj, umap=True)
    calls = [
        (lambda: project_data(obj, sk, refdata="no_such_column"), KeyError),
        (lambda: project_data(obj, sk, dims=[0, 99]), ValueError),
        (lambda: project_data(obj, sk, dims=10), TypeError),
        (lambda: project_data(obj, sk, refdata=["celltype", "no_such_column"]), KeyError),
        (lambda: project_data(obj, sk, refdata="celltype", sd_weight=0), ValueError),
        (lambda: project_data(obj, sk, k_weight=0), ValueError),
        (lambda: project_data(obj, sk, k_weight=2.5), ValueError),
        (lambda: project_data(obj, sk, k_weight=1), ValueError),
        (lambda: project_data(obj, sk, k_weight=10_000), ValueError),
        # The sketch subset after its UMAP was run.
        (lambda: project_data(obj, sk.subset(cells=sk.cell_names()[:50])), ValueError),
    ]
    with pytest.raises(ValueError, match="k_weight must be a positive whole number"):
        project_data(obj, sk, k_weight=0)
    for call, error in calls:
        columns = list(obj.meta_data.columns)
        reductions = set(obj.reductions)
        with pytest.raises(error):
            call()
        assert list(obj.meta_data.columns) == columns
        assert set(obj.reductions) == reductions
    stranger = obj.subset(cells=[c for c in obj.cell_names() if c != sk.cell_names()[0]])
    with pytest.raises(ValueError, match="not in the full object"):
        project_data(stranger, sk)
    assert set(stranger.reductions) == set()


def test_a_failing_umap_placement_leaves_the_full_object_as_it_was(monkeypatch):
    """The projection and the labels are written only once the placement has run."""
    import truecell.mapping

    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj, umap=True)

    def broken(*args, **kwargs):
        raise RuntimeError("placement failed")

    monkeypatch.setattr(truecell.mapping, "_place_from_neighbours", broken)
    columns = list(obj.meta_data.columns)
    with pytest.raises(RuntimeError, match="placement failed"):
        project_data(obj, sk, refdata={"predicted": "celltype"})
    assert list(obj.meta_data.columns) == columns
    assert set(obj.reductions) == set()


def test_a_umap_run_on_other_cells_than_the_sketchs_is_refused():
    import umap

    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj)
    cells = sk.cell_names()[:60]
    pca = np.asarray(sk.reductions["pca"].cell_embeddings)[:60]
    model = umap.UMAP(n_neighbors=15, random_state=42, n_jobs=1).fit(pca)
    sk.reductions["umap"] = DimReduc(cell_embeddings=model.embedding_, cell_names=cells,
                                     key="UMAP_", misc={"umap_model": model})
    with pytest.raises(ValueError, match="lacks some of the sketch's cells"):
        project_data(obj, sk)
    assert set(obj.reductions) == set()
    project_data(obj, sk, project_umap=False)
    assert set(obj.reductions) == {"pca.full"}


def test_the_stale_umap_message_advises_a_call_that_runs():
    """The refusal's advice, run_umap(sketch, dims=...), and not run_umap(sketch).

    run_umap with neither dims nor graph raises, as Seurat's RunUMAP does (#242).
    """
    import umap

    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj)
    pca = np.asarray(sk.reductions["pca"].cell_embeddings)[:60]
    model = umap.UMAP(n_neighbors=15, random_state=42, n_jobs=1).fit(pca)
    sk.reductions["umap"] = DimReduc(cell_embeddings=model.embedding_,
                                     cell_names=sk.cell_names()[:60],
                                     key="UMAP_", misc={"umap_model": model})
    with pytest.raises(ValueError) as refused:
        project_data(obj, sk)
    assert "Run run_umap(sketch, dims=...) again." in str(refused.value)
    with pytest.raises(ValueError):
        run_umap(sk)
    # The advised call, with the dims filled in, clears the refusal.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="n_jobs value")
        run_umap(sk, dims=range(10), seed=42)
    project_data(obj, sk, dims=range(10))
    assert {"pca.full", "ref.umap"} <= set(obj.reductions)


def test_sd_weight_sets_the_kernel():
    """FindWeightsNN's kernel, 1 - exp(-(1 - d/d_k) / (2/sd)^2), normalised."""
    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj)
    # Labels that do not follow the clusters, so that the scores spread.
    sk.meta_data["mixed"] = np.random.default_rng(3).choice(list("abc"), len(sk))
    scores = {}
    for sd in (1.0, 3.0):
        project_data(obj, sk, refdata={"p": "mixed"}, k_weight=10, sd_weight=sd,
                     project_umap=False)
        scores[sd] = obj.meta_data["p.score"].to_numpy().copy()
    emb = obj.reductions["pca.full"].cell_embeddings
    rows = [obj.cell_names().index(c) for c in sk.cell_names()]
    dist, idx = NearestNeighbors(n_neighbors=10).fit(emb[rows]).kneighbors(emb)
    labels = sk.meta_data.loc[sk.cell_names(), "mixed"].astype(str).to_numpy()[idx]
    for sd, got in scores.items():
        w = 1 - np.exp(-(1 - dist / dist[:, -1:]) / (2 / sd) ** 2)
        w /= w.sum(axis=1, keepdims=True)
        best = np.array([max(np.bincount(np.unique(r, return_inverse=True)[1], weights=x))
                         for r, x in zip(labels, w)])
        np.testing.assert_allclose(got, best, atol=1e-10)
    assert np.abs(scores[1.0] - scores[3.0]).max() > 0.01


def test_a_cell_on_all_its_neighbours_weighs_them_equally():
    from truecell.sketch import _sketch_weights

    w = _sketch_weights(np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 2.0]]), 1.0)
    np.testing.assert_allclose(w[0], [1 / 3] * 3)
    assert np.isfinite(w).all() and w[1, -1] == 0


def test_a_umap_holding_cells_the_sketch_lacks_is_refused():
    """A UMAP run on the sketch's cells and one more."""
    import umap

    obj, _ = _normalised_only()
    sk = _analysed_sketch(obj)
    outsider = next(c for c in obj.cell_names() if c not in set(sk.cell_names()))
    pca = np.asarray(sk.reductions["pca"].cell_embeddings)
    rows = np.vstack([pca, pca[:1] + 0.01])
    model = umap.UMAP(n_neighbors=15, random_state=42, n_jobs=1).fit(rows)
    sk.reductions["umap"] = DimReduc(cell_embeddings=model.embedding_,
                                     cell_names=sk.cell_names() + [outsider],
                                     key="UMAP_", misc={"umap_model": model})
    with pytest.raises(ValueError, match="holds cells the sketch does not"):
        project_data(obj, sk)
    assert set(obj.reductions) == set()


@pytest.mark.parametrize("categorical", [True, False])
def test_an_unlabelled_sketch_cell_votes_for_nothing(categorical):
    """It used to be a class called "nan" (#405)."""
    obj, _ = _clustered_object(sizes=(60, 60))
    sk = sketch_data(obj, ncells=60, seed=0)
    run_pca(sk, n_pcs=10)
    whole = sk.meta_data["celltype"].astype(str)
    part = whole.where(np.arange(len(whole)) % 3 > 0)
    sk.meta_data["part"] = pd.Categorical(part) if categorical else part
    project_data(obj, sk, refdata={"all": "celltype", "some": "part"}, project_umap=False)
    assert obj.meta_data["some"].astype(str).tolist() == obj.meta_data["all"].astype(str).tolist()
    assert (obj.meta_data["some.score"] <= obj.meta_data["all.score"] + 1e-12).all()
    sk.meta_data["none"] = None
    with pytest.raises(ValueError, match="No sketch cell has a value in 'none'"):
        project_data(obj, sk, refdata={"n": "none"}, project_umap=False)


# ----------------------------------------------------------------------
# the truncated SVD's scores
# ----------------------------------------------------------------------


def test_the_same_seed_draws_the_same_cells_when_cells_tie():
    """The SVD started from numpy's global stream, so equal cells got scores that
    differed in the last digit, another way each call: 88 to 92 of 100 cells agreed."""
    rng = np.random.default_rng(0)
    half = rng.poisson(rng.gamma(1, 1, (120, 4))[:, rng.integers(0, 4, 150)])
    obj = create_truecell_object(sp.csc_matrix(np.hstack([half, half]).astype(float)),
                                 feature_names=[f"g{i}" for i in range(120)],
                                 cell_names=[f"c{i}" for i in range(300)])
    normalize_data(obj)
    obj.get_assay().variable_features = [f"g{i}" for i in range(120)]
    np.random.seed(0)
    state = np.random.get_state()[1].copy()
    drawn = [sketch_data(obj, ncells=100, seed=5).cell_names() for _ in range(4)]
    assert drawn == drawn[:1] * 4
    assert np.array_equal(np.random.get_state()[1], state)


@pytest.mark.parametrize("layout", [sp.csr_matrix, np.asarray])
def test_leverage_counts_only_the_directions_the_data_has(layout):
    """Data of rank 12: the exact scores, which sum to 12. The other 38 vectors of
    the rank-50 SVD span nothing, and each call counted other ones."""
    A = np.random.default_rng(0).poisson(1.0, (80, 200)).astype(float)
    A[12:] = 0
    _, _, vt = np.linalg.svd(A[:12], full_matrices=False)
    np.testing.assert_allclose(_leverage_exact(layout(A)), (vt ** 2).sum(axis=0), rtol=1e-9)
