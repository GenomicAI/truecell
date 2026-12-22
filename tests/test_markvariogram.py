"""Tests for find_spatially_variable_features(method="markvariogram"), the default."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from truecell import create_truecell_object, find_spatially_variable_features
from truecell.preprocessing import normalize_data, scale_data
from truecell.spatial.fov import create_fovs
from truecell.spatial.variable_features import (
    _mark_variogram,
    _nrd0_of_pairs,
    _variogram_weights,
)

REF = json.loads((Path(__file__).parent / "data" / "r_markvariogram_reference.json").read_text())


def _grid(side: int) -> np.ndarray:
    """A side × side lattice of cells, one unit apart."""
    gx, gy = np.meshgrid(np.arange(side, dtype=float), np.arange(side, dtype=float))
    return np.column_stack([gx.ravel(), gy.ravel()])


def _centre(Z: np.ndarray) -> np.ndarray:
    return Z - Z.mean(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Against Seurat 6.0.1 (tests/data/make_markvariogram_reference.R)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def seurat_obj():
    cells = list(REF["cells"])
    obj = create_truecell_object(sp.csc_matrix(np.asarray(REF["counts"], dtype=float)),
                                 feature_names=list(REF["genes"]), cell_names=cells)
    normalize_data(obj)
    scale_data(obj, features=list(REF["genes"]))
    image = np.where(np.arange(len(cells)) < REF["n_random"], "random", "lattice")
    obj.images = create_fovs(pd.DataFrame({"x": REF["x"], "y": REF["y"], "cell": cells}),
                             fov=image, assay="RNA")
    return obj


@pytest.mark.parametrize("case", REF["cases"],
                         ids=[f"{c['image']}-{c['r_metric']}" for c in REF["cases"]])
@pytest.mark.filterwarnings("ignore:r_metric=500")
def test_values_and_ranks_are_seurats(seurat_obj, case):
    """The case with neither given is a call that leaves the method out: Seurat's
    default is the mark variogram at r.metric = 5 on the first image (#282)."""
    given = {k: case[k] for k in ("image", "r_metric") if case[k] is not None}
    res = find_spatially_variable_features(seurat_obj, **given)
    ref = pd.DataFrame({"gamma": case["gamma"], "rank": case["rank"]}, index=case["gene"])
    np.testing.assert_allclose(res["markvariogram"].reindex(ref.index), ref["gamma"], rtol=1e-8)
    assert res["markvariogram_rank"].reindex(ref.index).tolist() == ref["rank"].tolist()


def test_a_distance_beyond_the_curve_warns_and_reads_its_end(seurat_obj):
    end = next(c["curve_max"] for c in REF["cases"] if c["image"] == "lattice")
    with pytest.warns(UserWarning, match=f"beyond the largest distance.*{end:.4g}"):
        far = find_spatially_variable_features(seurat_obj, image="lattice", r_metric=500.0)
    pd.testing.assert_frame_equal(
        far, find_spatially_variable_features(seurat_obj, image="lattice", r_metric=end))


# ---------------------------------------------------------------------------
# Statistic correctness
# ---------------------------------------------------------------------------

def test_mark_variogram_matches_brute_force():
    """The sparse identity equals the explicit pair-by-pair double sum."""
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 10, (60, 2))
    Z = _centre(rng.normal(size=(4, 60)))
    K = _variogram_weights(xy, 2.0)
    Kd = K.toarray()
    assert (Kd == Kd.T).all() and Kd.diagonal().sum() == 0      # symmetric, no self-pairs

    brute = [np.sum(Kd * 0.5 * (z[:, None] - z[None, :]) ** 2) / Kd.sum() / np.mean(z**2) for z in Z]
    np.testing.assert_allclose(_mark_variogram(Z, K), brute)


def test_nrd0_counts_each_pair_in_both_directions():
    d = np.random.default_rng(0).uniform(0, 5, 41)
    both = np.repeat(d, 2)
    iqr = np.subtract(*np.percentile(both, [75, 25]))
    expected = 0.9 * min(both.std(ddof=1), iqr / 1.34) * len(both) ** -0.2
    assert _nrd0_of_pairs(d) == pytest.approx(expected, rel=1e-12)


def test_unstructured_marks_sit_at_one():
    """With no spatial structure, cells r apart differ as much as any two cells."""
    rng = np.random.default_rng(1)
    xy = _grid(20)
    Z = _centre(rng.normal(size=(20, len(xy))))

    gamma = _mark_variogram(Z, _variogram_weights(xy, 3.0))
    assert abs(gamma.mean() - 1.0) < 0.05
    assert np.all(np.abs(gamma - 1.0) < 0.2)


def test_structured_marks_sit_below_one():
    """A smooth spatial gradient still has most of its variance intact at r."""
    xy = _grid(20)
    Z = _centre(np.vstack([xy[:, 0], xy[:, 1]]))

    gamma = _mark_variogram(Z, _variogram_weights(xy, 3.0))
    assert np.all(gamma < 0.2)


def test_gamma_ignores_the_scale_of_expression():
    """Normalising by the gene's own variance makes γ shift- and scale-free."""
    rng = np.random.default_rng(2)
    xy = _grid(12)
    z = np.exp(-((xy[:, 0] - 6) ** 2 + (xy[:, 1] - 6) ** 2) / 8) + rng.normal(0, 0.1, len(xy))
    Z = _centre(np.vstack([z, 100.0 * z + 7.0]))

    gamma = _mark_variogram(Z, _variogram_weights(xy, 2.0))
    assert np.isclose(gamma[0], gamma[1])


def test_r_metric_is_in_the_units_of_the_coordinates():
    """As Seurat's r.metric: a slide in other units needs r_metric in them too."""
    rng = np.random.default_rng(3)
    xy = _grid(16)
    Z = _centre(np.vstack([xy[:, 0] + rng.normal(0, 1, len(xy)), rng.normal(size=len(xy))]))
    here = _mark_variogram(Z, _variogram_weights(xy, 3.0))
    np.testing.assert_allclose(here, _mark_variogram(Z, _variogram_weights(xy * 1000.0, 3000.0)))
    assert not np.allclose(here, _mark_variogram(Z, _variogram_weights(xy * 1000.0, 3.0)))


def test_a_lattice_far_wider_than_the_kernel_reads_its_neighbours():
    """Every pair 60 bandwidths from r: the kernel underflows, and the ratio must not
    become 0 / 0. What is left is the nearest pairs."""
    xy = _grid(20) * 100.0
    z = _centre((np.indices((20, 20)).sum(axis=0).ravel() % 2)[None, :].astype(float))
    gamma = _mark_variogram(z, _variogram_weights(xy, 1.0, bandwidth=1.5))
    np.testing.assert_allclose(gamma, 2.0)          # neighbours always differ: ½·1² / ¼


def test_flat_gene_has_no_variogram():
    """A gene with no variance has nothing to decay, so γ is undefined."""
    xy = _grid(9)
    Z = _centre(np.vstack([np.zeros(len(xy)), np.arange(len(xy), dtype=float)]))

    gamma = _mark_variogram(Z, _variogram_weights(xy, 2.0))
    assert np.isnan(gamma[0])
    assert np.isfinite(gamma[1])


def test_coordinates_without_a_variogram_raise():
    line = np.column_stack([np.arange(30.0), np.zeros(30)])
    with pytest.raises(ValueError, match="on one line"):
        _variogram_weights(line, 5.0)
    corners = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    with pytest.raises(ValueError, match="No two cells are within 2.5"):
        _variogram_weights(corners, 1.0)


# ---------------------------------------------------------------------------
# End-to-end
# ---------------------------------------------------------------------------

N_RAND = 22
RAND_GENES = [f"rand{i}" for i in range(N_RAND)]
STRUCTURED = ["grad-x", "grad-y", "blob"]


@pytest.fixture
def spatial_obj():
    """A 24×24 lattice; grad-x/grad-y/blob are spatially structured, rand* are not.

    The slide has to be a good deal wider than the distance the variogram is read
    at, or ``r_metric=5`` spans a third of the tissue, few pairs land in the band
    and γ gets noisy. The blob is wide for the same reason: a bump only a cell or
    two across is *fully* decorrelated five cells out, and would score as
    unstructured — correctly, but that is not what this fixture is here to show.

    ``silent`` is never detected in any cell — a real thing on a panel, and the
    one gene that cannot be scored at all.
    """
    rng = np.random.default_rng(0)
    xy = _grid(24)
    n = len(xy)
    genes = STRUCTURED + RAND_GENES + ["silent"]

    X = np.zeros((len(genes), n))
    X[0] = xy[:, 0]
    X[1] = xy[:, 1]
    X[2] = np.exp(-((xy[:, 0] - 12) ** 2 + (xy[:, 1] - 12) ** 2) / 50) * 10
    for i in range(N_RAND):
        X[3 + i] = rng.poisson(5, n)
    # X[-1] ("silent") stays all zero.

    obj = create_truecell_object(
        counts=sp.csc_matrix(np.abs(X) * 3),
        feature_names=genes,
        cell_names=[f"c{i}" for i in range(n)],
    )
    coords = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "cell": obj.cell_names()})
    obj.images = create_fovs(coords, assay="RNA", default_name="rna")
    normalize_data(obj)
    return obj


def test_markvariogram_ranks_structured_genes_first(spatial_obj):
    res = find_spatially_variable_features(spatial_obj, layer="data", method="markvariogram")

    assert list(res.columns) == ["markvariogram", "markvariogram_rank"]
    assert set(res.index[:3]) == set(STRUCTURED)
    # Structured genes keep most of their variance across five cell-widths;
    # unstructured ones have spent all of it and sit at γ ≈ 1.
    assert (res.loc[STRUCTURED, "markvariogram"] < 0.6).all()
    assert (res.loc[RAND_GENES, "markvariogram"] > 0.8).all()

    assert res["markvariogram_rank"].is_monotonic_increasing
    assert res["markvariogram_rank"].iloc[0] == 1


def test_undetected_gene_is_ranked_last(spatial_obj):
    res = find_spatially_variable_features(spatial_obj, layer="data", method="markvariogram")
    assert np.isnan(res.loc["silent", "markvariogram"])
    assert res.index[-1] == "silent"
    assert res.loc["silent", "markvariogram_rank"] == len(res)


def test_moransi_also_survives_an_undetected_gene(spatial_obj):
    """The NaN score is ranked, not crashed on — both methods share that path."""
    res = find_spatially_variable_features(spatial_obj, layer="data", method="moransi", k=8)
    assert np.isnan(res.loc["silent", "moransi"])
    assert res.index[-1] == "silent"


@pytest.mark.parametrize("options", [
    {"method": "markvariogram"},
    {"method": "moransi", "weights": "inverse_square"},
    {"method": "moransi", "weights": "knn", "k": 8},
])
def test_a_gene_undetected_in_one_of_two_scaled_slices_is_ranked_last(options):
    """Its scaled value is constant there and not 0, and rounding left it a score (#381)."""
    rng = np.random.default_rng(0)
    n, m = 120, 60
    xy = rng.uniform(0, 30, (2 * n, 2))
    X = rng.poisson(3, (m, 2 * n)).astype(float)
    X[0] += np.round(xy[:, 0])                       # a gradient across the slide
    X[m // 2:, :n] = 0                               # detected in the second slice only
    genes = [f"g{i}" for i in range(m)]
    obj = create_truecell_object(counts=sp.csc_matrix(X), feature_names=genes,
                                 cell_names=[f"c{i}" for i in range(2 * n)])
    cells = np.array(obj.cell_names())
    obj.images = {}
    for name, part in (("one", slice(0, n)), ("two", slice(n, 2 * n))):
        coords = pd.DataFrame({"x": xy[part, 0], "y": xy[part, 1], "cell": cells[part]})
        obj.images.update(create_fovs(coords, assay="RNA", default_name=name))
    normalize_data(obj)
    scale_data(obj, features=genes)

    res = find_spatially_variable_features(obj, image="one", **options)
    score, flat = res[options["method"]], genes[m // 2:]
    assert score[flat].isna().all()
    assert set(res.index[-len(flat):]) == set(flat)
    assert res.index[0] == "g0" and score.drop(flat).notna().all()


def test_both_methods_agree_on_the_top_gene(spatial_obj):
    """Two different statistics, one slide — they had better pick the same gene."""
    mv = find_spatially_variable_features(spatial_obj, layer="data", method="markvariogram")
    mi = find_spatially_variable_features(spatial_obj, layer="data", method="moransi", k=8)
    assert set(mv.index[:3]) == set(mi.index[:3]) == set(STRUCTURED)


def test_results_written_to_feature_metadata(spatial_obj):
    res = find_spatially_variable_features(spatial_obj, layer="data", method="markvariogram")
    meta = spatial_obj.assays["RNA"].meta_data
    for col in ("markvariogram", "markvariogram_rank"):
        assert col in meta.columns
    assert np.isclose(meta.loc["blob", "markvariogram"], res.loc["blob", "markvariogram"])


def test_features_argument_restricts_output(spatial_obj):
    res = find_spatially_variable_features(
        spatial_obj, layer="data", features=["blob", "rand0"], method="markvariogram")
    assert set(res.index) == {"blob", "rand0"}
    assert res.index[0] == "blob"


def test_r_metric_reads_the_variogram_further_out(spatial_obj):
    """The blob decorrelates with distance, so γ climbs as r grows."""
    near = find_spatially_variable_features(
        spatial_obj, layer="data", method="markvariogram", r_metric=2.0)
    far = find_spatially_variable_features(
        spatial_obj, layer="data", method="markvariogram", r_metric=6.0)
    assert near.loc["blob", "markvariogram"] < far.loc["blob", "markvariogram"]


def test_bandwidth_widens_the_band_without_moving_the_answer(spatial_obj):
    """A wider band averages over more pairs; the gene ranking is unmoved."""
    narrow = find_spatially_variable_features(
        spatial_obj, layer="data", method="markvariogram", bandwidth=0.3)
    wide = find_spatially_variable_features(
        spatial_obj, layer="data", method="markvariogram", bandwidth=1.0)
    assert not np.isclose(
        narrow.loc["blob", "markvariogram"], wide.loc["blob", "markvariogram"])
    assert set(narrow.index[:3]) == set(wide.index[:3])


def test_bad_parameters_raise(spatial_obj):
    with pytest.raises(ValueError, match="r_metric must be positive"):
        find_spatially_variable_features(
            spatial_obj, layer="data", method="markvariogram", r_metric=0.0)
    with pytest.raises(ValueError, match="bandwidth must be positive"):
        find_spatially_variable_features(
            spatial_obj, layer="data", method="markvariogram", bandwidth=-1.0)
