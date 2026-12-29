"""UMAP, t-SNE and Harmony against Seurat 6.0.1, by the neighbours the cells keep (#507).

The three draw random numbers from their own libraries, so no coordinate can be compared. What can
be: R's runs with different seeds have a share of each cell's 15 nearest neighbours in common, and
truecell's runs must have as much in common with R's. ``tests/data/embeddings_r_reference.json``
holds R's layouts for five seeds: ``RunUMAP``, ``RunTSNE`` and ``IntegrateLayers`` with
``HarmonyIntegration``, on the 720 cells and first 10 PCs of ``tests/data/integration``.

Regenerate with:

    Rscript tests/data/make_embeddings_r_reference.R
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree

import truecell as tc
from truecell.io import read_10x

DATA = Path(__file__).parent / "data"
R = json.loads((DATA / "embeddings_r_reference.json").read_text())
SEEDS = range(1, 6)

# Share of the 15 nearest neighbours, truecell's runs with R's five, as a mean. From a sweep of 20
# seeds in each tool, all pairs (RR two runs of R, TR one of each):
#
#            RR              TR              one truecell seed    a wrong run
#   umap     0.613           0.614           0.584 to 0.638       0.545, euclidean metric
#   tsne     0.798           0.808           0.824                0.715, perplexity 15
#   harmony  0.840           0.841           0.809 to 0.875       0.765, one round
#
# Each floor lies between the two last columns. UMAP's cannot tell 30 neighbours from 15 (0.608) or
# min_dist 0.3 from 0.01 (0.596): test_default_parity holds the defaults, and the last test the curve.
FLOOR = {"umap": 0.57, "tsne": 0.77, "harmony": 0.79}


@pytest.fixture(scope="module")
def cells():
    counts, genes, names = read_10x(DATA / "integration")
    meta = pd.read_csv(DATA / "integration" / "metadata.csv", index_col=0)
    column = {cell: i for i, cell in enumerate(names)}
    obj = tc.create_truecell_object(
        counts.tocsc()[:, [column[c] for c in meta.index]].astype(float), feature_names=list(genes),
        cell_names=list(meta.index), min_cells=0, min_features=0, meta_data=meta)
    tc.normalize_data(obj)
    obj.get_assay().variable_features = R["features"]
    tc.scale_data(obj)
    tc.run_pca(obj, n_pcs=10)
    np.testing.assert_allclose(np.abs(obj.reductions["pca"].cell_embeddings), np.array(R["pca"]).T,
                               atol=1e-6)
    return obj


def _neighbours(layout):
    return cKDTree(layout).query(layout, k=16)[1][:, 1:]


def _shared(a, b):
    return np.mean([len(set(x) & set(y)) for x, y in zip(a, b)]) / a.shape[1]


def _with_r(name, layouts):
    """The mean share of neighbours between ``layouts`` and R's five of the same method."""
    theirs = [_neighbours(np.array(x).T) for x in R[name]]
    return np.mean([_shared(_neighbours(x), y) for x in layouts for y in theirs])


@pytest.mark.parametrize("name", FLOOR)
def test_the_floor_is_below_what_rs_runs_share(name):
    theirs = [_neighbours(np.array(x).T) for x in R[name]]
    assert len(theirs) == 5
    among_r = np.mean([_shared(a, b) for a, b in combinations(theirs, 2)])
    assert FLOOR[name] < among_r < FLOOR[name] + 0.07


def test_umap_keeps_the_neighbours_seurats_keeps(cells):
    layouts = []
    for seed in SEEDS:
        tc.run_umap(cells, dims=range(10), seed=seed)
        layouts.append(cells.reductions["umap"].cell_embeddings)
    assert _with_r("umap", layouts) > FLOOR["umap"]


def test_tsne_keeps_the_neighbours_seurats_keeps(cells):
    """One run: it starts from the PCA, so that the seed changes nothing here."""
    tc.run_tsne(cells, dims=range(10))
    assert _with_r("tsne", [cells.reductions["tsne"].cell_embeddings]) > FLOOR["tsne"]


def _harmony(cells, **options):
    pytest.importorskip("harmonypy")
    layouts = []
    for seed in SEEDS:
        tc.integrate_layers(cells, method="harmony", group_by="batch", seed=seed, **options)
        layouts.append(cells.reductions["harmony"].cell_embeddings)
    return layouts


def test_harmony_keeps_the_neighbours_seurats_keeps(cells):
    assert _with_r("harmony", _harmony(cells)) > FLOOR["harmony"]
    assert _with_r("harmony", [cells.reductions["pca"].cell_embeddings]) < FLOOR["harmony"] - 0.05


def test_seurats_harmony_settings_change_little(cells):
    """``HarmonyIntegration`` lets each clustering step run longer than harmony itself does."""
    seurats, harmonys = R["harmony_settings"], R["harmony_library_settings"]
    differ = ("max.iter.cluster", "epsilon.cluster")
    assert [seurats[s] for s in differ] == [20, 1e-5]
    assert [harmonys[s] for s in differ] == [4, 1e-3]
    # Every setting truecell passes is what Seurat has by default.
    for setting in ("tau", "block.size", "max.iter.harmony", "epsilon.harmony", "sigma"):
        assert seurats[setting] == {"tau": 0, "block.size": 0.05, "max.iter.harmony": 10,
                                    "epsilon.harmony": 0.01, "sigma": 0.1}[setting]
    ours = _harmony(cells)
    theirs = _harmony(cells, max_iter_cluster=20, epsilon_cluster=1e-5)
    assert _with_r("harmony", theirs) > FLOOR["harmony"]
    # Two seeds share 0.84, and the two settings with the same seed 0.99.
    assert np.mean([_shared(_neighbours(a), _neighbours(b)) for a, b in zip(ours, theirs)]) > 0.9


@pytest.mark.parametrize("curve", R["curves"], ids=lambda c: str(c["min_dist"]))
def test_umap_fits_seurats_curve_to_min_dist(cells, curve):
    tc.run_umap(cells, dims=range(10), min_dist=curve["min_dist"], n_epochs=1)
    model = cells.reductions["umap"].misc["umap_model"]
    np.testing.assert_allclose([model._a, model._b], [curve["a"], curve["b"]], rtol=1e-5)
