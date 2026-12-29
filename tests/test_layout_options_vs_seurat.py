"""The options of UMAP, t-SNE and Harmony, against Seurat 6.0.1 (#510, #511).

What is random is compared by the neighbours the cells keep, as in
``test_embeddings_vs_seurat.py``: ``RunUMAP`` and ``RunTSNE`` from genes, ``RunTSNE`` on some of the
cells and from distances, and ``HarmonyIntegration`` with ``tau``. The curve ``RunUMAP`` fits to
``spread`` is not random. That each remaining option reaches umap-learn or harmonypy is checked
on the call. R's numbers are in ``tests/data/layout_options_r_reference.json``.

Regenerate with:

    Rscript tests/data/make_layout_options_r_reference.R
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist, squareform
from test_embeddings_vs_seurat import _neighbours, _shared, cells  # noqa: F401

import truecell as tc
from truecell.dimreduc import DimReduc

R = json.loads((Path(__file__).parent / "data" / "layout_options_r_reference.json").read_text())
GENES, SOME = R["genes"], R["cells"]

# Share of the 15 nearest neighbours with R's three runs, as a mean, from four seeds here:
#
#                     R with R    truecell with R    a wrong run
#   umap_features     0.536       0.513 to 0.529     0.259, scale.data in place of data
#   tsne_features     0.544       0.536              0.215, 30 of the 40 genes
#   tsne_cells        0.814       0.776              0.777, taken out of the layout of every cell
#   tsne_distances    0.860       0.851 to 0.891     0.823, the distances squared
#   harmony_tau       0.942       0.901 to 0.946     0.664 to 0.823, tau = 0
#
# tsne_cells and tsne_distances cannot tell those wrong runs apart, and have a test of their own.
FLOOR = {"umap_features": 0.45, "tsne_features": 0.48, "tsne_cells": 0.72,
         "tsne_distances": 0.80, "harmony_tau": 0.89}
SEURATS_HARMONY = {"max_iter_cluster": 20, "epsilon_cluster": 1e-5}


@pytest.fixture
def obj(cells):  # noqa: F811
    """The object of the other tests, with its own list of reductions."""
    import copy

    view = copy.copy(cells)
    view.reductions = {"pca": cells.reductions["pca"]}
    view.graphs = {}
    return view


def _layout(obj, name):
    return np.asarray(obj.reductions[name].cell_embeddings)


def _with_r(name, layouts):
    theirs = [_neighbours(np.array(x).T) for x in R["layouts"][name]]
    return np.mean([_shared(_neighbours(x), y) for x in layouts for y in theirs])


def _distances(obj, metric="cityblock"):
    pca = pd.DataFrame(_layout(obj, "pca")[:, :5], index=obj.cell_names()).loc[SOME]
    return pd.DataFrame(squareform(pdist(pca, metric)), index=SOME, columns=SOME)


# ------------------------------------------------------------- against Seurat

def test_the_floors_are_below_what_rs_runs_share():
    assert set(R["layouts"]) == set(FLOOR)
    for name, layouts in R["layouts"].items():
        theirs = [_neighbours(np.array(x).T) for x in layouts]
        among_r = np.mean([_shared(a, b) for a, b in combinations(theirs, 2)])
        assert FLOOR[name] < among_r < FLOOR[name] + 0.1


def test_umap_from_genes(obj):
    layouts = []
    for seed in range(3):
        tc.run_umap(obj, features=GENES, seed=seed)
        layouts.append(_layout(obj, "umap"))
    assert _with_r("umap_features", layouts) > FLOOR["umap_features"]
    assert obj.reductions["umap"].misc["umap_features"] == GENES
    assert obj.reductions["umap"].assay_used == "RNA"


def test_umap_from_genes_reads_the_layer_asked_for(obj, monkeypatch):
    import umap

    read = []
    original = umap.UMAP.fit_transform

    def recorded(self, X, *args, **kwargs):
        read.append(np.array(X))
        return original(self, X, *args, **kwargs)

    monkeypatch.setattr(umap.UMAP, "fit_transform", recorded)
    assay = obj.get_assay()
    for layer in ("data", "counts", "scale.data"):
        tc.run_umap(obj, features=GENES[:5], layer=layer, n_epochs=1)
        held = assay.layer_data(layer)
        held = held.toarray() if hasattr(held, "toarray") else np.asarray(held)
        rows = [assay.features(layer).index(g) for g in GENES[:5]]
        np.testing.assert_array_equal(read[-1], held[rows].T)


def test_tsne_from_genes(obj):
    tc.run_tsne(obj, features=GENES)
    assert _with_r("tsne_features", [_layout(obj, "tsne")]) > FLOOR["tsne_features"]
    ours = _layout(obj, "tsne")
    tc.run_tsne(obj, dims=None, features=GENES)       # as Seurat has it
    np.testing.assert_array_equal(ours, _layout(obj, "tsne"))


def test_tsne_of_some_cells(obj):
    tc.run_tsne(obj, dims=range(10), cells=SOME[::-1])
    assert obj.reductions["tsne"].cells() == SOME     # the object's order
    assert _with_r("tsne_cells", [_layout(obj, "tsne")]) > FLOOR["tsne_cells"]
    # The layout is of these cells alone, as in an object that has no others.
    alone = obj.subset(cells=SOME)
    tc.run_tsne(alone, dims=range(10))
    np.testing.assert_allclose(_layout(obj, "tsne"), _layout(alone, "tsne"), atol=1e-9)
    tc.run_tsne(obj, features=GENES, cells=SOME)
    assert obj.reductions["tsne"].cells() == SOME


def test_tsne_from_distances(obj):
    distances = _distances(obj)
    np.testing.assert_allclose(distances.iloc[0, 1:6], R["distances"], rtol=1e-8)
    layouts = []
    for seed in range(3):
        tc.run_tsne(obj, distance_matrix=distances, seed=seed)
        layouts.append(_layout(obj, "tsne"))
    assert obj.reductions["tsne"].cells() == SOME
    assert _with_r("tsne_distances", layouts) > FLOOR["tsne_distances"]


def test_harmony_with_tau(obj):
    pytest.importorskip("harmonypy")
    shared = {}
    for tau in (200, 0):
        layouts = []
        for seed in range(5):
            tc.integrate_layers(obj, method="harmony", group_by="batch", seed=seed, tau=tau,
                                **SEURATS_HARMONY)
            layouts.append(_layout(obj, "harmony"))
        shared[tau] = _with_r("harmony_tau", layouts)
    assert shared[0] < FLOOR["harmony_tau"] - 0.1 < FLOOR["harmony_tau"] < shared[200]


@pytest.mark.parametrize("curve", R["curves"], ids=lambda c: str(c["spread"]))
def test_umap_fits_seurats_curve_to_spread(obj, curve):
    tc.run_umap(obj, dims=range(10), spread=curve["spread"], n_epochs=1)
    model = obj.reductions["umap"].misc["umap_model"]
    np.testing.assert_allclose([model._a, model._b], [curve["a"], curve["b"]], rtol=1e-4)


def test_a_curve_that_is_given_is_used(obj):
    given = R["given_curve"]
    assert given == {"a": 1.2, "b": 0.9}
    tc.run_umap(obj, dims=range(10), spread=5, n_epochs=1, **given)
    model = obj.reductions["umap"].misc["umap_model"]
    assert [model._a, model._b] == [1.2, 0.9]


# ----------------------------------------------------------- the calls behind

OPTIONS = {
    "spread": 2.0, "a": 1.5, "b": 0.9, "learning_rate": 0.5, "repulsion_strength": 2.0,
    "negative_sample_rate": 3, "set_op_mix_ratio": 0.5, "local_connectivity": 2.0,
    "metric_kwds": {"p": 3}, "angular_rp_forest": True, "init": "random", "densmap": True,
    "dens_lambda": 1.0, "dens_frac": 0.2, "dens_var_shift": 0.2,
}


@pytest.fixture
def given(monkeypatch):
    """What umap.UMAP is called with."""
    import umap

    calls = []

    class Recorded(umap.UMAP):
        def __init__(self, **kwargs):
            calls.append(kwargs)
            super().__init__(**kwargs)

    monkeypatch.setattr(umap, "UMAP", Recorded)
    return calls


def test_every_option_reaches_umap_learn(obj, given):
    tc.run_umap(obj, dims=range(10), metric="minkowski", n_epochs=1, **OPTIONS)
    assert {name: given[0][name] for name in OPTIONS} == OPTIONS


def test_the_default_layout_is_umap_learns(obj):
    from umap import UMAP

    tc.run_umap(obj, dims=range(10))
    plain = UMAP(n_components=2, n_neighbors=30, min_dist=0.3, metric="cosine", random_state=42)
    np.testing.assert_array_equal(_layout(obj, "umap"),
                                  plain.fit_transform(_layout(obj, "pca")[:, :10]))


def test_the_start_is_given_in_the_objects_order(obj):
    start = _layout(obj, "pca")[:, :2]
    tc.run_umap(obj, dims=range(10), init=start, n_epochs=1, learning_rate=1e-9)
    ours = _layout(obj, "umap")
    for j in range(2):
        assert np.corrcoef(ours[:, j], start[:, j])[0, 1] > 0.999


def test_the_options_of_a_graph_reach_umap_learn(obj, monkeypatch):
    import umap.umap_

    calls, original = [], umap.umap_.simplicial_set_embedding

    def recorded(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(umap.umap_, "simplicial_set_embedding", recorded)
    tc.find_neighbors(obj, dims=range(10))
    tc.run_umap(obj, graph="RNA_snn", n_epochs=1)
    tc.run_umap(obj, graph="RNA_snn", n_epochs=1, spread=2, learning_rate=0.5,
                repulsion_strength=2, negative_sample_rate=3, init="random",
                metric="minkowski", metric_kwds={"p": 3})
    tc.run_umap(obj, graph="RNA_snn", n_epochs=1, a=1.5, b=0.9)
    default, changed, curve = calls
    names = ("initial_alpha", "gamma", "negative_sample_rate", "init", "metric_kwds")
    assert [default[n] for n in names] == [1.0, 1.0, 5, "spectral", {}]
    assert [changed[n] for n in names] == [0.5, 2, 3, "random", {"p": 3}]
    np.testing.assert_allclose([changed["a"], changed["b"]],
                               umap.umap_.find_ab_params(2, 0.3))
    assert [curve["a"], curve["b"]] == [1.5, 0.9]


def test_harmonys_options_reach_harmonypy(obj, monkeypatch):
    harmonypy = pytest.importorskip("harmonypy")
    calls, original = [], harmonypy.run_harmony

    def recorded(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(harmonypy, "run_harmony", recorded)
    tc.run_harmony(obj, "batch")
    tc.run_harmony(obj, "batch", tau=5, block_size=0.1, epsilon_harmony=1e-3, **SEURATS_HARMONY)
    default, changed = calls
    assert (default["tau"], default["block_size"]) == (0, 0.05)
    # The others stay harmonypy's own.
    assert not {"max_iter_kmeans", "epsilon_cluster", "epsilon_harmony"} & set(default)
    assert {name: changed[name] for name in (
        "tau", "block_size", "epsilon_harmony", "max_iter_kmeans", "epsilon_cluster")} == {
        "tau": 5, "block_size": 0.1, "epsilon_harmony": 1e-3, "max_iter_kmeans": 20,
        "epsilon_cluster": 1e-5}


def test_harmony_1_gets_a_warning(obj, monkeypatch, recwarn):
    pytest.importorskip("harmonypy")
    tc.run_harmony(obj, "batch")
    assert not [w for w in recwarn if "Harmony 1" in str(w.message)]
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.0.10")
    with pytest.warns(UserWarning, match="harmonypy 0.0.10 is Harmony 1") as caught:
        tc.run_harmony(obj, "batch")
    assert "test_layout_options" in caught[0].filename


# ------------------------------------------------------------ the saved model

@pytest.fixture
def query(obj):
    return obj.subset(cells=obj.cell_names()[::3])


@pytest.mark.parametrize("options", [
    {"dims": range(10), "spread": 2, "local_connectivity": 3, "set_op_mix_ratio": 0.5,
     "init": "pca"},
    {"features": GENES}])
def test_new_cells_are_placed_with_a_changed_model(obj, query, options):
    tc.run_umap(obj, **options)
    anchors = tc.find_transfer_anchors(obj, query, dims=10, reference_reduction="pca")
    tc.map_query(anchors)
    placed, own = _layout(query, "ref.umap"), _layout(obj, "umap")[::3]
    # The query is part of the reference, so that each cell lands near itself, and not where
    # another cell is: those are 4 times as far, or more.
    off = np.median(np.linalg.norm(placed - own, axis=1))
    assert off < np.median(np.linalg.norm(placed - own[::-1], axis=1)) / 3


def test_a_umap_from_genes_says_which_dims_to_give(obj, query):
    tc.run_umap(obj, features=GENES)
    with pytest.raises(ValueError, match="made from features, not from 'pca'.*Pass dims="):
        tc.project_umap(query, obj)
    tc.project_umap(query, obj, dims=range(10))
    assert _layout(query, "ref.umap").shape == (len(query), 2)


def test_no_cells_are_placed_in_a_densmap(obj, query):
    tc.run_umap(obj, dims=range(10), densmap=True, n_epochs=20)
    with pytest.raises(ValueError, match="umap-learn cannot place new cells in a densMAP"):
        tc.project_umap(query, obj)


# ------------------------------------------------------------- what is refused

@pytest.mark.parametrize("options, says", [
    ({"dims": range(5), "features": GENES}, "not dims and features together"),
    ({"features": GENES[:1]}, "as many or more features than n_components: 1 features"),
    ({"features": []}, "features is empty"),
    ({"dims": range(5), "a": 1.0}, "give both, or neither"),
    ({"dims": range(5), "init": "lvrandom"}, "It is uwot's own"),
    ({"dims": range(5), "init": "circle"}, "init must be one of 'spectral'"),
    ({"dims": range(5), "init": np.zeros((3, 2))}, r"720 × 2 array .* shape \(3, 2\)"),
    ({"dims": range(5), "init": np.full((720, 2), np.nan)}, "missing or infinite"),
    ({"dims": range(5), "dens_lambda": 1.0}, "dens_lambda only changes a densMAP"),
    ({"graph": "RNA_snn", "densmap": True}, "densmap cannot be used with graph"),
    ({"graph": "RNA_snn", "set_op_mix_ratio": 0.5}, "set_op_mix_ratio cannot be used"),
])
def test_run_umap_says_what_is_wrong(obj, options, says):
    assert "only one of the following" in R["refused"]["two_inputs"]
    assert "as many or more features" in R["refused"]["few_features"]
    with pytest.raises(ValueError, match=says):
        tc.run_umap(obj, **options)


def test_a_gene_the_layer_lacks_is_named(obj):
    for run in (tc.run_umap, tc.run_tsne):
        with pytest.raises(KeyError, match="1 of the 41 features are not in the 'data' layer"):
            run(obj, features=[*GENES, "none"])


def test_tsne_distances_in_every_form_are_the_same(obj):
    whole = squareform(pdist(_layout(obj, "pca")[:, :5]))
    names = obj.cell_names()
    shuffled = np.random.default_rng(0).permutation(len(names))
    frame = pd.DataFrame(whole, index=names, columns=names).iloc[shuffled, shuffled]
    layouts = []
    for given in (whole, squareform(whole), frame):
        tc.run_tsne(obj, distance_matrix=given)
        assert obj.reductions["tsne"].cells() == names
        layouts.append(_layout(obj, "tsne"))
    np.testing.assert_array_equal(layouts[0], layouts[1])
    np.testing.assert_array_equal(layouts[0], layouts[2])


def test_tsne_takes_distances_as_they_are(obj, monkeypatch):
    import sklearn.manifold

    calls = []

    class Recorded(sklearn.manifold.TSNE):
        def fit_transform(self, X, y=None):
            calls.append((self.metric, np.array(X)))
            return super().fit_transform(X)

    monkeypatch.setattr(sklearn.manifold, "TSNE", Recorded)
    distances = _distances(obj)
    tc.run_tsne(obj, distance_matrix=distances)
    assert calls[0][0] == "precomputed"
    np.testing.assert_array_equal(calls[0][1], distances)


def test_run_tsne_says_what_is_wrong(obj):
    distances = _distances(obj)
    crooked = distances.copy()
    crooked.iloc[0, 1] += 1
    for options, says in [
            ({"dims": range(5), "features": GENES}, "not dims and features together"),
            ({"features": GENES, "distance_matrix": distances}, "features and distance_matrix"),
            ({"distance_matrix": distances, "cells": SOME}, "cells goes with dims or features"),
            ({"distance_matrix": distances.to_numpy()}, "Name the rows and columns"),
            ({"distance_matrix": distances.iloc[:, ::-1]}, "the same cells in its rows"),
            ({"distance_matrix": distances.rename(index={SOME[0]: "x"}, columns={SOME[0]: "x"})},
             "'x' is not one"),
            ({"distance_matrix": crooked}, "symmetric, not negative"),
            ({"cells": ["none", *SOME]}, "1 of the cells are not among .*'none'"),
            ({"cells": []}, "cells is empty"), ({"dims": None}, "needs dims")]:
        with pytest.raises(ValueError, match=says):
            tc.run_tsne(obj, **options)


def test_a_reduction_of_some_cells_can_be_used_for_those(obj):
    pca = obj.reductions["pca"]
    row = {c: i for i, c in enumerate(pca.cells())}
    obj.reductions["part"] = DimReduc(pca.cell_embeddings[[row[c] for c in SOME]], SOME,
                                      key="part_", assay_used="RNA")
    with pytest.raises(ValueError, match="needs a reduction over every cell"):
        tc.run_tsne(obj, reduction="part")
    tc.run_tsne(obj, reduction="part", cells=SOME[:200])
    assert obj.reductions["tsne"].cells() == SOME[:200]
