"""Label transfer against Seurat 6.0.1, on the planted dataset in tests/data/transfer.

`tests/data/make_transfer_r_reference.R` ran `FindTransferAnchors` and
`TransferData` with their defaults on three queries cut from the same cells:
all three types in equal numbers, one type with a few cells of the other two,
and one type alone. Six more runs change one or two arguments each: the anchor
filter on (over every anchor feature, and over a strict subset picked by
`TopDimFeatures`); `reduction = "cca"` with dimensions that skip some, with and
without L2 normalisation, and with the filter on and weights on the normalised
vectors; and `scale = FALSE, l2.norm = FALSE`. R used exact methods where
Seurat's are approximate: exact neighbours throughout (`TransferData`'s
`FindWeights` included), and an exact SVD in `RunCCA`. The bundle has rare
genes whose scaled values pass 10 in both objects, so the clip at 10 is
exercised. Each run's arguments are in the
reference; truecell is called with only the ones that differ from its defaults,
so the defaults are tested too. The anchors are a choice of cell pairs and must
match exactly; the scores, the projection and the prediction scores are
floating point and compare to 1e-7 or better.

Regenerate with:

    python tests/data/make_transfer_bundle.py
    Rscript tests/data/make_transfer_r_reference.R
"""
from __future__ import annotations

import copy
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.spatial import cKDTree

import truecell as tc
import truecell.mapping as truecell_mapping
from truecell.io import read_10x

DATA = Path(__file__).parent / "data"
D = DATA / "transfer"
R = json.loads((DATA / "transfer_r_reference.json").read_text())


@pytest.fixture(scope="module")
def bundle():
    counts, genes, cells = read_10x(D)
    meta = pd.read_csv(D / "metadata.csv", index_col=0)
    variable = (D / "variable_features.txt").read_text().split()

    def make(names):
        idx = [cells.index(c) for c in names]
        obj = tc.create_truecell_object(
            counts=counts[:, idx], feature_names=genes, cell_names=list(names),
            meta_data=meta.loc[list(names)],
        )
        tc.normalize_data(obj)
        return obj

    reference = make(list(meta.index[meta["object"] == "reference"]))
    reference.get_assay().variable_features = variable
    return reference, make


RUNS = list(R["runs"])


def _kwargs(params):
    """The run's arguments that differ from truecell's defaults."""
    kwargs = {}
    if params["reduction"] != "pcaproject":
        kwargs["reduction"] = params["reduction"]
    if params["dims"] != list(range(30)):
        kwargs["dims"] = params["dims"]
    if params["k_filter"] is not None:
        kwargs["k_filter"] = params["k_filter"]
    if params["max_features"] != 200:
        kwargs["max_features"] = params["max_features"]
    if not params["scale"]:
        kwargs["scale"] = False
    if not params["l2_norm"]:
        kwargs["l2_norm"] = False
    return kwargs


def _run(bundle, name):
    reference, make = bundle
    run = R["runs"][name]
    query = make(run["cells"])
    anchors = tc.find_transfer_anchors(reference, query, **_kwargs(run["params"]))
    weight = {"l2_norm": True} if run["params"]["weight_l2"] else {}
    return run, query, anchors, tc.transfer_data(anchors, refdata="type", **weight)


def test_reference_covers_the_cases():
    """Guard the bundle itself: each run is there to exercise something."""
    assert RUNS == ["full", "skewed", "single", "full_filtered", "filter_subset",
                    "cca", "cca_raw", "cca_filtered", "unscaled"]
    unfiltered = len(R["runs"]["full"]["anchors"]["cell1"])
    assert len(R["runs"]["full_filtered"]["anchors"]["cell1"]) < unfiltered
    assert len(R["runs"]["filter_subset"]["anchors"]["cell1"]) < unfiltered
    # Each non-default argument changes Seurat's answer, so each run can fail.
    def pairs(name):
        a = R["runs"][name]["anchors"]
        return set(zip(a["cell1"], a["cell2"]))
    assert pairs("cca_raw") != pairs("cca")
    assert pairs("unscaled") != pairs("full")


def test_reference_was_recorded_on_seurat_6_0_1():
    assert R["versions"]["Seurat"] == "6.0.1"


@pytest.mark.parametrize("name", RUNS)
def test_anchors_and_scores_match_seurat(bundle, name):
    run, _query, anchors, _pred = _run(bundle, name)
    assert anchors.anchor_features == run["features"]
    r_pairs = list(zip(np.asarray(run["anchors"]["cell1"]) - 1,
                       np.asarray(run["anchors"]["cell2"]) - 1))
    ours = list(zip(anchors.anchors["cell1"], anchors.anchors["cell2"]))
    assert set(ours) == set(r_pairs)
    r_score = dict(zip(r_pairs, run["anchors"]["score"]))
    got = np.array([r_score[p] for p in ours])
    np.testing.assert_allclose(anchors.anchors["score"].to_numpy(), got, atol=1e-9)


@pytest.mark.parametrize("name", RUNS)
def test_predictions_match_seurat(bundle, name):
    run, _query, _anchors, pred = _run(bundle, name)
    assert list(pred["predicted.id"]) == run["predicted_id"]
    # Seurat's classes come in the order the labels first appear in the
    # reference (Tc, Mono, Bc here), not alphabetically.
    score_cols = [c for c in pred.columns if c.startswith("prediction.score.")]
    assert score_cols == run["score_columns"]
    for col in score_cols:
        np.testing.assert_allclose(pred[col].to_numpy(), run["scores"][col], atol=1e-7)


def test_projection_matches_seurat_up_to_sign(bundle):
    run, _query, anchors, _pred = _run(bundle, "full")
    r_proj = np.asarray(run["projection"]).T            # cells × 10
    ours = anchors.query_embedding[:, : r_proj.shape[1]]
    for j in range(r_proj.shape[1]):
        sign = np.sign(r_proj[:, j] @ ours[:, j])
        np.testing.assert_allclose(sign * ours[:, j], r_proj[:, j], atol=1e-8)


def test_the_clip_at_10_is_reached_on_both_sides(bundle):
    """Without it, a test that dropped or doubled the clip could still pass."""
    _run_full, query, anchors, _ = _run(bundle, "full")
    reference = bundle[0]
    feats = anchors.projection_features
    ref = reference.get_assay().layer_data("data", features=feats).toarray()
    qry = query.get_assay().layer_data("data", features=feats).toarray()
    mean, sd = anchors.feature_mean[:, None], anchors.feature_sd[:, None]
    assert ((ref - mean) / sd > 10).any()
    assert ((qry - mean) / sd > 10).any()


def test_a_cells_projection_does_not_depend_on_the_rest_of_the_query(bundle):
    """Seurat scales the query with the reference's statistics, cell by cell.

    The one-type query's cells must land exactly where the same cells land in
    the mixed query. Scaling the query by its own means and SDs, as truecell
    did before, moved them.
    """
    _run_full, full_query, full_anchors, _ = _run(bundle, "full")
    run_single, _q, single_anchors, _ = _run(bundle, "single")
    rows = [full_query.cell_names().index(c) for c in run_single["cells"]]
    np.testing.assert_allclose(single_anchors.query_embedding,
                               full_anchors.query_embedding[rows], atol=1e-12)


# ---- MapQuery ---------------------------------------------------------------

MAP_RUNS = list(R["map_query"])


@pytest.fixture(scope="module")
def mapping_reference(bundle):
    """The reference as the reference-mapping tutorial preps it.

    Its own PCA on the variable features, and a UMAP model on 30 PCs, trained
    with as many neighbours as the run asks.
    """
    made = {}

    def make(n_neighbors):
        if n_neighbors not in made:
            reference, _make = bundle
            reference = reference.subset(cells=reference.cell_names())
            variable = R["runs"]["full"]["features"]
            tc.scale_data(reference, features=variable)
            tc.run_pca(reference, n_pcs=30, features=variable)
            tc.run_umap(reference, reduction="pca", dims=range(30), seed=42,
                        n_neighbors=n_neighbors)
            made[n_neighbors] = reference
        return made[n_neighbors]

    return make


@pytest.fixture(scope="module", params=MAP_RUNS)
def mapped(request, bundle, mapping_reference):
    run = R["map_query"][request.param]
    reference = mapping_reference(run["params"]["umap_n_neighbors"])
    query = bundle[1](run["cells"])
    anchors = tc.find_transfer_anchors(reference, query, dims=run["params"]["dims"],
                                       reduction=run["params"]["reduction"])
    k_weight = run["params"]["k_weight"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)        # nothing to warn about
        warnings.filterwarnings("ignore", message="n_jobs value")   # umap-learn's
        predictions = tc.map_query(anchors, refdata="type", k_weight=k_weight)
    return run, reference, query, anchors, predictions


def test_map_query_runs_cover_the_cases():
    """One run on all 30 PCs, one on 13 that skip some and with another k.weight,
    one with a UMAP model trained on 15 neighbours, and one on cca anchors over
    dimensions that skip the first two."""
    assert MAP_RUNS == ["default", "dims_subset", "umap15", "cca"]
    subset = R["map_query"]["dims_subset"]["params"]
    assert subset["dims"] != list(range(len(subset["dims"])))
    assert subset["k_weight"] != 50
    assert [R["map_query"][r]["params"]["umap_n_neighbors"] for r in MAP_RUNS] == [30, 30, 15, 30]
    assert len(R["map_query"]["umap15"]["query_ref_nn"][0]) == 15
    cca = R["map_query"]["cca"]
    assert cca["params"]["reduction"] == "cca" and cca["params"]["dims"][0] == 2
    # Seurat stores the canonical vectors as "cca" whatever new.reduction.name says
    # (the R run passes "mine"), and only the anchors' dimensions of them.
    assert cca["reductions"] == ["cca", "ref.umap"]
    assert len(cca["ref_pca"]) == len(cca["params"]["dims"])


def test_map_query_stores_what_seurat_stores(mapped):
    run, _reference, query, _anchors, _pred = mapped
    assert sorted(query.reductions) == sorted(run["reductions"])


def test_map_query_finds_seurats_anchors_and_labels(mapped):
    run, _reference, _query, anchors, predictions = mapped
    assert len(anchors.anchors) == run["anchors"]
    assert list(predictions["predicted.id"]) == run["predicted_id"]


def test_ref_pca_matches_seurats_integrate_embeddings(mapped):
    """``ref.pca`` is Seurat's IntegrateEmbeddings output, up to each PC's sign;
    with cca anchors, ``cca`` is the query's canonical vectors, as in Seurat."""
    run, _reference, query, _anchors, _pred = mapped
    r_ref_pca = np.asarray(run["ref_pca"]).T           # cells × dims
    stored = "cca" if run["params"]["reduction"] == "cca" else "ref.pca"
    ours = query.reductions[stored].cell_embeddings
    assert ours.shape == r_ref_pca.shape
    for j in range(r_ref_pca.shape[1]):
        sign = np.sign(r_ref_pca[:, j] @ ours[:, j])
        np.testing.assert_allclose(sign * ours[:, j], r_ref_pca[:, j], atol=1e-7)


def test_the_correction_is_large_enough_to_be_tested(mapped):
    """Without IntegrateEmbeddings ``ref.pca`` would be the bare projection.

    The query carries a batch shift, so the correction moves cells by far more
    than the tolerance above, and a map_query that skipped it would fail.
    """
    run, reference, query, anchors, _pred = mapped
    if run["params"]["reduction"] == "cca":            # no correction, as in Seurat
        np.testing.assert_array_equal(query.reductions["cca"].cell_embeddings,
                                      anchors.query_embedding)
        return
    bare = truecell_mapping._project_with_reference_stats(
        query, reference, "pca", dims=anchors.dim_indices)
    moved = np.abs(query.reductions["ref.pca"].cell_embeddings - bare).max()
    assert moved > 1.0


def test_umap_neighbours_are_seurats_project_umap_neighbours(mapped):
    """The reference cells the UMAP model places each query cell from.

    Seurat's ProjectUMAP searches them in the reference's PCA over the anchors'
    dimensions, from ``ref.pca``, as many as the UMAP model was trained with
    (MapQuery's k.param); the 13-dimension run fails if they are searched over
    the 30 the model was trained on, or from the bare projection, and the
    15-neighbour run if 30 are taken.
    """
    run, _reference, query, _anchors, _pred = mapped
    ours = query.reductions["ref.umap"].misc["neighbors"]
    theirs = np.asarray(run["query_ref_nn"])
    assert ours.shape == theirs.shape
    assert all(set(a) == set(b) for a, b in zip(ours, theirs))


def test_the_neighbours_are_at_seurats_distances(mapped):
    """The distances the UMAP model is given, against Seurat's.

    truecell keeps cosine distances, 1 - cos, as Seurat's default search
    (annoy, cosine) returns them; the R run searched exactly (rann) on
    L2-normalised vectors, whose Euclidean distance is sqrt(2 (1 - cos)).
    """
    run, _reference, query, _anchors, _pred = mapped
    ours = np.sort(np.sqrt(2 * query.reductions["ref.umap"].misc["neighbor_distances"]),
                   axis=1)
    theirs = np.sort(np.asarray(run["query_ref_dist"]), axis=1)
    np.testing.assert_allclose(ours, theirs, atol=1e-7)


def test_ref_umap_is_placed_from_those_neighbours(mapped):
    """The coordinates are the UMAP model's placement from the neighbours above.

    Together with the test before, this ties ref.umap to Seurat's ProjectUMAP
    input; placing the query with the model's own neighbour search, over the
    dimensions it was trained on, fails it.
    """
    _run, reference, query, _anchors, _pred = mapped
    placed = query.reductions["ref.umap"]
    nbrs, dist = placed.misc["neighbors"], placed.misc["neighbor_distances"]
    k = nbrs.shape[1]
    graph = sp.csr_matrix((dist.ravel(), nbrs.ravel(), np.arange(0, nbrs.size + 1, k)),
                          shape=(len(query), len(reference)))
    placer = copy.copy(reference.reductions["umap"].misc["umap_model"])
    placer.metric = "precomputed"
    placer._disconnection_distance = np.inf       # uwot keeps every neighbour
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = placer.transform(graph)
    np.testing.assert_allclose(placed.cell_embeddings, expected, atol=1e-6)


def test_ref_umap_places_each_cell_where_seurats_does(mapped):
    """uwot and umap-learn lay out different UMAPs, so compare neighbourhoods.

    For each query cell, the commonest type among its 15 nearest reference
    cells in the reference UMAP; Seurat recorded the same for its ref.umap.

    Not on the cca run: its dimensions skip the two that separate the cell
    types, so every query cell's 30 neighbours span several types, and the cell
    lands between the reference's islands, wherever each tool's layout puts
    them. The two then agree on about half the cells (51 %; 56 % with R's
    sqrt(2 (1 - cos)) distances), though the neighbours are the same.
    """
    run, reference, query, _anchors, _pred = mapped
    if run["params"]["reduction"] == "cca":
        types = reference.meta_data["type"].to_numpy()
        spans = [len(set(types[r])) > 1 for r in query.reductions["ref.umap"].misc["neighbors"]]
        assert all(spans)
        return
    ref_umap = reference.reductions["umap"].cell_embeddings
    query_umap = query.reductions["ref.umap"].cell_embeddings
    near = cKDTree(ref_umap).query(query_umap, k=15)[1]
    types = reference.meta_data["type"].to_numpy()
    order = list(dict.fromkeys(types))
    around = [max(order, key=lambda t: (types[i] == t).sum()) for i in near]
    assert around == run["umap_neighbourhood"]
