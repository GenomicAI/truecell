"""Tests for reference mapping, part two (v0.3.0).

  * project_umap  (mapping.py)
  * map_query     (mapping.py)

Builds an annotated reference with a fitted PCA + UMAP and an unlabelled query
(same two cell types, the query carrying a batch-effect gene block the reference
never sees), then checks that projecting the query lands each cell in the right
neighbourhood of the *reference's* UMAP and that ``map_query`` both annotates and
places the query in one call. Network-free.
"""
import copy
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
from truecell.reduction import run_pca  # noqa: E402
from truecell.umap import run_umap  # noqa: E402
from truecell.dimreduc import DimReduc  # noqa: E402
from truecell.transfer import find_transfer_anchors  # noqa: E402
from truecell.mapping import map_query, project_umap  # noqa: E402


def _labelled_object(batch, seed=0, n_per=40, G=200, scale=True):
    """Two cell types (A/B); batch '2' carries a batch-effect gene block."""
    rng = np.random.default_rng(seed)
    mat = np.zeros((G, 2 * n_per))
    celltype, cells = [], []
    c = 0
    for t in ("A", "B"):
        for _ in range(n_per):
            base = rng.gamma(0.3, size=G) + 0.05
            if t == "A":
                base[0:50] += 5.0
            else:
                base[50:100] += 5.0
            if batch == "2":
                base[100:150] += 4.0          # batch-specific gene block
            mat[:, c] = rng.poisson(base * 3000.0 / base.sum())
            celltype.append(t)
            cells.append(f"b{batch}_c{c}")
            c += 1

    meta = pd.DataFrame({"celltype": celltype, "batch": batch}, index=cells)
    obj = create_truecell_object(
        counts=sp.csc_matrix(mat), assay="RNA",
        feature_names=[f"g{i}" for i in range(G)], cell_names=cells,
        meta_data=meta,
    )
    normalize_data(obj)
    find_variable_features(obj, selection_method="vst", nfeatures=150)
    if scale:
        scale_data(obj)
    return obj, np.array(celltype)


def _ref_query(seed=0):
    """Reference (with a fitted PCA + UMAP) and an unlabelled query.

    The reference's PCA runs on its variable features with scale_data's
    defaults, as in Seurat's MapQuery workflow. That is also the PCA
    find_transfer_anchors computes for the default anchor features, so
    map_query has nothing to warn about.
    """
    reference, ct_ref = _labelled_object("1", seed=seed)
    query, ct_query = _labelled_object("2", seed=seed + 1)
    run_pca(reference, n_pcs=20)
    run_umap(reference, dims=range(20), min_dist=0.3, seed=42)          # 30 neighbours, cosine
    return reference, query, ct_ref, ct_query


def _umap_centroid_accuracy(query_coords, ref_coords, ct_ref, ct_query):
    """Classify each query cell by the nearest reference-type UMAP centroid."""
    classes = sorted(set(ct_ref))
    centroids = {c: ref_coords[ct_ref == c].mean(axis=0) for c in classes}
    preds = []
    for row in query_coords:
        d = {c: np.linalg.norm(row - centroids[c]) for c in classes}
        preds.append(min(d, key=d.get))
    return float(np.mean(np.asarray(preds) == np.asarray(ct_query)))


# ----------------------------------------------------------------------
# project_umap
# ----------------------------------------------------------------------


def test_project_umap_stores_reference_embedding():
    reference, query, _, _ = _ref_query()

    dr = project_umap(query, reference)

    assert isinstance(dr, DimReduc)
    assert "ref.umap" in query.reductions
    assert dr.cell_embeddings.shape == (len(query), 2)
    assert dr.cells() == query.cell_names()
    # The intermediate reference-PCA projection is kept for introspection.
    assert dr.misc["query_pca"].shape[0] == len(query)


def test_project_umap_places_query_near_matching_reference_type():
    reference, query, ct_ref, ct_query = _ref_query()
    dr = project_umap(query, reference)

    ref_umap = reference.reductions["umap"].cell_embeddings
    acc = _umap_centroid_accuracy(dr.cell_embeddings, ref_umap, ct_ref, ct_query)
    # Despite the query's batch block, projection lands cells with the right type.
    assert acc > 0.85


def test_project_umap_missing_pca_raises():
    reference, query, _, _ = _ref_query()
    del reference.reductions["pca"]
    with pytest.raises(KeyError):
        project_umap(query, reference)


def test_project_umap_requires_fitted_model():
    reference, query, _, _ = _ref_query()
    # A UMAP reduction with no stored model (e.g. embedded from a graph).
    reference.reductions["umap"] = DimReduc(
        cell_embeddings=reference.reductions["umap"].cell_embeddings,
        cell_names=reference.cell_names(),
        key="UMAP_",
        misc={"umap_graph": "wsnn"},
    )
    with pytest.raises(ValueError):
        project_umap(query, reference)


# ----------------------------------------------------------------------
# map_query
# ----------------------------------------------------------------------


def test_map_query_annotates_and_projects():
    reference, query, _, ct_query = _ref_query()
    anchors = find_transfer_anchors(reference, query, reduction="pcaproject", dims=20)

    pred = map_query(anchors, refdata="celltype")

    # Labels transferred and written onto the query metadata.
    assert "predicted.id" in query.meta_data.columns
    assert "prediction.score.max" in query.meta_data.columns
    assert np.mean(query.meta_data["predicted.id"].to_numpy() == ct_query) > 0.85
    # Predictions are also returned.
    assert list(pred.index) == query.cell_names()
    # And the query is placed in the reference UMAP.
    assert "ref.umap" in query.reductions
    assert query.reductions["ref.umap"].cell_embeddings.shape == (len(query), 2)


def test_map_query_without_refdata_only_projects():
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query, dims=20)

    pred = map_query(anchors, refdata=None)

    assert pred is None
    assert "predicted.id" not in query.meta_data.columns
    assert "ref.umap" in query.reductions


def test_map_query_imputes_without_writing_metadata():
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query, dims=20)

    feats = ["g10", "g60"]
    ref_expr = reference.get_assay().layer_data("data", features=feats)
    ref_expr = ref_expr.toarray() if sp.issparse(ref_expr) else np.asarray(ref_expr)

    imputed = map_query(anchors, refdata=ref_expr, refdata_features=feats)

    # Imputation output is returned as a matrix, not written to metadata.
    assert list(imputed.index) == feats
    assert list(imputed.columns) == query.cell_names()
    assert "predicted.id" not in query.meta_data.columns
    # The UMAP projection still happens.
    assert "ref.umap" in query.reductions


def test_map_query_refuses_a_matrix_of_another_width():
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query, dims=20)
    before = list(query.reductions)
    with pytest.raises(ValueError, match=f"but the reference has {len(reference)} cells"):
        map_query(anchors, refdata=np.ones((2, len(reference) + 3)))
    assert list(query.reductions) == before


# ----------------------------------------------------------------------
# #173: the reference's statistics, missing genes, IntegrateEmbeddings,
# and ProjectUMAP's neighbour search
# ----------------------------------------------------------------------


def _by_hand(query, reference, features, dims=None):
    """The query's data scaled with the reference's mean and SD, through the loadings."""
    pca = reference.reductions["pca"]
    rows = [pca.features().index(f) for f in features]
    ref = reference.get_assay().layer_data("data", features=features).toarray()
    qry = query.get_assay().layer_data("data", features=features).toarray()
    mean = ref.mean(axis=1, keepdims=True)
    sd = ref.std(axis=1, ddof=1, keepdims=True)
    sd[sd == 0] = 1.0
    scaled = np.minimum((qry - mean) / sd, 10.0)
    loadings = np.asarray(pca.feature_loadings)[rows]
    return scaled.T @ (loadings if dims is None else loadings[:, dims])


def _exact_neighbours(query_emb, ref_emb, k=30, metric="cosine"):
    """Each query cell's k nearest reference cells, ProjectUMAP's defaults."""
    from sklearn.neighbors import NearestNeighbors

    search = NearestNeighbors(n_neighbors=k, metric=metric, algorithm="brute")
    return search.fit(ref_emb).kneighbors(query_emb)[1]


def _same_sets(a, b):
    return all(set(x) == set(y) for x, y in zip(a, b))


def _own_type(reference, query, ct_ref, ct_query, name="ref.umap"):
    """Share of query cells whose 15 nearest reference cells in UMAP are mostly their type."""
    from scipy.spatial import cKDTree

    near = cKDTree(reference.reductions["umap"].cell_embeddings).query(
        query.reductions[name].cell_embeddings, k=15)[1]
    return float(np.mean([
        (ct_ref[i] == t).sum() > len(i) / 2 for i, t in zip(near, ct_query)
    ]))


def test_project_umap_scales_the_query_with_the_references_statistics():
    """Seurat's ProjectCellEmbeddings: the query needs no scale.data of its own."""
    reference, _query, _, _ = _ref_query()
    query, _ = _labelled_object("2", seed=1, scale=False)
    assert "scale.data" not in query.get_assay().layers

    dr = project_umap(query, reference)

    expected = _by_hand(query, reference, reference.reductions["pca"].features())
    np.testing.assert_allclose(dr.misc["query_pca"], expected, atol=1e-10)


def test_a_cells_place_in_the_pca_does_not_depend_on_the_rest_of_the_query():
    """Half the query, scaled on its own, lands where it lands in the whole query.

    Projecting each object's own scale.data, as truecell did, fails this: the
    half's scale.data differs from the whole query's.
    """
    reference, query, _, _ = _ref_query()
    full = project_umap(query, reference).misc["query_pca"]
    half = query.subset(cells=query.cell_names()[:30])
    scale_data(half)
    in_both = set(query.get_assay().features(layer="scale.data"))
    genes = [g for g in half.get_assay().features(layer="scale.data") if g in in_both][:10]

    def scaled(obj):
        m = obj.get_assay().layer_data("scale.data", features=genes)
        return m.toarray() if sp.issparse(m) else np.asarray(m)

    assert not np.allclose(scaled(half), scaled(query)[:, :30])

    part = project_umap(half, reference).misc["query_pca"]
    np.testing.assert_allclose(part, full[:30], atol=1e-12)


def test_reference_pca_genes_missing_from_the_query_warn_and_are_left_out():
    reference, query, _, _ = _ref_query()
    pca_genes = reference.reductions["pca"].features()
    dropped = pca_genes[:25]
    query = query.subset(features=[f for f in query.get_assay().features()
                                   if f not in set(dropped)])

    with pytest.warns(UserWarning, match=r"25 of the \d+ genes of the reference's 'pca'") as rec:
        dr = project_umap(query, reference)
    assert {r.filename for r in rec if "genes of the" in str(r.message)} == {__file__}

    kept = [f for f in pca_genes if f not in set(dropped)]
    np.testing.assert_allclose(dr.misc["query_pca"], _by_hand(query, reference, kept),
                               atol=1e-10)


def test_map_query_warnings_point_at_the_caller():
    reference, query, _, _ = _ref_query()
    query = query.subset(features=[f for f in query.get_assay().features()
                                   if f not in set(reference.reductions["pca"].features()[:5])])
    anchors = find_transfer_anchors(reference, query, dims=20)
    with pytest.warns(UserWarning) as rec:
        map_query(anchors, reduction_model=None)
    ours = [r for r in rec if "reference's 'pca'" in str(r.message)]
    assert ours and {r.filename for r in ours} == {__file__}


def test_layer_is_deprecated():
    reference, query, _, _ = _ref_query()
    with pytest.warns(FutureWarning, match="layer"):
        project_umap(query, reference, layer="scale.data")
    anchors = find_transfer_anchors(reference, query, dims=20)
    with pytest.warns(FutureWarning, match="layer"):
        map_query(anchors, layer="scale.data")


def test_map_query_stores_ref_pca_and_places_it_from_its_neighbours():
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query, dims=20)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)   # the spaces agree
        warnings.filterwarnings("ignore", message="n_jobs value")
        map_query(anchors)

    ref_pca = query.reductions["ref.pca"]
    assert ref_pca.cell_embeddings.shape == (len(query), 20)
    assert ref_pca.misc["ref.dims"] == list(range(20))
    placed = query.reductions["ref.umap"].misc
    np.testing.assert_array_equal(placed["query_pca"], ref_pca.cell_embeddings)
    expected = _exact_neighbours(ref_pca.cell_embeddings,
                                 reference.reductions["pca"].cell_embeddings)
    assert _same_sets(placed["neighbors"], expected)


def test_map_query_moves_the_query_towards_its_reference_type():
    """IntegrateEmbeddings removes the query's batch shift in the reference PCA."""
    reference, query, ct_ref, ct_query = _ref_query()
    anchors = find_transfer_anchors(reference, query, dims=20)
    map_query(anchors, reduction_model=None)

    ref_emb = reference.reductions["pca"].cell_embeddings
    bare = project_umap(query, reference).misc["query_pca"]
    fixed = query.reductions["ref.pca"].cell_embeddings

    def gap(emb):
        centre = {t: ref_emb[ct_ref == t].mean(axis=0) for t in ("A", "B")}
        return np.mean([np.linalg.norm(row - centre[t]) for row, t in zip(emb, ct_query)])

    assert gap(fixed) < 0.75 * gap(bare)


def test_anchor_dims_that_skip_some_are_placed_over_those_dims():
    """ProjectUMAP searches neighbours over the anchors' dims, whatever the model saw.

    Handing a 19-column ref.pca to a model trained on 20 PCs compared column j
    with PC j. (PC 1 separates the two types here, so it stays.)
    """
    reference, query, ct_ref, ct_query = _ref_query()
    dims = [0] + list(range(2, 20))
    anchors = find_transfer_anchors(reference, query, dims=dims)

    map_query(anchors)

    corrected = query.reductions["ref.pca"].cell_embeddings
    assert corrected.shape[1] == 19
    expected = _exact_neighbours(corrected,
                                 reference.reductions["pca"].cell_embeddings[:, dims])
    assert _same_sets(query.reductions["ref.umap"].misc["neighbors"], expected)
    assert _own_type(reference, query, ct_ref, ct_query) > 0.9


def test_map_query_with_cca_anchors_places_the_canonical_vectors():
    """Seurat's MapQuery on cca anchors: no correction, neighbours in the CCA space."""
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query, reduction="cca", dims=20)

    map_query(anchors)

    assert "ref.pca" not in query.reductions
    np.testing.assert_array_equal(query.reductions["cca"].cell_embeddings,
                                  anchors.query_embedding)
    expected = _exact_neighbours(anchors.query_embedding,
                                 anchors.reference_embedding)
    assert _same_sets(query.reductions["ref.umap"].misc["neighbors"], expected)
    assert query.reductions["cca"].misc["reference_reduction"] == "cca"
    assert query.reductions["ref.umap"].misc["reference_reduction"] == "cca"


def test_cca_anchors_store_cca_whatever_new_reduction_name_says():
    """Seurat's MapQuery sets new.reduction.name to "cca" for cca anchors."""
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query, reduction="cca", dims=20)
    with pytest.warns(UserWarning, match="not used with cca anchors") as rec:
        map_query(anchors, new_reduction_name="mine", reduction_model=None)
    assert {r.filename for r in rec if "cca anchors" in str(r.message)} == {__file__}
    assert "cca" in query.reductions and "mine" not in query.reductions
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        map_query(anchors, new_reduction_name="cca", reduction_model=None)


def test_map_query_weighs_the_anchors_once(monkeypatch):
    """TransferData's weights are the ones IntegrateEmbeddings uses: computed once,
    so a warning about them comes once."""
    from truecell import mapping

    calls = []
    real = mapping._transfer_weights

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(mapping, "_transfer_weights", counted)
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query, dims=20)
    map_query(anchors, refdata="celltype")
    assert len(calls) == 1
    map_query(anchors, reduction_model=None)
    assert len(calls) == 2
    cca = find_transfer_anchors(reference, query, reduction="cca", dims=20)
    map_query(cca, reduction_model=None)
    assert len(calls) == 2


def test_more_anchor_dims_than_the_reference_pca_is_an_error():
    """Seurat's FindTransferAnchors stops on this when given the reference's PCA."""
    reference, query, _, _ = _ref_query()       # the reference PCA has 20
    anchors = find_transfer_anchors(reference, query, dims=30)
    with pytest.raises(ValueError, match="use dimension 30"):
        map_query(anchors, reduction_model=None)


def test_unscaled_anchors_are_corrected_in_a_centred_projection():
    """``scale=False`` anchors: the query is centred with the reference's means only.

    Seurat's IntegrateEmbeddings reuses the anchor set's projection, made here
    without dividing by the SD. This checks the code against that formula, not
    against Seurat: Seurat's anchors would come from the reference's own
    (scaled) PCA, so map_query warns that ref.pca is not Seurat's.
    """
    from truecell.transfer import _anchor_weight_matrix

    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query, dims=20, scale=False)
    with pytest.warns(UserWarning, match="scale=False"):
        map_query(anchors, reduction_model=None)

    pca = reference.reductions["pca"]
    feats = pca.features()
    ref = reference.get_assay().layer_data("data", features=feats).toarray()
    qry = query.get_assay().layer_data("data", features=feats).toarray()
    bare = np.minimum(qry - ref.mean(axis=1, keepdims=True), 10.0).T @ pca.feature_loadings
    a = anchors.anchors
    w = _anchor_weight_matrix(anchors.query_embedding, a["cell2"].to_numpy(),
                              a["score"].to_numpy(), 50, 1.0)
    offsets = bare[a["cell2"]] - pca.cell_embeddings[a["cell1"]]
    np.testing.assert_allclose(query.reductions["ref.pca"].cell_embeddings,
                               bare - w @ offsets, atol=1e-10)


def test_a_reference_pca_on_other_genes_is_reported():
    reference, query, _, _ = _ref_query()
    run_pca(reference, n_pcs=20, features=reference.get_assay().variable_features[:80])
    anchors = find_transfer_anchors(reference, query, dims=20)
    with pytest.warns(UserWarning, match="not the reference's 'pca'"):
        map_query(anchors, reduction_model=None)


def test_projected_loadings_are_not_counted_as_missing_genes():
    """The PCA was run on the anchor features; ``project_dim`` then gives it loadings
    for every gene, and those are not genes it used (``features()`` lists them)."""
    reference, query, _, _ = _ref_query()
    pca = reference.reductions["pca"]
    genes = pca.features() + ["EXTRA1", "EXTRA2"]
    pca.set_loadings(np.ones((len(genes), pca.cell_embeddings.shape[1])), projected=True,
                     feature_names=genes)
    assert pca.features() == genes
    anchors = find_transfer_anchors(reference, query, dims=20, scale=False)
    with pytest.warns(UserWarning, match="scale=False") as caught:
        map_query(anchors, reduction_model=None)
    assert not [w for w in caught if "not among" in str(w.message)]


def test_the_reduction_is_read_by_cell_name():
    """A PCA stored in another cell order gives the same ref.pca."""
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query, dims=20)
    map_query(anchors, reduction_model=None)
    before = query.reductions["ref.pca"].cell_embeddings.copy()

    pca = reference.reductions["pca"]
    order = np.random.default_rng(3).permutation(len(reference))
    cells = reference.cell_names()
    reference.reductions["pca"] = DimReduc(
        cell_embeddings=pca.cell_embeddings[order],
        cell_names=[cells[i] for i in order],
        feature_loadings=pca.feature_loadings, feature_names=list(pca.features()),
        key="PC_", stdev=pca.stdev,
    )
    map_query(anchors, reduction_model=None)
    np.testing.assert_allclose(query.reductions["ref.pca"].cell_embeddings, before,
                               atol=1e-12)


def test_the_umap_models_own_dims_are_found():
    """A UMAP trained on PCs 2 to 11: project_umap searches those by default."""
    reference, query, _, _ = _ref_query()
    run_umap(reference, dims=range(1, 11), seed=42)
    dr = project_umap(query, reference)
    assert dr.misc["reference_dims"] == list(range(1, 11))
    expected = _by_hand(query, reference, reference.reductions["pca"].features(),
                        dims=list(range(1, 11)))
    np.testing.assert_allclose(dr.misc["query_pca"], expected, atol=1e-10)


def test_dims_that_skip_some_are_projected_and_searched_over_those():
    reference, query, _, _ = _ref_query()
    dims = [0, 2, 5, 7, 11]
    dr = project_umap(query, reference, dims=dims)
    pca = reference.reductions["pca"]
    expected = _by_hand(query, reference, pca.features(), dims=dims)
    np.testing.assert_allclose(dr.misc["query_pca"], expected, atol=1e-10)
    assert _same_sets(dr.misc["neighbors"],
                      _exact_neighbours(expected, pca.cell_embeddings[:, dims]))


def test_the_search_is_seurats_whatever_the_model_was_trained_with():
    """ProjectUMAP searches k.param = 30 by annoy.metric = "cosine" by default.

    A model trained with the Euclidean metric is still searched by cosine, as
    in Seurat; annoy_metric= and k_param= change the search.
    """
    reference, query, _, _ = _ref_query()
    run_umap(reference, dims=range(20), metric="euclidean", seed=42)
    pca = reference.reductions["pca"]
    projected = _by_hand(query, reference, pca.features())[:, :20]
    ref20 = pca.cell_embeddings[:, :20]

    dr = project_umap(query, reference)
    assert _same_sets(dr.misc["neighbors"], _exact_neighbours(projected, ref20))
    cosine_vs_euclidean = _same_sets(_exact_neighbours(projected, ref20),
                                     _exact_neighbours(projected, ref20, metric="euclidean"))
    assert not cosine_vs_euclidean      # the two searches differ here

    dr = project_umap(query, reference, annoy_metric="euclidean")
    assert _same_sets(dr.misc["neighbors"],
                      _exact_neighbours(projected, ref20, metric="euclidean"))


def test_k_param_other_than_the_models_warns_as_seurat_does():
    reference, query, _, _ = _ref_query()
    run_umap(reference, dims=range(20), n_neighbors=15, seed=42)

    with pytest.warns(UserWarning, match="trained with 15 neighbours") as rec:
        dr = project_umap(query, reference)
    assert {r.filename for r in rec if "neighbours" in str(r.message)} == {__file__}
    assert dr.misc["neighbors"].shape == (len(query), 30)

    # The model places from all 30, as uwot does with model$n_neighbors <- 30:
    # umap-learn keeps only its own _n_neighbors smallest of each row.
    nbrs, dist = dr.misc["neighbors"], dr.misc["neighbor_distances"]
    graph = sp.csr_matrix((dist.ravel(), nbrs.ravel(), np.arange(0, nbrs.size + 1, 30)),
                          shape=(len(query), len(reference)))
    placer = copy.copy(reference.reductions["umap"].misc["umap_model"])
    placer.metric = "precomputed"
    placer.n_neighbors = placer._n_neighbors = 30
    placer._disconnection_distance = np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = placer.transform(graph)
    np.testing.assert_allclose(dr.cell_embeddings, expected, atol=1e-6)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", message="n_jobs value")
        dr = project_umap(query, reference, k_param=15)
    assert dr.misc["neighbors"].shape == (len(query), 15)


def test_bad_search_arguments_are_refused():
    reference, query, _, _ = _ref_query()
    with pytest.raises(ValueError, match="annoy_metric"):
        project_umap(query, reference, annoy_metric="correlation")
    with pytest.raises(ValueError, match="more than the 80 reference cells"):
        project_umap(query, reference, k_param=81)
    anchors = find_transfer_anchors(reference, query, dims=20)
    with pytest.raises(TypeError, match="projectumap_args takes"):
        map_query(anchors, projectumap_args={"k.param": 15})
    with pytest.raises(TypeError, match="cannot set k_param"):
        map_query(anchors, projectumap_args={"k_param": 15})
    for model in ("umap", None):      # checked whether or not there is a UMAP
        with pytest.raises(ValueError, match="annoy_metric"):
            map_query(anchors, reduction_model=model,
                      projectumap_args={"annoy_metric": "nope"})
    assert "predicted.id" not in query.meta_data


def test_map_query_places_from_as_many_neighbours_as_the_model_was_trained_with():
    """MapQuery passes ProjectUMAP k.param = the model's n_neighbors: no warning."""
    reference, query, _, _ = _ref_query()
    run_umap(reference, dims=range(20), n_neighbors=15, seed=42)
    anchors = find_transfer_anchors(reference, query, dims=20)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", message="n_jobs value")
        map_query(anchors)
    expected = _exact_neighbours(query.reductions["ref.pca"].cell_embeddings,
                                 reference.reductions["pca"].cell_embeddings, 15)
    assert _same_sets(query.reductions["ref.umap"].misc["neighbors"], expected)


def test_map_query_passes_annoy_metric_on():
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query, dims=20)
    map_query(anchors, projectumap_args={"annoy_metric": "euclidean"})
    expected = _exact_neighbours(query.reductions["ref.pca"].cell_embeddings,
                                 reference.reductions["pca"].cell_embeddings,
                                 metric="euclidean")
    assert _same_sets(query.reductions["ref.umap"].misc["neighbors"], expected)


def test_neighbours_are_positions_in_the_reference_whatever_the_umaps_order():
    """A UMAP stored, and trained, in another cell order than the reference's."""
    import umap

    reference, query, _, _ = _ref_query()
    pca = reference.reductions["pca"]
    cells = reference.cell_names()
    order = np.random.default_rng(5).permutation(len(reference))
    model = umap.UMAP(n_neighbors=30, metric="cosine", random_state=42, n_jobs=1)
    model.fit(pca.cell_embeddings[order, :20])
    reference.reductions["umap"] = DimReduc(
        cell_embeddings=model.embedding_, cell_names=[cells[i] for i in order],
        key="UMAP_", misc={"umap_model": model},
    )

    dr = project_umap(query, reference)

    in_cell_order = pca.cell_embeddings[:, :20]      # rows in reference.cell_names()
    projected = _by_hand(query, reference, pca.features())[:, :20]
    assert _same_sets(dr.misc["neighbors"], _exact_neighbours(projected, in_cell_order))


def test_new_reduction_name_is_where_the_correction_goes():
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query, dims=20)
    map_query(anchors, new_reduction_name="corrected")
    assert "corrected" in query.reductions and "ref.pca" not in query.reductions
    assert query.reductions["ref.umap"].misc["query_reduction"] == "corrected"


def _fails_and_leaves_the_query(query, call, error, match):
    """The call fails, and the query's metadata and reductions are as they were,
    including a ref.pca, a ref.umap and a predicted.id from an earlier call."""
    for name in ("ref.pca", "ref.umap"):
        query.reductions[name] = DimReduc(
            cell_embeddings=np.full((len(query), 3), 7.0),
            cell_names=query.cell_names(), key=name.replace(".", "") + "_")
    query.meta_data["predicted.id"] = "earlier"
    meta = query.meta_data.copy()
    embeddings = {k: np.array(v.cell_embeddings) for k, v in query.reductions.items()}
    with pytest.raises(error, match=match):
        call()
    pd.testing.assert_frame_equal(query.meta_data, meta)
    assert set(query.reductions) == set(embeddings)
    for name, emb in embeddings.items():
        np.testing.assert_array_equal(query.reductions[name].cell_embeddings, emb)


def test_a_failing_map_query_leaves_the_query_as_it_was():
    """Nothing is written until every step has run, whichever step fails."""
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query, dims=30)    # the PCA has 20
    _fails_and_leaves_the_query(
        query, lambda: map_query(anchors, refdata="celltype"),
        ValueError, "use dimension 30")

    # The reference subset after run_umap: the UMAP no longer matches its model.
    reference, query, _, _ = _ref_query()
    sub = reference.subset(cells=reference.cell_names()[:70])
    anchors = find_transfer_anchors(sub, query, dims=20)
    _fails_and_leaves_the_query(
        query, lambda: map_query(anchors, refdata="celltype"),
        ValueError, "trained on 80 cells, but the reduction holds 70")
    with pytest.raises(ValueError, match="subset after run_umap"):
        project_umap(query, sub)

    # A reference reduction without loadings: the correction fails.
    reference, query, _, _ = _ref_query()
    pca = reference.reductions["pca"]
    reference.reductions["harmony"] = DimReduc(
        cell_embeddings=np.asarray(pca.cell_embeddings), cell_names=reference.cell_names(),
        key="h_")
    anchors = find_transfer_anchors(reference, query, dims=20)
    _fails_and_leaves_the_query(
        query, lambda: map_query(anchors, refdata="celltype",
                                 reference_reduction="harmony"),
        ValueError, "no feature loadings")

    # NaN in the reference PCA: the neighbour search fails, after the correction.
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query, dims=20)
    emb = np.array(reference.reductions["pca"].cell_embeddings)
    emb[0, 0] = np.nan
    reference.reductions["pca"].cell_embeddings = emb
    _fails_and_leaves_the_query(
        query, lambda: map_query(anchors, refdata="celltype"), ValueError, "NaN")


def test_query_reduction_holds_the_references_components_or_the_dims_ones():
    """Seurat's ProjectUMAP(query.reduction = "ref.pca") on anchors over fewer dims."""
    reference, query, _, _ = _ref_query()            # the reference PCA has 20
    anchors = find_transfer_anchors(reference, query, dims=10)
    map_query(anchors, reduction_model=None, k_weight=20)
    assert query.reductions["ref.pca"].cell_embeddings.shape == (len(query), 10)
    dr = project_umap(query, reference, query_reduction="ref.pca", dims=range(10),
                      k_param=30)
    ref_pca = query.reductions["ref.pca"].cell_embeddings
    np.testing.assert_array_equal(dr.misc["query_pca"], ref_pca)
    assert _same_sets(dr.misc["neighbors"], _exact_neighbours(
        ref_pca, reference.reductions["pca"].cell_embeddings[:, :10]))

    query.reductions["short"] = DimReduc(
        cell_embeddings=np.zeros((len(query), 5)), cell_names=query.cell_names(),
        key="S_")
    with pytest.raises(ValueError, match="must hold the components"):
        project_umap(query, reference, query_reduction="short")


def test_a_ref_pca_gives_its_dimensions_to_project_umap():
    """map_query's ref.pca records the reference dimensions it holds (ref.dims,
    as Seurat's does): they are project_umap's default, and others are an error."""
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query, dims=list(range(5, 15)))
    map_query(anchors, reduction_model=None, k_weight=20)
    assert query.reductions["ref.pca"].misc["ref.dims"] == list(range(5, 15))
    by_default = project_umap(query, reference, query_reduction="ref.pca",
                              reduction_name="a")
    named = project_umap(query, reference, query_reduction="ref.pca",
                         dims=range(5, 15), reduction_name="b")
    assert by_default.misc["reference_dims"] == list(range(5, 15))
    np.testing.assert_array_equal(by_default.misc["neighbors"], named.misc["neighbors"])
    np.testing.assert_array_equal(by_default.cell_embeddings, named.cell_embeddings)
    assert _same_sets(by_default.misc["neighbors"], _exact_neighbours(
        query.reductions["ref.pca"].cell_embeddings,
        reference.reductions["pca"].cell_embeddings[:, 5:15]))
    with pytest.raises(ValueError, match="holds the reference's dimensions"):
        project_umap(query, reference, query_reduction="ref.pca", dims=range(10))
    assert set(query.reductions) == {"ref.pca", "a", "b"}


def test_a_ref_pca_over_every_dimension_in_another_order_is_read_in_its_own():
    """Anchors over all the reference's dimensions, listed out of order: ref.pca
    holds them in that order, so project_umap must not reorder it again."""
    reference, query, _, _ = _ref_query()
    width = reference.reductions["pca"].cell_embeddings.shape[1]
    order = [1, 0] + list(range(2, width))
    anchors = find_transfer_anchors(reference, query, dims=order)
    map_query(anchors, reduction_model=None, k_weight=20)
    assert query.reductions["ref.pca"].misc["ref.dims"] == order
    placed = project_umap(query, reference, query_reduction="ref.pca")
    assert placed.misc["reference_dims"] == order
    assert _same_sets(placed.misc["neighbors"], _exact_neighbours(
        query.reductions["ref.pca"].cell_embeddings,
        reference.reductions["pca"].cell_embeddings[:, order]))


def test_cca_vectors_are_not_placed_in_the_reference_pca():
    """cca's columns are canonical vectors, not dimensions of the reference's
    PCA: Seurat records no ref.dims on them, and project_umap refuses them."""
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query, dims=list(range(2, 12)),
                                    reduction="cca")
    map_query(anchors, reduction_model=None, k_weight=20)
    misc = query.reductions["cca"].misc
    assert "ref.dims" not in misc and misc["reference_reduction"] == "cca"
    with pytest.raises(ValueError, match="lies in the reference's 'cca' space"):
        project_umap(query, reference, query_reduction="cca", dims=range(2, 12))
    assert set(query.reductions) == {"cca"}


def test_an_sctransform_reference_is_refused():
    """Seurat's FindTransferAnchors stops on it without normalization.method = "SCT"."""
    from truecell.sctransform import sctransform

    reference, query, _, _ = _ref_query()
    sctransform(reference, verbose=False)
    assert reference.active_assay == "SCT"
    with pytest.raises(ValueError, match="SCTransform assay"):
        find_transfer_anchors(reference, query, dims=20)
    with pytest.raises(ValueError, match="SCTransform assay"):
        project_umap(query, reference)
    # A reduction the query already holds is placed, as ProjectUMAP places one.
    query.reductions["mine"] = DimReduc(
        cell_embeddings=np.asarray(reference.reductions["pca"].cell_embeddings)[:len(query)],
        cell_names=query.cell_names(), key="M_")
    dr = project_umap(query, reference, query_reduction="mine")
    assert dr.cell_embeddings.shape == (len(query), 2)


def test_an_sctransform_query_is_refused():
    """Seurat 6.0.1's FindTransferAnchors stops on an SCT query.assay with the
    default normalization.method = "LogNormalize" ("An SCT assay (SCT) was
    provided for query.assay but normalization.method was set as
    LogNormalize"): its 'data' is log1p of the corrected counts, not
    log-normalised expression to scale with the reference's means and SDs (#302)."""
    from truecell.sctransform import sctransform

    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query, dims=20)
    sctransform(query, verbose=False)
    assert query.active_assay == "SCT"
    with pytest.raises(ValueError, match="query's active assay .'SCT'. is an SCTransform"):
        find_transfer_anchors(reference, query, dims=20)
    with pytest.raises(ValueError, match="query's active assay .'SCT'. is an SCTransform"):
        project_umap(query, reference)
    # Anchors found on the query's RNA assay, before SCT became its active
    # assay, do not let map_query project the SCT 'data'.
    with pytest.raises(ValueError, match="query's active assay .'SCT'. is an SCTransform"):
        map_query(anchors, "celltype", reduction_model=None, k_weight=20)
    assert "ref.pca" not in query.reductions
    assert "predicted.id" not in query.meta_data
    # Its log-normalised assay is mapped, as Seurat maps query.assay = "RNA".
    query.active_assay = "RNA"
    assert len(find_transfer_anchors(reference, query, dims=20).anchors) > 0
    # A reduction the query already holds is placed, as ProjectUMAP places one.
    query.active_assay = "SCT"
    query.reductions["mine"] = DimReduc(
        cell_embeddings=np.asarray(reference.reductions["pca"].cell_embeddings)[:len(query)],
        cell_names=query.cell_names(), key="M_")
    dr = project_umap(query, reference, query_reduction="mine")
    assert dr.cell_embeddings.shape == (len(query), 2)


def test_row_statistics_sum_duplicate_entries():
    """A sparse matrix that stores some (row, column) entries twice, CSR or CSC."""
    from truecell.mapping import _row_mean_sd

    rng = np.random.default_rng(0)
    n_rows, n_cols, per_row = 50, 40, 12
    indices = rng.integers(0, n_cols, n_rows * per_row)        # repeats within rows
    data = rng.random(n_rows * per_row)
    indptr = np.arange(0, n_rows * per_row + 1, per_row)
    csr = sp.csr_matrix((data, indices, indptr), shape=(n_rows, n_cols))
    assert not csr.has_canonical_format
    dense = np.zeros((n_rows, n_cols))
    np.add.at(dense, (np.repeat(np.arange(n_rows), per_row), indices), data)
    csc = sp.csc_matrix((data, indices, indptr), shape=(n_cols, n_rows))   # same, transposed
    for mat, ref in ((csr, dense), (csc, dense.T)):
        mean, sd = _row_mean_sd(mat, True)
        np.testing.assert_allclose(mean, ref.mean(axis=1), atol=1e-12)
        np.testing.assert_allclose(sd, ref.std(axis=1, ddof=1), atol=1e-12)


def test_the_correction_uses_k_weight_and_sd_weight():
    """map_query weights the offsets as transfer_data does, with both arguments."""
    from truecell.transfer import _anchor_weight_matrix

    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query, dims=20)
    map_query(anchors, reduction_model=None, k_weight=20, sd_weight=0.5)

    pca = reference.reductions["pca"]
    bare = _by_hand(query, reference, pca.features())
    a = anchors.anchors
    w = _anchor_weight_matrix(anchors.query_embedding, a["cell2"].to_numpy(),
                              a["score"].to_numpy(), 20, 0.5)
    offsets = bare[a["cell2"]] - pca.cell_embeddings[a["cell1"]]
    np.testing.assert_allclose(query.reductions["ref.pca"].cell_embeddings,
                               bare - w @ offsets, atol=1e-10)


def test_map_query_replaces_an_earlier_calls_scores():
    # The first call's columns stayed beside the second's, one row summing to 2.
    reference, query, ct_ref, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query, dims=20)
    map_query(anchors, refdata="celltype", reduction_model=None)
    query.meta_data["prediction"] = 1                        # the user's own
    pred = map_query(anchors, refdata=np.where(ct_ref == "A", "A", "other"), reduction_model=None)
    kept = [c for c in query.meta_data if c.startswith("prediction.score.")]
    assert kept == ["prediction.score.A", "prediction.score.other", "prediction.score.max"]
    np.testing.assert_allclose(query.meta_data[kept[:2]].sum(axis=1), 1.0)
    assert list(query.meta_data["predicted.id"]) == list(pred["predicted.id"])
    assert "prediction" in query.meta_data


def test_map_query_and_a_plot_take_a_missing_predicted_id():
    from truecell.plotting import dim_plot

    reference, query, ct_ref, ct_query = _ref_query()
    anchors = find_transfer_anchors(reference, query, dims=20)
    labels = pd.Series(ct_ref, index=reference.cell_names(), dtype=object)
    labels[(ct_ref == "B") & (np.arange(len(ct_ref)) < len(ct_ref) - 1)] = np.nan
    with pytest.warns(UserWarning, match=r"predicted.id is missing \(NaN\)"):
        map_query(anchors, refdata=labels[::-1], k_weight=5)
    none = query.meta_data["prediction.score.max"].to_numpy() == 0
    assert none.any() and (ct_query[none] == "B").all()
    np.testing.assert_array_equal(query.meta_data["predicted.id"].isna(), none)
    dim_plot(query, reduction="ref.umap", group_by="predicted.id", label=True)
