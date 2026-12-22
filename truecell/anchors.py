"""Anchor-based dataset integration (Seurat's CCA / RPCA ``IntegrateData``).

Harmony (``integration.py``) corrects an *existing* joint embedding. The
anchor approach of Stuart et al. (2019) works the other way round: it never
assumes the datasets share a coordinate system to begin with. Instead it

  1. builds a *shared* low-dimensional space for a pair of datasets — either by
     **canonical correlation analysis** (``reduction="cca"``: the SVD of the
     cross-covariance ``AᵀB``, whose singular vectors are the directions along
     which the two datasets co-vary most strongly) or by **reciprocal PCA**
     (``reduction="rpca"``: project each dataset into the *other's* PCA space);
  2. finds **mutual nearest neighbours** in that space — cell *i* of dataset A
     and cell *j* of dataset B are an *anchor* only if each is among the other's
     k nearest neighbours. A mutual pair is evidence the two cells are the same
     biological state seen in two batches;
  3. **filters** anchors whose members are not even near each other in the
     original log-normalized expression space, then **scores** the survivors by
     how much of their neighbourhood the two members share (a consistent anchor
     sits in coherent local structure). The order matters: the score is rescaled
     against the percentiles of whatever set it is given;
  4. **corrects** each query dataset onto the reference by adding, to every
     query cell, a distance-weighted average of the anchor *correction vectors*
     ``expr_ref − expr_query`` — pulling matched populations on top of each
     other while leaving genuinely reference-only structure alone. The weights
     are found in a fresh PCA of the merged pair, not in the anchor space.

The output of :func:`integrate_data` is a merged object carrying an
``"integrated"`` assay whose ``data`` is the batch-corrected expression of the
anchor features — exactly what you then ``scale_data`` + ``run_pca`` on to get
an embedding that clusters by cell type rather than by batch.

Only the anchor pairs and the reference-facing bookkeeping are Seurat-specific;
the same :class:`IntegrationAnchors` object is what v0.3.0's reference mapping
(``FindTransferAnchors`` / ``TransferData``) is built to reuse.

This is a *reference-based* implementation: anchors are found between the
reference (``reference=0`` by default) and each other dataset, and every other
dataset is corrected onto the reference. That is one of Seurat's supported
integration modes and keeps the guide-tree bookkeeping out of the first cut.
"""
from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd

from ._layers import in_order, layer_names
from .dimreduc import DimReduc

REDUCTIONS = ("cca", "rpca")


# ----------------------------------------------------------------------
# Result container
# ----------------------------------------------------------------------


class IntegrationAnchors:
    """Anchors linking a reference dataset to one or more query datasets.

    Slots
    -----
    - ``anchors`` — DataFrame with columns ``dataset1, cell1, dataset2,
      cell2, score``. ``dataset1`` is always the reference; the
      cell columns hold *within-dataset* 0-based row indices.
    - ``objects`` — the list of Truecell objects passed to
      :func:`find_integration_anchors` (order preserved).
    - ``reference`` — index into ``objects`` of the reference dataset.
    - ``reduction`` — ``"cca"`` or ``"rpca"`` — how the shared space was built.
    - ``anchor_features`` — the features the anchors (and correction) run on.
    - ``dims`` — number of shared dimensions used.
    - ``weight_embeddings`` — ``{query_index: (n_query_cells × dims) array}`` — each
      query dataset's cells in the shared anchor space. Kept for
      inspection; :func:`integrate_data` does *not* weight with
      it, because Seurat weights in a fresh PCA of the merged
      pair instead.
    """

    __slots__ = (
        "anchors",
        "objects",
        "reference",
        "reduction",
        "anchor_features",
        "dims",
        "weight_embeddings",
    )

    def __init__(
        self,
        anchors: pd.DataFrame,
        objects: list,
        reference: int,
        reduction: str,
        anchor_features: list[str],
        dims: int,
        weight_embeddings: dict[int, np.ndarray],
    ) -> None:
        self.anchors = anchors
        self.objects = objects
        self.reference = reference
        self.reduction = reduction
        self.anchor_features = list(anchor_features)
        self.dims = dims
        self.weight_embeddings = weight_embeddings

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"IntegrationAnchors: {len(self.anchors)} anchors across "
            f"{len(self.objects)} datasets\n"
            f"  reduction={self.reduction!r}  reference={self.reference}  "
            f"dims={self.dims}  features={len(self.anchor_features)}"
        )


# ----------------------------------------------------------------------
# Linear algebra helpers
# ----------------------------------------------------------------------


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    """L2-normalize each row of ``mat`` (a per-cell embedding)."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def _l2_normalize_cols(mat: np.ndarray) -> np.ndarray:
    """L2-normalize each column of ``mat`` (features × cells → per-cell unit)."""
    norms = np.linalg.norm(mat, axis=0, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def _standardize_and_l2(emb: np.ndarray) -> np.ndarray:
    """Normalize a reciprocal-PCA embedding the way Seurat's ``ReciprocalProject`` does.

    With ``l2.norm = TRUE`` (Seurat's default) each reciprocal space — the
    stacked ``[reference; query]`` cells in *one* dataset's PCA — is normalized
    in two steps before the neighbour search: every dimension (column) is divided
    by its standard deviation across the whole stack, then every cell (row) is
    L2-normalized. The per-dimension scaling is the load-bearing step: a
    projection's leading PC carries orders of magnitude more variance than its
    trailing ones, so without it the nearest-neighbour search collapses onto PC1
    and mates cells by library depth instead of type. (CCA needs no such step —
    its singular vectors already share a scale — which is why only RPCA was hit.)
    """
    sd = emb.std(axis=0, ddof=1)
    sd[sd == 0] = 1.0
    return _l2_normalize_rows(emb / sd)


def _standardize_cols(mat: np.ndarray) -> np.ndarray:
    """Seurat's ``Standardize``: z-score every column (cell) of features × cells.

    This is *not* the per-cell L2 normalization it is easily mistaken for. The
    cross-covariance of two standardized matrices is a correlation matrix
    between cells; of two L2-normalized ones, a cosine-similarity matrix. They
    have different singular vectors, so using the wrong one moves every anchor:
    against Seurat 5.5.1 on ifnb, L2 recovers 70% of the anchors where
    ``Standardize`` recovers 100%.
    """
    mu = mat.mean(axis=0, keepdims=True)
    sd = mat.std(axis=0, ddof=1, keepdims=True)
    sd = np.where(sd == 0, 1.0, sd)
    return (mat - mu) / sd


def _eigen_row_means(mat: np.ndarray) -> np.ndarray:
    """Row means with the rounding of Eigen's ``mean()``, which ``RowVar`` uses.

    Eigen adds a row in four interleaved running sums (two registers of two
    doubles), joins them, and adds the one to three values left over last.
    """
    n = mat.shape[1]
    whole = n // 4 * 4
    if whole:
        a, b, c, d = (np.cumsum(mat[:, i:whole:4], axis=1)[:, -1] for i in range(4))
        even, odd = a + c, b + d
    else:
        even = odd = np.zeros(mat.shape[0])
    if n - whole >= 2:
        even, odd = even + mat[:, whole], odd + mat[:, whole + 1]
        whole += 2
    total = even + odd
    if whole < n:
        total = total + mat[:, whole]
    return total / n


def _check_features(mats: list[np.ndarray]) -> np.ndarray:
    """Indices of the features ``CheckFeatures`` keeps, as ``RunCCA`` calls it.

    A feature is dropped when its variance (``RowVar``) is exactly 0 in either
    object. A gene no cell of an object expresses is 0 there once the object is
    scaled on its own, and is dropped: 83 of the 2,000 anchor features on the
    ifnb pair. ``integrate_layers`` takes batches from one joint scale.data,
    where such a gene is some other constant. The mean of n equal numbers is
    often off in the last digit, which leaves a variance near 1e-33, so Seurat
    keeps most of those genes (all 215 on ifnb). Dropping them all, or trusting
    numpy's rounding, gives another gene set; hence Eigen's sums here.
    """
    ok = np.ones(mats[0].shape[0], dtype=bool)
    for mat in mats:
        constant = np.flatnonzero(mat.max(axis=1) == mat.min(axis=1))
        rows = mat[constant]
        ok[constant[_eigen_row_means(rows) == rows[:, 0]]] = False
    return np.where(ok)[0]


def _cca(
    A: np.ndarray, B: np.ndarray, dims: int, l2: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shared CCA embedding of two datasets (Seurat's ``RunCCA``).

    ``A`` (features × cells_a) and ``B`` (features × cells_b) are standardized
    per cell. The SVD of the cross-covariance ``AᵀB`` (cells_a × cells_b) yields
    left/right singular vectors that place the two datasets' cells in one space;
    the stacked embedding is sign-fixed the way ``RunCCA.default`` does it, then
    each cell's coordinates are L2-normalized (Seurat's ``L2Dim``).

    Returns the two L2-normalized halves plus the feature loadings
    (``ProjectDim(do.center = FALSE)``: scale.data ᐧ the *pre*-L2 embedding),
    which is what picks the genes the anchor filter runs on. With ``l2=False``
    the halves are the raw canonical vectors (Seurat's ``cca`` reduction rather
    than ``cca.l2``), for a caller that keeps a subset of the dimensions before
    normalizing, as ``FindTransferAnchors`` does.
    """
    d1, d2 = _standardize_cols(A), _standardize_cols(B)
    U, _s, Vt = np.linalg.svd(d1.T @ d2, full_matrices=False)
    d = min(dims, U.shape[1])
    ccv = np.vstack([U[:, :d], Vt[:d, :].T])
    # RunCCA forces each canonical vector's first entry positive. A whole-column
    # flip is distance-preserving, so this only matters for reproducing R's
    # signs, not for the anchors.
    flip = np.sign(ccv[0, :])
    flip[flip == 0] = 1.0
    ccv = ccv * flip
    loadings = np.hstack([A, B]) @ ccv
    n_a = A.shape[1]
    emb = _l2_normalize_rows(ccv) if l2 else ccv
    return emb[:n_a], emb[n_a:], loadings


def _top_dim_features(
    loadings: np.ndarray, features_per_dim: int = 100, max_features: int = 200
) -> list[int]:
    """Seurat's ``TopDimFeatures``: the genes ``FilterAnchors`` actually runs on.

    For each candidate count *y*, take the ``round(y/2)`` highest- and
    lowest-loading features of every dimension; keep the largest *y* whose union
    still fits under ``max_features``. The filter therefore runs in a ≤200-gene
    subspace picked from the CCA loadings, not in the full anchor-feature space.
    """
    n_dims = loadings.shape[1]
    max_features = max(n_dims * 2, max_features)
    order = np.argsort(-loadings, axis=0, kind="stable")

    def take(y: int) -> set[int]:
        half = 0 if y == 1 else int(np.round(y / 2.0))
        if half == 0:
            return set()
        got: set[int] = set()
        for d in range(n_dims):
            got.update(order[:half, d].tolist())
            got.update(order[-half:, d].tolist())
        return got

    counts = np.array([len(take(y)) for y in range(1, features_per_dim + 1)])
    ok = np.where(counts < max_features)[0]
    if len(ok) == 0:
        return sorted(take(1))
    return sorted(take(int(ok[np.argmax(counts[ok])]) + 1))


def _pca_loadings(mat: np.ndarray, dims: int, seed: int = 42) -> np.ndarray:
    """Top-``dims`` PCA loadings (features × dims) of a features × cells matrix.

    Uses an **exact** economy SVD, not sklearn's ``PCA``. For a matrix this
    shape sklearn defaults to *randomized* SVD, which is accurate for the
    leading components but visibly wrong in the trailing ones — on the ifnb
    batches only 12–14 of 30 PCs matched Seurat's irlba above 0.99. Ordinarily
    that trailing noise is harmless, but reciprocal PCA standardizes each
    projected dimension by its own SD before the neighbour search, which is not
    rotation-invariant, so a rotated trailing axis becomes a *different*
    reciprocal space and a different anchor. Exact SVD matches irlba to 1.0000
    on every PC, which takes RPCA anchor recall from 45% to full agreement.
    ``seed`` is accepted for signature compatibility but unused: the SVD is
    deterministic. ``find_transfer_anchors`` uses this; reciprocal PCA reads each
    object's own ``pca``, which ``run_pca`` computes to the same accuracy.

    Seurat's ``RunPCA`` runs irlba on ``t(scale.data)`` without re-centring
    (scale.data is already gene-centred), so this does the same.
    """
    d = max(min(dims, min(mat.shape) - 1), 1)
    # SVD of cells × features; the right singular vectors are the loadings.
    _u, _s, vt = np.linalg.svd(mat.T, full_matrices=False)
    return vt[:d, :].T  # features × dims


# ----------------------------------------------------------------------
# Neighbours / MNN
# ----------------------------------------------------------------------


def _nearest(query: np.ndarray, reference: np.ndarray, k: int) -> np.ndarray:
    """For each row of ``query``, the indices of its ``k`` nearest ``reference`` rows."""
    from sklearn.neighbors import NearestNeighbors

    k = min(k, reference.shape[0])
    nn = NearestNeighbors(n_neighbors=k).fit(reference)
    return nn.kneighbors(query, return_distance=False)


def _mutual_nn(
    emb_a_for_b: np.ndarray,
    emb_b_for_b: np.ndarray,
    emb_b_for_a: np.ndarray,
    emb_a_for_a: np.ndarray,
    k: int,
) -> list[tuple[int, int]]:
    """Mutual nearest neighbours between datasets A and B.

    ``emb_*_for_b`` are the coordinates used to find *B*-cells around each
    *A*-cell (i.e. both datasets expressed in the space where B lives), and
    ``emb_*_for_a`` the reverse. For CCA the two spaces coincide; for RPCA they
    are the two reciprocal PCA projections.
    """
    a_to_b = _nearest(emb_a_for_b, emb_b_for_b, k)  # A-cell → nearby B-cells
    b_to_a = _nearest(emb_b_for_a, emb_a_for_a, k)  # B-cell → nearby A-cells
    return _mutual_nn_from({"ab": a_to_b, "ba": b_to_a}, k)


def _mutual_nn_from(nbrs: dict[str, np.ndarray], k_anchor: int) -> list[tuple[int, int]]:
    """``FindAnchorPairs``: mutual pairs within the first ``k_anchor`` columns.

    ``FindNN`` searches at ``max(k_anchor, k_score)`` so the same neighbour
    tables serve both the pairing and the scoring; only the leading
    ``k_anchor`` of them decide an anchor.

    The pairs come in Seurat's order: by A-cell, and for one A-cell by its rank
    among each B-cell's neighbours, then by the B-cell's rank among its own.
    The order matters where a cell's anchors are cut to ``k_weight``
    (:func:`_anchor_weights`).
    """
    ab = nbrs["ab"][:, :k_anchor]
    rank_in_b = [{int(i): r for r, i in enumerate(row)} for row in nbrs["ba"][:, :k_anchor]]
    pairs = []
    for i, neigh in enumerate(ab):
        mutual = [int(j) for j in neigh if i in rank_in_b[j]]
        mutual.sort(key=lambda j: rank_in_b[j][i])          # stable, as which() is
        pairs += [(i, j) for j in mutual]
    return pairs


def _anchors_in_list_order(
    nbrs: dict[str, np.ndarray], k_anchor: int, reference_first: bool
) -> list[tuple[int, int]]:
    """``(reference cell, query cell)`` pairs, found as Seurat finds them.

    ``FindIntegrationAnchors`` takes each pair of objects in list order and
    mirrors the result, so with the reference later in the list the pairs come
    by query cell. ``nbrs`` has the reference as A.
    """
    if reference_first:
        return _mutual_nn_from(nbrs, k_anchor)
    turned = {"ab": nbrs["ba"], "ba": nbrs["ab"]}
    return [(i, j) for j, i in _mutual_nn_from(turned, k_anchor)]


# ----------------------------------------------------------------------
# Scoring & filtering
# ----------------------------------------------------------------------


def _neighbor_sets(
    emb_a: np.ndarray, emb_b: np.ndarray, k: int
) -> dict[str, np.ndarray]:
    """Seurat's ``FindNN``: four searches, not one over the pooled stack.

    ``aa``/``bb`` are within-dataset (computed at ``k + 1`` so the self hit at
    position 0 is not one of the ``k`` kept), ``ab``/``ba`` across.
    """
    return {
        "aa": _nearest(emb_a, emb_a, k + 1),
        "bb": _nearest(emb_b, emb_b, k + 1),
        "ab": _nearest(emb_a, emb_b, k),
        "ba": _nearest(emb_b, emb_a, k),
    }


def _score_anchors(
    pairs: list[tuple[int, int]],
    nbrs: dict[str, np.ndarray],
    n_a: int,
    k_score: int,
) -> np.ndarray:
    """Shared-neighbourhood score in [0, 1] for each anchor (``ScoreAnchors``).

    Each anchor member's neighbourhood is ``k_score`` neighbours *within its own
    dataset* plus ``k_score`` *in the other* — 2·k_score cells drawn from four
    separate searches. A single kNN over the pooled stack is not the same thing
    and biases the scores down: with a batch effect present a cell's pooled
    neighbours are nearly all same-batch, so the two members of an anchor share
    almost nothing. Scores are rescaled with Seurat's 1st/90th-percentile clamp.
    """
    if not pairs:
        return np.array([])
    set_a = [
        set(nbrs["aa"][i, :k_score]) | {int(x) + n_a for x in nbrs["ab"][i, :k_score]}
        for i in range(nbrs["aa"].shape[0])
    ]
    set_b = [
        set(nbrs["ba"][j, :k_score]) | {int(x) + n_a for x in nbrs["bb"][j, :k_score]}
        for j in range(nbrs["bb"].shape[0])
    ]
    raw = np.array([len(set_a[i] & set_b[j]) for i, j in pairs], dtype=float)
    lo, hi = np.quantile(raw, 0.01), np.quantile(raw, 0.90)
    if hi <= lo:
        return np.ones_like(raw)
    return np.clip((raw - lo) / (hi - lo), 0.0, 1.0)


def _filter_anchors(
    pairs: list[tuple[int, int]],
    A_feat: np.ndarray,
    B_feat: np.ndarray,
    k_filter: int,
) -> list[tuple[int, int]]:
    """Drop anchors whose cells are not neighbours in the original feature space.

    ``A_feat`` / ``B_feat`` are (features × cells) **log-normalized** matrices
    already restricted to the top CCA-loading genes — ``FilterAnchors`` runs on
    the ``data`` layer, not on scale.data, and on ``TopDimFeatures`` rather than
    the whole anchor-feature set. An anchor ``(i, j)`` survives only if query
    cell ``j`` is among reference cell ``i``'s ``k_filter`` nearest neighbours
    there.
    """
    if not pairs:
        return pairs
    # Seurat keeps every anchor rather than shrinking k when a dataset is
    # smaller than k.filter: with too few cells the filter carries no
    # information, and quietly narrowing it would drop good anchors instead.
    if min(A_feat.shape[1], B_feat.shape[1]) < k_filter:
        return pairs
    cn1 = _l2_normalize_cols(A_feat).T
    cn2 = _l2_normalize_cols(B_feat).T
    allowed = [set(row) for row in _nearest(cn1, cn2, k_filter)]
    return [(i, j) for i, j in pairs if j in allowed[i]]


# ----------------------------------------------------------------------
# Data extraction
# ----------------------------------------------------------------------


def _in_object_order(obj, layer: str, mat):
    """``mat``, columns of ``layer``, in the object's cell order.

    The anchors, the correction and the integrated assay all number cells so.
    """
    return in_order(mat, layer_names(obj.get_assay(), layer), cells=obj.cell_names(),
                    what=f"Layer {layer!r} of assay {obj.active_assay!r}")


def _anchor_feature_matrix(obj, features: list[str], layer: str) -> np.ndarray:
    """Scaled (features × cells) matrix for the shared anchor features.

    Every object must return the *same* rows in the same order — the reference
    and query matrices are compared row-for-row — so a per-object drop here is
    an error rather than a warning. `_integration_features` intersects against
    the layer precisely so this cannot fire.
    """
    from .reduction import _prep_dr

    assay = obj.get_assay()
    mat, used = _prep_dr(assay, features, layer, "find_integration_anchors")
    if used != list(features):
        missing = [f for f in features if f not in set(used)]
        raise ValueError(
            f"Object is missing {len(missing)} of the {len(features)} anchor "
            f"features in layer {layer!r} ({', '.join(missing[:10])}"
            f"{', ...' if len(missing) > 10 else ''}); the per-object matrices "
            f"would no longer describe the same genes row-for-row."
        )
    return _in_object_order(obj, layer, mat)


def _data_matrix(obj, features: list[str]) -> np.ndarray:
    """Log-normalized ``data`` (features × cells) for the given features.

    Uses ``layer_data`` so the rows come back in ``features`` order regardless
    of how the assay stores its layer (a v5 layer may hold its own subset), and
    the columns in the object's cell order.
    """
    import scipy.sparse as sp

    mat = _in_object_order(
        obj, "data", obj.get_assay().layer_data("data", features=list(features)))
    if sp.issparse(mat):
        return mat.toarray().astype(float)
    return np.asarray(mat).astype(float)


def select_integration_features(
    objects: list,
    nfeatures: int = 2000,
    assay: list[str] | None = None,
    fvf_nfeatures: int = 2000,
) -> list[str]:
    """Rank genes by how many datasets call them variable (Seurat's ``SelectIntegrationFeatures``).

    Mirrors ``SelectIntegrationFeatures(object.list, nfeatures = 2000)``. Every
    object's variable features are pooled and counted, genes missing from any
    object are dropped, and the ``nfeatures`` counted most often are kept. Genes
    tied on that count, including the ones the cut falls among, go in order of the
    median of their rank across the lists that hold them. A tie on both goes by
    name. R orders names by the session's collation and this orders them by code
    point, which is what R does under ``LC_COLLATE=C``, the locale ``Rscript``
    runs in.

    An object with no variable features gets them from
    ``find_variable_features(nfeatures=fvf_nfeatures)`` run on a copy, as in
    Seurat, so the objects passed in are left as they are.

    Parameters
    ----------
    objects       : the Truecell objects to be integrated.
    nfeatures     : how many features to return.
    assay         : one assay name per object (default: each object's active assay).
    fvf_nfeatures : variable features to compute for an object that has none.

    Returns
    -------
    list[str]
        Feature names, those called variable by the most datasets first.
    """
    import copy

    from .preprocessing import _consensus_features, find_variable_features

    if assay is not None and len(assay) != len(objects):
        raise ValueError("Give one assay per object, or none.")
    lists, present = [], []
    for i, obj in enumerate(objects):
        assay_name = assay[i] if assay is not None else obj.active_assay
        variable = list(obj.assays[assay_name].variable_features)
        if not variable:
            work = copy.deepcopy(obj)
            find_variable_features(work, assay=assay_name, nfeatures=fvf_nfeatures)
            variable = list(work.assays[assay_name].variable_features)
        lists.append(variable)
        present.append(set(obj.assays[assay_name].features()))

    return _consensus_features(lists, present, nfeatures)


_SCALE_HINT = (
    " Pass scale=True to scale each object on all of them, as Seurat's "
    "FindIntegrationAnchors does by default."
)


def _named(features: list[str]) -> str:
    return f"{', '.join(features[:10])}{', ...' if len(features) > 10 else ''}"


def _integration_features(
    objects,
    anchor_features: int | list[str] | None,
    stacklevel: int = 3,
) -> list[str]:
    """The features anchors run on: the caller's list, or Seurat's pick of that many.

    Only the features every object's assay has are kept, with a warning that
    names the others (Seurat leaves them out of the anchors without one, and
    keeps their names in ``anchor.features``). A name given twice counts once,
    as Seurat's ``CheckFeatures`` counts it.
    """
    if anchor_features is None:
        anchor_features = 2000
    if isinstance(anchor_features, (int, np.integer)):
        # FindIntegrationAnchors: a number runs SelectIntegrationFeatures.
        chosen = select_integration_features(objects, nfeatures=int(anchor_features))
    else:
        chosen = list(dict.fromkeys(anchor_features))
    common = chosen
    for obj in objects:
        present = set(obj.get_assay().features())
        common = [f for f in common if f in present]
    if not common:
        raise ValueError(
            f"None of the {len(chosen)} anchor features is a feature of every object."
        )
    if len(common) < len(chosen):
        kept = set(common)
        dropped = [f for f in chosen if f not in kept]
        warnings.warn(
            f"{len(dropped)} of the {len(chosen)} anchor features are not features "
            f"of every object and are left out ({_named(dropped)}).",
            UserWarning,
            stacklevel=stacklevel,
        )
    return list(common)


def _pair_features(
    objects, features: list[str], reference: int, layer: str, stacklevel: int = 3
) -> dict[int, list[str]]:
    """With ``scale=False``, each pair's anchor features: those both objects hold in ``layer``.

    ``FindIntegrationAnchors(scale = FALSE)`` runs each pair's ``RunCCA`` (or
    reciprocal projection) on the anchor features both objects have scaled
    (``CheckFeatures``), pair by pair. The features some pair lacks are named
    in a warning. Seurat warns only when fewer than 10 % of them, or fewer than
    50, are left, and does not name them.
    """
    from .reduction import _layer_feature_names

    # Every object is read at `layer`, v3 and v5 alike, or stops (#197, #233).
    present = [set(_layer_feature_names(obj.get_assay(), layer, "find_integration_anchors"))
               for obj in objects]

    def layers_of(indices) -> str:
        return f"the {layer!r} layer"

    pairs = {}
    for d in range(len(objects)):
        if d == reference:
            continue
        pairs[d] = [f for f in features if f in present[reference] and f in present[d]]
        if not pairs[d]:
            raise ValueError(
                f"None of the {len(features)} anchor features is in "
                f"{layers_of([reference, d])} of both objects {reference} and {d}."
                + _SCALE_HINT
            )
    dropped = [f for f in features if any(f not in set(v) for v in pairs.values())]
    if dropped:
        warnings.warn(
            f"{len(dropped)} of the {len(features)} anchor features are not in "
            f"{layers_of(range(len(objects)))} of both objects of every pair and "
            f"are left out of those pairs ({_named(dropped)}).{_SCALE_HINT}",
            UserWarning,
            stacklevel=stacklevel,
        )
    return pairs


def _rescaled_feature_matrix(obj, features: list[str]) -> np.ndarray:
    """The object's ``data`` on ``features``, scaled as ``ScaleData`` scales it.

    ``FindIntegrationAnchors(scale = TRUE)`` runs ``ScaleData(object,
    features = anchor.features)`` on each object first: every anchor feature
    centred and divided by its SD in that object, clipped above at 10. The
    object itself is left as it was; Seurat scales its own copies.
    """
    from .preprocessing import _scale_rows

    return _scale_rows(_data_matrix(obj, features))


def _own_pca(obj, index: int, dims: int) -> tuple[np.ndarray, pd.DataFrame]:
    """``(cells × PCs, features × PCs)`` of the object's ``pca``, cells in its order."""
    if "pca" not in obj.reductions:
        raise KeyError(
            f"Object {index} has no 'pca' reduction, which reduction=\"rpca\" projects the "
            "other objects into. Run run_pca() on every object first."
        )
    dr = obj.reductions["pca"]
    emb = np.asarray(dr.cell_embeddings, dtype=float)
    loadings, names = dr.feature_loadings, dr.features()
    if loadings is None or not len(names) or len(names) != len(loadings):
        raise ValueError(f"Object {index}'s 'pca' has no gene loadings to project with.")
    if len(obj.cell_names()) <= dims:
        raise ValueError(
            f"Object {index} has {len(obj.cell_names())} cells, too few for dims={dims}: "
            "reduction=\"rpca\" needs more cells than dimensions in every object; pass a "
            "smaller `dims`."
        )
    if emb.shape[1] < dims:
        raise ValueError(
            f"Object {index}'s 'pca' has {emb.shape[1]} components, fewer than dims={dims}. "
            "Pass a smaller `dims`, or run run_pca() with more components."
        )
    cells = obj.cell_names()
    if list(dr.cells()) != cells:
        row = {c: i for i, c in enumerate(dr.cells())}
        missing = [c for c in cells if c not in row]
        if missing:
            raise ValueError(
                f"Object {index}'s 'pca' lacks {len(missing)} of its cells "
                f"(first: {missing[0]!r})."
            )
        emb = emb[[row[c] for c in cells]]
    return emb, pd.DataFrame(np.asarray(loadings, dtype=float), index=names)


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------


def find_integration_anchors(
    objects: list,
    anchor_features: int | list[str] | None = 2000,
    reduction: str = "cca",
    dims: int = 30,
    k_anchor: int = 5,
    k_filter: int = 200,
    k_score: int = 30,
    reference: int = 0,
    layer: str = "scale.data",
    seed: int = 42,
    scale: bool = True,
) -> IntegrationAnchors:
    """Find anchors linking each dataset to the reference (Seurat's ``FindIntegrationAnchors``).

    Mirrors ``FindIntegrationAnchors(object.list, reduction = "cca")``. Anchors
    are mutual nearest neighbours in a shared CCA (or reciprocal-PCA) space,
    scored by neighbourhood consistency and filtered against the original
    expression space.

    With ``scale=True`` (the default, as in Seurat) each object's ``data`` is
    scaled on the anchor features first, as ``ScaleData`` would, whatever its
    ``scale.data`` holds: after the usual per-object workflow each object has
    scaled only its own variable features. The objects are not changed. An
    SCTransform assay is refused here. Seurat integrates one with
    ``normalization.method = "SCT"``: ``PrepSCTIntegration``, then the anchors
    and their filter on the Pearson residuals. truecell does not offer that
    route. ``scale=False`` runs on such an assay, but ``"cca"`` is then not
    Seurat's SCT route: the anchor filter reads ``data``, where Seurat's reads the
    residuals. ``"rpca"`` has no filter, and gives Seurat's anchors if
    ``scale.data`` holds what ``PrepSCTIntegration`` leaves there.

    With ``scale=False`` the anchors are built from ``layer`` as it is: with
    ``"cca"``, each pair on the anchor features both of its objects hold there, as in Seurat,
    with a warning that names the features some pair leaves out.

    ``reduction="rpca"`` uses each object's own ``pca`` reduction, as Seurat does:
    run ``run_pca`` on every object first. Each object is projected into the
    other's PCA by multiplying its scaled values by the other's loadings, on the
    anchor features in both sets of loadings (with ``scale=False``, those the
    object also has in ``layer``). ``run_pca`` uses the variable features unless
    told otherwise, so a PCA on the anchor features (``scale_data`` and
    ``run_pca`` with ``features=``) uses more of them.

    Parameters
    ----------
    objects         : list of Truecell objects, each normalized.
                      ``objects[reference]`` is treated as the reference every
                      other dataset is anchored to.
    anchor_features : the features to integrate on, or how many to choose with
                      :func:`select_integration_features`. 2000 by default, as
                      Seurat's ``anchor.features``; ``None`` means the default.
    reduction       : ``"cca"`` or ``"rpca"``.
    dims            : number of shared dimensions to use. With ``"rpca"``, every
                      object's ``pca`` needs at least that many components.
    k_anchor        : neighbours for the mutual-nearest-neighbour search.
    k_filter        : neighbourhood size for the feature-space anchor filter
                      (set to 0 or None to skip filtering). CCA only.
    k_score         : neighbourhood size for anchor scoring.
    reference       : index of the reference dataset in ``objects``.
    layer           : with ``scale=False``, the layer to draw the scaled
                      expression from, on v3 and v5 assays alike; a layer an
                      object lacks is an error.
    seed            : has no effect. The PCA (an exact SVD) and the neighbour
                      searches are exact, so every seed gives the same anchors;
                      Seurat's ``FindIntegrationAnchors`` takes no seed. Kept so
                      that calls passing it still run.
    scale           : scale each object on the anchor features first (Seurat's
                      ``scale``). ``False`` uses ``layer`` as it is: only for
                      objects already scaled on the anchor features.

    Returns
    -------
    IntegrationAnchors
    """
    reduction = reduction.lower()
    if reduction not in REDUCTIONS:
        raise ValueError(
            f"Unknown reduction {reduction!r}. Supported: {REDUCTIONS}."
        )
    if len(objects) < 2:
        raise ValueError("find_integration_anchors needs at least two objects.")
    if not 0 <= reference < len(objects):
        raise IndexError(f"reference index {reference} out of range.")

    if scale:
        sct = [i for i, obj in enumerate(objects)
               if (getattr(obj.get_assay(), "misc", None) or {}).get("SCTModel.list")]
        if sct:
            raise ValueError(
                f"Object {sct[0]}'s active assay ({objects[sct[0]].active_assay!r}) "
                "is an SCTransform assay. scale=True scales its 'data' as "
                "log-normalised expression; Seurat integrates SCT objects with "
                "normalization.method = \"SCT\" (PrepSCTIntegration, then the "
                "anchors and their filter on the Pearson residuals), which "
                "truecell does not offer. Integrate an assay normalised with "
                "normalize_data(), or pass scale=False to build the anchors from "
                "scale.data as it is (not Seurat's SCT route)."
            )
    features = _integration_features(objects, anchor_features)
    pcas: list[tuple[np.ndarray, pd.DataFrame]] = []
    pair_features: dict[int, list[str]] = {}
    if reduction == "rpca":
        pcas = [_own_pca(obj, i, dims) for i, obj in enumerate(objects)]
    elif scale:
        pair_features = {d: features for d in range(len(objects)) if d != reference}
    else:
        pair_features = _pair_features(objects, features, reference, layer)

    cache: dict[tuple[int, tuple[str, ...]], np.ndarray] = {}

    def scaled(index: int, feats: list[str]) -> np.ndarray:
        key = (index, tuple(feats))
        if key not in cache:
            obj = objects[index]
            cache[key] = (_rescaled_feature_matrix(obj, feats) if scale
                          else _anchor_feature_matrix(obj, feats, layer))
        return cache[key]

    def held(index: int, feats: list[str]) -> list[str]:
        """Those of ``feats`` the object has a scaled row for."""
        if scale:
            return feats
        from .reduction import _layer_feature_names

        present = set(_layer_feature_names(objects[index].get_assay(), layer,
                                           "find_integration_anchors"))
        return [f for f in feats if f in present]

    def project(index: int, feats: list[str], loadings: pd.DataFrame) -> np.ndarray:
        """``ProjectSVD``: the object's scaled ``feats`` times another's loadings."""
        rows = held(index, feats)
        if not rows:
            raise ValueError(
                f"None of the {len(features)} anchor features is both scaled in object "
                f"{index} and in the 'pca' loadings of both objects of the pair."
            )
        return scaled(index, rows).T @ loadings.loc[rows].to_numpy()

    # Both reductions start from each object's scaled anchor features (rescaled
    # here with scale=True, its scale.data with scale=False). CCA standardizes
    # them per cell inside _cca; reciprocal PCA multiplies them by the other
    # object's PCA loadings.
    rows = []
    weight_embeddings: dict[int, np.ndarray] = {}
    n_ref = len(objects[reference].cell_names())
    if reduction == "rpca":
        used_dims = dims
    else:
        used_dims = min(dims, n_ref - 1, min(len(f) for f in pair_features.values()))

    for d in range(len(objects)):
        if d == reference:
            continue
        if reduction == "cca":
            pair_feats = pair_features[d]
            ref_raw = scaled(reference, pair_feats)
            query_raw = scaled(d, pair_feats)
            used = min(dims, n_ref - 1, len(pair_feats), query_raw.shape[1] - 1)
            # CheckFeatures: RunCCA drops anchor features that are constant in
            # either object before standardizing, so the CCA and its loadings
            # live on this subset.
            keep = _check_features([ref_raw, query_raw])
            emb_ref, emb_query, loadings = _cca(ref_raw[keep], query_raw[keep], used)
            nbrs = _neighbor_sets(emb_ref, emb_query, max(k_anchor, k_score))
            pairs = _anchors_in_list_order(nbrs, k_anchor, reference < d)
            filter_feats = [pair_feats[keep[t]] for t in _top_dim_features(loadings)]
            weight_emb = emb_query
        else:  # rpca — reciprocal PCA projections (Seurat's ReciprocalProject)
            emb_ref, load_ref = pcas[reference]
            emb_query, load_query = pcas[d]
            # Each object in its own unnormalized PCA — Seurat's plain "pca"
            # reduction, which is what the within-dataset neighbour tables use.
            own_ref, own_query = emb_ref[:, :dims], emb_query[:, :dims]

            # Seurat forms each reciprocal space as the stacked [ref; query] and,
            # with l2.norm=TRUE (its default), standardizes every dimension by its
            # SD over the whole stack before L2-normalizing each cell. Skipping
            # that let PC1's dominant variance swamp the neighbour search, so the
            # mutual pairs were wrong — RPCA under-integrated ifnb 4x (batch-mix
            # 0.22 vs Seurat's 0.91). ReciprocalProject is not told `dims`, so a
            # cell's length is over every PC the object has; only then are the
            # leading `dims` taken.
            shared = [f for f in features if f in load_ref.index and f in load_query.index]
            ref_space = _standardize_and_l2(np.vstack(
                [emb_ref, project(d, shared, load_ref)]))[:, :dims]
            query_space = _standardize_and_l2(np.vstack(
                [project(reference, shared, load_query), emb_query]))[:, :dims]
            ref_in_ref, query_in_ref = ref_space[:n_ref], ref_space[n_ref:]
            ref_in_query, query_in_query = query_space[:n_ref], query_space[n_ref:]

            # Reciprocal search: find B(query)-neighbours of A(ref) in the query's
            # PCA space, and A-neighbours of B in the ref's space. The four
            # neighbour tables ScoreAnchors needs are asymmetric here — the
            # within-dataset ones come from each object's *own* PCA (Seurat's
            # nn.reduction stays "pca" on the rpca branch, so it never sees a
            # reciprocal space), the across-dataset ones from the reciprocal
            # projections. Getting the index spaces the wrong way round silently
            # mismatches them and, when n_query > n_ref, runs off the end.
            k_neighbor = max(k_anchor, k_score)
            nbrs = {
                "aa": _nearest(own_ref, own_ref, min(k_neighbor + 1, own_ref.shape[0])),
                "bb": _nearest(own_query, own_query,
                               min(k_neighbor + 1, own_query.shape[0])),
                "ab": _nearest(ref_in_query, query_in_query, k_neighbor),
                "ba": _nearest(query_in_ref, ref_in_ref, k_neighbor),
            }
            pairs = _anchors_in_list_order(nbrs, k_anchor, reference < d)
            filter_feats = None
            weight_emb = query_in_ref

        # FindAnchors filters BEFORE it scores, and the score is rescaled
        # against the 1st/90th percentiles of whatever set it is handed. Scoring
        # first sets those percentiles from anchors that are about to be thrown
        # away, which shifts every surviving score — same ranking, wrong values.
        #
        # Seurat forces k.filter <- NA for reciprocal-PCA (every pca-based
        # nn.reduction), skipping the expression-space filter entirely: the
        # reciprocal projection is itself an expression-space check, and
        # filtering on the shared anchor features here drops good anchors and
        # leaves RPCA under-integrating. Only CCA keeps the filter.
        #
        # The filter has a direction: the first object's cells look for their
        # partners among the second's, in list order, whichever is the reference.
        if k_filter and filter_feats:
            ref_data = _data_matrix(objects[reference], filter_feats)
            query_data = _data_matrix(objects[d], filter_feats)
            if reference < d:
                pairs = _filter_anchors(pairs, ref_data, query_data, k_filter)
            else:
                turned = _filter_anchors(
                    [(j, i) for i, j in pairs], query_data, ref_data, k_filter
                )
                pairs = [(i, j) for j, i in turned]
        scores = _score_anchors(pairs, nbrs, n_ref, k_score)

        weight_embeddings[d] = weight_emb
        for (i, j), s in zip(pairs, scores):
            rows.append((reference, int(i), d, int(j), float(s)))

    anchors = pd.DataFrame(
        rows, columns=["dataset1", "cell1", "dataset2", "cell2", "score"]
    )
    return IntegrationAnchors(
        anchors=anchors,
        objects=objects,
        reference=reference,
        reduction=reduction,
        anchor_features=features,
        dims=used_dims,
        weight_embeddings=weight_embeddings,
    )


def integrate_data(
    anchors: IntegrationAnchors,
    new_assay: str = "integrated",
    k_weight: int = 100,
    sd_weight: float = 1.0,
    add_cell_ids: Optional[list[str]] = None,
    seed: int = 42,
) -> "object":
    """Batch-correct query datasets onto the reference (Seurat's ``IntegrateData``).

    Mirrors ``IntegrateData(anchors)``. For every query dataset, each cell is
    corrected by a distance-weighted sum of anchor correction vectors
    (``expr_ref − expr_query``); the reference is left unchanged. The corrected
    expression of the anchor features is stored as the ``data`` layer of a new
    ``"integrated"`` assay on a merged object, which becomes the active assay.

    Downstream: ``scale_data`` + ``run_pca`` on the integrated assay yields an
    embedding that clusters by cell type rather than by batch.

    Parameters
    ----------
    anchors      : an :class:`IntegrationAnchors` from
                   :func:`find_integration_anchors`.
    new_assay    : name for the corrected assay (default ``"integrated"``).
    k_weight     : anchors used to weight each query cell's correction. Counts
                   anchors, not anchor cells — see :func:`_anchor_weights`.
    sd_weight    : bandwidth of the anchor kernel; enters as ``(2/sd_weight)²``.
    add_cell_ids : optional per-object prefixes for the merged cell names.
    seed         : random seed for the per-pair weight PCA.

    Returns
    -------
    Truecell
        A merged object carrying the ``new_assay`` assay (active) alongside the
        original assay.
    """
    from .assay import Assay

    objects = anchors.objects
    ref = anchors.reference
    features = anchors.anchor_features

    # Merge order: reference first, then the remaining datasets in list order.
    order = [ref] + [d for d in range(len(objects)) if d != ref]
    ref_obj = objects[ref]
    others = [objects[d] for d in order[1:]]

    if add_cell_ids is not None:
        ordered_ids = [add_cell_ids[d] for d in order]
    else:
        ordered_ids = None

    merged = ref_obj.merge(others, add_cell_ids=ordered_ids)

    ref_data = _data_matrix(ref_obj, features)  # features × cells_ref (unchanged)
    corrected_blocks = [ref_data]

    for d in order[1:]:
        query_data = _data_matrix(objects[d], features)  # features × cells_q
        pair = anchors.anchors[anchors.anchors["dataset2"] == d]

        if len(pair) == 0:
            # No anchors to this dataset — leave it uncorrected.
            corrected_blocks.append(query_data)
            continue

        i_idx = pair["cell1"].to_numpy()
        j_idx = pair["cell2"].to_numpy()
        anchor_scores = pair["score"].to_numpy()

        # Correction vectors in feature space: reference minus query at anchors.
        bv = ref_data[:, i_idx] - query_data[:, j_idx]  # features × n_anchor

        # The weights live in a PCA of *this pair*, not in the anchor space.
        # RunIntegration merges the reference and query, re-scales on the anchor
        # features and runs a fresh PCA, and FindWeights searches there. Reusing
        # the CCA embedding instead measures distances in a space built to make
        # the batches overlap, which is not the same neighbourhood.
        query_emb = _pair_weight_embedding(
            ref_obj, objects[d], features, anchors.dims, seed
        )
        weights = _anchor_weights(
            query_emb, j_idx, anchor_scores, k_weight, sd_weight
        )
        correction = bv @ weights           # features × cells_q
        corrected_blocks.append(query_data + correction)

    integrated = np.hstack(corrected_blocks)  # features × total_cells
    cell_names = merged.cell_names()

    integrated_assay = Assay(
        data=integrated,
        feature_names=list(features),
        cell_names=list(cell_names),
        var_features=list(features),
        key=f"{new_assay.lower()}_",
    )
    merged.assays[new_assay] = integrated_assay
    merged.active_assay = new_assay
    return merged


def integrate_embeddings(
    anchors: IntegrationAnchors,
    reduction,
    new_reduction: str = "integrated_dr",
    dims_to_integrate: Optional[list[int]] = None,
    k_weight: int = 100,
    sd_weight: float = 1.0,
) -> DimReduc:
    """Batch-correct an existing reduction (Seurat's ``IntegrateEmbeddings``).

    The v5 counterpart to :func:`integrate_data`, and a genuinely different
    algorithm rather than a wrapper over it. ``IntegrateData`` corrects
    *expression* and leaves you to re-scale and re-run PCA; ``IntegrateEmbeddings``
    corrects the **embedding itself**, so the output lives in the input
    reduction's basis and keeps its loadings.

    Seurat implements it by transposing the embedding into a fake assay whose
    "features" are the dimensions (``drtointegrate-1 …``) and pushing that
    through the very same anchor machinery, which is why this shares
    :func:`_anchor_weights` with :func:`integrate_data`. The one substantive
    difference is the weight space: ``RunIntegration``'s ``dims = NULL`` branch
    hands ``FindWeights`` the ``drtointegrate`` matrix itself, so neighbours are
    measured in the *uncorrected embedding* — not in the fresh per-pair PCA
    that the expression path builds.

    Parameters
    ----------
    anchors           : an :class:`IntegrationAnchors` from
                        :func:`find_integration_anchors`.
    reduction         : a :class:`DimReduc` covering every cell in
                        ``anchors.objects`` — the reduction to correct.
    new_reduction     : key for the returned reduction.
    dims_to_integrate : which dimensions to correct (0-indexed; default all).
    k_weight          : anchors used to weight each query cell's correction.
    sd_weight         : bandwidth of the anchor kernel; enters as ``(2/sd)²``.

    Returns
    -------
    DimReduc
        The corrected embedding, cells in merged order (reference first).
    """
    objects = anchors.objects
    ref = anchors.reference

    emb = np.asarray(reduction.cell_embeddings)
    pos = {c: i for i, c in enumerate(reduction.cells())}
    dims = list(range(emb.shape[1])) if dims_to_integrate is None \
        else list(dims_to_integrate)

    missing = [c for o in objects for c in o.cell_names() if c not in pos]
    if missing:
        raise ValueError(
            f"{len(missing)} cell(s) in the anchor objects are absent from "
            f"reduction {reduction.key!r} (first: {missing[0]!r}). "
            "IntegrateEmbeddings needs a reduction spanning every dataset."
        )

    def block(d):
        """The dataset's embedding as dims × cells — Seurat's drtointegrate."""
        cells = objects[d].cell_names()
        return emb[[pos[c] for c in cells]][:, dims].T

    order = [ref] + [d for d in range(len(objects)) if d != ref]
    ref_block = block(ref)
    blocks = {ref: ref_block}

    for d in order[1:]:
        query_block = block(d)
        pair = anchors.anchors[anchors.anchors["dataset2"] == d]
        if len(pair) == 0:
            blocks[d] = query_block
            continue
        i_idx = pair["cell1"].to_numpy()
        j_idx = pair["cell2"].to_numpy()
        bv = ref_block[:, i_idx] - query_block[:, j_idx]  # dims × n_anchor
        weights = _anchor_weights(
            query_block.T, j_idx, pair["score"].to_numpy(), k_weight, sd_weight
        )
        blocks[d] = query_block + bv @ weights

    corrected = np.hstack([blocks[d] for d in order]).T  # cells × dims
    cells = [c for d in order for c in objects[d].cell_names()]
    loadings = None
    if reduction.feature_loadings is not None and len(reduction.feature_loadings):
        loadings = np.asarray(reduction.feature_loadings)[:, dims]
    key = f"{new_reduction.replace('_', '').replace('.', '')}_"
    return DimReduc(
        cell_embeddings=corrected,
        feature_loadings=loadings,
        assay_used=reduction.assay_used,
        key=key,
        cell_names=cells,
        feature_names=(reduction.features() if loadings is not None else None),
    )


def _pair_weight_embedding(
    ref_obj, query_obj, features: list[str], dims: int, seed: int
) -> np.ndarray:
    """The query half of ``RunIntegration``'s weight PCA.

    Seurat merges the reference and query, re-runs ``ScaleData`` over the pair
    on the anchor features, runs a PCA of ``max(dims)`` components and hands
    *that* to ``FindWeights``. Returns the merged embedding restricted to the
    query cells, in the query object's own cell order.
    """
    from .preprocessing import scale_data
    from .reduction import run_pca

    # Prefixed, so a barcode both objects use names two cells, not one.
    with warnings.catch_warnings():
        # A scale.data only one of them has is dropped, and made again below.
        warnings.filterwarnings("ignore", message=r"Layer\(s\) .* are not in every assay")
        merged = ref_obj.merge([query_obj], add_cell_ids=["ref", "query"])
    scale_data(merged, features=features)
    run_pca(merged, n_pcs=dims, features=features, reduction_name="_weights", seed=seed)
    weights = merged.reductions["_weights"]
    emb = weights.cell_embeddings
    order = {c: i for i, c in enumerate(weights.cells())}
    return emb[[order[f"query_{c}"] for c in query_obj.cell_names()], :]


def _anchor_weights(
    query_emb: np.ndarray,
    anchor_cells: np.ndarray,
    scores: np.ndarray,
    k_weight: int,
    sd_weight: float,
) -> np.ndarray:
    """``FindWeights`` / ``FindWeightsC``: an (n_anchor × n_query) column-stochastic matrix.

    Three things here are easy to get wrong and all three move the answer:

    * the neighbour search runs over the **unique** query anchor cells, not over
      the anchor list — a cell that anchors five times is one candidate, not
      five;
    * ``k_weight`` then caps the number of **anchors** written, not the number
      of anchor cells. FindWeightsC walks those neighbours outwards, expands
      each into all of its anchor rows and stops at ``k_weight`` entries, so on
      a typical pair (~2.7 anchors per cell) only the nearest ~37 cells
      contribute;
    * the kernel is ``1 − exp(−d̃ · score / (2/sd)²)`` over ``d̃ = 1 − d/dₖ``,
      which *rises* with proximity and folds the anchor score into the exponent.
      A Gaussian in the raw distance multiplied by the score is a different
      curve with a different ranking.
    """
    from sklearn.neighbors import NearestNeighbors

    # RunIntegration lowers k.weight to the anchor count first, and only then
    # does FindWeights refuse when there are fewer distinct anchor cells left.
    if len(anchor_cells) < k_weight:
        warnings.warn(
            f"Number of anchors ({len(anchor_cells)}) is less than k_weight "
            f"({k_weight}); lowering k_weight to {len(anchor_cells)}.",
            stacklevel=2,
        )
        k_weight = len(anchor_cells)
    uniq, src = np.unique(anchor_cells, return_inverse=True)
    if len(uniq) < k_weight:
        raise ValueError(
            f"Number of anchor cells ({len(uniq)}) is less than k_weight "
            f"({k_weight}). Lower k_weight below {len(uniq)}, or raise k_anchor "
            "to find more anchors."
        )
    pos = query_emb[uniq, :]
    dist, idx = NearestNeighbors(n_neighbors=k_weight).fit(pos).kneighbors(query_emb)
    far = dist[:, -1:].copy()
    far[far == 0] = 1.0
    dscaled = 1.0 - dist / far

    rows_for: dict[int, list[int]] = {}
    for a, p in enumerate(src):
        rows_for.setdefault(int(p), []).append(a)

    weights = np.zeros((len(anchor_cells), query_emb.shape[0]))
    scale = (2.0 / sd_weight) ** 2
    for c in range(query_emb.shape[0]):
        filled = 0
        for slot in range(idx.shape[1]):
            if filled >= k_weight:
                break
            for a in rows_for.get(int(idx[c, slot]), ()):
                if filled >= k_weight:
                    break
                weights[a, c] = 1.0 - np.exp(-dscaled[c, slot] * scores[a] / scale)
                filled += 1
    total = weights.sum(axis=0, keepdims=True)
    total[total == 0] = 1.0
    return weights / total
