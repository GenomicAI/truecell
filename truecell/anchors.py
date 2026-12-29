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
  4. **corrects** one dataset of a pair (the query) onto the other (the
     reference) by adding, to every query cell, a distance-weighted average of the anchor *correction vectors*
     ``expr_ref − expr_query`` — pulling matched populations on top of each
     other while leaving genuinely reference-only structure alone. The weights
     are found in a fresh PCA of the merged pair, not in the anchor space.

The output of :func:`integrate_data` is a merged object carrying an
``"integrated"`` assay whose ``data`` is the batch-corrected expression of the
anchor features — exactly what you then ``scale_data`` + ``run_pca`` on to get
an embedding that clusters by cell type rather than by batch.

By default anchors are found between every pair of datasets, and the datasets are
combined along Seurat's guide tree: the closest pair first, the smaller corrected
onto the larger, then that result with the next. With ``reference=`` anchors are
found between that dataset and each other one, and every other one is corrected
onto it. Seurat has both modes.
"""
from __future__ import annotations

import copy
import warnings
from collections.abc import Callable, Iterable, Sequence
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._layers import in_order, layer_names
from ._utils import name_list, row_blocks, stop_if_reordered
from .dimreduc import DimReduc

REDUCTIONS = ("cca", "rpca")
NORMALIZATION_METHODS = ("LogNormalize", "SCT")


# ----------------------------------------------------------------------
# Result container
# ----------------------------------------------------------------------


class IntegrationAnchors:
    """Anchors linking datasets to each other, or to a reference dataset.

    Slots
    -----
    - ``anchors`` — DataFrame with columns ``dataset1, cell1, dataset2,
      cell2, score``. ``dataset1`` is the reference, or without one the
      dataset that comes first in the list; each pair of datasets is
      listed once. The cell columns hold *within-dataset* 0-based row indices.
    - ``objects`` — the list of Truecell objects passed to
      :func:`find_integration_anchors` (order preserved).
    - ``reference`` — index into ``objects`` of the reference dataset, a list of them
      when there are several; ``None`` when every pair of datasets has anchors.
    - ``reduction`` — ``"cca"`` or ``"rpca"`` — how the shared space was built.
    - ``anchor_features`` — the features the anchors (and correction) run on.
    - ``dims`` — number of shared dimensions used.
    - ``dim_indices`` — which ones, 0-based (``range(dims)`` unless ``dims`` was given
      as indices).
    - ``weight_embeddings`` — ``{query_index: (n_query_cells × dims) array}`` — each
      query dataset's cells in the shared anchor space; without a
      reference, or with several, the keys are ``(dataset1, dataset2)``. Kept for
      inspection; :func:`integrate_data` does *not* weight with
      it, because Seurat weights in a fresh PCA of the merged
      pair instead.
    - ``normalization_method`` — ``"LogNormalize"``, or ``"SCT"`` for anchors between
      the residuals of SCTransformed objects.
    """

    __slots__ = (
        "anchors",
        "objects",
        "reference",
        "reduction",
        "anchor_features",
        "dims",
        "weight_embeddings",
        "normalization_method",
        "dim_indices",
        "_cells",
    )

    def __init__(
        self,
        anchors: pd.DataFrame,
        objects: list,
        reference: int | list[int] | None,
        reduction: str,
        anchor_features: list[str],
        dims: int,
        weight_embeddings: dict,
        normalization_method: str = "LogNormalize",
        dim_indices: Sequence[int] | None = None,
    ) -> None:
        self.anchors = anchors
        self.objects = objects
        self.reference = reference
        self.reduction = reduction
        self.anchor_features = name_list(anchor_features)
        self.dims = dims
        self.weight_embeddings = weight_embeddings
        self.normalization_method = normalization_method
        self.dim_indices = list(range(dims) if dim_indices is None else dim_indices)
        self._cells = [(f"object {i}", obj.meta_data.index) for i, obj in enumerate(objects)]

    def _check_cells(self) -> None:
        stop_if_reordered(getattr(self, "_cells", None), self.objects)

    def _references(self) -> list[int]:
        """The datasets the others are corrected onto: every one without a ``reference``."""
        if self.reference is None:
            return list(range(len(self.objects)))
        return self.reference if isinstance(self.reference, list) else [self.reference]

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


def _check_features(mats: list[np.ndarray]) -> np.ndarray:
    """Indices of the features ``CheckFeatures`` keeps, as ``RunCCA`` calls it.

    A feature that is 0 in every cell of either object is dropped: a gene the
    object does not express, once it is scaled on its own. That is 83 of the
    2,000 anchor features on the ifnb pair.

    ``integrate_layers`` takes the batches from one joint scale.data, where a
    gene that a batch does not express has another constant value there. Seurat
    drops a feature whose computed variance is exactly 0, and that of a constant
    is mostly about 1e-33: it keeps all 215 such genes on ifnb. Which ones it
    drops hangs on the last digits of the value, more often in a small batch
    (29 % of random constants over 60 cells, 0.4 % over 6,548). All are kept here.
    """
    ok = np.ones(mats[0].shape[0], dtype=bool)
    for mat in mats:
        ok &= (mat != 0).any(axis=1)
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

    ``AᵀB`` itself is never formed: it has an entry for every pair of cells. With
    ``Aᵀ = Q₁R₁`` and ``Bᵀ = Q₂R₂`` it is ``Q₁(R₁R₂ᵀ)Q₂ᵀ``, so its singular vectors are
    those of ``R₁R₂ᵀ``, at most features × features, turned by ``Q₁`` and ``Q₂``.
    That is exact, not an approximation.

    Returns the two L2-normalized halves plus the feature loadings
    (``ProjectDim(do.center = FALSE)``: scale.data ᐧ the *pre*-L2 embedding),
    which is what picks the genes the anchor filter runs on. With ``l2=False``
    the halves are the raw canonical vectors (Seurat's ``cca`` reduction rather
    than ``cca.l2``), for a caller that keeps a subset of the dimensions before
    normalizing, as ``FindTransferAnchors`` does.
    """
    from scipy.linalg import qr

    # Fortran-ordered, a QR runs in the memory of the matrix it is given.
    (q1, r1), (q2, r2) = (
        qr(np.asfortranarray(_standardize_cols(mat).T), mode="economic", overwrite_a=True)
        for mat in (A, B))
    U, _s, Vt = np.linalg.svd(r1 @ r2.T, full_matrices=False)
    d = min(dims, U.shape[1])
    ccv = np.vstack([q1 @ U[:, :d], q2 @ Vt[:d, :].T])
    del q1, q2
    # RunCCA forces each canonical vector's first entry positive. A whole-column
    # flip is distance-preserving, so this only matters for reproducing R's
    # signs, not for the anchors.
    flip = np.sign(ccv[0, :])
    flip[flip == 0] = 1.0
    ccv = ccv * flip
    n_a = A.shape[1]
    loadings = A @ ccv[:n_a] + B @ ccv[n_a:]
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


def _too_few_cells(names: Sequence[str], sizes: Sequence[int], k_anchor: int, k_score: int) -> str:
    """Which datasets are too small for the neighbours asked for, or ``""`` if none is.

    A cell's neighbours in its own dataset do not count the cell itself, so ``k`` of them
    need ``k + 1`` cells.
    """
    wanted = max(("k_score", k_score), ("k_anchor", k_anchor), key=lambda named: named[1])
    small = [(name, n) for name, n in zip(names, sizes) if n <= wanted[1]]
    if not small:
        return ""
    held = ", ".join(f"{name} has {n} cells" for name, n in small)
    return (f"Too few cells for {wanted[0]}={wanted[1]}: {held}. The anchors there are found and "
            f"scored on fewer neighbours than asked for, where Seurat stops. A {wanted[0]} below "
            f"{min(n for _, n in small)} uses the same number for every cell.")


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
    mat = _in_object_order(
        obj, "data", obj.get_assay().layer_data("data", features=list(features)))
    if sp.issparse(mat):
        return mat.toarray().astype(float, copy=False)
    return np.asarray(mat).astype(float)


def select_integration_features(
    objects: list,
    nfeatures: int = 2000,
    assay: str | list[str] | None = None,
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
    from .preprocessing import _consensus_features, find_variable_features

    assay = [assay] if isinstance(assay, str) else assay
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
        chosen = list(dict.fromkeys(name_list(anchor_features)))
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


def _check_prepared(objects, features: list[str]) -> None:
    """Stop unless every object's active assay is an SCTransform one with a residual of every
    anchor feature, as ``prep_sct_integration`` leaves it."""
    from .assay5 import _is_sct_assay

    for i, obj in enumerate(objects):
        assay = obj.get_assay()
        if not _is_sct_assay(assay):
            raise ValueError(
                f"Object {i}'s active assay ({obj.active_assay!r}) was not made by "
                "sctransform(), and normalization_method='SCT' needs residuals. Run "
                "sctransform() on each object, or use normalization_method='LogNormalize'.")
        held = set(assay.features("scale.data")) if "scale.data" in assay.layers else set()
        lacking = [f for f in features if f not in held]
        if lacking:
            raise ValueError(
                f"Object {i} has no residuals for {len(lacking)} of the {len(features)} anchor "
                f"features ({_named(lacking)}). Run prep_sct_integration(objects, "
                "anchor_features=...) first, with the same anchor features, and pass the "
                "objects it returns.")


def _pair_features(
    objects, features: list[str], pairs: list[tuple[int, int]], layer: str,
    stacklevel: int = 3,
) -> dict[tuple[int, int], list[str]]:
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

    shared = {}
    for a, b in pairs:
        shared[a, b] = [f for f in features if f in present[a] and f in present[b]]
        if not shared[a, b]:
            raise ValueError(
                f"None of the {len(features)} anchor features is in "
                f"{layers_of([a, b])} of both objects {a} and {b}."
                + _SCALE_HINT
            )
    dropped = [f for f in features if any(f not in set(v) for v in shared.values())]
    if dropped:
        warnings.warn(
            f"{len(dropped)} of the {len(features)} anchor features are not in "
            f"{layers_of(range(len(objects)))} of both objects of every pair and "
            f"are left out of those pairs ({_named(dropped)}).{_SCALE_HINT}",
            UserWarning,
            stacklevel=stacklevel,
        )
    return shared


def _rescaled_feature_matrix(obj, features: list[str]) -> np.ndarray:
    """The object's ``data`` on ``features``, scaled as ``ScaleData`` scales it.

    ``FindIntegrationAnchors(scale = TRUE)`` runs ``ScaleData(object,
    features = anchor.features)`` on each object first: every anchor feature
    centred and divided by its SD in that object, clipped above at 10. The
    object itself is left as it was; Seurat scales its own copies.
    """
    from .preprocessing import _scale_rows

    return _scale_rows(_data_matrix(obj, features))


def _references(reference, n: int) -> tuple[int | list[int] | None, list[int]]:
    """``reference`` in one form, and the datasets it names: all ``n`` for ``None``.

    As in Seurat the order and repeats do not count, and naming every dataset is naming none.
    """
    if reference is None:
        return None, list(range(n))
    given = [reference] if isinstance(reference, (int, np.integer)) else reference
    if isinstance(given, str) or not isinstance(given, Iterable) or not all(
            isinstance(i, (int, np.integer)) and not isinstance(i, bool) for i in given):
        raise TypeError(f"reference must be one index, a list of them or None, not {reference!r}.")
    wanted = sorted({int(i) for i in given})
    if not wanted:
        raise ValueError("reference is empty. None anchors every pair of objects.")
    for i in wanted:
        if not 0 <= i < n:
            raise IndexError(f"reference index {i} out of range.")
    if len(wanted) == n:
        return None, wanted
    return (wanted[0] if len(wanted) == 1 else wanted), wanted


def _dim_indices(dims: int | Iterable[int]) -> list[int]:
    """0-based dimensions from a number of them, or from the list itself."""
    if isinstance(dims, (int, np.integer)):
        if dims < 1:
            raise ValueError(f"dims must be at least 1, got {dims}.")
        return list(range(int(dims)))
    out = list(dict.fromkeys(int(d) for d in dims))
    if not out or min(out) < 0:
        raise ValueError("dims must be a positive number or 0-based dimensions.")
    return out


def _on_assays(objects: list, assay: str | Sequence[str] | None) -> list:
    """The objects with ``assay`` (one for all, or one each) as the active one.

    Shallow copies: the caller's objects keep their active assay.
    """
    if assay is None:
        return objects
    names = [assay] * len(objects) if isinstance(assay, str) else list(assay)
    if len(names) != len(objects):
        raise ValueError(f"assay names {len(names)} assays for {len(objects)} objects: give one "
                         "for each, or one name for all.")
    views = []
    for i, (obj, name) in enumerate(zip(objects, names)):
        if name not in obj.assays:
            raise KeyError(f"Object {i} has no assay {name!r}; it has {list(obj.assays)}.")
        views.append(copy.copy(obj))
        views[-1].active_assay = name
    return views


def _own_pca(obj, index: int, dims: int) -> tuple[np.ndarray, pd.DataFrame]:
    """``(cells × PCs, features × PCs)`` of the object's ``pca``, cells in its order."""
    if "pca" not in obj.reductions:
        raise KeyError(
            f"Object {index} has no 'pca' reduction, which reduction=\"rpca\" projects the "
            "other objects into. Run run_pca() on every object first."
        )
    dr = obj.reductions["pca"]
    emb = np.asarray(dr.cell_embeddings, dtype=float)
    loadings, names = dr.feature_loadings, dr.features(projected=False)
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
    dims: int | Sequence[int] = 30,
    k_anchor: int = 5,
    k_filter: int = 200,
    k_score: int = 30,
    reference: int | Sequence[int] | None = None,
    layer: str = "scale.data",
    seed: int = 42,
    scale: bool = True,
    normalization_method: str = "LogNormalize",
    l2_norm: bool = True,
    max_features: int = 200,
    assay: str | Sequence[str] | None = None,
) -> IntegrationAnchors:
    """Find anchors between datasets (Seurat's ``FindIntegrationAnchors``).

    Mirrors ``FindIntegrationAnchors(object.list, reduction = "cca")``. Anchors
    are mutual nearest neighbours in a shared CCA (or reciprocal-PCA) space,
    scored by neighbourhood consistency and filtered against the original
    expression space.

    By default every pair of datasets gets anchors, and :func:`integrate_data`
    combines the datasets pair by pair, the closest first. With many datasets
    that is many pairs: ``reference=`` anchors each of the others to one dataset
    alone, and corrects them onto it. With several references, the references are
    anchored to each other too: :func:`integrate_data` combines them first, and then
    corrects each of the others onto the result.

    With ``scale=True`` (the default, as in Seurat) each object's ``data`` is
    scaled on the anchor features first, as ``ScaleData`` would, whatever its
    ``scale.data`` holds: after the usual per-object workflow each object has
    scaled only its own variable features. The objects are not changed.

    With ``normalization_method="SCT"`` the anchors, and their filter, are found on the
    Pearson residuals of objects that went through :func:`~truecell.sctransform` and
    then :func:`~truecell.prep_sct_integration`, which shows the steps. ``scale`` is not
    used then. Without it, such an assay is refused, and ``scale=False`` runs on it with an
    anchor filter that reads ``data`` instead of the residuals.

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
    anchor_features : the features to integrate on, or how many to choose with
                      :func:`select_integration_features`. 2000 by default, as
                      Seurat's ``anchor.features``; ``None`` means the default.
    reduction       : ``"cca"`` or ``"rpca"``.
    dims            : how many shared dimensions to use, or which ones (0-based, so
                      ``range(30)`` is R's ``1:30``). A list can leave out a dimension that
                      follows a technical effect. With ``"rpca"``, every object's ``pca``
                      needs all of them.
    k_anchor        : neighbours for the mutual-nearest-neighbour search.
    k_filter        : neighbourhood size for the feature-space anchor filter
                      (set to 0 or None to skip filtering). CCA only.
    k_score         : neighbourhood size for anchor scoring. A dataset with no more
                      cells than this (or than ``k_anchor``) is named in a warning: it is
                      scored on the neighbours it has. Seurat stops there.
    reference       : index in ``objects`` (0-based) of the dataset to anchor every
                      other one to, or a list of several. ``None`` (the default,
                      Seurat's ``NULL``) anchors every pair, and so does a list of
                      every dataset.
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
    normalization_method : ``"LogNormalize"`` or ``"SCT"`` (above). ``"SCT"`` needs the
                      anchor features by name.
    l2_norm         : L2-normalise each cell's shared dimensions before the neighbour
                      search (Seurat's ``l2.norm``). With ``"rpca"`` it also switches the
                      division of each dimension by its SD on and off, as in Seurat.
    max_features    : most genes the anchor filter uses (Seurat's ``max.features``). CCA
                      only.
    assay           : the assay to integrate: one name for every object, or one for each
                      (Seurat's ``assay``, which takes one for each). Default: each
                      object's active assay. The objects in the result have it as their
                      active assay; the ones passed in stay as they are.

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
    reference, references = _references(reference, len(objects))
    # Seurat's order: every earlier object with the second, with the third, ... A pair needs a
    # reference, which comes first in it; of two references, the earlier does.
    pairs_of = [(a, b) if a in references else (b, a)
                for b in range(len(objects)) for a in range(b)
                if a in references or b in references]
    objects = _on_assays(objects, assay)
    # Every dimension up to the last one asked for is computed; `use` picks from them.
    use = _dim_indices(dims)
    given = not isinstance(dims, (int, np.integer))
    dims = max(use) + 1

    if normalization_method not in NORMALIZATION_METHODS:
        raise ValueError(f"normalization_method must be one of "
                         f"{', '.join(NORMALIZATION_METHODS)}, not {normalization_method!r}.")
    sct_route = normalization_method == "SCT"
    if sct_route:
        if anchor_features is None or isinstance(anchor_features, (int, np.integer)):
            raise ValueError(
                "normalization_method='SCT' needs the anchor features by name: "
                "select_integration_features(objects), then prep_sct_integration(objects, "
                "anchor_features=...), then this function with the same features.")
        anchor_features = list(dict.fromkeys(name_list(anchor_features)))
        _check_prepared(objects, anchor_features)
        scale, layer = False, "scale.data"

    if scale:
        from .assay5 import _is_sct_assay

        sct = [i for i, obj in enumerate(objects)
               if _is_sct_assay(obj.get_assay())]
        if sct:
            raise ValueError(
                f"Object {sct[0]}'s active assay ({objects[sct[0]].active_assay!r}) "
                "is an SCTransform assay. scale=True scales its 'data' as "
                "log-normalised expression. Pass normalization_method='SCT', after "
                "prep_sct_integration(), or integrate an assay normalised with "
                "normalize_data()."
            )
    n_cells = [len(obj.cell_names()) for obj in objects]
    few = _too_few_cells([f"object {i}" for i in range(len(objects))], n_cells, k_anchor, k_score)
    if few:
        warnings.warn(few, UserWarning, stacklevel=2)
    features = _integration_features(objects, anchor_features)
    pcas: list[tuple[np.ndarray, pd.DataFrame]] = []
    pair_features: dict[tuple[int, int], list[str]] = {}
    if reduction == "rpca":
        pcas = [_own_pca(obj, i, dims) for i, obj in enumerate(objects)]
    elif scale:
        pair_features = dict.fromkeys(pairs_of, features)
    else:
        pair_features = _pair_features(objects, features, pairs_of, layer)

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
    weight_embeddings: dict = {}
    if reduction == "rpca":
        used_dims = dims
    else:
        used_dims = min(dims, min(n_cells[i] for i in references) - 1,
                        min(len(f) for f in pair_features.values()))

    for ref, d in pairs_of:
        n_ref = n_cells[ref]
        if reduction == "cca":
            pair_feats = pair_features[ref, d]
            ref_raw = scaled(ref, pair_feats)
            query_raw = scaled(d, pair_feats)
            used = min(dims, n_ref - 1, len(pair_feats), query_raw.shape[1] - 1)
            # CheckFeatures: RunCCA drops anchor features that are constant in
            # either object before standardizing, so the CCA and its loadings
            # live on this subset.
            keep = _check_features([ref_raw, query_raw])
            if not len(keep):
                raise ValueError(
                    f"None of the {len(pair_feats)} anchor features varies among the cells of "
                    f"both object {ref} and object {d}, so there is nothing to find anchors "
                    "with. Pass other anchor_features=.")
            # A cell's length is over every canonical vector up to the last one asked for;
            # only then are the ones asked for taken.
            emb_ref, emb_query, loadings = _cca(ref_raw[keep], query_raw[keep], used, l2=l2_norm)
            if given and dims > emb_ref.shape[1]:
                raise ValueError(
                    f"dims asks for dimension {dims - 1} (0-based), but the CCA of objects {ref} "
                    f"and {d} has {emb_ref.shape[1]}.")
            columns = [c for c in use if c < emb_ref.shape[1]]
            emb_ref, emb_query, loadings = (x[:, columns] for x in (emb_ref, emb_query, loadings))
            nbrs = _neighbor_sets(emb_ref, emb_query, max(k_anchor, k_score))
            pairs = _anchors_in_list_order(nbrs, k_anchor, ref < d)
            filter_feats = [pair_feats[keep[t]]
                            for t in _top_dim_features(loadings, max_features=max_features)]
            weight_emb = emb_query
        else:  # rpca — reciprocal PCA projections (Seurat's ReciprocalProject)
            emb_ref, load_ref = pcas[ref]
            emb_query, load_query = pcas[d]
            # Each object in its own unnormalized PCA — Seurat's plain "pca"
            # reduction, which is what the within-dataset neighbour tables use.
            own_ref, own_query = emb_ref[:, use], emb_query[:, use]

            # Seurat forms each reciprocal space as the stacked [ref; query] and,
            # with l2.norm=TRUE (its default), standardizes every dimension by its
            # SD over the whole stack before L2-normalizing each cell. Skipping
            # that let PC1's dominant variance swamp the neighbour search, so the
            # mutual pairs were wrong — RPCA under-integrated ifnb 4x (batch-mix
            # 0.22 vs Seurat's 0.91). ReciprocalProject is not told `dims`, so a
            # cell's length is over every PC the object has; only then are the
            # leading `dims` taken.
            shared = [f for f in features if f in load_ref.index and f in load_query.index]
            ref_space = np.vstack([emb_ref, project(d, shared, load_ref)])
            query_space = np.vstack([project(ref, shared, load_query), emb_query])
            if l2_norm:
                ref_space = _standardize_and_l2(ref_space)
                query_space = _standardize_and_l2(query_space)
            ref_space, query_space = ref_space[:, use], query_space[:, use]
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
            pairs = _anchors_in_list_order(nbrs, k_anchor, ref < d)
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
            # FindIntegrationAnchors sets slot <- "scale.data" for SCT.
            values = scaled if sct_route else (lambda i, f: _data_matrix(objects[i], f))
            ref_data, query_data = values(ref, filter_feats), values(d, filter_feats)
            if ref < d:
                pairs = _filter_anchors(pairs, ref_data, query_data, k_filter)
            else:
                turned = _filter_anchors(
                    [(j, i) for i, j in pairs], query_data, ref_data, k_filter
                )
                pairs = [(i, j) for j, i in turned]
        scores = _score_anchors(pairs, nbrs, n_ref, k_score)

        weight_embeddings[d if isinstance(reference, int) else (ref, d)] = weight_emb
        for (i, j), s in zip(pairs, scores):
            rows.append((ref, int(i), d, int(j), float(s)))

    anchors = pd.DataFrame(
        rows, columns=["dataset1", "cell1", "dataset2", "cell2", "score"]
    )
    return IntegrationAnchors(
        anchors=anchors,
        objects=objects,
        reference=reference,
        reduction=reduction,
        anchor_features=features,
        dims=sum(d < used_dims for d in use),
        weight_embeddings=weight_embeddings,
        normalization_method=normalization_method,
        dim_indices=[d for d in use if d < used_dims],
    )


def integrate_data(
    anchors: IntegrationAnchors,
    new_assay: str = "integrated",
    k_weight: int = 100,
    sd_weight: float = 1.0,
    add_cell_ids: Optional[list[str]] = None,
    seed: int = 42,
    sample_tree: Sequence[Sequence[int]] | None = None,
    preserve_order: bool = False,
    normalization_method: str | None = None,
    features_to_integrate: list[str] | None = None,
    dims: int | Sequence[int] | None = None,
    weight_reduction=None,
) -> "object":
    """Batch-correct datasets onto each other (Seurat's ``IntegrateData``).

    Mirrors ``IntegrateData(anchors)``. Each cell of the dataset being corrected
    is moved by a distance-weighted sum of anchor correction vectors
    (``expr_ref − expr_query``); the other dataset is left unchanged. The corrected
    expression of the anchor features is stored as the ``data`` layer of a new
    ``"integrated"`` assay on a merged object, which becomes the active assay.

    Anchors found with a ``reference`` correct every other dataset onto it, and with
    several, onto the references combined.
    Without one the datasets are combined in Seurat's order: the pair with the
    most anchors for the cells of its smaller dataset comes first, the smaller
    of the two is corrected onto the larger, and the result counts as one
    dataset from then on.

    Downstream: ``scale_data`` + ``run_pca`` on the integrated assay yields an
    embedding that clusters by cell type rather than by batch.

    Anchors found with ``normalization_method="SCT"`` correct the residuals instead, and
    the weights come from a PCA of residuals that are centred and not scaled. The new
    assay holds them as ``data`` and, centred, as ``scale.data``, so ``run_pca`` comes next
    and ``scale_data`` must not. As in Seurat it carries the SCTransform model of the
    dataset the others were corrected onto.

    Parameters
    ----------
    anchors      : an :class:`IntegrationAnchors` from
                   :func:`find_integration_anchors`.
    new_assay    : name for the corrected assay (default ``"integrated"``).
    k_weight     : anchors used to weight each query cell's correction, at least 2.
                   Counts anchors, not anchor cells — see :func:`_anchor_weights`.
    sd_weight    : bandwidth of the anchor kernel; enters as ``(2/sd_weight)²``.
    add_cell_ids : optional per-object prefixes for the merged cell names.
    seed         : random seed for the per-pair weight PCA.
    sample_tree  : the order to combine the datasets in, for anchors found without
                   a ``reference``: one row of two numbers for each step, as in
                   Seurat's ``sample.tree`` and R's ``hclust(...)$merge``. −1 is
                   the first dataset, 1 the result of the first step:
                   ``[[-2, -3], [1, -1]]`` combines the second and third datasets,
                   then the first with those. ``None`` works it out from the anchors.
    preserve_order : correct the second of each pair onto the first, whichever is
                   larger (Seurat's ``preserve.order``).
    normalization_method : ``None`` (default) uses the anchors'. Seurat's default is
                   ``"LogNormalize"`` whatever the anchors were found with, which
                   corrects the ``data`` layer.
    features_to_integrate : the genes to correct (Seurat's ``features.to.integrate``), by
                   default the anchor features. The anchors and the weights stay as they
                   are, so a gene's values do not depend on which others are named. Genes
                   that some object lacks are left out, with a warning. With ``"SCT"``,
                   residuals the objects lack are computed, as
                   :func:`~truecell.get_residual` does.
    dims         : how many dimensions of the weight PCA to use, or which ones (0-based). By
                   default all of them up to the last one the anchors used; Seurat's
                   default is ``1:30`` whatever the anchors used.
    weight_reduction : a :class:`DimReduc` to measure the distances between a cell and the
                   anchors in, instead of that PCA; it needs every cell that is corrected.
                   Or the name of a reduction every object has, or a list with a name or a
                   ``DimReduc`` for each object. All its dimensions count, as in Seurat.

    Returns
    -------
    Truecell
        A merged object carrying the ``new_assay`` assay (active) alongside the
        original assay.
    """
    from .assay import Assay

    if normalization_method is None:
        normalization_method = getattr(anchors, "normalization_method", "LogNormalize")
    elif normalization_method not in NORMALIZATION_METHODS:
        raise ValueError(f"normalization_method must be one of "
                         f"{', '.join(NORMALIZATION_METHODS)}, not {normalization_method!r}.")
    sct = normalization_method == "SCT"
    anchors._check_cells()
    objects = anchors.objects
    features = anchors.anchor_features
    if dims is not None and weight_reduction is not None:
        raise ValueError("dims picks dimensions of the PCA that weight_reduction replaces. Pass "
                         "one of the two: all dimensions of a weight_reduction are used.")
    # Anchors read from a file of an older truecell have no dim_indices.
    found_in = getattr(anchors, "dim_indices", None) or range(anchors.dims)
    weight_dims = list(range(max(found_in) + 1)) if dims is None else _dim_indices(dims)
    placed = _weight_reductions(weight_reduction, objects)

    if sct:
        _check_prepared(objects, features)
    wanted = _features_to_integrate(objects, features, features_to_integrate)
    # The anchor features are corrected too, whether wanted or not: the next step of a
    # combination finds its weights on them.
    corrected = list(dict.fromkeys([*features, *wanted]))
    if sct and len(corrected) > len(features):
        objects = _with_residuals(objects, corrected)

    order = _cell_order(anchors)
    ids = None
    if add_cell_ids is not None:
        add_cell_ids = [add_cell_ids] if isinstance(add_cell_ids, str) else add_cell_ids
        if len(add_cell_ids) != len(objects):
            raise ValueError(f"add_cell_ids has {len(add_cell_ids)} entries for {len(objects)} "
                             "objects: give one for each.")
        ids = [add_cell_ids[d] for d in order]
    # One matrix with the cells of every object, in the merged order, corrected in place.
    # Column by column in memory, as a sparse layer comes: the sums over a gene's cells
    # then run in the same order whichever way the parts were put together.
    columns = _columns_of(order, [len(obj.cell_names()) for obj in objects])
    integrated = np.empty((len(corrected), sum(len(obj.cell_names()) for obj in objects)),
                          order="F")
    for d, obj in enumerate(objects):
        integrated[:, columns[d]] = (_anchor_feature_matrix(obj, corrected, "scale.data") if sct
                                     else _data_matrix(obj, corrected))

    def weight_space(first: list[int], second: list[int]) -> np.ndarray:
        if placed is not None:
            return placed(second)
        # The weights live in a PCA of *this pair*, not in the anchor space.
        # RunIntegration merges the reference and query, re-scales on the anchor
        # features and runs a fresh PCA, and FindWeights searches there. Reusing
        # the CCA embedding instead measures distances in a space built to make
        # the batches overlap, which is not the same neighbourhood.
        pair = np.hstack([integrated[:len(features), columns[d]] for d in first + second])
        return _pair_weight_embedding(
            pair, sum(len(objects[d].cell_names()) for d in first), weight_dims, seed,
            scale=not sct, capped=dims is None)

    onto = _correct_in_place(anchors, integrated, columns, weight_space, k_weight, sd_weight,
                             sample_tree, preserve_order)
    if wanted != corrected:
        row = {f: i for i, f in enumerate(corrected)}
        integrated = integrated[[row[f] for f in wanted]]
    variable = [f for f in features if f in set(wanted)]
    merged = anchors.objects[order[0]].merge([anchors.objects[d] for d in order[1:]],
                                             add_cell_ids=ids)

    cell_names = merged.cell_names()

    if sct:
        merged.assays[new_assay] = _integrated_residuals(
            integrated, wanted, list(cell_names), objects[onto],
            cell_names[columns[onto]], variable)
        merged.active_assay = new_assay
        return merged
    integrated_assay = Assay(
        data=integrated,
        feature_names=wanted,
        cell_names=list(cell_names),
        var_features=variable,
    )
    merged.assays[new_assay] = integrated_assay
    merged.active_assay = new_assay
    return merged


def _columns_of(order: list[int], sizes: list[int]) -> list[slice]:
    """Where each dataset's cells stand in a matrix with the datasets in ``order``."""
    ends = dict(zip(order, np.cumsum([sizes[d] for d in order]).tolist()))
    return [slice(ends[d] - size, ends[d]) for d, size in enumerate(sizes)]


def _cell_order(anchors: IntegrationAnchors) -> list[int]:
    """The datasets in the order of the result's cells: the list's, after a single reference."""
    order = list(range(len(anchors.objects)))
    if isinstance(anchors.reference, (int, np.integer)):
        order.insert(0, order.pop(anchors.reference))
    return order


def _features_to_integrate(objects, features: list[str], asked) -> list[str]:
    """The genes to correct: ``asked``, less those some object lacks."""
    if asked is None:
        return list(features)
    asked = list(dict.fromkeys(name_list(asked)))
    present = set.intersection(*(set(obj.get_assay().features()) for obj in objects))
    kept = [f for f in asked if f in present]
    if not kept:
        raise ValueError(f"None of the {len(asked)} features_to_integrate is a feature of every "
                         "object.")
    if len(kept) < len(asked):
        dropped = [f for f in asked if f not in present]
        warnings.warn(f"{len(dropped)} of the {len(asked)} features_to_integrate are not features "
                      f"of every object and are left out ({_named(dropped)}).",
                      UserWarning, stacklevel=3)
    return kept


def _with_residuals(objects, features: list[str]) -> list:
    """The objects with a residual of each of ``features``; the caller's are not changed."""
    from .sct_residuals import get_residual

    out = []
    for i, obj in enumerate(objects):
        held = set(obj.get_assay().features("scale.data"))
        lacking = [f for f in features if f not in held]
        if lacking:
            view = copy.copy(obj)
            view.assays = {**obj.assays, obj.active_assay: copy.deepcopy(obj.get_assay())}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)    # the error below says it
                obj = get_residual(view, lacking)
            held = set(obj.get_assay().features("scale.data"))
            lacking = [f for f in lacking if f not in held]
        if lacking:
            raise ValueError(
                f"Object {i} has no residuals for {len(lacking)} of the features_to_integrate, "
                f"and they could not be computed ({_named(lacking)}). Leave them out.")
        out.append(obj)
    return out


def _weight_reductions(weight_reduction, objects) -> Callable[[list[int]], np.ndarray] | None:
    """What gives the cells of some datasets in ``weight_reduction``, dataset by dataset.

    ``None`` without one. Seurat reads the second entry of its list for every step, and stops
    unless that has the cells being corrected; here each dataset has its own entry.
    """
    if weight_reduction is None:
        return None
    if isinstance(weight_reduction, (str, DimReduc)):
        entries = [weight_reduction] * len(objects)
    else:
        entries = list(weight_reduction)
        if len(entries) != len(objects):
            raise ValueError(f"weight_reduction has {len(entries)} entries for {len(objects)} "
                             "objects: give one for each, or one for all.")
    for i, (entry, obj) in enumerate(zip(entries, objects)):
        if isinstance(entry, str) and entry not in obj.reductions:
            raise KeyError(f"weight_reduction {entry!r} is not a reduction of object {i}, which "
                           f"has {list(obj.reductions)}.")
        if entry is not None and not isinstance(entry, (str, DimReduc)):
            raise TypeError("weight_reduction takes the name of a reduction or a DimReduc, not "
                            f"{type(entry).__name__}.")
    if isinstance(weight_reduction, DimReduc):
        names = [c for obj in objects for c in obj.cell_names()]
        if len(set(names)) < len(names):
            raise ValueError("Some cell names are in more than one object, so weight_reduction "
                             "cannot say which cell is meant. Pass a list with one for each.")

    def coordinates(datasets: list[int]) -> np.ndarray:
        """The cells of ``datasets``, one after the other (cells × dimensions)."""
        if len({id(e) for e in (entries[d] for d in datasets)}) > 1 or (
                len(datasets) > 1 and isinstance(entries[datasets[0]], str)):
            raise ValueError(
                f"This step corrects objects {datasets} together, and each has a "
                "weight_reduction of its own, whose dimensions do not compare. Pass one "
                "DimReduc with the cells of all of them.")
        entry, blocks = entries[datasets[0]], []
        for d in datasets:
            dr = objects[d].reductions[entry] if isinstance(entry, str) else entry
            if dr is None:
                raise ValueError(f"Object {d} is corrected, and its weight_reduction is None.")
            row = {c: i for i, c in enumerate(dr.cells())}
            missing = [c for c in objects[d].cell_names() if c not in row]
            if missing:
                raise ValueError(f"weight_reduction lacks {len(missing)} of the cells of object "
                                 f"{d}, which is corrected (first: {missing[0]!r}).")
            blocks.append(np.asarray(dr.cell_embeddings, dtype=float)[
                [row[c] for c in objects[d].cell_names()]])
        return np.vstack(blocks)

    return coordinates


def _integrated_residuals(values, features: list[str], cells: list[str], onto, onto_cells,
                          variable: list[str]):
    """The assay ``IntegrateData`` makes of corrected residuals: them as ``data``, centred
    as ``scale.data``, and the model of ``onto``, the dataset the others were moved to."""
    from .assay5 import Assay5, _rename_model_cells
    from .preprocessing import _scale_rows

    source = onto.get_assay()
    models = list((source.misc.get("SCTModel.list") or {}).values())
    assay = Assay5(
        layers={"data": values, "scale.data": _scale_rows(values, do_scale=False)},
        feature_names=features, cell_names=cells, assay_orig=source.assay_orig,
        # Mapping onto this assay needs one model; a dataset with several has no one to give.
        misc={"SCTModel.list": {"refmodel": _rename_model_cells(
            models[0], dict(zip(onto.cell_names(), onto_cells)))}} if len(models) == 1 else {})
    assay.variable_features = variable
    assay._scaled_features = features
    return assay


def integrate_embeddings(
    anchors: IntegrationAnchors,
    reduction,
    new_reduction: str = "integrated_dr",
    dims_to_integrate: Optional[list[int]] = None,
    k_weight: int = 100,
    sd_weight: float = 1.0,
    sample_tree: Sequence[Sequence[int]] | None = None,
    preserve_order: bool = False,
    weight_reduction=None,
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
    k_weight          : anchors used to weight each query cell's correction, at
                        least 2.
    sd_weight         : bandwidth of the anchor kernel; enters as ``(2/sd)²``.
    sample_tree, preserve_order : the order to combine the datasets in, as in
                        :func:`integrate_data`.
    weight_reduction  : what to measure the distances between a cell and the anchors in,
                        as in :func:`integrate_data`. Default: ``reduction`` itself.

    Returns
    -------
    DimReduc
        The corrected embedding, cells in merged order (the reference's first,
        if the anchors have a single one).
    """
    anchors._check_cells()
    objects = anchors.objects
    placed = _weight_reductions(weight_reduction, objects)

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

    order = _cell_order(anchors)
    cells = [c for d in order for c in objects[d].cell_names()]
    columns = _columns_of(order, [len(obj.cell_names()) for obj in objects])
    # dims × cells, Seurat's drtointegrate, in a matrix of its own to correct in place.
    values = np.array(emb[[pos[c] for c in cells]][:, dims].T, dtype=float, order="C")

    def weight_space(first: list[int], second: list[int]) -> np.ndarray:
        if placed is not None:
            return placed(second)
        return np.hstack([values[:, columns[d]] for d in second]).T

    _correct_in_place(anchors, values, columns, weight_space, k_weight, sd_weight, sample_tree,
                      preserve_order)
    corrected = values.T  # cells × dims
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
        feature_names=(reduction.features(projected=False) if loadings is not None else None),
    )


def _sample_tree(anchors: IntegrationAnchors, sizes: list[int]) -> list[tuple[int, int]]:
    """The order Seurat combines the datasets, or the references, in (``BuildSampleTree``).

    Two datasets are as close as the number of anchors between them over the
    cells of the smaller (``CountAnchors``). Complete-linkage clustering of the
    inverse gives the steps, written as ``hclust`` writes its ``merge``. It joins
    the first of equally close pairs, which SciPy's ``linkage`` does not always.
    """
    datasets = list(range(len(sizes))) if anchors.reference is None else anchors._references()
    n = len(datasets)
    apart = np.full((n, n), np.inf)
    counts = anchors.anchors.groupby(["dataset1", "dataset2"]).size()
    for j, b in enumerate(datasets):
        for i, a in enumerate(datasets[:j]):
            count = counts.get((a, b), 0)
            if not count:
                raise ValueError(
                    f"There are no anchors between objects {a} and {b}, so the order to "
                    "combine the objects in cannot be worked out. Pass `sample_tree`, or "
                    "find the anchors with one `reference`."
                )
            apart[i, j] = 1 / (count / min(sizes[a], sizes[b]))
    label = [-(d + 1) for d in datasets]
    steps: list[tuple[int, int]] = []
    for step in range(1, n):
        a, b = divmod(int(np.argmin(apart)), n)
        # A dataset comes before the result of a step; of two datasets, and of
        # two results, the earlier comes first.
        first, second = sorted((label[a], label[b]), key=lambda k: (k > 0, abs(k)))
        steps.append((first, second))
        label[a] = step
        for other in range(n):
            if other not in (a, b):
                to_a, to_b = tuple(sorted((a, other))), tuple(sorted((b, other)))
                apart[to_a] = max(apart[to_a], apart[to_b])
        apart[b, :] = apart[:, b] = np.inf
    return steps


def _checked_tree(sample_tree, datasets: list[int]) -> list[tuple[int, int]]:
    """A caller's ``sample_tree``, if it combines all of ``datasets`` into one."""
    n = len(datasets)
    tree = np.asarray(sample_tree)
    if tree.shape != (n - 1, 2) or not np.array_equal(tree, tree.astype(int)):
        raise ValueError(
            f"sample_tree must be {n - 1} row(s) of two whole numbers for {n} objects "
            "to combine."
        )
    steps = [(int(a), int(b)) for a, b in tree]
    left = {-(d + 1) for d in datasets}
    for step, (a, b) in enumerate(steps, 1):
        if a == b or a not in left or b not in left:
            raise ValueError(
                f"Step {step} of sample_tree combines {a} and {b}, but only "
                f"{sorted(left)} are there to combine: "
                + (f"-1 to -{n} are the objects" if datasets == list(range(n)) else
                   f"{', '.join(str(-(d + 1)) for d in datasets)} are the references")
                + ", and a positive number is the result of that step."
            )
        left = left - {a, b} | {step}
    return steps


def _correct_in_place(
    anchors: IntegrationAnchors,
    values: np.ndarray,
    columns: list[slice],
    weight_space: Callable[[list[int], list[int]], np.ndarray],
    k_weight: int,
    sd_weight: float,
    sample_tree,
    preserve_order: bool,
) -> int:
    """Correct ``values`` (rows × all cells) where they are (``PairwiseIntegrateReference``).
    Returns the one dataset that was not moved.

    ``columns`` says where each dataset's cells stand. The references are combined pair by
    pair, all datasets without a ``reference``. Then each of the others is corrected onto
    them (``MapQueryData``).

    ``weight_space(first, second)`` gives the cells of the datasets ``second``, one dataset
    after the other, in the space their distances to the anchor cells are measured in
    (cells × dimensions), for a step that moves them onto the datasets ``first``.
    """
    table = anchors.anchors
    references = anchors._references()
    start = np.array([its.start for its in columns])
    sizes = [its.stop - its.start for its in columns]

    def column(dataset: pd.Series, cell: pd.Series) -> np.ndarray:
        return start[dataset.to_numpy()] + cell.to_numpy()

    def correct(first, second, left, right, scores):
        """Move the datasets ``second`` onto ``first``. ``left`` and ``right`` are the
        columns of each anchor's two cells."""
        ends = np.cumsum([0] + [sizes[d] for d in second])
        among = np.empty(values.shape[1], dtype=int)     # a column's place among second's cells
        for d, at in zip(second, ends):
            among[columns[d]] = np.arange(at, at + sizes[d])
        weights = _anchor_weights(weight_space(first, second), among[right], scores,
                                  k_weight, sd_weight).T  # cells × anchors
        for rows in row_blocks(len(values)):
            part = values[rows]
            shift = weights @ (part[:, left] - part[:, right]).T
            for d, at in zip(second, ends):
                part[:, columns[d]] += shift[at:at + sizes[d]].T

    def onto_references():
        """Each dataset that is no reference, corrected onto the references."""
        for d in range(len(columns)):
            pair = table[table["dataset2"] == d]
            if d in references or len(pair) == 0:
                continue  # No anchors to this dataset — leave it uncorrected.
            correct(references, [d], column(pair["dataset1"], pair["cell1"]),
                    column(pair["dataset2"], pair["cell2"]), pair["score"].to_numpy())

    if len(references) == 1:
        if sample_tree is not None or preserve_order:
            raise ValueError(
                "sample_tree and preserve_order say how to combine the objects when every "
                "pair has anchors; these anchors were found with one reference."
            )
        onto_references()
        return references[0]

    steps = (_sample_tree(anchors, sizes) if sample_tree is None
             else _checked_tree(sample_tree, references))
    # What is left to combine: the datasets in it.
    members = {-(d + 1): [d] for d in references}

    for step, (a, b) in enumerate(steps, 1):
        first, second = members.pop(a), members.pop(b)
        if not preserve_order and sum(sizes[d] for d in second) > sum(sizes[d] for d in first):
            first, second = second, first
        # Seurat's table lists every anchor from both sides, all rows from the
        # earlier dataset's side first.
        there = table[table["dataset1"].isin(first) & table["dataset2"].isin(second)]
        back = table[table["dataset1"].isin(second) & table["dataset2"].isin(first)]
        if len(there) + len(back) == 0:
            raise ValueError(
                f"There are no anchors between objects {first} and {second}, which step "
                f"{step} combines."
            )
        correct(first, second,
                np.r_[column(there["dataset1"], there["cell1"]),
                      column(back["dataset2"], back["cell2"])],
                np.r_[column(there["dataset2"], there["cell2"]),
                      column(back["dataset1"], back["cell1"])],
                np.r_[there["score"].to_numpy(), back["score"].to_numpy()])
        members[step] = first + second

    (datasets,) = members.values()
    onto_references()
    return datasets[0]


def _pair_weight_embedding(
    pair: np.ndarray, n_ref: int, dims: list[int], seed: int,
    scale: bool = True, capped: bool = True,
) -> np.ndarray:
    """The query half of ``RunIntegration``'s weight PCA (cells × ``dims``).

    Seurat merges the reference and query, re-runs ``ScaleData`` over the pair
    on the anchor features, runs a PCA of ``max(dims)`` components and hands
    *that* to ``FindWeights``. ``pair`` is features × cells, the ``n_ref`` cells of the
    reference first, and is overwritten. Residuals are only
    centred (``scale=False``). Dimensions the pair does not have are left out if
    ``capped``, and an error if not.
    """
    from .preprocessing import _scale_rows
    from .reduction import _truncated_svd

    scaled = _scale_rows(pair, do_scale=scale, out=pair).T
    available = min(scaled.shape) - 1
    if not capped and max(dims) >= available:
        raise ValueError(f"dims asks for dimension {max(dims)} (0-based), but the weight PCA of "
                         f"this step has {available}: {scaled.shape[1]} genes and "
                         f"{scaled.shape[0]} cells.")
    u, d, _ = _truncated_svd(scaled, min(max(dims) + 1, available), seed)
    return (u * d)[n_ref:, [k for k in dims if k < available]]


def _anchor_weights(
    query_emb: np.ndarray,
    anchor_cells: np.ndarray,
    scores: np.ndarray,
    k_weight: int,
    sd_weight: float,
) -> sp.csc_matrix:
    """``FindWeights`` / ``FindWeightsC``: an (n_anchor × n_query) column-stochastic matrix.

    Sparse: a cell has at most ``k_weight`` anchors with a weight, of the thousands there are.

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

    # The kernel is 0 at the furthest of the k_weight neighbours, so with one every
    # weight is 0. Seurat's weights are then NaN.
    if k_weight < 2:
        raise ValueError(
            f"k_weight must be at least 2, not {k_weight}: distances are measured "
            "against the furthest of the k_weight anchors, so one anchor alone has "
            "weight 0."
        )
    if len(anchor_cells) < 2:
        raise ValueError(f"Only {len(anchor_cells)} anchor was found, and weights need two or more. "
                         "Raise k_anchor to find more.")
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

    # Each unique anchor cell's anchors, in the order of the list.
    by_cell = np.argsort(src, kind="stable")
    held = np.bincount(src)
    first = np.cumsum(held) - held
    # Walking a cell's neighbours outwards: how many of each one's anchors still fit.
    offered = held[idx]
    before = np.cumsum(offered, axis=1) - offered
    taken = np.clip(k_weight - before, 0, offered).ravel()
    slot = np.repeat(np.arange(taken.size), taken)
    nth = np.arange(slot.size) - np.repeat(np.cumsum(taken) - taken, taken)
    anchor = by_cell[first[idx.ravel()[slot]] + nth]
    cell = slot // k_weight
    weight = 1.0 - np.exp(-dscaled.ravel()[slot] * scores[anchor] / (2.0 / sd_weight) ** 2)
    total = np.bincount(cell, weights=weight, minlength=len(query_emb))
    total[total == 0] = 1.0
    return sp.csc_matrix((weight / total[cell], (anchor, cell)),
                         shape=(len(anchor_cells), len(query_emb)))
