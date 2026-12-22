"""Reference mapping — Seurat's ``FindTransferAnchors`` / ``TransferData``.

Integration (``anchors.py``) *corrects* several datasets onto each other so they
share a coordinate system. Reference mapping is the asymmetric cousin: the
reference is an annotated atlas you trust and never touch, and the query is a
new, unlabelled dataset you want to *annotate* by borrowing from the reference.

The anchor machinery is the same as integration — build a shared space, find
mutual nearest neighbours, score and filter them — but two things differ:

  1. **The space is directional.** By default (``reduction="pcaproject"``) the
     query is *projected into the reference's PCA* rather than a jointly-learned
     CCA space: the reference's principal axes are computed once on the shared
     anchor features and the query is pushed through the same loadings. Because
     those axes were learned without ever seeing the query, batch-specific
     structure the reference doesn't have simply lands nowhere — which is what
     makes projection robust for annotation. ``reduction="cca"`` is also
     supported for the harder cross-modality / cross-species cases.
  2. **The reference is fixed.** Anchors run *reference → query* and are used by
     :func:`transfer_data` to carry labels (or expression) across, not to move
     any cells.

:func:`transfer_data` turns the anchors into a per-query-cell weight over the
anchors (the same distance-weighted, score-scaled Gaussian kernel that
``IntegrateData`` uses) and then either

  * **classifies** — a categorical reference label becomes a one-hot matrix over
    the anchor reference cells; ``weights @ onehot`` gives each query cell a
    probability per class (``predicted.id`` = argmax, ``prediction.score.*`` =
    the probabilities), or
  * **imputes** — a continuous ``features × reference-cells`` matrix is carried
    across the same weights to predict query expression.

This reuses :class:`truecell.anchors` end to end; only the projection and the
label/expression transfer are new. ``MapQuery`` / ``ProjectUMAP`` (placing the
query in the reference UMAP) build on top of this in :mod:`truecell.mapping`.
"""
from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._layers import in_order, layer_names
from .anchors import (
    _anchor_weights,
    _cca,
    _check_features,
    _filter_anchors,
    _l2_normalize_rows,
    _mutual_nn_from,
    _neighbor_sets,
    _pca_loadings,
    _score_anchors,
    _top_dim_features,
)

REDUCTIONS = ("pcaproject", "cca")

# ScaleData's and FastSparseRowScaleWithKnownStats' default: scaled values are
# clipped from above at 10, and the negative tail is left alone.
_SCALE_MAX = 10.0
# Query cells projected per block, so a large query is never densified whole.
_PROJECTION_BLOCK = 5000


# ----------------------------------------------------------------------
# Result container
# ----------------------------------------------------------------------


class TransferAnchors:
    """Anchors linking a fixed reference to a query, for label/data transfer.

    Slots
    -----
    - ``anchors`` — DataFrame with columns ``cell1, cell2, score``.
      ``cell1`` is a *within-reference* 0-based cell index,
      ``cell2`` a *within-query* one; the reference is never
      moved.
    - ``reference`` — the reference Truecell object (annotated atlas).
    - ``query`` — the query Truecell object (to be annotated).
    - ``reduction`` — ``"pcaproject"`` or ``"cca"`` — how the shared space was
      built.
    - ``anchor_features`` — the features the anchors run on.
    - ``dims`` — number of shared dimensions used.
    - ``dim_indices`` — which ones, 0-based (``range(dims)`` unless ``dims``
      was given as indices).
    - ``scale`` — whether the features were scaled to unit variance as well as
      centred (``find_transfer_anchors``' ``scale``).
    - ``query_embedding`` — ``(n_query_cells × dims)`` — the query cells in the shared
      space, used by :func:`transfer_data` to weight anchors. For
      ``"pcaproject"`` this is the projection *before* L2 normalisation, which is
      what ``TransferData``'s default ``weight.reduction = "pcaproject"`` uses.
    - ``reference_embedding`` — ``(n_reference_cells × dims)`` — the reference
      cells in the same space.
    - ``projection_features`` — the anchor features the projection ran on:
      ``anchor_features`` less any constant in the reference (``"pcaproject"``)
      or in either object (``"cca"``), which ``RunPCA`` and ``RunCCA`` drop.
      ``anchor_features`` keeps them, as Seurat's ``anchor.features`` does.
    - ``loadings`` — ``(len(projection_features) × dims)`` — the reference PCA
      loadings (``"pcaproject"`` only, else ``None``).
    - ``feature_mean`` / ``feature_sd`` — what the query's ``data`` was scaled
      with: the reference's per-feature mean, and its SD (all 1 when
      ``scale=False``). ``"pcaproject"`` only.
    """

    __slots__ = (
        "anchor_features",
        "anchors",
        "dim_indices",
        "dims",
        "feature_mean",
        "feature_sd",
        "loadings",
        "projection_features",
        "query",
        "query_embedding",
        "reduction",
        "reference",
        "reference_embedding",
        "scale",
    )

    def __init__(
        self,
        anchors: pd.DataFrame,
        reference,
        query,
        reduction: str,
        anchor_features: list[str],
        dims: int,
        query_embedding: np.ndarray,
        reference_embedding: np.ndarray | None = None,
        projection_features: list[str] | None = None,
        loadings: np.ndarray | None = None,
        feature_mean: np.ndarray | None = None,
        feature_sd: np.ndarray | None = None,
        dim_indices: list[int] | None = None,
        scale: bool = True,
    ) -> None:
        self.anchors = anchors
        self.reference = reference
        self.query = query
        self.reduction = reduction
        self.anchor_features = list(anchor_features)
        self.dims = dims
        self.query_embedding = query_embedding
        self.reference_embedding = reference_embedding
        self.projection_features = (
            list(projection_features) if projection_features is not None
            else list(anchor_features)
        )
        self.loadings = loadings
        self.feature_mean = feature_mean
        self.feature_sd = feature_sd
        self.dim_indices = (
            list(dim_indices) if dim_indices is not None else list(range(dims))
        )
        self.scale = scale

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"TransferAnchors: {len(self.anchors)} anchors "
            f"(reference {len(self.reference)} cells → query "
            f"{len(self.query)} cells)\n"
            f"  reduction={self.reduction!r}  dims={self.dims}  "
            f"features={len(self.anchor_features)}"
        )


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------


def find_transfer_anchors(
    reference,
    query,
    anchor_features: list[str] | None = None,
    reduction: str = "pcaproject",
    dims: int | Sequence[int] = 30,
    k_anchor: int = 5,
    k_filter: int | None = None,
    k_score: int = 30,
    layer: str | None = None,
    seed: int = 42,
    scale: bool = True,
    l2_norm: bool = True,
    max_features: int = 200,
) -> TransferAnchors:
    """Find transfer anchors from a reference to a query (Seurat's ``FindTransferAnchors``).

    Mirrors ``FindTransferAnchors(reference, query, reduction = "pcaproject")``
    with Seurat 6.0.1's defaults:

    1. The anchor features are the reference's variable features that the query
       also has.
    2. The reference is scaled on them from its ``data`` layer, and its PCA is
       computed.
    3. The query's ``data`` is scaled with the **reference's** feature means and
       SDs and projected through the reference loadings. The query therefore
       needs no ``scale.data``, and its projection does not depend on which
       other cells are in it: a query of one cell type lands where those cells
       would land in a mixed query. :func:`truecell.project_umap` and
       :func:`truecell.map_query` project the query the same way.
    4. Both embeddings are L2-normalised per cell (``l2.norm = TRUE``), and
       anchors are the mutual nearest neighbours in that space, scored by
       shared neighbourhoods.
    5. The feature-space filter is off by default (``k.filter = NA``).

    :func:`transfer_data` then weights the anchors on the projection *before*
    the L2 step, as ``TransferData`` does.

    With ``reduction="cca"`` both objects are scaled on their own and the
    shared space is their CCA (``RunCCA``); the requested ``dims`` are kept and
    then L2-normalised, and :func:`transfer_data` weights on the raw canonical
    vectors, as Seurat does with ``weight.reduction = "cca"``.

    A reference or a query whose active assay is an SCTransform assay is
    refused, as Seurat refuses either without ``normalization.method = "SCT"``
    (for a query: "An SCT assay (SCT) was provided for query.assay but
    normalization.method was set as LogNormalize"): its ``data`` is not
    log-normalised expression. truecell has no SCT mode for mapping. A query
    SCTransformed after ``normalize_data`` is mapped from its log-normalised
    assay once that is its active assay (``query.active_assay = "RNA"``), as
    Seurat maps it with ``query.assay = "RNA"``.

    Parameters
    ----------
    reference       : annotated reference Truecell object, normalised and with
                      variable features.
    query           : query Truecell object to annotate, normalised the same way.
    anchor_features : features to anchor on (default: the reference's variable
                      features that the query has; as in Seurat, the ones it
                      lacks are left out without a warning). Features of a
                      given list that either object lacks are dropped with a
                      warning.
    reduction       : ``"pcaproject"`` (project the query into the reference's
                      PCA; the default) or ``"cca"`` (a jointly learned space,
                      for which each object is scaled on its own, as in Seurat).
    dims            : how many dimensions to use, or which ones (0-based, so
                      ``range(30)`` is R's ``1:30``). A count above what the
                      data allows is capped, with a warning.
    k_anchor        : neighbours for the mutual-nearest-neighbour search.
    k_filter        : neighbourhood size for the anchor filter, which runs on
                      ``data`` over the top-loading genes (Seurat's
                      ``TopDimFeatures``). ``None`` (Seurat's ``NA``) skips it.
    k_score         : neighbourhood size for anchor scoring.
    layer           : no longer used; the projection reads ``data`` as Seurat
                      does. Passing it gives a ``FutureWarning``.
    seed            : has no effect. The PCA and the neighbour searches are
                      exact, so every seed gives the same anchors; Seurat's
                      ``FindTransferAnchors`` takes no seed. Kept so that calls
                      passing it still run.
    scale           : divide by the reference's SDs as well as subtracting its
                      means (Seurat's ``scale``).
    l2_norm         : L2-normalise the embeddings before the anchor search
                      (Seurat's ``l2.norm``).
    max_features    : most genes the anchor filter uses (Seurat's
                      ``max.features``).

    Returns
    -------
    TransferAnchors
    """
    reduction = reduction.lower()
    if reduction not in REDUCTIONS:
        raise ValueError(
            f"Unknown reduction {reduction!r}. Supported: {REDUCTIONS}."
        )
    if layer is not None:
        warnings.warn(
            "find_transfer_anchors(layer=...) is ignored and will be removed: "
            "both objects are read from 'data', and the query is scaled with the "
            "reference's means and SDs, as in Seurat.",
            FutureWarning,
            stacklevel=2,
        )
    n_ref_cells, n_query_cells = len(reference.cell_names()), len(query.cell_names())
    for name, k in (("k_anchor", k_anchor), ("k_score", k_score)):
        if k + 1 > min(n_ref_cells, n_query_cells):
            raise ValueError(
                f"{name} ({k}) must be smaller than the number of cells in the "
                f"query ({n_query_cells}) and the reference ({n_ref_cells})."
            )
    if k_filter and k_filter > n_query_cells:
        warnings.warn(
            f"k_filter ({k_filter}) is larger than the number of cells in the "
            "query; continuing without anchor filtering.",
            stacklevel=2,
        )
        k_filter = None
    elif k_filter and k_filter > n_ref_cells:
        warnings.warn(
            f"k_filter ({k_filter}) is larger than the number of cells in the "
            "reference; every anchor is kept.",
            stacklevel=2,
        )

    _refuse_sct(reference, "reference", "find_transfer_anchors")
    _refuse_sct(query, "query", "find_transfer_anchors")
    features = _transfer_features(reference, query, anchor_features)
    ref_data = _dense_rows(reference, features)

    loadings = feature_mean = feature_sd = None
    if reduction == "pcaproject":
        pca = _reference_pca(ref_data, features, dims, scale)
        used_features, loadings = pca["features"], pca["loadings"]
        feature_mean, feature_sd = pca["mean"], pca["sd"]
        ref_data = ref_data[pca["kept"]]
        ref_raw = pca["embeddings"]
        dim_indices = pca["dims"]
        query_raw = _project_with_stats(
            query, used_features, feature_mean, feature_sd, loadings
        )
        filter_loadings = loadings
    else:  # cca: each object scaled on its own, then a jointly learned space
        query_data = _dense_rows(query, features)
        ref_scaled = _scale_rows(ref_data, scale)[0]
        query_scaled = _scale_rows(query_data, scale)[0]
        keep = _check_features([ref_scaled, query_scaled])
        used_features = [features[i] for i in keep]
        ref_data = ref_data[keep]
        n_dims = _dims_list(dims, min(len(keep), n_ref_cells, n_query_cells) - 1,
                            stacklevel=3)
        # RunCCA computes max(dims) canonical vectors; FindTransferAnchors keeps
        # the requested ones and only then L2-normalises (L2Dim). Normalising
        # over all of them first is a different space once `dims` skips any.
        ref_cc, query_cc, cca_loadings = _cca(
            ref_scaled[keep], query_scaled[keep], max(n_dims) + 1, l2=False
        )
        ref_raw, query_raw = ref_cc[:, n_dims], query_cc[:, n_dims]
        dim_indices = n_dims
        filter_loadings = cca_loadings[:, n_dims]

    if l2_norm:
        ref_nn, query_nn = _l2_normalize_rows(ref_raw), _l2_normalize_rows(query_raw)
    else:
        ref_nn, query_nn = ref_raw, query_raw
    used = ref_nn.shape[1]

    # FindTransferAnchors goes through the same FindAnchors internals as
    # FindIntegrationAnchors, so it gets the same four-way neighbour tables.
    nbrs = _neighbor_sets(ref_nn, query_nn, max(k_anchor, k_score))
    pairs = _mutual_nn_from(nbrs, k_anchor)
    # Filter first: the score is rescaled against the percentiles of the set it
    # is handed, so scoring before filtering shifts every surviving score.
    if k_filter:
        top = _top_dim_features(filter_loadings, max_features=max_features)
        top_names = [used_features[t] for t in top]
        pairs = _filter_anchors(
            pairs, ref_data[top], _dense_rows(query, top_names), k_filter
        )
    scores = _score_anchors(pairs, nbrs, ref_nn.shape[0], k_score)

    rows = [(int(i), int(j), float(s)) for (i, j), s in zip(pairs, scores)]
    anchors = pd.DataFrame(rows, columns=["cell1", "cell2", "score"])

    return TransferAnchors(
        anchors=anchors,
        reference=reference,
        query=query,
        reduction=reduction,
        anchor_features=features,
        dims=used,
        query_embedding=query_raw,
        reference_embedding=ref_raw,
        projection_features=used_features,
        loadings=loadings,
        feature_mean=feature_mean,
        feature_sd=feature_sd,
        dim_indices=dim_indices,
        scale=scale,
    )


def transfer_data(
    anchors: TransferAnchors,
    refdata: str | np.ndarray | list | pd.Series,
    k_weight: int = 50,
    sd_weight: float = 1.0,
    refdata_features: list[str] | None = None,
    l2_norm: bool = False,
) -> pd.DataFrame:
    """Transfer labels or expression from reference to query (Seurat's ``TransferData``).

    Mirrors ``TransferData(anchorset, refdata = "celltype")``. Each query cell
    gets a weight over the anchors — a distance-weighted, anchor-score-scaled
    Gaussian kernel in the shared space (the same weighting ``IntegrateData``
    uses) — and the reference information is carried across those weights.

    ``refdata`` selects the mode:

    * **classification** — a metadata column name (``str``) or a 1-D array of
      per-reference-cell labels. Returns a DataFrame indexed by query cell with
      ``predicted.id``, one ``prediction.score.<class>`` column per reference
      class (each query cell's rows sum to 1), and ``prediction.score.max``.
    * **imputation** — a 2-D ``features × reference-cells`` matrix. Returns a
      DataFrame of predicted query expression (features × query cells); name the
      rows with ``refdata_features``.

    Parameters
    ----------
    anchors          : a :class:`TransferAnchors` from
                       :func:`find_transfer_anchors`.
    refdata          : reference labels (str column / 1-D array) or a 2-D
                       ``features × reference-cells`` matrix to impute.
    k_weight         : anchors used to weight each query cell.
    sd_weight        : bandwidth multiplier for the Gaussian anchor kernel.
    refdata_features : row names for the imputation output (2-D ``refdata``).
    l2_norm          : weight on the L2-normalised embedding instead of the raw
                       one (Seurat's ``l2.norm``, default ``FALSE``). The raw
                       embedding is the query's projection for ``pcaproject``
                       (``weight.reduction = "pcaproject"``) and its canonical
                       vectors for ``cca`` (``weight.reduction = "cca"``).

    Returns
    -------
    pandas.DataFrame
    """
    weights = _transfer_weights(anchors, k_weight, sd_weight, l2_norm)
    return _transfer(anchors, refdata, weights, refdata_features)


# ----------------------------------------------------------------------
# Internals
# ----------------------------------------------------------------------


def _transfer_weights(
    anchors: TransferAnchors, k_weight: int, sd_weight: float, l2_norm: bool = False
) -> np.ndarray:
    """Each query cell's weights over the anchors (``n_query × n_anchor``).

    ``TransferData``'s, and the ones ``MapQuery`` hands ``IntegrateEmbeddings``.
    """
    anchor_df = anchors.anchors
    if len(anchor_df) == 0:
        raise ValueError(
            "No anchors between reference and query; cannot transfer. Try a "
            "larger k_anchor, or k_filter=None in find_transfer_anchors."
        )
    weight_emb = anchors.query_embedding
    if l2_norm:
        weight_emb = _l2_normalize_rows(weight_emb)
    return _anchor_weight_matrix(
        weight_emb, anchor_df["cell2"].to_numpy(), anchor_df["score"].to_numpy(),
        k_weight, sd_weight,
    )


def _transfer(
    anchors: TransferAnchors,
    refdata,
    weights: np.ndarray,
    refdata_features: list[str] | None = None,
) -> pd.DataFrame:
    """``TransferData`` over weights already computed."""
    query_cells = anchors.query.cell_names()
    ref_cell1 = anchors.anchors["cell1"].to_numpy()
    classification = isinstance(refdata, str) or np.ndim(refdata) == 1
    if classification:
        return _transfer_labels(
            anchors.reference, refdata, ref_cell1, weights, query_cells
        )
    return _transfer_expression(
        refdata, refdata_features, ref_cell1, weights, query_cells
    )


def _refuse_sct(obj, role: str, what: str) -> None:
    """Stop on an SCTransform assay, as Seurat's ``FindTransferAnchors`` does.

    Its ``data`` is not log-normalised expression (it is log1p of the
    corrected counts), and a reference's PCA was run on Pearson residuals.
    Seurat 6.0.1 stops on an SCT reference or an SCT query unless
    ``normalization.method = "SCT"`` (the query's residuals under the
    reference's model), which truecell does not offer. ``role`` is
    ``"reference"`` or ``"query"``.
    """
    assay = obj.get_assay()
    if (getattr(assay, "misc", None) or {}).get("SCTModel.list"):
        raise ValueError(
            f"The {role}'s active assay ({obj.active_assay!r}) is an SCTransform "
            f"assay. {what} scales its 'data' as log-normalised expression, which "
            "it is not; Seurat's FindTransferAnchors stops here too unless "
            "normalization.method = \"SCT\", which truecell does not offer. Map "
            "from an assay normalised with normalize_data() (set the "
            f"{role}'s active_assay to it)."
        )


def _data_feature_names(obj, role: str) -> set[str]:
    """The features ``obj``'s ``data`` layer holds (a v5 layer may hold a subset)."""
    from .assay5 import Assay5

    assay = obj.get_assay()
    if isinstance(assay, Assay5):
        if "data" not in assay.layers:
            split = [name for name in assay.layers if name.startswith("data.")]
            if split:
                raise ValueError(
                    f"The {role}'s 'data' is split into layers ({_named(split, 3)}). "
                    "Reference mapping reads one 'data' layer; join them first "
                    "with the assay's join_layers()."
                )
            raise ValueError(
                f"Reference mapping reads the 'data' layer of the reference and the "
                f"query, and the {role} has none; run normalize_data() first."
            )
        return set(assay.features(layer="data"))
    return set(assay.features())


def _named(features: list[str], limit: int = 5) -> str:
    shown = ", ".join(features[:limit])
    return shown + (", ..." if len(features) > limit else "")


def _transfer_features(reference, query, anchor_features) -> list[str]:
    """The anchor features, chosen as ``ValidateParams_FindTransferAnchors`` does.

    By default the reference's variable features that the query also has
    (silently, as in Seurat). A list the caller gives is cut to the features
    both objects have, with a warning that says how many went. Either way, a
    feature an object has but whose ``data`` layer lacks (a v5 layer can hold
    a subset) is left out with a warning that names it: the projection reads
    ``data``, and Seurat would stop there.
    """
    in_ref = set(reference.get_assay().features())
    in_query = set(query.get_assay().features())
    if anchor_features is None:
        variable = list(dict.fromkeys(reference.get_assay().variable_features))
        if not variable:
            raise ValueError(
                "The reference has no variable features. Run "
                "find_variable_features() on it, or pass anchor_features."
            )
        candidates = [f for f in variable if f in in_query]
    else:
        given = list(dict.fromkeys(anchor_features))
        candidates = [f for f in given if f in in_query and f in in_ref]
        if len(candidates) < len(given):
            warnings.warn(
                f"{len(given) - len(candidates)} of the {len(given)} anchor_features "
                "are not in both the reference and the query; continuing with "
                f"the remaining {len(candidates)}.",
                stacklevel=3,
            )
    data_ref = _data_feature_names(reference, "reference")
    data_query = _data_feature_names(query, "query")
    features = [f for f in candidates if f in data_ref and f in data_query]
    if len(features) < len(candidates):
        missing = [f for f in candidates if f not in features]
        warnings.warn(
            f"Left out {len(missing)} anchor feature(s) that the 'data' layer of "
            f"the reference or the query does not hold: {_named(missing)}.",
            stacklevel=3,
        )
    if not features:
        raise ValueError(
            "No features to find transfer anchors on: none of the anchor "
            "features is present in both the reference and the query."
        )
    return features


def _data_rows(obj, features: list[str]):
    """The ``data`` layer for ``features`` (features × cells), sparse if stored so.

    The columns are the object's cells in its order, which the anchors number.
    """
    assay = obj.get_assay()
    try:
        mat = assay.layer_data("data", features=list(features))
    except KeyError as e:
        raise ValueError(
            "Reference mapping reads the 'data' layer of the reference and the "
            "query; run normalize_data() first."
        ) from e
    return in_order(mat, layer_names(assay, "data"), cells=obj.cell_names(),
                    what=f"The 'data' layer of assay {obj.active_assay!r}")


def _dense_rows(obj, features: list[str]) -> np.ndarray:
    mat = _data_rows(obj, features)
    if sp.issparse(mat):
        return mat.toarray().astype(float)
    return np.asarray(mat, dtype=float)


def _dims_list(
    dims: int | Sequence[int], available: int, stacklevel: int = 4
) -> list[int]:
    """0-based dimension indices: a count above what the data allows is capped.

    ``stacklevel`` counts out to the user's call, which sits one frame further
    out on the ``pcaproject`` path (through :func:`_reference_pca`) than on the
    ``cca`` one.
    """
    if available < 1:
        raise ValueError("Too few cells or features to compute any dimension.")
    if isinstance(dims, (int, np.integer)):
        if dims < 1:
            raise ValueError(f"dims must be at least 1, got {dims}.")
        if dims > available:
            warnings.warn(
                f"dims ({dims}) is more than these objects allow; using {available}.",
                stacklevel=stacklevel,
            )
        return list(range(min(int(dims), available)))
    out = [int(d) for d in dims]
    if not out or min(out) < 0:
        raise ValueError("dims must be a positive count or 0-based indices.")
    if max(out) >= available:
        raise ValueError(
            f"dims asks for dimension {max(out)} (0-based) but only {available} "
            "can be computed from these objects."
        )
    return out


def _scale_rows(mat: np.ndarray, scale: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ScaleData on a dense features × cells block: centre, divide, clip above."""
    mu = mat.mean(axis=1)
    sd = mat.std(axis=1, ddof=1) if mat.shape[1] > 1 else np.zeros(mat.shape[0])
    div = np.where(sd > 0, sd, 1.0) if scale else np.ones_like(mu)
    return np.minimum((mat - mu[:, None]) / div[:, None], _SCALE_MAX), mu, sd


def _reference_pca(
    ref_data: np.ndarray,
    features: list[str],
    dims: int | Sequence[int],
    scale: bool,
) -> dict:
    """``ScaleData`` + ``RunPCA`` on the reference, as ``FindTransferAnchors`` runs them.

    Features with no variance in the reference are dropped first, as
    ``RunPCA`` drops them. Returns the kept features (and their row positions),
    the loadings and cell embeddings over ``dims``, and the reference mean and
    SD that ``ProjectCellEmbeddings`` scales the query with (SD 1 everywhere
    when ``scale`` is off).
    """
    scaled, mu, sd = _scale_rows(ref_data, scale)
    kept = np.where(np.isfinite(sd) & (sd > 0))[0]
    if len(kept) == 0:
        raise ValueError("None of the anchor features varies in the reference.")
    scaled = scaled[kept]
    use = _dims_list(dims, min(len(kept), scaled.shape[1]) - 1)
    loadings = _pca_loadings(scaled, max(use) + 1)[:, use]
    proj_sd = sd[kept] if scale else np.ones(len(kept))
    return {
        "features": [features[i] for i in kept],
        "kept": kept,
        "loadings": loadings,
        "embeddings": scaled.T @ loadings,
        "mean": mu[kept],
        "sd": proj_sd,
        "dims": use,
    }


def _project_with_stats(
    query,
    features: list[str],
    mean: np.ndarray,
    sd: np.ndarray,
    loadings: np.ndarray,
    block: int = _PROJECTION_BLOCK,
) -> np.ndarray:
    """``ProjectCellEmbeddings``: scale the query with the reference's statistics, project.

    The query's ``data`` is centred on the reference mean, divided by the
    reference SD and clipped above at 10
    (``FastSparseRowScaleWithKnownStats``), then multiplied by the reference
    loadings. Each cell is handled on its own, so the result for a cell does not
    depend on which other cells are in the query. Cells go through in blocks so
    a large sparse query is never densified whole.
    """
    return _project_rows(_data_rows(query, features), mean, sd, loadings, block)


def _project_rows(
    raw,
    mean: np.ndarray,
    sd: np.ndarray,
    loadings: np.ndarray,
    block: int = _PROJECTION_BLOCK,
) -> np.ndarray:
    """:func:`_project_with_stats` on a (features × cells) matrix, cells × dimensions."""
    csc = sp.csc_matrix(raw) if sp.issparse(raw) else None
    full = None if csc is not None else np.asarray(raw, dtype=np.float64)
    n = raw.shape[1]
    out = np.empty((n, loadings.shape[1]))
    for start in range(0, n, block):
        stop = min(start + block, n)
        if csc is not None:
            part = csc[:, start:stop].toarray().astype(np.float64)
        else:
            assert full is not None
            part = full[:, start:stop]
        part = np.minimum((part - mean[:, None]) / sd[:, None], _SCALE_MAX)
        out[start:stop] = part.T @ loadings
    return out


def _anchor_weight_matrix(
    query_emb: np.ndarray,
    anchor_query_idx: np.ndarray,
    anchor_scores: np.ndarray,
    k_weight: int,
    sd_weight: float,
) -> np.ndarray:
    """Per-query-cell weight over the anchors (``n_query × n_anchor``).

    ``TransferData`` weights through the same ``FindWeights`` as
    ``IntegrateData``; only the space differs (the query projected into the
    reference, rather than a PCA of the merged pair). So this is
    :func:`~truecell.anchors._anchor_weights` transposed.
    """
    return _anchor_weights(
        query_emb, anchor_query_idx, anchor_scores, k_weight, sd_weight
    ).T


def _transfer_labels(
    reference,
    refdata: str | np.ndarray | list | pd.Series,
    ref_cell1: np.ndarray,
    weights: np.ndarray,
    query_cells: list[str],
) -> pd.DataFrame:
    """Categorical label transfer → per-class prediction scores + argmax id."""
    if isinstance(refdata, str):
        if refdata not in reference.meta_data.columns:
            raise KeyError(
                f"refdata column {refdata!r} not found in reference meta_data."
            )
        labels = reference.meta_data.loc[reference.cell_names(), refdata].to_numpy()
    else:
        labels = np.asarray(refdata)
        if labels.shape[0] != len(reference):
            raise ValueError(
                f"refdata has {labels.shape[0]} labels but the reference has "
                f"{len(reference)} cells."
            )

    labels = labels.astype(object)
    # TransferData's classes are `unique(refdata)`: the order in which the labels
    # first appear among the reference cells, not alphabetical. The order sets
    # the score columns and which class wins a tie (`which.max` takes the first).
    classes = list(dict.fromkeys(str(x) for x in labels))
    class_index = {c: i for i, c in enumerate(classes)}

    # One-hot the anchor reference cells' labels: (n_anchor × n_classes).
    anchor_labels = labels[ref_cell1]
    onehot = np.zeros((len(anchor_labels), len(classes)))
    onehot[np.arange(len(anchor_labels)), [class_index[str(x)] for x in anchor_labels]] = 1.0

    scores = weights @ onehot  # (n_query × n_classes), rows sum to 1
    predicted = [classes[i] for i in scores.argmax(axis=1)]
    score_max = scores.max(axis=1)

    out = pd.DataFrame(
        {"predicted.id": predicted}, index=list(query_cells)
    )
    for c in classes:
        out[f"prediction.score.{c}"] = scores[:, class_index[c]]
    out["prediction.score.max"] = score_max
    return out


def _transfer_expression(
    refdata,
    refdata_features: list[str] | None,
    ref_cell1: np.ndarray,
    weights: np.ndarray,
    query_cells: list[str],
) -> pd.DataFrame:
    """Continuous imputation → predicted query expression (features × cells)."""
    refmat = np.asarray(refdata, dtype=float)
    if refmat.ndim != 2:
        raise ValueError("Continuous refdata must be a 2-D features × cells matrix.")

    n_features = refmat.shape[0]
    anchor_ref = refmat[:, ref_cell1]          # features × n_anchor
    imputed = anchor_ref @ weights.T           # features × n_query

    if refdata_features is None:
        refdata_features = [f"feature_{i}" for i in range(n_features)]
    elif len(refdata_features) != n_features:
        raise ValueError(
            f"refdata_features has {len(refdata_features)} names but refdata has "
            f"{n_features} rows."
        )

    return pd.DataFrame(
        imputed, index=list(refdata_features), columns=list(query_cells)
    )
