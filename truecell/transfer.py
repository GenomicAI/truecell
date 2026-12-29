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

import copy
import warnings
from collections.abc import Sequence
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._layers import in_order, layer_names
from ._sparse import as_dense
from ._utils import ident_names, name_list, row_blocks, stop_if_reordered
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
from .assay5 import read_layer
from .dimreduc import DimReduc
from .lazy import is_lazy
from .sctransform import _new_residuals, _pearson_residuals, _raw_for_residuals

REDUCTIONS = ("pcaproject", "cca")
NORMALIZATION_METHODS = ("LogNormalize", "SCT")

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
      ``scale=False``). ``"pcaproject"`` with ``"LogNormalize"`` only.
    - ``normalization_method`` — ``"LogNormalize"`` or ``"SCT"``.
    - ``reference_reduction`` — the reference's stored reduction the query was
      projected into, or ``None`` when the anchors run in a PCA computed for
      them. With one, ``projection_features`` are the genes of that reduction
      the projection used.
    - ``project_query`` — whether the PCA is the query's and the reference was
      projected into it. "Reference" in the entries above then means the query.
    - ``reference_assay`` / ``query_assay`` — the assays the anchors were found in, or
      ``None`` for the active ones.
    """

    __slots__ = (
        "_cells",
        "anchor_features",
        "anchors",
        "dim_indices",
        "dims",
        "feature_mean",
        "feature_sd",
        "loadings",
        "normalization_method",
        "project_query",
        "projection_features",
        "query",
        "query_assay",
        "query_embedding",
        "reduction",
        "reference",
        "reference_assay",
        "reference_embedding",
        "reference_reduction",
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
        normalization_method: str = "LogNormalize",
        reference_reduction: str | None = None,
        project_query: bool = False,
        reference_assay: str | None = None,
        query_assay: str | None = None,
    ) -> None:
        self.anchors = anchors
        self.reference = reference
        self.query = query
        self.reduction = reduction
        self.anchor_features = name_list(anchor_features)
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
        self.normalization_method = normalization_method
        self.reference_reduction = reference_reduction
        self.project_query = project_query
        self.reference_assay = reference_assay
        self.query_assay = query_assay
        self._cells = [("the reference", reference.meta_data.index), ("the query", query.meta_data.index)]

    def _check_cells(self) -> None:
        stop_if_reordered(getattr(self, "_cells", None), [self.reference, self.query])

    def _on_assays(self) -> tuple:
        """The reference and the query, to read, with the anchors' assays active."""
        # Anchors read from a file of an older truecell have neither name.
        return (_with_assay(self.reference, getattr(self, "reference_assay", None), "reference"),
                _with_assay(self.query, getattr(self, "query_assay", None), "query"))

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
    anchor_features: str | list[str] | None = None,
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
    normalization_method: str = "LogNormalize",
    reference_reduction: str | None = None,
    recompute_residuals: bool = True,
    npcs: int | None = None,
    project_query: bool = False,
    reference_assay: str | None = None,
    query_assay: str | None = None,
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

    **A PCA the reference already has.** With ``reference_reduction="pca"``
    (Seurat's ``reference.reduction``) step 2 is skipped: the reference keeps
    its stored embeddings, and the query is projected through the stored
    loadings. This is the space :func:`truecell.map_query` places the query in,
    so Seurat's ``MapQuery`` requires it. The query is projected on the genes
    of that reduction that are among the anchor features; the others are left
    out, as in Seurat, with a warning that names them.

    **SCTransform.** With ``normalization_method="SCT"`` the reference's active
    assay is one :func:`truecell.sctransform` made, and the anchors run on
    Pearson residuals. The query needs only raw counts: its residuals are
    computed under the *reference's* model from its counts and its ``nCount``
    column (the column of the counts' assay). Without that column a cell's total
    is the sum of all its counts; Seurat sums the anchor features alone, which
    understates the depth and gives slightly different anchors. The residuals are
    centred on the reference's ``residual_mean`` and clipped as the
    reference's ``scale.data`` was. A query whose active assay is an SCTransform
    assay goes back to the counts that assay was made from; with
    ``recompute_residuals=False`` its own ``scale.data`` is used as it is. When
    the reference has several models (a merge), the one fitted on the most
    cells is used. Without ``reference_reduction`` the reference's PCA is run
    on its residuals, computed for anchor features its ``scale.data`` lacks.
    ``scale`` and ``k_filter`` have no effect, as in Seurat.

    When both active assays are SCTransform assays, ``"LogNormalize"`` is
    switched to ``"SCT"`` with a warning, as in Seurat. One SCTransform assay
    alone is refused under ``"LogNormalize"``: its ``data`` is not
    log-normalised expression. A query SCTransformed after ``normalize_data``
    can be mapped from its log-normalised assay once that is its active assay
    (``query.active_assay = "RNA"``), as Seurat maps it with
    ``query.assay = "RNA"``. ``query_assay="RNA"`` does the same without changing
    the object.

    **A PCA of the query.** With ``project_query=True`` (Seurat's ``project.query``) the
    two change places in steps 1 to 3: the anchor features are the query's variable
    features that the reference also has, the PCA is the query's, and the reference is
    projected into it. It helps when the query is the larger or the better dataset. The
    labels still go from the reference to the query. ``reference_reduction`` then names a
    reduction of the query. :func:`truecell.map_query` refuses such anchors: they are
    not in the reference's space, which its UMAP needs.

    Not offered, and refused: ``reduction="lsiproject"`` and ``"rpca"``, and
    ``reduction="cca"`` or ``project_query`` with ``"SCT"``.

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
    normalization_method : ``"LogNormalize"`` or ``"SCT"`` (above).
    reference_reduction : a reduction of the reference to project the query
                      into, instead of a PCA computed here. ``dims`` must be
                      among its dimensions. ``"pcaproject"`` only.
    recompute_residuals : ``"SCT"`` only: whether a query whose active assay is
                      an SCTransform assay gets new residuals under the
                      reference's model (``True``) or keeps its own.
    npcs            : Seurat's ``npcs``, how many components of the PCA to compute. The
                      PCA is exact, so more than ``dims`` needs change nothing. Fewer
                      give a warning, and as many as needed are computed, as in Seurat.
    project_query   : learn the PCA on the query and project the reference into it
                      (above). ``"pcaproject"`` with ``"LogNormalize"`` only.
    reference_assay, query_assay : the assays to find the anchors in, by default the
                      active ones. The objects are not changed;
                      :func:`truecell.map_query` and :func:`transfer_data` use the same
                      assays.

    Returns
    -------
    TransferAnchors
    """
    reduction = reduction.lower()
    if reduction not in REDUCTIONS:
        known = (" Seurat's FindTransferAnchors has it; truecell does not."
                 if reduction in ("lsiproject", "rpca") else "")
        raise ValueError(
            f"Unknown reduction {reduction!r}. Supported: {REDUCTIONS}.{known}"
        )
    if reference_reduction is not None and reduction != "pcaproject":
        raise ValueError(
            "reference_reduction only goes with reduction='pcaproject', as in "
            f"Seurat; {reduction!r} learns its own space from both objects."
        )
    if layer is not None:
        warnings.warn(
            "find_transfer_anchors(layer=...) is ignored and will be removed: "
            "both objects are read from 'data', and the query is scaled with the "
            "reference's means and SDs, as in Seurat.",
            FutureWarning,
            stacklevel=2,
        )
    objects = reference, query
    reference = _with_assay(reference, reference_assay, "reference")
    query = _with_assay(query, query_assay, "query")
    if project_query and reduction != "pcaproject":
        raise ValueError("project_query needs reduction='pcaproject', as in Seurat: 'cca' learns "
                         "its space from both objects.")
    n_ref_cells, n_query_cells = len(reference.cell_names()), len(query.cell_names())
    for name, k in (("k_anchor", k_anchor), ("k_score", k_score)):
        if k + 1 > min(n_ref_cells, n_query_cells):
            raise ValueError(
                f"{name} ({k}) must be smaller than the number of cells in the "
                f"query ({n_query_cells}) and the reference ({n_ref_cells})."
            )
    normalization_method = _mapping_normalization(
        reference, query, normalization_method, "find_transfer_anchors", stacklevel=3
    )
    sct = normalization_method == "SCT"
    if sct and reduction != "pcaproject":
        raise ValueError(
            "normalization_method='SCT' needs reduction='pcaproject'. Seurat also "
            "finds cca anchors on SCTransform residuals; truecell does not."
        )
    if sct and project_query:
        raise ValueError(
            "project_query needs normalization_method='LogNormalize'. Map from assays "
            "normalised with normalize_data(): reference_assay= and query_assay= name them.")
    if sct and k_filter:
        warnings.warn(
            "k_filter is not used with normalization_method='SCT', as in Seurat: "
            "the anchors are not filtered.",
            stacklevel=2,
        )
        k_filter = None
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

    residuals = _SCTQuery(reference, query, recompute_residuals) if sct else None
    # The object the PCA is learned on, and the one projected into it.
    base, other = (query, reference) if project_query else (reference, query)
    base_is, other_is = ("query", "reference") if project_query else ("reference", "query")
    features = _transfer_features(
        base, other, anchor_features, residuals.features if residuals else None,
        (base_is, other_is),
    )

    loadings = feature_mean = feature_sd = None
    if reduction == "pcaproject":
        if reference_reduction is not None:
            pca = _stored_pca(base, reference_reduction, features, dims, scale, sct,
                              (base_is, other_is))
        elif sct:
            features, ref_scaled = _reference_residuals(reference, features)
            pca = _reference_pca(ref_scaled, features, dims, scale, residuals=True)
        else:
            pca = _reference_pca(_dense_rows(base, features), features, dims, scale,
                                 role=base_is)
        needed = max(pca["dims"]) + 1
        if npcs is not None and npcs < needed and reference_reduction is None:
            warnings.warn(f"npcs ({npcs}) is smaller than the {needed} components dims asks "
                          f"for; computing {needed}.", stacklevel=2)
        used_features, loadings = pca["features"], pca["loadings"]
        feature_mean, feature_sd = pca["mean"], pca["sd"]
        dim_indices = pca["dims"]
        projected = (
            residuals.project(used_features, loadings) if residuals else
            _project_with_stats(other, used_features, feature_mean, feature_sd, loadings)
        )
        ref_raw, query_raw = ((projected, pca["embeddings"]) if project_query
                              else (pca["embeddings"], projected))
        # TopDimFeatures ranks every gene of a stored reduction, also the ones
        # the projection leaves out.
        filter_names, filter_loadings = pca.get("all", (used_features, loadings))
    else:  # cca: each object scaled on its own, then a jointly learned space
        ref_data = _dense_rows(reference, features)
        query_data = _dense_rows(query, features)
        ref_scaled = _scale_rows(ref_data, scale)[0]
        query_scaled = _scale_rows(query_data, scale)[0]
        keep = _check_features([ref_scaled, query_scaled])
        used_features = [features[i] for i in keep]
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
        filter_names, filter_loadings = used_features, cca_loadings[:, n_dims]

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
        shared = set(features)
        top_names = [filter_names[t] for t in top if filter_names[t] in shared]
        if not top_names:
            raise ValueError(
                "None of the reduction's top genes is an anchor feature, so there "
                "is nothing to filter the anchors on. Use k_filter=None."
            )
        pairs = _filter_anchors(
            pairs, _dense_rows(reference, top_names), _dense_rows(query, top_names),
            k_filter,
        )
    scores = _score_anchors(pairs, nbrs, ref_nn.shape[0], k_score)

    rows = [(int(i), int(j), float(s)) for (i, j), s in zip(pairs, scores)]
    anchors = pd.DataFrame(rows, columns=["cell1", "cell2", "score"])

    return TransferAnchors(
        anchors=anchors,
        reference=objects[0],
        query=objects[1],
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
        normalization_method=normalization_method,
        reference_reduction=reference_reduction,
        project_query=project_query,
        reference_assay=reference_assay,
        query_assay=query_assay,
    )


def transfer_data(
    anchors: TransferAnchors,
    refdata: str | np.ndarray | list | pd.Series | dict,
    k_weight: int = 50,
    sd_weight: float = 1.0,
    refdata_features: str | list[str] | dict | None = None,
    l2_norm: bool = False,
    weight_reduction: str | DimReduc | None = None,
    dims: int | Sequence[int] | None = None,
) -> pd.DataFrame | dict[str, pd.DataFrame]:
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
      A ``Series`` named with the reference's cells is matched by name, whatever
      its order; other names raise ``ValueError``. An array, a list or a
      ``Series`` with the default index is taken in the reference's cell order.
      A query cell whose every score is 0 (as when its anchors are all reference
      cells without a label) has no ``predicted.id`` (NaN), with a warning. Seurat gives
      it the first class.
      The scores compare the reference's own classes: a query cell of a type the
      reference lacks can have a high one, so check marker genes in the query's
      own clusters too.
    * **imputation** — a 2-D ``features × reference-cells`` matrix (an array, a
      sparse matrix or a ``DataFrame``). Returns a DataFrame of predicted query
      expression (features × query cells); name the rows with
      ``refdata_features``. A matrix without one column per reference cell raises
      ``ValueError``. An array's columns are taken in the reference's cell order; a
      ``DataFrame`` whose columns are the reference's cells is matched by name,
      and one with other names is refused (Seurat skips it with a warning).
      The name of an assay of the reference, such as ``"ADT"``, stands for its ``data``;
      a metadata column of that name comes first.
    * **several at once** — a ``dict`` of any of these, such as ``{"broad": "l1",
      "fine": "l2"}`` (Seurat's ``list``). Returns a ``dict`` with a DataFrame for each,
      the one a call of its own gives. The weights are computed once.

    Parameters
    ----------
    anchors          : a :class:`TransferAnchors` from
                       :func:`find_transfer_anchors`.
    refdata          : reference labels (str column / 1-D array) or a 2-D
                       ``features × reference-cells`` matrix to impute.
    k_weight         : anchors used to weight each query cell, at least 2.
    sd_weight        : bandwidth multiplier for the Gaussian anchor kernel.
    refdata_features : row names for the imputation output (2-D ``refdata``);
                       by default a ``DataFrame``'s own. With a ``dict`` of ``refdata``,
                       a ``dict`` with the same keys.
    l2_norm          : weight on the L2-normalised embedding instead of the raw
                       one (Seurat's ``l2.norm``, default ``FALSE``). The raw
                       embedding is the query's projection for ``pcaproject``
                       (``weight.reduction = "pcaproject"``) and its canonical
                       vectors for ``cca`` (``weight.reduction = "cca"``).
    weight_reduction : the space the distances between a query cell and the anchors are
                       measured in (Seurat's ``weight.reduction``). ``None``: the anchors'
                       own, which ``"pcaproject"`` or ``"cca"`` also name. ``"pca"``: a PCA
                       of the query alone, computed here on the anchor features. Or a
                       ``DimReduc`` with the query's cells, such as
                       ``query.reductions["harmony"]``.
    dims             : how many of its dimensions to use, or which ones, counted from 0
                       within ``weight_reduction`` (the anchors' own space has only the
                       dimensions the anchors used). Default: all of the anchors', and for
                       ``"pca"`` as many. A ``DimReduc`` needs it, as in Seurat.

    Returns
    -------
    pandas.DataFrame, or a dict of them
    """
    several = _several(refdata, refdata_features)
    weights = _transfer_weights(anchors, k_weight, sd_weight, l2_norm, weight_reduction, dims)
    if several is None:
        return _transfer(anchors, refdata, weights, refdata_features)
    found = {}
    for name, (one, features) in several.items():
        found[name] = _transfer(anchors, one, weights, features)
    return found


# ----------------------------------------------------------------------
# Internals
# ----------------------------------------------------------------------


def _with_assay(obj, assay: str | None, role: str):
    """``obj`` with ``assay`` active: a shallow copy to read from, or ``obj`` without one."""
    if assay is None:
        return obj
    if assay not in obj.assays:
        raise KeyError(f"The {role} has no assay {assay!r}; it has {list(obj.assays)}.")
    view = copy.copy(obj)
    view.active_assay = assay
    return view


def _several(refdata, refdata_features) -> dict[str, tuple] | None:
    """``{name: (refdata, refdata_features)}`` for a dict of refdata, else ``None``."""
    if not isinstance(refdata, dict):
        if isinstance(refdata_features, dict):
            raise ValueError("refdata_features is a dict, and refdata is not.")
        return None
    if not refdata:
        raise ValueError("refdata is an empty dict: there is nothing to transfer.")
    for name, one in refdata.items():
        if not isinstance(name, str) or not name:
            raise TypeError(f"The keys of refdata name the results, so {name!r} must be a "
                            "non-empty string.")
        if one is None or isinstance(one, dict):
            raise TypeError(f"refdata[{name!r}] must be labels or a matrix, not "
                            f"{type(one).__name__}.")
    named = refdata_features or {}
    if not isinstance(named, dict) or set(named) - set(refdata):
        raise ValueError("With a dict of refdata, refdata_features must be a dict with some of "
                         f"the same keys ({_named(list(refdata))}).")
    return {name: (one, named.get(name)) for name, one in refdata.items()}


def _weight_embedding(anchors: TransferAnchors, l2_norm: bool, weight_reduction, dims) -> np.ndarray:
    """The query's cells in the space ``TransferData`` weights the anchors in."""
    if isinstance(weight_reduction, DimReduc):
        if dims is None:
            raise ValueError("Say which dimensions of weight_reduction to use: dims=10, or "
                             "dims=range(10), for the first 10. Seurat needs them too.")
        if l2_norm:
            raise ValueError("l2_norm has no effect on a DimReduc in Seurat. Normalise its "
                             "embeddings yourself, or leave l2_norm out.")
        query = anchors.query
        holder = SimpleNamespace(reductions={"weight_reduction": weight_reduction})
        embedding = _embeddings_by_cell(holder, "weight_reduction", query.cell_names())
    elif weight_reduction == "pca":
        if anchors.normalization_method == "SCT":
            raise ValueError("weight_reduction='pca' scales log-normalised expression, and these "
                             "anchors were found on SCTransform residuals. Pass a PCA of the "
                             "query instead: weight_reduction=query.reductions['pca'].")
        query = anchors._on_assays()[1]
        held = _data_feature_names(query, "query")
        genes = [f for f in anchors.anchor_features if f in held]
        wanted = len(anchors.dim_indices) if dims is None else dims
        whole = wanted if isinstance(wanted, (int, np.integer)) else max(wanted, default=0) + 1
        embedding = _reference_pca(_dense_rows(query, genes), genes, int(whole), True,
                                   role="query")["embeddings"]
    elif weight_reduction in (None, anchors.reduction):
        embedding = np.asarray(anchors.query_embedding)
    else:
        raise ValueError(
            f"weight_reduction={weight_reduction!r} is neither the space of these anchors "
            f"({anchors.reduction!r}) nor 'pca'. For another reduction of the query pass the "
            "reduction itself: weight_reduction=query.reductions[name].")
    if l2_norm:
        embedding = _l2_normalize_rows(embedding)
    if dims is None:
        return embedding
    n, asked = embedding.shape[1], dims if isinstance(dims, (int, np.integer)) else None
    use = list(range(asked)) if asked is not None else [int(d) for d in dims]
    if not use or min(use) < 0 or max(use) >= n:
        raise ValueError(f"dims must be a positive number or 0-based dimensions among the {n} of "
                         f"the weight reduction, not {dims!r}.")
    return embedding[:, use]


def _transfer_weights(
    anchors: TransferAnchors, k_weight: int, sd_weight: float, l2_norm: bool = False,
    weight_reduction: str | DimReduc | None = None, dims: int | Sequence[int] | None = None,
) -> sp.csr_matrix:
    """Each query cell's weights over the anchors (``n_query × n_anchor``).

    ``TransferData``'s, and the ones ``MapQuery`` hands ``IntegrateEmbeddings``.
    """
    anchors._check_cells()
    anchor_df = anchors.anchors
    if len(anchor_df) == 0:
        raise ValueError(
            "No anchors between reference and query; cannot transfer. Try a "
            "larger k_anchor, or k_filter=None in find_transfer_anchors."
        )
    return _anchor_weight_matrix(
        _weight_embedding(anchors, l2_norm, weight_reduction, dims),
        anchor_df["cell2"].to_numpy(), anchor_df["score"].to_numpy(), k_weight, sd_weight,
    )


def _transfer(
    anchors: TransferAnchors,
    refdata,
    weights: sp.csr_matrix,
    refdata_features=None,
) -> pd.DataFrame:
    """``TransferData`` over weights already computed."""
    query_cells = anchors.query.cell_names()
    ref_cell1 = anchors.anchors["cell1"].to_numpy()
    if isinstance(refdata, str) and not _is_labels(anchors.reference, refdata):
        assay = anchors.reference.assays[refdata]
        rows, columns = layer_names(assay, "data")
        refdata_features = rows if refdata_features is None else refdata_features
        _, values = read_layer(assay, "data", "transfer_data", refdata)
        refdata = in_order(values, (rows, columns), cells=anchors.reference.cell_names(),
                           what=f"The 'data' layer of assay {refdata!r}")
    if _is_labels(anchors.reference, refdata):
        return _transfer_labels(
            anchors.reference, refdata, ref_cell1, weights, query_cells
        )
    return _transfer_expression(
        anchors.reference.cell_names(), refdata, refdata_features, ref_cell1, weights, query_cells
    )


def _is_labels(reference, refdata) -> bool:
    """Whether ``refdata`` is labels, not values to impute: a string is a metadata column,
    or else an assay of the reference."""
    if isinstance(refdata, str):
        return refdata in reference.meta_data.columns or refdata not in reference.assays
    return np.ndim(refdata) == 1


def _sct_models(obj) -> dict:
    """The active assay's SCTransform models; empty for any other assay."""
    return (getattr(obj.get_assay(), "misc", None) or {}).get("SCTModel.list") or {}


def _refuse_sct(obj, role: str, what: str) -> None:
    """Stop on an SCTransform assay, as Seurat's ``FindTransferAnchors`` does.

    Its ``data`` is not log-normalised expression (it is log1p of the
    corrected counts), and a reference's PCA was run on Pearson residuals.
    Seurat 6.0.1 stops on an SCT reference or an SCT query unless
    ``normalization.method = "SCT"``. ``role`` is ``"reference"`` or
    ``"query"``.
    """
    from .assay5 import _is_sct_assay

    if _is_sct_assay(obj.get_assay()):
        raise ValueError(
            f"The {role}'s active assay ({obj.active_assay!r}) is an SCTransform "
            f"assay. {what} scales its 'data' as log-normalised expression, which "
            "it is not; Seurat's FindTransferAnchors stops here too. For a "
            "reference that sctransform() normalised, pass "
            "normalization_method='SCT' to find_transfer_anchors; otherwise map "
            f"from an assay normalised with normalize_data() (set the {role}'s "
            "active_assay to it)."
        )


def _stop_if_models_lost(obj, role: str) -> None:
    """Stop on an SCTransform assay that lost models when it was read from a file."""
    from .assay5 import DROPPED_SCT_MODELS

    lost = (getattr(obj.get_assay(), "misc", None) or {}).get(DROPPED_SCT_MODELS)
    if lost:
        raise ValueError(
            f"The {role}'s active assay ({obj.active_assay!r}) lost SCTransform "
            f"model(s) when it was read from a file: "
            f"{'; '.join(f'{name!r}: {why}' for name, why in lost.items())}. "
            f"Run sctransform() on the {role} again before mapping with it."
        )


def _mapping_normalization(reference, query, method: str, what: str, stacklevel: int) -> str:
    """The normalisation to map with, checked against both active assays.

    As ``ValidateParams_FindTransferAnchors``: two SCTransform assays switch
    ``"LogNormalize"`` to ``"SCT"`` with a warning, one alone stops it, and
    ``"SCT"`` needs a reference that SCTransform normalised.
    """
    if method not in NORMALIZATION_METHODS:
        raise ValueError(
            f"normalization_method must be one of {', '.join(NORMALIZATION_METHODS)}, "
            f"not {method!r}."
        )
    ref_sct = bool(_sct_models(reference))
    if method == "LogNormalize":
        if ref_sct and _sct_models(query):
            warnings.warn(
                "The active assays of the reference and the query are both "
                "SCTransform assays; continuing with normalization_method='SCT', "
                "as Seurat does.",
                stacklevel=stacklevel,
            )
            return "SCT"
        _refuse_sct(reference, "reference", what)
        _refuse_sct(query, "query", what)
        return method
    _stop_if_models_lost(reference, "reference")
    if not _sct_models(query):
        _stop_if_models_lost(query, "query")
    if not ref_sct:
        raise ValueError(
            f"normalization_method='SCT' needs a reference that sctransform() "
            f"normalised, and the reference's active assay "
            f"({reference.active_assay!r}) is not such an assay. Run "
            "sctransform(reference), set its active_assay to the SCTransform "
            "assay, or use normalization_method='LogNormalize'."
        )
    return method


def _embeddings_by_cell(obj, reduction: str, cells) -> np.ndarray:
    """A reduction's embeddings with its rows in the order of ``cells``."""
    dr = obj.reductions[reduction]
    emb = np.asarray(dr.cell_embeddings)
    have = list(dr.cells())
    cells = list(cells)
    if have == cells:
        return emb
    pos = {c: i for i, c in enumerate(have)}
    missing = [c for c in cells if c not in pos]
    if missing:
        raise ValueError(
            f"The {reduction!r} reduction has no row for {len(missing)} of the "
            f"object's cells: {_named(missing)}."
        )
    return emb[[pos[c] for c in cells]]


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


def _transfer_features(
    reference, query, anchor_features, query_features: set[str] | None = None,
    roles: tuple[str, str] = ("reference", "query"),
) -> list[str]:
    """The anchor features, chosen as ``ValidateParams_FindTransferAnchors`` does.

    By default the reference's variable features that the query also has
    (silently, as in Seurat). A list the caller gives is cut to the features
    both objects have, with a warning that says how many went. Either way, a
    feature an object has but whose ``data`` layer lacks (a v5 layer can hold
    a subset) is left out with a warning that names it: the projection reads
    ``data``, and Seurat would stop there. ``query_features`` are the ones the
    query can give residuals for (``"SCT"``), whatever its ``data`` holds.
    With ``project_query`` the two objects change places, and ``roles`` say so.
    """
    in_ref = set(reference.get_assay().features())
    in_query = (set(query.get_assay().features()) if query_features is None
                else query_features)
    if anchor_features is None:
        variable = list(dict.fromkeys(reference.get_assay().variable_features))
        if not variable:
            raise ValueError(
                f"The {roles[0]} has no variable features. Run "
                "find_variable_features() on it, or pass anchor_features."
            )
        candidates = [f for f in variable if f in in_query]
    else:
        given = list(dict.fromkeys(name_list(anchor_features)))
        candidates = [f for f in given if f in in_query and f in in_ref]
        if len(candidates) < len(given):
            warnings.warn(
                f"{len(given) - len(candidates)} of the {len(given)} anchor_features "
                "are not in both the reference and the query; continuing with "
                f"the remaining {len(candidates)}.",
                stacklevel=3,
            )
    data_ref = _data_feature_names(reference, roles[0])
    data_query = (_data_feature_names(query, roles[1]) if query_features is None
                  else query_features)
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
    from .assay5 import Assay5

    assay = obj.get_assay()
    try:
        mat = assay.layer_data("data", features=list(features))
    except KeyError as e:
        if not isinstance(assay, Assay5) or "data" in assay.layers:
            raise  # a feature the layer lacks, which the message below is not about
        raise ValueError(
            "Reference mapping reads the 'data' layer of the reference and the "
            "query; run normalize_data() first."
        ) from e
    return in_order(mat, layer_names(assay, "data"), cells=obj.cell_names(),
                    what=f"The 'data' layer of assay {obj.active_assay!r}")


def _dense_rows(obj, features: list[str]) -> np.ndarray:
    mat = _data_rows(obj, features)
    if sp.issparse(mat):
        return mat.toarray().astype(float, copy=False)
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
    # Rounding leaves a constant row an SD near 1e-16 and would scale it to ±1.
    sd[mat.max(axis=1) == mat.min(axis=1)] = 0.0
    div = np.where(sd > 0, sd, 1.0) if scale else np.ones_like(mu)
    return np.minimum((mat - mu[:, None]) / div[:, None], _SCALE_MAX), mu, sd


def _row_mean_sd(mat, scale: bool) -> tuple[np.ndarray, np.ndarray]:
    """Per-row mean and SD (n − 1), as Seurat's ``RowMeanSparse`` / ``RowVarSparse``.

    Sparse input stays sparse: the sum of squared deviations is taken over the
    stored values plus ``mean²`` for every implicit zero. The SD of a constant
    row, or an undefined one, becomes 1, and with ``scale`` off every SD is 1.
    """
    n = mat.shape[1]
    if sp.issparse(mat):
        csr = sp.csr_matrix(mat, dtype=np.float64, copy=True)
        csr.sum_duplicates()
        mean = np.asarray(csr.sum(axis=1)).ravel() / n
        nnz = np.diff(csr.indptr)
        rows = np.repeat(np.arange(csr.shape[0]), nnz)
        dev = csr.data - mean[rows]
        ss = np.bincount(rows, weights=dev ** 2, minlength=csr.shape[0])
        ss = ss + (n - nnz) * mean ** 2
        constant = (csr.max(axis=1) != csr.min(axis=1)).toarray().ravel() == 0
    else:
        dense = np.asarray(mat, dtype=np.float64)
        mean = dense.mean(axis=1)
        ss = ((dense - mean[:, None]) ** 2).sum(axis=1)
        constant = dense.max(axis=1) == dense.min(axis=1)
    if not scale:
        return mean, np.ones_like(mean)
    with np.errstate(invalid="ignore", divide="ignore"):
        sd = np.sqrt(ss / (n - 1)) if n > 1 else np.full_like(mean, np.nan)
    sd = np.where(np.isfinite(sd) & (sd > 0) & ~constant, sd, 1.0)
    return mean, sd


def _reference_pca(
    ref_data: np.ndarray,
    features: list[str],
    dims: int | Sequence[int],
    scale: bool,
    residuals: bool = False,
    role: str = "reference",
) -> dict:
    """``ScaleData`` + ``RunPCA`` on the reference, as ``FindTransferAnchors`` runs them.

    Features with no variance in the reference are dropped first, as
    ``RunPCA`` drops them. Returns the kept features, the loadings and cell
    embeddings over ``dims``, and the reference mean and SD that
    ``ProjectCellEmbeddings`` scales the query with (SD 1 everywhere when
    ``scale`` is off). With ``residuals``, ``ref_data`` holds SCTransform
    residuals, which go into the PCA as they are, and there is no mean or SD.
    """
    scaled, mu, sd = _scale_rows(ref_data, scale)
    if residuals:
        scaled = ref_data
    kept = np.where(np.isfinite(sd) & (sd > 0))[0]
    if len(kept) == 0:
        raise ValueError(f"None of the anchor features varies in the {role}.")
    scaled = scaled[kept]
    use = _dims_list(dims, min(len(kept), scaled.shape[1]) - 1)
    loadings = _pca_loadings(scaled, max(use) + 1)[:, use]
    proj_sd = sd[kept] if scale else np.ones(len(kept))
    return {
        "features": [features[i] for i in kept],
        "loadings": loadings,
        "embeddings": scaled.T @ loadings,
        "mean": None if residuals else mu[kept],
        "sd": None if residuals else proj_sd,
        "dims": use,
    }


def _projection_loadings(
    reference, reduction: str, usable: set[str], where: str, stacklevel: int,
    role: str = "reference", projected: str = "query",
) -> tuple[list[str], np.ndarray, list[str], np.ndarray]:
    """The rows of a reference reduction's loadings a query can be projected on.

    Those of the genes in ``usable``. Seurat drops the others without a
    warning, which is how a projection on a fraction of its genes went
    unnoticed, so a warning says how many go; ``where`` says what they are
    missing from. Returns the genes and rows kept, then all of them.
    """
    dr = reference.reductions[reduction]
    names = list(dr.features(projected=False))
    loadings = np.asarray(dr.feature_loadings)      # (genes × components)
    if loadings.ndim != 2 or loadings.shape[0] != len(names) or not names:
        raise ValueError(
            f"{role.capitalize()} reduction {reduction!r} carries no feature loadings; it "
            f"cannot project a {projected}. Use run_pca({role})."
        )
    keep = [i for i, f in enumerate(names) if f in usable]
    if not keep:
        raise ValueError(
            f"None of the {len(names)} genes of the {role}'s {reduction!r} is "
            f"in {where}."
        )
    if len(keep) < len(names):
        missing = [f for f in names if f not in usable]
        warnings.warn(
            f"{len(missing)} of the {len(names)} genes of the {role}'s "
            f"{reduction!r} are not in {where} and are left out of the {projected}'s "
            f"projection: {_named(missing)}.",
            stacklevel=stacklevel,
        )
    return [names[i] for i in keep], loadings[keep], names, loadings


def _stored_pca(
    reference, reduction: str, features: list[str], dims: int | Sequence[int],
    scale: bool, sct: bool, roles: tuple[str, str] = ("reference", "query"),
) -> dict:
    """:func:`_reference_pca`'s answer from a reduction the reference has.

    ``FindTransferAnchors(reference.reduction = )``: the stored embeddings, the
    stored loadings on the anchor features, and (``LogNormalize``) the means
    and SDs of the reference's ``data``. Called from
    :func:`find_transfer_anchors` only; its warnings point at the caller. ``roles`` are
    what the caller knows ``reference`` as, and the object projected into it.
    """
    role, projected = roles
    if reduction not in reference.reductions:
        raise KeyError(
            f"{role.capitalize()} reduction {reduction!r} not found; run run_pca({role}) "
            "first."
        )
    dr = reference.reductions[reduction]
    embeddings = _embeddings_by_cell(reference, reduction, reference.cell_names())
    n_components = embeddings.shape[1]
    asked = dims if isinstance(dims, (int, np.integer)) else max(dims, default=0) + 1
    if asked > n_components:
        raise ValueError(
            f"The {role}'s {reduction!r} has {n_components} dimensions, not all "
            f"the ones dims asks for. Pass dims={n_components} or fewer, or run "
            f"run_pca({role}) with more components."
        )
    use = _dims_list(dims, n_components, stacklevel=4)
    made_on = getattr(dr, "assay_used", None)
    if made_on in reference.assays and made_on != reference.active_assay:
        warnings.warn(
            f"The {role}'s {reduction!r} was computed on its {made_on!r} assay, "
            f"but its active assay is {reference.active_assay!r}: the {projected} is "
            "projected from values that reduction was not computed on.",
            stacklevel=3,
        )
    names, loadings, all_names, all_loadings = _projection_loadings(
        reference, reduction, set(features),
        f"the anchor features (the {role}'s variable features, or "
        f"anchor_features, that the {projected} has)", stacklevel=4,
        role=role, projected=projected,
    )
    mean = sd = None
    if not sct:
        mean, sd = _row_mean_sd(_data_rows(reference, names), scale)
    return {
        "features": names,
        "loadings": loadings[:, use],
        "embeddings": embeddings[:, use],
        "mean": mean,
        "sd": sd,
        "dims": use,
        "all": (all_names, all_loadings[:, use]),
    }


_MAPPING = "find_transfer_anchors(normalization_method='SCT')"


# ---- SCTransform -------------------------------------------------------------


def _mapping_model(reference) -> dict:
    """The reference's SCTransform model, the one with the most cells if several."""
    model = max(_sct_models(reference).values(), key=lambda m: len(m["cell_attributes"]))
    if "clip_range" not in model or "residual_mean" not in model["feature_attributes"]:
        raise ValueError(
            "The reference's SCTransform model was fitted by an older truecell, "
            "which did not keep its residual means and clip range. Run "
            "sctransform(reference), and its PCA, again."
        )
    return model


class _SCTQuery:
    """The query's Pearson residuals under the reference's SCTransform model.

    ``FetchResiduals_reference``, or the query's own ``scale.data`` when it is
    an SCTransform assay and ``recompute_residuals`` is off
    (``ProjectCellEmbeddings.SCTAssay``). ``features`` are the genes it has
    residuals for.
    """

    def __init__(self, reference, query, recompute_residuals: bool = True) -> None:
        self.query = query
        self.name = query.active_assay
        self.model = None
        models = _sct_models(query)
        if models and not recompute_residuals:
            self.assay = query.get_assay()
            read_layer(self.assay, "scale.data", _MAPPING, self.name)
            self.features = set(self.assay.features("scale.data"))
            return
        if models:
            made_from = {m.get("umi_assay") for m in models.values()}
            if len(made_from) > 1:
                raise ValueError(
                    "The query's SCTransform models were fitted on different assays "
                    f"({', '.join(sorted(map(str, made_from)))}), so there is no one "
                    "set of counts to compute residuals from."
                )
            self.name = made_from.pop()
            if self.name not in query.assays:
                raise ValueError(
                    f"The query's SCTransform assay was made from {self.name!r}, "
                    "which the query no longer has, so its residuals cannot be "
                    "computed under the reference's model. "
                    "recompute_residuals=False maps from the query's own."
                )
        self.assay = query.assays[self.name]
        self.model = _mapping_model(reference)
        read_layer(self.assay, "counts", _MAPPING, self.name)
        self.features = set(layer_names(self.assay, "counts")[0]) & set(
            self.model["feature_attributes"].index
        )

    def _rows(self, layer: str, features: list[str]):
        """``features`` of a layer, its columns the query's cells in their order."""
        return in_order(
            self.assay.layer_data(layer, features=list(features)),
            layer_names(self.assay, layer), cells=self.query.cell_names(),
            what=f"The {layer!r} layer of assay {self.name!r}",
        )

    def _depth(self) -> np.ndarray:
        """Each cell's total UMIs: ``nCount_<assay>``, else the counts' sums.

        Without the column Seurat sums only the anchor features, as it has
        subset the query to them by then. That is not the cell's depth.
        """
        column = f"nCount_{self.name}"
        if column in self.query.meta_data.columns:
            depth = self.query.meta_data.loc[self.query.cell_names(), column].to_numpy(float)
        else:
            counts = in_order(
                self.assay.layer_data("counts"), layer_names(self.assay, "counts"),
                cells=self.query.cell_names(), what=f"The 'counts' layer of assay {self.name!r}")
            depth = np.asarray(counts.sum(axis=0), float).ravel()
        return np.where(depth > 0, depth, 1.0)         # as sctransform() takes them

    def project(
        self, features: list[str], loadings: np.ndarray, block: int = _PROJECTION_BLOCK
    ) -> np.ndarray:
        """The residuals through ``loadings``: cells × dimensions."""
        if self.model is None:
            return as_dense(self._rows("scale.data", features)).astype(float).T @ loadings
        counts = self._rows("counts", features)
        if sp.issparse(counts):
            counts = counts.tocsc()
        log_umi = np.log10(self._depth())
        attrs = self.model["feature_attributes"].loc[list(features)]
        theta, intercept, slope, mean = (
            attrs[c].to_numpy(float)
            for c in ("theta", "(Intercept)", "log_umi", "residual_mean")
        )
        # Seurat takes the median UMI as 1 for a query, whatever it is.
        floor = self.model["min_variance_original"]
        floor = (1 / 5) ** 2 if floor == "umi_median" else floor
        n = counts.shape[1]
        # sctransform::get_residuals clips at ±sqrt(cells) before the centring;
        # the reference's own clip comes after it.
        first_clip = np.sqrt(n)
        low, high = self.model["clip_range"]
        out = np.empty((n, loadings.shape[1]))
        for start in range(0, n, block):
            stop = min(start + block, n)
            z = _pearson_residuals(
                as_dense(counts[:, start:stop]).astype(float), intercept, slope,
                theta, log_umi[start:stop], floor,
            )
            z = np.clip(z, -first_clip, first_clip) - mean[:, None]
            out[start:stop] = np.clip(z, low, high).T @ loadings
        return out


def _reference_residuals(reference, features: list[str]) -> tuple[list[str], np.ndarray]:
    """The reference's residuals for ``features``: ``scale.data``, completed.

    ``scale.data`` holds the variable features only. The others are computed
    from the raw counts (:func:`truecell.sctransform._new_residuals`, which a
    merge uses too), as Seurat's ``GetResidual`` does.
    A feature without residuals for every cell is left out, with a warning.
    """
    assay = reference.get_assay()
    cells = reference.cell_names()
    what = f"assay {reference.active_assay!r}"
    held = set(assay.features("scale.data")) if "scale.data" in assay.layers else set()
    rows: dict[str, np.ndarray] = {}
    stored = [f for f in features if f in held]
    if stored:
        block = in_order(assay.layer_data("scale.data", features=stored),
                         layer_names(assay, "scale.data"), cells=cells,
                         what=f"The 'scale.data' layer of {what}")
        rows = dict(zip(stored, as_dense(block).astype(float)))
    raw = _raw_for_residuals(reference, assay)
    if raw is not None:
        fits = [m["feature_attributes"] for m in _sct_models(reference).values()]
        missing = [f for f in features
                   if f not in rows and f in raw[2] and all(f in fit.index for fit in fits)]
        if missing:
            fresh = in_order(_new_residuals(assay, raw[0], raw[1], missing),
                             (missing, assay.cells()), cells=cells, what=what.capitalize())
            rows.update(zip(missing, as_dense(fresh).astype(float)))
    rows = {f: row for f, row in rows.items() if np.isfinite(row).all()}
    kept = [f for f in features if f in rows]
    if len(kept) < len(features):
        gone = [f for f in features if f not in rows]
        warnings.warn(
            f"Left out {len(gone)} anchor feature(s) the reference has no residuals "
            "for: they are not in its 'scale.data' and could not be computed from "
            f"its raw counts: {_named(gone)}.",
            stacklevel=3,
        )
    if not kept:
        raise ValueError("The reference has no residuals for any anchor feature.")
    return kept, np.vstack([rows[f] for f in kept])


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
) -> sp.csr_matrix:
    """Per-query-cell weight over the anchors (``n_query × n_anchor``, sparse).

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
    weights: sp.csr_matrix,
    query_cells: list[str],
) -> pd.DataFrame:
    """Categorical label transfer → per-class prediction scores + argmax id."""
    if isinstance(refdata, str):
        if refdata not in reference.meta_data.columns:
            raise KeyError(
                f"refdata {refdata!r} is neither a column of the reference's meta_data nor "
                "one of its assays."
            )
        labels = reference.meta_data.loc[reference.cell_names(), refdata].to_numpy()
    else:
        if len(refdata) != len(reference):
            raise ValueError(
                f"refdata has {len(refdata)} labels but the reference has "
                f"{len(reference)} cells."
            )
        reference_cells = reference.cell_names()
        if isinstance(refdata, pd.Series) and _match_by_name(
                refdata.index, reference_cells, "index names"):
            refdata = refdata.loc[reference_cells]
        labels = np.asarray(refdata)

    labels = labels.astype(object)
    # A reference cell without a label is of no class, and as an anchor it adds no score.
    known = ~pd.isna(labels)
    if not known.any():
        raise ValueError(f"None of the {len(labels)} reference cells has a label in refdata.")
    # TransferData's classes are `unique(refdata)`: the order in which the labels
    # first appear among the reference cells, not alphabetical. The order sets
    # the score columns and which class wins a tie (`which.max` takes the first).
    classes = list(dict.fromkeys(ident_names(labels[known])))
    class_index = {c: i for i, c in enumerate(classes)}

    # One-hot the anchor reference cells' labels: (n_anchor × n_classes).
    labelled = np.flatnonzero(known[ref_cell1])
    onehot = np.zeros((len(ref_cell1), len(classes)))
    onehot[labelled, [class_index[x] for x in ident_names(labels[ref_cell1][labelled])]] = 1.0

    # (n_query × n_classes); a row sums to 1, less the weight of its unlabelled anchors.
    scores = weights @ onehot
    score_max = scores.max(axis=1)
    predicted = np.array(classes, dtype=object)[scores.argmax(axis=1)]
    # argmax gives the first class where every score is 0, as which.max does in
    # Seurat: a label with nothing behind it.
    unscored = score_max == 0
    if unscored.any():
        predicted[unscored] = np.nan
        why = ("the anchors near them have no weight, and a larger k_weight takes in more."
               if known.all() else
               "the anchors near them are reference cells without a label. Give those a "
               "label, or leave them out before find_transfer_anchors.")
        warnings.warn(
            f"{int(unscored.sum())} of the {len(query_cells)} query cells have a score of 0 "
            f"for every label, so their predicted.id is missing (NaN): {why}",
            stacklevel=4,
        )

    out = pd.DataFrame(
        {"predicted.id": predicted.tolist()}, index=list(query_cells)
    )
    for c in classes:
        out[f"prediction.score.{c}"] = scores[:, class_index[c]]
    out["prediction.score.max"] = score_max
    return out


def _match_by_name(names: pd.Index, reference_cells: list[str], what: str) -> bool:
    """Whether ``refdata``'s ``names`` (its ``what``) put it in another order than the reference's.

    Names that are not the reference's cells stop.
    """
    # Built without names, it has the default RangeIndex: nothing to match.
    if isinstance(names, pd.RangeIndex) and names.equals(pd.RangeIndex(len(names))):
        return False
    given = list(names)
    if given == reference_cells:
        return False
    if set(given) != set(reference_cells):
        known = set(reference_cells)
        other = [n for n in given if n not in known]
        reason = (f"for example {other[0]!r}" if other
                  else f"{next(n for n in given if given.count(n) > 1)!r} is there twice")
        raise ValueError(
            f"The {what} of refdata are not the reference's cells ({reason}). "
            "Pass refdata.to_numpy() to match them by position."
        )
    return True


def _reference_columns(refdata, reference_cells: list[str]):
    """``refdata`` with one column per reference cell, in their order.

    Seurat's ``ValidateParams_TransferData``: the width must be the reference's cell
    count, and a matrix whose columns are named is put in order by name. Seurat skips
    one that fails either check, with a warning; this stops, as for labels.
    """
    if refdata.shape[1] != len(reference_cells):
        raise ValueError(
            f"refdata has {refdata.shape[1]} columns but the reference has "
            f"{len(reference_cells)} cells."
        )
    if isinstance(refdata, pd.DataFrame) and _match_by_name(
            refdata.columns, reference_cells, "column names"):
        return refdata[reference_cells]
    return refdata


def _transfer_expression(
    reference_cells: list[str],
    refdata,
    refdata_features: str | list[str] | None,
    ref_cell1: np.ndarray,
    weights: sp.csr_matrix,
    query_cells: list[str],
) -> pd.DataFrame:
    """Continuous imputation → predicted query expression (features × cells).

    A block of features at a time, so that no copy but the result has them all.
    """
    if is_lazy(refdata):
        refdata = refdata.to_scipy()
    if not sp.issparse(refdata) and not isinstance(refdata, pd.DataFrame):
        refdata = np.asarray(refdata, dtype=float)
    if refdata.ndim != 2:
        raise ValueError("Continuous refdata must be a 2-D features × cells matrix.")
    refdata = _reference_columns(refdata, reference_cells)
    if refdata_features is None and isinstance(refdata, pd.DataFrame) \
            and not isinstance(refdata.index, pd.RangeIndex):
        refdata_features = list(refdata.index)

    if sp.issparse(refdata):
        refdata = refdata.tocsr()
    else:
        refdata = np.asarray(refdata, dtype=float)
    n_features = refdata.shape[0]
    if refdata_features is not None:
        refdata_features = name_list(refdata_features)
    else:
        refdata_features = [f"feature_{i}" for i in range(n_features)]
    if len(refdata_features) != n_features:
        raise ValueError(
            f"refdata_features has {len(refdata_features)} names but refdata has "
            f"{n_features} rows."
        )

    # Cells of the reference in place of anchors: a cell may be in many anchors.
    by_cell = weights @ sp.csr_matrix(
        (np.ones(len(ref_cell1)), (np.arange(len(ref_cell1)), ref_cell1)),
        shape=(len(ref_cell1), len(reference_cells)))
    imputed = np.empty((n_features, len(query_cells)))
    for rows in row_blocks(n_features):
        block = refdata[rows]
        if sp.issparse(block):
            block = block.toarray()
        imputed[rows] = (by_cell @ block.T).T
    return pd.DataFrame(
        imputed, index=list(refdata_features), columns=list(query_cells), copy=False
    )
