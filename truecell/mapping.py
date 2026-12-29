"""Reference mapping, part two — Seurat's ``ProjectUMAP`` / ``MapQuery``.

``transfer.py`` gets you *anchors* between a fixed reference and a query and
carries labels or expression across them. This module does the last thing you
usually want from a reference: **place the query in the reference's own UMAP**,
so the new cells land on the atlas you already know how to read.

A UMAP is not an equation you can apply to a new point; it is a stochastic
optimisation. ``umap-learn`` keeps the fitted model: :func:`truecell.run_umap`
stores it in ``reduction.misc["umap_model"]``, and the model places new points
in the *existing* embedding from their nearest training points, in a short
optimisation with the training points held fixed. Placing a query is
therefore three steps, as in Seurat:

  1. **query → reference PCA.** The query's ``data`` is scaled with the
     *reference's* per-gene means and SDs (clipped at 10) and pushed through the
     reference's loadings, as Seurat's ``ProjectCellEmbeddings`` does. Each
     query cell lands where it would whatever else is in the query.
  2. **nearest reference cells.** Each query cell's nearest reference cells in
     that space, over the chosen dimensions, by cosine distance: 30 of them,
     as Seurat's ``ProjectUMAP`` searches them by default (``k.param``,
     ``annoy.metric``), or as many as the UMAP model was trained with, as
     ``MapQuery`` asks for. The search here is exact; Seurat's default, annoy,
     is approximate.
  3. **reference UMAP.** The fitted model places each query cell from those
     neighbours.

:func:`project_umap` is those three steps. :func:`map_query` is Seurat's
``MapQuery``: :func:`~truecell.transfer_data` the labels onto the query's
metadata, correct the query's projection towards the reference across the
anchors (Seurat's ``IntegrateEmbeddings``, stored as ``ref.pca``), and place
that in the reference UMAP.
"""
from __future__ import annotations

import copy
import warnings
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._utils import drop_meta_columns
from .dimreduc import DimReduc, store_reduction
from .transfer import (
    TransferAnchors,
    _data_feature_names,
    _data_rows,
    _embeddings_by_cell,
    _is_labels,
    _named,
    _project_with_stats,
    _projection_loadings,
    _refuse_sct,
    _row_mean_sd,
    _several,
    _transfer,
    _transfer_weights,
)

_LAYER_IGNORED = (
    "{fn}(layer=...) is ignored and will be removed: the query is projected "
    "from its 'data' layer, scaled with the reference's means and SDs, as "
    "Seurat's ProjectCellEmbeddings does."
)


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------


def project_umap(
    query,
    reference,
    reduction: str = "pca",
    umap_reduction: str = "umap",
    dims: list[int] | range | None = None,
    reduction_name: str = "ref.umap",
    reduction_key: str = "refUMAP_",
    layer: str | None = None,
    query_reduction: str | None = None,
    k_param: int = 30,
    annoy_metric: str = "cosine",
) -> DimReduc:
    """Project a query into a reference's UMAP (Seurat's ``ProjectUMAP``).

    The query is placed in the reference's PCA, its nearest reference cells
    there are found, and the reference's *fitted* UMAP model places it from
    them, so the query cells land in the reference's existing embedding rather
    than in a fresh, unrelated one. Stores the result as
    ``query.reductions[reduction_name]`` and returns it.

    Placing the query in the reference's PCA: by default its ``data`` is scaled
    with the reference's per-gene means and SDs (from the reference's ``data``,
    clipped at 10) and multiplied by the reference's loadings, as Seurat's
    ``ProjectCellEmbeddings`` does. The query needs no ``scale.data``, and a
    cell's place in the PCA does not depend on the rest of the query. (Its UMAP
    coordinates still do: umap-learn drops the weakest neighbour weights, and
    sets how often each one is sampled, against the largest weight in the
    whole query, and it runs 30 epochs instead of 100 above 10,000 query
    cells.) Reference PCA genes the query does not have are left out with a
    warning that names them.
    With ``query_reduction`` the query's own reduction of that name is used
    instead, such as the ``ref.pca`` :func:`map_query` stores: either the same
    components as ``reduction`` (searched over ``dims``), or as many as
    ``dims`` names, taken to be those dimensions. A reduction that records
    which of the reference's dimensions it holds (``misc["ref.dims"]``, as
    :func:`map_query`'s does) gives the default ``dims``, and other ``dims``
    are an error; its columns are read as those dimensions, in that order. A
    reduction from another space than ``reduction`` (such as the ``cca``
    :func:`map_query` stores for cca anchors) is refused.

    The ``k_param`` nearest reference cells are searched over ``dims`` of the
    reference's PCA by ``annoy_metric``, as in Seurat's ``ProjectUMAP``, whose
    defaults these are: they do not follow the metric or the number of
    neighbours the UMAP model was trained with. When ``k_param`` differs from
    the model's ``n_neighbors``, the model places the query from ``k_param``
    neighbours, with a warning, as Seurat does. The search is exact (Seurat's
    default, annoy, is approximate). The neighbours are kept in the result's
    ``misc["neighbors"]`` as positions in ``reference.cell_names()``.

    umap-learn's placement is sensitive to the last digits of the distances:
    moving the query by 1e-7 moves some cells by several units. Compare
    neighbourhoods, not coordinates.

    The reference must already carry both a PCA reduction (``reduction``, for the
    loadings) and a UMAP reduction (``umap_reduction``) fitted with a returnable
    model — i.e. ``run_umap(reference, dims=...)``, which stashes the ``umap-learn`` model
    in ``reduction.misc["umap_model"]``. When the query is projected (no
    ``query_reduction``), an SCTransform reference or query is refused: this
    projects log-normalised ``data``. Map those with
    ``find_transfer_anchors(normalization_method="SCT",
    reference_reduction="pca")`` and :func:`map_query`, which stores the
    ``ref.pca`` this function can place.
    A ``query_reduction`` is placed whatever the normalisation, as Seurat's
    ``ProjectUMAP`` places one.

    Parameters
    ----------
    query           : query Truecell object, normalised like the reference.
    reference       : reference Truecell object carrying the fitted PCA + UMAP.
    reduction       : reference reduction whose loadings project the query
                      (default ``"pca"``).
    umap_reduction  : reference reduction holding the fitted UMAP model (default
                      ``"umap"``).
    dims            : which PCA dimensions to search for neighbours in
                      (0-indexed). Defaults to the ones ``query_reduction``
                      records holding, else to the dimensions the UMAP model
                      was trained on; Seurat's ``ProjectUMAP`` defaults to
                      every dimension of the query's reduction instead.
    reduction_name  : storage key for the projection in ``query.reductions``.
    reduction_key   : prefix for the projected dimension names.
    layer           : no longer used; passing it gives a ``FutureWarning``.
    query_reduction : a reduction on the query, in the space of the reference's
                      ``reduction``, to place instead of projecting its ``data``
                      (Seurat's ``query.reduction``).
    k_param         : how many nearest reference cells place each query cell
                      (Seurat's ``k.param``, 30).
    annoy_metric    : the distance they are searched by: ``"cosine"`` (Seurat's
                      default), ``"euclidean"``, ``"manhattan"`` or
                      ``"hamming"``.

    Returns
    -------
    DimReduc
        The query's cells in the reference UMAP; also stored on ``query``.
    """
    if layer is not None:
        warnings.warn(_LAYER_IGNORED.format(fn="project_umap"), FutureWarning,
                      stacklevel=2)
    if reduction not in reference.reductions:
        raise KeyError(
            f"Reference reduction {reduction!r} not found; run run_pca(reference) "
            "first."
        )
    model = _umap_model(reference, umap_reduction)
    k_param, annoy_metric = _search_args(k_param, annoy_metric, model, umap_reduction)
    ref_all = _embeddings_by_cell(reference, reduction, reference.cell_names())
    held = None
    if query_reduction is not None:
        if query_reduction not in query.reductions:
            raise KeyError(f"Query reduction {query_reduction!r} not found.")
        qmisc = query.reductions[query_reduction].misc or {}
        space = qmisc.get("reference_reduction")
        if space is not None and space != reduction:
            raise ValueError(
                f"The query's {query_reduction!r} lies in the reference's {space!r} "
                f"space, not in {reduction!r}, which project_umap searches. "
                + ("map_query places cca anchors' canonical vectors itself "
                   "(its ref.umap)." if space == "cca" else
                   f"Pass reduction={space!r}.")
            )
        held = qmisc.get("ref.dims")
        held = None if held is None else [int(d) for d in held]
    if dims is None:
        dims = held if held is not None else _model_dims(
            model, reference, reduction, umap_reduction)
    dims = _checked_dims(dims, ref_all.shape[1], reduction)

    if query_reduction is not None:
        query_all = _embeddings_by_cell(query, query_reduction, query.cell_names())
        if held is not None and len(held) == query_all.shape[1]:
            # Its columns are those dimensions, in that order, whatever its width.
            if held != list(dims):
                raise ValueError(
                    f"The query's {query_reduction!r} holds the reference's dimensions "
                    f"{held} (0-based, its misc['ref.dims']), not the ones dims names "
                    f"({list(dims)}). Leave dims out to use them."
                )
            query_pca = query_all
        elif query_all.shape[1] == ref_all.shape[1]:
            query_pca = query_all[:, dims]
        elif query_all.shape[1] == len(dims):
            query_pca = query_all
        else:
            raise ValueError(
                f"The query's {query_reduction!r} has {query_all.shape[1]} "
                f"components, but the reference's {reduction!r} has "
                f"{ref_all.shape[1]} and dims names {len(dims)}. query_reduction "
                "must hold the components of the reference's reduction, or the "
                "ones dims names."
            )
    else:
        query_pca = _project_with_reference_stats(
            query, reference, reduction, stacklevel=3
        )[:, dims]

    coords, neighbors, distances = _place_in_umap(
        query_pca, ref_all[:, dims], reference.cell_names(), reference,
        umap_reduction, model, k_param, annoy_metric,
        hint=f"pass k_param={_trained_k(model)} to place from as many as the "
        "model was trained with",
    )
    return _store_umap(query, coords, reduction_name, reduction_key, {
        "projected_from": umap_reduction,
        "reference_reduction": reduction,
        "reference_dims": dims,
        "query_reduction": query_reduction,
        "query_pca": query_pca,
        "neighbors": neighbors,
        "neighbor_distances": distances,
    })


def map_query(
    anchors: TransferAnchors,
    refdata: str | np.ndarray | list | pd.Series | dict | None = None,
    reference_reduction: str | None = None,
    reduction_model: str | None = "umap",
    reduction_name: str = "ref.umap",
    reduction_key: str = "refUMAP_",
    k_weight: int = 50,
    sd_weight: float = 1.0,
    refdata_features: str | list[str] | dict | None = None,
    layer: str | None = None,
    new_reduction_name: str | None = None,
    projectumap_args: dict | None = None,
    reference_dims: Sequence[int] | None = None,
    query_dims: Sequence[int] | None = None,
) -> pd.DataFrame | dict[str, pd.DataFrame] | None:
    """Annotate and place a query in a reference (Seurat's ``MapQuery``).

    Mirrors ``MapQuery(anchorset, query, reference, refdata = ...,
    reference.reduction = "pca", reduction.model = "umap")``:

    1. :func:`~truecell.transfer_data` carries ``refdata`` across the anchors, and
       — for a categorical label — writes ``predicted.id`` /
       ``prediction.score.*`` straight onto ``query.meta_data``, in place of an
       earlier call's. Several sets of labels go in one call, as a ``dict``: with
       ``refdata={"l1": "celltype.l1", "l2": "celltype.l2", "adt": "ADT"}``, as in
       Seurat, the query gets the columns ``predicted.l1`` and
       ``predicted.l1.score``, the scores of every label as an assay
       ``prediction.score.l1``, the same for ``l2``, and an assay ``adt`` with the
       imputed values.
    2. **The query's projection is corrected towards the reference** (Seurat's
       ``IntegrateEmbeddings``). The query is projected into the reference's
       ``reference_reduction`` as :func:`project_umap` does; each anchor gives
       the offset between its query cell and its reference cell there; and
       each query cell moves by the anchor-weighted sum of those offsets, with
       the weights :func:`~truecell.transfer_data` uses. The result is stored
       as ``query.reductions["ref.pca"]`` (``new_reduction_name``), over the
       anchors' dimensions. A batch shift between query and reference is what
       this removes.
    3. The query is placed in the reference's UMAP from its nearest reference
       cells, searched in ``reference_reduction`` over the anchors' dimensions
       from ``ref.pca``, and stored as ``query.reductions[reduction_name]``.
       As in Seurat's ``MapQuery``, as many neighbours as the UMAP model was
       trained with (its ``n_neighbors``), by cosine distance (see
       :func:`project_umap`). Skipped when ``reduction_model`` is ``None``.

    With ``"cca"`` anchors Seurat skips step 2: the query's canonical vectors
    are stored as ``query.reductions["cca"]``, whatever ``new_reduction_name``
    says (a warning says it is not used), and step 3 searches the neighbours
    among the reference's canonical vectors over the anchors' dimensions. So
    does this.

    The results are written to the query object (the anchors' ``query``)
    once all three steps have run, so a call that fails leaves the query as
    it was. For anchors found without ``reference_reduction``, step 2 projects
    the query's active assay, and refuses an SCTransform assay made active
    after the anchors were found.

    Find the anchors with ``find_transfer_anchors(reference_reduction="pca")``,
    as Seurat's ``MapQuery`` requires: the anchors, their weights and the
    correction then all come from the reference's stored PCA, also when the
    query lacks some of its genes, and with ``normalization_method="SCT"``.
    Anchors found without it come from a PCA computed for them. That is the
    stored one, up to the sign of each component, when ``reference_reduction``
    was run on the anchor features with the default scaling, and the anchors
    were found with ``scale=True`` on features the query has. Otherwise
    ``ref.pca`` is not Seurat's, and a warning says so. With ``"SCT"`` such
    anchors are an error.

    Parameters
    ----------
    anchors             : a :class:`~truecell.TransferAnchors` from
                          :func:`~truecell.find_transfer_anchors`.
    refdata             : reference labels to transfer (metadata column name, or a
                          per-reference-cell array or ``Series``, as
                          :func:`~truecell.transfer_data` takes them) or a 2-D
                          ``features × reference-cells`` matrix to impute, or a
                          ``dict`` of them (above). Pass ``None`` to skip transfer.
    reference_reduction : reference reduction to correct the query in and to
                          search its neighbours in. Default: the one the
                          anchors were found in, else ``"pca"``. Another than
                          the anchors' own is an error.
    reduction_model     : reference reduction holding the fitted UMAP model, or
                          ``None`` to skip the UMAP.
    reduction_name      : storage key for the UMAP projection in
                          ``query.reductions``.
    reduction_key       : prefix for the projected dimension names.
    k_weight, sd_weight : anchor weighting, for the transfer and the correction
                          (``k_weight`` at least 2).
    refdata_features    : row names for imputation output (2-D ``refdata``); by
                          default a ``DataFrame``'s own. A ``dict`` with a ``dict``
                          of ``refdata``.
    layer               : no longer used; passing it gives a ``FutureWarning``.
    new_reduction_name  : storage key for the corrected projection (default
                          ``"ref." + reference_reduction``). Not used with cca
                          anchors, which store ``"cca"``, as Seurat does.
    projectumap_args    : arguments of the neighbour search, as Seurat's
                          ``projectumap.args``: ``annoy_metric`` (see
                          :func:`project_umap`). Not ``k_param``: the number of
                          neighbours is the model's, and Seurat stops on a
                          ``k.param`` there too.
    reference_dims      : which dimensions of ``reference_reduction`` to search the
                          neighbours in for step 3 (0-based). Default: the anchors'.
                          They change the UMAP only. Not used with cca anchors.
    query_dims          : which columns of ``ref.pca`` to compare them with, one for
                          each. Default: those that hold ``reference_dims``.

    Returns
    -------
    pandas.DataFrame, a dict of them, or None
        The transferred predictions (classification) or imputed expression
        (imputation), a ``dict`` for a ``dict``; ``None`` when ``refdata`` is not
        given.
    """
    if layer is not None:
        warnings.warn(_LAYER_IGNORED.format(fn="map_query"), FutureWarning,
                      stacklevel=2)
    anchors._check_cells()
    query = anchors.query
    reference = anchors.reference
    search = dict(projectumap_args or {})
    if "k_param" in search:
        raise TypeError(
            "projectumap_args cannot set k_param: map_query places each query "
            "cell from as many reference cells as the UMAP model was trained "
            "with, as Seurat's MapQuery does (it stops on a k.param in "
            "projectumap.args). Use project_umap(query_reduction=...) to place "
            "from another number."
        )
    unknown = set(search) - {"annoy_metric"}
    if unknown:
        raise TypeError(
            f"projectumap_args takes annoy_metric, not {', '.join(sorted(unknown))}."
        )
    annoy_metric = search.get("annoy_metric", "cosine")
    if annoy_metric not in _SEARCH_METRICS:
        raise ValueError(
            f"annoy_metric must be one of {', '.join(_SEARCH_METRICS)}, not "
            f"{annoy_metric!r}."
        )
    if anchors.reduction != "pcaproject" and new_reduction_name not in (None, "cca"):
        warnings.warn(
            f"new_reduction_name={new_reduction_name!r} is not used with cca "
            "anchors: the query's canonical vectors are stored as 'cca', as "
            "Seurat's MapQuery stores them.",
            stacklevel=2,
        )
    own = anchors.reference_reduction
    if own is not None and reference_reduction not in (None, own):
        raise ValueError(
            f"The anchors were found in the reference's {own!r}, not in "
            f"{reference_reduction!r}, so the query cannot be corrected there with "
            f"them. Leave reference_reduction out, or find the anchors with "
            f"reference_reduction={reference_reduction!r}."
        )
    if anchors.normalization_method == "SCT" and own is None:
        raise ValueError(
            "map_query needs SCTransform anchors found in the reference's own PCA: "
            "find_transfer_anchors(normalization_method='SCT', "
            "reference_reduction='pca'). Seurat's MapQuery stops here too. "
            "transfer_data takes these anchors."
        )
    if getattr(anchors, "project_query", False):
        raise ValueError(
            "map_query needs anchors in the reference's PCA, and these were found in the "
            "query's (project_query=True). transfer_data takes them. For the UMAP, find the "
            "anchors with find_transfer_anchors(reference_reduction='pca')."
        )
    several = _several(refdata, refdata_features)
    for name in several or ():
        _check_assay_names(query, name)
    reference_reduction = reference_reduction or own or "pca"
    model = _umap_model(reference, reduction_model) if reduction_model else None
    if own is not None:
        space = own
        ref_emb, dims = np.asarray(anchors.reference_embedding), list(anchors.dim_indices)
    elif anchors.reduction == "pcaproject":
        space = reference_reduction
        ref_emb, dims = _anchor_dims_in(anchors, reference_reduction)
    else:
        # MapQuery on cca anchors: no correction; the canonical vectors are
        # the query's reduction and the space the neighbours are searched in.
        space = "cca"
        ref_emb = np.asarray(anchors.reference_embedding)
        dims = list(anchors.dim_indices)
    ref_search, ref_dims, query_columns = _search_dims(
        anchors, reference_reduction, ref_emb, dims, reference_dims, query_dims)

    # Every step runs before anything is written to the query, so a call that
    # fails leaves it as it was.
    # TransferData's weights, which MapQuery hands IntegrateEmbeddings too.
    weights = None
    if refdata is not None or anchors.reduction == "pcaproject":
        weights = _transfer_weights(anchors, k_weight, sd_weight)
    predictions: pd.DataFrame | None = None
    found: dict[str, pd.DataFrame] = {}
    if several is not None:
        assert weights is not None
        for name, (one, features) in several.items():
            found[name] = _transfer(anchors, one, weights, features)
    elif refdata is not None:
        assert weights is not None
        predictions = _transfer(anchors, refdata, weights, refdata_features)
    if anchors.reduction == "pcaproject":
        assert weights is not None
        name = new_reduction_name or f"ref.{reference_reduction}"
        corrected = _integrate_embeddings(
            anchors, ref_emb, dims, reference_reduction, weights
        )
    else:
        name = "cca"
        corrected = np.asarray(anchors.query_embedding)
    placed = None
    if model is not None:
        assert reduction_model is not None
        placed = _place_in_umap(
            corrected[:, query_columns], ref_search, reference.cell_names(), reference,
            reduction_model, model, _trained_k(model), annoy_metric, hint="",
        )

    if predictions is not None and _is_labels(reference, refdata):
        # Write predicted.id / prediction.score.* onto the query metadata,
        # as Seurat's MapQuery does. Imputation output is returned, not stored.
        # An earlier call's scores, for other labels, go.
        drop_meta_columns(query, "prediction.score.")
        for col in predictions.columns:
            query.meta_data[col] = (
                predictions[col].reindex(query.meta_data.index).to_numpy()
            )
    if several is not None:
        for label, table in found.items():
            _store_transferred(query, label, table, _is_labels(reference, several[label][0]))
    key = name.replace(".", "").replace("_", "") + "_"
    store_reduction(query, name, DimReduc(
        cell_embeddings=corrected,
        cell_names=query.cell_names(),
        feature_names=[f"{key}{i + 1}" for i in range(corrected.shape[1])],
        assay_used=getattr(anchors, "query_assay", None) or query.active_assay,
        key=key,
        # Seurat records ref.dims on ref.pca only: cca's columns are the
        # anchors' canonical vectors, not dimensions of the reference's PCA.
        misc=({"ref.dims": dims, "reference_reduction": space}
              if space == reference_reduction else {"reference_reduction": space}),
    ))
    if placed is not None:
        coords, neighbors, distances = placed
        _store_umap(query, coords, reduction_name, reduction_key, {
            "projected_from": reduction_model,
            "reference_reduction": space,
            "reference_dims": ref_dims,
            "query_reduction": name,
            "query_pca": corrected[:, query_columns],
            "neighbors": neighbors,
            "neighbor_distances": distances,
        })
    return predictions if several is None else found


# ----------------------------------------------------------------------
# Internals
# ----------------------------------------------------------------------


def _search_dims(anchors: TransferAnchors, reference_reduction: str, ref_emb: np.ndarray,
                 dims: list[int], reference_dims, query_dims):
    """``MapQuery``'s ``reference.dims`` and ``query.dims``, for the UMAP's neighbours.

    Returns the reference's cells over ``reference_dims``, the dimensions themselves, and
    the columns of the corrected query to compare with them (which holds ``dims``).
    """
    every = list(range(len(dims)))
    if reference_dims is None and query_dims is None:
        return ref_emb, dims, every
    if anchors.reduction != "pcaproject":
        warnings.warn("reference_dims and query_dims are not used with cca anchors: the "
                      "neighbours are searched in all of the anchors' canonical vectors, as in "
                      "Seurat.", stacklevel=3)
        return ref_emb, dims, every
    if reference_dims is None:
        chosen, embedding = dims, ref_emb
    else:
        whole = _embeddings_by_cell(anchors.reference, reference_reduction,
                                    anchors.reference.cell_names())
        chosen = _checked_dims(reference_dims, whole.shape[1], reference_reduction)
        embedding = whole[:, chosen]
    if query_dims is None:
        other = [d for d in chosen if d not in dims]
        if other:
            raise ValueError(
                f"reference_dims has {other}, which the anchors do not use: the corrected query "
                f"holds dimensions {dims} (0-based). Take some of those, or find the anchors "
                "with more dims.")
        return embedding, chosen, [dims.index(d) for d in chosen]
    columns = _checked_dims(query_dims, len(dims), "corrected projection", role="query")
    if len(columns) != len(chosen):
        raise ValueError(
            f"query_dims has {len(columns)} dimensions and reference_dims {len(chosen)}; the "
            "neighbours need the same number. Without query_dims, the columns that hold "
            "reference_dims are used.")
    return embedding, chosen, columns


# What an assay written by map_query has in its misc, so that a later call may replace it.
_TRANSFERRED = "map_query"


def _check_assay_names(query, name: str) -> None:
    """Stop where writing the results called ``name`` would replace an assay of the user's."""
    for assay in (name, f"prediction.score.{name}"):
        held = query.assays.get(assay)
        if held is not None and _TRANSFERRED not in (getattr(held, "misc", None) or {}):
            raise ValueError(
                f"The query already has an assay {assay!r}, which refdata[{name!r}] could "
                "replace. Give that entry of refdata another name.")


def _store_transferred(query, name: str, table: pd.DataFrame, labels: bool) -> None:
    """One entry of a dict of refdata on the query, as ``TransferData(query = )`` stores it."""
    from .assay import Assay

    if labels:
        ours = table.reindex(query.meta_data.index)
        query.meta_data[f"predicted.{name}.score"] = ours["prediction.score.max"].to_numpy()
        query.meta_data[f"predicted.{name}"] = ours["predicted.id"].to_numpy()
        prefix = "prediction.score."
        table = table.iloc[:, 1:-1].T
        table.index = [column[len(prefix):] for column in table.index]
        name = prefix + name
    query.assays[name] = Assay(
        data=table.to_numpy(float), feature_names=list(table.index),
        cell_names=list(table.columns), misc={_TRANSFERRED: True})


def _umap_model(reference, umap_reduction: str):
    if umap_reduction not in reference.reductions:
        raise KeyError(
            f"Reference reduction {umap_reduction!r} not found; run "
            "run_umap(reference, dims=...) first."
        )
    model = reference.reductions[umap_reduction].misc.get("umap_model")
    if model is None:
        raise ValueError(
            f"Reference reduction {umap_reduction!r} has no fitted UMAP model in "
            "misc['umap_model']; run_umap(reference, dims=...) must be run from a reduction "
            "(not a graph) so the model is stored for transform-only projection."
        )
    if getattr(model, "densmap", False):
        raise ValueError(
            f"The UMAP in {umap_reduction!r} was made with densmap=True, and umap-learn cannot "
            "place new cells in a densMAP. Run run_umap(reference, dims=...) without it, under "
            "another reduction_name to keep both.")
    _umap_cells(reference, umap_reduction, model)
    return model


def _umap_cells(reference, umap_reduction: str, model, role: str = "reference") -> list[str]:
    """The cells the UMAP model was trained on, in its row order.

    ``role`` is what the caller's user knows ``reference`` as, for the message.
    """
    umap_cells = list(reference.reductions[umap_reduction].cells())
    n_train = int(np.asarray(model.embedding_).shape[0])
    if len(umap_cells) != n_train:
        raise ValueError(
            f"The UMAP model in {umap_reduction!r} was trained on {n_train} "
            f"cells, but the reduction holds {len(umap_cells)}: the {role} "
            f"was subset after run_umap. Run run_umap({role}, dims=...) again."
        )
    return umap_cells


def _trained_k(model) -> int:
    """The number of neighbours the UMAP model was trained with."""
    return int(getattr(model, "_n_neighbors", None) or model.n_neighbors)


def _checked_dims(dims, n_components: int, reduction: str,
                  role: str = "reference") -> list[int]:
    if not isinstance(dims, Iterable):
        hint = (f"; the first {dims} are range({dims})"
                if isinstance(dims, (int, np.integer)) else "")
        raise TypeError(
            f"dims must be a list or range of 0-based dimensions, not {dims}{hint}."
        )
    dims = [int(d) for d in dims]
    if not dims:
        raise ValueError("dims is empty.")
    if min(dims) < 0 or max(dims) >= n_components:
        raise ValueError(
            f"dims must be 0-based dimensions of the {role}'s {reduction!r}, "
            f"which has {n_components}."
        )
    return dims


def _model_dims(model, reference, reduction: str, umap_reduction: str) -> list[int]:
    """The dimensions of ``reduction`` the UMAP model was trained on.

    Read off the model's stored training data: each of its columns has to be a
    column of the reference's ``reduction``, in the UMAP's cell order.
    """
    genes = (reference.reductions[umap_reduction].misc or {}).get("umap_features")
    if genes:
        raise ValueError(
            f"The UMAP in {umap_reduction!r} was made from features, not from {reduction!r}, so "
            f"the dimensions of {reduction!r} to search the neighbours in are not known. Pass "
            "dims=.")
    raw = getattr(model, "_raw_data", None)
    cells = reference.reductions[umap_reduction].cells()
    emb = _embeddings_by_cell(reference, reduction, cells).astype(np.float32)
    if (raw is None or sp.issparse(raw) or np.ndim(raw) != 2
            or raw.shape[0] != emb.shape[0]):
        raise ValueError(
            f"Cannot tell which dimensions of the reference's {reduction!r} the "
            f"UMAP model in {umap_reduction!r} was trained on; pass dims=."
        )
    raw = np.asarray(raw, dtype=np.float32)
    n_in = raw.shape[1]
    if n_in <= emb.shape[1] and np.array_equal(emb[:, :n_in], raw):
        return list(range(n_in))
    found = []
    for j in range(n_in):
        hit = [c for c in range(emb.shape[1]) if np.array_equal(emb[:, c], raw[:, j])]
        if not hit:
            raise ValueError(
                f"The UMAP model in {umap_reduction!r} was not trained on the "
                f"reference's {reduction!r} as it is now (its input column "
                f"{j + 1} is none of its dimensions). Pass dims=, or run "
                f"run_umap(reference, dims=..., reduction={reduction!r}) again."
            )
        found.append(hit[0])
    return found


_SEARCH_METRICS = ("cosine", "euclidean", "manhattan", "hamming")


def _search_args(k_param, annoy_metric, model, umap_reduction: str) -> tuple[int, str]:
    """``ProjectUMAP``'s ``k.param`` and ``annoy.metric``, checked against the model."""
    if annoy_metric not in _SEARCH_METRICS:
        raise ValueError(
            f"annoy_metric must be one of {', '.join(_SEARCH_METRICS)}, not "
            f"{annoy_metric!r}."
        )
    if isinstance(k_param, bool) or not isinstance(k_param, (int, np.integer)) or k_param < 1:
        raise ValueError(f"k_param must be a positive integer, not {k_param!r}.")
    n_train = int(np.asarray(model.embedding_).shape[0])
    if k_param > n_train:
        raise ValueError(
            f"k_param={k_param} is more than the {n_train} reference cells the "
            f"UMAP model in {umap_reduction!r} was trained on."
        )
    return int(k_param), annoy_metric


def _place_in_umap(
    query_emb: np.ndarray,
    ref_emb: np.ndarray,
    ref_cells,
    reference,
    umap_reduction: str,
    model,
    k: int,
    metric: str,
    hint: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seurat's ``ProjectUMAP``: place query cells from their nearest reference cells.

    ``ref_emb`` (rows in the order of ``ref_cells``) and ``query_emb`` are the
    same space. Each query cell's ``k`` nearest reference cells by ``metric``
    are searched exactly, and the model places the cell from them
    (:func:`_place_from_neighbours`; ``hint`` goes into its warning). Returns
    the coordinates, and the neighbours as positions in
    ``reference.cell_names()`` with their distances. The caller's caller is
    the one a warning points at.
    """
    from sklearn.neighbors import NearestNeighbors

    umap_cells = _umap_cells(reference, umap_reduction, model)
    ref_cells = list(ref_cells)
    if ref_cells != umap_cells:
        pos = {c: i for i, c in enumerate(ref_cells)}
        missing = [c for c in umap_cells if c not in pos]
        if missing:
            raise ValueError(
                f"The UMAP in {umap_reduction!r} holds cells the reference "
                f"does not: {_named(missing)}."
            )
        ref_emb = ref_emb[[pos[c] for c in umap_cells]]

    search = NearestNeighbors(n_neighbors=k, metric=metric, algorithm="brute")
    search.fit(np.asarray(ref_emb, dtype=np.float64))
    distances, idx = search.kneighbors(np.asarray(query_emb, dtype=np.float64))
    coords = _place_from_neighbours(idx, distances, model, umap_reduction, hint,
                                    stacklevel=4)
    ref_pos = {c: i for i, c in enumerate(reference.cell_names())}
    to_reference = np.array([ref_pos[c] for c in umap_cells])
    return coords, to_reference[idx], distances


def _place_from_neighbours(
    idx: np.ndarray,
    distances: np.ndarray,
    model,
    umap_reduction: str,
    hint: str,
    stacklevel: int,
    role: str = "reference",
) -> np.ndarray:
    """Place cells with a UMAP model from given neighbours (``RunUMAP``'s ``uwot-predict``).

    ``idx`` holds each cell's neighbours as rows of the data the model was
    trained on, and ``distances`` their distances. When there are not as many
    as the model was trained with, the model places from those it is given,
    with a warning, as Seurat does (``hint`` says how to avoid it).
    """
    k = idx.shape[1]
    trained_k = _trained_k(model)
    if k != trained_k:
        warnings.warn(
            f"Cells are placed from their {k} nearest {role} cells, but the "
            f"UMAP model in {umap_reduction!r} was trained with {trained_k} "
            f"neighbours. Seurat warns about this too and places from {k}; "
            f"{hint}.",
            stacklevel=stacklevel,
        )
    n_train = int(np.asarray(model.embedding_).shape[0])
    graph = sp.csr_matrix(
        (np.asarray(distances, dtype=np.float64).ravel(), np.asarray(idx).ravel(),
         np.arange(0, idx.size + 1, k)),
        shape=(idx.shape[0], n_train),
    )
    placer = copy.copy(model)
    placer.metric = "precomputed"
    placer.n_neighbors = placer._n_neighbors = k     # Seurat: model$n_neighbors <- k
    # umap-learn drops neighbours at or past the model metric's "disconnection
    # distance" (2 for cosine), which would drop every Euclidean distance past
    # 2; uwot, which Seurat places with, keeps every neighbour it is given.
    placer._disconnection_distance = np.inf
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Transforming new data with precomputed metric"
        )
        return np.asarray(placer.transform(graph))


def _store_umap(query, coords, reduction_name, reduction_key, misc) -> DimReduc:
    dim_names = [f"{reduction_key}{i + 1}" for i in range(coords.shape[1])]
    projected = DimReduc(
        cell_embeddings=coords,
        cell_names=query.cell_names(),
        feature_names=dim_names,
        assay_used=query.active_assay,
        key=reduction_key,
        misc=misc,
    )
    store_reduction(query, reduction_name, projected)
    return projected


def _project_with_reference_stats(
    query,
    reference,
    reduction: str,
    dims: list[int] | None = None,
    scale: bool = True,
    stacklevel: int = 3,
) -> np.ndarray:
    """Seurat's ``ProjectCellEmbeddings``: the query in the reference's PCA.

    The query's ``data`` is scaled with the reference's per-gene mean and SD
    (from the reference's ``data``), clipped above at 10, and multiplied by the
    reference's loadings. Returns ``n_query × len(dims)`` (all components when
    ``dims`` is ``None``). Genes the reference PCA has but either object's
    ``data`` lacks are left out with a warning: Seurat drops them without one,
    which is how a projection on a fraction of its genes went unnoticed.
    ``stacklevel`` points the warning at the caller's caller. An SCTransform
    reference or query is refused, as ``FindTransferAnchors`` refuses either
    without ``normalization.method = "SCT"``.
    """
    _refuse_sct(reference, "reference", "Projecting a query")
    _refuse_sct(query, "query", "Projecting a query")
    features, loadings, _, _ = _projection_loadings(
        reference, reduction,
        set(_data_feature_names(reference, "reference"))
        & set(_data_feature_names(query, "query")),
        "the 'data' layer of the query (or the reference)", stacklevel + 1,
    )
    if dims is not None:
        loadings = loadings[:, list(dims)]
    mean, sd = _row_mean_sd(_data_rows(reference, features), scale)
    return _project_with_stats(query, features, mean, sd, loadings)


def _anchor_dims_in(
    anchors: TransferAnchors, reference_reduction: str
) -> tuple[np.ndarray, list[int]]:
    """The reference's ``reference_reduction`` over the anchors' dimensions."""
    reference = anchors.reference
    if reference_reduction not in reference.reductions:
        raise KeyError(
            f"Reference reduction {reference_reduction!r} not found; run "
            "run_pca(reference) first."
        )
    ref_all = _embeddings_by_cell(reference, reference_reduction, reference.cell_names())
    dims = list(anchors.dim_indices)
    if max(dims) >= ref_all.shape[1]:
        # Seurat's FindTransferAnchors stops on this with reference.reduction.
        raise ValueError(
            f"The anchors use dimension {max(dims) + 1}, but the reference's "
            f"{reference_reduction!r} has {ref_all.shape[1]}. Find the anchors "
            f"with dims={ref_all.shape[1]} or fewer, or run run_pca(reference) "
            "with more components."
        )
    return ref_all[:, dims], dims


def _integrate_embeddings(
    anchors: TransferAnchors,
    ref_emb: np.ndarray,
    dims: list[int],
    reference_reduction: str,
    weights: sp.csr_matrix,
) -> np.ndarray:
    """Seurat's ``IntegrateEmbeddings`` for transfer anchors: ``n_query × dims``.

    ``Q − W (Q[query anchor] − R[reference anchor])``: ``R`` is the reference's
    own embedding (``ref_emb``) and ``Q`` the query's projection into it, both
    over the anchors' dimensions, and ``W`` the anchor weights ``TransferData``
    uses (``MapQuery`` hands ``IntegrateEmbeddings`` that same matrix). Called
    from :func:`map_query` only; its warnings point at map_query's caller.
    Anchors found in a stored reduction already hold ``Q``.
    """
    if anchors.reference_reduction is not None:
        query_emb = np.asarray(anchors.query_embedding)
    else:
        _check_anchor_space(anchors, ref_emb, reference_reduction, stacklevel=4)
        reference, query = anchors._on_assays()
        query_emb = _project_with_reference_stats(
            query, reference, reference_reduction, dims=dims,
            scale=anchors.scale, stacklevel=4,
        )
    cell1 = anchors.anchors["cell1"].to_numpy(dtype=int)
    cell2 = anchors.anchors["cell2"].to_numpy(dtype=int)
    # weights: (n_query × n_anchor)
    offsets = query_emb[cell2] - ref_emb[cell1]  # (n_anchor × dims)
    return query_emb - weights @ offsets


def _check_anchor_space(
    anchors: TransferAnchors, ref_emb: np.ndarray, reduction: str, stacklevel: int
) -> None:
    """Warn when the anchors' reference PCA is not ``reduction``, up to sign.

    Seurat's ``MapQuery`` finds its anchors in the reference's own PCA;
    :func:`~truecell.find_transfer_anchors` computes one unless it is given
    ``reference_reduction``. They agree when the
    reduction was run on the anchor features with the default scaling, and the
    anchors were found with ``scale=True`` on features the query has.
    """
    anchor_ref = anchors.reference_embedding
    if anchor_ref is None or np.shape(anchor_ref) != ref_emb.shape:
        worst = np.inf
    else:
        anchor_ref = np.asarray(anchor_ref)
        worst = max(
            min(np.abs(a - r).max(), np.abs(a + r).max())
            for a, r in zip(anchor_ref.T, ref_emb.T)
        )
    if worst <= 1e-6 * max(float(np.abs(ref_emb).max()), 1.0):
        return
    reasons = []
    if not anchors.scale:
        reasons.append("the anchors were found with scale=False")
    # the genes the reduction was run on, not those project_dim added
    used = anchors.reference.reductions[reduction].features(projected=False)
    missing = set(used) - set(anchors.projection_features)
    if missing:
        reasons.append(
            f"{len(missing)} of the reduction's genes are not among the anchors' "
            "features (the query may lack them)"
        )
    why = f" ({'; '.join(reasons)})" if reasons else ""
    warnings.warn(
        f"The anchors were found in a reference PCA that is not the reference's "
        f"{reduction!r}{why}. ref.pca is corrected in {reduction!r} with those "
        "anchors and their weights, so it is not what Seurat's MapQuery gives: "
        "MapQuery finds the anchors in the reference's own PCA. Find them with "
        f"find_transfer_anchors(reference_reduction={reduction!r}).",
        stacklevel=stacklevel,
    )
