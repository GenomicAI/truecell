"""Batch correction & integration.

Mirrors Seurat's RunHarmony() (via the harmony R package) and the Seurat v5
IntegrateLayers() dispatch API.
"""
from __future__ import annotations

import copy
import warnings
from typing import Optional, Union

import numpy as np
import pandas as pd

from ._utils import name_list
from .dimreduc import DimReduc, store_reduction


def run_harmony(
    seurat,
    group_by: Union[str, list[str]],
    reduction: str = "pca",
    dims: Optional[Union[list[int], range]] = None,
    reduction_name: str = "harmony",
    reduction_key: str = "harmony_",
    theta: Optional[Union[float, list[float]]] = None,
    lambda_: Optional[Union[float, list[float]]] = None,
    sigma: float = 0.1,
    nclust: Optional[int] = None,
    max_iter_harmony: int = 10,
    assay: Optional[str] = None,
    seed: int = 0,
    tau: float = 0,
    block_size: float = 0.05,
    max_iter_cluster: int | None = None,
    epsilon_cluster: float | None = None,
    epsilon_harmony: float | None = None,
) -> None:
    """Run Harmony batch correction on an existing reduction.

    Mirrors R's ``RunHarmony(obj, group.by.vars = "batch")``. Takes the cell
    embeddings of ``reduction`` (PCA by default), removes batch effects with
    ``harmonypy``, and stores the corrected embeddings as a new DimReduc under
    ``reduction_name`` — same shape as the input, so it can be passed straight
    to ``find_neighbors(reduction="harmony", dims=...)`` /
    ``run_umap(reduction="harmony", dims=...)``.

    Parameters
    ----------
    group_by         : metadata column(s) identifying the batch(es) to correct
    reduction        : source reduction to correct (default 'pca')
    dims             : which dimensions of ``reduction`` to use (0-indexed;
                       default all available)
    reduction_name   : storage key for the corrected reduction
    theta            : diversity clustering penalty (harmonypy default when None)
    lambda_          : ridge regression penalty (harmonypy default when None)
    sigma            : soft-clustering width
    nclust           : number of Harmony clusters (one per 30 cells, from 1 to 100,
                       when None)
    max_iter_harmony : maximum Harmony iterations
    seed             : random seed for reproducibility
    tau              : protects small batches from being corrected too much: ``theta``
                       shrinks for a batch with few cells per cluster next to ``tau``.
                       0, the default, leaves ``theta`` as it is
    block_size       : share of the cells reassigned at a time while clustering
    max_iter_cluster : most rounds of clustering in one Harmony iteration
                       (harmonypy's default when None, 4 in harmonypy 2)
    epsilon_cluster  : relative change at which the clustering stops (harmonypy's
                       default when None, 1e-3 in harmonypy 2)
    epsilon_harmony  : relative change at which Harmony stops (harmonypy's default
                       when None, 1e-2 in harmonypy 2)

    Notes
    -----
    The defaults are those of harmonypy 2 and of R's ``RunHarmony``. Seurat's
    ``HarmonyIntegration`` sets two of them itself: ``max_iter_cluster=20,
    epsilon_cluster=1e-5`` gives its settings. The seed changes the result more than they do.

    harmonypy before 2.0 is the older Harmony 1, which corrects every cluster with the same
    strength. It gives another result than Seurat, and a warning.
    """
    try:
        import harmonypy
    except ImportError as exc:  # pragma: no cover - exercised only without the dep
        raise ImportError(
            "run_harmony requires 'harmonypy'. Install it with "
            "`pip install truecell[integration]` or `pip install harmonypy`."
        ) from exc

    _warn_harmony_1()
    assay_name = assay or seurat.active_assay

    if reduction not in seurat.reductions:
        raise KeyError(
            f"Reduction '{reduction}' not found. Run run_pca() first."
        )
    from .neighbors import _rows_by_cell

    # Harmony's RunHarmony.Seurat records the assay of the reduction it
    # corrected, DefaultAssay(object[[reduction.use]]), not the active one.
    assay_name = seurat.reductions[reduction].assay_used or assay_name

    # The reduction's rows by cell name, in the object's order (#291). Harmony's
    # RunHarmony works on the reduction's cells, with their metadata; so does this.
    rows, cells = _rows_by_cell(seurat, reduction, "run_harmony")
    dr = seurat.reductions[reduction]
    embeddings = np.asarray(dr.cell_embeddings)[rows]  # (cells × dims)

    if dims is not None:
        embeddings = embeddings[:, list(dims)]

    group_vars = [group_by] if isinstance(group_by, str) else list(group_by)
    missing = [g for g in group_vars if g not in seurat.meta_data.columns]
    if missing:
        raise KeyError(
            f"group_by column(s) {missing} not found in meta_data."
        )
    meta = seurat.meta_data.loc[cells, group_vars]
    _check_labelled(meta)

    n_cells = embeddings.shape[0]

    # harmonypy's own default, except that its N / 30 rounds to 0 below 15 cells.
    if nclust is None:
        nclust = max(1, int(min(round(n_cells / 30.0), 100)))
    # One width per cluster: harmonypy fails on a single number with one cluster.
    widths = np.repeat(float(sigma), nclust) if np.ndim(sigma) == 0 else sigma

    # harmonypy's names for the settings left to its own defaults unless given.
    asked = {name: value for name, value in (
        ("max_iter_kmeans", max_iter_cluster), ("epsilon_cluster", epsilon_cluster),
        ("epsilon_harmony", epsilon_harmony)) if value is not None}

    # harmonypy before 2.0 draws from NumPy's global generator. The caller's own
    # random numbers go on afterwards where they were.
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        harmony_obj = harmonypy.run_harmony(
            embeddings,
            meta,
            group_vars,
            theta=theta,
            lamb=lambda_,
            sigma=widths,
            nclust=nclust,
            max_iter_harmony=max_iter_harmony,
            random_state=seed,
            tau=tau,
            block_size=block_size,
            **asked,
        )
    finally:
        np.random.set_state(state)
    # harmonypy stores corrected embeddings as (dims × cells); orient robustly
    # to (cells × dims) by matching the known cell count.
    corrected = np.asarray(harmony_obj.Z_corr)
    if corrected.shape[0] != n_cells and corrected.shape[1] == n_cells:
        corrected = corrected.T

    dim_names = [f"{reduction_key}{i + 1}" for i in range(corrected.shape[1])]

    store_reduction(seurat, reduction_name, DimReduc(
        cell_embeddings=corrected,
        assay_used=assay_name,
        key=reduction_key,
        cell_names=cells,
        feature_names=dim_names,
    ))


def _warn_harmony_1() -> None:
    """Say that harmonypy before 2.0 is another method than the one Seurat runs."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        installed = version("harmonypy")
    except PackageNotFoundError:
        return
    if installed.split(".")[0] in ("0", "1"):
        warnings.warn(
            f"harmonypy {installed} is Harmony 1, which corrects every cluster with the same "
            "strength. Seurat runs Harmony 2, and the results differ clearly. "
            'Install harmonypy 2.0 or newer: pip install "harmonypy>=2".',
            UserWarning, stacklevel=3)


def integrate_layers(
    seurat,
    method: str = "harmony",
    orig_reduction: str = "pca",
    new_reduction: Optional[str] = None,
    group_by: Optional[Union[str, list[str]]] = None,
    assay: Optional[str] = None,
    normalization_method: str = "LogNormalize",
    **kwargs,
) -> None:
    """Integrate layers/batches (Seurat v5 ``IntegrateLayers`` dispatch API).

    Mirrors ``IntegrateLayers(obj, method = HarmonyIntegration,
    orig.reduction = "pca")``. A thin dispatcher over the individual
    integration routines.

    Parameters
    ----------
    method         : 'harmony', 'cca', or 'rpca'.
    orig_reduction : reduction to integrate (default 'pca'). Every method
                     corrects this reduction and writes a new one of the same
                     shape — the anchor methods included, which is what makes
                     them interchangeable with Harmony here.
    new_reduction  : storage key for the integrated reduction
                     (defaults to '{method}')
    group_by       : batch column identifying the layers/batches to integrate
                     (required for every method). It must hold at least two
                     batches, or ``ValueError`` is raised, as in Seurat.
    assay          : assay to integrate (default: the active assay). As in
                     ``IntegrateLayers(assay = ...)``, CCA and RPCA find their
                     anchors in this assay, whichever assay is active; the
                     object's active assay is left as it was.
    normalization_method : CCA and RPCA only: ``"LogNormalize"`` (default) or
                     ``"SCT"``, for an assay :func:`~truecell.sctransform` made from split
                     counts or a merge of such assays. The anchors are then found on its
                     Pearson residuals. ``anchor_features`` is a number of genes to
                     choose with :func:`~truecell.select_sct_integration_features` (3000),
                     or their names; only those in ``scale.data`` are used, as in Seurat.
                     Without it such an assay is treated as log-normalised expression, with
                     a warning. Harmony corrects the reduction alone and does not use it.
    **kwargs       : passed to ``run_harmony`` (Harmony) or to
                     ``find_integration_anchors`` (CCA, RPCA), which also take
                     ``k_weight``, ``sd_weight``, ``dims_to_integrate``,
                     ``sample_tree``, ``preserve_order`` and ``weight_reduction`` of
                     ``integrate_embeddings``; the last can be the name of a
                     reduction of the object. Batches are numbered in the order
                     they first appear in ``group_by``; ``reference=0`` corrects
                     every batch onto the first, and ``reference=[0, 2]`` combines
                     two and corrects the others onto them. ``seed`` changes
                     the result only with Harmony: the anchor methods are
                     exact, as in Seurat, whose ``IntegrateLayers`` takes no seed.
    """
    if normalization_method not in ("LogNormalize", "SCT"):
        raise ValueError("normalization_method must be one of LogNormalize, SCT, not "
                         f"{normalization_method!r}.")
    method = method.lower()
    new_reduction = new_reduction or method

    if method in ("harmony", "harmonyintegration"):
        if group_by is None:
            raise ValueError("method='harmony' requires group_by (batch column).")
        _check_two_batches(seurat, group_by, orig_reduction)
        run_harmony(
            seurat,
            group_by=group_by,
            reduction=orig_reduction,
            reduction_name=new_reduction,
            assay=assay,
            **kwargs,
        )
    elif method in ("cca", "rpca", "ccaintegration", "rpcaintegration"):
        if group_by is None:
            raise ValueError(
                f"method={method!r} requires group_by (batch column)."
            )
        _check_two_batches(seurat, group_by, orig_reduction, assay or seurat.active_assay)
        reduction = "rpca" if method.startswith("rpca") else "cca"
        _integrate_anchor_reduction(
            seurat,
            group_by=group_by,
            reduction=reduction,
            new_reduction=new_reduction,
            orig_reduction=orig_reduction,
            assay=assay,
            normalization_method=normalization_method,
            **kwargs,
        )
    else:
        raise ValueError(
            f"Unknown integration method {method!r}. "
            "Supported: 'harmony', 'cca', 'rpca'."
        )


def _check_two_batches(seurat, group_by: str | list[str], reduction: str,
                       assay: str | None = None) -> None:
    """Stop when ``group_by`` puts every cell in one batch, as ``IntegrateLayers`` does
    for every method. Only the cells of ``reduction``, the one corrected, count, and of
    those the ones ``assay`` has, if given. Of several columns, Harmony's covariates,
    one must vary."""
    columns = [group_by] if isinstance(group_by, str) else list(group_by)
    missing = [c for c in columns if c not in seurat.meta_data.columns]
    if missing:
        raise KeyError(f"group_by column(s) {missing} not found in meta_data.")
    batches = seurat.meta_data[columns]
    if reduction in seurat.reductions:
        batches = batches[batches.index.isin(seurat.reductions[reduction].cells())]
    if assay is not None and assay in seurat.assays:
        batches = batches[batches.index.isin(seurat.assays[assay].cells())]
    if len(batches.dropna(how="all").drop_duplicates()) < 2:
        raise ValueError(f"group_by={group_by!r} has < 2 levels; nothing to integrate.")
    _check_labelled(batches)


def _check_labelled(batches: pd.DataFrame) -> None:
    """Stop when a cell has no batch: it can be neither integrated nor left as it is."""
    for column, blank in batches.isna().sum().items():
        if blank:
            raise ValueError(
                f"group_by column {column!r} has no value for {blank} of the {len(batches)} "
                "cells to integrate. Fill it in, or subset to the cells that have one.")


def _sct_anchor_features(obj, assay: str, wanted) -> list[str]:
    """The genes ``IntegrateLayers`` uses on an SCT assay: the ones named, or the consensus of
    its models, that ``scale.data`` holds."""
    from .sct_residuals import _sct_assay, select_sct_integration_features

    _, sct, _ = _sct_assay(obj, assay)
    named = not (wanted is None or isinstance(wanted, (int, np.integer)))
    genes = (list(dict.fromkeys(name_list(wanted))) if named
             else select_sct_integration_features(obj, int(wanted or 3000), assay))
    held = set(sct.features("scale.data")) if "scale.data" in sct.layers else set()
    kept = [g for g in genes if g in held]
    if not kept:
        raise ValueError(
            f"None of the {len(genes)} anchor features has residuals in assay {assay!r}. "
            "get_residual(obj, features) adds them.")
    if named and len(kept) < len(genes):
        lacking = [g for g in genes if g not in held]
        warnings.warn(
            f"{len(lacking)} of the {len(genes)} anchor features have no residuals in assay "
            f"{assay!r} and are left out ({', '.join(lacking[:10])}"
            f"{', ...' if len(lacking) > 10 else ''}). get_residual(obj, features) adds them.",
            UserWarning, stacklevel=4)
    return kept


def _integrate_anchor_reduction(
    seurat,
    group_by: Union[str, list[str]],
    reduction: str,
    new_reduction: str,
    orig_reduction: str = "pca",
    assay: Optional[str] = None,
    seed: int = 42,
    normalization_method: str = "LogNormalize",
    **kwargs,
) -> None:
    """CCA/RPCA layer integration → a corrected reduction (Seurat v5 path).

    Mirrors ``CCAIntegration`` / ``RPCAIntegration``: split the object by
    ``group_by``, find anchors between the batches, and hand them to
    :func:`truecell.anchors.integrate_embeddings`, which corrects
    ``orig_reduction`` in place of the expression matrix.

    This is **not** the v4 ``IntegrateData`` workflow, and the difference is not
    cosmetic. v4 corrects expression and then re-scales and re-runs PCA, which
    lands you in a *new* basis; v5 corrects the existing embedding, so the
    output stays in ``orig_reduction``'s basis and keeps its loadings. Running
    the v4 workflow behind this API produced an embedding that agreed with
    Seurat's on 1 of 30 dimensions — not because the correction was wrong, but
    because it was a different object with the same shape.

    Two further details are carried over from the R:

    * ``k.filter`` is ``NA`` for **both** methods here, so the expression-space
      anchor filter never runs (v4 applies it to CCA);
    * ``RPCAIntegration`` runs ``ScaleData`` and ``RunPCA`` (``dims``
      components) on each batch, on the anchor features, while
      ``CCAIntegration`` slices the object's *existing* ``scale.data``. Scaling
      per batch centres each on its own mean, which is what reciprocal PCA
      needs and what CCA is deliberately not given. For SCT both use the residuals
      ``PrepSCTIntegration`` leaves, which each model centred on its own cells.
    """
    from pathlib import Path

    from .anchors import (
        _SCALE_HINT,
        _dim_indices,
        _too_few_cells,
        find_integration_anchors,
        integrate_embeddings,
        select_integration_features,
    )
    from .assay5 import _is_sct_assay
    from .preprocessing import scale_data
    from .reduction import run_pca
    from .sct_residuals import prep_sct_integration

    # `integrate_layers` accepts Harmony's list of covariates; the anchor path
    # takes exactly one. A local, so `column` is a str from here down.
    if isinstance(group_by, (list, tuple)):
        if len(group_by) != 1:
            raise ValueError(
                "CCA/RPCA integration supports a single group_by column."
            )
        column = group_by[0]
    else:
        column = group_by

    if orig_reduction not in seurat.reductions:
        raise KeyError(
            f"orig_reduction {orig_reduction!r} not found. "
            "IntegrateLayers corrects an existing reduction — run run_pca() first."
        )

    k_weight = kwargs.pop("k_weight", 100)
    sd_weight = kwargs.pop("sd_weight", 1.0)
    dims_to_integrate = kwargs.pop("dims_to_integrate", None)
    # Without a reference the anchors cover every pair of batches, and
    # integrate_embeddings combines them in Seurat's order. For two batches that
    # is the smaller onto the larger.
    order = {k: kwargs.pop(k) for k in ("sample_tree", "preserve_order") if k in kwargs}
    # A reduction of the whole object: every batch then has the same dimensions.
    weight_reduction = kwargs.pop("weight_reduction", None)
    if isinstance(weight_reduction, str):
        if weight_reduction not in seurat.reductions:
            raise KeyError(f"weight_reduction {weight_reduction!r} not found; available: "
                           f"{list(seurat.reductions)}.")
        weight_reduction = seurat.reductions[weight_reduction]
    # CCAIntegration and RPCAIntegration both call FindIntegrationAnchors with
    # k.filter = NA. v4's default of 200 only applies to the object-list API.
    kwargs.setdefault("k_filter", None)

    # IntegrateLayers hands `object[[assay]]` to the method (the default assay
    # when `assay` is NULL), so the anchors come from the assay named. Each
    # split object reads its active assay from here on (feature selection,
    # scaling, anchor search), so the named assay is made active on each.
    assay = assay or seurat.active_assay
    if assay not in seurat.assays:
        raise KeyError(
            f"assay {assay!r} not found; available: {list(seurat.assays)}."
        )

    # After a merge the assay may hold only some of the cells. As in Seurat, they are
    # the ones integrated.
    in_assay, in_reduction = (set(x.cells()) for x in (
        seurat.assays[assay], seurat.reductions[orig_reduction]))
    all_cells = [c for c in seurat.cell_names() if c in in_assay and c in in_reduction]
    labels = seurat.meta_data[column]
    groups = list(pd.unique(labels.loc[all_cells]))
    view = copy.copy(seurat)
    view.active_assay = assay
    sct = normalization_method == "SCT"
    if sct:
        kwargs["anchor_features"] = _sct_anchor_features(
            view, assay, kwargs.get("anchor_features"))
    elif _is_sct_assay(seurat.assays[assay]):
        warnings.warn(
            f"Assay {assay!r} was made by sctransform(), and is integrated as log-normalised "
            "expression. normalization_method='SCT' finds the anchors on its residuals.",
            UserWarning, stacklevel=3)
    objects = [
        view.subset(cells=[c for c in all_cells if labels.loc[c] == g])
        for g in groups
    ]
    if sct:
        objects = prep_sct_integration(objects, anchor_features=kwargs["anchor_features"])

    # RPCAIntegration re-scales each batch on the anchor features
    # (`VariableFeatures <- features`, then ScaleData per object → per-object
    # PCA), so every batch is centred on its own mean before the reciprocal
    # spaces are built; global scaling leaves the batch mean-shift in PC1 and
    # RPCA then under-finds mutual pairs. Scaling on the batch's variable
    # features instead dropped every anchor feature outside them. A feature
    # scales the same whichever others are scaled with it, so where the anchor
    # features are variable features nothing changes. CCAIntegration does the
    # opposite: it assigns each batch a *slice* of the object's existing
    # scale.data, and subsetting already carried that slice through, so CCA is
    # left alone.
    if reduction == "rpca":
        n_dims = max(_dim_indices(kwargs.setdefault("dims", 30))) + 1
        fewest = min(range(len(objects)), key=lambda i: len(objects[i].cell_names()))
        n_cells = len(objects[fewest].cell_names())
        if n_cells <= n_dims:
            raise ValueError(
                f"Batch {groups[fewest]!r} has {n_cells} cells, too few for dims={n_dims}: "
                "RPCA needs more cells than dimensions in every batch; pass a smaller "
                "`dims`."
            )
        wanted = kwargs.get("anchor_features", 2000)
        if wanted is None or isinstance(wanted, (int, np.integer)):
            wanted = select_integration_features(objects, nfeatures=int(wanted or 2000))
        kwargs["anchor_features"] = list(dict.fromkeys(name_list(wanted)))
        for obj in objects:
            held = set(obj.get_assay().features())
            present = [f for f in kwargs["anchor_features"] if f in held]
            if len(present) <= n_dims:
                raise ValueError(
                    f"{len(present)} anchor features are too few for dims={n_dims}: RPCA "
                    "needs more features than dimensions; pass a smaller `dims`."
                )
            if not sct:
                scale_data(obj, assay=assay, features=present)
            # Replaces the batch's part of the object's own "pca".
            run_pca(obj, n_pcs=n_dims, features=present, assay=assay)

    # CCAIntegration and RPCAIntegration call FindIntegrationAnchors with
    # scale = FALSE: each batch's scale.data is already set above. truecell's
    # own warnings are given again here, at the caller's line; the one about
    # features some batch has not scaled (CCA only: RPCA scaled them all above)
    # with advice that works for integrate_layers.
    advice = " Scale the object on all of them first (scale_data(obj, features=...))."
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            anchors = find_integration_anchors(
                objects, reduction=reduction, seed=seed, scale=False,
                normalization_method=normalization_method, **kwargs
            )
        except ValueError as err:
            if _SCALE_HINT not in str(err):
                raise
            raise ValueError(str(err).replace(_SCALE_HINT, advice)) from None
    # The batches by name, where find_integration_anchors knows only their number.
    sizes = [len(obj.cell_names()) for obj in objects]
    k_anchor, k_score = kwargs.get("k_anchor", 5), kwargs.get("k_score", 30)
    numbered, named = (_too_few_cells(names, sizes, k_anchor, k_score) for names in (
        [f"object {i}" for i in range(len(objects))], [f"batch {g!r}" for g in groups]))
    package = str(Path(__file__).resolve().parent)
    for w in caught:
        message = named if str(w.message) == numbered else str(w.message).replace(_SCALE_HINT, advice)
        if str(Path(w.filename).resolve()).startswith(package):
            warnings.warn(message, w.category, stacklevel=3)   # integrate_layers' caller
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    corrected = integrate_embeddings(
        anchors,
        seurat.reductions[orig_reduction],
        new_reduction=new_reduction,
        dims_to_integrate=dims_to_integrate,
        k_weight=k_weight,
        sd_weight=sd_weight,
        weight_reduction=weight_reduction,
        **order,
    )

    # Reindex the corrected embedding back to the original cell order.
    store_reduction(seurat, new_reduction, corrected.subset(cells=all_cells))
