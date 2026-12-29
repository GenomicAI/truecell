"""Dimensionality reduction: PCA, sPCA, ICA, t-SNE.

Mirrors Seurat's RunPCA() / RunSPCA() / RunICA() / RunTSNE().
"""
from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._utils import name_list
from .command import log_truecell_command
from .dimreduc import DimReduc, store_reduction

# How many dropped features the warning spells out before summarising the rest.
# Seurat names every one; on a query missing a few thousand of a reference's
# variable features that is a wall of text nobody reads, and the count is the
# part that tells you whether to worry.
_MAX_NAMED_FEATURES = 20


def _truncated_svd(mat, n_components: int, seed: int):
    """A deterministic, accurate truncated SVD — R's ``irlba(A, nv = n)``.

    Seurat's ``RunPCA`` calls ``irlba``, which converges to the true leading
    singular triplets. ``sklearn.decomposition.PCA`` does not: once
    ``max(shape) > 500`` it silently switches to a *randomized* solver, which
    is accurate in the leading components and drifts badly in the trailing
    ones. On a 2,400-cell ifnb subsample the randomized solver reproduced only
    15 of 30 PCs above |r| = 0.99 against Seurat — PC 28 came back at 0.006 —
    while ARPACK matched all 30 to six decimals, six times faster than a dense
    ``np.linalg.svd``. Every default ``n_pcs=30`` neighbour graph, clustering
    and UMAP sits downstream of those trailing PCs, and Seurat v5's
    ``IntegrateEmbeddings`` corrects the embedding itself, so the drift lands
    directly in its output.

    ARPACK needs ``k`` comfortably below ``min(shape)``, so small inputs (test
    fixtures, tiny assays) take the exact dense path instead — cheap at that
    size and immune to the convergence failures ARPACK hits when ``k``
    approaches the matrix rank.
    """
    import scipy.sparse.linalg as sla

    if min(mat.shape) <= max(4 * n_components, 50):
        dense = mat.toarray() if sp.issparse(mat) else np.asarray(mat)
        u, d, vt = np.linalg.svd(dense, full_matrices=False)
        u, d, vt = u[:, :n_components], d[:n_components], vt[:n_components]
    else:
        # v0 fixes ARPACK's starting vector, which is what makes this
        # reproducible; svds returns ascending singular values.
        rng = np.random.default_rng(seed)
        u, d, vt = sla.svds(
            mat.asfptype() if sp.issparse(mat) else np.asarray(mat, dtype=float),
            k=n_components,
            v0=rng.standard_normal(min(mat.shape)),
        )
        order = np.argsort(-d)
        u, d, vt = u[:, order], d[order], vt[order]

    # Sign is arbitrary in an SVD, so pin it the way sklearn's svd_flip does:
    # make each component's largest-magnitude cell loading positive. Seurat
    # does not canonicalize, so signs may still differ from R's — compare
    # reductions with |correlation|, and do not "fix" a flipped PC.
    flip = np.sign(u[np.abs(u).argmax(axis=0), np.arange(u.shape[1])])
    flip[flip == 0] = 1.0
    return u * flip, d, vt * flip[:, None]


def run_pca(
    seurat,
    n_pcs: int = 50,
    features: str | list[str] | None = None,
    assay: Optional[str] = None,
    reduction_name: str = "pca",
    reduction_key: str = "PC_",
    seed: int = 42,
    layer: str = "scale.data",
    weight_by_var: bool = True,
) -> None:
    """Compute PCA on scaled data.

    Mirrors R's RunPCA(pbmc, features = VariableFeatures(object = pbmc)).
    Stores a DimReduc in seurat.reductions[reduction_name], with the total variance
    of the features in ``misc["total.variance"]``, as Seurat does:
    ``stdev ** 2 / misc["total.variance"]`` is each PC's share.

    The reduction covers the cells of the layer it runs on, as Seurat's does.
    After a merge, an assay that only some cells have gives a reduction over
    those cells. ``find_neighbors``, ``run_umap`` and ``run_harmony`` run on
    those cells alone, as Seurat's do; ``run_tsne``, WNN, ``dim_plot`` and
    ``feature_plot`` need one over every cell, so run them on
    ``seurat.subset(cells=seurat.reductions[reduction_name].cells())``. All of
    them read the rows by cell name. ``run_ica``, ``run_spca`` and ``glm_pca``
    cover the layer's cells the same way.

    Parameters
    ----------
    n_pcs          : number of principal components
    features       : genes to use (defaults to variable features)
    assay          : assay name (defaults to active assay)
    reduction_name : key for storage in seurat.reductions
    reduction_key  : prefix for dimension names (e.g. 'PC_')
    seed           : random seed for reproducibility
    layer          : which layer to take data from
    weight_by_var  : scale each component's cell values by its share of the variance, so
                     that the first components count most in distances (Seurat's
                     ``weight.by.var``). ``False`` gives every component the same
                     length; ``stdev`` and the loadings do not change
    """
    assay_name = assay or seurat.active_assay
    assay_obj = seurat.assays[assay_name]

    features = _default_features(assay_obj, features, required=True)

    # Get scale.data for the selected features. `used` is what the layer
    # actually carried, less any feature without variance (PrepDR5); it is
    # what labels the loadings below, because a feature the layer does not
    # have has no row to be labelled.
    scaled, used = _prep_dr(assay_obj, features, layer, "run_pca", assay_name,
                            drop_zero_variance=True)
    # scaled shape: (n_features_selected × n_cells)
    # irlba is handed t(scale.data), so transpose to (n_cells × n_features)
    data_t = scaled.T  # (cells × features)

    n_pcs = min(n_pcs, min(data_t.shape) - 1)
    if n_pcs < 1:
        raise ValueError(
            f"run_pca: no component to compute from {data_t.shape[1]} feature(s) and "
            f"{data_t.shape[0]} cell(s) with the n_pcs given; it needs n_pcs of 1 or more, "
            "2 features and 2 cells.")

    u, d, vt = _truncated_svd(data_t, n_pcs, seed)
    embeddings = u * d if weight_by_var else u      # RunPCA.default: u %*% diag(d)
    loadings = vt.T                       # (features × n_pcs), pca.results$v
    # sdev <- pca.results$d / sqrt(max(1, ncol(object) - 1)), where `object` is
    # features × cells — so the denominator counts cells.
    stdev = d / np.sqrt(max(1, data_t.shape[0] - 1))

    # sum(RowVar(object)): what a PC's variance is a share of, over every feature.
    total_variance = float(data_t.var(axis=0, ddof=1).sum()) if data_t.shape[0] > 1 else 0.0

    cells = _layer_cell_names(assay_obj, layer)

    dr = DimReduc(
        cell_embeddings=embeddings,
        feature_loadings=loadings,
        assay_used=assay_name,
        stdev=stdev,
        misc={"total.variance": total_variance},  # jack_straw knows a PCA by it
        key=reduction_key,
        cell_names=cells,
        feature_names=used,
    )

    store_reduction(seurat, reduction_name, dr)
    log_truecell_command(
        seurat, "RunPCA", assay=assay_name,
        params={"n_pcs": n_pcs, "reduction_name": reduction_name, "seed": seed,
                "weight_by_var": weight_by_var},
    )


def run_spca(
    seurat,
    graph: str,
    npcs: int = 50,
    features: str | list[str] | None = None,
    assay: Optional[str] = None,
    reduction_name: str = "spca",
    reduction_key: str = "SPC_",
    seed: int = 42,
    layer: str = "scale.data",
) -> None:
    """Supervised PCA — the gene axes that best explain a cell-cell graph.

    Mirrors R's ``RunSPCA(obj, assay = "SCT", graph = "wsnn")``. Ordinary PCA
    picks the directions of greatest variance and knows nothing about which
    cells you consider neighbours. sPCA is handed a graph you already trust —
    typically the WNN graph from `find_multi_modal_neighbors`, which knows about
    protein as well as RNA — and finds the directions *in gene space* that best
    reproduce it. Where PCA maximises ``vᵀXᵀXv``, sPCA maximises ``vᵀXᵀGXv``:
    the same problem with the identity swapped for the graph. Set ``G = I`` and
    you get PCA back exactly.

    The point is the loadings. Because sPCA is still a linear map from genes to
    components, a query dataset can be pushed into a reference's graph-defined
    space with a single matrix multiply, which is what makes it the reduction
    Azimuth maps onto.

    Parameters
    ----------
    graph          : key in ``seurat.graphs`` — a cell × cell graph (e.g. "wsnn")
    npcs           : number of components
    features       : genes to use (defaults to variable features)
    assay          : assay name (defaults to active assay)
    reduction_name : key for storage in seurat.reductions
    reduction_key  : prefix for dimension names (e.g. 'SPC_')
    seed           : random seed (the SVD solver starts from a random vector)
    layer          : which layer to take data from

    Notes
    -----
    This follows Seurat 6.0.1's ``RunSPCA.default`` step for step. The graph is
    used as given, so a directed graph such as a KNN ``<assay>_nn`` stays
    directed: ``HSIC = XᵀGX`` (features × features) and the loadings are its
    leading *left* singular vectors, which is what ``irlba(A = HSIC, nv = npcs)``
    returns as ``u``. The embeddings are the scaled data times the loadings, and
    ``stdev`` is Seurat's ``d / sqrt(max(1, n_features - 1))`` from the singular
    values ``d`` (kept in ``misc["singular_values"]``), not the spread of the
    embeddings. On a symmetric graph such as ``wsnn`` the left singular vectors
    are the eigenvectors of ``XᵀGX`` ranked by ``|λ|``; with non-negative edge
    weights the leading eigenvalues are positive, so those are the leading
    eigenvectors as before. Signs are pinned so the largest-magnitude entry of
    each loading is positive.
    """
    assay_name = assay or seurat.active_assay
    assay_obj = seurat.assays[assay_name]

    if graph not in seurat.graphs:
        raise KeyError(
            f"Graph '{graph}' not found. Run find_neighbors() or "
            f"find_multi_modal_neighbors() first. "
            f"Available graphs: {list(seurat.graphs)}"
        )

    features = _default_features(assay_obj, features, required=True)

    # `_prep_dr` densifies on the way out, so there is nothing left to convert
    # here — the `sp.issparse` branch that used to stand between these two lines
    # could not run. It drops features without variance, as PrepDR5 does.
    scaled, used = _prep_dr(assay_obj, features, layer, "run_spca", assay_name,
                            drop_zero_variance=True)
    X = np.asarray(scaled.T, dtype=float)
    n_features = X.shape[1]
    cells = _layer_cell_names(assay_obj, layer)

    # Used as given, as Seurat's RunSPCA does: a directed KNN graph stays
    # directed, and HSIC = XᵀGX is then not symmetric (#311).
    G = _graph_over(seurat.graphs[graph], graph, cells, layer)

    npcs = min(npcs, n_features - 1)
    if npcs < 1:
        raise ValueError(
            f"Need at least 2 features to run sPCA; got {n_features}.")

    hsic = np.asarray(X.T @ (G @ X))                        # features × features
    if not hsic.any():
        raise ValueError(
            f"run_spca has nothing to decompose: graph {graph!r} has no edges between the "
            "cells. Pass another graph=, or run find_neighbors() again.")
    singular, loadings = _top_left_singular_vectors(hsic, npcs, seed=seed)
    loadings = _flip_signs(loadings)                        # reproducible signs

    embeddings = X @ loadings                               # cells × npcs
    stdev = singular / np.sqrt(max(1, hsic.shape[0] - 1))

    store_reduction(seurat, reduction_name, DimReduc(
        cell_embeddings=embeddings,
        feature_loadings=loadings,
        assay_used=assay_name,
        stdev=stdev,
        key=reduction_key,
        cell_names=cells,
        feature_names=used,
        misc={"spca_graph": graph, "singular_values": singular},
    ))
    log_truecell_command(seurat, "RunSPCA", assay=assay_name,
                         params={"graph": graph, "npcs": npcs,
                                 "reduction_name": reduction_name})


def run_ica(
    seurat,
    nics: int = 50,
    features: str | list[str] | None = None,
    assay: Optional[str] = None,
    reduction_name: str = "ica",
    reduction_key: str = "IC_",
    seed: int = 42,
    layer: str = "scale.data",
    max_iter: int = 100,
    tol: float = 1e-6,
    rev_ica: bool = False,
) -> None:
    """Independent Component Analysis on scaled data.

    Mirrors R's ``RunICA(obj, nics = 50)`` with its default
    ``ica.function = "icafast"``. The ICA is scikit-learn's ``FastICA``, set
    up as ``icafast`` runs by default: parallel (symmetric) updates with the
    log-cosh contrast, starting from the identity rather than a random
    matrix, unit-variance sources, at most 100 iterations and a tolerance of
    1e-6, and the components ordered by the variance they account for, largest
    first. When it converges, the components are Seurat's up to each one's
    sign. Stores a DimReduc (embeddings + loadings) under ``reduction_name``;
    ``find_neighbors`` / ``run_umap`` accept ``reduction="ica"``.

    Parameters
    ----------
    nics           : number of components. As in Seurat it is capped at the
                     number of cells only; more components than features
                     raises, where Seurat stops too.
    features       : genes to use (defaults to variable features; with none,
                     it raises, as Seurat does). Requested genes with zero
                     variance are dropped with a warning, as ``PrepDR5`` does.
    assay          : assay name (defaults to active assay)
    reduction_name : key for storage in seurat.reductions
    reduction_key  : prefix for dimension names (e.g. 'IC_')
    seed           : kept for ``seed.use``; it changes nothing, because the
                     ICA starts from the identity, not a random matrix, as in
                     Seurat, where ``set.seed`` changes nothing either.
    layer          : which layer to take data from
    max_iter, tol  : ``icafast``'s defaults, ``maxit = 100`` and ``tol = 1e-6``
    rev_ica        : Seurat's ``rev.ica``: run ICA on the cells rather than the
                     features and take the mixing matrix as the embeddings.

    Notes
    -----
    When the ICA uses all ``max_iter`` iterations without converging, it warns:
    the components can then differ from Seurat's, which in that case changes
    with a change of its input in the last digits. Data of lower rank than
    ``nics`` gives fewer components, with a warning, as Seurat does. Seurat's
    other ``ica.function`` choices (``icaimax``, ``icajade``) are not offered.
    """
    assay_name = assay or seurat.active_assay
    assay_obj = seurat.assays[assay_name]

    features = _default_features(assay_obj, features, required=True)

    scaled, used = _prep_dr(assay_obj, features, layer, "run_ica", assay_name,
                            drop_zero_variance=True)  # (features × cells)

    # RunICA.default: nics <- min(nics, ncol(object)), the cells only; more
    # than the features is refused below, as R refuses it.
    nics = min(nics, scaled.shape[1])
    if rev_ica:
        embeddings = _fast_ica(scaled, nics, max_iter, tol, "mixing")
    else:
        embeddings = _fast_ica(scaled.T, nics, max_iter, tol, "sources")
    # Seurat's RunICA.default: feature.loadings <- object %*% cell.embeddings,
    # the scaled data projected on each component's cell scores.
    loadings = scaled @ embeddings  # (features × nics)

    cells = _layer_cell_names(assay_obj, layer)
    store_reduction(seurat, reduction_name, DimReduc(
        cell_embeddings=embeddings,
        feature_loadings=loadings,
        assay_used=assay_name,
        key=reduction_key,
        cell_names=cells,
        feature_names=used,
    ))
    log_truecell_command(
        seurat, "RunICA", assay=assay_name,
        params={"nics": nics, "reduction_name": reduction_name,
                "reduction_key": reduction_key, "rev_ica": rev_ica},
    )


def _fast_ica(X, n: int, max_iter: int, tol: float, want: str) -> np.ndarray:
    """scikit-learn's FastICA on ``X`` (observations × variables), set up as
    RunICA's default ICA: the sources (observations × n) or the mixing matrix
    (variables × n), components ordered by the variance they account for."""
    from sklearn.decomposition import FastICA
    from sklearn.exceptions import ConvergenceWarning

    X = np.asarray(X, dtype=float)
    if n > min(X.shape):
        raise ValueError(
            f"run_ica: {n} independent components cannot be found in "
            f"{X.shape[0]} observations of {X.shape[1]} variables; at most "
            f"{min(X.shape)}, and Seurat's RunICA stops here too. Lower nics, "
            "or use more features.")
    # Seurat also gives fewer components, with a warning, when the centred data
    # have fewer than n dimensions to separate.
    spread = np.linalg.svd(X - X.mean(axis=0), compute_uv=False) ** 2
    rank = int(np.count_nonzero(spread > spread[0] * np.finfo(float).eps))
    if rank < n:
        warnings.warn(
            f"run_ica: the data span only {rank} dimensions, so {rank} "
            f"independent components are returned, not {n}, as Seurat does.",
            RuntimeWarning, stacklevel=3)
        n = rank
    ica = FastICA(n_components=n, algorithm="parallel", whiten="unit-variance",
                  fun="logcosh", w_init=np.eye(n), whiten_solver="svd",
                  max_iter=max_iter, tol=tol)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        sources = ica.fit_transform(X)
    if ica.n_iter_ >= max_iter:
        warnings.warn(
            f"run_ica: the ICA did not converge in {max_iter} iterations "
            f"(tol={tol}); its components can differ from Seurat's, which then "
            "move with the last digits of the input. Raise max_iter.",
            RuntimeWarning, stacklevel=3)
    order = np.argsort(-(ica.mixing_ ** 2).sum(axis=0), kind="stable")
    out = sources if want == "sources" else ica.mixing_
    return np.asarray(out[:, order], dtype=float)


# Seurat's RunTSNE(dims = 1:5), 0-based. A range is immutable.
SEURAT_TSNE_DIMS = range(5)


def run_tsne(
    seurat,
    dims: list[int] | range = SEURAT_TSNE_DIMS,
    reduction: str = "pca",
    n_components: int = 2,
    perplexity: float = 30.0,
    reduction_name: str = "tsne",
    reduction_key: str = "tSNE_",
    seed: int = 42,
    assay: Optional[str] = None,
    features: str | list[str] | None = None,
    cells: str | list[str] | None = None,
    distance_matrix=None,
) -> None:
    """t-SNE embedding from a reduction, from genes or from distances between the cells.

    Mirrors R's ``RunTSNE(obj, dims = 1:5)``. Stores a DimReduc under
    ``reduction_name``. ``dims`` are 0-based and default to the first 5
    (``range(5)``), Seurat's ``dims = 1:5``; ``None`` raises, as Seurat stops
    without them. A dimension past the reduction's last raises too, where
    Seurat's RunTSNE warns and embeds the dimensions that exist.

    ``features`` embeds the cells from these genes' values in the ``data`` layer of
    ``assay`` instead. ``dims`` can then be left out, where Seurat needs ``dims = NULL``
    and otherwise ignores ``features``.

    ``distance_matrix`` embeds them from the distances between them (Seurat's
    ``distance.matrix``, R's ``dist``): a square ``DataFrame`` named with cells, some or
    all of the object's; or, for every cell in the object's order, a square array or
    SciPy's condensed form (``pdist``). Its layout starts at random, so ``seed``
    changes it; the others start from the first principal components.

    ``cells`` embeds only these cells, which the stored reduction then holds, in the
    object's order. It goes with ``dims`` or ``features``; a distance matrix names its
    own cells.

    Give only one of ``dims``, ``features`` and ``distance_matrix``.
    """
    from sklearn.manifold import TSNE

    from .neighbors import _dims_columns, _feature_rows, _rows_by_cell

    assay_name = assay or seurat.active_assay
    given = [name for name, there in (
        ("dims", dims is not None and dims is not SEURAT_TSNE_DIMS),
        ("features", features is not None),
        ("distance_matrix", distance_matrix is not None)) if there]
    if len(given) > 1:
        raise ValueError(f"run_tsne takes one of dims, features and distance_matrix, not "
                         f"{' and '.join(given)} together.")

    how: dict = {"init": "pca"}
    if distance_matrix is not None:
        if cells is not None:
            raise ValueError("cells goes with dims or features. Take the cells' rows and columns "
                             "of distance_matrix instead.")
        emb, held = _distances(distance_matrix, seurat.cell_names())
        how = {"init": "random", "metric": "precomputed"}
    elif features is not None:
        emb, held, _ = _feature_rows(seurat, features, assay_name, "data", "run_tsne")
    else:
        if reduction not in seurat.reductions:
            raise KeyError(f"Reduction '{reduction}' not found. Run run_pca() first.")
        # Each cell's own row, by name (#291). Seurat's RunTSNE stops on a reduction
        # over some of the cells ("subscript out of bounds"), so this stops too.
        rows, held = _rows_by_cell(seurat, reduction, "run_tsne", some_cells=cells is not None)
        # RunTSNE.DimReduc records DefaultAssay(object = <the reduction>).
        assay_name = seurat.reductions[reduction].assay_used or assay_name
        emb = np.asarray(seurat.reductions[reduction].cell_embeddings)
        emb = emb[rows][:, _dims_columns(dims, emb.shape[1], "run_tsne")]
    if cells is not None:
        wanted, there = set(name_list(cells)), set(held)
        if not wanted:
            raise ValueError("run_tsne: cells is empty; leave it out for every cell.")
        lacking = [c for c in name_list(cells) if c not in there]
        if lacking:
            raise ValueError(f"run_tsne: {len(lacking)} of the cells are not among those to "
                             f"embed (first: {lacking[0]!r}).")
        keep = [i for i, c in enumerate(held) if c in wanted]
        emb, held = emb[keep], [held[i] for i in keep]

    tsne = TSNE(
        n_components=n_components,
        perplexity=perplexity,
        random_state=seed,
        **how,
    )
    coords = tsne.fit_transform(emb)

    dim_names = [f"{reduction_key}{i + 1}" for i in range(n_components)]
    store_reduction(seurat, reduction_name, DimReduc(
        cell_embeddings=coords,
        assay_used=assay_name,
        key=reduction_key,
        cell_names=held,
        feature_names=dim_names,
    ))


def _distances(distance_matrix, object_cells: list[str]) -> tuple[np.ndarray, list[str]]:
    """The square distances of ``run_tsne`` in the object's cell order, and their cells."""
    from scipy.spatial.distance import squareform

    names = object_cells
    if isinstance(distance_matrix, pd.DataFrame):
        names = [str(c) for c in distance_matrix.index]
        if names != [str(c) for c in distance_matrix.columns]:
            raise ValueError("distance_matrix must have the same cells in its rows and its "
                             "columns, in the same order.")
        known = set(object_cells)
        lacking = [c for c in names if c not in known]
        if lacking or len(set(names)) < len(names):
            raise ValueError("distance_matrix must name cells of the object, each once"
                             + (f"; {lacking[0]!r} is not one." if lacking else "."))
    values = np.asarray(distance_matrix, dtype=float)
    if values.ndim == 1:
        values = squareform(values)
    if values.shape != (len(names), len(names)):
        raise ValueError(f"distance_matrix has shape {values.shape} for the object's "
                         f"{len(object_cells)} cells. Name the rows and columns of a DataFrame "
                         "with cells to give distances for some of them.")
    if not (values >= 0).all() or np.diagonal(values).any() or not np.allclose(values, values.T):
        raise ValueError("distance_matrix must hold distances: symmetric, not negative, and 0 on "
                         "the diagonal.")
    row = {c: i for i, c in enumerate(names)}
    held = [c for c in object_cells if c in row]
    order = [row[c] for c in held]
    return values[np.ix_(order, order)], held


def _default_features(assay_obj, features: str | list[str] | None,
                      required: bool = False) -> list[str]:
    """The genes a reduction runs on: whatever was asked for, else the variable ones.

    With ``required``, no genes is an error, as in Seurat's ``PrepDR5``: neither
    an empty request nor an assay without variable features falls back to
    every gene. Without it, an assay without variable features gives them all.
    """
    from .assay5 import Assay5

    if features is None:
        if isinstance(assay_obj, Assay5):
            features = list(assay_obj.variable_features or [])
            everything = assay_obj._all_feature_names
        else:
            features = list(assay_obj.var_features or [])
            everything = assay_obj._feature_names
        if not features and not required:
            return everything
    if required and not len(features):
        models = (getattr(assay_obj, "misc", None) or {}).get("SCTModel.list") or {}
        if len(models) > 1:
            raise ValueError(
                f"No variable features. This assay holds {len(models)} SCTransform models, "
                "as after a merge: choose genes for all of them with "
                "select_sct_integration_features() and set them as the assay's "
                "variable_features, or pass features=.")
        raise ValueError(
            "No variable features, run FindVariableFeatures() or provide a "
            "vector of features: run find_variable_features() first, or pass "
            "features=.")
    return name_list(features)


def _top_left_singular_vectors(Z: np.ndarray, k: int, seed: int = 42):
    """The k largest singular values of ``Z`` and their left singular vectors.

    What ``irlba(A = Z, nv = k)`` returns as ``d`` and ``u``. For a symmetric
    ``Z`` these are its eigenvectors ranked by ``|λ|``.
    """
    if k >= min(Z.shape) - 1:
        u, d, _ = np.linalg.svd(Z)
    else:
        from scipy.sparse.linalg import svds
        v0 = np.random.default_rng(seed).normal(size=min(Z.shape))
        u, d, _ = svds(Z, k=k, v0=v0)
    order = np.argsort(d)[::-1][:k]
    return d[order], u[:, order]


def _flip_signs(vectors: np.ndarray) -> np.ndarray:
    """Pin each eigenvector's arbitrary sign so repeat runs agree.

    Convention (sklearn's): the largest-magnitude entry of every column is positive.
    """
    peak = np.argmax(np.abs(vectors), axis=0)
    signs = np.sign(vectors[peak, np.arange(vectors.shape[1])])
    signs[signs == 0] = 1.0
    return vectors * signs


def _layer_matrix_and_features(assay_obj, layer: str, needed_by: str = "This reduction",
                               assay: str | None = None):
    """``(matrix, row labels)`` for ``layer``; a missing layer is an error.

    Each layer is labelled by its *own* feature list. Only ``scale.data`` holds a
    subset — ScaleData defaults to the variable features — so reading any other
    layer's rows through the scaled names, which is what a single shared name
    list amounts to, returns the wrong genes without raising.

    There is no fallback: with no ``scale.data`` this used to centre ``data``
    (or ``counts``) and reduce that, where Seurat's RunPCA stops ("Please run
    ScaleData and retry"). An unscaled layer gives different components.
    """
    from .assay5 import Assay5, missing_layer_message
    from ._sparse import is_matrix_empty

    if isinstance(assay_obj, Assay5):
        if layer == "scale_data" and layer not in assay_obj.layers:
            layer = "scale.data"  # the v3 slot's spelling, accepted on v5 too
        if layer in assay_obj.layers:
            names = assay_obj._layer_features.get(layer, assay_obj._all_feature_names)
            return assay_obj.layers[layer], list(names)
        raise ValueError(missing_layer_message(layer, assay_obj.layers, needed_by, assay))

    slot = "scale_data" if layer in ("scale.data", "scale_data") else layer
    mat = getattr(assay_obj, slot, None) if slot in ("counts", "data", "scale_data") else None
    if mat is None or is_matrix_empty(mat):
        present = [name for name, s in (("counts", "counts"), ("data", "data"),
                                        ("scale.data", "scale_data"))
                   if not is_matrix_empty(getattr(assay_obj, s))]
        raise ValueError(missing_layer_message(layer, present, needed_by, assay))
    if slot == "scale_data":
        # `features("scale_data")` — not the assay's full feature list. scale_data
        # holds only the scaled subset, so indexing it by a gene's position in
        # the *assay* reads a different gene's row.
        return mat, assay_obj.features("scale_data")
    return mat, list(assay_obj._feature_names)


def _layer_feature_names(assay_obj, layer: str, needed_by: str = "This reduction",
                         assay: str | None = None) -> list[str]:
    """The features a reduction on ``layer`` could actually draw on."""
    return _layer_matrix_and_features(assay_obj, layer, needed_by, assay)[1]


def _layer_cell_names(assay_obj, layer: str) -> list[str]:
    """The cell of each column of ``layer``: the cells a reduction on it covers.

    Not the object's cells. After a merge an assay may hold only some of them,
    and a v5 layer may hold its own. Seurat names a reduction's rows with the
    columns of the layer it ran on, so ``RunPCA`` on a protein assay that 80 of
    105 cells have returns a reduction over those 80.
    """
    from .assay5 import Assay5

    if isinstance(assay_obj, Assay5):
        if layer == "scale_data" and layer not in assay_obj.layers:
            layer = "scale.data"  # as `_layer_matrix_and_features` reads it
        return list(assay_obj._layer_cells.get(layer, assay_obj._all_cell_names))
    return list(assay_obj.cells())


def _graph_over(graph_obj, name: str, cells: list[str], layer: str):
    """``graph_obj`` as a CSR matrix whose rows and columns are ``cells``, in order.

    Seurat's ``RunSPCA`` multiplies the layer by the graph by position and stops
    when their sizes differ. A graph over the same cells in another order is
    reordered here by name, where Seurat would pair each cell with another
    cell's edges; a graph over other cells stops, as Seurat does when the sizes
    differ.
    """
    G = graph_obj.tocsr()
    graph_cells = graph_obj.cells() if hasattr(graph_obj, "cells") else None
    if graph_cells is None:
        if G.shape != (len(cells), len(cells)):
            raise ValueError(
                f"Graph '{name}' is {G.shape[0]}×{G.shape[1]} but layer {layer!r} "
                f"has {len(cells)} cells."
            )
        return G
    if list(graph_cells) == list(cells):
        return G
    position = {c: i for i, c in enumerate(graph_cells)}
    lacking = [c for c in cells if c not in position]
    if lacking or len(graph_cells) != len(cells):
        raise ValueError(
            f"Graph '{name}' is over {len(graph_cells)} cells, but layer {layer!r} "
            f"holds {len(cells)}"
            + (f", {len(lacking)} of them not in the graph (e.g. {lacking[:3]})"
               if lacking else "")
            + ". sPCA needs a graph over the layer's cells, as Seurat's RunSPCA does."
        )
    order = [position[c] for c in cells]
    return G[order][:, order]


def _select_features(
    names: list[str],
    features: list[str],
    layer: str,
    action: str = "reduction",
    stacklevel: int = 3,
) -> tuple[list[int], list[str]]:
    """``(row indices, labels)`` for ``features`` within ``names``.

    Mirrors Seurat's ``PrepDR5``: a feature the layer does not carry is dropped
    *with a warning that names it*, and none at all is an error. Both halves are
    the point — a caller that gets back a shorter matrix and no signal has no way
    to tell, and every row below the first drop then answers to the wrong gene.

    ``stacklevel`` counts out to the *user's* call. It is a parameter rather than
    a constant because the two callers sit at different depths, and a warning
    that points at a line inside this module tells the reader nothing.
    """
    pos = {f: i for i, f in enumerate(names)}
    kept = [f for f in features if f in pos]
    missing = [f for f in features if f not in pos]
    shown = ", ".join(map(str, missing[:_MAX_NAMED_FEATURES]))
    if len(missing) > _MAX_NAMED_FEATURES:
        shown += f", ... ({len(missing) - _MAX_NAMED_FEATURES} more)"
    if not kept:
        raise ValueError(
            f"None of the {len(features)} requested features are present in "
            f"{layer!r}, so there is nothing to run the {action} on: {shown}."
            + (" Run scale_data() over them first." if layer == "scale.data" else "")
        )
    if missing:
        warnings.warn(
            f"The following {len(missing)} features are not present in "
            f"{layer!r}; running the {action} without them: {shown}",
            RuntimeWarning,
            stacklevel=stacklevel,
        )
    return [pos[f] for f in kept], kept


def _prep_dr(
    assay_obj, features: list[str], layer: str, needed_by: str = "This reduction",
    assay: str | None = None,
    drop_zero_variance: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """``(features × cells matrix, the features it actually holds)``.

    The caller is handed back the list that labels the rows it got. Returning
    only the matrix — which is what :func:`_get_scaled_data` did — leaves every
    caller to assume its own *request* labels the result, so a dropped feature
    shifts every row below it onto the wrong gene name in the stored loadings.

    ``drop_zero_variance`` is Seurat's ``PrepDR5`` for ``RunPCA``, ``RunSPCA``
    and ``RunICA``: a requested feature with no variance across the cells is
    dropped with a warning, and none left with any variance is an error.
    """
    from ._sparse import as_dense

    mat, names = _layer_matrix_and_features(assay_obj, layer, needed_by, assay)
    idx, kept = _select_features(names, features, layer, stacklevel=4)
    data = as_dense(mat[idx, :]).astype(float)
    if drop_zero_variance:
        var = data.var(axis=1, ddof=1) if data.shape[1] > 1 else np.zeros(len(kept))
        has_var = var > 0
        if not has_var.any():
            raise ValueError(
                f"{needed_by}: None of the requested features have any variance")
        if not has_var.all():
            dropped = [f for f, v in zip(kept, has_var) if not v]
            shown = ", ".join(dropped[:_MAX_NAMED_FEATURES])
            if len(dropped) > _MAX_NAMED_FEATURES:
                shown += f", ... ({len(dropped) - _MAX_NAMED_FEATURES} more)"
            warnings.warn(
                f"The following {len(dropped)} features requested have zero "
                f"variance; running reduction without them: {shown}",
                RuntimeWarning, stacklevel=3)
            data = data[has_var]
            kept = [f for f, v in zip(kept, has_var) if v]
    return data, kept


def _get_scaled_data(assay_obj, features: list[str], layer: str,
                     needed_by: str = "This reduction",
                     assay: str | None = None) -> np.ndarray:
    """Extract scaled data for the given features as a (features × cells) array.

    Thin wrapper over :func:`_prep_dr` for callers that genuinely only want the
    numbers. Anything that goes on to *label* the rows must use `_prep_dr` and
    take the feature list with them.
    """
    return _prep_dr(assay_obj, features, layer, needed_by, assay)[0]
