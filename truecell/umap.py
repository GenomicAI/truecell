"""UMAP dimensionality reduction.

Mirrors Seurat's RunUMAP().
"""
from __future__ import annotations

from typing import Optional, Union

import numpy as np
import scipy.sparse as sp

from ._layers import by_cell_name, in_order
from .dimreduc import DimReduc, store_reduction
from .mixins.key_mixin import update_key


def run_umap(
    seurat,
    dims: Optional[Union[list[int], range]] = None,
    reduction: str = "pca",
    graph: Optional[str] = None,
    n_components: int = 2,
    n_neighbors: int = 30,
    min_dist: float = 0.3,
    metric: str = "cosine",
    reduction_name: str = "umap",
    reduction_key: str | None = None,
    seed: int = 42,
    assay: Optional[str] = None,
    n_epochs: int | None = None,
    features: str | list[str] | None = None,
    layer: str = "data",
    spread: float = 1.0,
    a: float | None = None,
    b: float | None = None,
    learning_rate: float = 1.0,
    repulsion_strength: float = 1.0,
    negative_sample_rate: int = 5,
    set_op_mix_ratio: float = 1.0,
    local_connectivity: float = 1.0,
    metric_kwds: dict | None = None,
    angular_rp_forest: bool = False,
    init: str | np.ndarray = "spectral",
    densmap: bool = False,
    dens_lambda: float = 2.0,
    dens_frac: float = 0.3,
    dens_var_shift: float = 0.1,
) -> None:
    """Compute a UMAP embedding.

    Mirrors R's RunUMAP(pbmc, dims = 1:10) and RunUMAP(pbmc, graph = "wsnn").
    Stores a DimReduc in seurat.reductions[reduction_name].

    Three inputs (mutually exclusive):

    * ``reduction`` (default): embed the cells from a low-dimensional
      reduction (PCA/Harmony/ICA…). The fitted ``umap-learn`` model is stashed
      in ``dr.misc["umap_model"]`` for later transform-only projection.
    * ``graph``: embed a precomputed neighbour graph directly (e.g. the WNN
      ``"wsnn"`` graph from ``find_multi_modal_neighbors``), via UMAP's
      ``simplicial_set_embedding``.
    * ``features``: embed the cells from these genes' values in ``layer``, without
      a reduction. The model is kept as for ``reduction``.

    Give exactly one of ``dims``, ``graph`` and ``features``, as Seurat's RunUMAP
    requires one of those and ``nn.name``; with none, or more than one, it raises.

    Parameters
    ----------
    dims           : which dimensions of 'reduction' to use, 0-based
                     (``range(10)`` for Seurat's ``dims = 1:10``)
    reduction      : source reduction ('pca' by default)
    graph          : name of a precomputed graph in seurat.graphs to embed
    n_components   : output dimensions (2 for visualization)
    n_neighbors    : UMAP n_neighbors (Seurat default 30)
    min_dist       : UMAP min_dist (Seurat default 0.3)
    metric         : distance for the neighbour search in reduction mode, and,
                     in graph mode, between the centroids of the graph's
                     separate components when they are laid out, with the
                     centroids taken from the graph as given (diagonal
                     zeroed, not symmetrized), as
                     ``RunUMAP.Graph`` uses it. ``"cosine"``, Seurat's default.
                     In graph mode it is used only when the graph has more
                     than twice ``n_components`` components (isolated cells
                     count); metrics umap-learn cannot compute on such
                     centroids, such as ``"correlation"`` with isolated cells
                     or ``"mahalanobis"``, then raise, as they do in Seurat.
    reduction_name : storage key in seurat.reductions
    reduction_key  : prefix for the dimension names. ``None`` makes it from
                     ``reduction_name`` the way Seurat's ``Key()`` does, so
                     ``"umap"`` gives ``umap_1`` and ``umap_2``, and
                     ``"wnn_umap"`` gives ``wnnumap_1``.
    seed           : random seed
    n_epochs       : Seurat's ``n.epochs``. ``None`` leaves it to umap-learn in
                     reduction mode (500 up to 10,000 cells, else 200), and
                     gives 200 in graph mode; see the graph-mode notes.
    features       : genes to embed the cells from, in place of ``dims``
    layer          : the layer they are read from (Seurat's ``slot``), of ``assay``
    spread         : with ``min_dist``, how spread out the layout is
    a, b           : the curve of the layout itself, in place of the one fitted to
                     ``spread`` and ``min_dist``. Both or neither.
    learning_rate  : initial step size of the optimisation
    repulsion_strength : weight of the push between cells that are not neighbours
    negative_sample_rate : how many such cells are drawn for each neighbour
    set_op_mix_ratio : 1 keeps a neighbour if either of two cells has the other as
                     one, 0 only if both do. Not for ``graph``.
    local_connectivity : how many nearest neighbours count as fully connected. Not
                     for ``graph``.
    metric_kwds    : arguments of ``metric``, such as ``{"p": 3}`` for
                     ``"minkowski"``
    angular_rp_forest : approximate search by angle, for metrics umap-learn does
                     not know as angular. Above 4,096 cells only; below, the search
                     is exact. Not for ``graph``.
    init           : where the layout starts (Seurat's ``uwot.init``):
                     ``"spectral"``, ``"random"``, ``"pca"``, umap-learn's
                     ``"tswspectral"``, or a cells × ``n_components`` array in the
                     object's cell order
    densmap        : densMAP, which also keeps how densely the cells lie. New cells
                     cannot be placed in one, so ``project_umap`` and
                     ``map_query`` refuse it. Not for ``graph``.
    dens_lambda, dens_frac, dens_var_shift : densMAP's settings: the weight of the
                     density term, the share of the epochs that use it, and a small
                     shift that steadies it. Only with ``densmap=True``.

    Notes
    -----
    Seurat's ``uwot.sgd`` and ``uwot.approx_pow`` have no counterpart: they trade
    accuracy for speed inside the uwot library, and truecell uses umap-learn.

    Graph mode follows Seurat 6.0.1's ``RunUMAP.Graph``: the graph's diagonal
    is set to zero, the graph is laid out as given (an asymmetric ``<assay>_nn``
    is not symmetrized), from a spectral start, and the embedding is centred,
    each coordinate's mean taken off. One deliberate difference: Seurat passes
    ``n.epochs %||% 0``. In the installed umap-learn 0.5.12, 0 epochs means no
    optimisation, only the spectral start rescaled to a 10 × 10 box. truecell
    optimises for 200 epochs unless given ``n_epochs``; ``n_epochs=0`` gives Seurat's layout.
    (Seurat 6.0.1's own call does not run on umap-learn 0.5.12, which does not
    accept its ``approx_pow``.)

    With SciPy 1.13, laying out an asymmetric graph such as ``<assay>_nn`` twice in
    one session mostly gives two layouts, whatever ``seed`` is: umap-learn's spectral
    start uses a solver for symmetric matrices. ``<assay>_snn`` is not affected, and
    with SciPy 1.18 both repeat.

    A graph of many separate components (isolated cells count) is laid out from
    the components' centroids, which umap-learn holds as a dense components ×
    cells array, about 16 bytes × components × cells with ``metric="cosine"``:
    1.5 GB for 100,000 cells in 1,000 components. Seurat's call costs the same.
    A graph with no edges raises.
    """
    assay_name = assay or seurat.active_assay
    # RunUMAP.Seurat: `reduction.key %||% Key(object = reduction.name, quiet = TRUE)`.
    key = reduction_key if reduction_key is not None else update_key(reduction_name)
    dim_names = [f"{key}{i + 1}" for i in range(n_components)]

    given = [name for name, value in (("dims", dims), ("graph", graph), ("features", features))
             if value is not None]
    if len(given) != 1:
        raise ValueError(
            "run_umap needs exactly one of dims (the dimensions of reduction to "
            "embed, 0-based), graph and features, as Seurat's RunUMAP does"
            + (f", not {' and '.join(given)} together." if given else
               "; Seurat has no default dims for RunUMAP.")
        )
    if (a is None) != (b is None):
        raise ValueError("a and b are the two parameters of one curve: give both, or neither to "
                         "have them fitted to spread and min_dist.")
    dens = {"dens_lambda": dens_lambda, "dens_frac": dens_frac, "dens_var_shift": dens_var_shift}
    if not densmap and dens != _DENS_DEFAULTS:
        raise ValueError(f"{', '.join(k for k in dens if dens[k] != _DENS_DEFAULTS[k])} "
                         "only changes a densMAP: add densmap=True.")
    if isinstance(init, str) and init not in _INITS:
        raise ValueError(f"init must be one of {', '.join(map(repr, _INITS))} or an array with "
                         f"the start positions, not {init!r}."
                         + (" It is uwot's own, and umap-learn does not have it."
                            if init in _UWOT_INITS else ""))
    if graph is not None:
        built = [name for name, changed in (
            ("set_op_mix_ratio", set_op_mix_ratio != 1), ("densmap", densmap),
            ("local_connectivity", local_connectivity != 1),
            ("angular_rp_forest", angular_rp_forest)) if changed]
        if built:
            raise ValueError(f"{', '.join(built)} cannot be used with graph: they need the "
                             "neighbour search, and a graph has it behind it. Use dims or "
                             "features.")
        coords, cells = _umap_from_graph(
            seurat, graph, n_components, min_dist, seed, metric,
            200 if n_epochs is None else n_epochs, spread=spread, a=a, b=b,
            learning_rate=learning_rate, repulsion_strength=repulsion_strength,
            negative_sample_rate=negative_sample_rate, metric_kwds=metric_kwds, init=init)
        store_reduction(seurat, reduction_name, DimReduc(
            cell_embeddings=coords,
            assay_used=assay_name,
            key=key,
            cell_names=cells,
            feature_names=dim_names,
            misc={"umap_graph": graph},
        ))
        return

    from umap import UMAP

    from .neighbors import _dims_columns, _feature_rows, _rows_by_cell

    misc: dict = {}
    if features is not None:
        emb, cells, names = _feature_rows(seurat, features, assay_name, layer, "run_umap")
        misc = {"umap_features": names}
        source = "features"
    else:
        if reduction not in seurat.reductions:
            raise KeyError(f"Reduction '{reduction}' not found. Run run_pca() first.")
        source = "dims"
        # Each cell's own row, by name, in the object's order (#291); on a reduction
        # over some of the cells, the UMAP is over those cells, as Seurat's RunUMAP.
        rows, cells = _rows_by_cell(seurat, reduction, "run_umap")
        # RunUMAP.Seurat with dims: assay <- DefaultAssay(object = object[[reduction]]).
        assay_name = seurat.reductions[reduction].assay_used or assay_name
        embeddings = np.asarray(seurat.reductions[reduction].cell_embeddings)[rows]
        emb = embeddings[:, _dims_columns(dims, embeddings.shape[1], "run_umap")]
    if emb.shape[1] < n_components:
        raise ValueError(
            f"Please provide as many or more {source} than n_components: {emb.shape[1]} "
            f"{source} for {n_components} components, as Seurat's RunUMAP says."
        )

    reducer = UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=seed,
        n_epochs=n_epochs,
        spread=spread,
        a=a,
        b=b,
        learning_rate=learning_rate,
        repulsion_strength=repulsion_strength,
        negative_sample_rate=negative_sample_rate,
        set_op_mix_ratio=set_op_mix_ratio,
        local_connectivity=local_connectivity,
        metric_kwds=metric_kwds,
        angular_rp_forest=angular_rp_forest,
        init=_start(init, len(cells), n_components),
        densmap=densmap,
        **dens,
    )
    umap_coords = reducer.fit_transform(emb)  # (cells × n_components)

    store_reduction(seurat, reduction_name, DimReduc(
        cell_embeddings=umap_coords,
        assay_used=assay_name,
        key=key,
        cell_names=cells,
        feature_names=dim_names,
        misc={"umap_model": reducer, **misc},
    ))


# What umap-learn can start from; uwot has more of its own, some under the same name.
_INITS = ("spectral", "random", "pca", "tswspectral")
_UWOT_INITS = ("normlaplacian", "lvrandom", "laplacian", "spca", "agspectral", "irlba_spectral",
               "irlba_laplacian")
_DENS_DEFAULTS = {"dens_lambda": 2.0, "dens_frac": 0.3, "dens_var_shift": 0.1}


def _start(init, n_cells: int, n_components: int):
    """``init`` for umap-learn: its name, or the start positions, checked."""
    if isinstance(init, str):
        return init
    start = np.array(init, dtype=np.float32)
    if start.shape != (n_cells, n_components) or not np.isfinite(start).all():
        raise ValueError(f"init must be a {n_cells} × {n_components} array of numbers, one row "
                         f"for each cell embedded, not one of shape {start.shape}"
                         + ("." if start.shape != (n_cells, n_components) else
                            " with missing or infinite values."))
    return start


def _umap_from_graph(
    seurat,
    graph: str,
    n_components: int,
    min_dist: float,
    seed: int,
    metric: str = "cosine",
    n_epochs: int = 200,
    *,
    spread: float = 1.0,
    a: float | None = None,
    b: float | None = None,
    learning_rate: float = 1.0,
    repulsion_strength: float = 1.0,
    negative_sample_rate: int = 5,
    metric_kwds: dict | None = None,
    init="spectral",
) -> tuple[np.ndarray, list[str]]:
    """Embed a precomputed affinity graph with UMAP's simplicial_set_embedding.

    Returns the coordinates and their cells: the graph's, in the object's order,
    as Seurat assigns the embedding (#291). A graph over some of the cells embeds
    those, as ``RunUMAP.Graph`` does.
    """
    from sklearn.utils import check_random_state
    from umap.umap_ import find_ab_params, simplicial_set_embedding

    if graph not in seurat.graphs:
        raise KeyError(
            f"Graph '{graph}' not found. Run find_neighbors() or "
            "find_multi_modal_neighbors() first."
        )
    g = seurat.graphs[graph]
    mat = g.tocsr() if hasattr(g, "tocsr") else sp.csr_matrix(g)
    names = list(g.cells()) if hasattr(g, "cells") else seurat.cell_names()
    # The graph's cells that the object has, in the object's order (#291).
    at, cells = by_cell_name(names, seurat.cell_names(), f"Graph {graph!r}")
    if at is not None:
        mat = in_order(mat, (names, names), features=cells, cells=cells,
                       what=f"Graph {graph!r}")
    # RunUMAP.Graph opens with `diag(x = object) <- 0`. An SNN graph carries a
    # diagonal of 1 (every cell shares its neighbourhood with itself), and a
    # self-edge is a zero-length attraction the layout cannot use.
    mat = (mat - sp.diags(mat.diagonal())).tocsr()
    mat.eliminate_zeros()
    if mat.nnz == 0:
        raise ValueError(
            f"run_umap: graph {graph!r} has no edges between different cells, so "
            "there is nothing to lay out.")
    # The graph is both the data and the graph laid out, as in RunUMAP.Graph
    # (`data <- object`): the diagonal-zeroed graph as given, not symmetrized
    # (#274). With more components than twice n_components, umap-learn lays the
    # components out from their centroids in `data`; given no data it guessed
    # them with numpy's global random state, so `seed` did not fix the result
    # (#200). umap-learn zeroes weak edges of `graph` in place before it takes
    # those centroids, which Seurat takes from the unpruned graph, so it gets a
    # copy.
    if a is None or b is None:
        a, b = find_ab_params(spread, min_dist)
    coords, _ = simplicial_set_embedding(
        data=mat,
        graph=mat.tocoo(copy=True),
        n_components=n_components,
        initial_alpha=learning_rate,
        a=a,
        b=b,
        gamma=repulsion_strength,
        negative_sample_rate=negative_sample_rate,
        n_epochs=int(n_epochs),
        init=_start(init, len(cells), n_components),
        random_state=check_random_state(seed),
        metric=metric,
        metric_kwds=metric_kwds or {},
        densmap=False,
        densmap_kwds={},
        output_dens=False,
        output_metric="euclidean",
        output_metric_kwds={},
    )
    # RunUMAP.Graph: embeddings <- scale(embeddings, scale = FALSE).
    coords = np.asarray(coords, dtype=float)
    coords = coords - coords.mean(axis=0)
    return np.asarray(coords), cells
