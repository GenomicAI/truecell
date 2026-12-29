"""KNN and SNN graph construction.

Mirrors Seurat's FindNeighbors().
"""
from __future__ import annotations

import warnings
from typing import Optional, Union

import numpy as np
import scipy.sparse as sp

from .command import log_truecell_command
from .graph import Graph
from .neighbor import Neighbor


def _rows_by_cell(seurat, reduction: str, function: str,
                  some_cells: bool = True) -> tuple[np.ndarray, list[str]]:
    """The rows of ``reduction`` in the object's cell order, and their cells.

    Seurat puts a reduction in the object's order when it is assigned, so every
    function reads each cell's own row whatever order the reduction was built in
    (#291). Here the reduction keeps its own order, and the functions that read it
    take its rows by cell name. A reduction over some of the object's cells gives
    those cells, in the object's order, as Seurat's ``FindNeighbors`` and
    ``RunUMAP`` work on them alone; ``some_cells=False`` stops instead, for the
    functions that need every cell. A reduction with cells the object does not
    have stops.
    """
    from ._layers import by_cell_name

    held = seurat.reductions[reduction].cells()
    object_cells = seurat.cell_names()
    at, ordered = by_cell_name(held, object_cells,
                               f"{function}: reduction {reduction!r}")
    if len(ordered) < len(object_cells) and not some_cells:
        raise ValueError(
            f"{function} needs a reduction over every cell, but {reduction!r} holds "
            f"{len(ordered)} of the object's {len(object_cells)} cells. Run it on "
            f"the cells the reduction has: "
            f"obj.subset(cells=obj.reductions[{reduction!r}].cells())."
        )
    return (np.arange(len(held)) if at is None else np.asarray(at, dtype=int)), ordered


def _feature_rows(seurat, features, assay: str, layer: str,
                  function: str) -> tuple[np.ndarray, list[str], list[str]]:
    """The cells × ``features`` values of an assay's layer, its cells and the features.

    The cells are in the object's order; an assay over some of them gives those, as in
    Seurat. A feature the layer lacks stops.
    """
    from ._sparse import as_dense
    from ._utils import name_list
    from .assay5 import read_joined

    features = name_list(features)
    if not features:
        raise ValueError(f"{function}: features is empty.")
    if assay not in seurat.assays:
        raise KeyError(f"Assay {assay!r} not found; the object has {list(seurat.assays)}.")
    values, held, cells = read_joined(seurat.assays[assay], layer, function, assay,
                                      features=features)
    if len(held) < len(features):
        known = set(held)
        lacking = [f for f in features if f not in known]
        raise KeyError(f"{function}: {len(lacking)} of the {len(features)} features are not in "
                       f"the {layer!r} layer of assay {assay!r} (first: {lacking[0]!r}).")
    column = {c: i for i, c in enumerate(cells)}
    ordered = [c for c in seurat.cell_names() if c in column]
    return as_dense(values)[:, [column[c] for c in ordered]].T, ordered, features


def _dims_columns(dims, n_dims: int, function: str) -> list[int]:
    """The 0-based columns ``dims`` names, checked against the reduction's width.

    Seurat stops with "More dimensions specified in dims than have been
    computed" rather than index past the reduction's last column.
    """
    if dims is None:
        raise ValueError(
            f"{function} needs dims, the reduction's dimensions to use (0-based, "
            "as range(10) for Seurat's 1:10)."
        )
    if isinstance(dims, (str, bytes, int, np.integer)):
        raise TypeError(
            f"{function} takes dims as a list of 0-based positions, as range(10) "
            f"for Seurat's 1:10, not {dims!r}."
        )
    columns = list(dims)
    # A boolean mask once indexed by mask and would now count as 0s and 1s, and
    # a float would be truncated: refuse both rather than pick columns silently.
    bad = [d for d in columns
           if isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer))]
    if bad:
        raise TypeError(
            f"{function} takes dims as whole-number positions (0-based), not "
            f"{bad[0]!r}. A boolean mask gives positions through numpy.flatnonzero."
        )
    columns = [int(d) for d in columns]
    if any(c < 0 for c in columns):
        raise ValueError(
            f"{function}: dims are 0-based positions and cannot be negative "
            f"(got {min(columns)}). R's negative indices, which leave a dimension "
            "out, have no counterpart here."
        )
    if columns and max(columns) >= n_dims:
        raise ValueError(
            f"More dimensions specified in dims than have been computed: dims goes "
            f"to {max(columns)} (0-based), the reduction has {n_dims}."
        )
    return columns


# Seurat's FindNeighbors(dims = 1:10), 0-based. A range is immutable.
SEURAT_NEIGHBOR_DIMS = range(10)


def find_neighbors(
    seurat,
    dims: Union[list[int], range] = SEURAT_NEIGHBOR_DIMS,
    k_param: int = 20,
    assay: Optional[str] = None,
    reduction: str = "pca",
    graph_name: Optional[str] = None,
    return_neighbor: bool = False,
    compute_snn: Optional[bool] = None,
    prune_snn: float = 1 / 15,
    seed: int = 42,
    l2_norm: bool = False,
) -> None:
    """Build KNN and SNN graphs from a low-dimensional embedding.

    Mirrors R's ``FindNeighbors(pbmc, dims = 1:10)``. Stores ``Graph`` objects in
    ``seurat.graphs[f"{graph_name}_nn"]`` and ``seurat.graphs[f"{graph_name}_snn"]``.

    Parameters
    ----------
    dims        : which dimensions of ``reduction`` to use, 0-based; the first
                  10 (``range(10)``) by default, Seurat's ``dims = 1:10``. A
                  dimension past the reduction's last stops, as in Seurat.
                  ``None`` raises: Seurat's ``dims = NULL`` builds the graph on
                  the assay's variable features instead, a path truecell does
                  not have. Ten can be too few to separate rare or similar
                  cell types: compare with ``range(30)``
    k_param     : number of nearest neighbors, **including the cell itself**. With
                  fewer cells than that it warns and takes the number of cells - 1,
                  as Seurat does
    assay       : not used when the reduction records its assay, as Seurat's
                  ``FindNeighbors`` does not use it when ``dims`` is given: the
                  graphs are named after the reduction's assay. A different
                  ``assay`` warns. It names them only for a reduction with no
                  assay recorded, and the active assay does when it is ``None``.
    reduction   : which reduction to use ('pca' by default)
    graph_name  : prefix for graph names (defaults to the reduction's assay,
                  ``ADT_snn`` for a protein PCA, as in Seurat). With
                  ``return_neighbor=True`` it names the ``Neighbor`` outright,
                  rather than acting as a prefix.
    return_neighbor : store the raw KNN result — indices and distances — as a
                  ``Neighbor`` in ``seurat.neighbors`` instead of building
                  graphs. Seurat's ``return.neighbor``.
    compute_snn : build the SNN graph. Defaults to ``not return_neighbor``,
                  as in Seurat, which cannot do both.
    prune_snn   : edges with Jaccard index below this are pruned (Seurat default 1/15)
    seed        : has no effect. The neighbour search is exact, so every seed
                  gives the same graphs; Seurat's ``FindNeighbors`` takes no
                  seed. Kept so that calls passing it still run.
    l2_norm     : divide each cell's values by their length first (Seurat's
                  ``l2.norm``), so that distances compare directions, as a cosine
                  similarity does. The reduction itself does not change

    Notes
    -----
    The graphs, and the ``Neighbor``, are named after the assay the reduction was
    made from, as Seurat names them: neighbours on ``apca`` (run on ``ADT``) give
    ``ADT_nn`` and ``ADT_snn`` whatever assay is active, and leave the RNA graphs
    alone. ``find_clusters`` reads ``"<active assay>_snn"`` by default, so after
    neighbours on a protein PCA it needs ``graph_name="ADT_snn"``, as Seurat's
    ``FindClusters`` does.

    ``return_neighbor=True`` stores a ``Neighbor`` under ``f"{assay}.nn"`` — a
    **dot**, where the graphs use an underscore (``RNA.nn`` against ``RNA_nn`` /
    ``RNA_snn``). That is Seurat's naming, and the separator is the only thing
    distinguishing the two in a printout.

    The stored indices are **0-based**, where R's ``Indices()`` are 1-based.
    Everything else — the k columns, self first at distance 0, the ordering — is
    the same.
    """
    if compute_snn is None:
        compute_snn = not return_neighbor
    elif compute_snn and return_neighbor:
        # R warns and computes no SNN rather than refusing the call.
        warnings.warn(
            "The SNN graph is not computed if return_neighbor is True.",
            stacklevel=2,
        )
        compute_snn = False

    # Get embeddings
    if reduction not in seurat.reductions:
        raise KeyError(f"Reduction '{reduction}' not found. Run run_pca() first.")
    # Seurat's FindNeighbors with dims: `assay <- DefaultAssay(object[[reduction]])`,
    # whatever `assay` says; the graphs, their assay and the Neighbor take its
    # name (#299). A reduction with no assay recorded falls back to `assay`.
    made_from = getattr(seurat.reductions[reduction], "assay_used", None) or None
    if made_from and assay is not None and assay != made_from:
        warnings.warn(
            f"find_neighbors names the graphs after the assay reduction "
            f"{reduction!r} was made from, {made_from!r}, as Seurat's FindNeighbors "
            f"does; assay={assay!r} is not used.",
            stacklevel=2,
        )
    assay_name = made_from or assay or seurat.active_assay
    # The reduction's rows by cell name, in the object's order; on a reduction
    # over some of the cells, the graphs are over those cells, as in Seurat.
    rows, cells = _rows_by_cell(seurat, reduction, "find_neighbors")
    embeddings = np.asarray(seurat.reductions[reduction].cell_embeddings)

    dims_list = _dims_columns(dims, embeddings.shape[1], "find_neighbors")
    emb = embeddings[rows][:, dims_list]
    if l2_norm:
        length = np.sqrt((emb ** 2).sum(axis=1, keepdims=True))
        emb = np.divide(emb, length, out=np.zeros_like(emb, dtype=float), where=length > 0)

    n_cells = len(cells)
    if n_cells < 2:
        raise ValueError(
            f"find_neighbors needs 2 cells or more; reduction {reduction!r} has {n_cells}.")
    if n_cells < k_param:
        warnings.warn(
            f"k_param ({k_param}) is larger than the number of cells ({n_cells}). "
            f"Setting k_param to number of cells - 1 ({n_cells - 1}), as Seurat does.",
            stacklevel=2,
        )
        k_param = n_cells - 1

    # Build KNN
    nn_idx, nn_dist = _build_knn(emb, k_param, seed)

    if return_neighbor:
        # The distances have always been computed here and thrown away; this is
        # the branch that keeps them. Seurat stores no graph at all in this mode.
        seurat.neighbors[graph_name or f"{assay_name}.nn"] = Neighbor(
            nn_idx=nn_idx,
            nn_dist=nn_dist,
            cell_names=cells,
            alg_info={"k_param": k_param, "reduction": reduction,
                      "assay": assay_name},
        )
    else:
        prefix = graph_name or assay_name
        seurat.graphs[f"{prefix}_nn"] = Graph(
            matrix=_knn_to_sparse(nn_idx, n_cells),
            cell_names=cells, assay_used=assay_name,
        )
        if compute_snn:
            seurat.graphs[f"{prefix}_snn"] = Graph(
                matrix=_build_snn(nn_idx, n_cells, k_param, prune_snn),
                cell_names=cells, assay_used=assay_name,
            )

    log_truecell_command(
        seurat, "FindNeighbors", assay=assay_name, reduction=reduction,
        params={"k_param": k_param, "prune_snn": prune_snn,
                "return_neighbor": return_neighbor, "compute_snn": compute_snn,
                "dims": dims_list, "l2_norm": l2_norm},
    )


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _build_knn(
    embeddings: np.ndarray,
    k: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (nn_idx, nn_dist) of shape (n_cells, k), *including self*.

    Matches Seurat, whose ``k.param`` neighbourhood includes the cell itself
    (column 0, at distance 0), i.e. k total entries / k-1 other cells.
    The search is exact, so ``seed`` is unused; it is kept for the callers
    whose own ``seed`` has no effect either (#214).

    Above 15 dimensions scikit-learn takes distances from sqrt(|x|² - 2 x·y + |y|²),
    which put a cell up to 3e-6 from itself. They are computed again from the
    coordinates, as RANN's are; the neighbours are the search's.
    """
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=-1)
    nn.fit(embeddings)
    indices = nn.kneighbors(embeddings, return_distance=False)

    points = np.asarray(embeddings, dtype=np.float64)
    distances = np.empty(indices.shape)
    step = max(1, 4_000_000 // max(1, k * points.shape[1]))
    for start in range(0, len(points), step):
        near = indices[start:start + step]
        diff = points[near] - points[start:start + step, None, :]
        distances[start:start + step] = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
    order = np.argsort(distances, axis=1, kind="stable")
    return np.take_along_axis(indices, order, axis=1), np.take_along_axis(distances, order, axis=1)


def _knn_to_sparse(nn_idx: np.ndarray, n_cells: int) -> sp.csc_matrix:
    """Build the binary KNN adjacency matrix (nn_idx includes self).

    Seurat's ``nn`` graph is the raw *directed* KNN —
    ``sparseMatrix(i = i, j = j, x = 1)`` over the ranked neighbour table, with
    no symmetrisation. So every row has exactly ``k`` entries and the column
    sums vary with how often a cell is chosen as someone else's neighbour;
    ``nnz`` is exactly ``n * k``. Symmetrising here would both change those
    counts and destroy the in-degree signal (hub cells appear in many
    neighbourhoods). Neither of Seurat's graph consumers symmetrises. Here
    ``run_umap`` passes the graph as given as UMAP's data, as Seurat's
    ``RunUMAP.Graph`` does (#307), but lays out its symmetrised form, where
    Seurat lays out the graph as given (#274); ``run_spca`` uses the graph as
    given, as Seurat's ``RunSPCA`` does (#311).
    """
    n, k = nn_idx.shape
    rows = np.repeat(np.arange(n), k)
    cols = nn_idx.flatten()
    data = np.ones(len(rows), dtype=np.float64)
    return sp.coo_matrix(
        (data, (rows, cols)), shape=(n_cells, n_cells)
    ).tocsc()


def _build_snn(
    nn_idx: np.ndarray,
    n_cells: int,
    k: int,
    prune_snn: float,
) -> sp.csc_matrix:
    """Build sparse SNN graph with Jaccard similarity weights.

    SNN[i,j] = |NN(i) ∩ NN(j)| / |NN(i) ∪ NN(j)|, where each neighbourhood has
    ``k`` members (self included, matching Seurat). Edges with Jaccard below
    ``prune_snn`` are dropped.

    The diagonal is *kept*: a cell shares its whole neighbourhood with itself,
    so ``SNN[i,i] = k / (2k − k) = 1``. Seurat's ``ComputeSNN`` stores it (all
    ``n`` diagonal entries are 1) and downstream code relies on that — notably
    ``RunUMAP.Graph``, which zeroes the diagonal itself rather than assuming it
    is absent. Dropping it here made the stored graph disagree with Seurat's in
    both ``nnz`` and ``sum``.

    The intersection is computed via a sparse matrix product and kept sparse
    throughout — never materialised as a dense n×n array — so this scales to
    large cell counts.
    """
    n = nn_idx.shape[0]
    # Membership matrix M[i, j] = 1 if j ∈ NN(i). nn_idx already includes self,
    # so each row has exactly k ones.
    rows = np.repeat(np.arange(n), k)
    cols = nn_idx.flatten()
    vals = np.ones(len(rows), dtype=np.float64)
    M = sp.csr_matrix((vals, (rows, cols)), shape=(n_cells, n_cells), dtype=np.float64)

    # |NN(i) ∩ NN(j)| as a *sparse* product (nonzero only for overlapping
    # neighbourhoods). Seurat computes this in double; float32 here put ~3e-08
    # on every stored weight. That did not change *which* edges survive — the
    # weak Python ``prune_snn`` is cast down to float32 for the comparison, so
    # both sides round the same way — but the weights are exact ratios of small
    # integers, so agreeing with Seurat to machine epsilon is free.
    inter = (M @ M.T).tocoo()
    r, c, inter_vals = inter.row, inter.col, inter.data

    # |NN(i) ∪ NN(j)| = k + k − |intersection|.
    union = 2 * k - inter_vals
    jaccard = inter_vals / np.maximum(union, 1.0)

    keep = jaccard >= prune_snn
    snn = sp.csc_matrix(
        (jaccard[keep], (r[keep], c[keep])), shape=(n_cells, n_cells)
    )
    return snn
