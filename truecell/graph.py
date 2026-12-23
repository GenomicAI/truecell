from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Union

import numpy as np
import scipy.sparse as sp

from ._utils import name_list

if TYPE_CHECKING:
    # `Graph` and `Neighbor` convert into each other, so importing this at
    # module scope would be a genuine cycle. The runtime conversions therefore
    # import inside the function body, and this block — which never executes —
    # exists only so the annotations naming `Neighbor` resolve to the class
    # rather than to nothing.
    from .neighbor import Neighbor


class Graph:
    """Sparse graph object for cell-cell relationships (e.g. SNN graph).

    Mirrors R's Graph class from graph.R, which extends dgCMatrix.
    In Python we wrap (not inherit) a scipy CSC matrix to avoid
    scipy subclassing pitfalls.

    Slots
    -----
    - ``_matrix`` (scipy.sparse.csc_matrix) — underlying adjacency matrix
    - ``assay_used`` (Optional[str]) — assay that generated this graph
    - ``_cell_names`` (list[str]) — row/col names (cells)
    """

    __slots__ = ("_matrix", "assay_used", "_cell_names")

    def __init__(
        self,
        matrix: sp.spmatrix,
        cell_names: list[str],
        assay_used: Optional[str] = None,
    ) -> None:
        if not sp.issparse(matrix):
            matrix = sp.csc_matrix(matrix)
        else:
            matrix = matrix.tocsc()

        cell_names = name_list(cell_names)
        n = len(cell_names)
        if matrix.shape != (n, n):
            raise ValueError(
                f"matrix shape {matrix.shape} does not match "
                f"cell_names length {n} × {n}."
            )
        if len(cell_names) != len(set(cell_names)):
            raise ValueError("cell_names must be unique.")

        self._matrix = matrix
        self._cell_names = cell_names
        self.assay_used = assay_used
        self._validate()

    def _validate(self) -> None:
        if self.assay_used is not None and len(self.assay_used) == 0:
            raise ValueError("assay_used must be None or a non-empty string.")

    # ------------------------------------------------------------------
    # Delegate matrix operations to _matrix
    # ------------------------------------------------------------------

    def __getattr__(self, name: str):
        if name.startswith("_") or name == "assay_used":
            raise AttributeError(name)
        return getattr(self._matrix, name)

    @property
    def shape(self) -> tuple[int, int]:
        return self._matrix.shape

    def toarray(self) -> np.ndarray:
        return self._matrix.toarray()

    def tocsr(self) -> sp.csr_matrix:
        return self._matrix.tocsr()

    def tocsc(self) -> sp.csc_matrix:
        return self._matrix

    def __getitem__(self, key):
        return self._matrix[key]

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def cells(self) -> list[str]:
        return list(self._cell_names)

    def subset(self, cells: str | list[str]) -> "Graph":
        """Return a new Graph restricted to ``cells`` (cell×cell submatrix).

        Rows and columns follow ``cells`` in the order given, skipping names the
        graph does not have. :meth:`Truecell.subset` passes them in object order.
        """
        idx_map = {c: i for i, c in enumerate(self._cell_names)}
        keep = [c for c in name_list(cells) if c in idx_map]
        idx = [idx_map[c] for c in keep]
        sub = self._matrix[np.ix_(idx, idx)]
        return Graph(matrix=sub, cell_names=keep, assay_used=self.assay_used)

    def default_assay(self) -> Optional[str]:
        return self.assay_used

    def set_default_assay(self, value: Optional[str]) -> None:
        if value is not None and len(value) == 0:
            raise ValueError("assay_used must be None or a non-empty string.")
        self.assay_used = value

    # ------------------------------------------------------------------
    # Conversion to Neighbor
    # ------------------------------------------------------------------

    def as_neighbor(self) -> "Neighbor":
        """Each cell's neighbours, nearest first, from the entries in its row.

        As in Seurat's ``as.Neighbor``, the entries are taken for distances, and equal
        ones keep the cells' order. A graph whose cells have different numbers of
        entries, as an SNN graph has, raises ``ValueError``, as it stops Seurat.
        """
        from .neighbor import Neighbor

        mat = self._matrix.tocsr(copy=True)
        mat.sum_duplicates()                    # and each row in the cells' order
        n = mat.shape[0]
        held = np.diff(mat.indptr)
        if n and held.min() != held.max():
            fewest, most = int(held.argmin()), int(held.argmax())
            raise ValueError(
                f"Not all cells have an equal number of neighbors: {self._cell_names[fewest]!r} "
                f"has {held[fewest]} and {self._cell_names[most]!r} has {held[most]}. Use a "
                f"nearest-neighbour graph, such as find_neighbors' \"RNA_nn\"; an SNN graph has "
                f"no fixed number. subset() takes neighbours away, so run find_neighbors again "
                f"after it.")
        k = int(held[0]) if n else 0
        nn_idx, nn_dist = mat.indices.reshape(n, k), mat.data.reshape(n, k)
        order = np.argsort(nn_dist, axis=1, kind="stable")
        return Neighbor(
            nn_idx=np.take_along_axis(nn_idx, order, axis=1).astype(int),
            nn_dist=np.take_along_axis(nn_dist, order, axis=1).astype(float),
            cell_names=self._cell_names,
        )

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        n = len(self._cell_names)
        assay = f", assay={self.assay_used!r}" if self.assay_used else ""
        return f"Graph({n}×{n} sparse{assay})"


# ------------------------------------------------------------------
# Factory: as_graph
# ------------------------------------------------------------------

def as_graph(
    x: Union[np.ndarray, sp.spmatrix, "Neighbor"],
    cell_names: Optional[list[str]] = None,
    assay_used: Optional[str] = None,
    weighted: bool = True,
) -> Graph:
    """Convert a matrix or Neighbor to a Graph.  Mirrors R as.Graph().

    ``cell_names`` names the rows of a matrix; a Neighbor and a Graph have their own.
    ``weighted=False`` turns a Neighbor's distances into ones, and changes nothing else.
    A Graph is returned as it is, or, when ``assay_used`` is given, as a new one made
    from that assay.
    """
    from .neighbor import Neighbor

    if isinstance(x, Graph):
        return x if assay_used is None else Graph(x.tocsc().copy(), x.cells(), assay_used)

    if isinstance(x, Neighbor):
        return Graph(x.as_graph(weighted=weighted).tocsc(), x.cell_names, assay_used)

    if sp.issparse(x) or isinstance(x, np.ndarray):
        if cell_names is None:
            n = x.shape[0]
            cell_names = [str(i) for i in range(n)]
        return Graph(matrix=x, cell_names=cell_names, assay_used=assay_used)

    raise TypeError(f"Cannot convert {type(x).__name__} to Graph.")
