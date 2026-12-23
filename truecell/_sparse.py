from __future__ import annotations


import numpy as np
import scipy.sparse as sp


def is_sparse(x) -> bool:
    return sp.issparse(x)


def as_sparse(x, format: str = "csc") -> sp.spmatrix:
    """Convert a dense matrix or another sparse format to a scipy sparse matrix."""
    if sp.issparse(x):
        return x.asformat(format)
    arr = np.asarray(x)
    converter = {"csc": sp.csc_matrix, "csr": sp.csr_matrix, "coo": sp.coo_matrix}
    return converter.get(format, sp.csc_matrix)(arr)


def as_dense(x) -> np.ndarray:
    if sp.issparse(x):
        return x.toarray()
    return np.asarray(x)


def without_repeats(x):
    """``x``, or a sorted copy of it with several entries for one place added up.

    Their sum is what such a matrix means and how SciPy reads it, but code that goes
    through ``x.data`` takes each part for a value. Only raw ``(data, indices, indptr)``
    arrays make one.
    """
    if not sp.issparse(x) or x.format not in ("csc", "csr") or x.has_canonical_format:
        return x
    x = x.copy()
    x.sum_duplicates()
    return x


def is_matrix_empty(x) -> bool:
    """Mirrors R IsMatrixEmpty — True when any dimension is 0."""
    if x is None:
        return True
    # By shape alone where there is one: np.asarray would read a LazyMatrix's
    # whole store into memory to look at it.
    shape = getattr(x, "shape", None)
    if shape is not None and len(shape) == 2:
        return 0 in shape
    arr = np.asarray(x)
    return arr.size == 0 or 0 in arr.shape


def empty_sparse(nrow: int = 0, ncol: int = 0) -> sp.csc_matrix:
    return sp.csc_matrix((nrow, ncol), dtype=np.float64)


def empty_dense(nrow: int = 0, ncol: int = 0) -> np.ndarray:
    return np.empty((nrow, ncol), dtype=np.float64)


def check_matrix(x, rows: list[str] | None = None, cols: list[str] | None = None) -> None:
    """Validate matrix dimensions against expected row/col names."""
    if rows is not None and x.shape[0] != len(rows):
        raise ValueError(
            f"Matrix has {x.shape[0]} rows but {len(rows)} row names were supplied."
        )
    if cols is not None and x.shape[1] != len(cols):
        raise ValueError(
            f"Matrix has {x.shape[1]} columns but {len(cols)} col names were supplied."
        )

