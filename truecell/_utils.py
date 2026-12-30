from __future__ import annotations

import copy
import os
import re
import warnings
from collections.abc import Iterator, Mapping

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._sparse import numbers


def count_detected(matrix, margin: int = 2,
                   stored_entries: bool | None = None) -> np.ndarray:
    """Count the detected entries along one margin, as an int array.

    ``margin=2`` gives one count per column (cell), ``margin=1`` one per row
    (feature), in R's ``apply`` convention. This is the count behind
    ``nFeature``, ``min_features`` and ``min_cells``, and Seurat 6.0.1 uses
    one of two rules, by where the counts are held:

    * **In memory** (a dense or ``scipy.sparse`` matrix, a ``dgCMatrix`` in
      R): entries greater than zero. ``.CalcN`` takes
      ``colSums(object > 0)``, the v5 constructor ``csum(counts > 0)`` and
      ``fsum(counts > 0)``, and ``CreateAssayObject`` ``colSums(counts > 0)``
      and ``rowSums(counts > 0)``. A zero stored in a sparse matrix (from
      triplets that include zeros, or left by sparse arithmetic) and an entry
      below zero do not count.
    * **On disk** (a :class:`~truecell.lazy.LazyMatrix`, a BPCells
      ``IterableMatrix`` in R): stored entries. Seurat's on-disk path uses
      ``BPCells::matrix_stats(..., "nonzero")``, which counts every entry the
      store holds, a stored zero or a negative value included. The count comes
      from the store's ``indptr`` / ``indices``
      (:meth:`~truecell.lazy.LazyMatrix.nnz_per_col`,
      :meth:`~truecell.lazy.LazyMatrix.nnz_per_row`), with no test of the values.

    ``stored_entries=None`` picks the rule from the type: stored entries for a
    ``LazyMatrix``, ``> 0`` otherwise. Pass ``True`` for an in-memory sparse
    block cut from a store (the result of filtering one), which Seurat would
    still hold on disk; a ``LazyMatrix`` is always counted by stored entries.
    """
    from .lazy import is_lazy

    if margin not in (1, 2):
        raise ValueError(f"margin must be 1 (rows) or 2 (columns), got {margin!r}")

    if is_lazy(matrix):
        return matrix.nnz_per_col() if margin == 2 else matrix.nnz_per_row()

    stored = bool(stored_entries)
    if sp.issparse(matrix):
        # Read the counts off the compressed structure, with no boolean copy
        # of the matrix: along the compressed axis, a cumulative count of the
        # kept entries taken at indptr; along the other, a bincount of their
        # indices.
        m = matrix if matrix.format in ("csc", "csr") else matrix.tocsc()
        if not stored and not m.has_canonical_format:
            # `matrix > 0` sums duplicate entries before testing them.
            m = m.copy()
            m.sum_duplicates()
        compressed_axis_is_cols = m.format == "csc"
        n_out = m.shape[1] if margin == 2 else m.shape[0]
        indptr = np.asarray(m.indptr, dtype=np.int64)
        if (margin == 2) == compressed_axis_is_cols:
            if stored:
                return np.diff(indptr)
            cum = np.concatenate(([0], np.cumsum(m.data > 0, dtype=np.int64)))
            return np.diff(cum[indptr])
        idx = m.indices if stored else m.indices[m.data > 0]
        return np.bincount(idx, minlength=n_out).astype(np.int64)
    arr = np.asarray(matrix)
    hit = (arr != 0) if stored else (arr > 0)
    return hit.sum(axis=0 if margin == 2 else 1).astype(np.int64).ravel()


def calc_n(matrix, margin: int = 2,
           stored_entries: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Compute nCount (sums) and nFeature (detected entries) along one margin.

    ``margin=2`` (the default) works down **columns** — one pair of numbers per
    cell, which is what Seurat's ``.CalcN`` does and what every caller here
    wants. ``margin=1`` works across **rows**, giving the same two numbers per
    feature.

    R's ``apply`` convention, not NumPy's: margin 1 is rows and 2 is columns, so
    ``margin`` names the axis being *indexed*, not the axis being reduced over.

    nFeature follows :func:`count_detected`: entries greater than zero for an
    in-memory matrix (``colSums(object > 0)``), stored entries for a
    :class:`~truecell.lazy.LazyMatrix` (BPCells' ``"nonzero"`` statistic, as
    Seurat's on-disk path counts). ``stored_entries`` is passed through.

    Returns (nCount, nFeature) as 1-D float arrays.
    """
    from .lazy import is_lazy

    if margin not in (1, 2):
        raise ValueError(f"margin must be 1 (rows) or 2 (columns), got {margin!r}")

    if is_lazy(matrix):
        # Seurat has a dedicated `.CalcN.IterableMatrix` for exactly this, and
        # for the same reason: these two numbers are wanted for every cell the
        # moment an object is built, so computing them densely would end an
        # on-disk layer's life in the constructor. Both are streaming
        # reductions over the store's own index arrays.
        if margin == 2:
            return (matrix.sum(axis=0).astype(float),
                    matrix.nnz_per_col().astype(float))
        # No streaming per-row nnz on the store, and densifying is exactly what
        # a lazy layer exists to avoid — so walk it in cell blocks instead.
        total = np.zeros(matrix.shape[0])
        nz = np.zeros(matrix.shape[0])
        for _start, _stop, block in matrix.col_blocks():
            total += np.asarray(block.sum(axis=1)).ravel()
            nz += np.diff(block.tocsr().indptr)
        return total.astype(float), nz.astype(float)

    nfeature = count_detected(matrix, margin, stored_entries).astype(float)
    axis = 0 if margin == 2 else 1
    if sp.issparse(matrix):
        ncount = np.asarray(matrix.sum(axis=axis)).flatten()
    else:
        ncount = np.asarray(matrix).sum(axis=axis).flatten()
    return ncount.astype(float), nfeature


def match_cells(
    query: list[str],
    target: list[str],
    error_missing: bool = False,
) -> np.ndarray:
    """Return integer indices of query items in target (like R match()).

    Returns -1 for items not found. Raises if error_missing=True and any are absent.
    """
    target_index = {v: i for i, v in enumerate(target)}
    idx = np.array([target_index.get(q, -1) for q in query], dtype=int)
    if error_missing and (idx == -1).any():
        missing = [q for q, i in zip(query, idx) if i == -1]
        raise KeyError(f"Cells not found in target: {missing}")
    return idx


def intersect_names(a: list[str], b: list[str]) -> list[str]:
    b_set = set(b)
    return [x for x in a if x in b_set]


def unique_names(names: list[str]) -> bool:
    return len(names) == len(set(names))


def detached(value):
    """An independent copy of ``value``: a change to one never shows in the other.

    What R's copy on modify gives. Three things stay shared: a matrix on disk (a
    :class:`~truecell.lazy.LazyMatrix` or a memory map), which would be read
    into memory; a fitted UMAP model, which holds its training data and is only
    read; and an object that cannot be copied, such as an open file or a search index.
    """
    from .lazy import is_lazy

    if is_lazy(value) or isinstance(value, np.memmap):
        return value
    if type(value).__module__.partition(".")[0] == "umap":
        return value
    if type(value) is dict:
        return {k: detached(v) for k, v in value.items()}
    if type(value) in (list, tuple):
        return type(value)(detached(v) for v in value)
    try:
        return copy.deepcopy(value)
    except Exception:  # noqa: BLE001 - whatever the object's own copy hooks raise
        return value


def slim_copy(value):
    """A copy of ``value`` whose matrices are the same objects, and nothing else is.

    For a copy made to save memory. Shared: arrays, sparse matrices, layers on
    disk, the values of an image's coordinate tables, and a neighbour search
    index. Every object, dict, list and table around them is new, at any depth.
    """
    from ._keys import AssayDict
    from .lazy import is_lazy
    from .logmap import LogMap

    if isinstance(value, np.ndarray) or sp.issparse(value) or is_lazy(value):
        return value
    if isinstance(value, LogMap):
        return value.copy()
    if type(value) in (dict, AssayDict):
        return {k: slim_copy(v) for k, v in value.items()}
    if type(value) in (list, tuple):
        return type(value)(slim_copy(v) for v in value)
    if isinstance(value, (pd.DataFrame, pd.Series, pd.Categorical)):
        return value.copy()
    try:
        out = copy.copy(value)
    except Exception:  # noqa: BLE001 - whatever the object's own copy hooks raise
        return value
    if type(value).__module__.split(".")[0] != "truecell":
        return out
    slots = [s for cls in type(value).__mro__ for s in vars(cls).get("__slots__", ())]
    for name in [*slots, *getattr(value, "__dict__", {})]:
        part = getattr(value, name, None)
        if part is None or name == "alg_idx":
            continue
        setattr(out, name, part.copy(deep=False) if name == "_coords" else slim_copy(part))
    return out


def names_from_mapping(old_names: list[str], new_names: Mapping) -> list:
    """``old_names`` with those in ``new_names`` (old name to new) replaced.

    R's named ``new.names``. A name that is not among ``old_names`` raises, as
    it stops Seurat.
    """
    mapping = {str(old): new for old, new in new_names.items()}
    held = set(old_names)
    unknown = [c for c in mapping if c not in held]
    if unknown:
        shown = ", ".join(unknown[:5]) + (", ..." if len(unknown) > 5 else "")
        raise ValueError(f"new_names renames {len(unknown)} cell(s) not present ({shown}).")
    return [mapping.get(c, c) for c in old_names]


def by_old_name(new_names, old_names: list[str]):
    """``new_names``, with a Series indexed by cell name made the ``{old: new}`` it means."""
    if not isinstance(new_names, pd.Series):
        return new_names
    names = given_names(new_names.index, old_names, "cell")
    return list(new_names) if names is None else dict(zip(names, new_names))


def new_cell_names(old_names: list[str], new_names) -> list:
    """One new name for each of ``old_names``, from a list or a ``{old: new}`` mapping."""
    new_names = by_old_name(new_names, old_names)
    if isinstance(new_names, Mapping):
        return names_from_mapping(old_names, new_names)
    new_names = name_list(new_names)
    if len(new_names) != len(old_names):
        raise ValueError(f"new_names has {len(new_names)} names for {len(old_names)} cells; "
                         "it must match the number of cells.")
    return new_names


def validate_cell_names(names) -> list[str]:
    return _validate_names(names, "Cell")


def validate_feature_names(names) -> list[str]:
    return _validate_names(names, "Feature")


def _validate_names(names, kind: str) -> list[str]:
    names = name_list(names)
    if not unique_names(names):
        index = pd.Index(names)
        repeated = [str(n) for n in index[index.duplicated()].unique()]
        raise ValueError(f"{kind} names must be unique. {len(repeated)} repeated: "
                         f"{', '.join(repeated[:5])}{', ...' if len(repeated) > 5 else ''}.")
    return names


def given_names(index: pd.Index, known: list, kind: str, extra: bool = False) -> list | None:
    """The names in the index of a Series or DataFrame given for the cells or genes
    ``known``, or ``None`` when it has none and its values go by position, as a list's do.

    One that pandas numbered itself (a ``RangeIndex`` from 0) has none, unless those
    numbers are all names in ``known``. A number and its text are the same name, as cell
    names read off a table's numeric column are text. A name given twice raises
    ``ValueError``, and so does one that is not known; with ``extra`` it is enough that
    one of them is.
    """
    names = list(index)
    if names == known or not names:
        return names or None
    held = {str(name): name for name in known}
    names = [held.get(str(name), name) for name in names]
    known_names = set(known)
    unknown = [name for name in names if name not in known_names]
    if unknown and isinstance(index, pd.RangeIndex) and index.start == 0 and index.step == 1:
        return None
    if len(unknown) > (len(names) - 1 if extra else 0):
        raise ValueError(
            f"Cannot find {len(unknown)} of the {len(names)} {kind} names given, e.g. "
            f"{', '.join(map(str, unknown[:3]))}. A pandas object is matched by its names; pass "
            "a list or an array to give values by position.")
    if not unique_names(names):
        raise ValueError(f"Some {kind} names are given more than once, e.g. "
                         f"{pd.Index(names)[pd.Index(names).duplicated()][0]}.")
    return names


def frame_by_name(frame: pd.DataFrame, features: list[str] | None, cells: list[str] | None):
    """``(matrix, its features, its cells)`` of a DataFrame given as an assay's layer.

    Rows and columns with names are put in the order of ``features`` and ``cells``, the
    assay's, which need not all be there. An axis without names (:func:`given_names`), or
    given as ``None`` because the caller has names for it, is left as it is, and its names
    are ``None``.
    """
    rows: pd.Index = frame.index
    if features is not None and not isinstance(rows, pd.RangeIndex) and not (
            {str(name) for name in rows} <= set(features)):
        rows = pd.Index(sanitize_feature_names(rows))     # as the assay's own were
    matrix = np.array(numbers(frame))          # not a view the caller can still change
    own: list[list[str] | None] = []
    for axis, (index, every, kind) in enumerate(((rows, features, "feature"),
                                                 (frame.columns, cells, "cell"))):
        names = None if every is None else given_names(index, every, kind)
        if every is not None and names is not None and names != every:
            at = {name: i for i, name in enumerate(names)}
            names = [name for name in every if name in at]
            matrix = matrix.take([at[name] for name in names], axis=axis)
        own.append(names)
    return matrix, own[0], own[1]


def name_list(names) -> list:
    """``names`` as a list. One name may be given as a string, which is not its letters."""
    return [names] if isinstance(names, str) else list(names)


def known_features(chosen, names) -> list[str]:
    """The variable features ``chosen``, without those the assay (``names``) lacks.

    As in Seurat, the ones left out are named in a warning, and it is an error when none
    is left.
    """
    chosen = name_list(chosen)
    held = set(names)
    known = [name for name in chosen if name in held]
    if len(known) < len(chosen):
        unknown = [str(name) for name in chosen if name not in held]
        if not known:
            raise ValueError("None of the variable features is in this assay: "
                             + ", ".join(unknown[:10]) + ("..." if len(unknown) > 10 else ""))
        warnings.warn(
            "Variable features this assay does not have are left out: "
            + ", ".join(unknown[:10]) + ("..." if len(unknown) > 10 else ""), UserWarning,
            skip_file_prefixes=(os.path.join(os.path.dirname(__file__), ""),))
    return known


def names_chosen(chosen, names: list[str], kind: str) -> list | None:
    """The names that one part of ``obj[cells, features]`` or ``assay[features, cells]``
    stands for, or ``None`` for all of them (``:`` or ``None``).

    ``chosen`` is a name, names, a boolean for each of ``names``, or a slice of their
    positions. A boolean Series with names in its index is matched by them, as in pandas:
    it needs one for each of ``names``, and may have more. ``kind`` is what an error calls them.
    """
    if chosen is None or (isinstance(chosen, slice) and chosen == slice(None)):
        return None
    if isinstance(chosen, slice):
        ends = (chosen.start, chosen.stop, chosen.step)
        if not all(end is None or isinstance(end, (int, np.integer)) for end in ends):
            raise TypeError(f"A slice takes {kind}s by position, as in [0:5], not by name.")
        return names[chosen]
    if isinstance(chosen, str) or not pd.api.types.is_list_like(chosen):
        if isinstance(chosen, str):
            return [chosen]
        raise TypeError(f"{kind}s are given by name, as a boolean for each or as a slice, not "
                        f"by {type(chosen).__name__}.")
    values = list(chosen)
    if pd.api.types.infer_dtype(values, skipna=True) != "boolean" and not (
            hasattr(chosen, "dtype") and pd.api.types.is_bool_dtype(chosen.dtype)):
        return values
    given = (given_names(chosen.index, names, kind, extra=True)
             if isinstance(chosen, pd.Series) else None)
    if given is not None:
        by_name = dict(zip(given, values))
        lacking = [name for name in names if name not in by_name]
        if lacking:
            raise ValueError(f"The booleans are for other {kind}s: {len(lacking)} of the "
                             f"{len(names)} have none, e.g. {', '.join(map(str, lacking[:3]))}.")
        values = [by_name[name] for name in names]
    elif len(values) != len(names):
        raise ValueError(f"{len(values)} booleans for {len(names)} {kind}s: give one for each.")
    if pd.isna(np.array(values, dtype=object)).any():
        raise ValueError(f"A boolean is missing for some {kind}s; fillna(False) leaves them out.")
    return [name for name, keep in zip(names, values) if keep]


def frame_names(matrix, feature_names, cell_names):
    """The names to give a matrix's rows and columns: the ones passed, or else a
    pandas DataFrame's own index and columns, as ``CreateSeuratObject`` reads a
    data frame's.

    An axis pandas numbered itself (a ``RangeIndex`` from 0) has no names, so it
    stays ``None`` and gets the generated ones.
    """
    import pandas as pd

    def labels(axis):
        if isinstance(axis, pd.RangeIndex) and axis.start == 0 and axis.step == 1:
            return None
        return [str(name) for name in axis]

    if isinstance(matrix, pd.DataFrame):
        if feature_names is None:
            feature_names = labels(matrix.index)
        if cell_names is None:
            cell_names = labels(matrix.columns)
    return tuple([names] if isinstance(names, str) else names
                 for names in (feature_names, cell_names))


def sanitize_feature_names(names) -> list[str]:
    """Replace underscores and pipes with dashes in feature names, as Seurat does.

    SeuratObject's ``CheckFeaturesNames``, which ``CreateAssayObject`` and
    ``CreateAssay5Object`` both call, rewrites any feature name containing ``_``
    and then any containing ``|``, warning once for each. Without this the same
    gene carries two different names across the two tools -- Seurat's ``Y-RNA``
    against ``Y_RNA`` here -- so a script that selects a feature by name
    silently misses it, and any cross-tool comparison counts it as a mismatch.

    Seurat applies the substitution *after* ``Read10X`` has already made names
    unique, and does not re-uniquify afterwards. That is matched here: when it
    makes two names the same (``A_B`` and ``A-B`` both become ``A-B``), the
    assay's constructor stops on the repeated name, as Seurat's does.
    """
    names = list(names)
    # Seurat's order: underscores, then pipes, each with its own warning.
    for char, label in (("_", "underscores"), ("|", "pipe characters")):
        if any(char in str(n) for n in names):
            warnings.warn(
                f"Feature names cannot have {label} ('{char}'), replacing with dashes ('-')",
                UserWarning,
                stacklevel=3,
            )
            names = [str(n).replace(char, "-") for n in names]
    return names


def ident_name(value) -> str:
    """An identity's name: the text R's ``as.character`` makes of ``value``.

    Identities are text in Seurat, and a number stands for its name wherever one
    is asked for, never for a position: ``1``, ``1.0`` and ``np.int64(1)`` are
    all ``"1"``, and ``True`` is ``"TRUE"``.

    One departure: R names the double 100000 ``"1e+05"`` and the integer
    ``"100000"``. Here both are ``"100000"``.
    """
    if isinstance(value, (bool, np.bool_)):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (float, np.floating)):
        return f"{float(value) + 0.0:.15g}"         # + 0.0 makes -0.0 plain 0.0
    return str(value)


def ident_names(values) -> list[str]:
    """The names of one identity, or of several in a list, array or the like."""
    if pd.api.types.is_list_like(values):
        return [ident_name(v) for v in values]
    return [ident_name(values)]


def ident_labels(idents) -> np.ndarray:
    """Each cell's identity by name, ``None`` for a cell that has none."""
    factor = idents if isinstance(idents, pd.Categorical) else pd.Categorical(idents)
    # Code -1 is a cell with no identity; it indexes the trailing None.
    return np.array([*ident_names(factor.categories), None], dtype=object)[factor.codes]


def named_values(values) -> np.ndarray:
    """A column's values by name, as :func:`ident_name`; missing ones as they were."""
    out = np.array(values, dtype=object)
    present = ~pd.isna(out)
    out[present] = ident_names(out[present])
    return out


def drop_columns(table: pd.DataFrame, names) -> None:
    """Remove the columns ``names`` that ``table`` has, from the table itself.

    ``DataFrame.drop(inplace=True)`` is deprecated from pandas 3.1, and a new table would
    not reach the variables that already hold this one.
    """
    for name in names:
        if name in table.columns:
            del table[name]


def drop_meta_columns(obj, prefix: str) -> None:
    """Remove the cell metadata columns whose names start with ``prefix``.

    For a function that writes one column per class: those an earlier call wrote for
    classes this one does not have would stay beside the new ones and be read with them.
    """
    stale = [c for c in obj.meta_data.columns if str(c).startswith(prefix)]
    drop_columns(obj.meta_data, stale)


def stop_if_reordered(kept: list[tuple[str, pd.Index]] | None, objects: list) -> None:
    """Raise if the cells of ``objects`` are not in the order anchors were found in.

    Anchors name their cells by position, and sorting an object's metadata in place moves
    its cells, so each anchor would be another cell's. ``kept`` is a name for each object
    and its cells at the time; anchors saved by an older version have ``None``.
    """
    for (role, cells), obj in zip(kept or [], objects):
        if not obj.meta_data.index.equals(cells):
            raise ValueError(
                f"The cells of {role} are not those the anchors were found with, or not in that "
                "order, as after sorting its meta_data in place. Find the anchors again.")


def unknown_idents_message(names: list[str], known) -> str | None:
    """Seurat's error for the ``names`` not in ``known``; ``None`` if all are."""
    unknown = [n for n in dict.fromkeys(names) if n not in known]
    if not unknown:
        return None
    return "Cannot find the following identities in the object: " + ", ".join(unknown)


def ident_sort_key(label) -> tuple:
    """Sort key for group labels: numbers first, in numeric order, then names.

    Seurat's identities are a factor whose levels for ``FindClusters`` output are
    0, 1, ... in numeric order. Plain string sorting puts "10" before "2", so a
    dataset with eleven or more clusters would come back in a different cluster
    order from Seurat's, silently and only past ten clusters.

    Numbers and names can sit side by side: renaming some clusters and not others
    leaves both. A key that returned an ``int`` for one label and a ``str`` for
    another could not compare them, so every label here gets a tuple.
    """
    text = str(label)
    if re.fullmatch(r"-?[0-9]+", text):
        return (0, int(text), "")
    return (1, 0, text)


def group_order(present, categories=None) -> list[str]:
    """The groups in ``present``, in the order R's factor would have them.

    ``categories`` are the names a categorical declares, and ``None`` for any other
    column. R follows a factor's levels in the order they are declared, and so does
    this. The one exception is categories in string order with "10" before "2", which is
    what ``pd.Categorical(values)`` leaves. No one asked for that order, so those are
    sorted as any other column is: numbers numerically, then names. String order with
    its numbers in order is followed: "0_T cells", "1", "2" is what renaming "0" leaves.
    """
    present = set(present)
    declared = [] if categories is None else list(categories)
    numbers = [int(name) for name in declared if re.fullmatch(r"-?[0-9]+", name)]
    if not declared or (declared == sorted(declared) and numbers != sorted(numbers)):
        return sorted(present, key=ident_sort_key)
    # A missing value may be in `present`, as "nan" or as NaN, and no category names
    # it: it goes last.
    return ([g for g in declared if g in present]
            + sorted(present - set(declared), key=ident_sort_key))


def row_blocks(n_rows: int, size: int = 200) -> Iterator[slice]:
    """The rows of a features × cells matrix, ``size`` at a time.

    For dense arithmetic whose intermediate results would otherwise each be as large as
    the matrix.
    """
    return (slice(start, min(start + size, n_rows)) for start in range(0, n_rows, size))
