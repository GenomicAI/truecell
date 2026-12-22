"""Seurat's object helpers: splitting, grouping and ranking.

=================================  ===========================
truecell                           Seurat
=================================  ===========================
:func:`split_object`               ``SplitObject``
:func:`cells_by_identities`        ``CellsByIdentities``
:func:`regroup_idents`             ``RegroupIdents``
:func:`top_features`               ``TopFeatures``
:func:`top_cells`                  ``TopCells``
:func:`top_neighbors`              ``TopNeighbors``
:func:`hvf_info`                   ``HVFInfo``
=================================  ===========================

Each follows Seurat 6.0.1's own code, including the orders it returns things in
(identity levels, first appearance, R's tie-breaking), which is where a helper
like these goes wrong without anyone noticing. `tests/test_object_helpers_vs_seurat.py`
checks all seven against Seurat on planted cases.
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .dimreduc import DimReduc
    from .neighbor import Neighbor
    from .truecell import Truecell


# ---------------------------------------------------------------------------
# Splitting and grouping
# ---------------------------------------------------------------------------

def split_object(obj: Truecell, split_by: str = "ident") -> dict[str, Truecell]:
    """Split an object into one object per group (Seurat's ``SplitObject``).

    Parameters
    ----------
    obj      : the object to split.
    split_by : a metadata column, or ``"ident"`` for the active identities.

    Returns
    -------
    A ``dict`` of group name to the subset holding that group's cells, in the order
    the groups **first appear** among the cells, as Seurat's
    ``unique(as.character(groupings))`` orders them; not in level order or
    alphabetically. Cells whose value is missing belong to no group and are left
    out, as ``FetchData`` drops them. Group names are the values as text, numbers
    written as R's ``as.character`` writes them (``1``, not ``1.0``).
    """
    if split_by == "ident":
        labels = _as_r_text(pd.Series(np.asarray(obj.idents, dtype=object)))
    else:
        labels = _as_r_text(_meta_column(obj, split_by))
    cells = obj.cell_names()
    groups: dict[str, list[str]] = {}
    for cell, label in zip(cells, labels):
        if label is not None:
            groups.setdefault(label, []).append(cell)
    return {name: obj.subset(cells=members) for name, members in groups.items()}


def cells_by_identities(
    obj: Truecell,
    idents: list[str] | None = None,
    cells: list[str] | None = None,
    return_null: bool = False,
) -> dict[str, list[str]] | None:
    """The cells in each identity class (SeuratObject's ``CellsByIdentities``).

    Parameters
    ----------
    obj         : the object.
    idents      : identity classes to report, in the order to report them; default
                  every level, in level order. Names that are not levels are
                  dropped.
    cells       : cells to consider, in the order to list them; default every cell,
                  in object order. Names the object does not have are dropped.
    return_null : return ``None`` rather than raise when none of ``cells`` exist.

    Returns
    -------
    A ``dict`` of identity class to cell names. A class with none of the cells
    keeps its entry, as an empty list. Cells with a missing identity are listed
    under ``"NA"``.
    """
    all_cells = obj.cell_names()
    known = set(all_cells)
    chosen = [c for c in (all_cells if cells is None else cells) if c in known]
    chosen = list(dict.fromkeys(chosen))
    if not chosen:
        if return_null:
            return None
        raise ValueError("Cannot find cells provided")
    levels = [str(x) for x in obj.idents.categories]
    wanted = levels if idents is None else [i for i in dict.fromkeys(idents) if i in levels]
    if not wanted:
        raise ValueError("None of the provided identity class levels were found")
    by_cell = dict(zip(all_cells, np.asarray(obj.idents, dtype=object)))
    result = {i: [c for c in chosen if _is_present(by_cell[c]) and str(by_cell[c]) == i]
              for i in wanted}
    missing = [c for c in chosen if not _is_present(by_cell[c])]
    if missing:
        result["NA"] = missing
    return result


def regroup_idents(obj: Truecell, metadata: str) -> Truecell:
    """Relabel each identity class by its most common value of ``metadata``.

    Seurat's ``RegroupIdents``, which it uses to tidy clusters after label
    transfer. Changes ``obj`` in place and returns it.

    It follows Seurat's loop exactly, including the parts that are easy to get
    wrong:

    * The classes are visited in the level order they had at the start, but each
      step finds its cells under the identities **as they stand by then**. So if
      class ``A``'s most common value is the name of a later class ``B``, ``A``'s
      cells join ``B`` and are counted again when ``B``'s turn comes.
    * The most common value is ``which.max(table(...))``: missing values are not
      counted, and a tie goes to the first value in ``table()``'s order, which is
      the category order for a categorical column and sorted order otherwise
      (code-point order for text, as R's under the C collation; numeric order
      for numbers).
    * Each relabelling puts the new label first among the levels and drops the
      levels no cell carries any more, as ``Idents<-`` does, so the final level
      order follows the loop rather than the alphabet.

    A class whose cells all have a missing value raises ``ValueError``, Seurat's
    error. With a categorical column there is no such error: ``table()`` counts
    every category, so a class with only missing values takes the first category,
    and so does truecell.

    One departure: when a winning value is also the name of a metadata column,
    Seurat's ``Idents<-`` assigns that column's per-cell values instead of the
    label. truecell assigns the label.
    """
    column = _meta_column(obj, metadata)
    categorical = isinstance(column.dtype, pd.CategoricalDtype)
    numeric = not categorical and pd.api.types.is_numeric_dtype(column.dtype)
    values = column.to_numpy(dtype=object)
    current = np.array([str(x) for x in np.asarray(obj.idents, dtype=object)], dtype=object)
    levels = [str(x) for x in obj.idents.categories]

    for ident in list(levels):
        members = current == ident
        if not members.any():
            continue
        present = [v for v in values[members] if _is_present(v)]
        if categorical:
            order = list(column.cat.categories)
        elif numeric:
            order = sorted(set(present), key=float)
        else:
            order = sorted({str(v) for v in present})
            present = [str(v) for v in present]
        if not order:
            raise ValueError(f"Cluster {ident} contains only cells with NA values in the "
                             f"'{metadata}' metadata column.")
        counts = [sum(1 for v in present if v == level) for level in order]
        winner = order[int(np.argmax(counts))]
        label = _r_number(winner) if numeric else str(winner)
        current[members] = label
        remaining = set(current)
        levels = [lv for lv in dict.fromkeys([label, *levels]) if lv in remaining]

    obj.idents = pd.Categorical(current, categories=levels)
    return obj


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

def top_features(
    reduction: DimReduc,
    dim: int = 1,
    nfeatures: int = 20,
    projected: bool = False,
    balanced: bool = False,
) -> list[str] | dict[str, list[str]]:
    """The features with the largest loadings on one dimension (Seurat's ``TopFeatures``).

    Parameters
    ----------
    reduction : a :class:`~truecell.DimReduc`, such as ``obj.reductions["pca"]``.
    dim       : the dimension, 1-based as in Seurat (``dim=1`` is PC_1).
    nfeatures : how many features; capped, with a warning, at the number there are.
    projected : rank the projected loadings instead.
    balanced  : take half from each end of the loading instead of the largest
                absolute values.

    Returns
    -------
    Unbalanced, a list of the ``nfeatures`` features with the largest absolute
    loading, in ascending order of their signed loading. Balanced, a ``dict`` with
    ``"positive"`` (``round(nfeatures / 2)`` features, largest first) and
    ``"negative"`` (as many, most negative first); when the two ends meet in the
    middle, the shared feature is kept only in ``"positive"``. ``round`` sends a
    half to the even neighbour in R and Python alike, so ``nfeatures=5`` gives two
    of each. Asking for one feature is never balanced.
    """
    loadings = np.asarray(reduction.loadings(projected=projected))
    names = reduction.features(projected=projected)
    if loadings.size == 0 or not names:
        raise ValueError(f"The reduction has no {'projected ' if projected else ''}loadings.")
    return _top(_column_of(loadings, dim), names, nfeatures, balanced)


def top_cells(
    reduction: DimReduc,
    dim: int = 1,
    ncells: int = 20,
    balanced: bool = False,
) -> list[str] | dict[str, list[str]]:
    """The cells with the largest scores on one dimension (Seurat's ``TopCells``).

    Ranks the cell embeddings by the rules :func:`top_features` describes.
    ``dim`` is 1-based.
    """
    return _top(_column_of(np.asarray(reduction.embeddings()), dim), reduction.cells(),
                ncells, balanced)


def top_neighbors(neighbor: Neighbor, cell: str, n: int = 5) -> list[str]:
    """The first ``n`` neighbours of one cell (Seurat's ``TopNeighbors``).

    ``neighbor`` is a :class:`~truecell.Neighbor`, such as
    ``obj.neighbors["RNA.nn"]``. The list starts with the cell itself when the
    index does, as Seurat's always does. ``cell`` is a cell name: Seurat also takes
    a row number, but that would be 1-based there and 0-based by every other
    Python convention, so truecell takes only the name.
    """
    if not isinstance(cell, str):
        raise TypeError("cell must be a cell name; look a position up with "
                        "neighbor.cells()[i] first.")
    names = neighbor.cells()
    try:
        row = names.index(cell)
    except ValueError:
        raise KeyError(f"{cell!r} is not one of the neighbour index's cells.") from None
    idx = neighbor.indices()
    if n > idx.shape[1]:
        raise IndexError(f"Asked for {n} neighbours but the index holds {idx.shape[1]} "
                         "per cell.")
    return [names[j] for j in idx[row, :n]]


# ---------------------------------------------------------------------------
# HVFInfo
# ---------------------------------------------------------------------------

#: The columns HVFInfo returns for each method, under Seurat's names.
_HVF_COLUMNS = {
    "vst": ["mean", "variance", "variance.expected", "variance.standardized"],
    "mvp": ["mvp.mean", "mvp.dispersion", "mvp.dispersion.scaled"],
    "disp": ["mvp.mean", "mvp.dispersion", "mvp.dispersion.scaled"],
    "sct": ["gmean", "variance", "residual_variance"],
}
_METHOD_ALIASES = {"mean.var.plot": "mvp", "dispersion": "disp", "sctransform": "sct"}


def hvf_info(
    obj: Any,
    method: str | None = None,
    status: bool = False,
    assay: str | None = None,
) -> pd.DataFrame:
    """The per-feature statistics variable-feature selection computed (``HVFInfo``).

    Parameters
    ----------
    obj    : a :class:`~truecell.Truecell` (its ``assay``, default the active one) or
             an :class:`~truecell.Assay5` or v3 :class:`~truecell.Assay` directly.
    method : ``"vst"``, ``"mvp"`` (or ``"mean.var.plot"``), ``"disp"`` (or
             ``"dispersion"``), or ``"sct"`` (or ``"sctransform"``). Default: the
             method that produced the assay's statistics.
    status : add ``variable`` (whether the feature was selected) and, except for
             SCT, ``rank`` (its place in the selection, ``NaN`` for the rest), as
             Seurat does.

    Returns
    -------
    A ``DataFrame`` indexed by every feature of the assay, in assay order, with
    the columns Seurat's ``HVFInfo`` returns: ``mean``, ``variance``,
    ``variance.expected``, ``variance.standardized`` for vst; ``mvp.mean``,
    ``mvp.dispersion``, ``mvp.dispersion.scaled`` for mvp and disp (Seurat names
    both so); ``gmean``, ``variance``, ``residual_variance`` for an SCT assay.

    Notes
    -----
    Seurat keeps every method's statistics side by side and ``method`` picks one.
    truecell keeps only the most recent selection's, so asking for a method that
    has since been replaced raises ``ValueError`` where Seurat would answer.
    """
    from .assay import Assay
    from .assay5 import Assay5

    target = obj.get_assay(assay) if hasattr(obj, "get_assay") else obj
    if not isinstance(target, (Assay, Assay5)):
        raise TypeError(f"hvf_info reads an assay's statistics, not a {type(target).__name__}'s.")
    stored = _stored_hvf_method(obj, target, assay)
    if stored is None:
        raise ValueError("Please run either 'find_variable_features' or 'sctransform' first.")
    wanted = stored if method is None else _METHOD_ALIASES.get(method.lower(), method.lower())
    if wanted not in _HVF_COLUMNS:
        raise ValueError(f"Unknown method: {method!r}")
    # mvp and disp write the same columns; only the command log tells them apart.
    # Without a log either name reads them.
    unknowable = _logged_method(obj, assay) is None and {wanted, stored} <= {"mvp", "disp"}
    if wanted != stored and not unknowable:
        raise ValueError(
            f"The assay holds the statistics of method {stored!r}, not {wanted!r}: truecell "
            "keeps only the most recent selection's. Run find_variable_features with "
            f"selection_method={wanted!r} again to get them.")

    columns = _HVF_COLUMNS[wanted]
    table = _feature_table(target).reindex(columns=columns).copy()
    if status:
        selected = target.variable_features
        table["variable"] = table.index.isin(selected)
        if wanted != "sct":
            rank = pd.Series(np.nan, index=table.index)
            rank[selected] = np.arange(1, len(selected) + 1, dtype=float)
            table["rank"] = rank
    return table


def _feature_table(assay) -> pd.DataFrame:
    """One row per feature: ``meta_data``, or ``meta_features`` on a v3 assay."""
    return assay.meta_data if hasattr(assay, "meta_data") else assay.meta_features


def _stored_hvf_method(obj, target, assay: str | None) -> str | None:
    """Which method's statistics the assay holds."""
    meta = _feature_table(target).columns
    if "residual_variance" in meta and "gmean" in meta:
        return "sct"
    logged = _logged_method(obj, assay)
    if "variance.standardized" in meta:
        return "vst"
    if "mvp.dispersion" in meta:
        return logged if logged in ("mvp", "disp") else "mvp"
    return None


def _logged_method(obj, assay: str | None) -> str | None:
    """The selection method of the last FindVariableFeatures logged for the assay."""
    commands = getattr(obj, "commands", None)
    if not isinstance(commands, list):
        return None
    name = assay or getattr(obj, "active_assay", None)
    for cmd in reversed(commands):
        if getattr(cmd, "name", None) == "FindVariableFeatures" and (
                name is None or getattr(cmd, "assay_used", None) == name):
            raw = str(cmd.params.get("selection_method", "vst")).lower()
            return _METHOD_ALIASES.get(raw, raw)
    return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _top(values: np.ndarray, names: list[str], num: int, balanced: bool):
    """Seurat's internal ``Top``, on names, returning its list or its pair."""
    positive, negative = _top_indices(values, num, balanced)
    if negative is None:
        return [names[i] for i in positive]
    return {"positive": [names[i] for i in positive],
            "negative": [names[i] for i in negative]}


def _top_indices(values: np.ndarray, num: int, balanced: bool):
    """Positions Seurat's ``Top`` picks: ``(top, None)``, or ``(positive, negative)``.

    Unbalanced: ``rev(order(abs(x)))`` puts the largest magnitudes first and,
    among equal ones, the later item first; the ``num`` taken are then put in
    ascending order of their signed value, ties in the order taken. Balanced:
    ``round(num / 2)`` from each end of ``order(x, decreasing = TRUE)``, the
    negative end most negative first, and the item both ends reach dropped from
    the negative end. One item is never balanced: R checks ``num == 1`` after
    capping ``num`` at the number of items.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    if num > n:
        warnings.warn(f"Requested number is larger than the number of available items "
                      f"({n}). Setting to {n}.", stacklevel=3)
        num = n
    if num == 1:
        balanced = False
    if balanced:
        half = round(num / 2)
        order = np.argsort(-values, kind="stable")
        positive = order[:half]
        negative = order[::-1][:half]
        if half and positive[-1] == negative[-1]:
            negative = negative[:-1]
        return positive, negative
    order = np.argsort(np.abs(values), kind="stable")[::-1]
    top = order[:num]
    return top[np.argsort(values[top], kind="stable")], None


def _column_of(matrix: np.ndarray, dim: int) -> np.ndarray:
    if not 1 <= dim <= matrix.shape[1]:
        raise IndexError(f"dim={dim} is outside 1..{matrix.shape[1]}; dims are 1-based.")
    return matrix[:, dim - 1]


def _meta_column(obj, name: str) -> pd.Series:
    if name not in obj.meta_data.columns:
        raise KeyError(f"{name!r} is not a metadata column.")
    return obj.meta_data[name]


def _is_present(value) -> bool:
    return not (value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA)


def _r_number(value) -> str:
    """A number as R's ``as.character`` writes it: 15 significant digits, no ``.0``."""
    return f"{float(value):.15g}"


def _as_r_text(column: pd.Series) -> list[str | None]:
    """Values as R's ``as.character`` gives them, ``None`` for a missing one."""
    numeric = (pd.api.types.is_numeric_dtype(column.dtype)
               and not pd.api.types.is_bool_dtype(column.dtype))
    out: list[str | None] = []
    for v in column.to_numpy(dtype=object):
        if not _is_present(v):
            out.append(None)
        elif isinstance(v, (bool, np.bool_)):
            out.append("TRUE" if v else "FALSE")
        else:
            out.append(_r_number(v) if numeric else str(v))
    return out
