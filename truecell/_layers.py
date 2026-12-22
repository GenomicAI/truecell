"""Whose values a layer's rows and columns are.

A v5 layer may hold only some of the assay's features and cells, or hold them in
another order, and an assay may hold the object's cells in another order. A matrix
taken from a layer is therefore labelled by :func:`layer_names`, or put in the order
the caller numbers cells and features by with :func:`in_order`; never by the assay's
or the object's names as they stand.
"""
from __future__ import annotations

from collections.abc import Sequence


def layer_names(assay_obj, layer: str) -> tuple[list[str], list[str]]:
    """``(features, cells)``: the names of a layer's rows and of its columns."""
    from .assay5 import StdAssay, one_part

    if isinstance(assay_obj, StdAssay):
        if layer == "scale_data" and layer not in assay_obj.layers:
            layer = "scale.data"  # the v3 slot's spelling, accepted on v5 too
        layer = one_part(assay_obj, layer) or layer
        return assay_obj.features(layer), assay_obj.cells(layer)
    return assay_obj.features(layer), assay_obj.cells()


def positions(held: Sequence[str], wanted: Sequence[str], what: str) -> list[int] | None:
    """Where each of ``wanted`` is in ``held``; ``None`` when the two are the same list.

    ``None`` is the usual case, a layer in its assay's order, and tells the caller to
    leave the matrix as it is. A name that ``held`` lacks raises.
    """
    if list(held) == list(wanted):
        return None
    at = {name: i for i, name in enumerate(held)}
    missing = [name for name in wanted if name not in at]
    if missing:
        raise ValueError(
            f"{what} lacks {len(missing)} of the {len(wanted)} asked of it, "
            f"e.g. {', '.join(missing[:3])}."
        )
    return [at[name] for name in wanted]


def by_cell_name(held: Sequence[str], object_cells: Sequence[str], what: str,
                 ) -> tuple[list[int] | None, list[str]]:
    """``(positions, cells)``: the object's cells that ``held`` has, in the object's
    order, and where each of them is in ``held``.

    For a reduction's or a graph's cells, which follow the layer they were made
    from, not the object (#291). ``positions`` is ``None`` when ``held`` is the
    object's cells in the object's order. A cell the object does not have raises.
    """
    held = list(held)
    object_cells = list(object_cells)
    if held == object_cells:
        return None, object_cells
    known = set(object_cells)
    foreign = [c for c in held if c not in known]
    if foreign:
        raise ValueError(
            f"{what} holds {len(foreign)} cells the object does not have, "
            f"e.g. {foreign[:3]}."
        )
    have = set(held)
    cells = [c for c in object_cells if c in have]
    return positions(held, cells, what), cells


def in_order(mat, held: tuple[Sequence[str], Sequence[str]], *,
             features: Sequence[str] | None = None, cells: Sequence[str] | None = None,
             what: str = "The layer"):
    """``mat`` with its rows in the order of ``features`` and its columns of ``cells``.

    ``held`` is what :func:`layer_names` gives for it. Axes left out, or already in
    order, are not touched: with both so, ``mat`` itself comes back, not a copy, and a
    :class:`~truecell.lazy.LazyMatrix` stays on disk.
    """
    rows = None if features is None else positions(held[0], features, f"{what} (features)")
    columns = None if cells is None else positions(held[1], cells, f"{what} (cells)")
    if columns is not None:
        mat = mat[:, columns]
    return mat if rows is None else mat[rows, :]
