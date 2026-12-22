"""Python values as what an ``.h5ad`` can hold, and back.

``uns`` holds arrays, tables, text, numbers and dicts of them, but an ``.h5ad`` puts a
dict's entries in name order, splits a name at ``/``, and has no lists or ``None``.
`to_plain` writes a value so that `from_plain` gives it back as it was, and names what
it had to leave out.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

_TYPE = "type"


class _NotPlain(Exception):
    pass


def to_plain(value: Any, name: str) -> tuple[Any, list[str]]:
    """``(what to store, names of what was left out)``; ``None`` when nothing is left."""
    lost: list[str] = []
    try:
        return _encode(value, name, lost), lost
    except _NotPlain:
        return None, [name]


def from_plain(held: Any) -> Any:
    """The value `to_plain` stored. Raises on anything it did not write."""
    if not isinstance(held, Mapping):
        return held.item() if isinstance(held, np.generic) else held
    kind = held[_TYPE]
    if kind == "none":
        return None
    if kind == "dict":
        return {key: from_plain(value) for key, value in plain_entries(held).items()}
    values = held.get("values", {})
    items = [from_plain(values[str(i)]) for i in range(len(values))]
    return {"list": list, "tuple": tuple}[str(kind)](items)


def plain_entries(held: Any) -> dict:
    """The entries of a dict `to_plain` stored, each still as stored, so that one that
    cannot be read does not take the others with it."""
    if not isinstance(held, Mapping) or held[_TYPE] != "dict":
        raise TypeError("not a dict to_plain wrote")
    values = held.get("values", {})
    keys = [str(k) for k in np.atleast_1d(held["keys"])] if values else []
    return dict(zip(keys, [values[str(i)] for i in range(len(values))], strict=True))


def _encode(value: Any, name: str, lost: list[str]) -> Any:
    if value is None:
        return {_TYPE: "none"}
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (bool, str, float)):
        return value
    if isinstance(value, int) and abs(value) < 2 ** 63:
        return value
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise _NotPlain
        return _items(value.items(), name, lost, "dict")
    if isinstance(value, (list, tuple)):
        kind = "list" if isinstance(value, list) else "tuple"
        return _items(((str(i), v) for i, v in enumerate(value)), name, lost, kind)
    if isinstance(value, np.ndarray) and (value.dtype.kind in "biufU" or _all_text(value)):
        return value
    if sp.issparse(value) and value.dtype.kind in "biuf":
        return value if value.format in ("csr", "csc") else value.tocsr()
    if isinstance(value, pd.DataFrame) and _plain_table(value):
        return value
    raise _NotPlain


def _items(items, name: str, lost: list[str], kind: str) -> dict:
    keys: list[str] = []
    values: dict = {}
    for key, value in items:
        try:
            held = _encode(value, f"{name}/{key}", lost)
        except _NotPlain:
            if kind != "dict":
                raise                    # a list without one entry is another list
            lost.append(f"{name}/{key}")
            continue
        values[str(len(keys))] = held
        keys.append(key)
    out: dict = {_TYPE: kind}
    if keys:
        out["values"] = values
        if kind == "dict":
            out["keys"] = np.array(keys, dtype=object)
    return out


def _all_text(values: np.ndarray) -> bool:
    return values.dtype.kind == "O" and all(isinstance(v, str) for v in values.ravel())


def _plain_table(table: pd.DataFrame) -> bool:
    """Named by text both ways, with columns of numbers, truth values or text."""
    names = list(table.index) + list(table.columns)
    if not all(isinstance(n, str) for n in names) or not table.columns.is_unique:
        return False
    if any("/" in c for c in table.columns):
        return False
    return all(getattr(column.dtype, "kind", "O") in "biuf"
               or pd.api.types.infer_dtype(column, skipna=False) == "string"
               for _, column in table.items())
