"""One key for each assay and reduction, by the rule of SeuratObject's ``[[<-``."""
from __future__ import annotations

import os
import re
import warnings
from collections.abc import Iterable, Mapping
from typing import Any

from .mixins.key_mixin import update_key

_PACKAGE = os.path.join(os.path.dirname(__file__), "")


def key_from_name(name: str) -> str:
    """The key made from ``name``: ``"wnn_umap"`` gives ``wnnumap_`` and ``"10x"`` ``x10x_``.

    A name with no ASCII letter or digit gives ``x_``. What SeuratObject does with one
    depends on the locale and the assay's class: it keeps the letters, writes their
    codes, draws random ones or stops.
    """
    name = str(name)
    if not re.search("[A-Za-z0-9]", name):
        return "x_"
    key = update_key(name)
    return key if key[0].isalpha() else f"x{key}"


def free_key(key: str, name: str, taken: Iterable[str]) -> str:
    """``key``, or the one made from ``name`` in lower case where ``key`` is empty or taken.

    A taken key is replaced with a warning. When the one from the name is taken too
    SeuratObject draws letters; this adds a number.
    """
    taken = set(taken)
    if key and key not in taken:
        return key
    stem = key_from_name(str(name).lower())[:-1]
    new, i = f"{stem}_", 1
    while new in taken:
        i += 1
        new = f"{stem}x{i}_"
    if key:
        warnings.warn(f"Key {key!r} taken, using {new!r} instead", UserWarning,
                      skip_file_prefixes=(_PACKAGE,))
    return new


class AssayDict(dict):
    """An object's assays by name. One stored here gets a key no other has.

    An assay made without a key gets it from the name it is stored under. One whose key
    is taken is copied first, as it may be another object's or stored here already.
    Setting ``assay.key`` on a stored assay is not checked.

    One with a cell the object (``cells``) does not have raises ``ValueError``, as Seurat
    stops: its functions would work on that cell too. It may lack some of them.
    """

    __slots__ = ("cells", "reductions")

    def __init__(self, assays: Mapping[str, Any], reductions: Mapping[str, Any],
                 cells: Iterable[str] | None = None) -> None:
        super().__init__()
        self.reductions = reductions
        self.cells = cells
        self.update(assays)

    def _refuse_new_cells(self, name: str, assay) -> None:
        own = assay.cells()
        if self.cells is None or own == list(self.cells):
            return
        known = set(self.cells)
        new = [str(c) for c in own if c not in known]
        if new:
            remedy = ("Keep the object's cells first, with assay.subset(cells=obj.cell_names())"
                      if len(new) < len(own) else
                      "Create it with the object's cell names (cell_names=), such as "
                      + ", ".join(map(str, list(self.cells)[:3])))
            raise ValueError(
                f"Cannot add new cells: assay {name!r} has {len(new)} cell(s) the object does "
                f"not, e.g. {', '.join(new[:3])}. {remedy}.")

    def __setitem__(self, name: str, assay) -> None:
        self._refuse_new_cells(name, assay)
        taken = {held.key for other, held in self.items() if other != name}
        taken.update(held.key for held in self.reductions.values())
        key = free_key(assay.key, name, taken)
        if key != assay.key:
            if assay.key:
                assay = assay._copy()
            assay.key = key
        super().__setitem__(name, assay)

    def update(self, *args, **kwargs) -> None:
        for name, assay in dict(*args, **kwargs).items():
            self[name] = assay

    def __ior__(self, other):  # type: ignore[misc]
        self.update(other)
        return self

    def setdefault(self, name, default=None):
        if name not in self:
            self[name] = default
        return self[name]

    def __reduce__(self):
        # A plain dict in a pickle or a copy; Truecell.assays makes it one of these again.
        return dict, (dict(self),)
