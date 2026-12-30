from __future__ import annotations

import os
import re
import warnings
from collections.abc import Iterable, Mapping
from typing import Any, Optional, Union, cast

import numpy as np
import pandas as pd
import scipy.sparse as sp
from packaging.version import Version

from ._condition import cells_where
from ._keys import AssayDict
from ._r_random import RRandom
from ._utils import (
    by_old_name,
    detached,
    frame_names,
    given_names,
    group_order,
    ident_labels,
    ident_name,
    ident_names,
    name_list,
    named_values,
    names_chosen,
    names_from_mapping,
    unknown_idents_message,
)
from .assay import Assay, create_assay_object
from .assay5 import Assay5, _is_sct_assay, create_assay5_object, stop_if_empty
from .command import TruecellCommand
from .dimreduc import DimReduc
from .graph import Graph
from .neighbor import Neighbor
from .spatial.fov import FOV

_VERSION = Version("5.4.0")

AnyAssay = Union[Assay, Assay5]


def _as_idents(value: Any) -> pd.Categorical:
    """Identities as Seurat keeps them, a factor whose levels are text.

    A column of cluster numbers gives the levels ``"0"``, ``"1"``, ... in the
    order the numbers had.
    """
    idents = value if isinstance(value, pd.Categorical) else pd.Categorical(value)
    if all(isinstance(level, str) for level in idents.categories):
        return idents
    levels = list(dict.fromkeys(ident_names(idents.categories)))
    return pd.Categorical(ident_labels(idents), categories=levels, ordered=idents.ordered)


def _new_ident(value: Any) -> str | None:
    """The name of an identity to give a cell; a missing value stays missing."""
    return None if pd.api.types.is_scalar(value) and pd.isna(value) else ident_name(value)


def _features_in(assay, layer: str) -> set[str]:
    """The features ``layer`` holds; a split layer holds what any of its parts does."""
    from .assay import Assay
    from .assay5 import split_parts

    if isinstance(assay, Assay) and not assay.has_layer(layer):
        return set()
    return {f for part in split_parts(assay, layer) or [layer] for f in assay.features(part)}


def _first_ten(names: list[str]) -> str:
    names = list(dict.fromkeys(names))
    return ", ".join(names[:10]) + (f" (10 of {len(names)} shown)" if len(names) > 10 else "")


def _warn_user(message: str) -> None:
    """A warning that points at the user's line, not at one inside truecell."""
    warnings.warn(message, skip_file_prefixes=(os.path.join(os.path.dirname(__file__), ""),))


def _warn_name_clash(obj, names: list[str], assay_name: str) -> None:
    """Seurat's warning for a name that is a metadata column and a feature of the assay.

    The column is read, as in Seurat. Without the warning a column named like a gene
    hides it.
    """
    in_metadata = [n for n in dict.fromkeys(names) if n in obj.meta_data.columns]
    if not in_metadata:
        return
    assay = obj.assays[assay_name]
    features = set(assay.features())
    both = [n for n in in_metadata if n in features]
    if both:
        _warn_user("The following variables were found in both object meta data and the "
                   f"selected assay: {', '.join(both)}\nReturning meta data; if you want the "
                   f"feature, please use the assay's key (eg. {assay.key}{both[0]})")


class Truecell:
    """Top-level Truecell single-cell data object.

    Mirrors R's Seurat class from seurat.R.

    Slots
    -----
    - ``assays`` (dict[str, AnyAssay])
    - ``meta_data`` (pd.DataFrame) — cells × metadata columns; its index is the
      object's cells, in the object's order
    - ``active_assay`` (str)
    - ``active_ident`` (pd.Categorical)
    - ``graphs`` (dict[str, Graph])
    - ``neighbors`` (dict[str, Neighbor])
    - ``reductions`` (dict[str, DimReduc])
    - ``images`` (dict[str, FOV])
    - ``project_name`` (str)
    - ``misc`` (dict)
    - ``version`` (packaging.version.Version)
    - ``commands`` (list[TruecellCommand])
    - ``tools`` (dict)
    """

    __slots__ = (
        "_assays",
        "_meta_data",
        "active_assay",
        "_ident_values",
        "_ident_cells",
        "graphs",
        "neighbors",
        "reductions",
        "images",
        "project_name",
        "misc",
        "version",
        "commands",
        "tools",
    )

    def __init__(
        self,
        assays: dict[str, AnyAssay],
        meta_data: pd.DataFrame,
        active_assay: str,
        active_ident: Optional[pd.Categorical] = None,
        graphs: Optional[dict[str, Graph]] = None,
        neighbors: Optional[dict[str, Neighbor]] = None,
        reductions: Optional[dict[str, DimReduc]] = None,
        images: Optional[dict[str, FOV]] = None,
        project_name: str = "SeuratProject",
        misc: Optional[dict] = None,
        version: Optional[Version] = None,
        commands: Optional[list[TruecellCommand]] = None,
        tools: Optional[dict] = None,
    ) -> None:
        self.meta_data = meta_data
        self._assays = AssayDict(assays, reductions or {}, meta_data.index)
        self.active_assay = active_assay
        self.idents = active_ident if active_ident is not None else meta_data.index.tolist()
        self.graphs = graphs or {}
        self.neighbors = neighbors or {}
        self.reductions = reductions or {}
        self.images = images or {}
        self.project_name = project_name
        self.misc = misc or {}
        self.version = version or _VERSION
        self.commands = commands or []
        self.tools = tools or {}

    @property
    def assays(self) -> dict[str, AnyAssay]:
        """The assays by name. Each has its own key: see :class:`~truecell._keys.AssayDict`."""
        assays = self._assays
        if not isinstance(assays, AssayDict):      # from a copy
            self._assays = assays = AssayDict(assays, self.reductions)
        # The dict in use now, so that a key a reduction has is not given again.
        assays.reductions = self.reductions
        assays.cells = self._meta_data.index
        return assays

    @assays.setter
    def assays(self, assays: Mapping[str, AnyAssay]) -> None:
        meta = getattr(self, "_meta_data", None)     # an old pickle sets the assays first
        self._assays = AssayDict(assays, getattr(self, "reductions", {}),
                                 None if meta is None else meta.index)

    @property
    def meta_data(self) -> pd.DataFrame:
        """The metadata, one row per cell, indexed by cell name.

        A frame assigned here must have a row for each of the object's cells and no other.
        Its rows are matched by name and put in the object's order, as Seurat's ``[[<-``
        does. :meth:`subset` takes cells away and :meth:`rename_cells` renames them.

        Sorting this frame in place changes the order of the object's cells. The identities
        follow, but the matrices of the assays do not. A frame in the order of the first
        assay that holds every cell puts it right:
        ``obj.meta_data = obj.meta_data.loc[obj.assays["RNA"].cells()]``.
        """
        return self._meta_data

    @meta_data.setter
    def meta_data(self, value: pd.DataFrame) -> None:
        held = getattr(self, "_meta_data", None)     # None while the object is being made
        if held is not None:
            if not isinstance(value, pd.DataFrame):
                raise TypeError(f"meta_data must be a DataFrame, not {type(value).__name__}.")
            _check_same_cells(held.index, value.index)
            # After a sort in place, a frame in the matrices' order puts the object's right.
            if not value.index.equals(held.index) and not value.index.equals(
                    self._matrix_order()[1]):
                value = value.loc[held.index].rename_axis(value.index.name)
        self._meta_data = value

    def _matrix_order(self) -> tuple[str | None, pd.Index]:
        """The first assay that holds every cell, and its cells in the order it has them."""
        cells = self._meta_data.index
        for name, assay in self._assays.items():
            own = pd.Index(assay.cells())
            if len(own) == len(cells) and own.isin(cells).all():
                return name, own
        return None, pd.Index([])

    @property
    def _active_ident(self) -> pd.Categorical:
        """The identities in the order ``meta_data`` has its cells now.

        They are kept with the cells they were given for, so that sorting the metadata in
        place does not hand them to other cells.
        """
        index = self._meta_data.index
        if not index.is_(self._ident_cells):
            if not index.equals(self._ident_cells):
                _check_same_cells(self._ident_cells, index)
                assay, order = self._matrix_order()
                if not index.equals(order):
                    undo = ("" if assay is None else " To put them back: obj.meta_data = "
                            f"obj.meta_data.loc[obj.assays[{assay!r}].cells()].")
                    _warn_user("meta_data was sorted in place, so the object's cells are in "
                               f"another order than its assays' matrices.{undo} To look at a "
                               "sorted table, sort a copy: obj.meta_data.sort_values(...).")
                self._ident_values = self._ident_values[self._ident_cells.get_indexer(index)]
            self._ident_cells = index
        return self._ident_values

    @_active_ident.setter
    def _active_ident(self, value: pd.Categorical) -> None:
        self._ident_values, self._ident_cells = value, self._meta_data.index

    _ident_values: pd.Categorical
    _ident_cells: pd.Index

    # ------------------------------------------------------------------
    # Cell / feature names
    # ------------------------------------------------------------------

    def cell_names(self) -> list[str]:
        return list(self.meta_data.index)

    def feature_names(self, assay: Optional[str] = None) -> list[str]:
        a = self.assays.get(assay or self.active_assay)
        if a is None:
            return []
        return a.features()

    # ------------------------------------------------------------------
    # Spatial images
    # ------------------------------------------------------------------

    def image_names(self) -> list[str]:
        """Names of the spatial images/FOVs (mirrors ``Images()``)."""
        return list(self.images)

    def get_tissue_coordinates(self, image: Optional[str] = None) -> pd.DataFrame:
        """Centroid coordinates across images (mirrors ``GetTissueCoordinates``).

        Returns a DataFrame with columns ``x, y, cell, image``.
        """
        from .spatial.analysis import get_tissue_coordinates as _gtc
        return _gtc(self, image)

    # ------------------------------------------------------------------
    # Idents
    # ------------------------------------------------------------------

    @property
    def idents(self) -> pd.Categorical:
        """The active identities, one per cell, as Seurat's ``Idents``.

        They are text, as in Seurat: numbers assigned here are kept as their
        names, so ``1`` and ``1.0`` are identity ``"1"``. Functions that take an
        identity accept the number too.

        A list, array or categorical assigned here has one entry per cell, in the
        object's order; another length raises ``ValueError``, where Seurat recycles.
        A pandas Series indexed by cell name, such as a metadata column, is matched by
        name, as Seurat matches a named vector. One that names only some cells changes
        those, and one with a name the object lacks raises ``ValueError``.

        The name of a metadata column takes the identities from it: ``obj.idents =
        "cell_type"``. Another text raises ``KeyError``, where Seurat gives it to every cell
        as its identity, so that a misspelt column merges them all; for that, use
        ``obj.set_ident(obj.cell_names(), "one")``.

        The categorical returned has no cell names. It is in the order of ``cell_names()``,
        which is not an assay's when the metadata was sorted in place or the assay lacks cells.
        Beside an assay's matrix, use ``pd.Series(obj.idents, index=obj.cell_names())``.
        """
        return self._active_ident

    @idents.setter
    def idents(self, value) -> None:
        cells = self.cell_names()
        if isinstance(value, str):
            if value not in self.meta_data.columns:
                raise KeyError(f"{value!r} is not a metadata column. To give every cell this "
                               f"identity, use obj.set_ident(obj.cell_names(), {value!r}).")
            value = self.meta_data[value]
        if isinstance(value, (pd.Categorical, list, np.ndarray, pd.Series)):
            if isinstance(value, pd.Series):
                names = given_names(value.index, cells, "cell")
                if names is not None and len(names) < len(cells):
                    levels = value.cat.categories if isinstance(
                        value.dtype, pd.CategoricalDtype) else ()
                    self._assign_idents(dict(zip(names, map(_new_ident, value))),
                                        ident_names(levels))
                    return
                if names is not None:
                    value = value.set_axis(names).loc[cells]
            if len(value) != len(cells):
                raise ValueError(f"Idents length must match number of cells: {len(value)} given "
                                 f"for {len(cells)} cells.")
            self._active_ident = _as_idents(value)
        elif isinstance(value, dict):
            known = set(cells)
            unknown = [c for c in value if c not in known]
            if unknown:
                warnings.warn(f"{len(unknown)} of the {len(value)} cells given are not in the "
                              f"object, and are left out: {', '.join(map(str, unknown[:5]))}"
                              f"{', ...' if len(unknown) > 5 else '.'}", UserWarning, stacklevel=2)
            self._assign_idents({c: _new_ident(new) for c, new in value.items() if c in known})
        else:
            raise TypeError(f"Cannot assign idents from {type(value).__name__}.")

    def set_ident(self, cells: str | list[str], ident: str | float) -> None:
        """Give ``cells`` the identity ``ident`` (a name, or a number for its name).

        As in Seurat, ``ident`` becomes the first level, the others keep their
        order, and a level no cell has any more is dropped.
        """
        name = _new_ident(ident)
        self._assign_idents(dict.fromkeys(name_list(cells), name))

    def _ident_order(self) -> list[str]:
        """The identity levels in the order plots and tables take them.

        That is the levels' own, but for levels only sorted as text: "10" before "2" is
        not an order to keep beside a new name.
        """
        levels = ident_names(self._active_ident.categories)
        return group_order(levels, levels)

    def _assign_idents(self, names: Mapping[str, str | None], levels: Iterable[str] = ()) -> None:
        """Seurat's ``Idents(x, cells = ) <-``: new names go first among the levels, in the
        order of ``levels`` where a factor gives one."""
        position = {c: i for i, c in enumerate(self.cell_names())}
        unknown = [c for c in names if c not in position]
        if unknown:
            raise ValueError(f"{len(unknown)} cell(s) not in the object: {unknown[:5]}")
        current = ident_labels(self._active_ident)
        for cell, name in names.items():
            current[position[cell]] = name
        carried = set(current)
        order = dict.fromkeys([*levels, *names.values(), *self._ident_order()])
        self._active_ident = pd.Categorical(
            current, categories=[lv for lv in order if lv is not None and lv in carried])

    def stash_ident(self, save_name: str) -> "Truecell":
        """Keep the identities in the metadata column ``save_name``.

        The column is a categorical with the identities' levels in their order, as the
        factor ``object[[save_name]] <- Idents(object)`` writes in R. For text, to add a
        suffix or write a name that is not a level, use ``.astype(str)``.
        """
        self.meta_data[save_name] = pd.Categorical(self._active_ident)
        return self

    def rename_idents(self, mapping: Mapping[Any, Any]) -> "Truecell":
        """Rename identities, ``{old: new}``, as Seurat's ``RenameIdents``.

        Either side may be a number, which stands for its name: ``{0: "T cell"}``
        renames identity ``"0"``. An identity the object does not have is skipped
        with a warning; when it has none of them, ``KeyError`` is raised. Seurat
        does the same.

        The order follows Seurat too, and plots and tables follow it: the new names
        first, in the order given, then the identities not renamed, in the order they
        had. A new name that is given twice, or that another identity already has,
        joins the two at its first place. ``"NA"`` names the cells without an identity,
        and renames them if another identity is renamed with it; otherwise they stay
        without one.

        One departure: when a new name is also the name of a metadata column, Seurat
        gives the cells that column's values. truecell gives them the name.
        """
        if any(pd.api.types.is_list_like(new) for _, new in mapping.items()):
            raise ValueError("Can only rename identity classes to one value")
        renamed: dict[str, str | None] = {}
        for old, new in mapping.items():
            renamed.setdefault(ident_name(old), _new_ident(new))
        labels = ident_labels(self._active_ident)
        levels = self._ident_order()
        # CellsByIdentities lists the cells without an identity under "NA".
        carried = {"NA" if x is None else x for x in labels}
        unknown = [old for old in renamed if old not in levels]
        if renamed and len(unknown) == len(renamed):
            raise KeyError("Cannot find any of the provided identities: " + ", ".join(unknown))
        # RenameIdents finds every identity's cells first and then goes through the pairs
        # from the last to the first, each new name put before the levels there are.
        used = {old: new for old, new in renamed.items() if old in carried}
        for old in renamed:
            if old not in used:
                what = "No cell has" if old in levels else "Cannot find"
                warnings.warn(f"{what} identity {old}", UserWarning, stacklevel=2)
        if used:
            new_labels = [used.get("NA") if x is None else used.get(x, x) for x in labels]
            order = dict.fromkeys([*used.values(), *levels])
            left = set(new_labels) - {None}
            self._active_ident = pd.Categorical(
                new_labels, categories=[x for x in order if x in left])
        return self

    def reorder_ident(
        self,
        var: str,
        reverse: bool = False,
        afxn=np.mean,
    ) -> "Truecell":
        """Reorder the identity levels by a per-ident summary of ``var``.

        Mirrors R's ``ReorderIdent(object, var, reverse = FALSE, afxn = mean)``:
        fetch ``var`` for every cell (a gene or a metadata column — anything
        ``fetch_data`` accepts), summarise it within each identity with
        ``afxn``, and sort the levels by that summary, ascending. Identities with the
        same summary keep their order.

        Divergence, deliberate: **R's ``reverse`` does nothing.** It applies
        ``max(x) + 1 - x`` to the *values* of an already-sorted named vector and
        then reads ``names()`` off the result — which leaves the element order
        untouched, so the levels come back identical. Verified on Seurat 5.5.1:
        the same ``D,B,A,C`` with and without it. Here ``reverse=True``
        genuinely reverses, because the alternative is shipping another argument
        that silently does nothing.

        R's ``reorder.numeric`` is not ported. It renames every identity to a
        rank, and on 5.5.1 it warns ``Cannot find cells provided`` and leaves the
        levels unchanged, so there is no working behaviour to match.
        """
        values = self.fetch_data([var]).iloc[:, 0]
        labels = ident_labels(self._active_ident)
        idents = pd.Series(labels, index=self.cell_names(), dtype=object)
        summary = values.groupby(idents.reindex(values.index)).agg(afxn)
        # Tied identities keep their order, as R's sort() leaves them.
        summary = summary.reindex([lv for lv in self._ident_order() if lv in summary.index])
        levels = list(summary.sort_values(kind="stable").index)
        if reverse:
            levels = levels[::-1]
        # Levels the summary never saw (an identity with no cells in `values`)
        # would be dropped by `categories=`, turning their cells into NaN.
        levels += [lv for lv in pd.unique(idents.dropna()) if lv not in levels]
        self._active_ident = pd.Categorical(labels, categories=levels, ordered=True)
        return self

    # ------------------------------------------------------------------
    # Active assay
    # ------------------------------------------------------------------

    @property
    def default_assay(self) -> str:
        return self.active_assay

    @default_assay.setter
    def default_assay(self, value: str) -> None:
        if value not in self.assays:
            raise KeyError(f"Assay '{value}' not found.")
        self.active_assay = value

    def assay_names(self) -> list[str]:
        return list(self.assays)

    def get_assay(self, assay: Optional[str] = None) -> AnyAssay:
        return self.assays[assay or self.active_assay]

    # ------------------------------------------------------------------
    # Reductions
    # ------------------------------------------------------------------

    def reduction_names(self) -> list[str]:
        return list(self.reductions)

    def embeddings(
        self,
        reduction: str,
        dims: Optional[list[int]] = None,
    ) -> np.ndarray:
        dr = self.reductions.get(reduction)
        if dr is None:
            raise KeyError(f"Reduction '{reduction}' not found.")
        emb = dr.cell_embeddings
        if dims is not None:
            emb = emb[:, dims]
        return emb

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def add_meta_data(
        self,
        metadata: Union[pd.DataFrame, pd.Series, dict],
        col_name: Optional[str] = None,
    ) -> "Truecell":
        """Add per-cell metadata, as Seurat's ``AddMetaData``.

        A Series, dict or DataFrame is matched to the cells by name. A cell it
        does not name keeps its value in a column the object already has, and gets
        a missing value in a new one, as in Seurat. (Seurat blanks those cells when
        the new values are a factor; here they are kept too.) One that names no
        cell at all raises, as Seurat stops ("No cell overlap between new meta
        data and Seurat object"): it added a column of missing values. A list
        or array is added by position, one entry per cell.
        """
        if isinstance(metadata, (pd.Series, pd.DataFrame, dict)):
            names = list(metadata.keys() if isinstance(metadata, dict) else metadata.index)
            if set(self.meta_data.index).isdisjoint(names):
                raise ValueError(
                    "No cell overlap between new meta data and the object: none of "
                    f"its {len(names)} names is a cell name (e.g. "
                    f"{list(names)[:3]}). Pass a list or array to add values by "
                    f"position."
                )
        if isinstance(metadata, pd.Series):
            if col_name is None:
                col_name = metadata.name or "metadata"
            _set_named_cells(self.meta_data, col_name, metadata)
        elif isinstance(metadata, dict):
            if col_name is None:
                col_name = "metadata"
            _set_named_cells(self.meta_data, col_name, pd.Series(metadata))
        elif isinstance(metadata, pd.DataFrame):
            for col in metadata.columns:
                _set_named_cells(self.meta_data, col, metadata[col])
        elif isinstance(metadata, (np.ndarray, list, tuple, pd.Index)):
            # R's `AddMetaData` documents "a vector, list, or data.frame", and a
            # bare vector with `col.name` is how the vignettes use it. Positional
            # by construction — there are no names to align on — so it has to be
            # one entry per cell, in the object's cell order.
            values = np.asarray(metadata).ravel()
            if values.dtype.kind == "U":
                # NumPy writes a missing value among text as "nan".
                values = named_values(metadata).ravel()
            if len(values) != len(self.meta_data.index):
                raise ValueError(
                    f"Metadata vector has {len(values)} entries but the object "
                    f"has {len(self.meta_data.index)} cells."
                )
            if col_name is None:
                raise ValueError(
                    "col_name is required when adding metadata from a vector."
                )
            self.meta_data[col_name] = pd.Series(values, index=self.meta_data.index)
        else:
            raise TypeError(f"Cannot add metadata from {type(metadata).__name__}.")
        return self

    # ------------------------------------------------------------------
    # FetchData — mirrors R FetchData()
    # ------------------------------------------------------------------

    def fetch_data(
        self,
        vars: str | list[str],
        cells: str | list[str] | None = None,
        layer: Optional[str] = None,
    ) -> pd.DataFrame:
        """Metadata columns, genes, reduction columns and ``"ident"`` (the active
        identities), by name, as one frame (Seurat's ``FetchData``).

        A gene is read from the active assay; ``"adt_CD3"``, with an assay's key in
        front, from that one. A name only one other assay has comes from it, under
        its keyed name and with a warning. A name found nowhere, or a gene ``layer``
        does not hold (``scale.data`` has only the scaled genes), is left out with a
        warning. A name that is a metadata column and a gene of the active assay gives
        the column, with a warning; the assay's key in front gives the gene. All of
        this is as in Seurat.
        ``KeyError`` is raised when nothing asked for is found, or when genes were
        asked for and the layer holds none of them. ``cells=[]`` raises ``ValueError``.
        """
        vars = name_list(vars)
        cells = self.cell_names() if cells is None else name_list(cells)
        if not cells:
            raise ValueError("cells is empty; leave it out for every cell.")
        assay = self.get_assay()
        all_features = set(assay.features())
        if any(v not in self.meta_data.columns for v in vars):
            # An assay or a reduction lacking a cell gives it NaN; a cell the
            # object lacks is a mistake, as it is for a metadata column.
            known = set(self.meta_data.index)
            unknown = [c for c in cells if c not in known]
            if unknown:
                raise KeyError(f"{len(unknown)} cell(s) not in the object: {unknown[:5]}")
        _warn_name_clash(self, vars, self.active_assay)
        result = {}
        missing = []
        genes = [v for v in vars if v in all_features and v not in self.meta_data.columns]
        read = self._fetch_layer(assay, layer) if genes else ""
        in_layer = _features_in(assay, read) if genes else set()
        if genes and not in_layer:
            raise KeyError(f"Layer {read!r} is empty in this assay ({self.active_assay!r}).")
        if genes and in_layer.isdisjoint(genes):
            # Seurat stops here whatever else was found.
            raise KeyError(f"None of the requested variables were found in layer {read!r} of "
                           f"assay {self.active_assay!r}: {_first_ten(genes)}")
        held: dict[tuple[str, str], set[str]] = {}

        def read_from(name: str, feature: str) -> np.ndarray | None:
            """``feature`` from assay ``name``, or None if the layer read lacks it."""
            other = self.assays[name]
            if feature not in own_features.setdefault(name, set(other.features())):
                return None
            source = self._fetch_layer(other, layer)
            if (name, source) not in held:
                try:
                    held[name, source] = _features_in(other, source)
                except KeyError:                # this assay has no such layer
                    held[name, source] = set()
            if feature not in held[name, source]:
                return None
            return self._fetch_feature(other, feature, cells, source, name)

        own_features: dict[str, set[str]] = {self.active_assay: all_features}
        for v in vars:
            if v in self.meta_data.columns:
                result[v] = self.meta_data.loc[cells, v]
            elif v in in_layer:
                result[v] = self._fetch_feature(assay, v, cells, read, self.active_assay)
            elif v == "ident":
                row = {c: i for i, c in enumerate(self.cell_names())}
                result[v] = self._active_ident[[row[c] for c in cells]]
            elif v in self.reductions:
                # Columns are named by the reduction's Key, as R's `Embeddings`
                # names them — `PC_1`, not `pca_1`. That is what `Key()` is for,
                # and it is how the same columns are addressed one branch down.
                dr = self.reductions[v]
                emb = _embedding_rows(dr, cells)
                key = getattr(dr, "key", None) or f"{v}_"
                for d in range(emb.shape[1]):
                    result[f"{key}{d + 1}"] = emb[:, d]
            elif (found := self._reduction_column(v)) is not None:
                dr, dim = found
                result[v] = _embedding_rows(dr, cells)[:, dim]
            else:
                # With an assay's key in front, from that assay.
                keyed = [(n, v[len(a.key):]) for n, a in self.assays.items()
                         if a.key and v.startswith(a.key)]
                values = next((x for n, g in keyed if (x := read_from(n, g)) is not None), None)
                if values is not None:
                    result[v] = values
                    continue
                # Else from the one other assay that has it, under its keyed name.
                found_in = {n: x for n in self.assays if n != self.active_assay
                            and (x := read_from(n, v)) is not None}
                if len(found_in) == 1:
                    (name, values), = found_in.items()
                    result[f"{self.assays[name].key}{v}"] = values
                    _warn_user(f"Could not find {v!r} in the default search locations, found in "
                               f"{name!r} assay instead")
                    continue
                if found_in:
                    _warn_user(f"{v!r} is in more than one assay ({', '.join(found_in)}) and not "
                               "in the active one, so it is left out; put an assay's key in "
                               f"front, as in \"{self.assays[next(iter(found_in))].key}{v}\"")
                missing.append(v)

        if missing:
            where = (f"the metadata, layer {read!r} of assay {self.active_assay!r} "
                     f"or the reductions" if genes else
                     f"the metadata, assay {self.active_assay!r} or the reductions")
            shown = _first_ten(missing)
            if not result:
                raise KeyError(f"None of the requested variables were found in {where}: {shown}")
            _warn_user(f"The following requested variables were not found in {where}: {shown}")
        return pd.DataFrame(result, index=cells)

    def _fetch_feature(self, assay, feature: str, cells: list[str],
                       layer: str, name: str) -> np.ndarray:
        """``feature``'s values in ``cells``, found in the layer by cell name.

        After ``merge`` an assay may hold only some of the object's cells, and a
        v5 layer may hold its own (#304). A cell the layer lacks gets NaN, as
        Seurat's ``FetchData`` gives it ``NA``.
        """
        from .assay5 import Assay5, read_joined, split_parts

        joined = None
        if split_parts(assay, layer):
            joined, held_features, own = read_joined(assay, layer, "fetch_data", features=[feature])
            if not held_features:
                raise KeyError(f"Feature {feature!r} is not in layer {layer!r}.")
        else:
            own = assay.cells(layer) if isinstance(assay, Assay5) else assay.cells()
        held = set(own)
        have = [c for c in cells if c in held]
        if not have:
            if own:
                from .markers import _cells_held

                _cells_held(self, name)  # stops for an assay named unlike the object
            # Seurat 6.0.1's FetchData stops here too, rather than give all NA.
            raise ValueError(
                f"None of the cells requested found in this assay: assay "
                f"{name!r} holds {len(own)} of the object's "
                f"{len(self.meta_data)} cells, none of the {len(cells)} asked for."
            )
        if joined is not None:
            column = {c: i for i, c in enumerate(own)}
            mat = joined[:, [column[c] for c in have]]
        else:
            mat = assay.layer_data(layer=layer, features=[feature], cells=have)
        # `np.asarray` on a sparse matrix yields a 0-d *object* array
        # wrapping it rather than its contents, so the values have to be
        # taken out explicitly. Getting this wrong is silent: the frame
        # still has the right column name and row count, and every row
        # holds a copy of the whole matrix.
        if sp.issparse(mat):
            mat = mat.toarray()
        values = np.asarray(mat).ravel()
        if len(have) == len(cells):
            return values
        dtype = values.dtype if np.issubdtype(values.dtype, np.floating) else np.float64
        out = np.full(len(cells), np.nan, dtype=dtype)
        found = {c: i for i, c in enumerate(have)}
        rows = [i for i, c in enumerate(cells) if c in found]
        out[rows] = values[[found[cells[i]] for i in rows]]
        return out

    @staticmethod
    def _fetch_layer(assay, layer: str | None = None) -> str:
        """Which layer ``fetch_data`` should read: ``layer``, or without one the following.

        ``data`` — normalized expression — which is what R's ``FetchData``
        defaults to and what every vignette's output shows. Leaving this to the
        layered assay's own default instead picked whichever layer happened to
        be first, i.e. ``counts``, so a fetched gene came back as raw integers
        and nothing said so.

        When there is no ``data`` layer, whole or split, R falls back to ``counts`` and warns.
        The warning is the point: the fallback is easy to miss otherwise.
        """
        from .assay import Assay
        from .assay5 import split_parts

        if isinstance(assay, Assay) and layer in (None, "data"):
            # A v3 assay's `data` starts as its counts, so they are what an empty one
            # stands for, without a warning (#289).
            return "counts" if not assay.has_layer("data") and assay.has_layer("counts") else "data"
        if layer is not None:
            return layer
        available = assay.layers_list() if hasattr(assay, "layers_list") else ["data"]
        if "data" in available or split_parts(assay, "data"):
            return "data"
        if "counts" in available or split_parts(assay, "counts"):
            warnings.warn(
                "data layer is not found and counts layer is used",
                UserWarning, stacklevel=3,
            )
            return "counts"
        return "data"

    def _reduction_column(self, name: str):
        """Resolve a single embedding column such as ``PC_1`` to (reduction, dim).

        Seurat addresses embeddings by the reduction's ``Key`` plus a 1-based
        dimension, which is how every vignette asks for one: ``FetchData(obj,
        "PC_1")``. Returns ``None`` if the name does not resolve.
        """
        for dr in self.reductions.values():
            key = getattr(dr, "key", None)
            if not key or not name.startswith(key):
                continue
            suffix = name[len(key):]
            if not suffix.isdigit():
                continue
            dim = int(suffix) - 1
            if 0 <= dim < dr.cell_embeddings.shape[1]:
                return dr, dim
        return None

    # ------------------------------------------------------------------
    # WhichCells
    # ------------------------------------------------------------------

    def which_cells(
        self,
        ident: str | float | list[Any] | None = None,
        cells: str | list[str] | None = None,
        expression: str | pd.Series | np.ndarray | list[bool] | None = None,
        downsample: int | None = None,
        invert: bool = False,
        seed: int | None = 1,
        layer: str | None = None,
    ) -> list[str]:
        """The cells that meet every condition given, as Seurat's ``WhichCells``, in the
        order of ``cells`` (all cells if ``None``).

        An identity no cell carries raises ``KeyError``, as Seurat stops
        ("Cannot find the following identities in the object"), rather than
        matching nothing. That includes a level no cell has any more, such as a
        cluster a subset removed: Seurat's ``Idents<-`` drops unused levels.
        Identities are compared as R's ``as.character`` writes them, so ``0``
        and ``0.0`` find cluster ``"0"``. A name in ``cells`` the object does
        not have is dropped, as in Seurat.

        Parameters
        ----------
        ident      : keep the cells with one of these identities.
        cells      : choose from these cells only.
        expression : a condition on metadata columns, genes and reduction columns, written as
                     in Seurat but in quotes: ``"nFeature_RNA > 200 & percent.mt < 5"``,
                     ``"MS4A1 > 1 | cell_type == 'B'"``. It takes ``& | !`` (or ``and``,
                     ``or``, ``not``), ``== != < <= > >=``, ``in ["a", "b"]`` for R's
                     ``%in%``, and ``+ - * /``. A name with a hyphen goes in backticks:
                     ``"`HLA-DRA` > 1"``. For a value of your own use an f-string. Or ``True``
                     or ``False`` for each cell, such as ``obj.meta_data["x"] > 2``. A cell
                     whose value is missing is not kept.
        downsample : at most so many cells of each identity, drawn at random. With the same
                     ``seed`` and the same order of identities they are the cells Seurat draws.
        invert     : the cells that do *not* meet the conditions, in the object's order;
                     ``downsample`` then draws from those.
        seed       : for ``downsample``; ``None`` draws other cells each time.
        layer      : the layer a gene in ``expression`` is read from, by default ``data``.
        """
        all_cells = self.cell_names()
        result = all_cells
        if cells is not None:
            known = set(all_cells)
            result = [c for c in name_list(cells) if c in known]

        if ident is not None:
            wanted = ident_names(ident)
            labels = pd.Series(ident_labels(self._active_ident), dtype=object)
            message = unknown_idents_message(wanted, set(labels.dropna()))
            if message:
                raise KeyError(message)
            hit = labels.isin(wanted).to_numpy()
            chosen = set(np.asarray(all_cells, dtype=object)[hit])
            result = [c for c in result if c in chosen]

        if expression is not None and result:
            result = [c for c, kept in zip(result, self._meets(expression, result, layer)) if kept]
        if invert:
            chosen = set(result)
            result = [c for c in all_cells if c not in chosen]
        if downsample is not None:
            result = self._downsampled(result, downsample, seed)
        return result

    def _meets(self, expression, cells: list[str], layer: str | None) -> np.ndarray:
        """Which of ``cells`` meet the condition ``expression`` of :meth:`which_cells`."""
        if isinstance(expression, str):
            def fetch(name: str) -> pd.Series:
                try:
                    frame = self.fetch_data([name], cells=cells, layer=layer)
                except KeyError as error:
                    hint = ("; a name with a hyphen goes in backticks"
                            if re.search(rf"(?<!`){re.escape(name)}\s*-", expression) else "")
                    raise KeyError(f"{name!r} in the condition {expression!r}: "
                                   f"{error.args[0]}{hint}") from None
                if frame.shape[1] != 1:
                    raise KeyError(f"{name!r} in the condition {expression!r} names "
                                   f"{frame.shape[1]} columns; name one, such as "
                                   f"{frame.columns[0]!r}.")
                return frame.iloc[:, 0].reset_index(drop=True)

            return cells_where(expression, fetch)
        every = self.cell_names()
        flags = expression if isinstance(expression, pd.Series) else pd.Series(list(expression))
        names = given_names(flags.index, every, "cell") if isinstance(expression, pd.Series) else None
        if names is None and len(flags) != len(every):
            raise ValueError(f"The condition has {len(flags)} values for {len(every)} cells.")
        flags = flags.set_axis(every if names is None else names).reindex(cells)
        known = flags.dropna()
        if not all(isinstance(flag, (bool, np.bool_)) for flag in known):
            raise ValueError("The condition must be True or False for each cell, or text such as "
                             "'nFeature_RNA > 200'.")
        return np.array([flag is not None and not pd.isna(flag) and bool(flag) for flag in flags],
                        dtype=bool)

    def _downsampled(self, cells: list[str], size: int, seed: int | None) -> list[str]:
        """At most ``size`` of ``cells`` from each identity, in their order (Seurat's draw)."""
        if isinstance(size, (bool, np.bool_)) or size != int(size) or size < 1:
            raise ValueError(f"downsample is a whole number of cells, at least 1, not {size!r}.")
        if size > len(cells):
            return cells
        random = RRandom(seed)
        own = dict(zip(self.cell_names(), ident_labels(self._active_ident)))
        members: dict[str | None, list[str]] = {level: [] for level in self._ident_order()}
        members[None] = []                       # cells without an identity come last
        for cell in cells:
            members[own[cell]].append(cell)
        kept: set[str] = set()
        for group in members.values():
            kept.update(group if len(group) <= size
                        else [group[i] for i in random.sample(len(group), int(size))])
        return [c for c in cells if c in kept]

    # ------------------------------------------------------------------
    # Rename cells
    # ------------------------------------------------------------------

    def rename_cells(
        self,
        new_names: list[str] | Mapping[str, str] | None = None,
        add_cell_id: str | None = None,
    ) -> "Truecell":
        """A copy with the cells renamed.

        Mirrors ``RenameCells(object, add.cell.id, new.names)``: every assay
        layer, SCT model, graph, neighbour index, reduction and image takes the
        new names, whichever of the cells it holds, and the identity levels keep
        their order. The names that result must be unique and given, as Seurat
        requires; numbers are taken as text, as R's ``as.character`` takes them.

        The copy shares nothing that can be changed in place with this object,
        except what cannot be copied: a :class:`~truecell.lazy.LazyMatrix` layer
        (its store is read only), a neighbour object's search index and a fitted UMAP
        model.

        Parameters
        ----------
        new_names   : a list with ``new_names[i]`` for the i-th cell, or a
                      mapping ``{old: new}`` that renames only the cells it
                      names (R's named ``new.names``). A list as long as the
                      active assay, when that assay holds only some of the
                      cells, renames those, as in Seurat. A pandas Series
                      indexed by cell name is such a mapping.
        add_cell_id : a prefix for every name: ``"P"`` makes ``c1`` ``P_c1``.
                      Give this or ``new_names``, not both.
        """
        old_names = self.cell_names()
        if new_names is None and add_cell_id is None:
            raise ValueError("Give one of new_names and add_cell_id.")
        if add_cell_id is not None:
            if new_names is not None:
                raise ValueError("Give only one of new_names and add_cell_id.")
            if isinstance(add_cell_id, (list, tuple, np.ndarray, pd.Series)):
                raise TypeError("add_cell_id is one prefix for every cell; use new_names "
                                "to give cells different ones.")
            new_names = [f"{add_cell_id}_{c}" for c in old_names]
        else:
            new_names = by_old_name(new_names, old_names)
        if isinstance(new_names, Mapping):
            new_names = names_from_mapping(old_names, new_names)
        else:
            assert new_names is not None  # one of the two was given
            new_names = name_list(new_names)
        if len(new_names) != len(old_names):
            active = self.assays[self.active_assay].cells()
            if len(new_names) != len(active):
                raise ValueError(
                    f"new_names has {len(new_names)} names; it must have one for each of the "
                    f"object's {len(old_names)} cells, or be a mapping of old names to new."
                )
            new_names = names_from_mapping(old_names, dict(zip(active, new_names)))
        missing = [i for i, n in enumerate(new_names) if n is None or (
            isinstance(n, float) and np.isnan(n))]
        if missing:
            raise ValueError(
                f"new_names has {len(missing)} missing name(s), the first at "
                f"position {missing[0]}; every cell needs a name."
            )
        new_names = [str(n) for n in new_names]
        repeated = pd.Index(new_names)[pd.Index(new_names).duplicated()].unique()
        if len(repeated):
            shown = ", ".join(map(str, repeated[:5])) + (", ..." if len(repeated) > 5 else "")
            raise ValueError(
                f"new_names repeats {len(repeated)} name(s) ({shown}); cell names "
                "must be unique."
            )
        # Each part is renamed over its own cells, which need not be all of
        # them, nor in this order: a sketch assay, its reductions and graphs
        # hold only the sketched cells.
        mapping = dict(zip(old_names, new_names))

        def renamed(names):
            return [mapping.get(c, c) for c in names]

        new_meta = self.meta_data.copy()
        new_meta.index = new_names

        new_assays = {
            name: a.rename_cells(renamed(a.cells())) for name, a in self.assays.items()
        }
        new_graphs = {
            name: Graph(g._matrix.copy(), renamed(g._cell_names), g.assay_used)
            for name, g in self.graphs.items()
        }
        new_neighbors = {
            name: n.rename_cells(new_names=renamed(n.cell_names))
            for name, n in self.neighbors.items()
        }
        new_reductions = {
            name: r.rename_cells(renamed(r.cells()))
            for name, r in self.reductions.items()
        }
        new_images = {
            name: img.rename_cells(renamed(img.all_cells()))
            for name, img in self.images.items()
        }
        # The identities are positional, so they carry over as they are: same
        # values, same levels in the same order.
        new_ident = self._active_ident.copy()

        return Truecell(
            assays=new_assays,
            meta_data=new_meta,
            active_assay=self.active_assay,
            active_ident=new_ident,
            graphs=new_graphs,
            neighbors=new_neighbors,
            reductions=new_reductions,
            images=new_images,
            project_name=self.project_name,
            misc=detached(self.misc),
            version=self.version,
            commands=detached(self.commands),
            tools=detached(self.tools),
        )

    # ------------------------------------------------------------------
    # Subset
    # ------------------------------------------------------------------

    @staticmethod
    def _subset_idents(ident, positions: np.ndarray) -> pd.Categorical:
        """The identities at ``positions``, level order kept, unused levels dropped.

        Seurat's ``Idents(x, drop = TRUE) <- Idents(x)[cells]``. The levels come
        back as strings, as a subset has always returned them. A cell with no
        identity stays missing, as ``NA`` stays ``NA`` in R; it used to become a
        real ``"nan"`` level, which only a subset could then select.
        """
        ident = ident if isinstance(ident, pd.Categorical) else pd.Categorical(ident)
        levels = ident_names(ident.categories)
        codes = np.asarray(ident.codes)[positions]
        used = np.unique(codes)
        kept = list(dict.fromkeys(levels[c] for c in used if c >= 0))
        # Code -1 is a cell with no identity; it indexes the trailing None.
        values = np.asarray(levels + [None], dtype=object)[codes]
        return pd.Categorical(values, categories=kept, ordered=ident.ordered)

    def subset(
        self,
        cells: str | list[str] | None = None,
        features: str | list[str] | None = None,
        idents: str | float | list[Any] | None = None,
        subset: str | pd.Series | np.ndarray | list[bool] | None = None,
        downsample: int | None = None,
        invert: bool = False,
        seed: int | None = 1,
        layer: str | None = None,
    ) -> "Truecell":
        """Restrict the object to ``cells`` and/or ``features``.

        Mirrors R's ``subset(x, subset = , cells = , features = , idents = )``.

        ``subset`` is a condition in quotes, ``obj.subset(subset="nFeature_RNA > 200 &
        percent.mt < 5")``. With ``downsample`` at most so many cells of each identity are
        kept, and with ``invert`` all cells but the chosen ones; ``features`` is not inverted.
        :meth:`which_cells` describes these, ``seed`` and ``layer``.

        The result keeps the **object's** cell order whatever order ``cells``
        arrives in, as Seurat's ``intersect(colnames(x), cells)`` does. Every slot
        is read by position against ``cell_names()``, so the order is settled once,
        here, before any slot is subset. Taking the caller's order used to reach
        only some of them — the metadata, the assay's cell axis, the reductions and
        the graphs followed the request, while every layer, the identities and the
        image coordinates stayed in object order — so a reordered request paired
        ``nCount`` with another cell's counts and Moran's I with another cell's
        coordinates.

        An image that none of the kept cells is on is dropped, as in Seurat. So is
        an assay that has none of them, with a warning; if it is the active assay,
        ``ValueError`` is raised.

        Identities are carried by cell name, keep their level order, and drop the
        levels no retained cell carries (``Idents(x, drop = TRUE)``).

        A name in ``cells`` that the object does not have raises ``KeyError``.
        Seurat drops it silently; a misspelt barcode is better reported. An
        identity in ``idents`` the object does not have raises ``KeyError`` too,
        as Seurat stops; it used to match no cells.

        A name in ``features`` that no assay has is left out, as in Seurat;
        ``KeyError`` is raised when that is all of them, and ``ValueError`` when the
        active assay has none of them, as Seurat stops. Another assay that has none of
        them is dropped. A reduction's loadings are cut to the features kept; one whose
        loadings have none of them is dropped, and one without loadings, such as a UMAP,
        stays. A warning names what was dropped. ``nCount`` and ``nFeature`` of a
        v3 assay are counted again over the features kept; those of a v5 assay stay those
        of the whole assay. All of this is as in Seurat, but for the warnings.

        The neighbour objects (``find_neighbors(return_neighbor=True)``) are kept when
        every cell is, and dropped when some go, as in Seurat: they number the cells.

        The result can be changed without changing this object. It shares a fitted UMAP
        model, layers on disk, and a Visium image's pixels, which are read only in the
        result.

        A selection that leaves no cells — ``cells=[]``, ``idents=[]``, or cells
        none of which carry ``idents`` — raises ``ValueError("No cells found")``,
        as Seurat's ``subset`` stops; it used to return an object with no cells,
        which then failed later and less clearly.
        """
        index = self.meta_data.index
        if cells is not None:
            # Checked before the identities narrow the list, which drops names
            # the object does not have.
            cells = name_list(cells)
            wanted = set(cells)
            if int(index.isin(wanted).sum()) < len(wanted):
                known = set(index)
                missing = [c for c in dict.fromkeys(cells) if c not in known]
                raise KeyError(f"{len(missing)} cell(s) not in the object: {missing[:5]}")
        if (idents is not None or subset is not None or downsample is not None
                or (invert and cells is not None)):
            cells = self.which_cells(ident=idents, cells=cells, expression=subset, seed=seed,
                                     downsample=downsample, invert=invert, layer=layer)
        elif invert:
            raise ValueError("invert needs cells, idents or subset to leave out.")
        if cells is None:
            positions = np.arange(len(index))
        else:
            positions = np.flatnonzero(index.isin(set(cells)))
        if len(positions) == 0:
            raise ValueError("No cells found")
        cells = index[positions].tolist()

        new_meta = self.meta_data.iloc[positions].copy()
        # An assay may hold only some of the object's cells, as after a merge,
        # and each has its own features: ask each for what it has. An assay that
        # has none of the object's cells is misnamed, and is passed them all to
        # refuse. So is every assay when none of the features asked for exists; a
        # feature no assay has is otherwise left out, as in Seurat.
        if features is not None:
            features = name_list(features)
            if not features:
                raise ValueError("features is empty; leave it out for every feature.")
            known = {f for a in self.assays.values() for f in a.features()}
            none_known = known.isdisjoint(features)
        new_assays = {}
        for name, a in self.assays.items():
            own_cells, own_features = set(a.cells()), set(a.features())
            misnamed = bool(own_cells) and own_cells.isdisjoint(index)
            if own_cells and not misnamed and own_cells.isdisjoint(cells):
                if name == self.active_assay:
                    raise ValueError(
                        f"No cells left in the default assay, {name!r}: please change the "
                        "default assay (active_assay)")
                _warn_user(f"{name} assay doesn't leave any cells, so it is removed")
                continue
            if features is not None and not none_known and own_features.isdisjoint(features):
                if name == self.active_assay:
                    raise ValueError(
                        f"The default assay, {name!r}, has none of the features asked for: please "
                        "change them or the default assay (active_assay)")
                # Kept with no features, it gave its cells zeros in a later merge.
                _warn_user(f"{name} assay has none of the features asked for, so it is removed")
                continue
            new_assays[name] = a.subset(
                cells=cells if misnamed else [c for c in cells if c in own_cells],
                features=None if features is None else
                [f for f in features if f in own_features or none_known],
            )
            if features is not None and isinstance(a, Assay) and a.has_layer("counts"):
                for column, values in new_assays[name].calc_n().items():
                    if f"{column}_{name}" in new_meta:
                        _set_named_cells(new_meta, f"{column}_{name}", values)
        new_ident = self._subset_idents(self._active_ident, positions)
        # A reduction, like an assay, may hold only some of the cells: one run on
        # an assay that only some cells have does. Each keeps the requested cells
        # it has, and one left with none is dropped, as Seurat drops it. One with
        # none of the object's cells is misnamed and is asked for them all, to
        # refuse.
        new_reductions = {}
        for name, r in self.reductions.items():
            own = set(r.cells())
            if own and own.isdisjoint(index):
                new_reductions[name] = r.subset(cells=cells)
                continue
            kept = [c for c in cells if c in own]
            if not kept:
                continue
            if features is not None and r._lacks_loadings_for(set(features)):
                _warn_user(f"{name} reduction has loadings for none of the features asked for, "
                           "so it is removed")
                continue
            new_reductions[name] = r.subset(cells=kept, features=features)
        # An image none of the kept cells is on goes, as in R's subset.
        new_images = {name: img.subset(cells) for name, img in self.images.items()}
        new_images = {name: img for name, img in new_images.items() if len(img.cells())}

        # Subset each cell×cell graph to the retained cells. Mirrors Seurat,
        # which subsets graphs rather than carrying the full-size matrix.
        new_graphs = {name: g.subset(cells) for name, g in self.graphs.items()}
        # A Neighbor object holds integer indices into the object's cells. They stay
        # right while every cell is kept, in the object's order. When some go, the
        # indices are wrong, so (as Seurat does) drop them: re-run find_neighbors() on
        # the subset.
        new_neighbors: dict[str, Neighbor] = (
            detached(self.neighbors) if len(positions) == len(index) else {})

        return Truecell(
            assays=new_assays,
            meta_data=new_meta,
            active_assay=self.active_assay,
            active_ident=new_ident,
            graphs=new_graphs,
            neighbors=new_neighbors,
            reductions=new_reductions,
            images=new_images,
            project_name=self.project_name,
            misc=detached(self.misc),
            version=self.version,
            commands=detached(self.commands),
            tools=detached(self.tools),
        )

    # ------------------------------------------------------------------
    # Merge
    # ------------------------------------------------------------------

    def merge(
        self,
        y: Union["Truecell", list["Truecell"]],
        add_cell_ids: Optional[list[str]] = None,
        project: Optional[str] = None,
    ) -> "Truecell":
        """The objects side by side, as Seurat's ``merge``.

        Every assay any object has is kept, over the cells of the objects that
        have it, and each assay keeps the union of its features (0 where an
        object lacks one); see :meth:`Assay5.merge`, which also says which
        layers, variable features and feature metadata are kept. An SCTransform
        assay's ``scale.data`` keeps the genes any object scaled, if every object's
        model fitted them; an object that did not scale one gets its residuals
        from its model and raw counts, as in Seurat. Those are not regressed on
        ``vars_to_regress``, while the ones ``sctransform`` stored are; run
        ``sctransform`` on the merged object if that matters. Images are
        kept; one whose name is taken gets the object's project name added
        (``"fov.B"``), as Seurat names it. Reductions and graphs are dropped,
        as Seurat's ``merge.dr = FALSE`` default drops them. The identities
        keep each object's levels in order, as Seurat's do.

        ``add_cell_ids`` prefixes each object's cells (``"{id}_{cell}"``).
        Cell names that still repeat across the objects, prefixed or not, are
        renamed ``"{cell}_{i}"`` in every object (``i`` counting objects from
        1), with a warning, as Seurat renames them.
        """
        others = [y] if isinstance(y, Truecell) else y
        all_objects = [self] + others

        add_cell_ids = [add_cell_ids] if isinstance(add_cell_ids, str) else add_cell_ids
        if add_cell_ids is not None and len(add_cell_ids) != len(all_objects):
            raise ValueError("add_cell_ids must have one entry per Truecell object.")

        names = [obj.cell_names() for obj in all_objects]
        if add_cell_ids is not None:
            names = [[f"{add_cell_ids[i]}_{c}" for c in cells] for i, cells in enumerate(names)]
        every = [c for cells in names for c in cells]
        if len(set(every)) != len(every):
            warnings.warn(
                "Some cell names are duplicated across objects provided. "
                "Renaming to enforce unique cell names.",
                skip_file_prefixes=(os.path.join(os.path.dirname(__file__), ""),))
            names = [[f"{c}_{i + 1}" for c in cells] for i, cells in enumerate(names)]
        cell_maps = [dict(zip(obj.cell_names(), new)) for obj, new in zip(all_objects, names)]

        meta_frames = []
        for obj, new in zip(all_objects, names):
            meta = obj.meta_data.copy()
            meta.index = new
            meta_frames.append(meta)
        new_meta = pd.concat(meta_frames, axis=0, join="outer")

        # Every assay any object has, in order of first appearance. A set gave
        # an order that changed with Python's hash seed.
        assay_names = list(dict.fromkeys(a for obj in all_objects for a in obj.assays))
        new_assays: dict[str, AnyAssay] = {}
        for aname in assay_names:
            holders = [i for i, obj in enumerate(all_objects) if aname in obj.assays]
            base = all_objects[holders[0]].assays[aname]
            rest = [all_objects[i].assays[aname] for i in holders[1:]]
            # A v3 Assay and a v5 Assay5 keep their cells in different slots
            # (`_cell_names` vs `_all_cell_names`), so merging across the two
            # reaches for a slot the other does not have and dies partway
            # through with a bare AttributeError naming a private attribute.
            # Refuse it here, where the assay and both classes can be named.
            wrong = {type(a).__name__ for a in rest} - {type(base).__name__}
            if wrong:
                raise TypeError(
                    f"cannot merge assay {aname!r}: it is a "
                    f"{type(base).__name__} in the first object and a "
                    f"{'/'.join(sorted(wrong))} in another. The two assay "
                    f"classes store cells differently and cannot be combined. "
                    f"Rebuild one side so both match — the `use_v5=` argument "
                    f"to `create_truecell_object` chooses the class."
                )
            if rest and all(_is_sct_assay(a) for a in [base, *rest]):
                from .sctransform import _sct_assays_to_merge

                base, *rest = _sct_assays_to_merge([all_objects[i] for i in holders], aname)

            # `rest` is now all `type(base)`, which only the check above makes
            # true. mypy cannot carry that fact through a list, and filtering
            # the list to prove it would read as a silent drop.
            new_assays[aname] = base.merge(
                cast(Any, rest), cell_maps=[cell_maps[i] for i in holders]
            )

        # Images keep their names; a name already taken gets the object's
        # project added, and projects that repeat are numbered, as in Seurat.
        projects = [obj.project_name for obj in all_objects]
        if len(set(projects)) != len(projects):
            projects = [str(i + 1) for i in range(len(all_objects))]
        new_images: dict = {}
        for i, obj in enumerate(all_objects):
            for name, img in obj.images.items():
                dest = f"{name}.{projects[i]}" if name in new_images else name
                new_images[dest] = _image_renamed(img, cell_maps[i])

        # The identities' levels are each object's in turn, as Seurat's merge
        # unions them; sorting them put "10" before "2".
        ident_vals: list[str | None] = []
        levels: dict[str, None] = {}
        for obj in all_objects:
            levels.update(dict.fromkeys(ident_names(obj._active_ident.categories)))
            ident_vals.extend(ident_labels(obj._active_ident))
        new_ident = pd.Categorical(ident_vals, categories=list(levels))

        return Truecell(
            assays=new_assays,
            meta_data=new_meta,
            active_assay=self.active_assay,
            active_ident=new_ident,
            images=new_images,
            project_name=project or self.project_name,
            version=self.version,
        )

    # ------------------------------------------------------------------
    # Tool storage (mirrors R Tool() / Tool<-())
    # ------------------------------------------------------------------

    def tool(self, key: str) -> object:
        return self.tools.get(key)

    def set_tool(self, key: str, value: object) -> None:
        self.tools[key] = value

    # ------------------------------------------------------------------
    # Operators
    # ------------------------------------------------------------------

    def __getitem__(self, key):
        """``obj[cells]`` or ``obj[cells, features]``, a new object (:meth:`subset`).

        The cells come first, the reverse of Seurat's ``obj[features, cells]``. Each is
        a name, a list of names, a boolean for each, as in
        ``obj[obj.meta_data["nCount_RNA"] > 500]``, a slice of positions, or ``:`` for
        all. The booleans and positions of ``features`` are those of the active assay's
        features. A boolean Series is matched by the names in its index.
        """
        if isinstance(key, tuple) and len(key) == 2:
            cells, features = key
        else:
            cells, features = key, None
        return self.subset(cells=names_chosen(cells, self.cell_names(), "cell"),
                           features=names_chosen(features, self.feature_names(), "feature"))

    def __getattr__(self, name: str):
        # Mirrors R $ accessor — check metadata columns
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            meta = object.__getattribute__(self, "meta_data")
            if name in meta.columns:
                return meta[name]
        except AttributeError:
            pass
        raise AttributeError(f"'Truecell' object has no attribute '{name}'.")

    def __repr__(self) -> str:
        n_cells = len(self.meta_data)
        assay = self.assays.get(self.active_assay)
        n_feat = len(assay.features()) if assay is not None else 0
        reds = list(self.reductions)
        return (
            f"Truecell object — {self.project_name}\n"
            f"  {n_cells} cells × {n_feat} features\n"
            f"  Active assay: {self.active_assay!r}\n"
            f"  Reductions: {reds}\n"
            f"  Version: {self.version}"
        )

    def __len__(self) -> int:
        return len(self.meta_data)


# ------------------------------------------------------------------
# Factory
# ------------------------------------------------------------------

def _check_same_cells(held: pd.Index, given: pd.Index) -> None:
    """Raise unless a metadata table's index ``given`` has the cells ``held``, in any order."""
    if given.equals(held) or (
            len(given) == len(held) and given.is_unique and given.isin(held).all()):
        return
    known, new = set(held), set(given)
    lost = [str(c) for c in held if c not in new]
    extra = [str(c) for c in given if c not in known]
    said = [f"{len(names)} {what}, e.g. {', '.join(names[:3])}"
            for names, what in ((lost, "missing"), (extra, "not in the object")) if names]
    raise ValueError(
        f"meta_data must keep the object's {len(held)} cells as its index: "
        f"{'; '.join(said) or 'some are there more than once'}. Use subset() to take cells away and "
        "rename_cells() to rename them. pandas' merge() and reset_index() number the rows anew; "
        "join() keeps the index.")


def _embedding_rows(dr: DimReduc, cells: list[str]) -> np.ndarray:
    """``dr``'s embedding rows for ``cells``, by name; NaN for a cell it lacks.

    A reduction need not hold every cell, nor hold them in the object's order:
    one run on an assay that only some cells have covers those cells. Reading
    its rows by the object's positions read other cells' coordinates, or ran
    off the end. Seurat's ``FetchData`` gives such a cell ``NA``.
    """
    emb = dr.cell_embeddings
    position = {c: i for i, c in enumerate(dr.cells())}
    # -1 marks a cell the reduction lacks.
    found = np.array([position.get(c, -1) for c in cells], dtype=np.intp)
    have = found >= 0
    if have.all():
        return emb[found]  # every cell found: the embedding's own dtype
    # NaN needs a float; a float32 embedding (run_umap's) stays float32.
    dtype = emb.dtype if np.issubdtype(emb.dtype, np.floating) else np.float64
    rows = np.full((len(cells), emb.shape[1]), np.nan, dtype=dtype)
    rows[have] = emb[found[have]]
    return rows


def _image_renamed(img, mapping: dict[str, str]):
    """A copy of ``img`` with its cells renamed by ``mapping`` (old name to new)."""
    if all(old == new for old, new in mapping.items()):
        copied = detached(img)          # quicker than naming every corner of a large image
        if copied is not img:
            return copied
        # Something in it cannot be copied: below, that alone is shared.
    # An image's rename_cells takes one new name per cell in all_cells().
    return img.rename_cells([mapping.get(c, c) for c in img.all_cells()])


def create_truecell_object(
    counts,
    assay: str = "RNA",
    min_cells: int = 0,
    min_features: int = 0,
    project: str = "SeuratProject",
    feature_names: Optional[list[str]] = None,
    cell_names: Optional[list[str]] = None,
    meta_data: Optional[pd.DataFrame] = None,
    use_v5: bool = True,
    names_field: int | str | list[int] = 1,
    names_delim: str = "_",
) -> Truecell:
    """Create a Truecell object from a counts matrix.

    Mirrors R's CreateSeuratObject().

    Parameters
    ----------
    counts       : sparse or dense matrix (features × cells), or a pandas
                   DataFrame with genes as rows. No gene or cell name may come
                   twice. The values of a CSC matrix that needs no filtering are
                   used as they are, not copied, to save their memory: writing
                   into the matrix afterwards changes the object. Pass
                   ``counts.copy()`` to keep the two apart
    assay        : assay name (default "RNA")
    min_cells    : min cells a feature must be detected in to be kept, counted
                   over the cells ``min_features`` keeps: cells are filtered
                   first, as in Seurat
    min_features : min features a cell must have to be kept. Both thresholds,
                   and ``nFeature``, count detected entries by Seurat 6.0.1's
                   two rules: for counts in memory (dense or sparse), entries
                   greater than zero, so a zero stored in a sparse matrix or
                   a negative entry is not detected; for counts on disk (a
                   ``LazyMatrix``, a BPCells matrix in R), stored entries, as
                   BPCells counts them. Thresholds that leave no gene or no
                   cell raise a ``ValueError``, as Seurat stops. One gene or
                   one cell left is kept, where Seurat 6.0.1 fails
    project      : project name
    feature_names: optional list of feature (gene) names; a DataFrame's index
                   when not given
    cell_names   : optional list of cell barcodes; a DataFrame's columns when
                   not given. An index or columns that pandas numbered itself
                   are not names
    meta_data    : optional per-cell metadata DataFrame, matched to the cells by
                   its index. A cell it does not name gets a missing value in a
                   new column and keeps its value in one the object already has
                   (``orig.ident``, ``nCount_RNA``), as in Seurat. One that
                   names no cell is left out with a warning. Seurat does that
                   too, except that a data frame of two or more columns and as
                   many rows as cells is added by position without a word;
                   truecell never matches by position here, as the values could
                   go to the wrong cells
    use_v5       : if True, create Assay5 (v5); else Assay (v3). Counts on
                   disk (a ``LazyMatrix``) always give an Assay5, with a
                   ``UserWarning`` when ``use_v5=False``, as Seurat builds a
                   v5 assay for a BPCells matrix with assay version "v3"
                   (and says so with a message)
    names_field, names_delim : Seurat's ``names.field`` and ``names.delim``.
                   ``orig.ident`` and the identities are field ``names_field``
                   (1-based; ``"1,2"`` or ``[1, 2]`` joins several) of each
                   cell name split on ``names_delim``, as SeuratObject's
                   ``CreateSeuratObject`` does: ``S1_AAAC`` gives ``S1``. They
                   are the project name instead when a name has no such field
                   (with a warning), or when the fields give more than 100
                   values, none, or one per cell, as for 10x barcodes.
                   Generated names (no ``cell_names``) always give the project.
                   ``names_delim`` is a Python ``re`` pattern; R reads it as
                   its own regular expression, and the two agree on plain
                   delimiters and simple patterns (``"-"``, ``"\\."``,
                   ``"[._]"``) but not on POSIX classes such as
                   ``[[:punct:]]``. ``names_field`` below 1 is an error where
                   R would quietly fall back. Levels are sorted by code point,
                   as R sorts them in the C locale (``Rscript`` with no
                   ``LANG``); an R session in a UTF-8 locale puts ``a`` before
                   ``A`` instead.
    """
    # Each branch keeps its own narrowly-typed name and widens once, at the
    # end: the two classes hold their cells in differently-named slots, so a
    # single `assay_obj` reused across both branches has no type under which
    # both reads are valid.
    assay_obj: AnyAssay
    from .lazy import is_lazy
    feature_names, cell_names = frame_names(counts, feature_names, cell_names)
    on_disk = is_lazy(counts)
    if on_disk and not use_v5:
        # `CreateSeuratObject.default` builds a v5 assay for any counts that
        # are neither a `matrix` nor a `dgCMatrix`, a BPCells matrix included,
        # when the assay version is "v3", and says so with a message (whose
        # "vreating" typo is not copied).
        warnings.warn(
            "Counts matrix provided is not sparse; creating v5 assay in "
            "Truecell object (counts on disk, a LazyMatrix, always make an "
            "Assay5, as a BPCells matrix does in Seurat)",
            UserWarning, stacklevel=2)
        use_v5 = True
    # nFeature for counts on disk is BPCells' stored-entry count (#305), and
    # stays so after a filter has read the kept cells into memory: Seurat's
    # subset of an on-disk matrix is still on disk.
    stored_entries: bool | None = True if on_disk else None
    if use_v5:
        v5 = create_assay5_object(
            counts=counts,
            min_cells=min_cells,
            min_features=min_features,
            feature_names=feature_names,
            cell_names=cell_names,
        )
        cells = v5._all_cell_names
        assay_obj = v5
    else:
        v3 = create_assay_object(
            counts=counts,
            min_cells=min_cells,
            min_features=min_features,
            feature_names=feature_names,
            cell_names=cell_names,
        )
        cells = v3._cell_names
        assay_obj = v3
        # CreateAssayObject returns an empty v3 assay, and CreateSeuratObject
        # then stops on it.
        stop_if_empty((len(v3.features()), len(cells)), np.shape(counts),
                      min_cells, min_features)

    # Build metadata. Both assay classes define `calc_n`, so the
    # `hasattr(assay_obj, "calc_n")` fallback that used to stand here was
    # unreachable — a second implementation of the same naming that nothing
    # exercised, deriving the suffix from the assay's *key* rather than from
    # the `assay` argument, and hardcoding `nCount_RNA` when the assay had no
    # default layer. The two agree for an ordinary RNA object, which is why
    # neither the tests nor the type checker had reason to look at it.
    raw_meta = (v5.calc_n(stored_entries=stored_entries) if use_v5
                else assay_obj.calc_n())
    base_meta = raw_meta.rename(columns={"nCount": f"nCount_{assay}", "nFeature": f"nFeature_{assay}"})
    # `orig.ident` is the first column of every Seurat object's metadata and the
    # default identity class; scripts group and split on it. Taken from the
    # cell names as `CreateSeuratObject` does; it used to be the project name
    # whatever the names said.
    idents = (_idents_from_names(cells, names_field, names_delim, project)
              if cell_names is not None
              else pd.Categorical([project] * len(cells), categories=[project]))
    base_meta.insert(0, "orig.ident", idents.copy())

    if meta_data is not None:
        _add_supplied_meta(base_meta, meta_data)

    # The identities stay those from the names even when meta_data brings its
    # own orig.ident column, as in Seurat (AddMetaData runs after Idents<-).
    active_ident = idents.copy()

    obj = Truecell(
        assays={assay: assay_obj},
        meta_data=base_meta,
        active_assay=assay,
        active_ident=active_ident,
        project_name=project,
    )
    return obj


def _add_supplied_meta(base_meta: pd.DataFrame, meta_data: pd.DataFrame) -> None:
    """Add ``create_truecell_object``'s ``meta_data`` to ``base_meta``, by cell name."""
    if not len(meta_data.columns):
        return
    if not all(isinstance(name, str) for name in meta_data.index):
        # Cell names are text, also those read off a counts frame's integer columns.
        meta_data = meta_data.set_axis([str(name) for name in meta_data.index], axis=0)
    named = base_meta.index.isin(meta_data.index)
    if not named.any():
        warnings.warn(
            f"No cell overlap between new meta data and the object, so "
            f"{', '.join(map(repr, meta_data.columns[:5]))}"
            f"{', ...' if len(meta_data.columns) > 5 else ''} not added: none of the "
            f"{len(meta_data)} index entries is a cell name (e.g. "
            f"{list(meta_data.index[:3])}). Index meta_data by cell name.",
            UserWarning, stacklevel=3)
        return
    for col in meta_data.columns:
        _set_named_cells(base_meta, col, meta_data[col])


def _set_named_cells(meta: pd.DataFrame, col, supplied: pd.Series) -> None:
    """Write ``supplied`` into a metadata column by cell name, as ``[[<-`` does.

    A cell it does not name keeps the value an existing column has. Two
    categoricals give a categorical: the column's levels, then any new ones.
    Numbers and text together give text, and truth values among numbers give 1
    and 0, as in R.
    """
    named = meta.index.isin(supplied.index)
    if col not in meta.columns or named.all():
        meta[col] = supplied.reindex(meta.index)
        return
    held = meta[col]
    # Only the named cells: over all of them an integer would become a float, to
    # hold the missing values of the others.
    new = supplied.reindex(meta.index[named]).astype(object)
    values = held.astype(object)
    text, new_text = (any(isinstance(v, str) for v in s) for s in (values, new))
    if text != new_text:
        values, new = (s.map(lambda v: v if pd.isna(v) else ident_name(v)) for s in (values, new))
    elif not text:
        truth = [all(isinstance(v, (bool, np.bool_)) for v in s if not pd.isna(v))
                 for s in (values, new)]
        if truth[0] != truth[1]:
            values, new = (s.map(lambda v: int(v) if isinstance(v, (bool, np.bool_)) else v)
                           for s in (values, new))
    values[named] = new.to_numpy()
    if isinstance(held.dtype, pd.CategoricalDtype) and isinstance(
            supplied.dtype, pd.CategoricalDtype):
        levels = held.cat.categories
        levels = list(levels) + [x for x in supplied.cat.categories if x not in levels]
        meta[col] = pd.Categorical(values, categories=levels, ordered=held.cat.ordered)
    else:
        meta[col] = values.infer_objects()


def _r_strsplit(string: str, pattern: str) -> list[str]:
    """R's ``strsplit(string, pattern)[[1]]`` for a regular expression: a
    trailing empty piece is dropped, and an empty string gives none."""
    import re

    if string == "":
        return []
    if pattern == "":
        return list(string)
    if re.escape(pattern) == pattern:
        # A plain delimiter: str.split, dropping the one trailing empty piece.
        pieces = string.split(pattern)
        return pieces[:-1] if pieces[-1] == "" else pieces
    rx = re.compile(pattern)
    out: list[str] = []
    rest = string
    while rest:
        m = rx.search(rest)
        if m is None:
            out.append(rest)
            break
        if m.end() == 0:  # a zero-length match takes one character, as in R
            out.append(rest[0])
            rest = rest[1:]
            continue
        out.append(rest[:m.start()])
        rest = rest[m.end():]
    return out


def _idents_from_names(cells, names_field, names_delim: str, project: str) -> pd.Categorical:
    """Seurat's initial identities: ``ExtractField`` on each cell name, with
    ``CreateSeuratObject.Assay``'s fallback to the project name."""
    raw = names_field if isinstance(names_field, (list, tuple)) else [names_field]
    fields = [int(float(part)) for item in raw for part in str(item).split(",")]
    if any(f < 1 for f in fields):
        raise ValueError(f"names_field counts from 1; got {names_field!r}.")
    values: list[str | None] = []
    for name in cells:
        pieces = _r_strsplit(str(name), names_delim)
        if len(fields) == 1:
            f = fields[0]
            values.append(pieces[f - 1] if f <= len(pieces) else None)
        else:
            # R's paste() writes a missing piece as "NA" and joins with the
            # delimiter as written.
            values.append(names_delim.join(pieces[f - 1] if f <= len(pieces) else "NA"
                                           for f in fields))
    whole_project = pd.Categorical([project] * len(cells), categories=[project])
    if any(v is None for v in values):
        warnings.warn(
            "Input parameters result in NA values for initial cell identities. "
            "Setting all initial idents to the project name",
            UserWarning, stacklevel=3)
        return whole_project
    levels = sorted(set(cast(list[str], values)))
    if len(levels) > 100 or len(levels) == 0 or len(levels) == len(values):
        return whole_project
    return pd.Categorical(values, categories=levels)
