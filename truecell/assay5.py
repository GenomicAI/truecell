from __future__ import annotations

import os
import re
import warnings
from abc import ABC
from collections.abc import Mapping, Sequence
from typing import Optional, Self, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._sparse import as_dense, numbers, warn_if_not_finite, without_repeats
from ._utils import (
    count_detected,
    detached,
    frame_by_name,
    frame_names,
    given_names,
    ident_name,
    known_features,
    name_list,
    names_chosen,
    new_cell_names,
    sanitize_feature_names,
    validate_cell_names,
    validate_feature_names,
)
from .assay import _held, _positions
from .lazy import is_lazy
from .logmap import LogMap
from .mixins import KeyMixin

#: Separator between a layer's stem and its split group, as in ``counts.batch1``.
#: Seurat's spelling, and not configurable — it is what ``Layers()`` returns and
#: what users write patterns against.
_SPLIT_SEP = "."

_LAYER_MAKERS = {"data": "normalize_data", "scale.data": "scale_data"}


def missing_layer_message(layer: str, present, needed_by: str,
                          assay: str | None = None, remedy: str | None = None) -> str:
    """Why ``needed_by`` stops: which layer it wanted, what the assay has, and
    what makes the missing one. Split layers (``counts.x``) are named.

    ``assay`` is the assay's name in the object. The advice needs it: a call without
    ``assay=`` works on the active assay, which may be another one. ``remedy``
    replaces the advice where a function has a better one.
    """
    present = list(present)
    name = "scale.data" if layer == "scale_data" else layer
    if remedy is None and name in _LAYER_MAKERS:
        maker = _LAYER_MAKERS[name]
        remedy = (f"run {maker}(obj, assay={assay!r}) first" if assay is not None else
                  f"run {maker}() first, with assay= if this is not the active assay")
    elif remedy is None:
        remedy = ("create the object from the raw counts" if name == "counts" else
                  "pass layer= to choose one")
    msg = (f"{needed_by} needs the {name!r} layer, which this assay does not "
           f"have (it has {present}); {remedy}.")
    split = [p for p in present if p.startswith(name + ".")]
    if split:
        at = "name" if assay is None else repr(assay)
        msg = (f"{needed_by} needs the {name!r} layer in one piece. Its {name!r} is split "
               f"into {split}; join them first with "
               f"obj.assays[{at}] = obj.assays[{at}].join_layers().")
    return msg


def read_layer(assay_obj, layer: str | None, needed_by: str,
               assay: str | None = None, remedy: str | None = None):
    """``(name, matrix)`` of one layer of a v3 or v5 assay, ``data`` when none is
    named. A layer the assay lacks is a ``ValueError``
    (:func:`missing_layer_message`, which takes ``assay`` and ``remedy``), never
    another layer in its place (#289).

    ``scale_data`` and ``scale.data`` are the same layer. A v3 assay with
    ``counts`` and an empty ``data`` gives its counts as ``data``: Seurat's
    ``CreateAssayObject`` starts ``data`` as a copy of them, so there is nothing
    missing in R.
    """
    from ._sparse import is_matrix_empty

    layer = "scale.data" if layer == "scale_data" else layer or "data"
    if isinstance(assay_obj, Assay5):
        layers = assay_obj.layers
        if layer == "scale.data" and layer not in layers and "scale_data" in layers:
            layer = "scale_data"
    else:
        slots = {"counts": assay_obj.counts, "data": assay_obj.data,
                 "scale.data": assay_obj.scale_data}
        layers = {name: mat for name, mat in slots.items() if not is_matrix_empty(mat)}
        if layer == "data" and "data" not in layers and "counts" in layers:
            return "data", layers["counts"]
    if not layers:
        raise ValueError("No layers available.")
    layer = one_part(assay_obj, layer) or layer
    if layer not in layers:
        raise ValueError(missing_layer_message(layer, layers, needed_by, assay, remedy))
    return layer, layers[layer]


def _shared_layer_name(parts: list[str], others: list[str]) -> str:
    """The layer that parts with these names make together, or ``""``.

    ``counts``, ``data`` or ``scale.data`` when every name begins with it and it is not
    among the ``others`` the assay has. Otherwise what comes before the last ``"."`` the
    names share, or before the number when that is all they differ in (``raw_counts1``,
    ``raw_counts2``), or before the last ``"_"`` or ``"-"``: ``H3K27_ctrl`` and
    ``H3K27_cd3`` make ``H3K27`` and not ``H3K27_c``.
    """
    for layer in ("scale.data", "counts", "data"):
        if layer not in others and all(
                re.match(re.escape(layer) + "(?![a-z])", name) for name in parts):
            return layer
    shared = os.path.commonprefix(parts)
    unnumbered = {name.rstrip("0123456789") for name in parts}
    return (shared.rpartition(_SPLIT_SEP)[0]
            or (unnumbered.pop().rstrip("_-") if len(unnumbered) == 1 else "")
            or shared[:max(shared.rfind("_"), shared.rfind("-"), 0)]
            or shared.rstrip("_-0123456789"))


def split_parts(assay_obj, layer: str | None) -> list[str]:
    """The layers ``layer`` is split into (``counts.x``, ``counts.y``), in order.

    Empty when the assay has ``layer`` in one piece, or not at all. Layers that share
    a cell are not parts of one another, whatever their names.
    """
    layer = "scale.data" if layer == "scale_data" else layer or "data"
    if not isinstance(assay_obj, Assay5) or layer in assay_obj.layers:
        return []
    parts = [n for n in assay_obj.layers if n.startswith(layer + _SPLIT_SEP)]
    cells = [c for p in parts for c in assay_obj.cells(p)]
    return parts if len(set(cells)) == len(cells) else []


def one_part(assay_obj, layer: str | None) -> str | None:
    """The one part left of a split ``layer`` when it has every cell of the assay, as
    after a subset to one sample; else None.

    Seurat reads such a part as the layer (#398). With two or more it stops.
    """
    parts = split_parts(assay_obj, layer)
    if len(parts) == 1 and len(assay_obj.cells(parts[0])) == len(assay_obj.cells()):
        return parts[0]
    return None


def read_joined(assay_obj, layer: str | None, needed_by: str,
                assay: str | None = None, features: list[str] | None = None):
    """``(matrix, its features, its cells)`` of a layer, its parts read together.

    For the functions where Seurat reads every part of a split layer (``FetchData``
    and the plots over it, ``ScaleData``, ``PercentageFeatureSet``). The columns are
    in the assay's cell order, and a feature a part lacks is 0 in its cells, as
    ``JoinLayers`` has it. ``features`` keeps those rows, in that order, reading no
    others; a name the layer lacks is left out. A missing layer stops as in
    :func:`read_layer`.
    """
    from .markers import _get_expression_layer

    parts = split_parts(assay_obj, layer)
    if not parts:
        mat, names, cells = _get_expression_layer(assay_obj, layer, needed_by, assay)
        if features is not None:
            row = {f: i for i, f in enumerate(names)}
            names = [f for f in features if f in row]
            rows = [row[f] for f in names]
            mat = mat[rows, :] if sp.issparse(mat) or is_lazy(mat) else np.asarray(mat)[rows, :]
        return mat, names, cells
    return _parts_together(assay_obj, parts, features)


def _parts_together(assay_obj, parts: list[str], features: list[str] | None = None):
    """:func:`read_joined` for the layers ``parts``. A cell in several of them takes
    the first one's values, as in ``JoinLayers``."""
    held = dict.fromkeys(f for p in parts for f in assay_obj.features(p))
    names = list(held) if features is None else [f for f in dict.fromkeys(features) if f in held]
    blocks: list = []
    for part in parts:
        block, own = assay_obj.layers[part], assay_obj.features(part)
        if features is not None and own != names:
            row = {f: i for i, f in enumerate(own)}
            own = [f for f in names if f in row]
            block = block[[row[f] for f in own], :]
        elif is_lazy(block):
            block = block[:, :]
        blocks.append(_rows_placed(block, own, names))
    if any(sp.issparse(b) for b in blocks):
        mat = sp.hstack([sp.csc_matrix(b) for b in blocks], format="csc")
    else:
        mat = np.hstack(blocks)
    column: dict[str, int] = {}
    for j, c in enumerate(c for p in parts for c in assay_obj.cells(p)):
        column.setdefault(c, j)
    cells = [c for c in assay_obj.cells() if c in column]
    return mat[:, [column[c] for c in cells]], names, cells


class StdAssay(KeyMixin, ABC):
    """Abstract base for layered assays (v5 architecture).

    Mirrors R's StdAssay virtual class from assay5.R.
    Unlike the legacy Assay (v3), StdAssay stores arbitrary named layers
    and uses LogMap to track which cells/features belong to each layer.

    Slots
    -----
    - ``layers`` (dict[str, AnyMatrix]) — named expression matrices (features × cells)
    - ``cells`` (LogMap) — per-layer boolean cell membership
    - ``features`` (LogMap) — per-layer boolean feature membership
    - ``default`` (int) — index of the default layer
    - ``assay_orig`` (Optional[str])
    - ``meta_data`` (pd.DataFrame) — per-feature metadata
    - ``misc`` (dict)
    - ``_key`` (str) — inherited from KeyMixin
    """

    __slots__ = (
        "layers",
        "_cells",
        "_features",
        "_layer_features",
        "_layer_cells",
        "default",
        "assay_orig",
        "meta_data",
        "misc",
        "_key",
        "_all_cell_names",
        "_all_feature_names",
        "_scaled_features",
        "_var_features",
        "_part_variable",
        "_split_stems",
    )

    def __init__(
        self,
        layers: dict[str, Union[np.ndarray, sp.spmatrix]],
        feature_names: list[str],
        cell_names: list[str],
        assay_orig: Optional[str] = None,
        meta_data: Optional[pd.DataFrame] = None,
        misc: Optional[dict] = None,
        key: str = "",
        default: int = 0,
        layer_features: Optional[dict[str, list[str]]] = None,
        layer_cells: Optional[dict[str, list[str]]] = None,
    ) -> None:
        self._key = key
        self.assay_orig = assay_orig
        self.misc = misc or {}
        self.default = default

        self._all_feature_names = validate_feature_names(feature_names)
        self._all_cell_names = validate_cell_names(cell_names)

        self.layers: dict[str, Union[np.ndarray, sp.spmatrix]] = {}
        self._cells = LogMap()
        self._features = LogMap()
        # Per-layer *ordered* feature / cell names. A layer may legitimately
        # span only a subset of the assay's features (e.g. scale.data holds
        # only the variable features, as in Seurat) or cells.
        self._layer_features: dict[str, list[str]] = {}
        self._layer_cells: dict[str, list[str]] = {}
        self._scaled_features: list[str] = []
        self._var_features: list[str] = []
        # Part of a split layer -> its own variable features. See `variable_in_part`.
        self._part_variable: dict[str, list[str]] = {}
        # Layer name -> the layer it was split from. See `_stem_of`.
        self._split_stems: dict[str, str] = {}

        layer_features = layer_features or {}
        layer_cells = layer_cells or {}
        for name, mat in layers.items():
            self._add_layer(
                name, mat,
                feature_names=layer_features.get(name),
                cell_names=layer_cells.get(name),
            )

        self.meta_data = (
            meta_data
            if meta_data is not None
            else pd.DataFrame(index=self._all_feature_names)
        )

    # ------------------------------------------------------------------
    # Internal layer management
    # ------------------------------------------------------------------

    def _add_layer(
        self,
        name: str,
        mat: Union[np.ndarray, sp.spmatrix],
        feature_names: str | list[str] | None = None,
        cell_names: str | list[str] | None = None,
    ) -> None:
        """Register a layer, optionally spanning a feature / cell subset.

        ``feature_names`` / ``cell_names`` give the *ordered* names for the
        layer's rows / columns. When omitted the layer is assumed to span all
        of the assay's features / cells (the common case for counts / data).
        """
        lf = name_list(feature_names) if feature_names is not None else list(self._all_feature_names)
        lc = name_list(cell_names) if cell_names is not None else list(self._all_cell_names)

        if mat.shape[0] != len(lf):
            raise ValueError(
                f"Layer '{name}' has {mat.shape[0]} rows but "
                f"{len(lf)} feature names were supplied."
            )
        if mat.shape[1] != len(lc):
            raise ValueError(
                f"Layer '{name}' has {mat.shape[1]} columns but "
                f"{len(lc)} cell names were supplied."
            )

        feat_set = set(validate_feature_names(lf))
        cell_set = set(validate_cell_names(lc))
        self.layers[name] = without_repeats(mat)
        self._layer_features[name] = lf
        self._layer_cells[name] = lc
        self._features[name] = np.array(
            [f in feat_set for f in self._all_feature_names], dtype=bool
        )
        self._cells[name] = np.array(
            [c in cell_set for c in self._all_cell_names], dtype=bool
        )

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def cells(self, layer: Optional[str] = None) -> list[str]:
        if layer is not None and layer in self._layer_cells:
            return list(self._layer_cells[layer])
        return list(self._all_cell_names)

    def features(self, layer: Optional[str] = None) -> list[str]:
        """The assay's features, or those of one layer; ``KeyError`` for a layer
        the assay does not have, as :meth:`layer_data` raises."""
        if layer is None:
            return list(self._all_feature_names)
        layer = one_part(self, layer) or layer
        if layer not in self.layers:
            raise self._no_layer(layer)
        return list(self._layer_features.get(layer, self._all_feature_names))

    def _no_layer(self, layer: str) -> KeyError:
        parts = split_parts(self, layer)
        if parts:
            return KeyError(f"Layer '{layer}' not found. It is split into {parts}: name one "
                            "of them, or join them with join_layers().")
        return KeyError(f"Layer '{layer}' not found; this assay has {list(self.layers)}.")

    def layers_list(self, pattern: Optional[str] = None) -> list[str]:
        names = list(self.layers)
        if pattern:
            names = [n for n in names if re.search(pattern, n)]
        return names

    # ------------------------------------------------------------------
    # Default layer
    # ------------------------------------------------------------------

    @property
    def default_layer(self) -> Optional[str]:
        names = list(self.layers)
        if not names:
            return None
        idx = min(self.default, len(names) - 1)
        return names[idx]

    @default_layer.setter
    def default_layer(self, value: str) -> None:
        names = list(self.layers)
        if value not in names:
            raise KeyError(f"Layer '{value}' not found.")
        self.default = names.index(value)

    # ------------------------------------------------------------------
    # Layer data access
    # ------------------------------------------------------------------

    def _unnamed_layers(self) -> list[str]:
        """The layers read when none is named: ``data`` or its parts, else the counts'."""
        if "data" in self.layers:
            return ["data"]
        found = split_parts(self, "data") or self.layers_list("data")
        if not found:
            found = split_parts(self, "counts") or self.layers_list("counts")
            if found:
                warnings.warn("data layer is not found and counts layer is used",
                              UserWarning, stacklevel=3)
        if not found and self.default_layer is None:
            raise ValueError("No layers available.")
        return found or [str(self.default_layer)]

    def layer_data(
        self,
        layer: Optional[str] = None,
        cells: str | list[str] | None = None,
        features: str | list[str] | None = None,
    ):
        """One layer's matrix, or the given ``features`` and ``cells`` of it.

        Without ``layer`` it is ``data``, as in Seurat's ``LayerData``, whichever
        layer is the default one; an assay not yet normalized gives its counts, with
        a warning. Of a split layer it is the first part, with a warning. A split
        layer with one part left, over every cell, is that part (#398).
        """
        if layer is None:
            found = self._unnamed_layers()
            if len(found) > 1:
                warnings.warn(f"The layer is split into {found}; layer_data() without "
                              f"`layer` reads {found[0]!r} only.", UserWarning, stacklevel=2)
            layer = found[0]
        layer = one_part(self, layer) or layer
        if layer not in self.layers:
            raise self._no_layer(layer)

        mat = self.layers[layer]
        # Index against the layer's *own* feature / cell names, which may be a
        # subset of the assay (e.g. scale.data holds only variable features).
        layer_feat = self._layer_features.get(layer, self._all_feature_names)
        layer_cell = self._layer_cells.get(layer, self._all_cell_names)

        row_idx = (
            _positions(features, layer_feat, "feature", layer)
            if features is not None else slice(None)
        )
        col_idx = (
            _positions(cells, layer_cell, "cell", layer)
            if cells is not None else slice(None)
        )

        if isinstance(row_idx, list) or isinstance(col_idx, list):
            r = row_idx if isinstance(row_idx, list) else list(range(mat.shape[0]))
            c = col_idx if isinstance(col_idx, list) else list(range(mat.shape[1]))
            return mat[np.ix_(r, c)]
        return mat

    def set_layer_data(
        self,
        layer: str,
        value: Union[np.ndarray, sp.spmatrix, pd.DataFrame],
        cell_names: str | list[str] | None = None,
        feature_names: str | list[str] | None = None,
    ) -> None:
        """Store (or replace) a layer.

        ``feature_names`` / ``cell_names`` declare which features / cells the
        matrix spans, so a layer may legitimately cover only a subset (e.g.
        scale.data over the variable features). When replacing an existing
        layer without supplying names, the previous span is reused if the value
        fits it; a value with a column per assay cell (or a row per assay
        feature) spans them all, as in Seurat's ``LayerData<-``. Any other size
        is refused, and a refused value leaves the assay as it was. The layer
        keeps its place among the layers.

        A pandas DataFrame is matched by its own gene and cell names, as in Seurat,
        whatever their order, and spans the ones it has. A name the assay lacks
        raises ``ValueError``; Seurat leaves it out.
        """
        table = isinstance(value, pd.DataFrame)
        if table:
            value, rows, columns = frame_by_name(
                value,
                self._all_feature_names if feature_names is None else None,
                self._all_cell_names if cell_names is None else None)
            feature_names = rows if feature_names is None else feature_names
            cell_names = columns if cell_names is None else cell_names
        value = without_repeats(value)
        if layer in self.layers:
            if feature_names is None:
                feature_names = _names_for(
                    value.shape[0], self._layer_features.get(layer), self._all_feature_names)
            if cell_names is None:
                cell_names = _names_for(
                    value.shape[1], self._layer_cells.get(layer), self._all_cell_names)
        self._add_layer(layer, value, feature_names=feature_names, cell_names=cell_names)
        if layer == "counts":
            warn_if_not_finite(value, layer, table)

    # ------------------------------------------------------------------
    # Variable features
    # ------------------------------------------------------------------

    @property
    def variable_features(self) -> list[str]:
        # Return the ordered list (selection-rank order, not index order)
        if self._var_features:
            return list(self._var_features)
        # Fallback: highly_variable column in meta_data (unordered)
        col = "highly_variable"
        if col in self.meta_data.columns:
            return list(self.meta_data.index[self.meta_data[col].astype(bool)])
        return []

    @variable_features.setter
    def variable_features(self, value: list[str]) -> None:
        self._var_features = known_features(value, self.meta_data.index)
        self._part_variable = {}
        # Also keep a boolean column for downstream use
        self.meta_data["highly_variable"] = self.meta_data.index.isin(self._var_features)

    def variable_in_part(self, part: str) -> list[str]:
        """The variable features of one part of a split layer (``data.x``): its own, as
        ``find_variable_features`` found them in that part or in the ``counts`` of the same
        cells, else the assay's. Setting ``variable_features`` by hand replaces them all.
        """
        # An assay pickled by an earlier version has none.
        found = getattr(self, "_part_variable", {})
        _, dot, group = part.partition(_SPLIT_SEP)
        return list(found.get(part) or found.get(f"counts{dot}{group}") or self.variable_features)

    # ------------------------------------------------------------------
    # Join / split layers
    # ------------------------------------------------------------------

    def _drop_layer(self, name: str) -> None:
        """Forget a layer and every index that mentions it."""
        self.layers.pop(name, None)
        self._layer_features.pop(name, None)
        self._layer_cells.pop(name, None)
        self._split_stems.pop(name, None)
        if name in self._features:
            del self._features[name]
        if name in self._cells:
            del self._cells[name]

    def _replace_layers(self, old: list[str], new: list[tuple], stem: str | None = None) -> None:
        """Put ``new`` layers, each ``(name, matrix, features, cells)``, where the
        first of ``old`` stood. ``stem`` is what they are parts of.

        ``default`` is a position in the layer list, so it is looked up again by
        name; when the default layer is one of those replaced, the first new one
        takes over.
        """
        names, default = list(self.layers), self.default_layer
        at = min((names.index(n) for n in old if n in names), default=len(names))
        before = [n for n in names[:at] if n not in old]
        after = [n for n in names[at:] if n not in old]
        for name in old:
            self._drop_layer(name)
        for name, mat, features, cells in new:
            self._add_layer(name, mat, feature_names=features, cell_names=cells)
            if stem is not None:
                self._split_stems[name] = stem
        self.layers = {n: self.layers[n] for n in [*before, *(n[0] for n in new), *after]}
        if default is not None:
            self.default_layer = default if default in self.layers else new[0][0]

    def _stem_of(self, name: str) -> Optional[str]:
        """The layer this one was split from, or ``None`` if it was not.

        Provenance is *recorded* by :meth:`split_layers` rather than parsed back
        out of the name, because the name cannot be parsed reliably: Seurat's own
        ``scale.data`` contains the separator, so splitting on the last ``.``
        would read it as layer ``scale`` of group ``data`` and rejoin it into
        something that never existed.
        """
        return self._split_stems.get(name)

    def _split_groups(self) -> dict[str, list[str]]:
        """``{layer: its parts}`` of every split layer: those :meth:`split_layers`
        recorded, and ``counts``, ``data`` and ``scale.data`` found by name
        (:func:`split_parts`) in an assay that was built with its parts. A layer set
        whole again after the split is not split: its old parts stand beside it (#394).
        """
        groups: dict[str, list[str]] = {}
        for name in self.layers:
            stem = self._stem_of(name)
            if stem is not None and stem not in self.layers:
                groups.setdefault(stem, []).append(name)
        for stem in ("counts", "data", "scale.data"):
            parts = split_parts(self, stem)
            if parts:
                groups[stem] = parts
        return groups

    def _without_old_parts(self) -> Self:
        """This assay without the parts of a layer that was set whole again."""
        old = [n for n in self.layers if self._stem_of(n) in self.layers]
        if not old:
            return self
        new, default = self._copy(), self.default_layer
        for name in old:
            new._drop_layer(name)
        new.default_layer = str(self._stem_of(str(default)) if default in old else default)
        return new

    def join_layers(self, layers: str | list[str] | None = None) -> Self:
        """Rejoin split layers, restoring the name, order and contents.

        Mirrors R's ``JoinLayers``. Each split *stem* is rejoined separately —
        ``counts.batch1`` and ``counts.batch2`` become ``counts`` again — and
        layers that were never split are left alone, which is what makes the
        no-argument call safe on a prepared assay that also holds ``data`` and a
        variable-features-only ``scale.data``. ``layers`` names the split layers to
        join (``["counts"]``), or all the parts of one or more of them.

        The rows are in the assay's order too. A feature that only some parts have is 0
        in the others' cells, as in Seurat.

        The rejoined columns come back in the **assay's** cell order, not in the
        order the split happened to produce. The assay's own cell vector never
        moved during the split, so anything else would leave the matrix silently
        transposed against the metadata that indexes it.
        """
        groups = self._split_groups()
        if layers is not None:
            groups = self._named_groups(name_list(layers), groups)
        if not groups:
            return self

        new_obj = self._copy()
        for stem, parts in groups.items():
            held = {f for p in parts for f in self.features(p)}
            features = [f for f in self._all_feature_names if f in held]
            new_obj._replace_layers(parts, [(stem, *_parts_together(self, parts, features))])
        return new_obj

    def _named_groups(self, names: list[str], groups: dict[str, list[str]]) -> dict[str, list[str]]:
        """What ``join_layers(names)`` joins, in the form :meth:`_split_groups` gives.

        Parts named one by one are grouped by the layer they are parts of: the one
        recorded at the split or found by name, else the one :func:`_shared_layer_name`
        reads from their names.
        All of a layer's parts have to be named, as the ones left out would stand beside a
        layer that lacks their cells. A layer in one piece has nothing to join.
        """
        chosen = {n: groups[n] for n in names if n in groups}
        known = {part: stem for stem, own in groups.items() for part in own}
        parts: dict[str, list[str]] = {}
        others = []
        for n in dict.fromkeys(n for n in names if n in self.layers):
            stem = self._stem_of(n) or known.get(n)
            if stem is not None:
                parts.setdefault(stem, []).append(n)
            elif len(self.cells(n)) < len(self._all_cell_names):
                others.append(n)
        for stem, own in parts.items():
            left = [n for n in self.layers
                    if stem in (self._stem_of(n), known.get(n)) and n not in own]
            if left and stem not in chosen:
                raise ValueError(f"{own} are not all the parts of {stem!r}: {left} would be left "
                                 f"out. Name them too, or join them all with {stem!r}.")
            chosen.setdefault(stem, own)
        if len(others) > 1:
            stem = _shared_layer_name(others, [n for n in self.layers if n not in others])
            cells = [c for n in others for c in self.cells(n)]
            why = ("their names have no beginning in common to name the layer by" if not stem
                   else f"there is a layer {stem!r} already"
                   if stem in self.layers and stem not in others
                   else "some cells are in more than one of them" if len(set(cells)) < len(cells)
                   else None)
            if why:
                raise ValueError(f"{others} cannot be joined: {why}.")
            chosen[stem] = others
        return chosen

    def split_layers(self, f: Sequence | pd.Series, layer: Optional[str] = None) -> Self:
        """Split ``counts`` and ``data`` into per-group layers, as R's ``split()``.

        ``f`` has one entry per cell, in the assay's order. ``layer`` splits that layer
        alone. An assay with neither ``counts`` nor ``data`` has its default layer split.
        A pandas Series indexed by cell name, such as a metadata column, is matched to the
        cells by name. Cells whose value is missing, or that it does not name, make the
        group ``"na"``, which comes last. Both are as in Seurat.

        The parts are named ``<layer>.<group>`` — Seurat's spelling, which users
        match on with ``Layers(obj, pattern = "counts")`` — and each records the
        layer it came from so :meth:`join_layers` can put it back. They stand where
        the layer stood, and the first is the default if the layer was. A group's name
        is used as it is; Seurat rewrites some (``"day 1 (x)"`` to ``day_1_x``).
        """
        if layer is not None:
            chosen = [layer]
        else:
            split = [p for n in ("counts", "data") for p in split_parts(self, n)]
            if split:
                raise ValueError(f"These layers are already split: {split}. Join them with "
                                 "join_layers() first, or name the layer to split with layer=.")
            chosen = [n for n in ("counts", "data") if n in self.layers]
            if not chosen and self.default_layer is not None:
                chosen = [self.default_layer]
        if not chosen:
            raise ValueError("No layer to split.")
        named = (given_names(f.index, self._all_cell_names, "cell", extra=True)
                 if isinstance(f, pd.Series) else None)
        by_cell = None if named is None else dict(zip(named, f))

        new_obj = self._copy()
        for name in chosen:
            mat, column = self.layers[name], {c: j for j, c in enumerate(self.cells(name))}
            cells = [c for c in self._all_cell_names if c in column]
            labels = list(f) if by_cell is None else [by_cell.get(c) for c in cells]
            if len(labels) != len(cells):
                raise ValueError(f"f must have one entry per cell: it has {len(labels)}, and "
                                 f"{name!r} has {len(cells)} cells.")
            groups: dict[str, list[str]] = {}
            missing = [bool(pd.isna(g)) for g in labels]
            for g, no_group, cell in zip(labels, missing, cells):
                groups.setdefault("na" if no_group else ident_name(g), []).append(cell)
            if any(missing):
                groups["na"] = groups.pop("na")
            new_obj._replace_layers(
                [name],
                [(f"{name}{_SPLIT_SEP}{g}", mat[:, [column[c] for c in own]],
                  self.features(name), own) for g, own in groups.items()],
                stem=name,
            )
            # Another split may use the same names for other cells.
            new_obj._part_variable = {part: own for part, own in new_obj._part_variable.items()
                                      if not part.startswith(name + _SPLIT_SEP)}
        return new_obj

    # ------------------------------------------------------------------
    # Cast assay layer types
    # ------------------------------------------------------------------

    def cast_assay(self, to_sparse: bool = True) -> Self:
        new_obj = self._copy()
        for name, mat in new_obj.layers.items():
            if to_sparse and not sp.issparse(mat):
                new_obj.layers[name] = sp.csc_matrix(mat)
            elif not to_sparse and sp.issparse(mat):
                new_obj.layers[name] = as_dense(mat)
        return new_obj

    # ------------------------------------------------------------------
    # Subsetting
    # ------------------------------------------------------------------

    def subset(
        self,
        cells: str | list[str] | None = None,
        features: str | list[str] | None = None,
    ) -> Self:
        all_feat = self._all_feature_names
        all_cells = self._all_cell_names

        # Both axes keep the assay's own order, whatever order the request is in,
        # as Seurat's `subset.StdAssay` does through `MatchCells(ordered = TRUE)`.
        # The layers below always kept theirs. The axes used to follow the request
        # instead, and from the first name out of place every column of every
        # layer was labelled with another cell. A name the assay lacks is left
        # out, and asking only for such names is an error, as in Seurat.
        if features is not None:
            wanted_features = set(_held(features, all_feat, "features"))
            new_features = [f for f in all_feat if f in wanted_features]
        else:
            new_features = list(all_feat)
        if cells is not None:
            wanted_cells = set(_held(cells, all_cells, "cells"))
            new_cells = [c for c in all_cells if c in wanted_cells]
        else:
            new_cells = list(all_cells)

        # Subset each layer against its *own* feature / cell span. Positions come
        # from one pass over each span; a `list.index` per name was quadratic in
        # the number of cells.
        new_layers: dict = {}
        new_layer_features: dict = {}
        new_layer_cells: dict = {}
        keep_feat = set(new_features)
        keep_cell = set(new_cells)
        groups = self._split_groups()
        parts = {p for own in groups.values() for p in own}
        for name, mat in self.layers.items():
            lf = self._layer_features.get(name, all_feat)
            lc = self._layer_cells.get(name, all_cells)
            ridx = [i for i, f in enumerate(lf) if f in keep_feat]
            cidx = [j for j, c in enumerate(lc) if c in keep_cell]
            # A layer over other cells goes, as in Seurat: split by sample, one
            # sample's subset has no use for the others' empty parts.
            if (new_cells and lc and not cidx) or (
                    name in parts and new_features and lf and not ridx):
                continue
            new_layers[name] = mat[np.ix_(ridx, cidx)]
            new_layer_features[name] = [lf[i] for i in ridx]
            new_layer_cells[name] = [lc[j] for j in cidx]

        new_meta = self.meta_data.reindex(new_features).copy()
        # `default` is a position. If that layer is gone, the next part takes over.
        default = self.default_layer
        if default not in new_layers:
            family = next((own for own in groups.values() if default in own), [])
            default = next((n for n in [*family, *new_layers] if n in new_layers), None)

        new = self.__class__(
            layers=new_layers,
            feature_names=new_features,
            cell_names=new_cells,
            assay_orig=self.assay_orig,
            meta_data=new_meta,
            misc=detached(self.misc),
            key=self._key,
            default=0 if default is None else list(new_layers).index(default),
            layer_features=new_layer_features,
            layer_cells=new_layer_cells,
        )
        new._var_features = [f for f in self._var_features if f in keep_feat]
        new._part_variable = {part: [f for f in own if f in keep_feat]
                              for part, own in getattr(self, "_part_variable", {}).items()}
        new._scaled_features = [f for f in self._scaled_features if f in keep_feat]
        if cells is not None and self.misc.get("SCTModel.list"):
            kept = _subset_sct_models(new.misc["SCTModel.list"], keep_cell)
            if kept:
                new.misc["SCTModel.list"] = kept
                held = {c for model in kept.values() for c in model["cell_attributes"].index}
                if keep_cell <= held:    # no cell of a dropped model is left
                    new.misc.pop(DROPPED_SCT_MODELS, None)
            else:
                new.misc.pop("SCTModel.list", None)
        # Carry the split provenance across: without it a subset of a split
        # assay can never be rejoined, and `join_layers` would report success
        # having done nothing, because it would find no stems to group.
        new._split_stems = {k: v for k, v in self._split_stems.items()
                            if k in new_layers}
        return new

    # ------------------------------------------------------------------
    # Cell renaming
    # ------------------------------------------------------------------

    def rename_cells(self, new_names: list[str] | Mapping[str, str]) -> Self:
        """A copy with ``new_names[i]`` for the i-th cell, in every layer.

        ``new_names`` may be a mapping ``{old: new}`` instead, which leaves the
        cells it does not name as they are.

        Each layer keeps its own cell list (one may hold only some cells, in
        its own order), so each is renamed through the old-to-new mapping, and
        so are the cell tables of the SCT models. The copy shares nothing with
        this assay but the store of a :class:`~truecell.lazy.LazyMatrix` layer.
        """
        new_names = new_cell_names(self._all_cell_names, new_names)
        mapping = dict(zip(self._all_cell_names, new_names))
        obj = self._copy()
        obj._all_cell_names = list(new_names)
        obj._layer_cells = {
            layer: [mapping.get(c, c) for c in cells]
            for layer, cells in obj._layer_cells.items()
        }
        models = obj.misc.get("SCTModel.list")
        if models:
            obj.misc["SCTModel.list"] = {
                name: _rename_model_cells(model, mapping) for name, model in models.items()
            }
        return obj

    # ------------------------------------------------------------------
    # Merge
    # ------------------------------------------------------------------

    def merge(
        self,
        y: Union[Self, list[Self]],
        add_cell_ids: Optional[list[str]] = None,
        cell_maps: list[dict[str, str]] | None = None,
    ) -> Self:
        """The assays side by side, as Seurat's ``merge`` and ``JoinLayers``.

        Seurat's ``merge`` alone leaves a ``counts.1`` and a ``counts.2``; here every
        object's cells go into one ``counts``, and the split layers of an assay are
        joined first. To have ``normalize_data`` and ``find_variable_features`` work
        sample by sample as they do in Seurat after ``merge``, split it again:
        ``obj.assays["RNA"].split_layers(obj.meta_data["sample"], layer="counts")``.

        Features are the union, in order of first appearance, and a feature an
        assay lacks is 0 in its cells, as Seurat's joined layers have it.
        Layers keep the first assay's order and its default layer. A layer
        that not every assay has is dropped, with a warning: Seurat keeps it
        for the objects that have it (``data.1``), but a layer over only some
        cells is not one truecell's functions can read, and the usual next step
        (``normalize_data``, ``scale_data``) makes it again over every cell.
        The variable features, and each feature-metadata column, are those of
        the last assay that has them: Seurat's merged feature metadata takes
        each column from the last object, so ``VariableFeatures`` of a merge is
        the last object's.

        An assay merged with none (``y=[]``, an assay only one object has) keeps
        everything, its variable features included, with its cells renamed.

        Two or more SCTransform assays (each holds SCT models) follow Seurat's
        ``merge.SCTAssay``: ``scale.data`` keeps the genes every assay scaled, in
        the merged assay's order, and the merge has no variable features. A gene only some assays
        scaled needs the raw counts for its residuals in the others, which only
        the objects have: :meth:`Truecell.merge` computes them, as Seurat's does.

        ``add_cell_ids`` prefixes each assay's cells (``"{id}_{cell}"``);
        ``cell_maps`` (one ``{old: new}`` per assay, used by
        :meth:`Truecell.merge`) renames them instead.
        """
        others = [y] if isinstance(y, StdAssay) else y
        all_assays = [self] + others

        add_cell_ids = [add_cell_ids] if isinstance(add_cell_ids, str) else add_cell_ids
        if add_cell_ids is not None and len(add_cell_ids) != len(all_assays):
            raise ValueError("add_cell_ids must have one entry per assay.")
        if cell_maps is not None and len(cell_maps) != len(all_assays):
            raise ValueError("cell_maps must have one entry per assay.")

        def namer(idx: int):
            if cell_maps is not None:
                mapping = cell_maps[idx]
                return lambda c: mapping.get(c, c)
            prefix = add_cell_ids[idx] if add_cell_ids else None
            return (lambda c: f"{prefix}_{c}") if prefix else (lambda c: c)

        namers = [namer(i) for i in range(len(all_assays))]
        new_cell_names = [namers[i](c) for i, a in enumerate(all_assays)
                          for c in a._all_cell_names]
        # merge.Seurat takes an assay only one object has as it is.
        if not others:
            return self.rename_cells(new_cell_names)
        all_assays = [a.join_layers()._without_old_parts() for a in all_assays]
        first, others = all_assays[0], all_assays[1:]
        features = list(dict.fromkeys(f for a in all_assays for f in a._all_feature_names))

        # The first assay's layers in its own order. A set here gave an order,
        # and with it a default layer, that changed with Python's hash seed.
        layer_names = [name for name in first.layers
                       if all(name in a.layers for a in others)]
        dropped = [name for name in dict.fromkeys(n for a in all_assays for n in a.layers)
                   if name not in layer_names]
        if dropped:
            warnings.warn(
                f"Layer(s) {dropped} are not in every assay being merged, so the "
                f"merge drops them. Run normalize_data or scale_data on the merged "
                f"object to make them again over every cell.",
                skip_file_prefixes=(os.path.join(os.path.dirname(__file__), ""),),
            )
        sct = all(_is_sct_assay(a) for a in all_assays)
        new_layers: dict = {}
        new_layer_features: dict = {}
        new_layer_cells: dict = {}
        for layer_name in layer_names:
            holders = [i for i, a in enumerate(all_assays) if layer_name in a.layers]
            # A layer may span only some of an assay's features (scale.data
            # holds the variable features) or cells, so each assay's rows and
            # columns are read from the layer's own names.
            per_feats = [all_assays[i]._layer_features.get(layer_name,
                                                           all_assays[i]._all_feature_names)
                         for i in holders]
            if sct and layer_name == "scale.data":
                # merge.SCTAssay keeps only the genes in every scale.data: a
                # residual is not 0 where a model did not scale a gene.
                shared = set.intersection(*(set(lf) for lf in per_feats))
                layer_features = [f for f in features if f in shared]
                if not layer_features:
                    continue                        # Seurat's has no scale.data then
            else:
                held = {f for lf in per_feats for f in lf}
                layer_features = [f for f in features if f in held]
            blocks, cells = [], []
            for i, lf in zip(holders, per_feats):
                a = all_assays[i]
                block = a.layers[layer_name]
                if is_lazy(block):
                    block = block[:, :]
                blocks.append(_rows_placed(block, list(lf), layer_features))
                cells += [namers[i](c) for c in a._layer_cells.get(layer_name, a._all_cell_names)]
            if any(sp.issparse(b) for b in blocks):
                new_layers[layer_name] = sp.hstack(
                    [b if sp.issparse(b) else sp.csc_matrix(b) for b in blocks], format="csc")
            else:
                new_layers[layer_name] = np.hstack(blocks)
            if layer_features != features:
                new_layer_features[layer_name] = layer_features
            if cells != new_cell_names:
                new_layer_cells[layer_name] = cells

        new_misc = detached(self.misc)
        sct_models = _merge_sct_models(all_assays, namers)
        if sct_models:
            new_misc["SCTModel.list"] = sct_models
        lost_models = [(str(name), why) for a in all_assays
                       for name, why in (a.misc.get(DROPPED_SCT_MODELS) or {}).items()]
        if lost_models:
            names, reasons = zip(*lost_models)
            new_misc[DROPPED_SCT_MODELS] = dict(
                zip(_seurat_unique_levels(list(names)), reasons))

        meta = pd.DataFrame(index=features)
        for a in all_assays:
            for col in a.meta_data.columns:
                meta[col] = a.meta_data[col].reindex(features).to_numpy()

        merged = self.__class__(
            layers=new_layers,
            feature_names=features,
            cell_names=new_cell_names,
            assay_orig=self.assay_orig,
            meta_data=meta,
            misc=new_misc,
            key=self._key,
            layer_features=new_layer_features,
            layer_cells=new_layer_cells,
        )
        # The default layer is the first assay's, as Seurat's merge keeps the
        # first object's default layer.
        if first.default_layer in merged.layers:
            merged.default_layer = first.default_layer
        # merge.SCTAssay leaves a merge of SCT assays without variable features.
        # Set even when there are none: the setter rewrites the highly_variable
        # flags from the list, and flags reindexed onto genes an assay lacked
        # are missing, which read as True and made up variable features.
        variable = [list(a.variable_features) for a in all_assays if a.variable_features]
        merged.variable_features = variable[-1] if variable and not sct else []
        if "scale.data" in merged.layers:
            merged._scaled_features = list(merged.features("scale.data"))
        return merged

    # ------------------------------------------------------------------
    # Calc nCount / nFeature
    # ------------------------------------------------------------------

    def calc_n(self, stored_entries: bool | None = None) -> "pd.DataFrame":
        """nCount and nFeature per cell from the default layer, every part of it
        when it is split.

        The rows are the cells that layer holds, in the assay's order, as in
        Seurat's ``.CalcN``.

        ``stored_entries`` is passed to :func:`truecell._utils.calc_n`: by
        default nFeature counts entries > 0 for an in-memory layer and stored
        entries for a :class:`~truecell.lazy.LazyMatrix`, as Seurat 6.0.1 does
        for a dgCMatrix and a BPCells matrix.
        """
        from ._utils import calc_n as _calc_n
        default = self.default_layer
        if default is None:
            n = len(self._all_cell_names)
            return pd.DataFrame(
                {"nCount": np.zeros(n), "nFeature": np.zeros(n)},
                index=self._all_cell_names,
            )
        stem = self._stem_of(default) or next(
            (n for n, own in self._split_groups().items() if default in own), None)
        if stem in self.layers:                 # set whole again after the split
            default, stem = stem, None
        parts = [default] if stem is None else self._split_groups()[stem]
        tables = []
        for part in parts:
            ncount, nfeature = _calc_n(self.layers[part], stored_entries=stored_entries)
            tables.append(pd.DataFrame({"nCount": ncount, "nFeature": nfeature},
                                       index=self.cells(part)))
        out = tables[0] if stem is None else pd.concat(tables)
        if list(out.index) == self._all_cell_names:
            return out
        held = set(out.index)
        return out.loc[[c for c in self._all_cell_names if c in held]]

    # ------------------------------------------------------------------
    # Copy helper
    # ------------------------------------------------------------------

    def _copy(self) -> Self:
        new = self.__class__(
            layers={k: v.copy() if hasattr(v, "copy") else v for k, v in self.layers.items()},
            feature_names=list(self._all_feature_names),
            cell_names=list(self._all_cell_names),
            assay_orig=self.assay_orig,
            meta_data=self.meta_data.copy(),
            misc=detached(self.misc),
            key=self._key,
            default=self.default,
            layer_features={k: list(v) for k, v in self._layer_features.items()},
            layer_cells={k: list(v) for k, v in self._layer_cells.items()},
        )
        new._var_features = list(self._var_features)
        new._part_variable = {k: list(v) for k, v in getattr(self, "_part_variable", {}).items()}
        new._scaled_features = list(self._scaled_features)
        new._split_stems = dict(self._split_stems)
        return new

    # ------------------------------------------------------------------
    # Operators
    # ------------------------------------------------------------------

    def __getitem__(self, key):
        if isinstance(key, tuple):
            features, cells = key
        else:
            features, cells = key, None
        return self.subset(cells=names_chosen(cells, self.cells(), "cell"),
                           features=names_chosen(features, self.features(), "feature"))

    def __repr__(self) -> str:
        n_feat = len(self._all_feature_names)
        n_cells = len(self._all_cell_names)
        layer_names = list(self.layers)
        return (
            f"{self.__class__.__name__} with {n_feat} features and {n_cells} cells\n"
            f"  Key: {self._key!r}\n"
            f"  Layers: {layer_names}\n"
            f"  Default layer: {self.default_layer!r}"
        )


def _names_for(size: int, held: list[str] | None, every: list[str]) -> list[str]:
    """The names of ``size`` unnamed rows or columns replacing a layer's: the ones
    the layer ``held`` when they fit, else ``every`` one of the assay's, else
    ``held`` again, for the error to name."""
    if held is None or (len(held) != size and len(every) == size):
        return every
    return held


#: The ``misc`` entry in which `from_anndata` keeps, by name, why it dropped an SCT model.
#: The assay's counts are still corrected by that model, so what needs the models stops.
DROPPED_SCT_MODELS = "SCTModel.dropped"


def _is_sct_assay(assay) -> bool:
    """Whether `sctransform` made this assay: it has models, or had one a file lost."""
    misc = getattr(assay, "misc", None) or {}
    return bool(misc.get("SCTModel.list") or misc.get(DROPPED_SCT_MODELS))


def _rename_model_cells(model, mapping: dict):
    """An SCT model entry with its cell table's rows renamed."""
    table = model.get("cell_attributes") if isinstance(model, dict) else None
    if table is None:
        return model
    table = table.copy()
    table.index = [mapping.get(c, c) for c in table.index]
    return {**model, "cell_attributes": table}


def _subset_sct_models(models, keep_cells: set):
    """Trim each SCT model's cell table to the cells that remain.

    Seurat's ``subset.SCTAssay`` does this after the base subset: every model's
    ``cell.attributes`` is cut to the cells still in the assay, and a model left with
    no cells is removed. The stored ``median_umi`` is not touched, which is what lets
    ``PrepSCTFindMarkers`` notice that the observed depth has since changed.
    Without it the observed medians stayed those of the full object, so a subset
    could never lower the minimum and the re-correction was skipped.
    """
    if not models:
        return models
    out = {}
    for name, model in models.items():
        table = model["cell_attributes"]
        table = table.loc[table.index.isin(keep_cells)]
        if len(table) == 0:
            continue
        out[name] = {**model, "cell_attributes": table}
    return out


def _rows_placed(block, rows: list[str], into: list[str]):
    """``block`` (rows named ``rows``) on the rows ``into``, 0 where it has
    none; a row not in ``into`` is left out. The block's dtype is kept."""
    if rows == into:
        return block
    position = {f: k for k, f in enumerate(into)}
    source = np.array([k for k, f in enumerate(rows) if f in position], dtype=np.int64)
    target = np.array([position[rows[k]] for k in source], dtype=np.int64)
    if sp.issparse(block):
        place = sp.csr_matrix((np.ones(len(source), dtype=block.dtype), (target, source)),
                              shape=(len(into), len(rows)))
        return (place @ block).tocsc()
    dense = np.asarray(block)
    out = np.zeros((len(into), dense.shape[1]), dtype=dense.dtype)
    out[target, :] = dense[source, :]
    return out


def _merge_sct_models(all_assays, namers):
    """Union the ``SCTModel.list`` entries of the assays being merged.

    Every other key in ``misc`` keeps the long-standing first-wins behaviour;
    this one cannot, and the reason is the whole point of
    `prep_sct_find_markers`. SCTransform corrects each object's counts to *its
    own* median sequencing depth, so merging two SCTransformed objects
    concatenates two count matrices that are not on a common scale. The
    per-gene ``meta_data`` collapses to one table in the merge and the fact
    that there were ever two models disappears with it — leaving a merged assay
    that looks fine and is quietly biased for differential expression.

    A repeated model name is renamed as ``merge.SCTAssay`` does: a number goes
    up by one, anything else is made unique as R's ``make.unique`` makes it, so
    two objects that each called their model ``model1`` give ``model1`` and
    ``model1.1``. Cell names are renamed as the layers' are (``namers``, one per
    assay), or the recorded cells would no longer address the merged assay.
    """
    names: list[str] = []
    entries: list[dict] = []
    for idx, assay in enumerate(all_assays):
        found = assay.misc.get("SCTModel.list") or {}
        for name, entry in found.items():
            entry = dict(entry)
            cell_attr = entry.get("cell_attributes")
            if cell_attr is not None:
                cell_attr = cell_attr.copy()
                cell_attr.index = [namers[idx](c) for c in cell_attr.index]
                entry["cell_attributes"] = cell_attr
            names.append(str(name))
            entries.append(entry)
    return dict(zip(_seurat_unique_levels(names), entries))


def _seurat_unique_levels(names: list[str]) -> list[str]:
    """``merge.SCTAssay``'s renaming of repeated model names, until none repeat."""
    from .io import _make_unique

    while len(set(names)) < len(names):
        seen: set[str] = set()
        repeated = []
        for name in names:
            repeated.append(name in seen)
            seen.add(name)
        unique = _make_unique(names)
        renamed = []
        for k, name in enumerate(names):
            if not repeated[k]:
                renamed.append(name)
                continue
            try:
                value = float(name) + 1
            except ValueError:
                renamed.append(unique[k])
                continue
            renamed.append(str(int(value)) if value.is_integer() else repr(value))
        names = renamed
    return names


class Assay5(StdAssay):
    """Modern layered assay (v5).

    Mirrors R's Assay5 class from assay5.R.
    Extends StdAssay with no additional slots.
    """

    __slots__ = ()


# ------------------------------------------------------------------
# Factory
# ------------------------------------------------------------------

def stop_if_empty(shape, given, min_cells: int, min_features: int) -> None:
    """Raise when no gene or no cell is left, as Seurat's constructors stop.

    ``shape`` and ``given`` are (genes, cells) after and before the filters.
    """
    if shape[0] and shape[1]:
        return
    kind, n = ("cells", given[1]) if not shape[1] else ("genes", given[0])
    if not n:
        raise ValueError(f"The matrix has no {kind}; an object needs at least one.")
    rule = (f"min_features={min_features} keeps none of the {n} cells"
            if kind == "cells" else
            f"min_cells={min_cells} keeps none of the {n} genes"
            + (f" in the cells min_features={min_features} keeps" if min_features > 0 else ""))
    raise ValueError(f"No {kind} left: {rule}. Lower the threshold.")


def create_assay5_object(
    counts=None,
    data=None,
    min_cells: int = 0,
    min_features: int = 0,
    feature_names: Optional[list[str]] = None,
    cell_names: Optional[list[str]] = None,
    key: str = "",
) -> Assay5:
    """Create an ``Assay5`` from ``counts``, ``data`` or both, as ``CreateAssay5Object``.

    ``min_cells`` and ``min_features`` filter whichever is given. Given both, the
    assay holds two layers over the same cells, and each is filtered by its own
    values, as in Seurat, so one may keep a gene or cell the other lacks.
    ``feature_names`` and ``cell_names`` name both; two DataFrames may instead name
    their own genes. Cells that differ, or are in another order, raise, and so does a
    gene or cell name given twice, also one that becomes so when ``_`` and ``|`` are
    replaced with ``-``: Seurat stops on both ("Duplicate rownames not allowed").

    Without a ``key`` the assay gets one when it is stored: ``obj.assays["ADT"] = assay``
    gives ``adt_``, as in Seurat.
    """
    given = {name: m for name, m in (("counts", counts), ("data", data)) if m is not None}
    if not given:
        raise ValueError("Provide at least one of 'counts' or 'data'.")
    names = {layer: frame_names(m, feature_names, cell_names) for layer, m in given.items()}

    def named(axis: int, stem: str) -> dict[str, list[str]]:
        """Each layer's names: its own, else the other's, else generated."""
        known = next((n[axis] for n in names.values() if n[axis] is not None), None)
        out: dict[str, list[str]] = {}
        for layer, m in given.items():
            size = m.shape[axis] if hasattr(m, "shape") else np.shape(m)[axis]
            own = names[layer][axis] if names[layer][axis] is not None else known
            own = [f"{stem}_{i}" for i in range(size)] if own is None else list(own)
            if len(given) > 1 and len(own) != size:
                raise ValueError(
                    f"{layer!r} has {size} {'cells' if axis else 'genes'} for "
                    f"{len(own)} names. Without names of their own, counts and data "
                    f"need the same shape."
                )
            out[layer] = own
        # Only names the caller supplied are rewritten. The generated ones are
        # internal and have no Seurat counterpart, so mangling them to
        # `feature-0` would be a change Seurat never makes.
        if axis == 0 and known is not None:
            first = next(iter(out))
            fixed = sanitize_feature_names(out[first])
            out = {layer: fixed if own == out[first] else sanitize_feature_names(own)
                   for layer, own in out.items()}
        return out

    genes = named(0, "feature")
    cells = named(1, "cell")
    if len({tuple(own) for own in cells.values()}) > 1:
        raise ValueError("counts and data input should have the same cells, in the same order.")

    # Here, before names are taken together below, which would hide a repeated one.
    for layer in given:
        validate_feature_names(genes[layer])
        validate_cell_names(cells[layer])

    layers = {}
    for layer, m in given.items():
        if not is_lazy(m):
            table = isinstance(m, pd.DataFrame)
            m = without_repeats(m.tocsc()) if sp.issparse(m) else sp.csc_matrix(numbers(m))
            warn_if_not_finite(m, layer, table)
        layers[layer], genes[layer], cells[layer] = _filtered(
            m, genes[layer], cells[layer], min_cells, min_features)
    return Assay5(
        layers=layers,
        feature_names=list(dict.fromkeys(g for own in genes.values() for g in own)),
        cell_names=list(dict.fromkeys(c for own in cells.values() for c in own)),
        key=key,
        layer_features=genes,
        layer_cells=cells,
    )


def _filtered(matrix, feature_names: list[str], cell_names: list[str], min_cells: int,
              min_features: int):
    """``(matrix, genes, cells)`` after ``min_features`` and ``min_cells``."""
    mat = matrix                    # a csc matrix, or an on-disk store, which stays on disk
    n_features, n_cells = mat.shape

    # Cells first, by min_features, then features by min_cells over the cells
    # that are left, in Seurat's order: filtering features first kept features
    # seen in fewer than min_cells of the remaining cells, and could drop cells
    # Seurat keeps. The first filter to run subsets the lazy store through its
    # own indexer, which yields an in-memory sparse block of just the kept
    # entries -- a filtered assay cannot stay on disk without writing a second
    # store, but it need never be dense to get there.
    #
    # The detection count follows Seurat 6.0.1's two paths (`count_detected`):
    # in memory it is entries > 0 (`csum(counts > 0)` / `fsum(counts > 0)` on
    # a dgCMatrix), so a stored zero is not a detected feature; on disk it is
    # stored entries (`BPCells::matrix_stats(..., "nonzero")` on an
    # IterableMatrix), read from the store's indptr / indices. A block cut
    # from a store keeps the on-disk rule for the second filter, as Seurat's
    # subset of an IterableMatrix is still one.
    on_disk = is_lazy(mat)
    if min_features > 0:
        detected_per_cell = count_detected(mat, margin=2, stored_entries=on_disk)
        keep_cell = np.where(detected_per_cell >= min_features)[0]
        mat = mat[:, keep_cell]
        cell_names = [cell_names[i] for i in keep_cell]

    if min_cells > 0:
        detected_per_feat = count_detected(mat, margin=1, stored_entries=on_disk)
        keep_feat = np.where(detected_per_feat >= min_cells)[0]
        mat = mat[keep_feat, :]
        feature_names = [feature_names[i] for i in keep_feat]

    stop_if_empty(mat.shape, (n_features, n_cells), min_cells, min_features)

    return mat, feature_names, cell_names
