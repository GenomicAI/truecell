from __future__ import annotations

import re
import warnings
from collections.abc import Mapping
from typing import Optional, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._sparse import (
    empty_dense,
    empty_sparse,
    is_matrix_empty,
    numbers,
    warn_if_not_finite,
    without_repeats,
)
from ._utils import (
    calc_n,
    count_detected,
    detached,
    frame_by_name,
    frame_names,
    known_features,
    name_list,
    names_chosen,
    new_cell_names,
    sanitize_feature_names,
    validate_cell_names,
    validate_feature_names,
)
from .mixins import KeyMixin


class Assay(KeyMixin):
    """Legacy (v3) Assay object.

    Mirrors R's Assay class from assay.R.

    Slots
    -----
    - ``counts`` — raw counts / TPMs  (features × cells)
    - ``data`` — normalised expression (features × cells)
    - ``scale_data`` — scaled expression  (features × cells, dense) — a *subset*
      of the features, since ScaleData defaults to the variable
      ones. R's slot is a matrix and carries its own rownames;
      a bare ndarray does not, so the labels live alongside it in
      `_scaled_features` and every read of the layer goes through
      `features("scale_data")`.
    - ``assay_orig`` — name of original assay this was derived from
    - ``var_features`` — list of highly variable feature names
    - ``meta_features`` — per-feature metadata DataFrame (features × cols)
    - ``misc`` (dict) — for miscellaneous storage
    - ``_key`` (str) — ing key prefix (inherited from KeyMixin)
    """

    __slots__ = (
        "counts",
        "data",
        "scale_data",
        "assay_orig",
        "var_features",
        "meta_features",
        "misc",
        "_key",
        "_feature_names",
        "_cell_names",
        "_scaled_features",
    )

    def __init__(
        self,
        counts: Optional[Union[np.ndarray, sp.spmatrix]] = None,
        data: Optional[Union[np.ndarray, sp.spmatrix]] = None,
        scale_data: Optional[np.ndarray] = None,
        scaled_features: Optional[list[str]] = None,
        feature_names: Optional[list[str]] = None,
        cell_names: Optional[list[str]] = None,
        assay_orig: Optional[str] = None,
        var_features: Optional[list[str]] = None,
        meta_features: Optional[pd.DataFrame] = None,
        misc: Optional[dict] = None,
        key: str = "",
    ) -> None:
        self._key = ""       # no key yet: storing the assay in an object gives it one
        if key:
            self.key = key   # validated by KeyMixin setter

        # Counts of another shape than `data` are an empty slot, not counts.
        if (counts is not None and data is not None and is_matrix_empty(counts)
                and counts.shape != data.shape):
            counts = None

        same = data is counts
        counts = None if counts is None else without_repeats(counts)
        data = counts if same else None if data is None else without_repeats(data)

        # Resolve which matrix to use
        if counts is not None and data is None:
            matrix = counts
        elif data is not None and counts is None:
            matrix = data
        elif counts is not None and data is not None:
            matrix = counts  # counts takes precedence for shape
        else:
            raise ValueError("Provide at least one of 'counts' or 'data'.")

        n_features = matrix.shape[0]
        n_cells = matrix.shape[1]

        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(n_features)]
        if cell_names is None:
            cell_names = [f"cell_{i}" for i in range(n_cells)]

        feature_names = validate_feature_names(feature_names)
        cell_names = validate_cell_names(cell_names)

        if len(feature_names) != n_features:
            raise ValueError(
                f"feature_names length {len(feature_names)} != matrix rows {n_features}."
            )
        if len(cell_names) != n_cells:
            raise ValueError(
                f"cell_names length {len(cell_names)} != matrix cols {n_cells}."
            )

        self._feature_names = feature_names
        self._cell_names = cell_names

        # Without counts the slot is 0 × 0, as in Seurat: a matrix of zeros would
        # read as counts.
        self.counts = counts if counts is not None else empty_sparse()
        self.data = data if data is not None else self.counts
        self.scale_data = scale_data if scale_data is not None else empty_dense(0, n_cells)
        self._scaled_features = self._resolve_scaled_features(scaled_features)
        self.assay_orig = assay_orig
        self.var_features = name_list(var_features) if var_features else []
        self.meta_features = (
            meta_features
            if meta_features is not None
            else pd.DataFrame(index=self._feature_names)
        )
        self.misc = misc or {}

    # ------------------------------------------------------------------
    # Cell / feature accessors
    # ------------------------------------------------------------------

    def cells(self) -> list[str]:
        return list(self._cell_names)

    def _resolve_scaled_features(
        self, scaled_features: str | list[str] | None
    ) -> list[str]:
        """Labels for `scale_data`'s rows, checked against its height.

        Only a full-height (or empty) `scale_data` can be labelled without being
        told: any other height is a subset, and which subset is not recoverable
        from the matrix. Refusing to guess is the whole point — the guess that
        used to stand here took the *first* n features, and ScaleData's subset is
        the variable ones, which are scattered through the assay.
        """
        n_rows = self.scale_data.shape[0]
        if scaled_features is not None:
            scaled_features = name_list(scaled_features)
            if len(scaled_features) != n_rows:
                raise ValueError(
                    f"scaled_features has {len(scaled_features)} names for "
                    f"{n_rows} rows of scale_data."
                )
            return scaled_features
        if n_rows == 0:
            return []
        if n_rows == len(self._feature_names):
            return list(self._feature_names)
        raise ValueError(
            f"scale_data has {n_rows} rows but the assay has "
            f"{len(self._feature_names)} features, so it holds a subset — pass "
            f"`scaled_features=` naming those rows. They cannot be inferred."
        )

    def features(self, layer: Optional[str] = None) -> list[str]:
        if layer in ("scale_data", "scale.data"):
            return list(self._scaled_features)
        if layer is not None:
            self._get_layer(layer)  # stops for a layer this class does not have
        return list(self._feature_names)

    def _filled_layers(self, pattern: str | None = None) -> list[str]:
        """The layers that hold something, by Seurat's names, as ``Layers`` lists
        them for a v3 assay; ``pattern`` is a regular expression, as for v5."""
        slots = {"counts": self.counts, "data": self.data, "scale.data": self.scale_data}
        return [name for name, mat in slots.items()
                if not is_matrix_empty(mat) and (not pattern or re.search(pattern, name))]

    # ------------------------------------------------------------------
    # Layer accessors  (mirrors GetAssayData / SetAssayData / LayerData)
    # ------------------------------------------------------------------

    def get_assay_data(self, layer: str = "data"):
        return self.layer_data(layer)

    def set_assay_data(self, layer: str, new_data, features: str | list[str] | None = None) -> None:
        """Replace ``counts``, ``data`` or ``scale.data``, as Seurat's ``SetAssayData``.

        The matrix has a column per cell and, but for ``scale.data``, a row per feature;
        ``features`` names the rows of a ``scale.data`` with fewer. Any other shape raises
        ``ValueError``, as it stops Seurat. A pandas DataFrame is matched by its own gene
        and cell names, whatever their order. An empty matrix empties the slot.
        """
        self._set_layer(layer, new_data, features)

    def layer_data(
        self,
        layer: str = "data",
        cells: str | list[str] | None = None,
        features: str | list[str] | None = None,
    ):
        mat = self._get_layer(layer)
        if features is not None or cells is not None:
            if not self.has_layer(layer):
                raise KeyError(f"Layer {layer!r} is empty in this assay.")
            # Rows are looked up in the layer's own names: scale_data holds only
            # the scaled features, so the assay's full list named another gene's
            # row, or none, for most of them.
            row_idx = (
                _positions(features, self.features(layer), "feature", layer)
                if features is not None
                else slice(None)
            )
            col_idx = (
                _positions(cells, self._cell_names, "cell", layer)
                if cells is not None
                else slice(None)
            )
            mat = mat[row_idx, :][:, col_idx] if isinstance(row_idx, list) else mat[row_idx, col_idx]
        return mat

    def has_layer(self, layer: str) -> bool:
        """Whether the slot holds a matrix. An assay made from ``data`` alone has no
        ``counts``; one subset to no cells still has its slots, 0 columns wide."""
        mat = self._get_layer(layer)
        return not is_matrix_empty(mat) or (
            layer in ("counts", "data")
            and mat.shape == (len(self._feature_names), len(self._cell_names)))

    def _get_layer(self, layer: str):
        layers = {"counts": self.counts, "data": self.data, "scale_data": self.scale_data}
        # The v3 layer is `scale_data`; `scale.data` is the v5 name, and Seurat's.
        layer = "scale_data" if layer == "scale.data" else layer
        if layer not in layers:
            raise KeyError(
                f"Layer '{layer}' not found. Choose from {list(layers)} "
                f"('scale.data' is read as 'scale_data')."
            )
        return layers[layer]

    def _set_layer(self, layer: str, value,
                   features: str | list[str] | None = None) -> None:
        self._get_layer(layer)  # stops for a layer this class does not have
        table = isinstance(value, pd.DataFrame)
        if table:
            value, rows, _ = frame_by_name(
                value, self._feature_names if features is None else None, self._cell_names)
            features = rows if features is None else features
        value = without_repeats(value)
        n_features, n_cells = len(self._feature_names), len(self._cell_names)
        if not is_matrix_empty(value) and (np.shape(value)[1] != n_cells or (
                layer in ("counts", "data") and np.shape(value)[0] != n_features)):
            raise ValueError(
                f"The new {layer!r} is {np.shape(value)[0]} x {np.shape(value)[1]}, but the assay "
                f"has {n_features} features and {n_cells} cells.")
        if layer == "counts":
            warn_if_not_finite(value, layer, table)
            self.counts = value
        elif layer == "data":
            self.data = value
        else:
            self.scale_data = np.asarray(value)
            # Relabel with the new matrix, never leave the old names behind: a
            # stale label list is worse than none, because every reader trusts it.
            self._scaled_features = self._resolve_scaled_features(features)

    # ------------------------------------------------------------------
    # Variable features
    # ------------------------------------------------------------------

    @property
    def variable_features(self) -> list[str]:
        return list(self.var_features)

    @variable_features.setter
    def variable_features(self, value: list[str]) -> None:
        self.var_features = known_features(value, self._feature_names)

    # ------------------------------------------------------------------
    # Calc nCount / nFeature
    # ------------------------------------------------------------------

    def calc_n(self) -> pd.DataFrame:
        mat = self.counts if not is_matrix_empty(self.counts) else self.data
        ncount, nfeature = calc_n(mat)
        return pd.DataFrame(
            {"nCount": ncount, "nFeature": nfeature},
            index=self._cell_names,
        )

    # ------------------------------------------------------------------
    # Cell renaming
    # ------------------------------------------------------------------

    def rename_cells(self, new_names: list[str] | Mapping[str, str]) -> "Assay":
        """A copy with ``new_names[i]`` for the i-th cell, sharing nothing with this one.

        ``new_names`` may be a mapping ``{old: new}`` instead, which leaves the
        cells it does not name as they are.
        """
        new_names = new_cell_names(self._cell_names, new_names)
        obj = self._copy()
        obj.counts = detached(self.counts)
        # An assay that was never normalized has its counts as `data`.
        obj.data = obj.counts if self.data is self.counts else detached(self.data)
        obj._cell_names = new_names
        return obj

    def _copy(self) -> "Assay":
        return Assay(
            counts=self.counts,
            data=self.data,
            scale_data=self.scale_data.copy() if self.scale_data is not None else None,
            scaled_features=list(self._scaled_features),
            feature_names=list(self._feature_names),
            cell_names=list(self._cell_names),
            assay_orig=self.assay_orig,
            var_features=list(self.var_features),
            meta_features=self.meta_features.copy(),
            misc=detached(self.misc),
            key=self._key,
        )

    # ------------------------------------------------------------------
    # Subsetting
    # ------------------------------------------------------------------

    def subset(
        self,
        cells: str | list[str] | None = None,
        features: str | list[str] | None = None,
    ) -> "Assay":
        """Restrict the assay to ``cells`` and/or ``features``, in the order given.

        Every slot follows that order together, so the result is consistent
        whichever order it is. Seurat's ``subset.Assay`` keeps the assay's own cell
        order (and the requested feature order); :meth:`Truecell.subset` hands the
        cells over in object order already, so the two agree through the object.
        As there, a name the assay lacks is left out; asking only for such names is
        an error.
        """
        col_idx = (
            list(range(len(self._cell_names))) if cells is None
            else _positions(_held(cells, self._cell_names, "cells"),
                            self._cell_names, "cell", "counts")
        )
        row_idx = (
            list(range(len(self._feature_names))) if features is None
            else _positions(_held(features, self._feature_names, "features"),
                            self._feature_names, "feature", "counts")
        )

        def _sub(mat):
            # An assay without features still has a column per cell to drop.
            if mat is None or mat.shape != (len(self._feature_names), len(self._cell_names)):
                return mat
            return mat[row_idx, :][:, col_idx]

        new_features = [self._feature_names[i] for i in row_idx]
        new_cells = [self._cell_names[i] for i in col_idx]
        new_meta = self.meta_features.iloc[row_idx].copy()
        new_var = [f for f in self.var_features if f in set(new_features)]

        # Subset scale_data by *name*, not by the assay's row indices: it holds
        # its own subset of features, so `row_idx` addresses a different matrix.
        # Dropping the layer whenever it was not full-height — which is what
        # stood here, and which is every assay ScaleData has touched — silently
        # cost the subset its scaled values.
        sd = self.scale_data
        if is_matrix_empty(sd):
            new_sd = empty_dense(0, len(new_cells))
            new_scaled = []
        else:
            # In the new assay's order, as every slot is.
            row_of = {f: i for i, f in enumerate(self._scaled_features)}
            sd_rows = [row_of[f] for f in new_features if f in row_of]
            new_sd = sd[sd_rows, :][:, col_idx]
            new_scaled = [self._scaled_features[i] for i in sd_rows]

        return Assay(
            counts=_sub(self.counts),
            data=_sub(self.data),
            scale_data=new_sd,
            scaled_features=new_scaled,
            feature_names=new_features,
            cell_names=new_cells,
            assay_orig=self.assay_orig,
            var_features=new_var,
            meta_features=new_meta,
            misc=detached(self.misc),
            key=self._key,
        )

    # ------------------------------------------------------------------
    # Merge
    # ------------------------------------------------------------------

    def merge(
        self,
        y: Union["Assay", list["Assay"]],
        add_cell_ids: Optional[list[str]] = None,
        cell_maps: Optional[list[dict[str, str]]] = None,
    ) -> "Assay":
        """The assays side by side: the union of features, 0 where an assay
        lacks one, as Seurat's ``merge.Assay``, and 0 in ``counts`` or ``data``
        for an assay without that slot. As in Seurat, the merge of two or
        more v3 assays has no ``scale_data``, no variable features and no
        feature metadata, and an assay merged with none keeps all of them.
        ``add_cell_ids`` prefixes each assay's cells; ``cell_maps`` (one
        ``{old: new}`` per assay) renames them instead."""
        from .assay5 import _rows_placed

        others = [y] if isinstance(y, Assay) else y
        all_assays = [self] + others

        add_cell_ids = [add_cell_ids] if isinstance(add_cell_ids, str) else add_cell_ids
        if add_cell_ids is not None and len(add_cell_ids) != len(all_assays):
            raise ValueError("add_cell_ids must have one entry per assay.")
        if cell_maps is not None and len(cell_maps) != len(all_assays):
            raise ValueError("cell_maps must have one entry per assay.")
        new_cell_names: list[str] = []
        for idx, assay in enumerate(all_assays):
            if cell_maps is not None:
                new_cell_names.extend(cell_maps[idx].get(c, c) for c in assay._cell_names)
            elif add_cell_ids is not None:
                new_cell_names.extend(f"{add_cell_ids[idx]}_{c}" for c in assay._cell_names)
            else:
                new_cell_names.extend(assay._cell_names)

        if not others:
            return self.rename_cells(new_cell_names)
        features = list(dict.fromkeys(f for a in all_assays for f in a._feature_names))

        def _stack_layer(layer_name):
            mats = []
            for a in all_assays:
                m = a.counts if layer_name == "counts" else a.data
                # Not "is it empty": a subset may leave an assay no cells, or no
                # features, and its matrices are then empty but not missing.
                shape = len(a._feature_names), len(a._cell_names)
                if m is None or m.shape != shape:
                    m = empty_sparse(*shape)
                mats.append(_rows_placed(m, list(a._feature_names), features))
            if any(sp.issparse(m) for m in mats):
                return sp.hstack([m if sp.issparse(m) else sp.csc_matrix(m) for m in mats],
                                 format="csc")
            return np.hstack(mats)

        merged = Assay(
            counts=_stack_layer("counts"),
            data=_stack_layer("data"),
            feature_names=features,
            cell_names=new_cell_names,
            key=self._key,
        )
        return merged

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
        n_feat = len(self._feature_names)
        n_cells = len(self._cell_names)
        var = len(self.var_features)
        return (
            f"Assay (v3) with {n_feat} features and {n_cells} cells\n"
            f"  Key: {self._key!r}\n"
            f"  Variable features: {var}\n"
            f"  Layers: counts, data, scale_data"
        )


# ------------------------------------------------------------------
# Factory
# ------------------------------------------------------------------

def _positions(names: str | list[str], within: list[str], kind: str, layer: str) -> list[int]:
    """Positions of ``names`` in ``within``; a name not there is an error.
    Repeated names give repeated positions, in the order asked. A string is one name."""
    names = name_list(names)
    where: dict[str, int] = {}
    for i, n in enumerate(within):
        where.setdefault(n, i)
    missing = [n for n in names if n not in where]
    if missing:
        raise KeyError(
            f"{len(missing)} {kind}(s) not in layer {layer!r}, e.g. {missing[:3]}."
        )
    return [where[n] for n in names]


def _held(names: str | list[str], within: list[str], kind: str) -> list[str]:
    """The ``names`` that are in ``within``, for ``subset``: SeuratObject leaves out
    a name the assay lacks, and stops when it lacks all of them. A string is one name."""
    names = name_list(names)
    known = set(within)
    held = list(dict.fromkeys(n for n in names if n in known))
    if names and not held:
        raise KeyError(f"None of the {kind} provided found in this assay, e.g. {names[:3]}.")
    return held


def create_assay_object(
    counts=None,
    data=None,
    min_cells: int = 0,
    min_features: int = 0,
    feature_names: Optional[list[str]] = None,
    cell_names: Optional[list[str]] = None,
    key: str = "",
) -> Assay:
    """Create an Assay, optionally filtering by min_cells / min_features.

    The thresholds apply to ``counts`` only: with ``data`` alone every cell and
    gene is kept, with a warning, as Seurat's ``CreateAssayObject(data=)`` does.
    (``create_assay5_object`` filters ``data`` too, as ``CreateAssay5Object``.)

    Give one of the two. Both raises, as in Seurat, since a v3 assay made from
    counts takes them as its ``data``: create it from ``counts``, then
    ``assay.set_assay_data("data", data)``.

    Without a ``key`` the assay gets one from its name when it is stored in an object.
    """
    if counts is not None and data is not None:
        raise ValueError(
            "Either 'counts' or 'data' must be missing; both cannot be provided. Create "
            "the assay from counts, then assay.set_assay_data('data', data), or use "
            "create_assay5_object, which holds both."
        )
    matrix = counts if counts is not None else data

    if matrix is None:
        raise ValueError("Provide at least one of 'counts' or 'data'.")
    feature_names, cell_names = frame_names(matrix, feature_names, cell_names)

    if sp.issparse(matrix):
        mat_csc = without_repeats(matrix.tocsc())
    else:
        mat_csc = sp.csc_matrix(numbers(matrix))
    warn_if_not_finite(mat_csc, "counts" if counts is not None else "data",
                       isinstance(matrix, pd.DataFrame))

    n_features, n_cells = mat_csc.shape

    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(n_features)]
    else:
        # Only names the caller supplied are rewritten. The generated fallback
        # above is internal and has no Seurat counterpart, so mangling it to
        # `feature-0` would be a change Seurat never makes.
        feature_names = sanitize_feature_names(feature_names)
    if cell_names is None:
        cell_names = [f"cell_{i}" for i in range(n_cells)]

    if counts is None and (min_cells != 0 or min_features != 0):
        warnings.warn("No filtering performed if passing to data rather than counts",
                      UserWarning, stacklevel=2)
        min_cells = min_features = 0

    # Cells first, by min_features, then features by min_cells over the cells
    # that are left, in Seurat's order. Both count entries > 0, as
    # `CreateAssayObject`'s `colSums(counts > 0)` and `rowSums(counts > 0)` do:
    # a stored zero is not a detected feature.
    if min_features > 0:
        feat_counts_per_cell = count_detected(mat_csc, margin=2)
        keep_cell = np.where(feat_counts_per_cell >= min_features)[0]
        mat_csc = mat_csc[:, keep_cell]
        cell_names = [cell_names[i] for i in keep_cell]

    if min_cells > 0:
        cell_counts_per_feature = count_detected(mat_csc, margin=1)
        keep_feat = np.where(cell_counts_per_feature >= min_cells)[0]
        mat_csc = mat_csc[keep_feat, :]
        feature_names = [feature_names[i] for i in keep_feat]

    if counts is not None:
        return Assay(counts=mat_csc, feature_names=feature_names, cell_names=cell_names, key=key)
    return Assay(data=mat_csc, feature_names=feature_names, cell_names=cell_names, key=key)
