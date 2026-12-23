from __future__ import annotations

from collections.abc import Mapping
from typing import Optional

import numpy as np
import pandas as pd

from ._keys import free_key
from ._sparse import empty_dense, is_matrix_empty
from ._utils import detached, name_list, names_chosen, new_cell_names
from .jackstraw import JackStrawData
from .mixins import KeyMixin


class DimReduc(KeyMixin):
    """Stores a dimensionality reduction (PCA, UMAP, tSNE, …).

    Mirrors R's DimReduc class from dimreduc.R.

    Slots
    -----
    - ``cell_embeddings`` (np.ndarray) — (n_cells × n_dims), required
    - ``feature_loadings`` (np.ndarray) — (n_features × n_dims), 0×0 when there are none
    - ``feature_loadings_projected`` (np.ndarray) — projected loadings, 0×0 likewise
    - ``assay_used`` (str) — source assay name
    - ``global_`` (bool) — if True, persists when assay is removed
    - ``stdev`` (np.ndarray) — per-dimension std devs
    - ``jackstraw`` (JackStrawData)
    - ``misc`` (dict)
    - ``_key`` (str) — prefix, e.g. "PC_"
    """

    __slots__ = (
        "cell_embeddings",
        "feature_loadings",
        "feature_loadings_projected",
        "assay_used",
        "global_",
        "stdev",
        "jackstraw",
        "misc",
        "_key",
        "_cell_names",
        "_feature_names",
        "_feature_names_projected",
    )

    def __init__(
        self,
        cell_embeddings: np.ndarray,
        cell_names: list[str],
        feature_loadings: Optional[np.ndarray] = None,
        feature_names: Optional[list[str]] = None,
        feature_loadings_projected: Optional[np.ndarray] = None,
        feature_names_projected: Optional[list[str]] = None,
        assay_used: str = "",
        global_: bool = False,
        stdev: Optional[np.ndarray] = None,
        jackstraw: Optional[JackStrawData] = None,
        misc: Optional[dict] = None,
        key: str = "PC_",
    ) -> None:
        self._key = key
        self.cell_embeddings = np.asarray(cell_embeddings)
        self._cell_names = name_list(cell_names)

        if len(self._cell_names) != self.cell_embeddings.shape[0]:
            raise ValueError(
                f"cell_names length {len(self._cell_names)} != "
                f"cell_embeddings rows {self.cell_embeddings.shape[0]}."
            )

        # A reduction without loadings has a 0×0 matrix, R's `new("matrix")`.
        if feature_loadings is not None:
            self.feature_loadings = np.asarray(feature_loadings)
        else:
            self.feature_loadings = empty_dense()

        self._feature_names = name_list(feature_names) if feature_names else []

        if feature_loadings_projected is not None:
            self.feature_loadings_projected = np.asarray(feature_loadings_projected)
        else:
            self.feature_loadings_projected = empty_dense()

        # Projected loadings are a *separate* feature axis, not the same one.
        # `ProjectDim` scores every gene in the assay, where the unprojected
        # loadings cover only the features the reduction was computed on, so the
        # two lists legitimately differ in both length and order.
        self._feature_names_projected = (
            name_list(feature_names_projected) if feature_names_projected else []
        )

        self.assay_used = assay_used
        self.global_ = global_
        self.stdev = np.asarray(stdev) if stdev is not None else np.array([])
        self.jackstraw = jackstraw if jackstraw is not None else JackStrawData()
        self.misc = misc or {}

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def embeddings(self) -> np.ndarray:
        return self.cell_embeddings

    def _use_projected(self, projected: bool | None) -> bool:
        """R's ``projected %||% Projected(object)``: ``None`` asks the reduction."""
        if projected is None:
            return not is_matrix_empty(self.feature_loadings_projected)
        return bool(projected)

    def loadings(self, projected: bool | None = False) -> np.ndarray:
        """The loadings, or the projected ones; 0×0 when the reduction has none.

        As in ``Loadings.DimReduc``, ``projected=None`` returns the projected
        loadings when the reduction has them, and the others when it does not.
        """
        if self._use_projected(projected):
            return self.feature_loadings_projected
        return self.feature_loadings

    def set_loadings(self, value: np.ndarray | pd.DataFrame, projected: bool = True,
                     feature_names: Optional[list[str]] = None) -> None:
        """Set one loadings matrix, the projected one by default, as ``Loadings<-`` does.

        ``loadings()`` reads the other one by default, also as in Seurat: pass
        ``projected=False`` to replace what it returns.

        A row of an R matrix carries its feature's name. Here the names are
        ``feature_names``, or the index of a data frame. Without either, the names
        that side already has are kept if there are as many of them as rows, and
        ``features`` returns ``[]`` for it if there are not.
        """
        if feature_names is None and isinstance(value, pd.DataFrame):
            feature_names = [str(name) for name in value.index]
        elif isinstance(feature_names, str):
            feature_names = [feature_names]
        value = np.asarray(value)
        if value.ndim != 2 or value.shape[1] != self.cell_embeddings.shape[1]:
            raise ValueError(
                f"loadings of shape {value.shape} for a reduction of "
                f"{self.cell_embeddings.shape[1]} dimensions: they need one column for each.")
        if feature_names is not None and len(feature_names) != value.shape[0]:
            raise ValueError(f"{len(feature_names)} feature_names for {value.shape[0]} loadings rows.")
        if feature_names is None:
            kept = self._feature_names_projected if projected else self._feature_names
            feature_names = kept if len(kept) == value.shape[0] else []
        if projected:
            self.feature_loadings_projected = value
            self._feature_names_projected = list(feature_names)
        else:
            self.feature_loadings = value
            self._feature_names = list(feature_names)

    def cells(self) -> list[str]:
        return list(self._cell_names)

    def features(self, projected: bool | None = None) -> list[str]:
        """Feature names for the requested loadings matrix.

        Mirrors ``Features.DimReduc``, which returns
        ``rownames(Loadings(object, projected = projected))`` and ``NULL`` when
        that matrix is empty. Its default, ``None`` here, is the projected matrix
        when the reduction has one, where ``loadings`` defaults to the other: pass
        ``projected=False`` for the names of ``loadings()``. So this reports the
        features of the matrix you asked for, and ``[]`` when there is none — previously it returned the
        unprojected names either way, which on a reduction with no projected
        loadings claimed N features for a 0-row matrix.
        """
        if self._use_projected(projected):
            if self.feature_loadings_projected.shape[0] == 0:
                return []
            return list(self._feature_names_projected)
        if self.feature_loadings.shape[0] == 0:
            return []
        return list(self._feature_names)

    def default_assay(self) -> str:
        return self.assay_used

    def set_default_assay(self, value: str) -> None:
        self.assay_used = value

    def is_global(self) -> bool:
        return self.global_

    # ------------------------------------------------------------------
    # Cell renaming
    # ------------------------------------------------------------------

    def rename_cells(self, new_names: list[str] | Mapping[str, str]) -> "DimReduc":
        """A copy with ``new_names[i]`` for the i-th cell, or renamed by ``{old: new}``.

        It shares nothing mutable with this one but a fitted UMAP model, which is only read.
        """
        new_names = new_cell_names(self._cell_names, new_names)
        obj = DimReduc(
            cell_embeddings=self.cell_embeddings.copy(),
            cell_names=new_names,
            feature_loadings=self.feature_loadings.copy(),
            feature_names=list(self._feature_names),
            feature_loadings_projected=self.feature_loadings_projected.copy(),
            feature_names_projected=list(self._feature_names_projected),
            assay_used=self.assay_used,
            global_=self.global_,
            stdev=self.stdev.copy(),
            jackstraw=detached(self.jackstraw),
            misc=detached(self.misc),
            key=self._key,
        )
        return obj

    # ------------------------------------------------------------------
    # Subsetting
    # ------------------------------------------------------------------

    def _lacks_loadings_for(self, features: set[str]) -> bool:
        """Whether Seurat's ``subset(features = )`` removes this reduction: it has
        loadings, and they, or the projected ones beside them, are for none of ``features``."""
        # `features` and not the names stored: a UMAP names its dimensions there.
        own, projected = self.features(projected=False), self.features(projected=True)
        return bool(own) and (features.isdisjoint(own) or (
            bool(projected) and features.isdisjoint(projected)))

    def subset(
        self,
        cells: str | list[str] | None = None,
        dims: Optional[list[int]] = None,
        features: str | list[str] | None = None,
    ) -> "DimReduc":
        """Restrict the embedding to ``cells`` (in the order given) and ``dims``,
        and the loadings to ``features``.

        The loadings keep their own order, as in Seurat. ``ValueError`` is raised when
        there are loadings and none of ``features`` is in them. A reduction without
        loadings, or with only projected ones, is never refused.

        Rows follow ``cells`` exactly, which ``integrate_layers`` relies on to put
        a corrected embedding back into object order. Seurat's ``subset.DimReduc``
        keeps the reduction's own order instead; :meth:`Truecell.subset` passes
        cells in object order already, so the two agree through the object.
        """
        if cells is not None:
            cells = name_list(cells)
            position = {c: i for i, c in enumerate(self._cell_names)}
            missing = [c for c in cells if c not in position]
            if missing:
                raise ValueError(
                    f"{len(missing)} cell(s) not in this reduction: {missing[:5]}"
                )
            # One lookup per cell; `list.index` per cell was quadratic.
            cell_idx = [position[c] for c in cells]
        else:
            cell_idx = list(range(len(self._cell_names)))
        dim_idx = dims if dims is not None else list(range(self.cell_embeddings.shape[1]))

        new_emb = self.cell_embeddings[np.ix_(cell_idx, dim_idx)]
        wanted = None if features is None else set(name_list(features))
        if wanted is not None and self._lacks_loadings_for(wanted):
            raise ValueError("Cannot find features provided: this reduction has loadings "
                             "for none of them")

        def restricted(loadings: np.ndarray, names: list[str]) -> tuple[np.ndarray, list[str]]:
            if loadings.shape[0] == 0:
                return loadings.copy(), list(names)
            # Loadings set without names cannot be matched to a feature.
            if wanted is None or len(names) != loadings.shape[0]:
                return loadings[:, dim_idx], list(names)
            rows = [i for i, name in enumerate(names) if name in wanted]
            return loadings[np.ix_(rows, dim_idx)], [names[i] for i in rows]

        new_load, load_names = restricted(self.feature_loadings, self._feature_names)
        new_proj, proj_names = restricted(self.feature_loadings_projected,
                                          self._feature_names_projected)
        new_stdev = self.stdev[dim_idx] if self.stdev.size > 0 else self.stdev

        return DimReduc(
            cell_embeddings=new_emb,
            cell_names=[self._cell_names[i] for i in cell_idx],
            feature_loadings=new_load,
            feature_names=load_names,
            feature_loadings_projected=new_proj,
            feature_names_projected=proj_names,
            assay_used=self.assay_used,
            global_=self.global_,
            stdev=new_stdev,
            misc=detached(self.misc),
            key=self._key,
        )

    # ------------------------------------------------------------------
    # Operators
    # ------------------------------------------------------------------

    def __getitem__(self, key):
        """The reduction of some cells: names, a boolean for each, or a slice of positions."""
        if isinstance(key, tuple):
            raise TypeError("A reduction is indexed by cells alone; subset(dims=) takes dimensions.")
        return self.subset(cells=names_chosen(key, self._cell_names, "cell"))

    def __repr__(self) -> str:
        n_cells = len(self._cell_names)
        n_dims = self.cell_embeddings.shape[1] if self.cell_embeddings.ndim == 2 else 0
        return (
            f"DimReduc: {n_cells} cells × {n_dims} dimensions\n"
            f"  Key: {self._key!r}  Assay: {self.assay_used!r}  Global: {self.global_}"
        )


def store_reduction(obj, name: str, reduction: DimReduc) -> DimReduc:
    """``obj[[name]] <- reduction``: a key another reduction or assay has is changed.

    ``fetch_data("PC_1")`` finds a column by its key, so two of one key hide each
    other. As in SeuratObject, the later one gets a key made from its name, with a
    warning (:func:`~truecell._keys.free_key`).
    """
    old = reduction.key
    taken = [held.key for kind in (obj.assays, obj.reductions)
             for other, held in kind.items() if not (kind is obj.reductions and other == name)]
    key = free_key(old, name, taken) if old else old
    if key != old:
        reduction._key = key
        # Some reductions name their dimensions here, not features.
        dims = [f"{old}{i + 1}" for i in range(reduction.cell_embeddings.shape[1])]
        if reduction._feature_names == dims:
            reduction._feature_names = [key + d[len(old):] for d in dims]
    obj.reductions[name] = reduction
    return reduction
