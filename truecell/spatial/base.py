from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Optional

import pandas as pd

from .._utils import detached, names_chosen
from ..mixins import KeyMixin


class SpatialImage(KeyMixin, ABC):
    """Abstract base class for all spatial image objects.

    Mirrors R's SpatialImage virtual class from spatial.R.
    Subclasses must implement: cells, dim, get_tissue_coordinates,
    rename_cells, subset.

    Slots
    -----
    - ``assay`` (str) — associated assay name
    - ``misc`` (dict) — miscellaneous storage
    - ``_key`` (str) — inherited from KeyMixin
    """

    __slots__ = ("assay", "misc", "_key")

    def __init__(
        self,
        assay: str = "",
        key: str = "image_",
        misc: Optional[dict] = None,
    ) -> None:
        self.assay = assay
        self._key = key
        self.misc = misc or {}

    # ------------------------------------------------------------------
    # Abstract methods — subclasses MUST implement these
    # ------------------------------------------------------------------

    @abstractmethod
    def cells(self) -> list[str]:
        ...

    @abstractmethod
    def dim(self) -> tuple[int, int]:
        ...

    @abstractmethod
    def get_tissue_coordinates(
        self,
        cells: str | list[str] | None = None,
    ) -> pd.DataFrame:
        ...

    @abstractmethod
    def rename_cells(self, new_names: list[str] | Mapping[str, str]) -> "SpatialImage":
        ...

    @abstractmethod
    def subset(self, cells: str | list[str]) -> "SpatialImage":
        ...

    # ------------------------------------------------------------------
    # Provided methods — subclasses MAY override
    # ------------------------------------------------------------------

    def all_cells(self) -> list[str]:
        """Every cell the image holds, the names ``rename_cells`` takes.

        The same as :meth:`cells` here; an :class:`FOV` holds cells in each of
        its boundaries, as Seurat's ``Cells(fov, boundary = NA)``.
        """
        return self.cells()

    def default_assay(self) -> str:
        return self.assay

    def set_default_assay(self, value: str) -> None:
        self.assay = value

    def get_image(self):
        return None

    def is_global(self) -> bool:
        return True

    def radius(self) -> Optional[float]:
        return None

    def theta(self) -> Optional[float]:
        return None

    def __getitem__(self, cells):
        """The part of the image with these cells: names, a boolean for each, or a slice."""
        chosen = names_chosen(cells, self.all_cells(), "cell")
        return detached(self) if chosen is None else self.subset(chosen)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}\n"
            f"  Cells: {len(self.cells())}  Key: {self._key!r}  Assay: {self.assay!r}"
        )
