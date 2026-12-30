from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Optional, Sequence, Union

import pandas as pd

from .._utils import detached, name_list, new_cell_names
from ..io import _make_unique
from .base import SpatialImage
from .centroids import Centroids, create_centroids
from .molecules import Molecules, create_molecules
from .segmentation import Segmentation, create_segmentation

BoundaryType = Union[Centroids, Segmentation]


def _centroids_of(image) -> Centroids | None:
    """The Centroids that place an image's cells, or None when nothing does.

    An FOV's own centroids win, the default boundary before the others. Failing
    those, the centroids of its segmentation, as SeuratObject derives them. The
    default boundary's own coordinates will not do: a segmentation's are the corners
    of the polygons, several to a cell.
    """
    if isinstance(image, FOV):
        default = image.default_boundary()
        ordered = sorted(image.boundaries.items(), key=lambda item: item[0] != default)
        boundaries = [boundary for _, boundary in ordered]
    else:
        boundaries = [image]
    for boundary in boundaries:
        if isinstance(boundary, Centroids):
            return boundary
    for boundary in boundaries:
        if isinstance(boundary, Segmentation):
            return boundary.as_centroids()
    return None


def _in_box(coords: pd.DataFrame, x_range, y_range) -> pd.Series:
    """Which rows lie in the box, its edges included."""
    return coords["x"].between(*x_range) & coords["y"].between(*y_range)


class FOV(SpatialImage):
    """Field of view — modern container for spatially-resolved single-cell coordinates.

    Mirrors R's FOV class from fov.R.
    Can hold multiple segmentation boundaries (Centroids, Segmentation) and
    molecule-level FISH data (Molecules).

    Slots
    -----
    - ``molecules`` (dict[str, Molecules])
    - ``boundaries`` (dict[str, BoundaryType])
    - ``coords_x_orientation`` (str) — which axis x maps to in visualisation
    """

    __slots__ = (
        "molecules",
        "boundaries",
        "coords_x_orientation",
        "_default_boundary",
        "assay",
        "misc",
        "_key",
    )

    def __init__(
        self,
        boundaries: Optional[dict[str, BoundaryType]] = None,
        molecules: Optional[dict[str, Molecules]] = None,
        coords_x_orientation: str = "horizontal",
        assay: str = "",
        key: str = "fov_",
        misc: Optional[dict] = None,
    ) -> None:
        super().__init__(assay=assay, key=key, misc=misc)
        self.boundaries: dict[str, BoundaryType] = boundaries or {}
        self.molecules: dict[str, Molecules] = molecules or {}
        self.coords_x_orientation = coords_x_orientation
        # Default boundary is first entry by insertion order
        self._default_boundary: Optional[str] = (
            next(iter(self.boundaries)) if self.boundaries else None
        )

    # ------------------------------------------------------------------
    # SpatialImage interface
    # ------------------------------------------------------------------

    def cells(self) -> list[str]:
        if self._default_boundary and self._default_boundary in self.boundaries:
            return self.boundaries[self._default_boundary].cells()
        # Fall back to union of all boundaries
        seen: set[str] = set()
        result = []
        for b in self.boundaries.values():
            for c in b.cells():
                if c not in seen:
                    seen.add(c)
                    result.append(c)
        return result

    def dim(self) -> tuple[int, int]:
        return (len(self.cells()), 2)

    def get_tissue_coordinates(
        self,
        cells: str | list[str] | None = None,
        boundary: Optional[str] = None,
    ) -> pd.DataFrame:
        """Coordinates of a boundary, the default one unless ``boundary`` names another.

        ``boundary`` may name a set of molecules too, as Seurat's ``which`` may. A name
        the image does not have is a ``KeyError``, and so is one in ``cells`` that no
        boundary has. A cell of the image with no polygon, or no molecule, has no rows
        there.
        """
        if boundary not in (None, *self.boundaries, *self.molecules):
            raise KeyError(f"Boundary {boundary!r} not found. This image has "
                           f"{[*self.boundaries, *self.molecules]}.")
        bname = boundary or self._default_boundary
        if cells is not None and self.boundaries:
            known = set(self.all_cells())
            unknown = [c for c in dict.fromkeys(name_list(cells)) if c not in known]
            if unknown:
                raise KeyError(f"This image has no cell {', '.join(map(repr, unknown[:3]))}.")
        if boundary is not None and boundary not in self.boundaries:
            return self.molecules[boundary].get_tissue_coordinates(cells=cells)
        if bname and bname in self.boundaries:
            return self.boundaries[bname].get_tissue_coordinates(cells=cells)
        return pd.DataFrame(columns=["x", "y", "cell"])

    def all_cells(self) -> list[str]:
        """The cells of every boundary, the default boundary's first.

        Seurat's ``Cells(fov, boundary = NA)``: a segmentation may hold cells
        the centroids do not.
        """
        order = list(self.boundaries)
        if self._default_boundary in self.boundaries:
            order.remove(self._default_boundary)
            order.insert(0, self._default_boundary)
        seen: set[str] = set()
        result = []
        for key in order:
            for c in self.boundaries[key].cells():
                if c not in seen:
                    seen.add(c)
                    result.append(c)
        return result

    def rename_cells(self, new_names: list[str] | Mapping[str, str]) -> "FOV":
        """A copy with ``new_names[i]`` for the i-th of :meth:`all_cells`, or renamed
        by a mapping ``{old: new}``.

        Every boundary, and the molecules assigned to those cells, take the new
        names, as Seurat's ``RenameCells`` renames ``Cells(fov, boundary = NA)``.
        A repeated new name is made unique as it is there, by R's
        ``make.unique``: ``a``, ``a.1``, ``a.2``. The copy shares nothing with
        this FOV.
        """
        old_names = self.all_cells()
        new_names = new_cell_names(old_names, new_names)
        mapping = dict(zip(old_names, _make_unique(new_names)))
        new_boundaries = {
            k: b.rename_cells([mapping.get(c, c) for c in b.cells()])
            for k, b in self.boundaries.items()
        }
        new_molecules = {
            k: m.rename_cells([mapping.get(c, c) for c in m.cells()])
            if m.cells()
            else detached(m)
            for k, m in self.molecules.items()
        }
        out = self._like(new_boundaries, new_molecules)
        out.misc = detached(self.misc)
        return out

    def subset(self, cells: str | list[str]) -> "FOV":
        new_boundaries = {k: b.subset(cells) for k, b in self.boundaries.items()}
        new_molecules = {k: m.subset(cells) for k, m in self.molecules.items()}
        return self._like(new_boundaries, new_molecules)

    def _like(
        self,
        boundaries: dict[str, BoundaryType],
        molecules: dict[str, Molecules],
    ) -> FOV:
        """A FOV with this one's settings and default boundary, and new contents.

        Seurat's ``RenameCells`` and ``subset`` change the boundaries in place,
        so ``DefaultBoundary`` (the first boundary) stays as it was.
        """
        out = FOV(
            boundaries=boundaries,
            molecules=molecules,
            coords_x_orientation=self.coords_x_orientation,
            assay=self.assay,
            key=self._key,
            misc=detached(self.misc),
        )
        if self._default_boundary in boundaries:
            out._default_boundary = self._default_boundary
        return out

    # ------------------------------------------------------------------
    # Boundary / molecule accessors
    # ------------------------------------------------------------------

    def get_boundaries(self, boundary: Optional[str] = None) -> Union[dict, BoundaryType]:
        if boundary is not None:
            return self.boundaries[boundary]
        return dict(self.boundaries)

    def default_boundary(self) -> Optional[str]:
        return self._default_boundary

    def set_default_boundary(self, value: str) -> None:
        if value not in self.boundaries:
            raise KeyError(f"Boundary '{value}' not found.")
        self._default_boundary = value

    def get_molecules(self, molecule: Optional[str] = None) -> Union[dict, Molecules]:
        if molecule is not None:
            return self.molecules[molecule]
        return dict(self.molecules)

    # ------------------------------------------------------------------
    # Crop / overlay
    # ------------------------------------------------------------------

    def crop(
        self,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
    ) -> "FOV":
        """The part of the FOV in a box, its edges included.

        A cell is kept when its centroid or any part of its polygon is in the box, and it is
        kept whole. A molecule is kept when it is there itself, whichever
        cell it was assigned to, as Seurat's ``Crop`` keeps it.

        The ranges are those of ``get_tissue_coordinates()``, Seurat's
        ``Crop(coords = "tissue")``. Its default, ``coords = "plot"``, swaps x and y.
        """
        all_cells: set[str] = set()
        for b in self.boundaries.values():
            if isinstance(b, Segmentation):
                all_cells.update(b._meets_box(x_range, y_range))
            else:
                coords = b.get_tissue_coordinates()
                all_cells.update(coords.index[_in_box(coords, x_range, y_range)])
        out = self.subset(list(all_cells))
        out.molecules = {
            k: Molecules(coords=m._coords[_in_box(m._coords, x_range, y_range)],
                         assay=m.assay, key=m._key, misc=detached(m.misc))
            for k, m in self.molecules.items()
        }
        return out

    def overlay(self, query: FOV | Segmentation) -> list[str]:
        """The cells of this FOV whose centroids fall within ``query``.

        A :class:`Segmentation` stands for its polygons: a cell is in when its centroid
        is inside one of them or on its edge. To select by a region drawn on the tissue,
        pass ``create_segmentation`` of its corners. A :class:`FOV` stands for the box
        around all its boundaries, as in Seurat's ``Overlay(fov, fov)``; pass
        ``query["segmentation"]`` for its polygons.
        """
        points = _centroids_of(self)
        if points is None:
            return []
        coords = points.get_tissue_coordinates()
        if isinstance(query, Segmentation):
            return list(coords.index[query._contains(coords[["x", "y"]].to_numpy(dtype=float))])
        frames = [b.get_tissue_coordinates() for b in query.boundaries.values()] \
            if isinstance(query, FOV) else [query.get_tissue_coordinates()]
        corners = pd.concat(frames) if frames else pd.DataFrame(columns=["x", "y"])
        if corners.empty:
            return []
        box = [(corners[axis].min(), corners[axis].max()) for axis in ("x", "y")]
        return list(coords.index[_in_box(coords, *box)])

    # ------------------------------------------------------------------
    # Operators
    # ------------------------------------------------------------------

    def __getitem__(self, key: str):
        if key in self.boundaries:
            return self.boundaries[key]
        if key in self.molecules:
            return self.molecules[key]
        raise KeyError(f"'{key}' not found in boundaries or molecules.")

    def __repr__(self) -> str:
        n = len(self.cells())
        bounds = list(self.boundaries)
        mols = list(self.molecules)
        return (
            f"FOV: {n} cells  Key: {self._key!r}  Assay: {self.assay!r}\n"
            f"  Boundaries: {bounds}\n"
            f"  Molecules:  {mols}"
        )


# ------------------------------------------------------------------
# Factory
# ------------------------------------------------------------------

def create_fov(
    coords: pd.DataFrame,
    type_: str = "centroids",
    nsides: int = 0,
    radius: Optional[float] = None,
    theta: Optional[float] = None,
    assay: str = "",
    key: str = "fov_",
) -> FOV:
    """Create an FOV from a coordinate DataFrame.

    type_ : 'centroids' | 'segmentation' | 'molecules'
    """
    boundary: BoundaryType
    if type_ == "centroids":
        boundary = create_centroids(coords, nsides=nsides, radius=radius, theta=theta, assay=assay)
        return FOV(boundaries={"centroids": boundary}, assay=assay, key=key)
    elif type_ == "segmentation":
        boundary = create_segmentation(coords, assay=assay)
        return FOV(boundaries={"segmentation": boundary}, assay=assay, key=key)
    elif type_ == "molecules":
        mol = create_molecules(coords, assay=assay)
        return FOV(molecules={"molecules": mol}, assay=assay, key=key)
    else:
        raise ValueError(f"Unknown type_ '{type_}'. Choose centroids, segmentation, or molecules.")


def create_fovs(
    coords: pd.DataFrame,
    fov: Optional[Union[str, "pd.Series", Sequence]] = None,
    assay: str = "",
    default_name: str = "fov",
) -> dict[str, FOV]:
    """Build a ``{name: FOV}`` dict of centroid FOVs from a coordinate frame.

    ``coords`` must have columns ``x, y, cell``. When ``fov`` is given (a column
    name in ``coords`` or a per-row array of labels) the cells are split into one
    FOV per distinct label — matching a multi-FOV Xenium/CosMx run. The FOVs come
    in order of first appearance, or in category order when the labels are
    categorical, which is how ``as_anndata`` records the order of the images.
    Otherwise a single FOV named ``default_name`` is returned. A space in a label
    becomes ``_`` in the FOV's name, and two labels that give one name raise
    ``ValueError``. A cell with no label is in no FOV, and a warning counts those.

    Shared by the spatial loaders and ``from_anndata`` so both build identical,
    accessor-ready ``seurat.images`` structures.
    """
    coords = coords.copy()
    for col in ("x", "y", "cell"):
        if col not in coords.columns:
            raise ValueError(f"coords must have a '{col}' column.")

    if fov is None:
        return {default_name: create_fov(coords, type_="centroids", assay=assay,
                                         key=f"{default_name}_")}

    if isinstance(fov, str):
        if fov not in coords.columns:
            raise ValueError(f"fov column '{fov}' not in coords.")
        series = coords[fov]
    else:
        series = pd.Series(fov)
        if len(series) != len(coords):
            raise ValueError("fov label length must match number of rows in coords.")
    unlabelled = series.isna().to_numpy()
    if unlabelled.any():
        warnings.warn(f"{int(unlabelled.sum())} cells have no fov label and are in no image.",
                      UserWarning, stacklevel=2)
        coords, series = coords[~unlabelled], series[~unlabelled]
    labels = series.astype(str).to_numpy()
    names = list(pd.unique(labels))
    if isinstance(series.dtype, pd.CategoricalDtype):
        present = set(names)
        ordered = [c for c in series.cat.categories.astype(str) if c in present]
        names = ordered + [n for n in names if n not in set(ordered)]

    images: dict[str, FOV] = {}
    label_of: dict[str, str] = {}
    for name in names:
        sub = coords.loc[labels == name, ["x", "y", "cell"]]
        safe = str(name).replace(" ", "_")
        if safe in label_of:
            raise ValueError(f"The fov labels {label_of[safe]!r} and {name!r} would both name "
                             f"the image {safe!r}; rename one of them.")
        label_of[safe] = name
        images[safe] = create_fov(sub, type_="centroids", assay=assay, key=f"{safe}_")
    return images
