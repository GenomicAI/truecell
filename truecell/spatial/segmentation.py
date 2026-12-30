from __future__ import annotations

from collections.abc import Mapping
from typing import Optional

import numpy as np
import pandas as pd

from .._utils import detached, name_list, new_cell_names
from ..io import _make_unique
from .base import SpatialImage
from .centroids import Centroids


def _close_rings(coords: pd.DataFrame) -> pd.DataFrame:
    """Repeat each cell's first vertex at the end of its ring, as R does.

    ``CreateSegmentation`` stores closed rings — a square arrives as four
    vertices and comes back as five. That is the ``sf``/GEOS convention R
    inherits, and it is not decoration: code that reads the vertex list to
    measure a perimeter, or to draw an outline without asking matplotlib to close
    it, is off by one edge on an open ring.

    Already-closed rings are left alone, so this is idempotent.
    """
    if coords.empty:
        return coords
    out = []
    for _, ring in coords.groupby("cell", sort=False):
        first, last = ring.iloc[0], ring.iloc[-1]
        if len(ring) > 2 and (first["x"], first["y"]) != (last["x"], last["y"]):
            ring = pd.concat([ring, ring.iloc[[0]]], ignore_index=False)
        out.append(ring)
    return pd.concat(out) if out else coords


def _ring_centroids(coords: pd.DataFrame) -> pd.DataFrame:
    """Each cell's ring centroid, one row per cell in order of first appearance.

    The area centroid, summed over a fan of triangles on the ring's first vertex in
    vertex order: the label point sp gives a polygon, and so the point SeuratObject's
    ``as(segmentation, "Centroids")`` returns. It is not the mean of the vertices,
    which extra vertices along one edge would pull towards that edge.

    A ring with no area (collinear, or fewer than three vertices) sums to 0/0, and its
    first vertex stands in, as it does in sp.
    """
    if coords.empty:
        return pd.DataFrame({"x": np.array([], dtype=float), "y": np.array([], dtype=float),
                             "cell": np.array([], dtype=object)})
    codes, cells = pd.factorize(coords["cell"].to_numpy())
    order = np.argsort(codes, kind="stable")      # each ring contiguous, vertices in order
    codes = codes[order]
    x = coords["x"].to_numpy(dtype=float)[order]
    y = coords["y"].to_numpy(dtype=float)[order]
    n_rows, n_cells = len(codes), len(cells)

    starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
    first = np.repeat(starts, np.diff(np.r_[starts, n_rows]))
    # Triangle (P0, Pj, Pj+1) for every vertex j after the first that has a successor.
    j = np.flatnonzero((np.arange(n_rows) != first) & np.r_[codes[1:] == codes[:-1], False])
    x0, y0 = x[first[j]], y[first[j]]
    area = (x[j] - x0) * (y[j + 1] - y0) - (x[j + 1] - x0) * (y[j] - y0)
    # bincount adds in row order, so each sum runs in the ring's own vertex order.
    total = np.bincount(codes[j], weights=area, minlength=n_cells)
    sum_x = np.bincount(codes[j], weights=area * (x0 + x[j] + x[j + 1]), minlength=n_cells)
    sum_y = np.bincount(codes[j], weights=area * (y0 + y[j] + y[j + 1]), minlength=n_cells)
    with np.errstate(divide="ignore", invalid="ignore"):
        cx = sum_x / (3 * total)
        cy = sum_y / (3 * total)
    flat = ~(np.isfinite(cx) & np.isfinite(cy))
    cx[flat] = x[starts[flat]]
    cy[flat] = y[starts[flat]]
    return pd.DataFrame({"x": cx, "y": cy, "cell": cells})


def _distance_to_segment(xy: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance of each point to the segment from ``a`` to ``b``, or to ``a`` when equal."""
    along = b - a
    length2 = float(along @ along)
    t = np.clip((xy - a) @ along / length2, 0, 1) if length2 > 0 else np.zeros(len(xy))
    return np.hypot(*(xy - a - t[:, None] * along).T)


def _douglas_peucker(xy: np.ndarray, tol: float) -> np.ndarray:
    """Which vertices of a closed ring Douglas and Peucker (1973) keep, as a mask.

    A run of vertices is replaced by the segment between its ends when none is further
    than ``tol`` from it; otherwise the furthest is kept, and the two runs it makes are
    looked at in turn. The ring's ends are one point, so its first split is at the vertex
    furthest from there. At least a triangle is kept: with fewer corners a cell has no area.
    """
    keep = np.zeros(len(xy), dtype=bool)
    keep[[0, -1]] = True
    runs = [(0, len(xy) - 1)]
    while runs:
        start, end = runs.pop()
        if end - start < 2:
            continue
        away = _distance_to_segment(xy[start + 1:end], xy[start], xy[end])
        furthest = start + 1 + int(np.argmax(away))
        if away[furthest - start - 1] > tol:
            keep[furthest] = True
            runs += [(start, furthest), (furthest, end)]
    while keep.sum() < 4:                           # a triangle, its first corner repeated
        corners = xy[keep]
        away = _distance_to_segment(xy, corners[0], corners[-2])
        away[keep] = -1.0
        keep[int(np.argmax(away))] = True
    return keep


def _inside_ring(xy: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Which points are inside a closed ring or on its edge, by ray casting.

    A ray from the point towards larger x crosses the outline an odd number of times
    when the point is inside. An edge counts from its lower end to just below its upper
    one, so a ray through a corner is not counted twice.
    """
    block = max(1, 2_000_000 // len(ring))                  # points at a time, to bound the memory
    if len(xy) > block:
        return np.concatenate([_inside_ring(xy[i:i + block], ring)
                               for i in range(0, len(xy), block)])
    x, y = xy[:, :1], xy[:, 1:]
    (x0, y0), (x1, y1) = ring[:-1].T, ring[1:].T
    side = (x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)      # which side of each edge
    crossed = ((y0 <= y) != (y1 <= y)) & ((side > 0) == (y1 > y0))
    on_edge = ((side == 0) & (x >= np.minimum(x0, x1)) & (x <= np.maximum(x0, x1))
               & (y >= np.minimum(y0, y1)) & (y <= np.maximum(y0, y1)))
    return (crossed.sum(axis=1) % 2 == 1) | on_edge.any(axis=1)


class Segmentation(SpatialImage):
    """Cell boundary polygon coordinates.

    Mirrors R's Segmentation class from segmentation.R.
    Each cell may have multiple (x, y) polygon vertices.

    Slots
    -----
    - ``_coords`` (pd.DataFrame) — columns: x, y, cell   (multiple rows per cell)
    """

    __slots__ = ("_coords", "assay", "misc", "_key")

    def __init__(
        self,
        coords: pd.DataFrame,
        assay: str = "",
        key: str = "segmentation_",
        misc: Optional[dict] = None,
    ) -> None:
        super().__init__(assay=assay, key=key, misc=misc)
        for col in ("x", "y", "cell"):
            if col not in coords.columns:
                raise ValueError(f"coords must have a '{col}' column.")
        self._coords = _close_rings(coords[["x", "y", "cell"]].copy())

    # ------------------------------------------------------------------
    # SpatialImage interface
    # ------------------------------------------------------------------

    def cells(self) -> list[str]:
        return list(self._coords["cell"].unique())

    def dim(self) -> tuple[int, int]:
        return (self._coords["cell"].nunique(), 2)

    def get_tissue_coordinates(
        self,
        cells: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """The corners of every cell, or of those in ``cells`` that have a polygon."""
        df = self._coords.set_index("cell")[["x", "y"]]
        if cells is not None:
            df = df.loc[df.index.isin(name_list(cells))]
        df = df.copy()
        df["cell"] = df.index.to_numpy()      # as Seurat returns it; see Centroids
        return df

    def rename_cells(self, new_names: list[str] | Mapping[str, str]) -> "Segmentation":
        old_names = self.cells()
        new_names = new_cell_names(old_names, new_names)
        mapping = dict(zip(old_names, _make_unique(new_names)))  # as Seurat's RenameCells
        new_coords = self._coords.copy()
        new_coords["cell"] = new_coords["cell"].map(mapping)
        return Segmentation(
            coords=new_coords,
            assay=self.assay,
            key=self._key,
            misc=detached(self.misc),
        )

    def subset(self, cells: str | list[str]) -> "Segmentation":
        mask = self._coords["cell"].isin(name_list(cells))
        return Segmentation(
            coords=self._coords[mask].copy(),
            assay=self.assay,
            key=self._key,
            misc=detached(self.misc),
        )

    def as_centroids(self) -> Centroids:
        """One point per cell, where SeuratObject puts it.

        Mirrors ``as(segmentation, "Centroids")``: the area centroid of each cell's
        ring, or its first vertex when the ring has no area. The radius is left to
        ``.AutoRadius``, as ``CreateCentroids`` leaves it.

        Checked against SeuratObject 5.4.0 on 40 random polygons, where it agrees to
        5.2e-16 relative, and exactly on rings with no area. The last bits differ
        because CRAN's arm64 build fuses multiply-adds, which truecell's plain IEEE
        arithmetic does not.
        """
        return Centroids(coords=_ring_centroids(self._coords), assay=self.assay,
                         misc=detached(self.misc))

    def _meets_box(self, x_range, y_range) -> list[str]:
        """The cells whose polygon has a point in the box, its edges included.

        That is a corner in the box, an outline that crosses it, or a polygon around it.
        """
        codes, cells = pd.factorize(self._coords["cell"].to_numpy())
        order = np.argsort(codes, kind="stable")          # each ring in one piece
        codes = codes[order]
        xy = self._coords[["x", "y"]].to_numpy(dtype=float)[order]
        low, high = np.array([x_range, y_range], dtype=float).T
        met = np.zeros(len(cells), dtype=bool)
        met[codes[((xy >= low) & (xy <= high)).all(axis=1)]] = True

        # The part of each edge between the box's sides, one axis after the other
        # (Liang and Barsky 1984): an edge with any part left crosses the box.
        edge = np.flatnonzero(codes[1:] == codes[:-1])
        start, along = xy[edge], xy[edge + 1] - xy[edge]
        with np.errstate(divide="ignore", invalid="ignore"):
            one, two = (low - start) / along, (high - start) / along
        flat = along == 0
        level = flat & (start >= low) & (start <= high)    # runs along this axis's strip
        enter = np.where(flat, np.where(level, 0.0, np.inf), np.minimum(one, two)).max(axis=1)
        leave = np.where(flat, np.where(level, 1.0, -np.inf), np.maximum(one, two)).min(axis=1)
        met[codes[edge[np.maximum(enter, 0) <= np.minimum(leave, 1)]]] = True

        # No edge in the box: the polygon is away from it, or all around it.
        rows = pd.Series(np.arange(len(codes))).groupby(codes).indices if len(codes) else {}
        ends = pd.DataFrame(xy).groupby(codes).agg(["min", "max"]).to_numpy() if len(codes) \
            else np.empty((0, 4))
        around = ~met & (ends[:, [0, 2]] <= low).all(axis=1) & (ends[:, [1, 3]] >= high).all(axis=1)
        for cell in np.flatnonzero(around):
            met[cell] = _inside_ring(low[None], xy[rows[cell]])[0]
        return list(cells[met])

    def _contains(self, xy: np.ndarray) -> np.ndarray:
        """Which points are in any of the polygons, their edges included."""
        found = np.zeros(len(xy), dtype=bool)
        outline = self._coords[["x", "y"]].to_numpy(dtype=float)
        for rows in self._coords.groupby("cell", sort=False).indices.values():
            ring = outline[rows]
            near = ~found & ((xy >= ring.min(axis=0)) & (xy <= ring.max(axis=0))).all(axis=1)
            if near.any():
                found[near] = _inside_ring(xy[near], ring)
        return found

    # ------------------------------------------------------------------
    # Simplify polygons
    # ------------------------------------------------------------------

    def simplify(self, tol: float = 0.5) -> "Segmentation":
        """Outlines with fewer vertices, none of those left out further than ``tol``
        from the new outline.

        The Douglas–Peucker algorithm, on each cell's polygon by itself. ``tol`` is in
        the units of the coordinates. A cell keeps at least three corners, however
        large ``tol`` is. Neighbours that shared an edge may overlap or part by up to
        ``tol``.
        """
        xy = self._coords[["x", "y"]].to_numpy(dtype=float)
        keep = np.ones(len(xy), dtype=bool)
        for rows in self._coords.groupby("cell", sort=False).indices.values():
            if len(rows) > 4:                       # more than a closed triangle
                keep[rows] = _douglas_peucker(xy[rows], tol)
        return Segmentation(
            coords=self._coords[keep].reset_index(drop=True),
            assay=self.assay,
            key=self._key,
            misc=detached(self.misc),
        )


def create_segmentation(
    coords: pd.DataFrame,
    assay: str = "",
    key: str = "segmentation_",
) -> Segmentation:
    return Segmentation(coords=coords, assay=assay, key=key)
