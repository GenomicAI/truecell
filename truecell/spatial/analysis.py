"""Spatial neighbourhood analysis — the FNN / spatial-stats layer.

Mirrors the spatial-analysis idioms a Seurat user reaches for:

  get_tissue_coordinates   GetTissueCoordinates (object-level, all images)
  spatial_knn              FNN::get.knn / get.knnx  (low-level KD-tree)
  nearest_neighbor_distance per-cell distance to nearest cell of a group
  local_neighborhood       per-cell composition of the k nearest neighbours
  build_niche_assay        Seurat v5 BuildNicheAssay (niche clustering)

Coordinates are each image's centroids, one point per cell, so anything with
populated ``seurat.images`` works — including objects built by ``from_anndata`` on
a spatial ``obsm``.
"""
from __future__ import annotations

import warnings
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .._utils import ident_name, named_values
from .centroids import Centroids
from .fov import _centroids_of


# ---------------------------------------------------------------------------
# Coordinate access
# ---------------------------------------------------------------------------

def _image_names(seurat, image: Optional[Union[str, Sequence[str]]]) -> list[str]:
    if not getattr(seurat, "images", None):
        raise ValueError(
            "Object has no spatial images. Populate `seurat.images` (e.g. via a "
            "spatial loader or from_anndata with an obsm spatial key)."
        )
    if image is None:
        return list(seurat.images)
    if isinstance(image, str):
        return [image]
    return list(image)


def _centroid_coordinates(seurat, name: str) -> pd.DataFrame:
    """One point per cell of an image: its centroids, whichever boundary is the default.

    An image of polygons alone gives their centroids.
    """
    image = seurat.images[name]
    points = _centroids_of(image)
    return (image if points is None else points).get_tissue_coordinates()


def get_tissue_coordinates(
    seurat,
    image: Optional[Union[str, Sequence[str]]] = None,
) -> pd.DataFrame:
    """Return centroid coordinates for the object, concatenated across images.

    Mirrors object-level ``GetTissueCoordinates``. Returns a DataFrame with
    columns ``x, y, cell, image`` (one row per cell per image), whichever boundary is
    the image's default. For the corners of the polygons call the image's own
    ``get_tissue_coordinates`` with ``segmentation`` its default boundary.
    """
    frames = []
    for nm in _image_names(seurat, image):
        coords = _centroid_coordinates(seurat, nm)
        c = coords.copy()
        c["cell"] = list(coords.index)
        c["image"] = nm
        frames.append(c.reset_index(drop=True))
    if not frames:
        return pd.DataFrame(columns=["x", "y", "cell", "image"])
    return pd.concat(frames, ignore_index=True)[["x", "y", "cell", "image"]]


# ---------------------------------------------------------------------------
# Low-level KD-tree KNN  (FNN::get.knn / get.knnx)
# ---------------------------------------------------------------------------

def spatial_knn(
    coords: np.ndarray,
    k: int = 10,
    query: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """k-nearest-neighbour distances and indices on a set of coordinates.

    Mirrors ``FNN::get.knn`` (``query=None``, self excluded but for ties, see below) and
    ``FNN::get.knnx`` (``query`` given, searched against ``coords``).

    Returns ``(distances, indices)`` each shape ``(n_query, k)``; indices point
    into ``coords``.

    As in ``FNN::get.knn``, the first of the ``k + 1`` nearest is what is left out, so a
    cell at the same place as another may be in its own row.
    :func:`local_neighborhood` never counts the cell itself.
    """
    coords = np.asarray(coords, dtype=float)
    tree = cKDTree(coords)
    if query is None:
        d, i = tree.query(coords, k=min(k + 1, len(coords)))
        d = np.atleast_2d(d)
        i = np.atleast_2d(i)
        return d[:, 1:], i[:, 1:]           # drop self
    query = np.asarray(query, dtype=float)
    d, i = tree.query(query, k=k)
    if d.ndim == 1:                          # k == 1 → make 2-D (n_query, 1)
        d = d[:, None]
        i = i[:, None]
    return d, i


# ---------------------------------------------------------------------------
# Nearest-neighbour distance between groups
# ---------------------------------------------------------------------------

def _label_column(seurat, group_by: str) -> pd.Series:
    """The column as text, its numbers named as R names them (``1`` for 1.0)."""
    column = seurat.meta_data[group_by]
    return column.astype(str).where(column.isna(), named_values(column))


def _check_label(labels: pd.Series, group_by: str, name: str) -> None:
    present = sorted(labels.dropna().unique())
    if name not in present:
        raise ValueError(f"No cell has {group_by} {name!r}. Present: {present}.")


def nearest_neighbor_distance(
    seurat,
    group_by: str,
    reference,
    target=None,
    image: Optional[Union[str, Sequence[str]]] = None,
) -> pd.DataFrame:
    """Distance from each ``reference`` cell to the nearest ``target`` cell.

    Computed per image (so distances never cross FOVs), then concatenated.
    If ``target`` is None it defaults to ``reference`` (nearest same-type cell,
    self excluded) — this is the mast-to-nearest-mast idiom.

    An image whose ``reference`` cells have no ``target`` cell to measure to is left
    out, with a warning. A label no cell has raises ``ValueError``.

    Returns a DataFrame: ``cell, image, reference, target, distance``.
    """
    reference = ident_name(reference)
    target = reference if target is None else ident_name(target)
    labels = _label_column(seurat, group_by)
    same = target == reference
    for name in dict.fromkeys((reference, target)):
        _check_label(labels, group_by, name)
    out, skipped = [], []
    for nm in _image_names(seurat, image):
        coords = _centroid_coordinates(seurat, nm)
        cells = list(coords.index)
        lab = labels.reindex(cells).astype(str).to_numpy()
        xy = coords[["x", "y"]].to_numpy(dtype=float)
        ref_mask = lab == reference
        tgt_mask = lab == target
        if ref_mask.sum() == 0:
            continue
        if tgt_mask.sum() < (2 if same else 1):
            skipped.append(nm)
            continue
        tree = cKDTree(xy[tgt_mask])
        if same:
            dist = tree.query(xy[ref_mask], k=2)[0][:, 1]
        else:
            dist = tree.query(xy[ref_mask], k=1)[0]
            dist = np.atleast_1d(dist)
        out.append(pd.DataFrame({
            "cell": [c for c, m in zip(cells, ref_mask) if m],
            "image": nm, "reference": reference,
            "target": target, "distance": dist,
        }))
    if skipped:
        warnings.warn(f"Images {skipped} have {reference!r} cells and no "
                      f"{'other' if same else repr(target)} cell to measure to; they are left out.",
                      UserWarning, stacklevel=2)
    if not out:
        return pd.DataFrame(columns=["cell", "image", "reference", "target", "distance"])
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------
# Local neighbourhood composition
# ---------------------------------------------------------------------------

def local_neighborhood(
    seurat,
    group_by: str,
    reference=None,
    k: int = 10,
    image: Optional[Union[str, Sequence[str]]] = None,
) -> pd.DataFrame:
    """Composition of each cell's ``k`` nearest neighbours (self excluded).

    For every ``reference`` cell (all cells if ``reference`` is None) returns
    the count and proportion of each ``group_by`` category among its k spatial
    neighbours. Columns: ``cell, image, n_<group>…, prop_<group>…``.

    ``prop_<reference>`` is the "local density" of that type; the ``n_<group>``
    columns are the raw neighbourhood composition.

    A cell is never its own neighbour, also where cells share coordinates. An image
    with fewer than ``k + 1`` cells is left out, with a warning. A ``reference`` no
    cell has raises ``ValueError``, and so does a ``k`` that is not a whole number or is
    below 1.
    """
    if k < 1 or k != int(k):
        raise ValueError(f"k must be a whole number of at least 1, got {k}.")
    k = int(k)
    labels = _label_column(seurat, group_by)
    groups = sorted(labels.dropna().unique())
    if reference is not None:
        reference = ident_name(reference)
        _check_label(labels, group_by, reference)
    out, skipped = [], []
    for nm in _image_names(seurat, image):
        coords = _centroid_coordinates(seurat, nm)
        cells = list(coords.index)
        lab = labels.reindex(cells).astype(str).to_numpy()
        xy = coords[["x", "y"]].to_numpy(dtype=float)
        ref_idx = (np.arange(len(cells)) if reference is None
                   else np.where(lab == reference)[0])
        if ref_idx.size == 0:
            continue
        if len(cells) < k + 1:
            skipped.append(nm)
            continue
        _, idx = cKDTree(xy).query(xy[ref_idx], k=k + 1)
        # Cells at the same place are all at distance 0 and come back in any order, so
        # the cell itself is looked for, not taken to be the first. When more than k + 1
        # share its place it may not be among them: the last goes.
        drop = idx == ref_idx[:, None]
        drop[~drop.any(axis=1), -1] = True
        neigh = lab[idx[~drop].reshape(len(ref_idx), k)]
        df = pd.DataFrame({"cell": [cells[j] for j in ref_idx], "image": nm})
        for g in groups:
            df[f"n_{g}"] = (neigh == g).sum(axis=1)
        tot = df[[f"n_{g}" for g in groups]].sum(axis=1).replace(0, np.nan)
        for g in groups:
            df[f"prop_{g}"] = df[f"n_{g}"] / tot
        out.append(df)
    if skipped:
        warnings.warn(f"Images {skipped} have fewer than k + 1 = {k + 1} cells and are left out.",
                      UserWarning, stacklevel=2)
    if not out:
        return pd.DataFrame(columns=["cell", "image"])
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------
# Niche assay  (Seurat v5 BuildNicheAssay)
# ---------------------------------------------------------------------------

def _neighbourhood_counts(
    seurat, group_by: str, image: str | Sequence[str] | None, k: int
) -> tuple[np.ndarray, list[str], list[str]]:
    """``(groups x cells counts, groups, cells)`` of BuildNicheAssay's ``sum.mtx``."""
    from ..object_helpers import _as_r_text, _meta_column

    column = _meta_column(seurat, group_by)
    position = {c: i for i, c in enumerate(seurat.meta_data.index)}
    rows, neighbours, imaged = [], [], 0            # rows and neighbours index the object's cells
    for nm in _image_names(seurat, image):
        boundaries = getattr(seurat.images[nm], "boundaries", None)
        if boundaries and not any(isinstance(b, Centroids) for b in boundaries.values()):
            raise ValueError(f"Image {nm!r} has no centroids, which the neighbourhoods are built "
                             "from; `Segmentation.as_centroids()` makes them.")
        coords = _centroid_coordinates(seurat, nm)
        unknown = [c for c in coords.index if c not in position]
        if unknown:
            raise ValueError(f"Image {nm!r} holds cells the object lacks, such as {unknown[0]!r}.")
        at = np.array([position[c] for c in coords.index], dtype=int)
        n, within = len(at), k
        if n < k:
            within = n - 1
            warnings.warn(
                f"k={k} is larger than the {n} cells of image {nm!r}; using {within}, as Seurat does.",
                UserWarning, stacklevel=3,
            )
        if within < 1:
            raise ValueError(f"Image {nm!r} has too few cells for a neighbourhood.")
        xy = coords[["x", "y"]].to_numpy(dtype=float)
        found = at[spatial_knn(xy, k=within, query=xy)[1]]        # the cell itself included
        rows.append(np.repeat(at, within))
        neighbours.append(found.ravel())
        imaged += n
    row, neighbour = np.concatenate(rows), np.concatenate(neighbours)
    held = np.unique(row)                           # in the object's order, as Seurat stores them
    if imaged > len(held):
        raise ValueError("A cell is in more than one image: name the one to use with `image=`.")

    # R's sort(unique(labels)): the levels of a factor in their order, numbers by
    # value, text by code point. A cell without a label belongs to no group.
    if isinstance(column.dtype, pd.CategoricalDtype):
        level = column.cat.codes.to_numpy()                       # -1 for a missing value
        labels = _as_r_text(pd.Series(column.cat.categories))
    else:
        values = pd.Series(column.dropna().unique(), dtype=column.dtype)
        numeric = pd.api.types.is_numeric_dtype(column.dtype)
        values = values.sort_values(key=None if numeric else lambda v: v.astype(str))
        labels = _as_r_text(values)
        level = pd.Index(labels).get_indexer(pd.Index(_as_r_text(column), dtype=object))
    used = np.unique(level[held])
    used = used[used >= 0]
    if used.size == 0:
        raise ValueError(f"No cell of the image has a value in {group_by!r}.")
    groups = [str(labels[i]) for i in used]
    if "" in groups:
        raise ValueError(f"{group_by!r} has an empty label, which cannot name a feature.")
    code = np.where(np.isin(level, used), np.searchsorted(used, level), -1)

    grouped = code[neighbour] >= 0
    counts = np.zeros((len(groups), len(position)))
    np.add.at(counts, (code[neighbour[grouped]], row[grouped]), 1.0)
    return counts[:, held], groups, [str(seurat.meta_data.index[i]) for i in held]


def build_niche_assay(
    seurat,
    group_by: str,
    image: Optional[Union[str, Sequence[str]]] = None,
    k: int = 20,
    niches: int = 4,
    assay_name: str = "niche",
    cluster: bool = True,
    seed: int = 0,
    cluster_name: str = "niches",
) -> "object":
    """Build a neighbourhood-composition assay and cluster cells into niches.

    Mirrors Seurat v5's ``BuildNicheAssay``. Each cell is described by how many of
    its ``k`` nearest cells, itself among them, belong to each ``group_by`` category.
    Those counts are the new assay's ``counts`` and ``data``; ``scale_data`` scales
    each category to mean 0 and SD 1, and k-means (30 starts) clusters the scaled
    values. The object is changed in place and returned:

    * ``assays[assay_name]`` is added, and **becomes the active assay**, as in Seurat.
      Set ``seurat.active_assay`` back before plotting a gene.
    * ``meta_data`` gains ``nCount_<assay>``, ``nFeature_<assay>`` and
      ``cluster_name``, whole numbers from 1. Cells outside the images get a missing
      value.

    A cell without a ``group_by`` value is counted in no category, so the cells around
    it have fewer than ``k`` neighbours in the assay; it is placed in a niche itself.

    Parameters
    ----------
    group_by     : metadata column of cell labels, such as cell types.
    image        : image(s) to use (default: all; Seurat takes one ``fov``). Neighbours
                   are found within an image, and the images are scaled and clustered
                   together.
    k            : cells in a neighbourhood, the cell itself included
                   (``neighbors.k``).
    niches       : number of niches (``niches.k``).
    assay_name   : name of the new assay (``assay``).
    cluster      : False stops after scaling, without the niches.
    seed         : seeds k-means.
    cluster_name : metadata column for the niches (``cluster.name``).

    Notes
    -----
    k-means starts at random in both tools, so the niches' numbers differ from R's,
    and with many niches so can a few cells' membership.
    Seurat finds neighbours with annoy, which is approximate; the search here is exact.
    Where several cells are equally far away, as on a Visium grid, which of them
    count among the ``k`` is arbitrary in both.
    """
    from ..assay5 import create_assay5_object
    from ..preprocessing import scale_data

    counts, groups, cells = _neighbourhood_counts(seurat, group_by, image, k)
    distinct = np.unique(counts, axis=1).shape[1]
    if cluster and niches > distinct:
        raise ValueError(f"niches={niches} is more than the {distinct} distinct neighbourhoods.")
    mat = sp.csc_matrix(counts)
    assay = create_assay5_object(
        counts=mat, feature_names=groups, cell_names=cells,
    )
    assay.set_layer_data("data", mat, cell_names=cells, feature_names=assay.features())
    seurat.assays[assay_name] = assay
    seurat.active_assay = assay_name
    index = seurat.meta_data.index
    for name, values in assay.calc_n().items():
        seurat.meta_data[f"{name}_{assay_name}"] = values.reindex(index).to_numpy()
    scale_data(seurat, assay=assay_name)

    if cluster:
        try:
            from sklearn.cluster import KMeans
        except ImportError as e:  # pragma: no cover
            raise ImportError("scikit-learn is required for niche clustering "
                              "(pip install 'truecell[analysis]').") from e
        profiles = assay.layer_data("scale.data").toarray().T
        km = KMeans(n_clusters=niches, random_state=seed, n_init=30).fit(profiles)
        niche = pd.Series(km.labels_ + 1, index=cells, dtype="Int64").reindex(index)
        seurat.meta_data[cluster_name] = (
            niche if niche.isna().any() else niche.astype(np.int64)).array
    return seurat
