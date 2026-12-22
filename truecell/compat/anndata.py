"""AnnData ↔ Truecell conversion helpers.

Requires: pip install "truecell[anndata]"
"""
from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .._layers import by_cell_name, in_order, layer_names

if TYPE_CHECKING:
    # `truecell.truecell` pulls in the assay and reduction stack, which this module
    # is itself imported from — hence the deferred import inside `from_anndata`.
    # Annotation-only, so the return type resolves without reinstating the cycle.
    from ..truecell import Truecell

_INSTALL = 'anndata is required. Install with: pip install "truecell[anndata]"'


def as_anndata(
    seurat,
    assay: Optional[str] = None,
    spatial_key: str = "spatial",
    fov_key: str = "fov",
):
    """Convert a Truecell object to anndata.AnnData.

    Mapping
    -------
    active_assay counts/data layer → adata.X  (+ adata.layers for extras)
    meta_data                       → adata.obs
    idents                          → adata.obs["ident"], a categorical in level order
    assay.meta_features / meta_data → adata.var
    reductions["pca"].embeddings    → adata.obsm["X_pca"]
    reductions["pca"].loadings      → adata.varm["PCs"]
    graphs                          → adata.obsp
    misc                            → adata.uns
    images                          → adata.obsm[spatial_key], adata.obs[fov_key],
                                      adata.uns[spatial_key]

    Space goes where Scanpy and Squidpy look for it, and where ``from_anndata``
    reads it back:

    - ``obsm[spatial_key]`` holds each cell's (x, y), row for row with ``obs_names``,
      from the first image that places the cell: its ``Centroids`` point, or, in an
      image with no centroids, the centroid of its ``Segmentation`` ring
      (:meth:`~truecell.spatial.segmentation.Segmentation.as_centroids`). A cell no
      image places is NaN. Visium spots stay in full-resolution pixels, column
      first, the order ``scanpy.read_visium`` writes.
    - ``obs[fov_key]`` names the image each cell came from, as a categorical in the
      order of ``seurat.images``. A ``meta_data`` column already under that name is
      written the same way when it names the images, as a platform's own FOV column
      does, and kept as it is, with a warning, when it does not.
    - ``uns[spatial_key][name]`` holds each ``VisiumV2``'s tissue image, under its
      resolution, and its scale factors, under ``scalefactors_json.json``'s keys.

    AnnData has nowhere to put cell polygons or molecules, so those stay behind, as
    does a second image of cells another image already placed, such as a crop.

    An AnnData layer is as wide as ``var``, so a layer with fewer features than the
    assay also stays behind, with a warning. That is ``scale.data`` after
    ``scale_data()``'s default, which scales only the variable features; scaling every
    feature first, ``scale_data(obj, features=obj.feature_names())``, keeps it.
    """
    try:
        import anndata
    except ImportError:
        raise ImportError(_INSTALL) from None

    from ..assay5 import StdAssay
    from ..truecell import Truecell

    if not isinstance(seurat, Truecell):
        raise TypeError(f"Expected Truecell, got {type(seurat).__name__}.")

    assay_name = assay or seurat.active_assay
    assay_obj = seurat.assays.get(assay_name)
    if assay_obj is None:
        raise KeyError(f"Assay '{assay_name}' not found.")

    cells = seurat.cell_names()

    # ---- X ----
    if isinstance(assay_obj, StdAssay):
        # An AnnData layer covers every cell, so split layers go over joined.
        assay_obj = assay_obj.join_layers()
        default_layer = assay_obj.default_layer
        X = assay_obj.layers.get(default_layer) if default_layer else None
        extra_layers = {
            k: v for k, v in assay_obj.layers.items() if k != default_layer
        }
        var_df = assay_obj.meta_data.copy() if assay_obj.meta_data is not None else pd.DataFrame()
        feature_names = assay_obj._all_feature_names
    else:
        from .._sparse import is_matrix_empty
        X = assay_obj.data if not is_matrix_empty(assay_obj.data) else assay_obj.counts
        extra_layers = {}
        if not is_matrix_empty(assay_obj.counts):
            extra_layers["counts"] = assay_obj.counts
        if not is_matrix_empty(assay_obj.scale_data):
            extra_layers["scale_data"] = assay_obj.scale_data
        var_df = assay_obj.meta_features.copy()
        feature_names = assay_obj._feature_names

    # Row for row with obs_names and var_names: a layer may hold the cells or the
    # features in another order.
    def ordered(layer_name, mat):
        held = layer_names(assay_obj, layer_name)
        if mat.shape != (len(feature_names), len(cells)):
            return mat
        return in_order(mat, held, features=feature_names, cells=cells,
                        what=f"Layer {layer_name!r} of assay {assay_name!r}")

    if X is None:
        X = sp.csc_matrix((len(feature_names), len(cells)))
    elif isinstance(assay_obj, StdAssay):
        X = ordered(default_layer, X)
    else:
        X = ordered("data", X)

    # anndata wants obs × var (cells × features), so transpose
    X_t = X.T

    # ---- obs ----
    obs = seurat.meta_data.copy()
    # A categorical, so that the levels keep their order.
    obs["ident"] = pd.Categorical(seurat.idents)

    # ---- var ----
    var = var_df.copy()
    var.index = feature_names

    # ---- layers ----
    # An AnnData layer is as wide as `var`. scale_data() scales only the variable
    # features unless it is given others, so scale.data is usually narrower, and has
    # no place here: AnnData rejects it, and padding it would hand `from_anndata` a
    # layer of rows that were never scaled. The varm loop below guards the same
    # mismatch.
    layers_out = {}
    narrow = {}
    for layer_name, mat in extra_layers.items():
        if mat.shape[0] != len(feature_names):
            narrow[layer_name] = mat.shape[0]
            continue
        layers_out[layer_name] = ordered(layer_name, mat).T
    if narrow:
        held = ", ".join(f"{name!r} ({n} features)" for name, n in narrow.items())
        warnings.warn(
            f"as_anndata left out {held}: an AnnData layer has to be as wide as var, "
            f"which has {len(feature_names)} features. scale_data() scales only the "
            f"variable features unless it is given others, so "
            f"scale_data(obj, features=obj.feature_names()) before converting keeps "
            f"a scale.data layer.",
            stacklevel=2,
        )

    # ---- obsm ----
    # Row for row with obs_names. A reduction may hold only some of the cells (one
    # run on an assay only some cells have), or hold them in another order: its
    # rows are found by name, and a cell it lacks gets NaN, as FetchData gives NA.
    from ..truecell import _embedding_rows

    obsm = {}
    for red_name, dr in seurat.reductions.items():
        key = f"X_{red_name.lower()}"
        obsm[key] = (dr.cell_embeddings if dr.cells() == cells
                     else _embedding_rows(dr, cells))

    # ---- varm ----
    varm = {}
    for red_name, dr in seurat.reductions.items():
        if dr.feature_loadings.shape[0] == len(feature_names):
            loadings = dr.feature_loadings
            named = dr.features()
            if named and set(named) != set(feature_names):
                continue  # as many features, but another assay's
            varm[red_name.upper() + "s"] = loadings if not named else in_order(
                loadings, (named, []), features=feature_names)

    # ---- obsp ----
    obsp = {}
    for g_name, g in seurat.graphs.items():
        obsp[g_name] = _graph_by_cell(g, g_name, cells)

    # ---- uns ----
    uns = dict(seurat.misc)
    uns["project_name"] = seurat.project_name
    uns["active_assay"] = assay_name

    # ---- space ----
    xy, placed_in = _cell_positions(seurat.images, cells)
    if xy is not None:
        obsm[spatial_key] = xy
        if fov_key not in obs.columns:
            obs[fov_key] = placed_in
        elif _names_the_images(obs[fov_key], placed_in):
            obs[fov_key] = _in_image_order(obs[fov_key], placed_in.categories)
        else:
            warnings.warn(
                f"meta_data already has a {fov_key!r} column that does not name the "
                f"images, so it is kept and the image names are not written. Pass "
                f"fov_key= to write them under another column.",
                stacklevel=2,
            )
    libraries = _visium_libraries(seurat.images, uns.get(spatial_key))
    if libraries:
        uns[spatial_key] = libraries

    return anndata.AnnData(
        X=X_t,
        obs=obs,
        var=var,
        layers=layers_out,
        obsm=obsm,
        varm=varm,
        obsp=obsp,
        uns=uns,
    )


def from_anndata(
    adata,
    assay: str = "RNA",
    spatial_key: str = "spatial",
    fov_key: str = "fov",
    image_resolution: str = "lowres",
    names_field: int | str | list[int] = 1,
    names_delim: str = "_",
) -> "Truecell":
    """Convert an anndata.AnnData to a Truecell object.

    Mapping
    -------
    adata.X                   → Assay5 'counts' layer  (transposed → features × cells)
    adata.layers              → additional Assay5 layers
    adata.obs                 → seurat.meta_data
    adata.obs["ident"]        → seurat.idents
    adata.var                 → assay.meta_data
    adata.obsm["X_pca"]       → seurat.reductions["pca"].cell_embeddings
    adata.obsm[spatial_key]   → seurat.images  (Centroids/FOV, split by obs[fov_key])
    adata.uns[spatial_key]    → the tissue image and scale factors of a VisiumV2
    adata.varm["PCs"]         → seurat.reductions["pca"].feature_loadings
    adata.obsp["connectivities"] → seurat.graphs
    adata.uns                 → seurat.misc

    ``obs["ident"]``, which ``as_anndata`` writes, becomes the identities and is
    taken out of ``meta_data``, where ``group_by="ident"`` would read it in place
    of identities set later. A categorical keeps its levels in order. Without it
    the identities come from the cell names, as ``create_truecell_object`` takes
    them with ``names_field`` and ``names_delim``: ``S1_AAAC`` gives ``S1``, and
    plain barcodes give the project name. ``obs`` without an ``orig.ident`` column
    gets one from the names too.

    ``spatial_key`` (default ``"spatial"``) is treated as physical coordinates
    and reconstructed into ``seurat.images`` — NOT as a dimensional reduction —
    so ``get_tissue_coordinates`` and the spatial-analysis functions work. If
    ``obs[fov_key]`` exists it splits the cells into one image per FOV, in
    category order when the column is categorical. A cell with NaN coordinates
    stays in the object and out of the images.

    An image named after a library in ``uns[spatial_key]``, the layout
    ``scanpy.read_visium`` and ``as_anndata`` write, becomes a ``VisiumV2`` with
    that library's tissue image and scale factors. With no ``obs[fov_key]``
    column, a single library names the single image. ``image_resolution`` picks
    which of the library's images to keep, falling back to the other, as
    ``load_visium`` does. The image and scale factors leave ``misc``; anything
    else the library holds, such as Scanpy's ``metadata``, stays there.
    """
    try:
        import anndata  # noqa: F401  — probed for availability, not used here
    except ImportError:
        raise ImportError(_INSTALL) from None
    if image_resolution not in ("hires", "lowres"):
        raise ValueError(
            f"image_resolution must be 'hires' or 'lowres', got {image_resolution!r}."
        )

    from ..assay5 import Assay5
    from ..dimreduc import DimReduc
    from ..graph import Graph
    from ..truecell import Truecell, _VERSION, _idents_from_names

    cells = list(adata.obs_names)
    features = list(adata.var_names)

    # ---- Build Assay5 layers ----
    X = adata.X
    if sp.issparse(X):
        X_t = X.T.tocsc()
    else:
        X_t = np.asarray(X).T

    layers: dict = {"counts": X_t}
    for layer_name, mat in adata.layers.items():
        if layer_name is None:
            continue                     # anndata 0.13 lists X itself as layers[None]
        if sp.issparse(mat):
            layers[layer_name] = mat.T.tocsc()
        else:
            layers[layer_name] = np.asarray(mat).T

    meta_data_var = adata.var.copy() if adata.var is not None else pd.DataFrame(index=features)
    assay_obj = Assay5(
        layers=layers,
        feature_names=features,
        cell_names=cells,
        meta_data=meta_data_var,
        key=f"{assay.lower()}_",
    )

    # ---- Metadata ----
    meta_data = adata.obs.copy() if adata.obs is not None else pd.DataFrame(index=cells)

    # ---- misc ----
    misc = dict(adata.uns) if adata.uns is not None else {}
    project_name = misc.pop("project_name", "SeuratProject")

    # ---- Identities ----
    saved = pd.Categorical(meta_data.pop("ident")) if "ident" in meta_data else None
    if saved is None or "orig.ident" not in meta_data:
        from_names = _idents_from_names(cells, names_field, names_delim, project_name)
        if "orig.ident" not in meta_data:
            meta_data.insert(0, "orig.ident", from_names.copy())
    active_ident = from_names if saved is None else saved

    # ---- Spatial images (obsm[spatial_key] → Centroids/FOV, uns → VisiumV2) ----
    images: dict = {}
    if spatial_key in adata.obsm:
        images, used = _spatial_images(adata, assay, spatial_key, fov_key, image_resolution)
        if used:
            left = {}
            for name, library in misc[spatial_key].items():
                if name in used:
                    library = {k: v for k, v in library.items()
                               if k not in ("images", "scalefactors")}
                    if not library:
                        continue
                left[name] = library
            if left:
                misc[spatial_key] = left
            else:
                del misc[spatial_key]

    # ---- Reductions ----
    reductions: dict = {}
    for obsm_key, emb in adata.obsm.items():
        if obsm_key == spatial_key:
            continue                         # handled as images, not a reduction
        if obsm_key.startswith("X_"):
            red_name = obsm_key[2:]
        else:
            red_name = obsm_key

        varm_key = red_name.upper() + "s"
        loadings = adata.varm.get(varm_key) if adata.varm is not None else None

        dr = DimReduc(
            cell_embeddings=np.asarray(emb),
            cell_names=cells,
            feature_loadings=np.asarray(loadings) if loadings is not None else None,
            feature_names=features if loadings is not None else None,
            assay_used=assay,
            key=f"{red_name.upper()}_",
        )
        reductions[red_name] = dr

    # ---- Graphs ----
    graphs: dict = {}
    if adata.obsp is not None:
        for obsp_key, mat in adata.obsp.items():
            g = Graph(matrix=mat if sp.issparse(mat) else sp.csc_matrix(mat), cell_names=cells)
            graphs[obsp_key] = g

    return Truecell(
        assays={assay: assay_obj},
        meta_data=meta_data,
        active_assay=assay,
        active_ident=active_ident,
        graphs=graphs,
        reductions=reductions,
        images=images,
        project_name=project_name,
        misc=misc,
        version=_VERSION,
    )


# ---------------------------------------------------------------------------
# Space, both ways
# ---------------------------------------------------------------------------

def _graph_by_cell(graph, name: str, cells: list[str]):
    """The graph as an ``obsp`` matrix: row and column for row with ``cells``.

    A graph may hold only some of the cells (neighbours on a reduction over an
    assay only some cells have), or hold them in another order. Its entries are
    placed by cell name, and a cell it lacks gets an empty row and column.
    """
    held = list(graph.cells())
    if len(held) == len(cells) and set(held) == set(cells):
        # Every cell, perhaps in another order: put it in the object's (#250).
        return in_order(graph._matrix, (held, held), features=cells, cells=cells,
                        what=f"Graph {name!r}")
    by_cell_name(held, cells, f"as_anndata: graph {name!r}")  # foreign cells raise
    pos = {c: i for i, c in enumerate(cells)}
    at = np.fromiter((pos[c] for c in held), dtype=np.int64, count=len(held))
    m = sp.coo_matrix(graph._matrix)
    return sp.csr_matrix((m.data, (at[m.row], at[m.col])),
                         shape=(len(cells), len(cells)))


def _centroids_of(image):
    """The Centroids that place an image's cells, or None when nothing does.

    An FOV's own centroids win, the default boundary before the others. Failing
    those, the centroids of its segmentation, as SeuratObject derives them.
    """
    from ..spatial.centroids import Centroids
    from ..spatial.fov import FOV
    from ..spatial.segmentation import Segmentation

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


def _cell_positions(images: Mapping, cells: list[str]):
    """Each cell's (x, y) from the first image that places it, and that image's name.

    Returns ``(None, None)`` when no image places a cell. Integer coordinates stay
    integers when every cell is placed, as Scanpy keeps a Space Ranger 1 slide's
    pixel positions; otherwise a cell no image places is NaN.
    """
    index = pd.Index(cells)
    source = np.full(len(cells), -1, dtype=np.intp)
    names: list[str] = []
    parts = []
    for name, image in images.items():
        points = _centroids_of(image)
        if points is None:
            continue
        frame = points.get_tissue_coordinates()
        rows = index.get_indexer(frame["cell"])
        take = np.flatnonzero(rows >= 0)
        take = take[source[rows[take]] < 0]
        if len(take) == 0:
            continue
        source[rows[take]] = len(names)
        names.append(name)
        parts.append((rows[take], frame["x"].to_numpy()[take], frame["y"].to_numpy()[take]))
    if not names:
        return None, None

    dtype = np.result_type(*[values for _, x, y in parts for values in (x, y)])
    placed = source >= 0
    if not np.issubdtype(dtype, np.number) or (
            not placed.all() and not np.issubdtype(dtype, np.floating)):
        dtype = np.dtype(np.float64)
    xy = np.full((len(cells), 2), np.nan if np.issubdtype(dtype, np.floating) else 0,
                 dtype=dtype)
    for rows, x, y in parts:
        xy[rows, 0] = x
        xy[rows, 1] = y
    return xy, pd.Categorical.from_codes(source, categories=names)


def _names_the_images(column: pd.Series, placed_in: pd.Categorical) -> bool:
    """Whether an existing column names, for every placed cell, its image."""
    placed = ~pd.isna(placed_in)
    return bool(np.array_equal(column.astype(str).to_numpy()[placed],
                               np.asarray(placed_in.astype(str))[placed]))


def _in_image_order(column: pd.Series, names) -> pd.Categorical:
    """A column that names the images, as a categorical of strings in image order.

    Left alone, a column of strings reaches an h5ad as a categorical with sorted
    categories, and ``from_anndata`` would rebuild the images in that order.
    """
    labels = column.astype(str).where(column.notna())
    names = [str(name) for name in names]
    known = set(names)
    extra = [label for label in pd.unique(labels.dropna()) if label not in known]
    return pd.Categorical(labels, categories=names + extra)


def _visium_libraries(images: Mapping, existing) -> dict:
    """``uns[spatial_key]`` in Scanpy's layout, one library per ``VisiumV2``.

    Entries already under the key are kept, so anything else a library holds, such
    as Scanpy's ``metadata``, survives a round trip.
    """
    from ..spatial.visium import VisiumV2

    visium = {name: image for name, image in images.items() if isinstance(image, VisiumV2)}
    if not visium:
        return {}
    libraries = dict(existing) if isinstance(existing, Mapping) else {}
    for name, image in visium.items():
        entry = dict(libraries[name]) if isinstance(libraries.get(name), Mapping) else {}
        entry["images"] = {} if image.image is None else {image.image_resolution: image.image}
        entry["scalefactors"] = ({} if image.scale_factors is None
                                 else image.scale_factors.to_dict())
        libraries[name] = entry
    return libraries


def _spatial_images(adata, assay: str, spatial_key: str, fov_key: str,
                    image_resolution: str) -> tuple[dict, set]:
    """``seurat.images`` from ``obsm[spatial_key]``, and the Visium libraries used."""
    from ..spatial.fov import create_fovs
    from ..spatial.visium import ScaleFactors, VisiumV2

    xy = np.asarray(adata.obsm[spatial_key])[:, :2]
    placed = ~pd.isna(xy).any(axis=1)
    if not placed.any():
        return {}, set()
    libraries = adata.uns.get(spatial_key) if adata.uns is not None else None
    libraries = libraries if isinstance(libraries, Mapping) else {}

    coords = pd.DataFrame({"x": xy[placed, 0], "y": xy[placed, 1],
                           "cell": adata.obs_names.to_numpy()[placed]})
    labels = adata.obs[fov_key].iloc[placed] if fov_key in adata.obs.columns else None
    default_name = assay.lower()
    if labels is None and len(libraries) == 1:
        default_name = str(next(iter(libraries)))
    images = create_fovs(coords, fov=labels, assay=assay, default_name=default_name)

    used = set()
    other = "hires" if image_resolution == "lowres" else "lowres"
    for name, fov in list(images.items()):
        library = libraries.get(name)
        if not isinstance(library, Mapping):
            continue
        stored = library.get("images")
        stored = stored if isinstance(stored, Mapping) else {}
        factors = library.get("scalefactors")
        if not stored and not isinstance(factors, Mapping):
            continue
        res = image_resolution if image_resolution in stored or other not in stored else other
        images[name] = VisiumV2.from_fov(
            fov,
            image=np.asarray(stored[res]) if res in stored else None,
            scale_factors=(ScaleFactors.from_dict(factors)
                           if isinstance(factors, Mapping) else None),
            image_resolution=res,
        )
        used.add(name)
    return images, used
