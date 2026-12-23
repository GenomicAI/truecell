"""AnnData ↔ Truecell conversion helpers.

Requires: pip install "truecell[anndata]"
"""
from __future__ import annotations

import json
import warnings
from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .._layers import by_cell_name, in_order, layer_names
from .._utils import detached, ident_labels, named_values
from ..lazy import is_lazy
from ..mixins.key_mixin import update_key
from ._plain import from_plain, plain_entries, to_plain

if TYPE_CHECKING:
    # `truecell.truecell` pulls in the assay and reduction stack, which this module
    # is itself imported from — hence the deferred import inside `from_anndata`.
    # Annotation-only, so the return type resolves without reinstating the cycle.
    from ..truecell import Truecell

_INSTALL = 'anndata is required. Install with: pip install "truecell[anndata]"'

#: ``uns`` entry for what AnnData has no field of its own for. See `_reduction_entry`.
_RECORD = "truecell"

#: Keys for reductions a file gives no key for: what truecell's own ``run_*``
#: functions use where ``update_key(name)`` would give something else.
_REDUCTION_KEYS = {"pca": "PC_", "tsne": "tSNE_", "ica": "IC_", "spca": "SPC_",
                   "glmpca": "GLMPC_", "lda": "LDA_"}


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
    variable features               → adata.var["highly_variable"], and their order
                                      in adata.var["highly_variable_rank"]
    reductions["pca"].embeddings    → adata.obsm["X_pca"]
    reductions["pca"].loadings      → adata.varm["PCs"]
    reductions["pca"].stdev         → ``adata.uns["pca"]["variance"]``, its square
    graphs                          → adata.obsp
    misc                            → adata.uns
    commands, keys, assay names,
    the assay's own misc            → adata.uns["truecell"]
    images                          → adata.obsm[spatial_key], adata.obs[fov_key],
                                      adata.uns[spatial_key]

    The AnnData shares no array with the object, so steps that write into ``adata.X``,
    as Scanpy's do, leave the object's counts as they were.

    These are Scanpy's names. ``varm`` has a row for every feature, so a reduction
    computed on some of them has zeros for the others, as Scanpy writes it. Another
    reduction's loadings go to ``varm["<NAME>s"]``. Loadings on features the assay
    does not have (a protein PCA next to RNA) stay behind, with a warning. A cell
    a reduction lacks is NaN, and one a graph lacks has an empty row and column.

    ``uns["truecell"]`` holds what AnnData has no field for and ``from_anndata``
    needs: each reduction's name, key, assay, SDs and loading features, the graphs'
    assays, which layer ``X`` is, the order of the layers, the command log as JSON
    text, and the assay's own ``misc``: an SCT assay's models, which
    ``prep_sct_find_markers``, ``merge`` and ``find_transfer_anchors`` read. Anything
    in ``misc`` that is not arrays, tables, numbers, text or dicts and lists of them is
    left out, with a warning that names it. Scanpy ignores the entry.

    A ``meta_data`` column of the user's own called ``ident``, with other values than the
    identities, goes to ``obs["ident_meta_data"]``, with a warning.

    Split layers are joined, with a warning, because an AnnData layer covers every
    cell. A :class:`~truecell.lazy.LazyMatrix` layer is read into memory whole, once:
    the AnnData holds an ordinary sparse matrix, so the export needs the memory the
    layer was put on disk to save.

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
    So do the object's other assays, its ``neighbors`` and ``tools``, and a
    reduction's ``misc`` (but the PCA's total variance) and JackStraw results. Pickle keeps the whole object.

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
        split = [part for parts in assay_obj._split_groups().values() for part in parts]
        if split:
            assay_obj = assay_obj.join_layers()
            warnings.warn(
                f"as_anndata joined the split layers {split}, because an AnnData layer "
                f"covers every cell. split_layers() on the assay splits them again.",
                stacklevel=2,
            )
        default_layer = assay_obj.default_layer
        source_layers = dict(assay_obj.layers)
        var_df = assay_obj.meta_data.copy() if assay_obj.meta_data is not None else pd.DataFrame()
        feature_names = assay_obj._all_feature_names
    else:
        from .._sparse import is_matrix_empty
        source_layers = {
            name: mat for name, mat in (("counts", assay_obj.counts), ("data", assay_obj.data),
                                        ("scale_data", assay_obj.scale_data))
            if not is_matrix_empty(mat)
        }
        default_layer = "data" if "data" in source_layers else "counts"
        var_df = assay_obj.meta_features.copy()
        feature_names = assay_obj._feature_names

    if len(assay_obj.cells()) != len(cells):
        raise ValueError(
            f"Assay {assay_name!r} has {len(assay_obj.cells())} of the object's "
            f"{len(cells)} cells, and an AnnData's X covers every cell in obs. Convert "
            f"those cells: as_anndata(obj.subset(cells=obj.assays[{assay_name!r}].cells()), "
            f"assay={assay_name!r})."
        )

    # An AnnData layer covers every feature in `var` and every cell in `obs`.
    # scale_data() scales only the variable features unless it is given others, so
    # scale.data is usually narrower, and has no place here: AnnData rejects it, and
    # padding it would hand `from_anndata` a layer of rows that were never scaled.
    #
    # The rest go row for row with obs_names and var_names: a layer may hold the
    # cells or the features in another order.
    full = {}
    narrow = {}
    for layer_name, mat in source_layers.items():
        if mat.shape[0] != len(feature_names):
            narrow[layer_name] = f"{mat.shape[0]} features"
        elif mat.shape[1] != len(cells):
            narrow[layer_name] = f"{mat.shape[1]} cells"
        else:
            mat = in_order(
                mat, layer_names(assay_obj, layer_name), features=feature_names, cells=cells,
                what=f"Layer {layer_name!r} of assay {assay_name!r}")
            # Putting a LazyMatrix in order has read it; one already in order has not
            # been read yet. Once either way.
            full[layer_name] = mat.to_scipy() if is_lazy(mat) else mat
    if source_layers and not full:
        raise ValueError(
            f"No layer of assay {assay_name!r} covers all its {len(feature_names)} features and "
            f"the object's {len(cells)} cells ("
            + ", ".join(f"{name!r} has {size}" for name, size in narrow.items())
            + "), so there is nothing to write as X."
        )
    if narrow:
        held = ", ".join(f"{name!r} ({size})" for name, size in narrow.items())
        warnings.warn(
            f"as_anndata left out {held}: an AnnData layer has to be as wide as var, "
            f"which has {len(feature_names)} features, and as long as obs, which has "
            f"{len(cells)} cells. scale_data() scales only the "
            f"variable features unless it is given others, so "
            f"scale_data(obj, features=obj.feature_names()) before converting keeps "
            f"a scale.data layer.",
            stacklevel=2,
        )
    x_layer = default_layer if default_layer in full else next(iter(full), None)
    X = (full[x_layer] if x_layer is not None
         else sp.csc_matrix((len(feature_names), len(cells))))

    # anndata wants obs × var (cells × features), so transpose. A transpose is a view:
    # copied, or a step on X in Scanpy would change the object's own layer.
    turned = {name: mat.T.copy() if mat is source_layers[name] else mat.T
              for name, mat in full.items()}
    X_t = X.T if x_layer is None else turned.pop(x_layer)
    layers_out = turned

    # ---- obs ----
    obs = seurat.meta_data.copy()
    if "ident" in obs.columns:
        given, idents = named_values(obs["ident"]), ident_labels(seurat.idents)
        given[pd.isna(given)] = None                    # pd.NA equals nothing, not even itself
        if not (given == idents).all():
            renamed = "ident_meta_data"
            while renamed in obs.columns:
                renamed += "_"
            obs = obs.rename(columns={"ident": renamed})
            warnings.warn(
                f"meta_data has a column called 'ident', which is where as_anndata writes the "
                f"identities, so the column goes to obs[{renamed!r}].",
                stacklevel=2,
            )
    # An h5ad turns strings into categoricals, so `from_anndata` is told which were
    # strings.
    string_columns = [
        str(name) for name in obs.columns
        if not isinstance(obs[name].dtype, pd.CategoricalDtype)
        and pd.api.types.infer_dtype(obs[name], skipna=True) == "string"
    ]
    # A categorical, so that the levels keep their order.
    obs["ident"] = pd.Categorical(seurat.idents)

    # ---- var ----
    var = var_df.copy()
    var.index = feature_names

    ranks_added = _write_variable_features(var, list(assay_obj.variable_features))

    # ---- obsm, varm ----
    # Row for row with obs_names. A reduction may hold only some of the cells (one
    # run on an assay only some cells have), or hold them in another order: its
    # rows are found by name, and a cell it lacks gets NaN, as FetchData gives NA.
    from ..truecell import _embedding_rows

    obsm: dict = {}
    varm: dict = {}
    reduction_entries: dict = {}
    not_in_var = []
    lowered = [name.lower() for name in seurat.reductions]
    for red_name, dr in seurat.reductions.items():
        unique = lowered.count(red_name.lower()) == 1
        key = f"X_{red_name.lower() if unique else red_name}"
        obsm[key] = (dr.cell_embeddings.copy() if dr.cells() == cells
                     else _embedding_rows(dr, cells))
        varm_key = _loadings_key(key, red_name if not unique else red_name.upper())
        entry = _reduction_entry(red_name, dr)
        for projected in (False, True):
            matrix = dr.loadings(projected)
            if matrix.shape[0] == 0:
                continue
            suffix = "_projected" if projected else ""
            rows = _loadings_over(matrix, dr.features(projected), feature_names)
            if rows is None:
                not_in_var.append(f"{red_name!r}")
                continue
            varm[varm_key + suffix] = rows
            entry["loadings" + suffix] = varm_key + suffix
            named = dr.features(projected)
            if named and named != list(feature_names):
                entry["features" + suffix] = _text(named)
        reduction_entries[key] = entry
    if not_in_var:
        warnings.warn(
            f"as_anndata left out the loadings of {', '.join(dict.fromkeys(not_in_var))}: "
            f"they are on features assay {assay_name!r} does not have, and varm has a row "
            f"for each of that assay's features only.",
            stacklevel=2,
        )

    # ---- obsp ----
    obsp = {}
    graph_entries: dict = {}
    for g_name, g in seurat.graphs.items():
        obsp[g_name] = _graph_by_cell(g, g_name, cells)
        entry = {} if g.assay_used is None else {"assay_used": g.assay_used}
        if len(g.cells()) != len(cells):
            entry["cells"] = _text(g.cells())
        if entry:
            graph_entries[g_name] = entry

    # ---- uns ----
    uns = dict(seurat.misc)
    uns["project_name"] = seurat.project_name
    uns["active_assay"] = assay_name
    if "stdev" in reduction_entries.get("X_pca", {}):
        _write_variance(uns, **{k: v for k, v in reduction_entries["X_pca"].items()
                                if k in ("stdev", "total_variance")})
    record: dict = {"format": 1, "assay_key": assay_obj.key,
                    "shape": np.array([len(feature_names), len(cells)])}
    if assay_obj.assay_orig:
        record["assay_orig"] = str(assay_obj.assay_orig)
    if assay_obj.misc:
        plain, lost = to_plain(dict(assay_obj.misc), "misc")
        if lost:
            warnings.warn(
                f"as_anndata left out {', '.join(lost)} of assay {assay_name!r}: only "
                f"arrays, tables, numbers, text, and dicts and lists of them, go into an "
                f"AnnData.",
                stacklevel=2,
            )
        if plain is not None:
            record["assay_misc"] = plain
        sizes = _sct_sizes(assay_obj.misc.get("SCTModel.list"), feature_names, cells)
        if sizes is not None:
            record["sct_models"] = sizes
            record["sct_uncovered"] = _uncovered(
                assay_obj.misc["SCTModel.list"], feature_names, cells)
    if x_layer is not None:
        record["x_layer"] = x_layer
        record["x_check"] = _x_check(X, feature_names, cells)
        same = [name for name, mat in full.items()
                if name != x_layer and _same_matrix(X, mat)]
        if same:
            record["x_same_as"] = _text(same)
        record["layers"] = _text(full)
    for name, value in (("reductions", reduction_entries), ("graphs", graph_entries)):
        if value:
            record[name] = value
    if string_columns:
        record["string_columns"] = _text(string_columns)
    if ranks_added:
        record["ranks_added"] = True
    if seurat.commands:
        record["commands"] = _text(_command_json(c) for c in seurat.commands)
    uns[_RECORD] = record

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
    uns = detached(uns)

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
    assay: Optional[str] = None,
    spatial_key: str = "spatial",
    fov_key: str = "fov",
    image_resolution: str = "lowres",
    names_field: int | str | list[int] = 1,
    names_delim: str = "_",
) -> "Truecell":
    """Convert an anndata.AnnData to a Truecell object.

    Mapping
    -------
    adata.X                   → an Assay5 layer, 'counts' unless the file says otherwise
                                (transposed → features × cells)
    adata.layers              → additional Assay5 layers
    adata.obs                 → seurat.meta_data
    adata.obs["ident"]        → seurat.idents
    adata.var                 → assay.meta_data
    adata.var["highly_variable"] → the variable features, by "highly_variable_rank"
    adata.obsm["X_pca"]       → seurat.reductions["pca"].cell_embeddings
    adata.obsm[spatial_key]   → seurat.images  (Centroids/FOV, split by obs[fov_key])
    adata.uns[spatial_key]    → the tissue image and scale factors of a VisiumV2
    adata.varm["PCs"]         → seurat.reductions["pca"].feature_loadings
    ``adata.uns["pca"]["variance"]`` → seurat.reductions["pca"].stdev, its square root
    adata.obsp["connectivities"] → seurat.graphs
    adata.uns                 → seurat.misc

    The object shares no array with ``adata``. ``adata.raw`` is not read, with a warning:
    ``from_anndata(adata.raw.to_adata())`` makes an object from it.

    ``assay`` names the assay. Left out, it is the name ``as_anndata`` wrote, or
    ``"RNA"`` for a file from elsewhere.

    ``X`` is the layer ``as_anndata`` took it from. If it has changed since, it is the
    layer it now equals, or one called ``X``, with a warning. In a file from elsewhere it is
    ``counts``, unless ``layers`` has a different ``counts``, Scanpy's usual place
    for the raw counts. Then ``X`` becomes ``data``, or ``X`` when there is a
    ``data`` layer too. The assay is always an ``Assay5``.

    Loadings come back for the features the reduction was computed on: those
    ``as_anndata`` recorded, or, in a Scanpy file, those in the PCA's gene mask or
    with a loading other than zero. A cell whose embedding is all NaN is left out
    of that reduction, and a graph comes back over the cells it had. A reduction's key
    is the recorded one, or else the one truecell's own function would give it:
    ``PC_``, ``umap_``, ``tSNE_``.

    What Scanpy has changed since wins over what ``as_anndata`` recorded: a new
    PCA's variances and loadings, or a new choice of variable genes. An entry of
    ``uns["truecell"]`` that cannot be read is left out, with a warning.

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

    from natsort import natsorted        # anndata's own dependency

    from ..assay5 import Assay5
    from ..dimreduc import DimReduc
    from ..graph import Graph
    from ..truecell import Truecell, _VERSION, _idents_from_names

    # ---- misc, and what as_anndata recorded ----
    if adata.raw is not None:
        warnings.warn(
            f"from_anndata does not read adata.raw ({adata.raw.shape[0]} cells x "
            f"{adata.raw.shape[1]} features). If that is where the raw counts are, make the "
            f"object from it: from_anndata(adata.raw.to_adata()).",
            stacklevel=2,
        )
    misc = detached(dict(adata.uns)) if adata.uns is not None else {}
    record = misc.pop(_RECORD, None) if isinstance(misc.get(_RECORD), Mapping) else None
    record = record if record is not None else {}
    project_name = misc.pop("project_name", "SeuratProject")
    written_assay = misc.pop("active_assay", None)
    if assay is None:
        assay = str(written_assay) if written_assay is not None else "RNA"

    cells = list(adata.obs_names)
    features = list(adata.var_names)

    # ---- Build Assay5 layers ----
    layers: dict = {}
    for layer_name, mat in adata.layers.items():
        if layer_name is None:
            continue                     # anndata 0.13 lists X itself as layers[None]
        layers[layer_name] = _features_by_cells(mat)
    if "scale_data" in layers and "scale.data" not in layers:
        layers["scale.data"] = layers.pop("scale_data")   # a v3 assay's spelling
    x_layer = next(iter(layers), None)
    if adata.X is not None or not layers:
        X_t = (_features_by_cells(adata.X) if adata.X is not None
               else sp.csc_matrix((len(features), len(cells))))
        x_layer = _layer_of_x(X_t, layers, record, features, cells)
        layers = {x_layer: X_t, **{k: v for k, v in layers.items() if k != x_layer}}
    order = ["scale.data" if name == "scale_data" else name for name in _names(record, "layers")]
    layers = {name: layers[name]
              for name in dict.fromkeys([n for n in order if n in layers] + list(layers))}

    meta_data_var = adata.var.copy() if adata.var is not None else pd.DataFrame(index=features)
    variable = _read_variable_features(meta_data_var)
    if _one(record, "ranks_added", bool):
        meta_data_var = meta_data_var.drop(columns="highly_variable_rank", errors="ignore")
    written_key = _one(record, "assay_key") if assay == written_assay else None
    assay_obj = Assay5(
        layers=layers,
        feature_names=features,
        cell_names=cells,
        meta_data=meta_data_var,
        assay_orig=_one(record, "assay_orig"),
        misc=_read_assay_misc(record, features, cells),
        key=written_key or "",
        default=list(layers).index(x_layer),
    )
    if variable:
        assay_obj.variable_features = variable

    # ---- Metadata ----
    meta_data = adata.obs.copy() if adata.obs is not None else pd.DataFrame(index=cells)
    for name in _names(record, "string_columns"):
        if name not in meta_data or not isinstance(meta_data[name].dtype, pd.CategoricalDtype):
            continue
        levels = meta_data[name].cat.categories
        # AnnData sorts them its own way, S2 before S10. Levels put in another order
        # since are kept.
        if not meta_data[name].cat.ordered and list(levels) in (
                sorted(levels), natsorted(levels)):
            meta_data[name] = meta_data[name].astype(levels.dtype)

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
    def renamed_assay(entry):
        used = _one(entry, "assay_used")
        return assay if used is None or used == written_assay else used

    entries = _entries(record, "reductions")
    reductions: dict = {}
    for obsm_key, emb in adata.obsm.items():
        if obsm_key == spatial_key:
            continue                         # handled as images, not a reduction
        entry = entries.get(obsm_key, {})
        red_name = _one(entry, "name") or obsm_key.removeprefix("X_")
        emb = np.asarray(emb)
        held = _cells_held(emb)
        loaded = {}
        for suffix in ("", "_projected"):
            matrix, named = _read_loadings(adata, obsm_key, red_name, entry, suffix,
                                           emb.shape[1], features)
            loaded["feature_loadings" + suffix] = matrix
            loaded["feature_names" + suffix] = named
        stdev, total_variance = _read_spread(adata, obsm_key, entry, emb.shape[1])
        reductions[red_name] = DimReduc(
            cell_embeddings=emb.copy() if held is None else emb[held],
            cell_names=cells if held is None else [cells[i] for i in held],
            assay_used=renamed_assay(entry),
            global_=bool(_one(entry, "global", bool)),
            stdev=stdev,
            misc=None if total_variance is None else {"total.variance": total_variance},
            key=_one(entry, "key") or _default_key(red_name),
            **loaded,
        )
    # Written by as_anndata for Scanpy; reductions["pca"].stdev has it.
    written = misc.get("pca")
    if entries and isinstance(written, Mapping) and set(written) in (
            {"variance"}, {"variance", "variance_ratio"}):
        del misc["pca"]

    # ---- Graphs ----
    graphs: dict = {}
    if adata.obsp is not None:
        graph_entries = _entries(record, "graphs")
        for obsp_key, mat in adata.obsp.items():
            entry = graph_entries.get(obsp_key, {})
            g = Graph(
                matrix=mat.tocsc(copy=True) if sp.issparse(mat) else sp.csc_matrix(mat),
                cell_names=cells,
                assay_used=renamed_assay(entry) if _one(entry, "assay_used") else None,
            )
            graphs[obsp_key] = g.subset(_names(entry, "cells")) if "cells" in entry else g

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
        commands=_read_commands(record),
    )


# ---------------------------------------------------------------------------
# Reductions, variable features, layers and commands, both ways
# ---------------------------------------------------------------------------

def _text(names) -> np.ndarray:
    """Strings as an array an h5ad can hold."""
    return np.array([str(name) for name in names], dtype=object)


def _names(entry: Mapping, field: str) -> list[str]:
    """A list of strings `_text` wrote, or ``[]``."""
    held = entry.get(field)
    return [] if held is None else [str(name) for name in np.atleast_1d(held)]


def _unreadable(what: str) -> None:
    warnings.warn(
        f"from_anndata left out {what}: it is not as as_anndata writes it.", stacklevel=4)


def _entries(record: Mapping, field: str) -> dict:
    """The entries of ``uns["truecell"][field]``, one per reduction or graph."""
    held = record.get(field, {})
    if not isinstance(held, Mapping):
        _unreadable(f'uns["truecell"]["{field}"]')
        return {}
    bad = [name for name, entry in held.items() if not isinstance(entry, Mapping)]
    if bad:
        _unreadable(f'{", ".join(map(repr, bad))} of uns["truecell"]["{field}"]')
    return {name: entry for name, entry in held.items() if name not in bad}


def _one(entry: Mapping, field: str, kind: type = str):
    """One text or truth value of the record, or ``None`` when it is not one."""
    value = entry.get(field)
    if isinstance(value, (np.generic, np.ndarray)) and np.ndim(value) == 0:
        value = value.item()
    if value is None or isinstance(value, kind):
        return value
    _unreadable(f'{field!r} ({type(value).__name__}) of uns["truecell"]')
    return None


#: What reading an entry that is not as `as_anndata` writes it can raise. JSON or dicts
#: nested deeper than Python follows raise a RecursionError, caught beside these.
_NOT_AS_WRITTEN = (KeyError, TypeError, ValueError, AttributeError)


def _read_assay_misc(record: Mapping, features: list[str], cells: list[str]) -> dict:
    """The assay's ``misc``, without the entries that cannot be read."""
    from ..assay5 import DROPPED_SCT_MODELS

    misc: dict = {}
    held: dict = {}
    if record.get("assay_misc") is not None:
        try:
            held = plain_entries(record["assay_misc"])
        except _NOT_AS_WRITTEN:
            _unreadable('uns["truecell"]["assay_misc"]')
    models, dropped = _read_sct_models(held, record, features, cells)
    for name, value in held.items():
        if name == "SCTModel.list":
            if models:
                misc[name] = models
            continue
        try:
            misc[name] = from_plain(value)
        except (*_NOT_AS_WRITTEN, RecursionError):
            _unreadable(f'{name!r} of uns["truecell"]["assay_misc"]')
    if dropped:
        # Kept in the assay, so that what needs every model stops instead of going on
        # with the ones left.
        before = misc.get(DROPPED_SCT_MODELS)
        misc[DROPPED_SCT_MODELS] = {**(before if isinstance(before, dict) else {}), **dropped}
        warnings.warn(
            "from_anndata dropped "
            + "; ".join(f"SCT model {name!r}: {why}" for name, why in dropped.items())
            + ". prep_sct_find_markers stops on this assay until sctransform() has been "
              "run again.",
            stacklevel=3,
        )
    return misc


_SCT_TABLES = {"feature_attributes": ("theta", "(Intercept)", "log_umi"),
               "cell_attributes": ("umi", "log_umi")}


def _sct_sizes(models, features: list[str], cells: list[str]) -> pd.DataFrame | None:
    """Per SCT model, the rows of its two tables and how many of those name a gene or a
    cell the assay lacks (a subset by gene leaves the genes in the model)."""
    if not isinstance(models, Mapping) or not models:
        return None
    known = {"feature_attributes": set(features), "cell_attributes": set(cells)}
    sizes: dict = {f"{field}_{what}": [] for field in _SCT_TABLES for what in ("rows", "unknown")}
    for model in models.values():
        for field in _SCT_TABLES:
            table = model.get(field) if isinstance(model, Mapping) else None
            names = list(table.index) if isinstance(table, pd.DataFrame) else []
            sizes[f"{field}_rows"].append(len(names))
            sizes[f"{field}_unknown"].append(sum(n not in known[field] for n in names))
    return pd.DataFrame(sizes, index=[str(name) for name in models])


def _uncovered(models: Mapping, features: list[str], cells: list[str]) -> np.ndarray:
    """How many of the features, and of the cells, are in none of the SCT models."""
    out = []
    for field, names in zip(_SCT_TABLES, (features, cells), strict=True):
        tables = [m.get(field) for m in models.values() if isinstance(m, Mapping)]
        held = {name for t in tables if isinstance(t, pd.DataFrame) for name in t.index}
        out.append(sum(name not in held for name in names))
    return np.array(out)


def _read_sct_models(stored_misc: Mapping, record: Mapping, features: list[str],
                     cells: list[str]) -> tuple[dict, dict]:
    """The SCT models that are as they were written, and why each other one is not."""
    from ..assay5 import DROPPED_SCT_MODELS, _subset_sct_models

    held = stored_misc.get("SCTModel.list")

    sizes = record.get("sct_models")
    if sizes is None and held is None:
        return {}, {}
    columns = [f"{field}_{what}" for field in _SCT_TABLES for what in ("rows", "unknown")]
    if not (isinstance(sizes, pd.DataFrame) and sizes.index.is_unique
            and all(c in sizes and sizes[c].dtype.kind in "iu" for c in columns)):
        _unreadable('uns["truecell"]["sct_models"]')
        sizes = pd.DataFrame(columns=columns)
    try:
        stored = plain_entries(held) if held is not None else {}
    except _NOT_AS_WRITTEN:
        stored = {}
    shape = _shape(record)
    known = {"feature_attributes": set(features), "cell_attributes": set(cells)}
    # Genes and cells taken out of the AnnData since are still in its models.
    gone = {field: max(0, was - len(now)) for (field, now), was
            in zip(known.items(), shape or (0, 0), strict=True)}

    models: dict = {}
    dropped: dict = {}
    for name in dict.fromkeys([*map(str, sizes.index), *stored]):
        if name not in stored:
            dropped[name] = "it is not in the file"
            continue
        if name not in sizes.index:
            dropped[name] = "the file has no record of its size"
            continue
        try:
            model = from_plain(stored[name])
        except (*_NOT_AS_WRITTEN, RecursionError):
            dropped[name] = "it is not as as_anndata writes it"
            continue
        fault = _sct_model_fault(model, sizes.loc[name], known, gone)
        if fault is None:
            models[name] = model
        else:
            dropped[name] = fault

    # Names no model has are of genes or cells taken out, or of ones renamed: after
    # adata[mask] with new obs_names the counts alone do not say which. What is left does.
    if models and not dropped:
        was = np.atleast_1d(record.get("sct_uncovered", ()))
        was = was if was.shape == (2,) and was.dtype.kind in "iu" else np.zeros(2, dtype=int)
        for field, what, now, then in zip(
                _SCT_TABLES, ("genes", "cells"), _uncovered(models, features, cells), was,
                strict=True):
            if now <= then:
                continue
            for name, model in list(models.items()):
                if not model[field].index.isin(known[field]).all():
                    dropped[name] = (f"{now} of the AnnData's {len(known[field])} {what} are "
                                     f"in no model, so they have been renamed")
                    del models[name]
    kept = _subset_sct_models(models, known["cell_attributes"])
    if dropped or DROPPED_SCT_MODELS in stored_misc:
        # Taken out or renamed, and with a model already gone the cells left do not say.
        for name in models.keys() - kept.keys():
            dropped[name] = "none of its cells are in the AnnData"
    return kept, dropped


def _sct_model_fault(model, size, known: dict, gone: dict) -> str | None:
    """What is wrong with an SCT model read from a file, or ``None``."""
    if not isinstance(model, dict):
        return "it is not a dict"
    missing = [f for f in (*_SCT_TABLES, "median_umi", "umi_assay") if f not in model]
    if missing:
        return f"it has no {', '.join(missing)}"
    for field, columns in _SCT_TABLES.items():
        table = model[field]
        if not isinstance(table, pd.DataFrame):
            return f"its {field} is not a table"
        missing = [c for c in columns if c not in table]
        if missing:
            return f"its {field} has no column {', '.join(missing)}"
        text = [c for c in columns if table[c].dtype.kind not in "iuf"]
        if text:
            return f"{', '.join(text)} of its {field} does not hold numbers"
        if len(table) != size[f"{field}_rows"] or not len(table):
            return f"its {field} has {len(table)} rows and had {size[f'{field}_rows']}"
        if not table.index.is_unique:
            return f"its {field} names a row twice"
        unknown = sum(name not in known[field] for name in table.index)
        if unknown > size[f"{field}_unknown"] + gone[field]:
            return f"{unknown} of the {len(table)} names in its {field} are not in the AnnData"
    # A gene sctransform could not fit has no theta or coefficients, but some gene has.
    genes, depths = model["feature_attributes"], model["cell_attributes"]
    fitted = genes["theta"].notna() & np.isfinite(genes["(Intercept)"]) & np.isfinite(genes["log_umi"])
    if not fitted.any():
        return "no gene in its feature_attributes has a fit"
    if not (np.isfinite(depths[["umi", "log_umi"]]).all(axis=None) and (depths["umi"] >= 0).all()):
        return "its cell_attributes has a cell without a depth"
    median = model["median_umi"]
    if (isinstance(median, bool) or not isinstance(median, (int, float))
            or not np.isfinite(median) or median <= 0):
        return f"its median_umi is {median!r}"
    if not isinstance(model["umi_assay"], str) or not model["umi_assay"]:
        return f"its umi_assay is {model['umi_assay']!r}"
    # What a merge recomputes residuals with. Models from before it did have neither.
    try:
        low, high = (float(v) for v in model.get("clip_range", (-1, 1)))
        floor = float(model.get("min_variance", 0))
    except (TypeError, ValueError):
        return "its clip_range or min_variance does not hold numbers"
    if not low < high or np.isnan(floor):
        return f"its clip_range is {low, high} and its min_variance {floor}"
    return None


def _read_commands(record: Mapping) -> list:
    """The command log, without the entries that cannot be read."""
    texts = _names(record, "commands")
    commands = [c for c in map(_command_from, texts) if c is not None]
    if len(commands) < len(texts):
        _unreadable(f"{len(texts) - len(commands)} of the command log's {len(texts)} entries")
    return commands


def _reduction_entry(name: str, dr) -> dict:
    """What ``uns["truecell"]["reductions"]`` says of one reduction.

    The SDs are here as well as, squared, in ``uns["pca"]["variance"]``: a square
    root does not give back every last bit, and Scanpy has a place for a PCA only.
    """
    entry: dict = {"name": name, "key": dr.key}
    if dr.assay_used:
        entry["assay_used"] = dr.assay_used
    if dr.is_global():
        entry["global"] = True
    if dr.stdev.size:
        entry["stdev"] = dr.stdev
    total = dr.misc.get("total.variance")
    if isinstance(total, (int, float, np.number)) and np.isfinite(total) and total > 0:
        entry["total_variance"] = float(total)
    return entry


def _default_key(name: str) -> str:
    """The key truecell's own functions give a reduction of this name."""
    if name.lower() in _REDUCTION_KEYS:
        return _REDUCTION_KEYS[name.lower()]
    return update_key(name) if any(c.isascii() and c.isalnum() for c in name) else "DR_"


def _loadings_key(obsm_key: str, stem: str) -> str:
    """The ``varm`` key for a reduction's loadings: Scanpy's ``PCs`` for its PCA."""
    if obsm_key == "X_pca":
        return "PCs"
    # A reduction called "pc" would take Scanpy's name.
    return f"{stem}s" if stem != "PC" else obsm_key


def _loadings_over(matrix: np.ndarray, named: list[str], features: list[str]):
    """Loadings with a row for each of ``features``, zero where the reduction has none.

    ``None`` when a row belongs to a feature that is not among them.
    """
    if not named:
        return matrix.copy() if matrix.shape[0] == len(features) else None
    if named == list(features):
        return matrix.copy()
    rows = pd.Index(features).get_indexer(named)
    if (rows < 0).any():
        return None
    over = np.zeros((len(features), matrix.shape[1]), dtype=matrix.dtype)
    over[rows] = matrix
    return over


def _read_loadings(adata, obsm_key: str, name: str, entry: Mapping, suffix: str,
                   n_dims: int, features: list[str]):
    """``(loadings, their features)`` of one reduction, or ``(None, None)``."""
    recorded = entry.get("loadings" + suffix)
    if recorded is not None:
        candidates = [str(recorded)]
    elif suffix or entry:
        return None, None
    else:
        # Scanpy's name, then the one truecell 2.2 wrote, then the one Scanpy
        # uses with key_added=.
        candidates = (["PCs"] if obsm_key == "X_pca" else []) + [f"{name.upper()}s", obsm_key]
    for varm_key in candidates:
        if adata.varm is None or varm_key not in adata.varm:
            continue
        matrix = np.asarray(adata.varm[varm_key])
        if matrix.ndim != 2 or matrix.shape[1] != n_dims:
            continue
        if recorded is None and varm_key == f"{name.upper()}s":
            return matrix.copy(), features    # an older truecell: only ever every feature
        loaded = (matrix != 0).any(axis=1)
        if recorded is not None:
            if "features" + suffix not in entry:
                return matrix.copy(), features
            named = _names(entry, "features" + suffix)
            rows = pd.Index(features).get_indexer(named)
            rows = rows[rows >= 0]
            if not np.delete(loaded, rows).any():
                return matrix[rows], [features[i] for i in rows]
        rows = np.flatnonzero(loaded | _scanpy_mask(adata, obsm_key, loaded))
        return matrix[rows], [features[i] for i in rows]
    return None, None


def _scanpy_uns(adata, obsm_key: str) -> Mapping:
    """Scanpy's ``uns`` entry for a PCA: ``pca``, or the name ``key_added=`` gave it."""
    entry = adata.uns.get("pca" if obsm_key == "X_pca" else obsm_key)
    return entry if isinstance(entry, Mapping) else {}


def _scanpy_mask(adata, obsm_key: str, loaded: np.ndarray) -> np.ndarray:
    """The genes Scanpy ran a PCA on, as far as the file says; else none."""
    params = _scanpy_uns(adata, obsm_key).get("params")
    params = params if isinstance(params, Mapping) else {}
    mask = params.get("mask_var")
    if mask is None and params.get("use_highly_variable", False):
        mask = "highly_variable"
    if isinstance(mask, str):
        mask = adata.var[mask].eq(True).to_numpy() if mask in adata.var else None
    mask = np.asarray(mask) if mask is not None else np.zeros(0, dtype=bool)
    if mask.dtype != bool or mask.shape != loaded.shape or (loaded & ~mask).any():
        return np.zeros_like(loaded)     # none given, or not the mask of this PCA
    return mask


def _write_variance(uns: dict, stdev: np.ndarray, total_variance: float | None = None) -> None:
    """``uns["pca"]["variance"]`` and, when `run_pca` kept the total, its share
    ``variance_ratio``, beside whatever Scanpy has there for the same PCA."""
    held = uns.get("pca", {})
    if not isinstance(held, Mapping):
        return                           # the user's own entry, not Scanpy's
    variance = np.asarray(stdev, dtype=float) ** 2
    if not _same_variance(held.get("variance"), variance):
        # Another PCA's figures.
        held = {k: v for k, v in held.items() if k not in ("variance", "variance_ratio", "params")}
    uns["pca"] = {**held, "variance": variance}
    if total_variance is not None:
        uns["pca"]["variance_ratio"] = variance / total_variance


def _same_variance(held, variance: np.ndarray) -> bool:
    return (held is not None and np.shape(held) == variance.shape
            and np.allclose(np.asarray(held, dtype=float), variance, rtol=1e-5, atol=0))


def _read_spread(adata, obsm_key: str, entry: Mapping, n_dims: int):
    """``(SDs, total variance)`` of a reduction, each ``None`` when the file lacks it."""
    def numbers(value):
        """One number per dimension, or ``None``."""
        value = np.asarray(value) if value is not None else np.zeros(0)
        return value if value.shape == (n_dims,) and value.dtype.kind in "iuf" else None

    recorded = numbers(entry.get("stdev"))
    scanpys = _scanpy_uns(adata, obsm_key)
    variance = numbers(scanpys.get("variance"))
    if variance is None or (recorded is not None and _same_variance(
            variance, recorded.astype(float) ** 2)):
        total = entry.get("total_variance") if recorded is not None else None
        if isinstance(total, (int, float, np.number)):
            return recorded, float(total)
        if recorded is not None:
            return recorded, None
    if variance is None:
        return None, None
    variance = np.clip(variance.astype(float), 0, None)
    ratio = numbers(scanpys.get("variance_ratio"))
    total = (float(variance.sum() / ratio.sum())
             if ratio is not None and ratio.sum() > 0 else None)
    return np.sqrt(variance), total


def _cells_held(emb: np.ndarray):
    """Rows with an embedding, or ``None`` for all of them: `as_anndata` gives a
    cell the reduction lacks a row of NaN."""
    if not np.issubdtype(emb.dtype, np.floating):
        return None
    held = ~np.isnan(emb).all(axis=1)
    return None if held.all() or not held.any() else np.flatnonzero(held)


def _write_variable_features(var: pd.DataFrame, variable: list[str]) -> bool:
    """Scanpy's columns for the variable features; whether the ranks are a new one."""
    if not variable:
        return False
    added = "highly_variable_rank" not in var.columns
    rank = pd.Series(np.arange(len(variable), dtype=float), index=variable)
    rank = rank[~rank.index.duplicated()]
    var["highly_variable"] = var.index.isin(variable)
    var["highly_variable_rank"] = rank.reindex(var.index).to_numpy()
    return added


def _read_variable_features(var: pd.DataFrame) -> list[str]:
    """The highly variable features, by rank when each one has a rank."""
    if "highly_variable" not in var:
        return []
    chosen = var[var["highly_variable"].eq(True).to_numpy(dtype=bool)]
    rank = chosen.get("highly_variable_rank")
    if rank is not None and rank.notna().all():
        chosen = chosen.iloc[np.argsort(rank.to_numpy(dtype=float), kind="stable")]
    return list(chosen.index)


def _features_by_cells(mat):
    """The transpose, sharing nothing with ``mat``."""
    if not sp.issparse(mat):
        return np.asarray(mat).T.copy()
    # The transpose of a CSR matrix is a CSC one over the same arrays.
    return mat.T.copy() if mat.format == "csr" else mat.T.tocsc()


def _layer_of_x(X, layers: Mapping, record: Mapping, features: list[str],
                cells: list[str]) -> str:
    """The layer ``X`` is. ``layers`` are the others, already features × cells.

    ``X`` is the layer it was written as unless something says otherwise: it is one of
    the other layers now, and was not when written, or its values have changed. Scanpy
    works on ``X``, so ``adata.X = adata.layers["data"]`` is common. A layer lost with a
    warning can be made again; one under another's name goes unnoticed.
    """
    unnamed = "X"
    while unnamed in layers:
        unnamed += "_"
    recorded = _one(record, "x_layer")
    if recorded is None or recorded in layers:
        if "counts" not in layers or _same_matrix(X, layers["counts"]):
            return "counts"
        return "data" if "data" not in layers or _same_matrix(X, layers["data"]) else unnamed

    same = [name for name, mat in layers.items() if _same_matrix(X, mat)]
    changed = _x_change(X, record, features, cells)
    if set(same) <= set(_names(record, "x_same_as")) and changed is None:
        return recorded
    if same:
        found, name = f"it holds the {same[0]!r} layer now", same[0]
    else:
        found, name = str(changed), unnamed
    warnings.warn(
        f"X was the {recorded!r} layer when as_anndata wrote it, but {found}. It comes back "
        f"as {name!r}, and the assay has no {recorded!r} layer. To keep that layer, copy X "
        f"to adata.layers[{recorded!r}] before changing X.",
        stacklevel=3,
    )
    return name


#: How many entries of ``X`` `as_anndata` writes down for `from_anndata` to look up.
_X_SAMPLE = 2000


def _x_check(X, features: list[str], cells: list[str]) -> dict:
    """What `_x_change` needs to tell whether ``X`` has changed: its sum, its number of
    nonzeros, whether it holds whole numbers only, and some entries by name, which can
    still be looked up after genes or cells were taken out."""
    rng = np.random.default_rng(0)
    if sp.issparse(X):
        X = X.tocsc()
        at = np.unique(rng.integers(0, X.nnz, _X_SAMPLE)) if X.nnz else np.arange(0)
        rows, cols = X.indices[at], np.searchsorted(X.indptr, at, side="right") - 1
    else:
        X = np.asarray(X)
        at = np.unique(rng.integers(0, X.size, 10 * _X_SAMPLE)) if X.size else np.arange(0)
        rows, cols = np.unravel_index(at, X.shape)
    values = _looked_up(X, rows, cols)
    kept = np.flatnonzero(values)
    kept = np.sort(rng.permutation(kept)[:_X_SAMPLE])
    total, nonzeros, whole = _summary(X)
    return {"sum": total, "nonzeros": nonzeros, "whole": whole, "values": values[kept],
            "features": _text(features[i] for i in rows[kept]),
            "cells": _text(cells[i] for i in cols[kept])}


def _x_change(X, record: Mapping, features: list[str], cells: list[str]) -> str | None:
    """Why ``X`` may not hold what `_x_check` saw, whole or without some genes or cells,
    or ``None`` when it does as far as the sum and the sample show."""
    changed = "its values are not the ones written"
    unknown = "what is left of the record does not show that its values are still the same"
    check, shape = record.get("x_check"), _shape(record)
    if not isinstance(check, Mapping) or shape is None:
        return unknown
    try:
        total, nonzeros, whole = float(check["sum"]), int(check["nonzeros"]), bool(check["whole"])
        values = np.atleast_1d(check["values"]).astype(float)
        row, col = ({name: i for i, name in enumerate(names)} for names in (features, cells))
        at = [(row[f], col[c], v) for f, c, v in zip(
            _names(check, "features"), _names(check, "cells"), values, strict=True)
            if f in row and c in col]
    except _NOT_AS_WRITTEN:
        return unknown
    if at:
        rows, cols, wanted = (np.array(part) for part in zip(*at))
        # Nearly equal, for an X stored in single precision since.
        if not np.allclose(_looked_up(X, rows, cols), wanted, rtol=1e-5, atol=0, equal_nan=True):
            return changed
    now = _summary(X)
    if whole and not now[2]:
        return changed
    if X.shape == shape:
        same = now[1] == nonzeros and np.isclose(now[0], total, rtol=1e-6, equal_nan=True)
        return None if same else changed
    return None if at else unknown


def _looked_up(X, rows, cols) -> np.ndarray:
    if not len(rows):
        return np.zeros(0)
    return np.asarray(X[rows, cols], dtype=float).ravel()


def _summary(X) -> tuple[float, int, bool]:
    """The sum, the number of nonzeros, and whether every value could be a count."""
    values = X.data if sp.issparse(X) else np.asarray(X)
    whole = values.dtype.kind in "bu" or bool(
        (values >= 0).all() and (values == np.floor(values)).all())
    return float(values.sum(dtype=float)), int(np.count_nonzero(values)), whole


def _shape(record: Mapping) -> tuple[int, int] | None:
    """How many features and cells the AnnData was written with."""
    held = np.atleast_1d(record.get("shape", ()))
    return (int(held[0]), int(held[1])) if held.shape == (2,) and held.dtype.kind in "iu" else None


def _same_matrix(a, b) -> bool:
    if a.shape != b.shape:
        return False
    if sp.issparse(a) and sp.issparse(b):
        return a.nnz == b.nnz and (a != b).nnz == 0
    if len({np.count_nonzero(m.data if sp.issparse(m) else m) for m in (a, b)}) > 1:
        return False                     # without making a sparse layer dense
    a, b = (m.toarray() if sp.issparse(m) else np.asarray(m) for m in (a, b))
    return bool(np.array_equal(a, b))


def _command_json(command) -> str:
    """One entry of the command log as JSON. An argument JSON has no type for, such
    as a range, is kept as its ``repr``."""
    def plain(value):
        if isinstance(value, (np.ndarray, np.generic)):
            return value.tolist()
        return repr(value)

    return json.dumps({
        "name": command.name, "key": command.key, "assay_used": command.assay_used,
        "time_stamp": command.time_stamp.isoformat(), "call_string": command.call_string,
        "params": {str(k): v for k, v in command.params.items()},
    }, default=plain)


def _command_from(text: str):
    """The command `_command_json` wrote, or ``None``. A field this version does not
    know, which a later one may add, is ignored."""
    from ..command import TruecellCommand

    try:
        held = json.loads(text)
        params = held.get("params") or {}
        if not isinstance(held["name"], str) or not isinstance(params, dict):
            return None
        return TruecellCommand(
            name=held["name"], time_stamp=datetime.fromisoformat(held["time_stamp"]),
            assay_used=held.get("assay_used"), call_string=str(held.get("call_string", "")),
            params=params, key=held.get("key"))
    except (*_NOT_AS_WRITTEN, RecursionError):
        return None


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
        m = in_order(graph._matrix, (held, held), features=cells, cells=cells,
                     what=f"Graph {name!r}")
        return m.copy() if m is graph._matrix else m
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
            image=np.array(stored[res]) if res in stored else None,
            scale_factors=(ScaleFactors.from_dict(factors)
                           if isinstance(factors, Mapping) else None),
            image_resolution=res,
        )
        used.add(name)
    return images, used
