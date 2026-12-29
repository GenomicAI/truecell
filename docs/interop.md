# AnnData, Scanpy and SpatialData

truecell converts to and from [AnnData](https://anndata.readthedocs.io), so an object
can move into Scanpy, Squidpy or SpatialData and back. The two functions live on
`truecell.compat.anndata`, not on the top-level package, and need the `anndata` extra.

```bash
pip install "truecell[anndata]"
```

```python
from truecell.compat.anndata import as_anndata, from_anndata

adata = as_anndata(obj)                    # Truecell → AnnData
obj = from_anndata(adata)                  # AnnData → Truecell
```

truecell stores features × cells, as Seurat does, and AnnData stores cells × features.
The conversion transposes for you, so don't transpose again by hand. Both functions copy,
so a step in Scanpy that writes into `adata.X` leaves the object as it was, and the reverse.
Each copy needs the memory of the assay again.

## What goes where

| truecell | AnnData |
|---|---|
| the assay's default layer | `X` |
| its other layers | `layers` |
| `meta_data`, and the active identity | `obs`, and `obs["ident"]` |
| the assay's feature metadata | `var` |
| the variable features, and their order | `var["highly_variable"]`, and `var["highly_variable_rank"]` |
| a reduction's embeddings | `obsm["X_<name>"]` |
| the PCA's loadings, and the square of its SDs | `varm["PCs"]`, and `uns["pca"]["variance"]` |
| each PC's share of the total variance | `uns["pca"]["variance_ratio"]` |
| another reduction's loadings | `varm["<NAME>s"]` |
| `graphs` | `obsp` |
| `misc` | `uns` |
| reduction keys, assay names, SDs, the layers' names and order, the command log, the assay's `misc` with any SCT models | `uns["truecell"]` |
| each cell's position in `images` | `obsm["spatial"]` |
| the image each cell was placed from | `obs["fov"]` |
| a `VisiumV2`'s tissue image and scale factors | `uns["spatial"][image]` |

These are Scanpy's names where it has one, so a truecell PCA and variable features are
where its functions look, and `from_anndata` reads a file laid out by Scanpy. Scanpy
ignores `uns["truecell"]`.

`from_anndata` reverses the table, into an `Assay5`. The assay gets the name it had, or
`RNA` in a file from elsewhere; `assay=` names it yourself.

- **Loadings.** `varm` has a row for every feature, so a PCA on the variable features has
  zeros for the rest, as in Scanpy. They come back for the features the PCA used.
- **`X`.** It becomes the layer it was, unless it has changed since. After
  `adata.X = adata.layers["data"]` it is `data`, and with values that are in no layer, such
  as scaled ones, it is a layer called `X`. A warning then says which layer the file no
  longer has. Copy it first to keep it: `adata.layers["counts"] = adata.X.copy()`.
  In a file from elsewhere it is the counts, unless `layers["counts"]` holds something else, Scanpy's usual place for the raw counts. Then
  `X` becomes `data`. A file that kept only a log-normalised `X`, as after Scanpy's
  `log1p`, still gives a layer called `counts`. Don't normalise it again: store it as
  `data` first, because `find_markers`, `add_module_score`, `scale_data` and most plots
  stop without that layer:
  `rna = obj.assays["RNA"]; rna.set_layer_data("data", rna.layers["counts"])`.
- **`raw`.** It is not read, and a warning says so. When `X` holds scaled values and the counts
  are in `raw`, make the object from there: `from_anndata(adata.raw.to_adata())`.
- **Keys.** A reduction in a file from elsewhere gets the key truecell's own function
  would give it: `PC_`, `umap_`, `tSNE_`.
- **Changes made in Scanpy.** A PCA run there since, or a new choice of variable genes,
  wins over what `uns["truecell"]` says.
- **SCT models.** One that is damaged, or whose genes or cells have been renamed, is dropped
  with a warning that says why. `prep_sct_find_markers` then stops on the assay. Run
  `sctransform` again.

A file with no `obs["ident"]`, such as one from Scanpy, gets its identities from the cell
names, as `create_truecell_object` does: `S1_AAAC` gives `S1`, and plain barcodes give
the project name. `obs` without an `orig.ident` column gets one the same way. Pass
`names_field=` and `names_delim=` for names laid out differently.

`as_anndata` writes the identities to `obs["ident"]`. A `meta_data` column of your own with
that name and other values goes to `obs["ident_meta_data"]`, with a warning.

Scanpy's clusters stay in `meta_data`. To find markers for them, make them the
identities first: `obj.idents = obj.meta_data["leiden"]`.

An AnnData layer is as wide as `var`, so a layer with fewer features than the assay
stays behind, and `as_anndata` warns and names it. That is `scale.data` after
`scale_data()`'s default, which scales only the variable features. To keep it, scale
every feature first: `scale_data(obj, features=obj.feature_names())`. Split layers are
joined, with a warning. A `LazyMatrix` layer is read into memory whole;
[`save_truecell`](saving.md#matrices-on-disk) leaves it on disk.

An AnnData holds one assay. The others stay behind, as do `neighbors`, `tools`, a
reduction's `misc` (a fitted UMAP model) and JackStraw results. Loadings on another
assay's features, such as a protein PCA next to RNA, stay behind with a warning.
[Pickle](saving.md) keeps the whole object.

## Space

The spatial fields follow the layout Scanpy and Squidpy read.

- **`obsm["spatial"]`** holds one (x, y) per cell, row for row with `obs_names`, from
  the first image that places the cell. The point comes from the image's `Centroids`.
  An image with only a `Segmentation` gives each cell the centroid of its ring, the
  point SeuratObject's `as(segmentation, "Centroids")` gives, which truecell has as
  `Segmentation.as_centroids()`. A cell that no image places is NaN.
- **`obs["fov"]`** is a categorical naming each cell's image, in the order of
  `obj.images`. When `meta_data` already has an FOV column that names the images, as
  CosMx and MERSCOPE objects do, it is written the same way.
- **`uns["spatial"][image]`** holds a Visium image's `images`, under the resolution it
  was loaded at, and its `scalefactors`, under `scalefactors_json.json`'s keys.

Visium spot positions stay in full-resolution pixels, column first. On 10x's V1
mouse-brain slide `as_anndata(load_visium(...))` and `scanpy.read_visium` agree for all
2,695 spots: the same `obsm["spatial"]` to the bit and in dtype, the same scale factors
and the same lowres image. Scanpy's spatial plots therefore work unchanged:

```python
import scanpy as sc
import truecell

adata = as_anndata(truecell.load_visium(path))
sc.pl.spatial(adata, img_key="lowres", color="Hpca")
```

The other direction works too. `from_anndata` turns a file `scanpy.read_visium` wrote
into a `VisiumV2` named after its library, and on that slide its coordinates, image and
scale factors match `load_visium`'s. When the file has both images, `image_resolution=`
chooses which one to keep.

```python
obj = from_anndata(sc.read_visium(path), assay="Spatial")
truecell.normalize_data(obj)
truecell.spatial_feature_plot(obj, feature="Hpca")
```

AnnData has nowhere to put cell polygons or transcript molecules, so those stay
behind. So does a second image of cells another image already placed, such as a crop,
and a radius other than the automatic one for the cells placed, which comes back as
the automatic one. Everything else survives: objects from `load_xenium`, `load_visium`,
`load_cosmx` and `load_merscope` return from an `.h5ad` file with their coordinates
bit-identical, cells and images in order, and Visium's image and scale factors
unchanged.

CosMx and MERSCOPE objects need one extra argument. Their loaders build one image, as
Seurat's do, and keep the platform's own `fov` column in `meta_data`, which does not
name that image. `as_anndata` keeps the column under `obs["fov"]` and warns, so pass
`fov_key="image"`, or any free name, to both calls:

```python
adata = as_anndata(truecell.load_cosmx(path), fov_key="image")
obj = from_anndata(adata, assay="Nanostring", fov_key="image")
```

## SpatialData

SpatialData keeps shapes and images as elements, with the expression in a table that
annotates one of them. truecell has no `to_spatialdata`, which would pull spatialdata's
dependency stack into the package. The recipes below build the same objects from an
`as_anndata` result. They were run with spatialdata 0.8.0 on the Xenium mouse-brain
section (36,602 cells) and the Visium slide above, written to zarr and read back. The
coordinates, polygons, expression and tissue image all came back identical.

### Cells as circles

```python
import numpy as np
import pandas as pd
import spatialdata as sd
from spatialdata.models import ShapesModel, TableModel

from truecell.compat.anndata import as_anndata

adata = as_anndata(obj)
adata = adata[~np.isnan(adata.obsm["spatial"]).any(axis=1)].copy()   # placed cells only
radius = next(iter(obj.images.values())).boundaries["centroids"].radius()
cells = ShapesModel.parse(adata.obsm["spatial"], geometry=0,
                          radius=np.full(adata.n_obs, radius),
                          index=adata.obs_names.to_numpy())
adata.obs["region"] = pd.Categorical(["cells"] * adata.n_obs)
adata.obs["instance_id"] = adata.obs_names.to_numpy()
table = TableModel.parse(adata, region="cells", region_key="region",
                         instance_key="instance_id")
sdata = sd.SpatialData(shapes={"cells": cells}, tables={"table": table})
sdata.write("section.zarr")
```

With several images, the cells of all of them go into the one shapes element, and
`obs["fov"]` still says which image each cell came from.

### Cell polygons

```python
import geopandas as gpd
import shapely

segmentation = obj.images["fov"].boundaries["segmentation"]
rings = segmentation.get_tissue_coordinates().reset_index(drop=True)
polygons = gpd.GeoDataFrame(
    geometry=[shapely.Polygon(ring[["x", "y"]].to_numpy())
              for _, ring in rings.groupby("cell", sort=False)],
    index=segmentation.cells(),
)
boundaries = ShapesModel.parse(polygons)
```

`boundaries` goes into `shapes=` next to the circles.

### Visium spots over the tissue image

```python
from spatialdata.models import Image2DModel
from spatialdata.transformations import Scale

adata = as_anndata(obj)
slide = obj.images["slice1"]
f = slide.scale_factor()           # full-resolution pixels → pixels of the stored image
tissue = Image2DModel.parse(
    np.moveaxis(slide.get_image(), -1, 0), dims=("c", "y", "x"),
    transformations={"global": Scale([1 / f, 1 / f], axes=("y", "x"))},
)
spots = ShapesModel.parse(adata.obsm["spatial"], geometry=0,
                          radius=np.full(adata.n_obs, slide.radius()),
                          index=adata.obs_names.to_numpy())
adata.obs["region"] = pd.Categorical(["spots"] * adata.n_obs)
adata.obs["instance_id"] = adata.obs_names.to_numpy()
table = TableModel.parse(adata, region="spots", region_key="region",
                         instance_key="instance_id")
sdata = sd.SpatialData(images={"tissue": tissue}, shapes={"spots": spots},
                       tables={"table": table})
```

The spots stay in full-resolution pixels and the `Scale` moves the image into the
same space. On the slide above, every spot lands exactly where
`slide.scale_coordinates()` puts it on the image. `slide.radius()` is half of
`spot_diameter_fullres`, a true radius where Seurat stores the diameter; the
[Spatial](api/spatial.md) reference explains why.
