---
name: truecell-spatial
description: Use for spatial transcriptomics in truecell — loading Xenium, Visium, CosMx or MERSCOPE data, the FOV/Centroids/Segmentation/VisiumV2 containers, tissue coordinates, nearest-neighbour and local-density statistics, niche assays, spatially variable features (Moran's I / mark variogram), composition tests, and the image_* / spatial_* plots.
---

# Spatial analysis in truecell

Load the `truecell` skill first. A spatial object is an ordinary `Truecell` object
with one extra container: `obj.images`, holding an `FOV` (imaging-based) or a
`VisiumV2` (spot-based).

## Loading

```python
import truecell

obj = truecell.load_xenium(path, assay="Xenium", fov="fov", keep_controls=False)
obj = truecell.load_visium(path, assay="Spatial", image=True,
                         image_resolution="lowres", filter_by_tissue=True)
obj = truecell.load_cosmx(path, assay="Nanostring", fov="fov", keep_controls=False)
obj = truecell.load_merscope(path, assay="Vizgen", fov="fov", keep_controls=False)
```

All four default to `project="SeuratProject"`, as Seurat's do. With plain barcodes that
is every cell's `orig.ident`, so pass `project=` per section before merging several.

`keep_controls=False` drops the negative-control / blank probes. It is the default for
Xenium and MERSCOPE. **For CosMx it is not: pass it.** `load_cosmx` counts the probes as
genes by default, as Seurat's `LoadNanostring` does, so they are in `nCount_Nanostring`,
in the normalised values, and among the possible variable features.

To audit a run's background, `keep_controls="separate"` (CosMx and Xenium) puts each kind
of probe in an assay of its own: `NegativeProbe` and `SystemControl` for CosMx, and
Seurat's `ControlProbe`, `ControlCodeword`, `BlankCodeword` and `GenomicControl` for
Xenium. The gene assay is then the genes alone, and `nCount_NegativeProbe` is a cell's
background. `keep_controls=True` mixes them with the genes.

Each loader builds the object Seurat's reader builds from the same files: the same
cells under the same names, the same features, and one image named by `fov`,
Seurat's argument. So a CosMx cell is `<cell_ID>_<fov>`, the `cell_ID` 0
background rows and empty cells are gone, and `obj.images["fov"]` is R's
`obj[["fov"]]`. `fov_column="fov"` gives one image per field of view instead; a
column the file lacks raises `KeyError`.
The imaging loaders read centroids only, not the polygons or transcripts Seurat
also loads. `load_visium` and `load_xenium` have been checked against R on real
slides; `load_cosmx` and `load_merscope` only on synthetic bundles in each layout.

`load_visium` reads `filtered_feature_bc_matrix.h5`, the file `Load10X_Spatial`
reads, and falls back to the `filtered_feature_bc_matrix/` folder when there is no
`.h5` file or no `h5py` (the `anndata` extra installs it). Both hold the same
matrix. `filename="raw_feature_bc_matrix.h5"` reads another file, as
`Load10X_Spatial`'s `filename` does; a file named that way must exist. With
`filter_by_tissue=True` (the default) `load_visium` drops the spots outside the
tissue from the counts as well, where Seurat drops them from the image only, so
from the raw file it keeps the tissue's spots; `filter_by_tissue=False` keeps
them all, as `filter.matrix = FALSE` does.

**A Visium bundle of genes and antibodies needs `separate_assays=True`.** The genes then
stay in `Spatial` and the antibodies go to `obj.assays["AntibodyCapture"]`, each with its
own `nCount_`. Without it every feature is in one assay, with a warning, and the
antibodies' counts swamp `nCount_Spatial` and the normalised genes. `load_visium` will
separate them by default from the next major release; `separate_assays=False` keeps one
assay and stops the warning. Normalise each assay by itself, and read an antibody by its
assay's key. One that shares a gene's name is `CD8A.1`, as in Seurat:

```python
obj = truecell.load_visium(path, separate_assays=True)
truecell.normalize_data(obj)
truecell.normalize_data(obj, assay="AntibodyCapture", normalization_method="CLR", margin=2)
truecell.spatial_feature_plot(obj, "antibodycapture_CD8A.1")
```

Test data:

```python
from truecell.datasets import xenium_mouse_brain, visium_mouse_brain
obj = truecell.load_xenium(xenium_mouse_brain())     # returns a Path
obj = truecell.load_visium(visium_mouse_brain())
```

Everything downstream — normalize, PCA, cluster — is the standard workflow. The
spatial functions are what you add on top.

## The containers

| Class | Holds |
|---|---|
| `FOV` | One field of view: boundaries + molecules for a set of cells |
| `Centroids` | Cell centre points, with `radius`, `nsides`, `theta` |
| `Segmentation` | Cell boundary polygons |
| `Molecules` | Individual transcript coordinates |
| `VisiumV2` | Spot coordinates **plus** the H&E image and its `ScaleFactors` |
| `ScaleFactors` | The `scalefactors_json.json` values |

```python
obj.image_names()
coords = truecell.get_tissue_coordinates(obj, image=None)     # centroids: x, y, cell, image
img    = obj.images["slice1"]
truecell.generics.radius(img)
truecell.generics.get_image(img)                              # VisiumV2 only
```

Build them by hand when your coordinates come from somewhere else:

```python
fov = truecell.create_fov(coords_df, type_="centroids", radius=10.0, assay="Xenium")
cen = truecell.create_centroids(coords_df, nsides=0, radius=10.0)
seg = truecell.create_segmentation(polygon_df)
fovs = truecell.create_fovs(coords_df, fov="fov_column")      # one FOV per level
```

`coords` frames are `x`, `y` (plus `cell`), indexed or columned to match the
object's barcodes.

`fov.crop((x0, x1), (y0, y1))` keeps the cells and the molecules in a box, in tissue
coordinates: Seurat's `Crop(coords = "tissue")`, whose default swaps x and y. A cell is kept whole
when any part of its outline is in the box.
`fov.overlay(seg)` lists the cells whose centroids are inside a `Segmentation`, which can
be one region you drew: `create_segmentation` of its corners. Given a `FOV` it takes the box
around it, as Seurat does. `seg.simplify(tol)` drops vertices without moving an outline by
more than `tol`, in the units of the coordinates.

### The Visium radius, which is a real divergence

`scalefactors_json.json`'s `spot_diameter_fullres` is a **diameter**, and Seurat
stores it in a slot named `radius`. Reading it as a radius makes each spot
overlap its neighbour by 31 µm on a slide with a fixed 100 µm pitch — the
geometry settles it. **truecell's `radius()` returns half of Seurat's, on purpose**,
and a test pins that divergence so it cannot be "fixed" back.

Also: R's `Radius()` returned `NULL` on a `VisiumV2` until Seurat 5.6.0, which added
`Radius.VisiumV2`; it now returns a rescaled value, not the
stored one. truecell's `VisiumV2.radius()` returns the stored value.
This is the one tutorial where Seurat is the one that is wrong.

## Spatial statistics

```python
# How far is each cell of type X from the nearest cell of type Y?
d = truecell.nearest_neighbor_distance(obj, group_by="cell_type", reference="Astrocyte")

# How many of each type sit in each cell's k-neighbourhood?
n = truecell.local_neighborhood(obj, group_by="cell_type", k=10)

# Is a type over- or under-represented between conditions?
c = truecell.composition_test(obj, group_by="cell_type", split_by="condition",
                              sample_col="donor")
```

All three return DataFrames and leave the object alone. The first two work per image and
warn when they leave one out, for want of a cell to measure to or of `k + 1` cells; a
`reference` or `target` no cell has raises `ValueError`. `composition_test` leaves out
cells with no `group_by` or `split_by` value, with a warning, and gives a type that only
one condition has a `log2_ratio` of `inf` or `-inf`.

`composition_test`'s p-values need `sample_col` whenever a condition has more than one
donor. Without it every cell is a replicate, so with thousands of cells nearly every
type comes out significant, including a difference that is only donor-to-donor
variation: in a simulation with no condition effect and six donors a side, at least one
type was called significant in 35 of 40 runs. With it the test compares per-sample
proportions. Each sample must sit inside one condition, and with three donors a side no
type can reach p < 0.05, which the function warns about.

## Niches

```python
truecell.build_niche_assay(obj, group_by="cell_type", k=20, niches=4,
                         assay_name="niche", cluster=True, seed=0,
                         cluster_name="niches")
obj.active_assay = "Xenium"     # build_niche_assay leaves the niche assay active, as Seurat does
fig = truecell.image_dim_plot(obj, group_by="niches")
```

Each cell is described by how many of its `k` nearest cells, **itself included**, are of
each type; the counts are scaled per type and clustered into `niches` tissue
neighbourhoods, numbered from 1. A cell without a label is counted in no type. `k` sets the spatial
scale — a small `k` finds tight micro-environments, a large one finds regions.
Sweep it rather than accepting the default; `niches` likewise.

## Spatially variable features

```python
svf = truecell.find_spatially_variable_features(
    obj, features=truecell.generics.variable_features(obj),
    method="moransi", weights="inverse_square",
)
top = svf.head(20)          # rank 1 is the most spatially structured
```

**Name the method.** Left out, it is `"markvariogram"`, as in Seurat, not Moran's I.

It reads `scale.data` by default, as Seurat does, so run `scale_data` over those
features first, or pass `layer="data"` to rank log-normalized values. Moran's I
is the same on both except where scaling clipped a value at 10.

It scores **one image**: the assay's first unless `image=` names another, as in
Seurat, so call it once per section. `image=[...]` pools images in one coordinate
frame, which is right only for fields of view of a single section. Moran's I is ranked
by its magnitude, so a gene that alternates between neighbouring cells (negative I)
ranks high too; read the sign before calling a gene clustered. A gene with one value in
every cell of the image, such as an undetected one, gets `NaN` and ranks last.

**`weights="inverse_square"` is the default and reproduces R exactly** — 1/d²
between every pair of cells, row-standardised. It is O(n²). `weights="knn"` is an
approximation trading that for O(nk); reach for it only when the slide is too
large to wait on, and say which you used.

`x_cuts=50, y_cuts=50` averages the cells in each square of a 50 × 50 grid first, as
Seurat's `x.cuts` and `y.cuts`, for either method. It makes a large slide affordable, and
lets Moran's I run when cells share a place. A pattern finer than a square is lost.

`method="markvariogram"` gives Seurat's values and ranks, and is the faster of the two on
a large slide; it has no p-value. On a regular grid of spots with the default `r_metric`,
rounding noise in R can move a value slightly (5.5e-4 on 1,050 spots, two genes swapped). Lower is more structured, and about 1 is none. Its
`r_metric=5.0` is **in the units of the coordinates**, as Seurat's `r.metric` is: 5 µm on
Xenium, 5 full-resolution pixels on Visium, closer than neighbours usually are, so the
default compares each cell with those next to it. For a larger scale pass a distance, such
as `5 * spacing`.

Pass `features=` (the variable features are a good default) — running on a full
panel is much slower and rarely tells you more.

Moran's I matches R to **1.6e-14**, and picks 10/10 of Seurat's top genes, on a
36,602-cell slide R cannot hold in memory.

## Plotting

```python
fig = truecell.image_dim_plot(obj, group_by="cell_type", size=1.0, flip_y=True)
fig = truecell.image_feature_plot(obj, feature="Slc17a7", cmap="viridis")

# Visium — spots drawn over the H&E at their true diameter
fig = truecell.spatial_dim_plot(obj, group_by="seurat_clusters", pt_size_factor=1.6)
fig = truecell.spatial_feature_plot(obj, feature="Hpca", image_alpha=1.0, crop=True)
```

`flip_y=True` is the default because image coordinates run top-down; flip it back
if your slide comes out mirrored against the source viewer.

Both feature plots take `min_cutoff` / `max_cutoff`, a number or a quantile such as
`"q95"`; left out, the colour scale spans the feature's own range, not from 0. With
several images each panel has its own colour bar. `image_feature_plot` scales each image
to its own cells; `spatial_feature_plot` shares the maximum but not the minimum.

Use `image_*` for imaging-based platforms (Xenium/CosMx/MERSCOPE) and
`spatial_*` for Visium, where there is a tissue image to draw under the spots.

## Handing off to Scanpy, Squidpy or SpatialData

```python
from truecell.compat.anndata import as_anndata, from_anndata

adata = as_anndata(obj)                     # obsm["spatial"], obs["fov"], uns["spatial"]
obj = from_anndata(adata)                   # images rebuilt, a VisiumV2 included
```

`as_anndata` writes space in Scanpy's layout. `obsm["spatial"]` holds each cell's point,
from the first image that places it, and `obs["fov"]` names that image. A Visium image's
tissue photo and scale factors go to `uns["spatial"][image]`. On 10x's mouse-brain slide
the result is identical to `scanpy.read_visium`'s, so `sc.pl.spatial` works on it, and
`from_anndata` reads a `read_visium` file back into a `VisiumV2`. An image with only a
segmentation is written at `Segmentation.as_centroids()`, SeuratObject's centroid. Cell
polygons and molecules have no place in AnnData. For SpatialData, build shapes and a
table from the `as_anndata` result: the docs page *AnnData, Scanpy and SpatialData* has
the recipes, checked through zarr.

## Traps

| Symptom | Cause |
|---|---|
| `from_anndata` gives an `RNA` assay on a Xenium file | `as_anndata` did not write the file, so it has no assay name. Pass `assay=`. |
| `obj.images` empty after loading | Wrong path level — point at the directory holding the matrix and `spatial/`, not one above. |
| Plot is mirrored vertically | `flip_y`; toggle it. |
| `find_spatially_variable_features` never returns | `weights="inverse_square"` is O(n²) over all cells. Average over a grid with `x_cuts=` and `y_cuts=`, or use `weights="knn"`, and note the approximation. |
| Spots overlap on the H&E | Radius vs diameter — see above. truecell is deliberately half of Seurat. |
| Control probes among the variable features, or `nCount_Nanostring` too high | Loaded with `keep_controls=True`, which is `load_cosmx`'s default. |
| Niches look like cell types | `k` too small; the niche assay degenerates to the cell's own identity. |

## Reference

- [Xenium spatial](https://genomicai.github.io/truecell/tutorials/xenium_spatial_tutorial/) — verified to 8 s.f. against R Seurat.
- [Spatial statistics & the container](https://genomicai.github.io/truecell/tutorials/svf_vignette/) — 39 of 39 anchors exact.
- [Visium](https://genomicai.github.io/truecell/tutorials/visium_vignette/) — 26 of 26 anchors, and the radius finding.
- [AnnData, Scanpy and SpatialData](https://genomicai.github.io/truecell/interop/) — what `as_anndata` carries, checked against `scanpy.read_visium`, and the SpatialData recipes.
