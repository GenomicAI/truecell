# The truecell object model

Ported from Seurat v5's S4 classes onto `__slots__`-based Python classes. Every
container below is the direct analogue of the R one, and the object-model
tutorial matches **91 of 91 anchors against Seurat**, 82 of them compared with no
tolerance (the other nine are floats, at a relative tolerance).

## Truecell

```
Truecell
├── assays: dict[str, Assay5]
│   └── "RNA"
│       ├── layers["counts"]      # raw integer counts   (features × cells)
│       ├── layers["data"]        # log-normalized       (features × cells)
│       └── layers["scale.data"]  # z-scored             (features × cells)
├── meta_data: pd.DataFrame       # per-cell, indexed by cell name
├── reductions: dict[str, DimReduc]     # "pca", "umap", "harmony", …
├── graphs: dict[str, Graph]            # "RNA_nn", "RNA_snn", "wknn", "wsnn"
├── neighbors: dict[str, Neighbor]
├── images: dict[str, FOV | VisiumV2]   # spatial only
├── commands: list[TruecellCommand]       # audit log of what was run
├── misc: dict                          # stashed fit details (hto_demux, sketch, …)
└── tools: dict
```

Slots: `assays`, `meta_data`, `active_assay`, `_active_ident`, `graphs`,
`neighbors`, `reductions`, `images`, `project_name`, `misc`, `version`,
`commands`, `tools`.

### Methods

```python
obj.cell_names()                     -> list[str]        # Cells()
obj.feature_names(assay=None)        -> list[str]        # Features() / rownames()
obj.assay_names()                    -> list[str]
obj.reduction_names()                -> list[str]
obj.image_names()                    -> list[str]
obj.get_assay(assay=None)            -> Assay5
obj.embeddings(reduction, dims=None) -> np.ndarray       # Embeddings()
obj.fetch_data(vars, cells=None, layer=None) -> pd.DataFrame   # FetchData()
obj.add_meta_data(metadata, col_name=None)   -> Truecell   # AddMetaData()
obj.subset(cells=None, features=None, idents=None, subset=None, downsample=None,
           invert=False, seed=1, layer=None) -> Truecell   # NEW object; features= removes other assays, and
                                     # reductions with loadings, that have none of them, with a warning
obj.merge(y, add_cell_ids=None, project=None)      -> Truecell   # NEW object; union of genes, assays, images (Seurat's merge)
obj.rename_cells(new_names=None, add_cell_id=None) -> Truecell   # RenameCells(); NEW object, unique names; a list, {old: new}, or a prefix
obj.which_cells(ident=None, cells=None, expression=None, downsample=None,
                invert=False, seed=1, layer=None) -> list[str]   # WhichCells()
obj.set_ident(cells, ident)          -> None
obj.rename_idents(mapping)           -> Truecell           # RenameIdents(); new names first, in the order given
obj.reorder_ident(var, reverse=False, afxn=np.mean) -> Truecell  # ReorderIdent()
obj.stash_ident(save_name)           -> Truecell           # StashIdent(); a categorical column, order kept
obj.get_tissue_coordinates(image=None) -> pd.DataFrame
obj.tool(key) / obj.set_tool(key, value)
len(obj)      # number of cells
obj[cells]    # subset(cells=), a NEW object; obj[cells, features] too. The cells come first, the reverse
              # of Seurat. Names, a boolean for each (obj[obj.meta_data["nCount_RNA"] > 500]) or a slice
```

`obj.idents` is a property — the active identity, a `pd.Categorical` over cells whose
levels are text, as in Seurat. Wherever an identity is asked for, a number stands for
its name: `idents=[0, 3]` is `idents=["0", "3"]`. To compare by hand, use the text:
`obj.idents == "0"`.
Set it with a Series and each value goes to the cell its index names, whatever the order,
as in Seurat; one that names some cells changes only those, and a name the object lacks
raises `ValueError`. `obj.idents = "cell_type"` takes that metadata column. A list, an array or a Series pandas numbered itself goes by position
and needs one value per cell.
`obj.default_assay` is a property too.

`obj.meta_data` keeps the object's cells as its index. A table you assign is put in the
object's order by cell name; one over other cells raises `ValueError`. Do not sort it in place:
the identities follow, but the matrices do not, and anchors found before are refused. pandas'
`merge()` and `reset_index()` number the rows anew, so add columns with `join()`,
`obj.add_meta_data(df)` or `obj.meta_data["col"] = ...`.

`obj.assays["ADT"] = a` raises `ValueError` when `a` has a cell the object lacks, as Seurat
stops: store `a.subset(cells=obj.cell_names())`. An assay over fewer cells is fine.

`fetch_data` accepts metadata columns, feature names, and reduction columns
(`"PC_1"`, `"umap_2"`) in one call, and returns plain numbers — not sparse
objects. Mixing them is the point:

```python
df = obj.fetch_data(["umap_1", "umap_2", "seurat_clusters", "MS4A1"])
```

`"ident"` gives the active identities, and an assay's key in front of a gene
(`"adt_CD3"`) reads it from that assay. A name that is a metadata column and a gene
gives the column, with a warning; `"rna_MKI67"` gives the gene. A gene only one other
assay has is read from there, under its keyed name and with a warning.

A name found nowhere, or a gene the layer lacks (`layer="scale.data"` holds only the
scaled genes), is left out with a `UserWarning`, as in Seurat: check the columns.
`KeyError` is raised when nothing asked for is found, or when the layer holds none of
the genes asked for.

A reduction may cover only some cells, as one run on an assay only some cells have
does. `fetch_data` gives the other cells NaN; Seurat gives NA and then drops rows
that are NA throughout, which `fetch_data` does not. A feature of an assay only
some cells have, as `merge` keeps one, is read by cell name the same way, NaN
for a cell the assay lacks. When none of the cells asked for has the active
assay, `fetch_data` raises `ValueError` ("None of the cells requested found in
this assay"), as Seurat 6.0.1's `FetchData` stops.

## Assay5 (the v5 layered assay)

```python
a = obj.get_assay()                  # active assay
a.layers_list(pattern=None)          -> list[str]        # Layers()
a.layer_data(layer=None, cells=None, features=None)      # LayerData(); None reads `data`
a.set_layer_data(layer, value, cell_names=None, feature_names=None) -> None
a.cells(layer=None) / a.features(layer=None)
a.variable_features                  # property
a.default_layer                      # property
a.key                                # property, e.g. "rna_"; "" until stored without one:
                                     # obj.assays["ADT"] = a makes it "adt_". One per object:
                                     # a key an assay or reduction has already is changed, with a warning
                                     # (when stored; setting a.key later is not checked)
a.calc_n(stored_entries=None)        -> pd.DataFrame     # nCount / nFeature
a.split_layers(f, layer=None)        -> Assay5           # split counts and data by a factor
a.join_layers(layers=None)           -> Assay5           # JoinLayers()
a.subset(cells=None, features=None)  -> Assay5
a.merge(y, add_cell_ids=None, cell_maps=None) -> Assay5  # union of features, 0 where one lacks it
a.cast_assay(to_sparse=True)         -> Assay5
a.rename_cells(new_names)            -> Assay5           # a list, or {old: new} for some cells
```

**Split / join is how v5 holds batches.** `split_layers(f)` turns `counts` into
`counts.<level>` per level of `f`, and `data` likewise, as `split()` does (`layer=` for one
of them); `join_layers()` puts them back. A Series is matched to the cells by name, and
cells with a missing value make the group `na`, both as in Seurat. `join_layers(["counts"])`
joins that layer alone. You can name its parts instead, but all of them. Group names are used as they are, where Seurat
rewrites some (`"day 1 (x)"` becomes `day_1_x`).
As in Seurat, `normalize_data`, `find_variable_features` and `add_module_score` then work
part by part, and `scale_data`, `fetch_data` and most plots read the parts together;
`find_markers`, `do_heatmap` and `hto_demux` ask for a join. So does `sctransform`, where
Seurat fits a model per part. `integrate_layers` takes the batches from `group_by`,
so it gives the same result whether the layers are split or joined. A split/join
round trip preserves column order — that was a real defect once, and is now a pinned
anchor.

`set_layer_data` without names keeps the cells and features of the layer it replaces
when the value fits them, and otherwise takes one spanning every cell or feature.
Any other size raises `ValueError` and changes nothing.
A DataFrame is matched by its gene and cell names, as in Seurat, and may cover some of them;
a name the assay lacks raises `ValueError`.
Pass `cell_names=` when the value's columns come from another layer, whose order may
differ: `normalize_data`, `scale_data` and `sctransform` do.
Read `a.layers[name]` with `a.features(name)` and `a.cells(name)`, never with the
assay's own lists: `scale.data` holds the scaled genes only, in the assay's gene
order. A PCA's loadings follow `variable_features` instead (both as in Seurat).

`layer_data` raises `KeyError` for a cell or feature the layer lacks, and `layer_data`
and `features` for a layer the assay lacks. `subset` leaves out names the assay lacks,
as Seurat's does, and raises `KeyError` when it has none of them.

`Assay` (v3, `use_v5=False`) is still supported and has `scale_data` as a slot
rather than a layer; `layer_data` reads it as `"scale_data"` or `"scale.data"`,
and by gene name over the scaled genes only. Prefer `Assay5`.

## DimReduc

```python
dr = obj.reductions["pca"]
truecell.generics.embeddings(dr)              # cells × components
truecell.generics.loadings(dr, projected=False)   # features × components
truecell.generics.stdev(dr)                   # per-component standard deviation
truecell.generics.features(dr, projected=False)   # the features those loadings are for
truecell.generics.key(dr)                     # "PC_", "umap_", …
```

A reduction records the features it **actually used**, not the ones requested —
those two diverged once and it was a defect.

`projected=None` takes the projected loadings when the reduction has them, and is
the default of `features` but not of `loadings`, as in Seurat. Without loadings
(UMAP, t-SNE) `loadings` is 0×0.

## Graph

A cell × cell sparse matrix plus `assay_used` and cell names.
`truecell.generics.cells(graph)`, `as_graph(x, ...)`, `as_neighbor(x)`. `as_neighbor` takes
the entries for distances, nearest first, and raises `ValueError` when the cells have
different numbers of them, as an SNN graph's do (both as in Seurat).

`find_neighbors` stores Seurat's **directed** KNN graph (not a symmetrized one)
and keeps the SNN diagonal — both matched to Seurat deliberately.

## TruecellCommand

Every analysis function appends one: `name`, `time_stamp`, `assay_used`,
`call_string`, `params`, `key`. `obj.commands` is the provenance record; check it
when reproducing an object whose history you don't know.

## Generics — what dispatches on what

`truecell.generics` uses `functools.singledispatch`, so the same name works across
containers. The registered pairs that matter:

| Generic | Registered for |
|---|---|
| `cells` | `Assay`, `StdAssay`, `DimReduc`, `Graph`, `Neighbor`, `SpatialImage`, `Truecell` |
| `features` | `Assay`(`layer=`), `StdAssay`(`layer=`), `DimReduc`(`projected=`), `Truecell`(`assay=`) |
| `layer_data` | `Assay`, `StdAssay`(`layer=None`, `cells=`, `features=`), `Truecell`(also `assay=`) |
| `get_assay_data` | `Assay`, `StdAssay`(`layer=None`), `Truecell`(also `assay=`) |
| `layers` | `Assay`(`pattern=`), `StdAssay`(`pattern=`), `Truecell`(`assay=`, `pattern=`) |
| `split_layers` / `join_layers` | `StdAssay` |
| `variable_features` | `Assay`, `StdAssay`, `Truecell`(`assay=`) |
| `default_assay` | `Assay`, `StdAssay`, `DimReduc`, `Graph`, `Truecell` |
| `embeddings` | `DimReduc`, `Truecell`(`reduction="pca"`, `dims=`) |
| `loadings` / `stdev` | `DimReduc`, `Truecell`(`reduction="pca"`; `loadings` also `projected=`) |
| `idents` / `which_cells` / `rename_idents` / `fetch_data` / `add_meta_data` | `Truecell` |
| `radius` | `Centroids`, `SpatialImage` |
| `get_image` | `SpatialImage` |
| `as_sparse` | `np.ndarray` (`fmt="csc"`) |

## AnnData interoperability

```python
from truecell.compat.anndata import as_anndata, from_anndata

adata = as_anndata(obj, assay=None)          # needs pip install truecell[anndata]
obj   = from_anndata(adata, assay=None, spatial_key="spatial", fov_key="fov")
```

**Orientation flips.** truecell/Seurat store features × cells; AnnData stores
cells × features. The conversion handles it — don't transpose by hand on top.
Both ways copy, so changing `adata.X` in place leaves the object alone. `adata.raw` is not
read, with a warning: `from_anndata(adata.raw.to_adata())` reads it.

**Space travels in Scanpy's layout.** `obsm["spatial"]` holds one (x, y) per cell,
from the first image that places it (NaN if none does); `obs["fov"]` names that image;
`uns["spatial"][name]` holds a `VisiumV2`'s tissue image and scale factors. That is
what Squidpy reads, and `from_anndata` rebuilds the same images from it, including a
file `scanpy.read_visium` wrote. Cell polygons and molecules have nowhere to go in
AnnData and stay behind; a segmentation-only image is written at its centroids.
The assay gets its old name back, or `RNA` in a file from elsewhere; `assay=` sets it.

**Identities travel in `obs["ident"]`**, and `from_anndata` takes that column out of
`meta_data`. Without it, identities (and a missing `orig.ident`) come from the cell
names, as in `create_truecell_object`.

**The PCA and variable features travel under Scanpy's names**: `obsm["X_pca"]`,
`varm["PCs"]` (zeros for genes the PCA did not use), `uns["pca"]["variance"]` (SDs
squared), `var["highly_variable"]` and `var["highly_variable_rank"]`. Keys, assay names,
exact SDs, layer names, the command log and SCT models are in `uns["truecell"]`. `X` comes
back as the layer it was. Changed since, it is the layer it now equals, or one named `X`,
with a warning (keep the counts with `adata.layers["counts"] = adata.X.copy()` first). In a
Scanpy file it is `counts`, or `data` when `layers["counts"]` holds something else. The object's other assays, a `scale.data` narrower than the assay,
`neighbors`, and a reduction's `misc` stay behind. `pickle` keeps the whole object, and
`save_truecell` / `load_truecell` do so with `LazyMatrix` layers left on disk: see
[Saving and loading](https://genomicai.github.io/truecell/saving/).

## Subsetting

```python
sub = obj.subset(cells=list_of_barcodes)          # by barcode
sub = obj.subset(idents=["0", "3"])               # by active identity
sub = obj.subset(features=gene_list)              # by feature
sub = obj.subset(subset="nFeature_RNA > 200 & percent.mt < 5")   # by a condition, in quotes
sub = obj.subset(subset="`MT-CO1` > 5 | cell_type in ['B', 'T']")   # a hyphen: backticks
sub = obj.subset(downsample=100)                  # at most 100 cells of each identity, Seurat's draw
```

A barcode the object does not have, or an identity no cell carries, raises
`KeyError`, naming it (Seurat stops on the identity and drops the barcode).
A selection that leaves no cells (`cells=[]`, `idents=[]`, or cells none of
which carry `idents`) raises `ValueError("No cells found")`, as Seurat does.
Cells with no identity keep it missing in the subset.

`subset` returns a new object, so not rebinding is a bug here, as it is for `merge`,
`rename_cells`, `diet_truecell` and an assay's `split_layers` / `join_layers`. QC filtering is normally expressed as a boolean mask over
`obj.meta_data` turned into a barcode list, since there is no
`subset(subset = expr)` string-expression form.

The result keeps the **object's** cell order, whatever order `cells` arrives in,
as Seurat's `intersect(colnames(x), cells)` does, so every slot stays aligned.
Identity levels keep their order, and levels no kept cell carries are dropped
(`Idents(x, drop = TRUE)`). A barcode the object does not have raises `KeyError`,
where Seurat drops it silently.

## Slimming — `diet_truecell` (Seurat's `DietSeurat`)

```python
slim = truecell.diet_truecell(obj, layers="counts", dimreducs="pca")
```

Keeps chosen assays / layers / features / reductions / graphs and drops the
rest. Returns a **new** object and leaves the input alone; the surviving matrices
are *shared*, not copied, so it frees memory rather than doubling it. Running any
truecell function on the copy is safe. Writing into a matrix yourself
(`slim.reductions["pca"].cell_embeddings[0, 0] = 1`) changes both.

**`dimreducs` and `graphs` are keep-LISTS.** `diet_truecell(obj)` with no
arguments deletes **every** reduction and graph — that is Seurat's behaviour,
not a porting slip. Name what you want kept or you lose your embedding.

`layers` takes a name, a list, or a dict for per-assay control
(`{"RNA": "counts", "ADT": ["counts", "data"]}`). Removing the current default
assay raises rather than silently re-pointing it.
