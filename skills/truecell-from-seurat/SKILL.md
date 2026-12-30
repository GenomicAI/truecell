---
name: truecell-from-seurat
description: Use when porting R Seurat code to Python truecell, translating a Seurat function or argument name, or comparing the two tools' numeric output. Carries the full name map, the translation rules for R idioms with no direct Python equivalent, and the traps that make a port look wrong when it is right.
---

# Porting Seurat to truecell

Load the `truecell` skill first for the API contracts.

## The five translation rules

**1. `FunctionName` → `function_name`, `arg.name` → `arg_name`.**
`FindVariableFeatures(selection.method=)` → `find_variable_features(selection_method=)`.
Names colliding with Python keywords take a trailing underscore: `lambda` →
`lambda_`, `type` → `type_`.

**2. Seurat returns a modified object; truecell mutates in place and returns `None`.**

```r
pbmc <- NormalizeData(pbmc)          # R
```
```python
truecell.normalize_data(pbmc)          # Python — do NOT reassign
```

Rebind only for what builds a new object: `subset`, `merge`, `rename_cells`,
`diet_truecell`, `split_object`, `sketch_data`, `integrate_data`, and on an assay
`split_layers` and `join_layers`. `rename_idents` and `stash_ident` change the
object in place and return it too, so rebinding them is harmless.

**3. `dims = 1:10` → `dims=range(10)`.** 0-based. A `Neighbor`'s indices are too. PC
*numbers* stay as in R: `dims=[1, 2]` in `dim_heatmap` and `viz_dim_loadings`, `dim=1`
in `top_features` and `top_cells`.

**4. `rownames(obj)` → `truecell.generics.features(obj)`; `colnames(obj)` →
`obj.cell_names()`.** Matrices are features × cells in both tools.

**5. `subset(obj, subset = expr)` has no string-expression form.** Build a mask
over `meta_data` and pass barcodes:

```r
pbmc <- subset(pbmc, subset = nFeature_RNA > 200 & percent.mt < 5)
```
```python
md = pbmc.meta_data
pbmc = pbmc.subset(cells=list(md.index[(md["nFeature_RNA"] > 200) & (md["percent.mt"] < 5)]))
# or, the same: pbmc = pbmc[(md["nFeature_RNA"] > 200) & (md["percent.mt"] < 5)]
```

`obj[cells, features]` has the cells first, the reverse of R's `obj[features, cells]`; an
assay is indexed `[features, cells]`, as in R.

## Slot and accessor map

| R | Python |
|---|---|
| `pbmc@meta.data` | `pbmc.meta_data` |
| `pbmc[["RNA"]]` | `pbmc.assays["RNA"]` |
| `pbmc[["pca"]]` | `pbmc.reductions["pca"]` |
| `pbmc@graphs$RNA_snn` | `pbmc.graphs["RNA_snn"]` |
| `pbmc@images$slice1` | `pbmc.images["slice1"]` |
| `pbmc@commands` | `pbmc.commands` |
| `pbmc@misc` | `pbmc.misc` |
| `Idents(pbmc)` | `pbmc.idents` |
| `Idents(pbmc) <- named_vector` | `pbmc.idents = series`; the index names the cells, all or some of them |
| `Idents(pbmc) <- "column"` | `pbmc.idents = "column"`; text is sorted, where Seurat keeps the order of appearance. Pass a `pd.Categorical` for an order of your own |
| `Cells(pbmc)` | `pbmc.cell_names()` |
| `Features(pbmc)` / `rownames(pbmc)` | `truecell.generics.features(pbmc)` |
| `LayerData(obj, "data")` | `truecell.generics.layer_data(obj, "data")` |
| `Layers(obj)` | `obj.get_assay().layers_list()` |
| `JoinLayers(obj)` | `obj.assays["RNA"] = obj.assays["RNA"].join_layers()` (returns a new assay) |
| `split(obj[["RNA"]], f = obj$batch)` | `obj.assays["RNA"] = obj.assays["RNA"].split_layers(f)` (returns a new assay; `counts` and `data`, as Seurat, or one with `layer=`) |
| `Embeddings(obj, "pca")` | `obj.embeddings("pca")` |
| `Loadings(obj, "pca")` | `truecell.generics.loadings(obj, "pca")` |
| `Loadings(dr) <- x` | `truecell.generics.set_loadings(dr, x)`; both set the *projected* loadings unless `projected=False` |
| `Stdev(obj, "pca")` | `truecell.generics.stdev(obj, "pca")` |
| `VariableFeatures(obj)` | `truecell.generics.variable_features(obj)` |
| `FetchData(obj, vars)` | `obj.fetch_data(vars)` |
| `AddMetaData(obj, df)` | `obj.add_meta_data(df)` |
| `WhichCells(obj, idents=)` | `obj.which_cells(ident=)`; numbers work, as in Seurat |
| `WhichCells(obj, expression = MS4A1 > 1)` | `obj.which_cells(expression="MS4A1 > 1")`; `downsample=`, `invert=` and `seed=` too |
| `subset(obj, subset = nFeature_RNA > 200 & type %in% c("B", "T"))` | `obj.subset(subset="nFeature_RNA > 200 & type in ['B', 'T']")` — rebind. A name with a hyphen goes in backticks |
| `RenameIdents(obj, ...)` | `obj.rename_idents({0: "T cell", ...})`, in place; levels in Seurat's order, new names first |
| `RenameCells(obj, add.cell.id = "s1")` | `obj.rename_cells(add_cell_id="s1")` — rebind |
| `merge(a, b)` | `a.merge(b)` — rebind. Union of genes and assays, as Seurat; the layers come joined, as after `JoinLayers`, and a layer only some objects have is dropped with a warning (rerun `normalize_data` / `scale_data`). For variable features per sample, as Seurat picks them after `merge`, `split_layers(sample, layer="counts")` first |
| `DietSeurat(obj, layers=, dimreducs=)` | `diet_truecell(obj, layers=, dimreducs=)` — **keep-lists**: no args drops every reduction and graph, in both tools |
| `ReorderIdent(obj, var)` | `obj.reorder_ident(var, reverse=False, afxn=np.mean)`, in place. R's `reverse` is a no-op; truecell's actually reverses |
| `DefaultAssay(obj) <- "ADT"` | `obj.default_assay = "ADT"`, or pass `assay="ADT"` to the call |
| `Read10X(dir)` | `truecell.io.read_10x(dir)` |
| `Read10X_h5(file)` | `truecell.io.read_10x_h5(file)` |
| `SplitObject(obj, split.by = "x")` | `truecell.split_object(obj, split_by="x")` (dict, first-appearance order) |
| `TopFeatures(obj[["pca"]], dim = 1)` | `truecell.top_features(obj.reductions["pca"], dim=1)` |
| `HVFInfo(obj)` | `truecell.hvf_info(obj)` |
| `ReadMtx`, `ReadSTARsolo`, `ReadParseBio` | `truecell.io.read_mtx`, `read_starsolo`, `read_parse_bio` |
| `Radius(img)` | `truecell.generics.radius(img)` |
| `GetTissueCoordinates(obj)` | `truecell.get_tissue_coordinates(obj)` |

## Function map

| Task | R (Seurat) | Python (truecell) |
|---|---|---|
| Create object | `CreateSeuratObject(counts, min.cells, min.features, names.field, names.delim)` | `create_truecell_object(counts, min_cells=, min_features=, names_field=, names_delim=)` |
| % mito | `PercentageFeatureSet(obj, pattern="^MT-")` | `percentage_feature_set(obj, pattern=r"^MT-")` |
| Normalize | `NormalizeData(obj, normalization.method, scale.factor)` | `normalize_data(obj, normalization_method=, scale_factor=)` |
| CLR (ADT) | `NormalizeData(obj, method="CLR", margin=2)` | `normalize_data(obj, normalization_method="CLR", margin=2)` |
| SCTransform | `SCTransform(obj, vars.to.regress="percent.mt")` | `sctransform(obj, vars_to_regress=["percent.mt"])` |
| HVGs | `FindVariableFeatures(obj, selection.method, nfeatures)` | `find_variable_features(obj, selection_method=, nfeatures=)` |
| Scale | `ScaleData(obj, features)` | `scale_data(obj, features=)` |
| SCT per sample | `obj[["RNA"]] <- split(obj[["RNA"]], f = obj$sample); SCTransform(obj)` | `obj.assays["RNA"] = obj.assays["RNA"].split_layers(obj.meta_data["sample"]); sctransform(obj)` |
| Shared SCT variable genes | `SelectSCTIntegrationFeatures(obj)` | `select_sct_integration_features(obj)` |
| SCT integration | `PrepSCTIntegration(list, anchor.features = genes)`, then `normalization.method = "SCT"` | `prep_sct_integration(objects, anchor_features=genes)`, then `normalization_method="SCT"` |
| Residuals of other genes | `GetResidual(obj, features)`, `FetchResiduals` | `get_residual(obj, features)`, `fetch_residuals` |
| SCT across a merge | `PrepSCTFindMarkers(obj)` | `prep_sct_find_markers(obj)` — run once after merging separately-SCTransformed objects |
| PCA | `RunPCA(obj, npcs)` | `run_pca(obj, n_pcs=)` |
| ICA / t-SNE | `RunICA` / `RunTSNE` | `run_ica` / `run_tsne` |
| Supervised PCA | `RunSPCA(obj, graph="wsnn")` | `run_spca(obj, graph="wsnn")` |
| GLM-PCA | `RunGLMPCA(obj, L=10)` | `glm_pca(obj, n_components=10, family="poisson"\|"nb")` |
| JackStraw | `JackStraw` / `ScoreJackStraw` | `jack_straw` / `score_jackstraw` |
| Neighbors | `FindNeighbors(obj, dims=1:10)` | `find_neighbors(obj, dims=range(10))` |
| Raw KNN, not graphs | `FindNeighbors(..., return.neighbor=TRUE)` | `find_neighbors(..., return_neighbor=True)` → `obj.neighbors["RNA.nn"]` |
| Cluster | `FindClusters(obj, resolution)` | `find_clusters(obj, resolution=, algorithm=)` |
| UMAP | `RunUMAP(obj, dims=1:10)` | `run_umap(obj, dims=range(10))` |
| WNN | `FindMultiModalNeighbors(reduction.list, dims.list)` | `find_multi_modal_neighbors(obj, reduction_list=, dims_list=)` |
| Harmony | `RunHarmony(obj, "batch")` | `run_harmony(obj, "batch")` or `integrate_layers(obj, method="harmony", group_by="batch")` |
| v5 integration | `IntegrateLayers(obj, method=CCAIntegration)` | `integrate_layers(obj, method="cca", group_by="batch")` |
| v4 anchors | `FindIntegrationAnchors(list)` → `IntegrateData(anchors)` | `find_integration_anchors(objs)` → `integrate_data(anchors)` |
| Transfer anchors | `FindTransferAnchors(reference, query, reference.reduction="pca")` | `find_transfer_anchors(reference, query, reference_reduction="pca")` |
| Transfer anchors, SCT | `FindTransferAnchors(..., normalization.method="SCT")` | `find_transfer_anchors(..., normalization_method="SCT")`, SCT assay active on the reference |
| Transfer labels | `TransferData(anchors, refdata=ref$celltype)` | `transfer_data(anchors, refdata="celltype")` |
| Map query | `MapQuery(anchors, query, reference, refdata=list(...))` | `map_query(anchors, refdata="celltype")` |
| Project UMAP | `ProjectUMAP(query, reference, reduction.model="umap")` | `project_umap(query, reference)` |
| Leverage / sketch | `LeverageScore` / `SketchData` / `ProjectData` | `leverage_score` / `sketch_data` / `project_data` |
| On-disk matrix | `write_matrix_dir` / `open_matrix_dir` (BPCells) | `write_lazy_matrix` / `open_lazy_matrix` |
| Save with counts on disk | `SaveSeuratRds(obj, file)` / `LoadSeuratRds(file)` | `save_truecell(obj, file)` / `load_truecell(file)`. The matrix folders stay where they are; `on_disk="move"` is Seurat's default |
| Hashing | `HTODemux` / `MULTIseqDemux` | `hto_demux` / `multiseq_demux` |
| Mixscape | `CalcPerturbSig` / `RunMixscape` / `MixscapeLDA` | `calc_perturb_sig` / `run_mixscape` / `mixscape_lda` |
| Markers | `FindMarkers(obj, ident.1)` | `find_markers(obj, ident_1=)` |
| Two conditions in a cell type | `FindMarkers(obj, "STIM", "CTRL", group.by="stim", subset.ident="B")` | `find_markers(obj, "STIM", "CTRL", group_by="stim", subset_ident="B")` |
| All markers | `FindAllMarkers(obj, only.pos, logfc.threshold)` | `find_all_markers(obj, only_pos=, logfc_threshold=)` |
| Conserved markers | `FindConservedMarkers(obj, ident.1, grouping.var)` | `find_conserved_markers(obj, ident_1=, grouping_var=)` |
| Pseudobulk | `AggregateExpression(obj, group.by)` | `aggregate_expression(obj, group_by=)` |
| DESeq2 / MAST / bimod | `FindMarkers(test.use="DESeq2"\|"MAST"\|"bimod")` | `find_markers(test_use="deseq2"\|"mast"\|"bimod")` — `deseq2`'s optional `sample_col=` sums each sample's cells first |
| Module / cell cycle | `AddModuleScore` / `CellCycleScoring` | `add_module_score` / `cell_cycle_scoring` |
| Spatial loaders | `LoadXenium` / `Load10X_Spatial` / `LoadNanostring` / `LoadVizgen` | `load_xenium` / `load_visium` / `load_cosmx` / `load_merscope` |
| Niches / SVF | `BuildNicheAssay` / `FindSpatiallyVariableFeatures` | `build_niche_assay` / `find_spatially_variable_features` |
| Plots | `DimPlot` / `FeaturePlot` / `VlnPlot` / `DoHeatmap` … | `dim_plot` / `feature_plot` / `vln_plot` / `do_heatmap` … |

## Idioms with no direct translation

**`DefaultAssay(obj) <- "ADT"`** — `obj.default_assay = "ADT"` (the same as
`obj.active_assay`). Calls left at `assay=None` use it, as Seurat's do; passing
`assay="ADT"` to the one call is the explicit form. One difference:
`sctransform` defaults to the active assay (an SCT assay is followed back to
its raw counts), where Seurat's `SCTransform` defaults to `"RNA"` whatever the
default assay is.

**`obj$col <- value`** — `obj.meta_data["col"] = value`, or
`obj.add_meta_data(series, col_name="col")`. A Series is matched to the cells
by name, as a named vector in R: cells it does not name keep the value an existing
column has. One that names no cell raises, as `AddMetaData` stops. Pass a list to
add by position.

**Adding an assay:**
```r
pbmc[["ADT"]] <- CreateAssayObject(counts = adt)
```
```python
from truecell.assay5 import create_assay5_object
obj.assays["ADT"] = create_assay5_object(counts=adt, feature_names=proteins,
                                         cell_names=obj.cell_names(), key="adt_")
```

**Splitting by batch** — `split_object(obj, split_by="batch")` gives a dict of objects,
as `SplitObject` gives a list. To split the *layers* of one object, as v5 workflows
do, assign the assay that comes back:

```python
f = obj.meta_data["batch"]                                  # a Series, matched by cell name
obj.assays["RNA"] = obj.assays["RNA"].split_layers(f)       # counts.<batch>, data.<batch>
obj.assays["RNA"] = obj.assays["RNA"].join_layers()         # and back
```

## Comparing the two tools honestly

If you are checking a port against R, these differences are real and expected.
Chasing them wastes days.

**Pass `nn.method = "rann"` on the R side.** Seurat's default neighbour search is
`annoy`, which is approximate; truecell's is exact. Comparing the defaults compares
two different neighbour tables and reports a difference belonging to `annoy`.
Skipping this once cost a verify script a false negative of 182 SNN edges.

**Hand both sides the same cell assignment** when testing anything downstream of
clustering. Otherwise a clustering difference surfaces as a DE difference and
gets blamed on the wrong function.

**Expect these, and do not report them as regressions:**

| Difference | Size | Why |
|---|---|---|
| Seurat's `FindClusters` partition | arm64 vs x86_64, where edge weights tie exactly | On one graph truecell gives Seurat's labels, but Seurat's arm64 build fuses a multiply-add that flips near-tied moves. truecell follows x86_64, as with `clara`. |
| Variable features | 1 of 2,000 | An exact tie at rank 2,000; standardized variances agree to ~1e-13. |
| SCTransform's model | None on PBMC 3k, PBMC 8k and ifnb. On 2,500 cells of PBMC 8k theta is up to 5.9 % off and 2,999 of 3,000 variable features are shared | The 2,000 genes it is fitted on are drawn as R draws them, but their weights come from an FFT, which rounds differently in R. |
| `add_module_score`, `cell_cycle_scoring`, `jack_straw` | none | The same control genes and permutations as Seurat: truecell draws from R's generator with Seurat's seed. |
| `leverage_score` on many cells, `sketch_data` | none against 6.0.1 | The same draws as Seurat 6.0.1. 5.5.1 drew the leverage sketch in another order, so its scores and cells differ from both. |
| JackStraw PC cutoff | none at `seed=0` | R seeds replicate `i` with `i`, so its answer is one fixed draw (14 on PBMC 3k), and truecell's default is the same one. It is still one draw: other seeds span 10–16 with mode 15. |
| Visium spot radius | truecell = half of Seurat's | `spot_diameter_fullres` is a diameter; Seurat stores it in a `radius` slot. Here Seurat is the one that is wrong. |
| R's `clara` | arm64 vs x86_64 | R's own function is architecture-dependent. truecell targets IEEE/x86_64 semantics on purpose. |
| Seurat's numbers on another machine | e.g. CITE-seq RNA clusters 16 on a Mac, 15 on Linux | Seurat's pipeline moves with the platform and its BLAS. Across an Apple M5 Pro and a Linux x86-64 machine, truecell's deterministic steps gave the same cells, genes, clusters and labels, and Seurat's moved. Compare the two tools on one machine; the tutorial index has both machines side by side. |

**And these should match, so investigate if they don't:** `avg_log2FC` (1.8e-15),
CLR (4.9e-15), Moran's I (1.6e-14), the object-model accessors (91 of 91 anchors
exact), eight of the nine DE tests reproducing Seurat's top 50 exactly (`roc` is
AUC-scored).

## A worked port

```r
library(Seurat)
pbmc <- CreateSeuratObject(Read10X(dir), project = "pbmc3k",
                           min.cells = 3, min.features = 200)
pbmc[["percent.mt"]] <- PercentageFeatureSet(pbmc, pattern = "^MT-")
pbmc <- subset(pbmc, subset = nFeature_RNA > 200 &
                              nFeature_RNA < 2500 & percent.mt < 5)
pbmc <- NormalizeData(pbmc)
pbmc <- FindVariableFeatures(pbmc, selection.method = "vst", nfeatures = 2000)
pbmc <- ScaleData(pbmc, features = rownames(pbmc))
pbmc <- RunPCA(pbmc, npcs = 50)
pbmc <- FindNeighbors(pbmc, dims = 1:10, nn.method = "rann")
pbmc <- FindClusters(pbmc, resolution = 0.5)
pbmc <- RunUMAP(pbmc, dims = 1:10)
markers <- FindAllMarkers(pbmc, only.pos = TRUE, min.pct = 0.25)
```

```python
import truecell
from truecell.io import read_10x

counts, genes, cells = read_10x(dir)
pbmc = truecell.create_truecell_object(counts=counts, feature_names=genes, cell_names=cells,
                                   project="pbmc3k", min_cells=3, min_features=200)
truecell.percentage_feature_set(pbmc, pattern=r"^MT-", col_name="percent.mt")

md = pbmc.meta_data
pbmc = pbmc.subset(cells=list(md.index[
    (md["nFeature_RNA"] > 200) & (md["nFeature_RNA"] < 2500) & (md["percent.mt"] < 5)]))

truecell.normalize_data(pbmc)
truecell.find_variable_features(pbmc, selection_method="vst", nfeatures=2000)
truecell.scale_data(pbmc, features=truecell.generics.features(pbmc))
truecell.run_pca(pbmc, n_pcs=50)
truecell.find_neighbors(pbmc, dims=range(10))
truecell.find_clusters(pbmc, resolution=0.5)
truecell.run_umap(pbmc, dims=range(10))
markers = truecell.find_all_markers(pbmc, only_pos=True, min_pct=0.25)
```

Both keep the same 2,638 barcodes — the same barcodes, not just the same count.

Full evidence: <https://genomicai.github.io/truecell/fidelity/>.
