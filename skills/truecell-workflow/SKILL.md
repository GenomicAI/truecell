---
name: truecell-workflow
description: Use when running or debugging a standard single-cell RNA-seq analysis in truecell — loading 10x data, QC filtering, LogNormalize vs SCTransform, variable-feature selection, choosing how many PCs, clustering resolution, UMAP, and cell-type annotation. Covers the decisions the pipeline forces, not just the call order.
---

# The standard truecell workflow

Load the `truecell` skill first for the API contracts (in-place mutation, 0-based
`dims`, features × cells). This skill covers the choices each step demands.

## The whole pipeline

```python
import truecell
from truecell.io import read_10x

counts, genes, cells = read_10x("filtered_gene_bc_matrices/hg19/")
obj = truecell.create_truecell_object(
    counts=counts, feature_names=genes, cell_names=cells,
    project="sample", min_cells=3, min_features=200,
)

truecell.percentage_feature_set(obj, pattern=r"^MT-", col_name="percent.mt")

md = obj.meta_data
keep = (md["nFeature_RNA"] > 200) & (md["nFeature_RNA"] < 2500) & (md["percent.mt"] < 5)
obj = obj.subset(cells=list(md.index[keep]))

truecell.normalize_data(obj)
truecell.find_variable_features(obj, selection_method="vst", nfeatures=2000)
truecell.scale_data(obj)

truecell.run_pca(obj, n_pcs=50)
truecell.find_neighbors(obj, dims=range(10), k_param=20)
truecell.find_clusters(obj, resolution=0.5)
truecell.run_umap(obj, dims=range(10), seed=42)

markers = truecell.find_all_markers(obj, only_pos=True, min_pct=0.25, logfc_threshold=0.25)
```

## Step 1 — Load and build

`create_truecell_object(counts, ...)` wants **features × cells**. `min_cells=3`
drops genes seen in fewer than 3 cells; `min_features=200` drops cells with
fewer than 200 detected genes. Both are applied at construction, before anything
else, in `CreateSeuratObject`'s order: cells first, then genes counted over
the cells that are left. A gene is detected in a cell when its count is above
zero, as in Seurat, for these two filters and for `nFeature_RNA`; a zero stored
in a sparse matrix does not count. Counts on disk (a `LazyMatrix`) count stored
entries instead, as Seurat does for a BPCells matrix (see `truecell-at-scale`).
Thresholds that leave no gene or no cell raise a `ValueError`.

`meta_data=` is matched to the cells by its index, never by position: one that
names no cell is left out with a warning, so index it by cell name.

Sources: `truecell.io.read_10x(dir)` for a 10x matrix directory,
`truecell.datasets.*` for the cached benchmark datasets,
`truecell.compat.anndata.from_anndata(adata)` for an existing `.h5ad`. A pandas
DataFrame (genes as rows) works too, and names its genes and cells itself.

Construction writes `orig.ident`, `nCount_RNA`, `nFeature_RNA` into `meta_data`.
`orig.ident` and the starting identities come from the cell names as in Seurat:
the text before the first `_` (`names_field=1`, `names_delim="_"`), so
`S1_AAAC` gives `S1`. They are the project name instead when the names give one
value per cell (plain 10x barcodes), more than 100 values, or a name lacks the
field (with a warning).

## Step 2 — QC

```python
truecell.percentage_feature_set(obj, pattern=r"^MT-", col_name="percent.mt")   # mouse: r"^mt-"
truecell.percentage_feature_set(obj, pattern=r"^RP[SL]", col_name="percent.rb")
```

The pattern is a **Python regex** matched against feature names, so
`^MT-` — not R's `"^MT-"` with `grepl` semantics, though in practice they agree.
Check it caught something before filtering on it:

```python
assert obj.meta_data["percent.mt"].max() > 0, "pattern matched no genes — wrong case/species?"
```

A cell with no counts at all gets NaN, as in Seurat, so it fails a filter such as `< 5`.

There is no `subset(subset = expr)` string form. Build a mask over `meta_data`
and pass barcodes:

```python
md = obj.meta_data
obj = obj.subset(cells=list(md.index[(md["nFeature_RNA"] > 200) & (md["percent.mt"] < 5)]))
```

**Pick thresholds from the data, not from the tutorial.** 200 / 2500 / 5 % are
the PBMC 3k numbers. Plot first:

```python
fig = truecell.vln_plot(obj, ["nFeature_RNA", "nCount_RNA", "percent.mt"], ncol=3)
fig = truecell.feature_scatter(obj, "nCount_RNA", "percent.mt")
```

## Step 3 — Normalize: LogNormalize or SCTransform

Two arms. Do not mix them in one object's downstream steps.

**LogNormalize** (the default arm):

```python
truecell.normalize_data(obj, normalization_method="LogNormalize", scale_factor=10000)
truecell.find_variable_features(obj, selection_method="vst", nfeatures=2000)
truecell.scale_data(obj)                   # variable features only, as Seurat does
```

**SCTransform** (regularized NB Pearson residuals — one call replaces all three):

```python
truecell.sctransform(obj, vst_flavor="v2")     # writes an "SCT" assay, sets it default
truecell.run_pca(obj, n_pcs=50)                # then continue with more PCs, e.g. dims=range(30)
```

`vst_flavor="v2"` is Seurat 5's model and the default; `"v1"` is the 2019 one.
SCTransform normally supports **more PCs** downstream (30 rather than 10) because
the residuals carry more usable structure.

Running `sctransform` again (say, to add a covariate) refits the raw counts of
the assay the SCT model came from, even though SCT is now the active assay.
Seurat gets the same result because its default is always `assay = "RNA"`.

Regressing covariates out:

```python
truecell.scale_data(obj, vars_to_regress=["percent.mt", "nCount_RNA"])   # LogNormalize arm
truecell.sctransform(obj, vars_to_regress=["percent.mt"])                # SCT arm
```

A covariate is fitted as Seurat's `lm` fits it: a number as a number, a text or
categorical column (a batch label) as one indicator per level, a date as
seconds. A batch coded 1, 2, 3 is a number unless you make it categorical. A
missing or infinite value, or a text column with one value, raises, as it stops
Seurat; fill it in or drop those cells first. `scale_data` skips a name the meta
data lacks with a warning (and may name one of the genes it scales);
`sctransform` raises on it before fitting, as `SCTransform` does.

**The SCT assay's counts are not reads.** They are what the model expects at the median
depth, so in a shallow sample a gene can have counts in cells that had no read of it (XIST
in a male donor). Seurat does the same. `sctransform` warns and names the genes when that is
10 % or more of the cells and at least 10 of them; pass `sample_col=` when samples were fitted
together, so that each is looked at by itself. `keep_zeros=True` leaves the zeros in `counts` and `data`:

```python
truecell.sctransform(obj, sample_col="orig.ident")     # warns sample by sample
truecell.sctransform(obj, keep_zeros=True)             # a raw 0 stays 0
```

To say whether a gene was detected at all, read the raw counts of the RNA assay.

**Several samples:** split the counts by sample first
(`obj.assays["RNA"] = obj.assays["RNA"].split_layers(obj.meta_data["sample"])`) and
`sctransform` fits one model for each. After a *merge* of samples already transformed there
are no variable genes: set `merged.assays["SCT"].variable_features =
truecell.select_sct_integration_features(merged)` before `run_pca`.

**Merging several SCTransformed samples? Run `prep_sct_find_markers` first.**
SCTransform corrects each object's counts to *its own* median sequencing depth,
so a merge leaves the halves on different scales and a fold change across it
partly measures how deeply each batch was sequenced:

```python
merged = ctrl.merge(stim, add_cell_ids=["ctrl", "stim"])
truecell.prep_sct_find_markers(merged)      # once, before ANY find_markers on SCT
truecell.find_markers(merged, "0", "1", assay="SCT")
```

It is a no-op on a single-model object, so it is safe to call unconditionally.
The merged `scale.data` keeps the genes any sample scaled, if every sample's model fitted
them. The missing residuals come from the raw counts, so merge before dropping those.
Without it `find_markers` raises, as Seurat's does.
Bit-exact to Seurat's `PrepSCTFindMarkers`.

For protein (ADT) or hashtag assays use CLR, not LogNormalize — see
`truecell-multimodal` for the `margin` argument, which is the thing people get
wrong.

## Step 4 — Variable features

```python
truecell.find_variable_features(obj, selection_method="vst", nfeatures=2000)
hvg = truecell.generics.variable_features(obj)
fig = truecell.variable_feature_plot(obj)
```

`selection_method`:
- `"vst"` — default. Honours `nfeatures`.
- `"mvp"` / `"dispersion"` — honours `mean_cutoff` and `dispersion_cutoff`
  instead, and **ignores `nfeatures`**. That split is Seurat's, not a quirk here.

Expect 1,999 of 2,000 genes to match R on PBMC 3k; the one that differs is an
exact tie at rank 2,000 (identical counts), which R breaks by one ulp.

## Step 5 — How many PCs

Three tools, in increasing cost:

```python
fig = truecell.elbow_plot(obj, ndims=50)                    # eyeball the knee
fig = truecell.dim_heatmap(obj, dims=list(range(1, 10)), cells=500)   # PCs 1-9: the PC plots count from 1
js = truecell.jack_straw(obj, dims=20, num_replicate=100)   # permutation test
scores = truecell.score_jackstraw(obj, dims=20)               # default 5, Seurat's 1:5
```

`jack_straw` takes a PCA only (any name), and raises on ICA, sPCA or a corrected
reduction, and on an SCT assay, as Seurat does. After `sctransform`, use the elbow plot.

On PBMC 3k both tools keep **14 PCs**: truecell's default `seed=0` makes the
permutations Seurat makes. Do not read the number as exact. With other seeds Seurat
lands on 10–16 PCs with mode 15, and truecell has the same spread over 60 seeds.

Being generous with PCs costs little; being stingy loses rare and similar populations.
10 PCs is Seurat's default and the PBMC 3k tutorial's answer, not a universal one.
**Try 30 before you decide a cell type is not there**: run `find_neighbors` with
`dims=range(30)`, then `find_clusters` again, and `run_umap` with the same `dims`. On the CBMC cord blood data no cluster is mainly
CD8 T cells at 10 or 15 PCs; at 30 there is one, which the surface proteins confirm.

## Step 6 — Graph and clusters

```python
truecell.find_neighbors(obj, dims=range(10), k_param=20)    # → graphs["RNA_nn"], ["RNA_snn"]

# Need the raw KNN rather than the graphs? Seurat's `return.neighbor`:
#   → neighbors["RNA.nn"], a `Neighbor` with .indices() and .distances().
#   Note the dot: RNA.nn for the Neighbor, RNA_nn / RNA_snn for the graphs.
#   Indices are 0-based; R's `Indices()` are 1-based. No graphs are built.
truecell.find_neighbors(obj, dims=range(10), return_neighbor=True)
truecell.find_clusters(obj, resolution=0.5, algorithm=1, random_seed=0)
```

- `dims=range(10)` is R's `1:10`.
- `algorithm`: **1** Louvain (default) · **2** Louvain with multilevel refinement ·
  **3** smart local moving · **4** Leiden. Leiden makes one run, as in Seurat; with
  `n_start=10` it keeps the best of ten, and the clusters depend less on the seed (mean ARI
  between two runs 0.98–1.00 against 0.95–0.96 on three datasets, at resolution 0.8).
- `resolution` up → more clusters. Sweep it rather than defending one value:

```python
for r in (0.2, 0.4, 0.6, 0.8, 1.0):
    truecell.find_clusters(obj, resolution=r)
    obj.meta_data[f"clusters_res{r}"] = obj.meta_data["seurat_clusters"]
```

Results land in `meta_data["seurat_clusters"]` **and** the active identity —
each `find_clusters` call overwrites both, which is why the sweep stashes a copy.

On the same SNN graph the partition is Seurat's, label for label: `find_clusters`
is Seurat's own optimiser, with its 10 restarts and its random stream. A cluster
difference against R therefore comes from the graph, so build R's with
`nn.method = "rann"` before comparing. `optimizer="igraph"` runs the single igraph
pass truecell used up to 1.2.

## Step 7 — UMAP

```python
truecell.run_umap(obj, dims=range(10), seed=42)          # from a reduction
truecell.run_umap(obj, graph="RNA_snn", seed=42)         # from a precomputed graph
# One of dims= and graph= is required, as in Seurat's RunUMAP; find_neighbors
# uses dims=range(10) and run_tsne dims=range(5) by default, Seurat's 1:10 and 1:5.
```

`n_neighbors=30` and `min_dist=0.3` are the Seurat defaults. UMAP is for looking
at, never for deciding: cluster on the graph, not on the 2-D coordinates.

## Step 8 — Markers and annotation

```python
markers = truecell.find_all_markers(obj, only_pos=True, min_pct=0.25, logfc_threshold=0.25)
top = markers.groupby("cluster").head(10)

fig = truecell.feature_plot(obj, ["MS4A1", "CD3D", "LYZ", "NKG7"], reduction="umap", ncol=2)
# do_heatmap draws scale.data, which holds the variable features only; scale the
# markers too, or those outside them are left out with a warning (as in Seurat).
truecell.scale_data(obj, features=list(set(truecell.generics.variable_features(obj)) | set(top["gene"])))
fig = truecell.do_heatmap(obj, list(top["gene"]))
fig = truecell.dot_plot(obj, canonical_markers)

obj.rename_idents({
    "0": "Naive CD4 T", "1": "CD14+ Mono", "2": "Memory CD4 T", "3": "B",
})
obj.meta_data["cell_type"] = obj.idents
```

`rename_idents` changes the active identity in place. The new names come first, in the
order the dictionary gives them, and plots and tables follow that order. The numbers
stay in `meta_data["seurat_clusters"]`; `obj.idents = obj.meta_data["seurat_clusters"]`
brings them back.

Full DE detail — all nine tests, pseudobulk, conserved markers — in
`truecell-differential-expression`.

## Common failures

| Symptom | Cause |
|---|---|
| `AttributeError: 'NoneType' object has no attribute …` | Rebound an in-place function: `obj = truecell.run_pca(obj)`. |
| `ValueError: No variable features …` from `run_pca` | No `find_variable_features` call on that assay. For a small panel, such as proteins, pass `features=` with all of them. |
| QC filter drops every cell | Filtered on a `percent.mt` column of all zeros — wrong pattern case for the species. |
| `KeyError: 'RNA_snn'` in `find_clusters` | `find_neighbors` not run, or run on a different assay; pass `graph_name=`. |
| `ValueError: … needs the 'scale.data' layer` from `run_pca` or `do_heatmap` | No `scale_data` call. Seurat's `RunPCA` and `DoHeatmap` stop the same way; nothing falls back to `data` any more. |
| `ValueError: … needs the 'counts' layer` from `find_variable_features` | vst fits on raw counts; the layer was dropped. Pass `layer=` to use another on purpose. (Split counts, `counts.x`, are fine: features are picked per part.) |
| `ValueError: … needs the 'counts' layer in one piece` | A function that cannot read split layers (`hto_demux`, `glm_pca`, `do_heatmap`): `obj.assays["RNA"] = obj.assays["RNA"].join_layers()`. |
| `ValueError: … needs the 'data' layer` from `scale_data`, `add_module_score`, `cell_cycle_scoring` or a plot | No `normalize_data` call, or log-normalised values that `from_anndata` put in `counts`: store them as `data` with `set_layer_data`. |
| `run_pca` gives noise | Scaled on too few features. |
| Off-by-one vs R | `dims=range(1, 11)` instead of `range(10)`. |
| Clusters differ from R's | Different graphs, not a clustering difference: R's default `annoy` search is approximate. Pass `nn.method = "rann"` in R. |
| Clusters change every run | `random_seed` / `seed` left at different values between runs. |
| Only ~2,000 genes in `scale.data` | Expected — `scale_data` defaults to variable features. Pass `features=truecell.generics.features(obj)` for all genes. |

## Reference runs

- [PBMC 3k guided clustering](https://genomicai.github.io/truecell/tutorials/pbmc3k_tutorial/) — this workflow end to end, with the R comparison at each step.
- [PBMC 8k subclustering](https://genomicai.github.io/truecell/tutorials/advanced_pbmc8k_subclustering/) — plus hierarchical gating and a second clustering pass on the T/NK compartment.
- [SCTransform](https://genomicai.github.io/truecell/tutorials/sctransform_vignette/) — the alternative arm, with the fitted model compared per gene.
