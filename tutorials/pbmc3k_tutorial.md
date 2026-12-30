# PBMC 3k Tutorial — R Seurat vs Truecell (Python)

A step-by-step translation of the official
[Seurat PBMC 3k tutorial](https://satijalab.org/seurat/articles/pbmc3k_tutorial)
into Python using the **Truecell** package.
Every R code block is paired with the equivalent Python code and both plots are
shown side by side so R users can follow along directly.

> **Dataset:** 3k PBMCs from a Healthy Donor — 10x Genomics (2016)  
> **R reference:** Seurat v5 · Hao et al. 2024  
> **Python:** Truecell

---

## Setup

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
library(Seurat)
library(dplyr)
library(patchwork)   # combine plots
library(ggplot2)     # theming
```

</td>
<td>

```python
# Data structures + analysis
from truecell.datasets import pbmc3k
from truecell.truecell import create_truecell_object
from truecell.preprocessing import (
    normalize_data, find_variable_features,
    scale_data, percentage_feature_set,
)
from truecell.reduction import run_pca
from truecell.neighbors import find_neighbors
from truecell.clustering import find_clusters
from truecell.umap import run_umap
from truecell.markers import find_markers, find_all_markers

# Plotting (mirrors Seurat's plotting API)
from truecell.plotting import (
    dim_plot, feature_plot, vln_plot,
    elbow_plot, feature_scatter,
    variable_feature_plot, dim_heatmap,
    do_heatmap, ridge_plot,
)

import matplotlib.pyplot as plt   # save / display figures
```

</td>
</tr>
</table>

> **Key difference:** R plots render to the graphics device automatically.
> Truecell functions return a `matplotlib.Figure` — display it in a Jupyter
> notebook (it shows inline), or save it with `fig.savefig("out.png")`.

---

## Step 1 · Load Data

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
# Read 10x sparse matrix from disk
pbmc.data <- Read10X(
  data.dir = "pbmc3k/filtered_gene_bc_matrices/hg19/"
)
# 32,738 genes × 2,700 cells
```

</td>
<td>

```python
# Downloads automatically to ~/.truecell_data/pbmc3k
# (or pass data_dir= to point at an existing folder)
counts, genes, cells = pbmc3k()
# counts : scipy.sparse.csc_matrix  (32,738 × 2,700)
# genes  : list[str]  – feature names
# cells  : list[str]  – barcode names
```

</td>
</tr>
</table>

---

## Step 2 · Create Object

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
pbmc <- CreateSeuratObject(
  counts     = pbmc.data,
  project    = "pbmc3k",
  min.cells  = 3,     # keep genes in ≥3 cells
  min.features = 200  # keep cells with ≥200 genes
)
# 13,714 features × 2,700 cells
```

</td>
<td>

```python
pbmc = create_truecell_object(
    counts       = counts,
    project      = "pbmc3k",
    min_cells    = 3,    # keep genes in ≥3 cells
    min_features = 200,  # keep cells with ≥200 genes
    feature_names = genes,
    cell_names    = cells,
)
# 13,714 features × 2,700 cells
print(pbmc)
# Truecell object — pbmc3k
#   2700 cells × 13714 features
#   Active assay: 'RNA'
```

</td>
</tr>
</table>

> **Naming:** `CreateSeuratObject` → `create_truecell_object`.
> Arguments use `_` instead of `.` (`min.cells` → `min_cells`).
> The returned object exposes the same slots: `pbmc.meta_data`, `pbmc.assays`, etc.

---

## Step 3 · QC Metrics & Violin Plot

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
# Percent mitochondrial reads
pbmc[["percent.mt"]] <- PercentageFeatureSet(
  pbmc, pattern = "^MT-"
)

# Violin plot of three QC metrics
VlnPlot(
  pbmc,
  features = c("nFeature_RNA",
               "nCount_RNA",
               "percent.mt"),
  ncol = 3
)
```

</td>
<td>

```python
# Percent mitochondrial reads
percentage_feature_set(
    pbmc, pattern=r"^MT-", col_name="percent.mt"
)

# Violin plot of three QC metrics
fig = vln_plot(
    pbmc,
    features=["nFeature_RNA", "nCount_RNA", "percent.mt"],
    ncol=3,
    figsize=(12, 4),
)
fig.savefig("qc_violin.png", dpi=150, bbox_inches="tight")
```

</td>
</tr>
<tr>
<td><img src="https://satijalab.org/seurat/articles/pbmc3k_tutorial_files/figure-html/qc2-1.png" width="420"/></td>
<td><img src="figures/01_qc_violin.png" width="420"/></td>
</tr>
</table>

> `vln_plot` accepts both gene names and metadata column names as `features`.
> The `group_by` argument (default: active idents) controls the x-axis grouping —
> same as R's `group.by`.

---

## Step 4 · QC Scatter Plots

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
plot1 <- FeatureScatter(
  pbmc,
  feature1 = "nCount_RNA",
  feature2 = "percent.mt"
)
plot2 <- FeatureScatter(
  pbmc,
  feature1 = "nCount_RNA",
  feature2 = "nFeature_RNA"
)
plot1 + plot2   # patchwork combines them
```

</td>
<td>

```python
fig1 = feature_scatter(
    pbmc, "nCount_RNA", "percent.mt"
)
fig2 = feature_scatter(
    pbmc, "nCount_RNA", "nFeature_RNA"
)
# Save individually or combine with matplotlib subplots
```

</td>
</tr>
<tr>
<td><img src="https://satijalab.org/seurat/articles/pbmc3k_tutorial_files/figure-html/qc2-2.png" width="420"/></td>
<td><img src="figures/02_qc_scatter.png" width="420"/></td>
</tr>
</table>

> R uses `patchwork`'s `+` operator to combine plots.
> In Python, pass `figsize` or use `matplotlib.gridspec` to arrange figures manually.

---

## Step 5 · Filter Cells

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
pbmc <- subset(
  pbmc,
  subset = nFeature_RNA > 200 &
           nFeature_RNA < 2500 &
           percent.mt < 5
)
# 2,638 cells retained
```

</td>
<td>

```python
md   = pbmc.meta_data
keep = (
    (md["nFeature_RNA"] > 200) &
    (md["nFeature_RNA"] < 2500) &
    (md["percent.mt"]   < 5)
)
pbmc = pbmc.subset(cells=list(md.index[keep]))
# 2,638 cells retained
```

</td>
</tr>
</table>

> `subset()` works in both languages. Python uses boolean pandas indexing;
> the result is identical (2,638 cells).

---

## Step 6 · Normalise Data

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
pbmc <- NormalizeData(
  pbmc,
  normalization.method = "LogNormalize",
  scale.factor = 10000
)
```

</td>
<td>

```python
normalize_data(
    pbmc,
    normalization_method = "LogNormalize",
    scale_factor         = 10000,
)
# Stored in pbmc.assays["RNA"].layers["data"]
```

</td>
</tr>
</table>

> Both apply `log1p(counts / total_counts × 10,000)`.
> Result is stored in the `data` layer of the active assay.

---

## Step 7 · Highly Variable Features

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
pbmc <- FindVariableFeatures(
  pbmc,
  selection.method = "vst",
  nfeatures = 2000
)

# Visualise
top10 <- head(VariableFeatures(pbmc), 10)
plot1 <- VariableFeaturePlot(pbmc)
plot2 <- LabelPoints(
  plot = plot1, points = top10, repel = TRUE
)
plot1 + plot2
```

</td>
<td>

```python
find_variable_features(
    pbmc,
    selection_method = "vst",
    nfeatures        = 2000,
)

# Visualise (labels top 10 automatically)
fig = variable_feature_plot(
    pbmc, label=True, n_label=10, repel=True
)
# Access the list:
hvg = pbmc.assays["RNA"].variable_features
top10 = hvg[:10]
print(top10)
```

</td>
</tr>
<tr>
<td><img src="https://satijalab.org/seurat/articles/pbmc3k_tutorial_files/figure-html/var_features-1.png" width="420"/></td>
<td><img src="figures/03_variable_features.png" width="420"/></td>
</tr>
</table>

> Both plots use **Standardized Variance** on the y-axis and a log10 x-axis, matching R's
> `VariableFeaturePlot`, and draw every gene at its own value.
> Truecell reproduces Seurat's `vst` algorithm faithfully: it fits the mean–variance LOESS on
> the **raw counts**, then ranks genes by the variance of the standardized values after
> clipping each to `sqrt(n_cells)` (the clip step that stops single-cell outliers from
> dominating).
> Both move the ten names apart: R's `LabelPoints(repel = TRUE)` with ggrepel, which
> starts from random jitter, and Truecell's `repel=True` with a deterministic placement
> worked out whenever the figure is drawn. Without `repel`, names that sit close
> together print over one another.
> **Top-10 gene overlap: 10/10 (100%)** — the same `PPBP, LYZ, S100A9, IGLL5, GNLY, FTL, PF4,
> FTH1, GNG11, S100A8` HVGs as the R tutorial.
> The LOESS is R's own interpolating surface, ported (kd-tree, vertex fits, cubic
> Hermite), so the statistics behind these ranks agree with Seurat 5.5.1 and 6.0.1 to
> 2.6e-13.

---

## Step 8 · Scale Data

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
all.genes <- rownames(pbmc)
pbmc <- ScaleData(pbmc, features = all.genes)
# Stores z-scores in pbmc[["RNA"]]@scale.data
```

</td>
<td>

```python
all_genes = pbmc.assays["RNA"]._all_feature_names
scale_data(pbmc, features=all_genes)
# Stored in pbmc.assays["RNA"].layers["scale.data"]
```

</td>
</tr>
</table>

---

## Step 9 · PCA

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
pbmc <- RunPCA(
  pbmc,
  features = VariableFeatures(pbmc),
  npcs     = 50
)

# The 30 genes with the largest loadings per PC
VizDimLoadings(pbmc, dims = 1:2, reduction = "pca")

# PCA scatter
DimPlot(pbmc, reduction = "pca")
```

</td>
<td>

```python
hvg = pbmc.assays["RNA"].variable_features
run_pca(pbmc, n_pcs=50, features=hvg,
        reduction_name="pca")

# The 30 genes with the largest loadings per PC
# viz_dim_loadings draws the genes VizDimLoadings draws
fig = viz_dim_loadings(pbmc, reduction="pca", dims=[1, 2])

# PCA scatter
fig = dim_plot(pbmc, reduction="pca", label=False)
```

</td>
</tr>
<tr>
<td><img src="https://satijalab.org/seurat/articles/pbmc3k_tutorial_files/figure-html/pca_viz-1.png" width="420"/></td>
<td><img src="figures/04_pca_loadings.png" width="420"/></td>
</tr>
<tr>
<td><img src="https://satijalab.org/seurat/articles/pbmc3k_tutorial_files/figure-html/pca_viz-2.png" width="420"/></td>
<td><img src="figures/05_pca_dimplot.png" width="420"/></td>
</tr>
</table>

> Both draw the 30 genes with the largest loadings per PC, in the same order;
> Seurat draws a point per gene, truecell a bar coloured by sign. Myeloid genes
> dominate PC1 (CST3, TYROBP, LST1, AIF1), with MALAT1 the one negative gene
> among its 30. `balanced=True`, as in Seurat, draws 15 from each end instead,
> which brings in the T-cell genes at the negative end (LTB, IL32, IL7R).

---

## Step 10 · Elbow Plot — Choose Dimensionality

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
ElbowPlot(pbmc)
# Elbow visible around PC 9–10
```

</td>
<td>

```python
fig = elbow_plot(pbmc, ndims=20)
# Elbow visible around PC 9–10
```

</td>
</tr>
<tr>
<td><img src="https://satijalab.org/seurat/articles/pbmc3k_tutorial_files/figure-html/elbow_plot-1.png" width="420"/></td>
<td><img src="figures/06_elbow_plot.png" width="420"/></td>
</tr>
</table>

| PC stdev (R · truecell, 21 Dec) | Seurat 5.5.1 | Seurat 6.0.1 |
|----|---|---|
| 1  | 7.0981 · 7.0981 | 7.0981 · 7.0981 |
| 2  | 4.4955 · 4.4955 | 4.4955 · 4.4955 |
| 10 | 1.8347 · 1.8348 | 1.8347 · 1.8348 |

---

## Step 11 · Find Neighbors & Cluster

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
pbmc <- FindNeighbors(pbmc, dims = 1:10)
pbmc <- FindClusters(
  pbmc,
  resolution = 0.5   # → 9 clusters
)
# pbmc$seurat_clusters holds the labels
```

</td>
<td>

```python
find_neighbors(pbmc, dims=range(10), k_param=20)
find_clusters(
    pbmc,
    resolution  = 0.5,   # → 9 clusters
    algorithm   = 1,     # 1 = Louvain, 4 = Leiden
    random_seed = 0,
)
# pbmc.meta_data["seurat_clusters"] holds labels
```

</td>
</tr>
</table>

> Both run Seurat's modularity optimiser: truecell's is a translation of Seurat's
> C++, with the same ten restarts and the same random stream. At
> `resolution = 0.5` each returns **9** clusters, numbered alike, and the two runs
> agree about 2,594 of the 2,638 cells (**ARI 0.957**). Given the same graph they
> would agree on every cell, so what is left comes from the graph, traced in the
> note below. The largest difference is the Naive CD4 T / CD8 T boundary: 683 and
> 297 cells here, 711 and 270 in Seurat.

### The whole sweep, not one point on it

Picking a resolution means running a few and comparing them, so a fidelity claim
pinned to a single setting says less than it looks like it does. The tutorial
runs `find_clusters(pbmc, resolution=[0.4, 0.8, 1.2, 0.5])` — Seurat's own
vector idiom — and scores every one against R:

| resolution | Seurat 5.5.1: clusters truecell · R, ARI, concordance | Seurat 6.0.1: clusters truecell · R, ARI, concordance |
|---:|---:|---:|
| 0.4 | 9 · 9, 0.9454, 0.9792 | 9 · 9, 0.9454, 0.9792 |
| **0.5** | **9 · 9, 0.9566, 0.9833** | **9 · 9, 0.9566, 0.9833** |
| 0.8 | 11 · 11, 0.9655, 0.9852 | 11 · 11, 0.9655, 0.9852 |
| 1.2 | 11 · 12, 0.9415, 0.9685 | 11 · 12, 0.9415, 0.9685 |

The cluster count matches at every resolution but 1.2. Agreement runs from 0.94
to 0.97 at the tutorial's seed, but one seed is one draw: over 30 clustering
seeds the medians are 0.968, 0.957, 0.909 and 0.943, and the spread at each
resolution is 0.03–0.07 wide (one offline sweep of seeds 0–29 at c0fea0e, #169, 19 Dec; not re-measured on 21 Dec). A single swapped variable feature, below, is
enough to move a boundary. Agreement used to fall from 0.90 to 0.80 as the
resolution rose, while the two tools ran different optimisers.

0.5 is given **last** on purpose. Seurat leaves the object on the last
resolution in the sequence, so every step below — UMAP, markers, annotation, the
handoff — sees exactly the partition it saw before this sweep existed. The four
outputs this tutorial writes are byte-identical to what it produced without it.

Each ARI now carries a **declared band** (`CLUSTER_BANDS`), for a reason: this
file documented ARI **0.938** at resolution 0.5 while measuring 0.899, across six
documents. The number had drifted — most likely with the graph fixes in #67–#71,
which moved cells between clusters — and with no band on it, nothing failed.
That is the same drift the DE tutorial's `deseq2 top50` band *did* catch at the
time (25 → 22). The bands were re-measured when `find_clusters` became Seurat's
optimiser, which raised every ARI in the table above, and again when vst's loess
became R's. They are now **floors**: a ceiling below 1 would fail the port for
agreeing *more* with Seurat. Each floor also sits under the spread of 30
clustering seeds (`CLUSTER_SEED_SPREAD`), so a change that only reshuffles the
clustering's random stream cannot fail one: the floors at 0.5 and 1.2 were
lowered to 0.90 and 0.88 for that reason, about 0.02 under their lowest seeds
(0.9175 and 0.9017).

What is left comes from the graph, not the clustering. Seurat's
`FindClusters`, given truecell's own SNN graph, returns truecell's labels
exactly, cell for cell, at all four resolutions. At 0.8 the tutorial's seed
sits at the top of the seed spread (0.966 against a median of 0.909); at most
seeds the gap there is one boundary inside the CD4 T continuum.
>
> Where it comes from is traceable: the two runs keep the **same 2,638
> barcodes** and agree on every per-gene VST statistic to floating point — mean
> 5.0e-15, variance 4.9e-15, `variance.expected` 2.6e-13, `variance.standardized`
> 2.6e-13, all relative — since the LOESS became R's interpolating surface (it
> differed by 2.5e-2 before). One of the 2,000 variable features still differs,
> and it is a tie, not an error: HEMGN and GINS2 have identical counts in these
> cells (2,623 zeros, fourteen 1s, one 3), so their scores are equal, and R puts
> GINS2 at rank 2,000 by one ulp of its own rounding. That one gene moves the PCA
> — matched \|r\| 0.9994 over the 10 dims clustering uses, stdev 3.1e-3; given
> Seurat's 2,000 features instead, everything after this step is Seurat's, cell
> for cell (see the last section) — which leaves the two SNN graphs 200
> entries apart (194,354 against 194,554), which moves the cells the two
> partitions disagree about.
>
> Run `Rscript tutorials/pbmc3k_verify.R` then
> `python tutorials/pbmc3k_tutorial.py --report` to reproduce every number in
> this note.

---

## Step 12 · UMAP

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
pbmc <- RunUMAP(pbmc, dims = 1:10)
DimPlot(pbmc, reduction = "umap")
```

</td>
<td>

```python
run_umap(pbmc, dims=range(10),
         reduction_name="umap", seed=42)
# label=False matches R's default (no centroid labels)
fig = dim_plot(pbmc, reduction="umap", label=False)
```

</td>
</tr>
<tr>
<td><img src="https://satijalab.org/seurat/articles/pbmc3k_tutorial_files/figure-html/umapplot-1.png" width="420"/></td>
<td><img src="figures/07_umap_clusters.png" width="420"/></td>
</tr>
</table>

> **Note — UMAP layout difference is expected, not a bug.**
> R Seurat uses the [`uwot`](https://github.com/jlmelville/uwot) UMAP implementation
> while Python uses [`umap-learn`](https://umap-learn.readthedocs.io). Both libraries
> apply the same UMAP algorithm but differ in initialisation strategy, nearest-neighbour
> graph construction, and optimisation details. As a result, the **spatial arrangement**
> of clusters will look different even with the same random seed — clusters may be
> rotated, reflected, or positioned further apart. This is a known and well-documented
> difference between the two libraries and does **not** indicate an error in the
> analysis. The important thing is that the **same 9 biologically meaningful clusters**
> are recovered in both. Both tools number clusters by size, and all nine come out
> numbered alike (see Step 17).

---

## Step 13 · Feature Plots — Canonical Markers

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
FeaturePlot(
  pbmc,
  features = c(
    "MS4A1", "CD79A",
    "NKG7",  "GNLY",
    "FCGR3A","LYZ",
    "PPBP",  "CD8A",
    "IL7R"
  )
)
```

</td>
<td>

```python
fig = feature_plot(
    pbmc,
    features=[
        "MS4A1", "CD79A",
        "NKG7",  "GNLY",
        "FCGR3A","LYZ",
        "PPBP",  "CD8A",
        "IL7R",
    ],
    reduction = "umap",
    ncol      = 3,
    colormap  = "YlOrRd",
)
```

</td>
</tr>
<tr>
<td><img src="https://satijalab.org/seurat/articles/pbmc3k_tutorial_files/figure-html/unnamed-chunk-3-1.png" width="420"/></td>
<td><img src="figures/08_feature_plots.png" width="420"/></td>
</tr>
</table>

> **Note — minor visual differences are expected, not bugs.**
> The colours differ by choice: the Python call asks for a yellow→red gradient
> (`colormap="YlOrRd"`) and draws high-expression cells on top (`order=True`, truecell's
> default), while Seurat's `FeaturePlot` defaults to light grey→blue with `order = FALSE`.
> Cells with zero expression are rendered in light gray in both R and Truecell.
> The **spatial layout** of the underlying UMAP differs for the same reason described
> in Step 12 (different UMAP implementations), but the **gene expression patterns are
> biologically identical**: MS4A1/CD79A in B cells, NKG7/GNLY in NK cells, LYZ/FCGR3A
> in monocytes, PPBP in platelets, CD8A in CD8 T cells, and IL7R in T cells.

---

## Step 14 · Violin Plots — Marker Expression

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
VlnPlot(
  pbmc,
  features = c("MS4A1", "CD79A")
)
VlnPlot(
  pbmc,
  features = c("NKG7", "PF4"),
  slot = "counts",
  log  = TRUE
)
```

</td>
<td>

```python
# Matches R's first VlnPlot call (MS4A1 + CD79A)
fig = vln_plot(
    pbmc,
    features=["MS4A1", "CD79A"],
    figsize=(12, 4),
)

# Matches R's second VlnPlot call (raw counts)
fig = vln_plot(
    pbmc,
    features=["NKG7", "PF4"],
    layer="counts",   # slot="counts" in R
    figsize=(12, 4),
)
```

</td>
</tr>
<tr>
<td><img src="https://satijalab.org/seurat/articles/pbmc3k_tutorial_files/figure-html/markerplots-1.png" width="420"/></td>
<td><img src="figures/09_marker_violins.png" width="420"/></td>
</tr>
<tr>
<td><img src="https://satijalab.org/seurat/articles/pbmc3k_tutorial_files/figure-html/markerplots-2.png" width="420"/></td>
<td><img src="figures/09b_marker_violins_counts.png" width="420"/></td>
</tr>
</table>

> Both show cluster-specific marker expression.
> The `layer` argument in Truecell maps directly to Seurat's `slot` argument.

---

## Step 15 · Find Markers

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
# Markers for one cluster
cluster2.markers <- FindMarkers(
  pbmc, ident.1 = 2
)
head(cluster2.markers, 5)

# Markers for all clusters
pbmc.markers <- FindAllMarkers(
  pbmc,
  only.pos        = TRUE,
  min.pct         = 0.25,
  logfc.threshold = 0.25
)
pbmc.markers %>%
  group_by(cluster) %>%
  slice_max(n = 2, order_by = avg_log2FC)
```

</td>
<td>

```python
# Markers for one cluster
c2_markers = find_markers(
    pbmc, ident_1="2", only_pos=True
)
print(c2_markers.head(5))

# Markers for all clusters
all_markers = find_all_markers(
    pbmc,
    only_pos        = True,
    min_pct         = 0.25,
    logfc_threshold = 0.25,
)
top2 = (
    all_markers
    .groupby("cluster", group_keys=False)
    .apply(lambda x: x.nlargest(2, "avg_log2FC"))
)
print(top2)
```

</td>
</tr>
</table>

> Argument names use `_` instead of `.` (`ident.1` → `ident_1`,
> `only.pos` → `only_pos`). The returned `DataFrame` has the same columns:
> `p_val`, `avg_log2FC`, `pct.1`, `pct.2`, `p_val_adj`, `cluster`, `gene`.

---

## Step 16 · Expression Heatmap

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
top10 <- pbmc.markers %>%
  group_by(cluster) %>%
  top_n(n = 10, wt = avg_log2FC)

DoHeatmap(pbmc, features = top10$gene) +
  NoLegend()
```

</td>
<td>

```python
top10_genes = (
    all_markers
    .groupby("cluster", group_keys=False)
    .apply(lambda x: x.nlargest(10, "avg_log2FC"))
    ["gene"].tolist()
)
top10_genes = list(dict.fromkeys(top10_genes))

fig = do_heatmap(pbmc, features=top10_genes)
```

</td>
</tr>
<tr>
<td><img src="https://satijalab.org/seurat/articles/pbmc3k_tutorial_files/figure-html/clusterHeatmap-1.png" width="420"/></td>
<td><img src="figures/10_marker_heatmap.png" width="420"/></td>
</tr>
</table>

> `do_heatmap` automatically sorts cells by cluster and draws a coloured cluster
> bar at the top — matching R's `DoHeatmap` layout.
> `NoLegend()` in R is handled by `do_heatmap`'s internal layout.

---

## Step 17 · Cell Type Annotation

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
new.cluster.ids <- c(
  "Naive CD4 T", "CD14+ Mono",
  "Memory CD4 T", "B",
  "CD8 T", "FCGR3A+ Mono",
  "NK", "DC", "Platelet"
)
names(new.cluster.ids) <- levels(pbmc)
pbmc <- RenameIdents(pbmc, new.cluster.ids)

DimPlot(
  pbmc,
  reduction = "umap",
  label     = TRUE,
  pt.size   = 0.5
) + NoLegend()
```

</td>
<td>

```python
cell_type_map = {
    "0": "Naive CD4 T",
    "1": "CD14+ Mono",
    "2": "Memory CD4 T",
    "3": "B",
    "4": "CD8 T",
    "5": "FCGR3A+ Mono",
    "6": "NK",
    "7": "DC",
    "8": "Platelet",
}
pbmc.rename_idents(cell_type_map)

fig = dim_plot(
    pbmc,
    reduction = "umap",
    label     = True,
    repel     = True,
    pt_size   = 0.5,
    title     = "UMAP — Cell Type Annotations",
)
```

</td>
</tr>
<tr>
<td><img src="https://satijalab.org/seurat/articles/pbmc3k_tutorial_files/figure-html/labelplot-1.png" width="420"/></td>
<td><img src="figures/11_umap_labeled.png" width="420"/></td>
</tr>
</table>

> Both tools number clusters by size, and all nine come out in the same order on
> both sides, so the map is Seurat's own. CD14+ Mono and Memory CD4 T are close:
> 480 and 473 cells here, 478 and 471 in Seurat. The two partitions agree at ARI
> 0.957 — see Step 11.
>
> Both put each label at the median of its cluster's cells. `repel=True` then moves
> a label only where it would overlap another, run off the panel, or cover more than
> half of a cluster's cells. Here that moves the labels of the small clusters off the
> cells they name: at its median, the "Platelet" label's box covered all 14
> platelets.

---

## Step 18 · Ridge Plot (Bonus)

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
RidgePlot(
  pbmc,
  features = c("LYZ", "NKG7",
               "MS4A1", "CD8A"),
  ncol = 2
)
```

</td>
<td>

```python
fig = ridge_plot(
    pbmc,
    features=["LYZ", "NKG7", "MS4A1", "CD8A"],
    ncol=2,
    figsize=(12, 8),
)
```

</td>
</tr>
<tr>
<td><img src="figures/r_12_ridge_plot.png" width="420"/></td>
<td><img src="figures/12_ridge_plot.png" width="420"/></td>
</tr>
</table>

> The published Seurat vignette prints no RidgePlot, so the R panel here is
> generated by [`pbmc3k_verify.R`](pbmc3k_verify.R) (standard PBMC 3k workflow).
> The curves are the same: one smoothing width and one height scale for all groups.
> Truecell puts the first group at the top, Seurat at the bottom.

---

## Quick Reference — API Translation

| Task | R (Seurat) | Python (Truecell) |
|------|-----------|-----------------|
| Create object | `CreateSeuratObject(counts, min.cells, min.features)` | `create_truecell_object(counts, min_cells, min_features)` |
| % mito genes | `PercentageFeatureSet(pbmc, pattern="^MT-")` | `percentage_feature_set(pbmc, pattern=r"^MT-", col_name=...)` |
| Normalise | `NormalizeData(pbmc, normalization.method, scale.factor)` | `normalize_data(pbmc, normalization_method, scale_factor)` |
| HVGs | `FindVariableFeatures(pbmc, selection.method, nfeatures)` | `find_variable_features(pbmc, selection_method, nfeatures)` |
| Scale | `ScaleData(pbmc, features)` | `scale_data(pbmc, features)` |
| PCA | `RunPCA(pbmc, features, npcs)` | `run_pca(pbmc, features, n_pcs)` |
| Neighbors | `FindNeighbors(pbmc, dims)` | `find_neighbors(pbmc, dims, k_param)` |
| Cluster | `FindClusters(pbmc, resolution)` | `find_clusters(pbmc, resolution, algorithm)` |
| UMAP | `RunUMAP(pbmc, dims)` | `run_umap(pbmc, dims)` |
| Markers | `FindMarkers(pbmc, ident.1)` | `find_markers(pbmc, ident_1)` |
| All markers | `FindAllMarkers(pbmc, only.pos, logfc.threshold)` | `find_all_markers(pbmc, only_pos, logfc_threshold)` |
| Rename idents | `RenameIdents(pbmc, new.ids)` | `pbmc.rename_idents(mapping_dict)` |
| Subset | `subset(pbmc, subset = condition)` | `pbmc.subset(cells=keep_list)` |
| Get expression | `FetchData(pbmc, vars)` | `pbmc.fetch_data(vars)` |
| Access metadata | `pbmc@meta.data` | `pbmc.meta_data` |
| Access assay | `pbmc[["RNA"]]` | `pbmc.assays["RNA"]` |
| Active idents | `Idents(pbmc)` | `pbmc.idents` |

### Plotting API Translation

| R (Seurat) | Python (Truecell) | Key argument changes |
|-----------|-----------------|---------------------|
| `VlnPlot(pbmc, features, ncol, slot)` | `vln_plot(pbmc, features, ncol, layer)` | `slot` → `layer` |
| `FeaturePlot(pbmc, features, order)` | `feature_plot(pbmc, features, order)` | same |
| `DimPlot(pbmc, reduction, label, pt.size)` | `dim_plot(pbmc, reduction, label, pt_size)` | `.` → `_` |
| `ElbowPlot(pbmc)` | `elbow_plot(pbmc)` | same |
| `FeatureScatter(pbmc, feature1, feature2)` | `feature_scatter(pbmc, feature1, feature2)` | same |
| `VariableFeaturePlot(pbmc)` | `variable_feature_plot(pbmc)` | same |
| `VizDimLoadings(pbmc, dims, reduction)` | `viz_dim_loadings(pbmc, dims, reduction)` | same |
| `DimHeatmap(pbmc, dims, cells, balanced)` | `dim_heatmap(pbmc, dims, cells, balanced)` | same, `nfeatures` too; with `balanced=False` truecell draws all `nfeatures` genes, where Seurat 6.0.1 draws two |
| `DoHeatmap(pbmc, features)` | `do_heatmap(pbmc, features)` | same |
| `RidgePlot(pbmc, features, ncol)` | `ridge_plot(pbmc, features, ncol)` | same |

### Plot output difference

```r
# R — plots render to graphics device automatically
VlnPlot(pbmc, features = "LYZ")
```

```python
# Python — functions return a Figure; display or save explicitly
fig = vln_plot(pbmc, features="LYZ")

# In a Jupyter notebook: just call the function — it displays inline
# To save:
fig.savefig("lyz_violin.png", dpi=150, bbox_inches="tight")
# To display interactively:
plt.show()
```

---

## Reproducing All Plots

```bash
git clone https://github.com/GenomicAI/truecell.git
cd truecell
uv venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
uv pip install -e ".[analysis]"
python tutorials/generate_plots.py     # Truecell plots -> tutorials/figures/
Rscript tutorials/pbmc3k_verify.R      # R Seurat RidgePlot + the numeric handoff
```

Every other R panel in this tutorial links the canonical
[Seurat vignette](https://satijalab.org/seurat/articles/pbmc3k_tutorial) image;
only the RidgePlot (which the vignette omits) is generated locally by
`pbmc3k_verify.R`.

## Checking the numbers, not the pictures

Because the R panels are canonical images, every step above is compared by
eye. `pbmc3k_verify.R` also writes a numeric handoff — per-cell QC and PCA
keyed by barcode, per-gene VST statistics, the marker table, and a set of
scalar anchors — which `--report` compares:

```bash
python tutorials/pbmc3k_tutorial.py    # writes the Python side
Rscript tutorials/pbmc3k_verify.R      # writes the R side
python tutorials/pbmc3k_tutorial.py --report
```

Neither side is pinned to the other: both run their own pipeline from the same
10x bytes, which is what makes the comparison worth anything. What it reports
on this dataset.

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at cb68821, 21 Dec 2026).**

| | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---|---|
| Cells surviving QC | **the same 2,638 barcodes**; nCount and nFeature exact, percent.mt to 5.3e-15 | **the same 2,638 barcodes**; nCount and nFeature exact, percent.mt to 5.3e-15 |
| VST per gene (13,714) | mean 5.0e-15 · variance 4.9e-15 · `variance.expected` 2.6e-13 · `variance.standardized` 2.6e-13, all relative | mean 5.0e-15 · variance 4.9e-15 · `variance.expected` 2.6e-13 · `variance.standardized` 2.6e-13, all relative |
| Variable features | **1,999 of 2,000 shared** (the other is an exact tie at rank 2,000), rank Spearman 1.0000 | **1,999 of 2,000 shared** (the other is an exact tie at rank 2,000), rank Spearman 1.0000 |
| PCA (10 dims) | matched \|r\| mean **0.9994**, min 0.9950, no reordering | matched \|r\| mean **0.9994**, min 0.9950, no reordering |
| kNN graph | **52,760 on both** (2,638 × 20) | **52,760 on both** (2,638 × 20) |
| Clusters | 9 vs 9 — **ARI 0.957**, concordance 0.983 (see Step 11) | 9 vs 9 — **ARI 0.957**, concordance 0.983 (see Step 11) |
| Markers, where the clusters hold identical cells | **identical gene sets** (151/151, 927/927 and 242/242), `avg_log2FC` to 4.9e-15, 5.3e-15 and 4.6e-14 respectively | **identical gene sets** (151/151, 927/927 and 242/242), `avg_log2FC` to 6.4e-15, 6.7e-15 and 4.6e-14 respectively |

**The tied gene is the whole difference.** `python tutorials/pbmc3k_tutorial.py --seurat-genes`
runs truecell on the 2,000 genes Seurat chose, GINS2 in place of HEMGN, and `--report` then
finds nothing else apart (22 Dec 2026):

| On Seurat's 2,000 variable features | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---|---|
| PCA (10 dims): matched \|r\| · largest stdev difference | **1.000000** · 1.1e-14 | **1.000000** · 3.6e-14 |
| SNN graph: edges · summed weights, relative difference | same · 1.7e-12 | same · 1.7e-12 |
| Clusters at resolution 0.4 · 0.5 · 0.8 · 1.2, ARI | **1 · 1 · 1 · 1** | **1 · 1 · 1 · 1** |
| Cell-type labels | **2,638 of 2,638** | **2,638 of 2,638** |
| Marker rows | **3,470 of 3,470**, `avg_log2FC` to 4.6e-14, p-values to 8.5e-14 decades | **3,470 of 3,470**, `avg_log2FC` to 4.6e-14, p-values to 8.5e-14 decades |

The last row of the first table is the one to read carefully. Three clusters — B cells, dendritic
cells and platelets — came out with exactly the same membership on both sides,
and on those three the differential expression agrees gene for gene and to
machine precision. So the marker differences elsewhere are downstream of the
clustering, not of the DE code.

Two notes on reading the report's marker table:

- **`top10 by p` is not the right column to judge where p ties.** R's Wilcoxon
  p-values underflow to exactly 0 for the strongest markers of three clusters on
  this dataset — 3, 2 and 5 genes in clusters 1, 3 and 8 (the report's
  `R ties@p=0` column), and none in the other six — so in those three clusters
  Seurat's own top-10 ordering is decided by its fold-change tie-break, not by p.
  `top10 by FC`, which both tools resolve exactly, runs 9–10 of 10.
- Building this handoff found a real defect in `find_all_markers`: it was
  missing Seurat's `return.thresh = 0.01`, so it returned rows Seurat does not.
  It now applies the same filter and breaks p-value ties on descending
  `avg_log2FC` the way `FindAllMarkers` does.

---

## References

> Hao Y, Stuart T, Kowalski MH, et al. (2024).
> **Dictionary learning for integrative, multimodal and scalable single-cell analysis.**
> *Nature Biotechnology*, 42, 293–304. https://doi.org/10.1038/s41587-023-01767-y

> Stuart T, Butler A, Hoffman P, et al. (2019).
> **Comprehensive Integration of Single-Cell Data.**
> *Cell*, 177(7), 1888–1902. https://doi.org/10.1016/j.cell.2019.05.031

> 10x Genomics (2016). *3k PBMCs from a Healthy Donor*.
> https://www.10xgenomics.com/resources/datasets/3-k-pb-mcs-from-a-healthy-donor-1-standard-1-1-0
