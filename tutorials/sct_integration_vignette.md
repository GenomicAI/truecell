# Several samples with SCTransform: from raw counts to marker genes

This page takes raw counts of several samples to integrated clusters and their marker genes, with
[SCTransform](sctransform_vignette.md) as the normalization. Each step is one call, shown in R and
in Python, and the two tools' results are compared at the end.

The dataset is `ifnb` (Kang et al. 2018): 13,999 human blood cells in two samples. `CTRL` (6,548
cells) was left at rest, and `STIM` (7,451 cells) was treated with interferon-beta for six hours.
The treatment changes every cell type, so without a correction the cells group by sample first.

---

## When to choose this route

[The integration tutorial](integration_vignette.md) runs the same cells after log-normalization.
Both routes are sound. This is what separates them:

| | Log-normalization | SCTransform by sample |
|---|---|---|
| What removes sequencing depth | Division by each cell's total | A model of counts against depth, one for each sample |
| Variable genes | Chosen on all the cells, or for each sample | Chosen in each sample, then ranked by how many samples share them |
| What PCA and integration read | Scaled log values | Pearson residuals |
| Before marker genes | Nothing | `prep_sct_find_markers` |
| Time and memory | Least | More: about 30 s for these 13,999 cells |

- **Choose SCTransform** when the samples were sequenced to different depths, or when the first
  components of a log-normalized PCA follow depth rather than cell type.
- **Choose log-normalization** when you want the simplest route, when the counts are not UMI counts
  (the model is made for UMI counts), or when a method downstream expects log-normalized values.
- **Neither wins everywhere.** On `ifnb`, whose samples have almost the same depth (1,684 and 1,665
  counts in the median cell), log-normalization with CCA recovers the published cell types better
  at the same resolution (ARI 0.92 against 0.54), because SCTransform's clusters divide the
  monocytes and T cells further. The section on clusters shows it.

### Corrected counts are not reads

`sctransform` stores *corrected counts*: what the model expects each cell to show if every cell had
the sample's median depth. They are whole numbers and look like reads, but they are predictions:

- A cell with no read of a gene can get a count above 0. On `ifnb` that is 2,550 entries of 9.3
  million after step 5. It is few here because the samples are of similar depth. Deep and shallow
  cells in one sample give more of them, and `sctransform` warns when a gene gets them in 10 % or
  more of the cells. `keep_zeros=True` keeps those zeros.
- A single read in a deep cell can become 0. That happens to 469,052 entries here.

So use the `RNA` assay's raw counts for whatever needs reads: pseudobulk tests, a count model such
as DESeq2, or a statement such as "the gene was detected in 12 % of the cells".

---

## 1. Raw counts, one layer for each sample

**R (Seurat)**
```r
obj <- CreateSeuratObject(counts, min.cells = 3, meta.data = meta)
obj[["RNA"]] <- split(obj[["RNA"]], f = obj$stim)
```

**Python (Truecell)**
```python
import truecell

obj = truecell.create_truecell_object(counts, assay="RNA", min_cells=3,
                                      feature_names=genes, cell_names=cells, meta_data=meta)
obj.assays["RNA"] = obj.assays["RNA"].split_layers(obj.meta_data["stim"], layer="counts")
```

If each sample is an object of its own, `first.merge([second, third])` gives one object, with the
metadata column to split by.

## 2. SCTransform by sample, and PCA

**R (Seurat)**
```r
obj <- SCTransform(obj)
obj <- RunPCA(obj, npcs = 30)
```

**Python (Truecell)**
```python
truecell.sctransform(obj)
truecell.run_pca(obj, n_pcs=30)
```

Because the counts are split, each sample gets a model of its own, fitted on its own depth. The
assay `SCT` holds the corrected counts of all the cells, one list of 3,000 variable genes, and the
residuals of those genes.

A warning names 7 genes here (`MMP7`, `APOE`, `NUPR1`, `CXCL13`, `CH25H`, `HRASLS2`, `CCL18`). Each
is variable in one sample and in too few cells of the other to have a model there, so it has no
residuals and is left out, as in Seurat. `sctransform(obj, fill_missing=True)` keeps such genes,
with a residual of 0 in the sample without them. Do that when a cell type is in one sample only and
its genes matter to you.

## 3. Integration

**R (Seurat)**
```r
obj <- IntegrateLayers(obj, method = CCAIntegration, orig.reduction = "pca",
                       new.reduction = "cca", normalization.method = "SCT", dims = 1:30)
```

**Python (Truecell)**
```python
truecell.integrate_layers(obj, method="cca", group_by="stim", dims=30,
                          normalization_method="SCT")
```

`normalization_method="SCT"` makes the anchors use the residuals. Without it they would use
log-values of the corrected counts, and a warning says so. `method="rpca"` is faster and corrects
less, which suits samples that share only some cell types. `method="harmony"` works on the PCA and
needs no `normalization_method`.

## 4. Clusters and UMAP

**R (Seurat)**
```r
obj <- FindNeighbors(obj, reduction = "cca", dims = 1:30)
obj <- FindClusters(obj, resolution = 0.5)
obj <- RunUMAP(obj, reduction = "cca", dims = 1:30)
```

**Python (Truecell)**
```python
truecell.find_neighbors(obj, reduction="cca", dims=range(30))
truecell.find_clusters(obj, resolution=0.5)
truecell.run_umap(obj, reduction="cca", dims=range(30))
```

| | Clusters | ARI with the cell types | Samples mixed (0 to 1) |
|---|---|---|---|
| Before integration | 18 | 0.4267 | 0.4750 |
| **After integration** | 18 | **0.5375** | **0.9378** |

"Samples mixed" is the entropy of the samples within each cluster: 0 when every cluster holds one
sample, 1 when every cluster holds both equally. ARI is the adjusted Rand index, 1 when the
clusters are the published cell types.

**Before integration, by sample**

| R (Seurat) | Python (Truecell) |
|---|---|
| ![R, before](figures_sct_integration/r_01_before_by_sample.png) | ![Python, before](figures_sct_integration/py_01_before_by_sample.png) |

**After integration, by sample**

| R (Seurat) | Python (Truecell) |
|---|---|
| ![R, after](figures_sct_integration/r_02_after_by_sample.png) | ![Python, after](figures_sct_integration/py_02_after_by_sample.png) |

**After integration, by published cell type**

| R (Seurat) | Python (Truecell) |
|---|---|
| ![R, cell types](figures_sct_integration/r_03_after_by_celltype.png) | ![Python, cell types](figures_sct_integration/py_03_after_by_celltype.png) |

The two UMAPs are laid out by different programs from the same embedding, so the shapes agree and
the coordinates do not.

**Choose the resolution for the question.** The published labels have 13 types, and resolution 0.5
gives 18 clusters, five of them CD14 monocytes:

| Resolution | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 | 0.8 |
|---|---|---|---|---|---|---|
| Clusters | 7 | 8 | 13 | 14 | 18 | 19 |
| ARI with the cell types | 0.46 | 0.52 | **0.69** | 0.60 | 0.54 | 0.48 |

**Check each cluster's samples too.** Cluster 8 has 49 cells from `CTRL` and 581 from `STIM`, and
cluster 10 has 94 and 290. Their markers include `CCL8`, `IFI27` and `CXCL11`, which interferon
induces. They are monocytes that differ by treatment, and not cell types of their own.

## 5. One depth for all samples, then marker genes

**R (Seurat)**
```r
obj <- PrepSCTFindMarkers(obj)
markers <- FindAllMarkers(obj, assay = "SCT", only.pos = TRUE)
```

**Python (Truecell)**
```python
truecell.prep_sct_find_markers(obj)
markers = truecell.find_all_markers(obj, assay="SCT", only_pos=True)
```

Each sample's counts were corrected to that sample's median depth. `prep_sct_find_markers` corrects
them again to one depth, the smallest of the medians (1,665 here), so that a fold change between
samples is not a difference in sequencing. Run it once, before any test on the `SCT` assay.

The strongest markers by fold change, among genes seen in a quarter of the cluster or more:

| Cluster | Commonest cell type | Markers |
|---|---|---|
| 0 | CD4 Naive T | `LEF1`, `CD3G`, `SELL`, `AES`, `GIMAP5` |
| 1 | CD14 Mono | `VCAN`, `CLEC5A`, `S100A8`, `THBS1`, `PPIF` |
| 4 | B | `CD79A`, `MS4A1`, `CD79B`, `BLNK`, `C7orf50` |
| 5 | NK | `GNLY`, `FGFBP2`, `KLRC1`, `GZMH`, `PRF1` |
| 7 | CD16 Mono | `VMO1`, `PPM1N`, `FCGR3A`, `MS4A4A`, `MS4A7` |
| 12 | CD8 T | `GZMK`, `LAG3`, `CD8A`, `CD8B`, `CXCR3` |
| 14 | Mk | `TREML1`, `PF4`, `PPBP`, `TUBB1`, `ACRBP` |
| 17 | Eryth | `HBA1`, `HBA2`, `HBB`, `HBM`, `ALAS2` |

![The two strongest markers of each cluster](figures_sct_integration/py_04_markers.png)

### What the treatment does inside one cluster

Integration makes this question easy to ask: compare `STIM` with `CTRL` among the cells of one
cluster. In cluster 1, CD14 monocytes:

```python
inside = obj.meta_data["seurat_clusters"].astype(str) == "1"
obj.idents = obj.meta_data["stim"].astype(str).where(inside, "other")
response = truecell.find_markers(obj, "STIM", "CTRL", assay="SCT")
```

| Gene | log2 fold change | `STIM` cells with it | `CTRL` cells with it |
|---|---|---|---|
| `IFIT1` | 7.35 | 97.7 % | 2.7 % |
| `CXCL10` | 7.62 | 96.1 % | 3.3 % |
| `IFIT3` | 6.47 | 98.5 % | 5.2 % |
| `LY6E` | 4.84 | 99.4 % | 12.9 % |

These p-values treat cells as replicates. With one sample for each condition, as here, they describe
these two samples, not a population. With several samples for each condition, test
[pseudobulk](de_vignette.md) sums of the **raw** counts.

---

## The same numbers as Seurat

`ifnb_sct_integration_verify.R` runs the route in Seurat 6.0.1. Each tool starts from the raw counts
and chooses its own variable genes and clusters. For the markers both tools use truecell's
clusters. Seurat's neighbour searches are set to exact (`rann`), as truecell's are; its default is
approximate and moves clusters a little.

| Compared | Result |
|---|---|
| Variable genes | the same 3,000 |
| Residuals (50 genes, 500 cells) | largest difference 3.1e-13 |
| PCA, integrated embedding | correlation 1.0000000 on each of the 30 dimensions |
| Clusters, before and after integration | identical (ARI 1.0000) |
| Corrected counts after `prep_sct_find_markers` | the same total in every cell |
| Cluster markers | the same 30,081 rows; fold changes within 8.9e-16; log10 p within 3.2e-5 (relative) |
| Response to interferon | the same 6,809 genes, fold changes equal |

*Measured on 28 December 2026 with Seurat 6.0.1, on one Mac. On a computer whose Fourier transform
rounds differently, SCTransform can fit its model on other genes, and the values then move:
[what differs](https://genomicai.github.io/truecell/fidelity/) has the measurements.*

---

## Run it

```bash
Rscript tutorials/export_seuratdata.R ifnb                  # one time: the counts
python  tutorials/ifnb_sct_integration_tutorial.py          # the route, and clusters.csv for R
Rscript tutorials/ifnb_sct_integration_verify.R             # Seurat's side, about 4 minutes
python  tutorials/ifnb_sct_integration_tutorial.py --report # the comparison
python  tutorials/generate_sct_integration_plots.py         # truecell's figures
```

**Next:** [map new cells onto a reference made this way](sct_reference_vignette.md).

### API used

| Step | R (Seurat) | Python (Truecell) |
|---|---|---|
| Layers by sample | `split(obj[["RNA"]], f =)` | `assay.split_layers(column, layer="counts")` |
| Normalize | `SCTransform` | `sctransform` |
| Integrate | `IntegrateLayers(normalization.method = "SCT")` | `integrate_layers(normalization_method="SCT")` |
| One depth | `PrepSCTFindMarkers` | `prep_sct_find_markers` |
| Markers | `FindAllMarkers`, `FindMarkers` | `find_all_markers`, `find_markers` |
| Residuals of any gene | `FetchResiduals`, `GetResidual` | `fetch_residuals`, `get_residual` |

### References

- Kang HM, Subramaniam M, Targ S, et al. (2018) Multiplexed droplet single-cell RNA-sequencing using
  natural genetic variation. *Nature Biotechnology* 36, 89-94.
  <https://doi.org/10.1038/nbt.4042>
- Hafemeister C, Satija R (2019) Normalization and variance stabilization of single-cell RNA-seq data
  using regularized negative binomial regression. *Genome Biology* 20, 296.
  <https://doi.org/10.1186/s13059-019-1874-1>
- Stuart T, Butler A, Hoffman P, et al. (2019) Comprehensive integration of single-cell data. *Cell*
  177, 1888-1902. <https://doi.org/10.1016/j.cell.2019.05.031>
