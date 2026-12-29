# Mapping cells onto an SCT-integrated reference

This page builds one annotated reference from three technologies with SCTransform and integration,
then maps the cells of a fourth technology onto it and gives each a cell type. The steps are shown
in R and in Python, and the two tools' results are compared.

The dataset is `panc8`: human pancreatic islet cells, with published cell types. The technologies
differ a lot in depth, which is what makes the exercise worth doing:

| Technology | Cells | Counts in the median cell | Role |
|---|---|---|---|
| CEL-seq | 1,004 | 8,845 | reference |
| CEL-seq2 | 2,285 | 19,126 | reference |
| Fluidigm C1 | 638 | 1,493,284 | reference |
| SMART-seq2 | 2,394 | 295,352 | **query**: its cell types are held back to score the result |

[The reference mapping tutorial](refmap_vignette.md) maps the same query onto CEL-seq2 alone, after
log-normalization, and explains how label transfer works. Read it first if mapping is new to you.

---

## 1. SCTransform on each technology

**R (Seurat)**
```r
objects <- lapply(objects, SCTransform)
```

**Python (Truecell)**
```python
import truecell

for obj in objects:
    truecell.sctransform(obj)
```

## 2. Integrate them into one reference

**R (Seurat)**
```r
genes     <- SelectIntegrationFeatures(objects, nfeatures = 3000)
objects   <- PrepSCTIntegration(objects, anchor.features = genes)
anchors   <- FindIntegrationAnchors(objects, anchor.features = genes, dims = 1:30,
                                    normalization.method = "SCT")
reference <- IntegrateData(anchors, normalization.method = "SCT", dims = 1:30)
reference <- RunPCA(reference, npcs = 30)
```

**Python (Truecell)**
```python
genes = truecell.select_integration_features(objects, nfeatures=3000)
ready = truecell.prep_sct_integration(objects, anchor_features=genes)
anchors = truecell.find_integration_anchors(ready, genes, dims=30, normalization_method="SCT")
reference = truecell.integrate_data(anchors)
truecell.run_pca(reference, n_pcs=30)
```

`prep_sct_integration` gives every object the residuals of every chosen gene, also of those that are
not variable in it. `integrate_data` returns an object whose active assay, `integrated`, holds the
corrected residuals. This uses `integrate_data` and not `integrate_layers` because mapping needs a
PCA with gene loadings to project new cells through, and `integrate_layers` corrects an embedding.

The reference also keeps one SCTransform model, that of its largest dataset (CEL-seq2). The query is
normalized with it.

| R (Seurat) | Python (Truecell) |
|---|---|
| ![R, by technology](figures_sct_reference/r_01_reference_by_tech.png) | ![Python, by technology](figures_sct_reference/py_01_reference_by_tech.png) |
| ![R, by cell type](figures_sct_reference/r_02_reference_by_celltype.png) | ![Python, by cell type](figures_sct_reference/py_02_reference_by_celltype.png) |

## 3. Map the query

**R (Seurat)**
```r
mapping <- FindTransferAnchors(reference, query, normalization.method = "SCT",
                               reference.reduction = "pca", dims = 1:30)
predictions <- TransferData(mapping, refdata = reference$celltype, dims = 1:30)
```

**Python (Truecell)**
```python
mapping = truecell.find_transfer_anchors(reference, query, normalization_method="SCT",
                                         reference_reduction="pca", dims=30)
predictions = truecell.transfer_data(mapping, "celltype")
```

**The query goes in as raw counts.** It needs no `sctransform` of its own: its residuals are computed
from its counts with the reference's model, so that both sides are on one scale. A query that has
been through `sctransform` gives the same result, because its raw counts are used anyway.

To draw the query in the reference's UMAP, run `run_umap(reference)` once and then
`map_query(mapping)`:

| R (Seurat) | Python (Truecell) |
|---|---|
| ![R, predicted types](figures_sct_reference/r_03_query_by_prediction.png) | ![Python, predicted types](figures_sct_reference/py_03_query_by_prediction.png) |

---

## How good are the labels?

**98.37 % of the 2,394 cells** get their published cell type.

| Cell type | Cells in the query | Recall |
|---|---|---|
| alpha | 1,008 | 0.991 |
| ductal | 444 | 0.993 |
| beta | 308 | 0.984 |
| gamma | 213 | 0.981 |
| acinar | 188 | 1.000 |
| delta | 127 | 0.961 |
| activated stellate | 55 | 1.000 |
| endothelial | 21 | 0.952 |
| epsilon | 8 | 0.250 |
| macrophage | 7 | 0.857 |
| mast | 7 | 1.000 |
| quiescent stellate | 6 | 0.167 |
| schwann | 2 | 1.000 |

- **Rare types are the weak spot.** Six of the eight epsilon cells and five of the six quiescent
  stellate cells get another label. Check rare types by their marker genes.
- **A bigger reference did not help here.** CEL-seq2 alone, log-normalized, gives 98.71 %
  ([tutorial 9](refmap_vignette.md)), 8 cells more. It already holds every cell type. Integrating
  several datasets pays when none of them holds all the types, or when each has few cells.
- **Read the score, but do not lean on it.** The mean prediction score is 0.98 for right labels and
  0.76 for wrong ones, and 99.5 % of the cells score 0.5 or more. Some wrong labels score close to 1,
  so a high score is not proof. A cell type that the reference lacks is given the nearest one it has.

![Prediction score, right and wrong labels](figures_sct_reference/py_04_scores.png)

---

## Against Seurat

`panc8_sct_reference_verify.R` runs the route in Seurat 6.0.1 from the same raw counts, with exact
neighbour searches (`rann`). Nothing is handed from one tool to the other.

| Compared | truecell | Seurat 6.0.1 |
|---|---|---|
| Integration genes in both | 2,977 of 3,000 | |
| Integration anchors | 7,925 | 7,932 |
| Reference PCA, worst of 30 correlations | 0.9958 | |
| Transfer anchors | 2,354 | 2,356 |
| Query's projection, worst of 30 correlations | 0.9944 | |
| **Cells labelled the same** | **2,391 of 2,394 (99.87 %)** | |
| Accuracy | 98.37 % | 98.33 % |

*Measured on 28 December 2026.*

### Why these are close and not equal

The difference comes from **five genes** of Fluidigm C1.

`sctransform` fits its model on 2,000 genes of each dataset. truecell draws the same 2,000 and gets
R's dispersion for each. For five of Fluidigm C1's (`SPARC`, `STC1`, `RGS1`, `CFB` and `CEACAM6`),
R's `glm.nb` then makes one more fit, which only serves to report a null deviance. That fit
diverges and stops with an error, the good result is lost with it, and the R package treats the gene
as if it had no overdispersion. These are genes with thousands of reads in a few cells, which deep
full-length data has and UMI data rarely does. SCTransform is made for UMI counts, and Fluidigm C1
and SMART-seq2 count reads.

truecell keeps its fit. Smoothing spreads the five genes' effect over their neighbours, so the
dispersions of nearly all genes move, by up to 2.4 %. As a check, truecell was made to drop the same
five fits. It then had the same 3,000 integration genes as Seurat, the same number of integration
anchors (7,932), 2,357 transfer anchors against 2,356, and the same label for all 2,394 cells.
CEL-seq and CEL-seq2 have no such gene, and their dispersions agree to 2e-10.

### The least variance of a query's gene

A residual is a count's distance from its expected value, divided by the expected standard
deviation. For genes with very low counts that deviation is close to 0, so SCTransform sets a floor
under the variance. The floor for a query differs from the one its reference was fitted with:

| | Rule | Here |
|---|---|---|
| The reference's model | (median non-zero count / 5)² | 0.1613 (CEL-seq2) |
| The query | (1 / 5)², whatever its counts are | **0.0400** |

Seurat 6.0.1 takes the median as 1 for every query, and so does truecell. With the reference's floor
in its place, 1.3 % of the query's residuals would change. `panc8_sct_reference_verify.R` checks
Seurat's side of this. The comparison above would not notice another floor in truecell, because the
five genes hide it. `tests/test_transfer_reduction_vs_seurat.py` does, on a small data set where the two
tools share one model.

---

## Run it

```bash
Rscript tutorials/export_seuratdata.R panc8                 # one time: the counts
python  tutorials/panc8_sct_reference_tutorial.py           # the route
Rscript tutorials/panc8_sct_reference_verify.R              # Seurat's side
python  tutorials/panc8_sct_reference_tutorial.py --report  # the comparison
python  tutorials/generate_sct_reference_plots.py           # truecell's figures
```

### API used

| Step | R (Seurat) | Python (Truecell) |
|---|---|---|
| Residuals for the chosen genes | `PrepSCTIntegration` | `prep_sct_integration` |
| Anchors between datasets | `FindIntegrationAnchors(normalization.method = "SCT")` | `find_integration_anchors(normalization_method="SCT")` |
| Reference | `IntegrateData(normalization.method = "SCT")` | `integrate_data(anchors)` |
| Mapping | `FindTransferAnchors(normalization.method = "SCT")` | `find_transfer_anchors(normalization_method="SCT")` |
| Labels | `TransferData` | `transfer_data` |
| Query in the reference's UMAP | `MapQuery` | `map_query` |

### References

- Stuart T, Butler A, Hoffman P, et al. (2019) Comprehensive integration of single-cell data. *Cell*
  177, 1888-1902. <https://doi.org/10.1016/j.cell.2019.05.031>
- Hafemeister C, Satija R (2019) Normalization and variance stabilization of single-cell RNA-seq data
  using regularized negative binomial regression. *Genome Biology* 20, 296.
  <https://doi.org/10.1186/s13059-019-1874-1>
