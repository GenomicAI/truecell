# Reference mapping — label transfer (R Seurat vs Truecell)

A side-by-side port of Seurat's [reference mapping vignette](https://satijalab.org/seurat/articles/integration_mapping)
on the pancreatic-islet dataset (`panc8`): ~14,900 human islet cells profiled
across five technologies (CEL-seq, CEL-seq2, SMART-seq2, Fluidigm C1, inDrop).
Each technology is its own batch with its own capture chemistry, so the same
cell type looks measurably different from one to the next — which is exactly what
makes cross-technology **annotation transfer** a real test.

The task reference mapping solves: **you have an annotated atlas you trust (the
reference) and a new, unlabelled dataset (the query); borrow the atlas's labels
to annotate the query — without ever moving or re-clustering the reference.**
Unlike [integration](integration_vignette.md), which corrects several datasets
*onto each other*, mapping is deliberately asymmetric: the reference is fixed,
the query is projected into the reference's own PCA, and labels are carried
across scored mutual-nearest-neighbour anchors. Truecell ships the whole workflow,
and this walkthrough runs it against its Seurat reference on identical counts:

- **`find_transfer_anchors`** ↔ `FindTransferAnchors(reduction="pcaproject")` —
  project the query into the reference's PCA and find scored anchors.
- **`transfer_data`** ↔ `TransferData` — a per-query-cell weighted vote over the
  reference labels (`predicted.id` + `prediction.score.*`).
- **`map_query`** / **`project_umap`** ↔ `MapQuery` / `ProjectUMAP` — place the
  query in the reference's own UMAP, so the new cells land on the atlas you
  already know how to read.

> **Why this tutorial exists.** The whole reference-mapping stack
> (`find_transfer_anchors` / `transfer_data` / `map_query` / `project_umap`)
> landed with only synthetic `default_rng` fixtures for tests — two cell types, a
> planted batch block, balanced sizes. This is the first time it meets a real
> atlas with thirteen cell types (several of them rare), genuine cross-technology
> batch structure, and a Seurat reference to match. The projected embedding is not
> coordinate-comparable across tools (irlba-vs-scikit-learn PCA sign,
> uwot-vs-umap-learn transform) — but the transferred *labels* are a robust
> weighted argmax, so they compare **per cell**: does truecell assign each query
> cell the same `predicted.id` as Seurat, and does each tool recover the query's
> true cell type.

---

## Reference and query — one technology each

Seurat's vignette builds a multi-technology *integrated* reference. This tutorial
deliberately uses a **single-technology reference** and a **single-technology
query**, for two reasons: it isolates the label-transfer machinery from the
integration machinery the [integration tutorial](integration_vignette.md)
already checks, and it is still a genuine cross-chemistry transfer.

```
Reference: celseq2   2,285 cells   (tag-based CEL-seq2)     — all 13 cell types
Query:     smartseq2 2,394 cells   (full-length SMART-seq2) — all 13 cell types
```

Both technologies carry every one of the 13 annotated cell types, so the transfer
has a fair target for each. The query's own `celltype` labels ship with the data
but are **held back as ground truth** — never fed to the transfer — so the result
can be scored directly for *accuracy*, not merely for agreement with R.

`panc8` is a curated SeuratData object with no clean raw source, so both languages
read the **same counts**, exported once from R by `tutorials/export_seuratdata.R`
into a 10x-style matrix folder (byte-identical input and cell order, the same
discipline the [integration tutorial](integration_vignette.md) gets from the same
bridge).

---

## Step 1 · Load, split by technology, prep on one shared basis

Both objects are built from one gene universe (split from a single object, so the
reference and query share an identical feature set) and prepped the standard way.
One wrinkle keeps the cross-tool comparison fair, exactly as in the integration and
Mixscape tutorials: **both tools use the same variable features.** The Python run
writes the 2,000 reference HVGs it selected to `figures_refmap/hvg_features.txt`,
and the R script reads them back — so the only divergences left are the genuinely
method-level ones (PCA numerics, the anchor/weight kernels, kNN ties). The query
is only normalised: both tools scale it with the *reference's* means and SDs,
in the anchor search and again when they place it in the reference UMAP, so each
query cell is projected on its own, whatever else is in the query.

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr><td>

```r
# same exported counts Python reads
counts <- Read10X("~/.truecell_data/panc8")
full <- CreateSeuratObject(counts, min.cells = 3,
                           meta.data = meta)
reference <- subset(full, subset = tech == "celseq2")
query     <- subset(full, subset = tech == "smartseq2")

hvg <- readLines("figures_refmap/hvg_features.txt")
reference <- NormalizeData(reference, verbose = FALSE)
VariableFeatures(reference) <- hvg      # Python's HVGs
reference <- ScaleData(reference, features = hvg)
reference <- RunPCA(reference, features = hvg, npcs = 30)

query <- NormalizeData(query, verbose = FALSE)
```

</td><td>

```python
from truecell.datasets import panc8
from truecell.truecell import create_truecell_object
from truecell.preprocessing import (
    normalize_data, find_variable_features, scale_data)
from truecell.reduction import run_pca

counts, genes, cells, meta = panc8()
full = create_truecell_object(counts=counts, assay="RNA",
        min_cells=3, feature_names=genes,
        cell_names=cells, meta_data=meta)
reference = full.subset(cells=celseq2_cells)
query     = full.subset(cells=smartseq2_cells)

normalize_data(reference, assay="RNA")
find_variable_features(reference, assay="RNA", nfeatures=2000)
scale_data(reference, assay="RNA")
run_pca(reference, assay="RNA", n_pcs=30)   # writes hvg file

normalize_data(query, assay="RNA")
```

</td></tr>
</table>

---

## Step 2 · Transfer anchors and labels

`FindTransferAnchors(reduction="pcaproject")` projects the query through the
reference's PCA loadings — the principal axes are learned once on the reference
and the query is pushed through the same map, so batch-specific structure the
reference never saw simply lands nowhere. `TransferData` then turns the scored
anchors into a per-query-cell weighted vote over the reference's `celltype`.

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr><td>

```r
anchors <- FindTransferAnchors(
  reference = reference, query = query,
  reference.reduction = "pca", reduction = "pcaproject",
  features = hvg, dims = 1:30, nn.method = "rann")

predictions <- TransferData(
  anchorset = anchors, refdata = reference$celltype,
  dims = 1:30, k.weight = 50)
# predictions$predicted.id, $prediction.score.max, ...
```

</td><td>

```python
from truecell.transfer import find_transfer_anchors, transfer_data

anchors = find_transfer_anchors(
    reference, query, reference_reduction="pca",
    reduction="pcaproject", anchor_features=hvg,
    dims=30, k_anchor=5)

predictions = transfer_data(anchors, refdata="celltype",
                            k_weight=50)
# predictions["predicted.id"], ["prediction.score.max"], ...
```

</td></tr>
</table>

Both calls use Seurat's defaults: no anchor filter (`k.filter = NA`), and
weights on the query's projection before L2 normalisation. The R side searches
for neighbours exactly (`nn.method = "rann"`), as truecell does, in place of the
approximate default (annoy). Both also pass the reference PCA just computed
(`reference.reduction = "pca"`, `reference_reduction="pca"`), as `MapQuery`
needs; it is the PCA `FindTransferAnchors` would compute itself here. They pass
the reference's variable features too, which are the default anyway. Both tools find **2,654** anchors and transfer with high
confidence: mean `prediction.score.max` 0.988 (truecell) and 0.989 (Seurat).

---

## Step 3 · Score the transfer

Because the query's true `celltype` is known, the headline metric is plain
**accuracy** — the fraction of query cells whose transferred `predicted.id`
matches the truth — read per cell type. The Truecell result:

| cell type | support | recall ↑ |
|-----------|---:|---:|
| alpha | 1,008 | 0.996 |
| ductal | 444 | 0.989 |
| beta | 308 | 0.987 |
| gamma | 213 | 0.991 |
| acinar | 188 | 1.000 |
| delta | 127 | 0.961 |
| activated_stellate | 55 | 0.982 |
| endothelial | 21 | 1.000 |
| epsilon | 8 | 0.000 |
| macrophage | 7 | 1.000 |
| mast | 7 | 1.000 |
| quiescent_stellate | 6 | 0.667 |
| schwann | 2 | 1.000 |
| **overall** | **2,394** | **0.987** |

**2,363 of 2,394 query cells (98.7%) are annotated correctly.** Every abundant
cell type is recovered at 96% or better. Of the 31 cells missed, 8 are the
epsilon cells, none of which is recovered, and 2 are quiescent stellate cells
(4 of the 6 are right); the other 21 are spread over six abundant types. The
2,285-cell single-technology reference carries too few epsilon and quiescent
stellate cells to anchor them reliably, and the macro-averaged recall (0.89,
every class weighted equally) is what shows that tail. Seurat misses the same
cells, bar the one described below.

<table>
<tr><th>R — reference atlas (celseq2)</th><th>Truecell — reference atlas (celseq2)</th></tr>
<tr>
<td><img src="figures_refmap/r_01_reference_umap_celltype.png" width="420"/></td>
<td><img src="figures_refmap/py_01_reference_umap_celltype.png" width="420"/></td>
</tr>
</table>

`map_query` places the query into the reference's fitted UMAP, so the SMART-seq2
cells land on the CEL-seq2 atlas. As Seurat's `MapQuery` does, it first corrects
the query's projection into the reference PCA across the anchors
(`IntegrateEmbeddings`): each query cell moves by the anchor-weighted offset
between query and reference cells, which takes out the shift between the two
technologies. The corrected projection is stored as `ref.pca`, and the
reference's UMAP model places it as `ref.umap`, from each cell's nearest
reference cells in `ref.pca`'s dimensions: by cosine distance, as many as the
model was trained with (30 here), as Seurat's `MapQuery` searches them. On panc8, with exact neighbours
on the R side, `ref.pca` matches Seurat 6.0.1's to 1.1e-7 (values reach 84), the
correction moves single PCA coordinates by up to 23 units, and every query cell is placed
from the same 30 reference cells as in Seurat 6.0.1. Seurat 5.5.1's own `ref.pca`
differs from 6.0.1's by 8e-2, so against 5.5.1 the gap is 8e-2 and 2,392 of the
2,394 cells share the 30 reference cells. `panc8_reference_mapping_verify.R`
writes Seurat's side, and the tutorial's `--umap` run compares. Coloured by the transferred label (left) and by the
held-out truth (right), the two agree wherever the transfer succeeded — the
projection is a visual read of the accuracy above:

<table>
<tr><th>Truecell — query projected, predicted label</th><th>Truecell — query projected, true label</th></tr>
<tr>
<td><img src="figures_refmap/py_02_query_projected_predicted.png" width="420"/></td>
<td><img src="figures_refmap/py_03_query_projected_truth.png" width="420"/></td>
</tr>
</table>

---

## The headline · R-vs-Python concordance

Because the transferred labels are directly comparable per cell — both tools pick
a `predicted.id` from the same reference label set — the concordance is a plain
**per-cell label agreement**, alongside each tool's accuracy against the known
`celltype`. All computed from Seurat's `predicted.id` in the verify script's
`r_calls.csv`.

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at cb68821, 21 Dec 2026).**

| Comparison | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| `FindTransferAnchors` anchors, truecell / Seurat (counts; the pairs were not compared) | 2,654 / 2,654 | 2,654 / 2,654 |
| Same `predicted.id` per cell | **0.9996** (2,393 / 2,394) | **0.9996** (2,393 / 2,394) |
| Accuracy vs truth, truecell / Seurat | **0.9871** / **0.9875** | **0.9871** / **0.9875** |
| Mean `prediction.score.max`, truecell / Seurat | 0.9884 / 0.9886 | 0.9884 / 0.9886 |
| `map_query` `ref.pca`, largest difference up to sign | 8.2e-02 | 1.1e-07 |
| Placed from the same 30 reference cells | 99.92 % | 100.00 % |
| Same reference type around the cell in each UMAP | 99.75 % | 99.71 % |

The `ref.pca` row and the last one were measured again on 22 Dec 2026. Two changes
moved them: `normalize_data` adds a cell's fractional counts in the order Seurat does
(#236), and the tutorial finds its anchors in the reference's stored PCA (#225). The
first changes the reference's PCA only by rounding (7e-12), which is enough for UMAP
to lay the same clusters out differently.

The two Seurat versions give the same labels on all 2,394 query cells; the
`map_query` rows differ because Seurat 5.5.1's `ref.pca` differs from 6.0.1's
by as much as truecell's does.

**truecell and Seurat annotate the query the same way.** They find the same
number of anchors, 2,654 (counts only; the pairs were not compared on 21 Dec),
and give 2,393 of the 2,394 query cells the same label.

Not re-measured on 21 Dec (earlier runs; today's handoff holds no per-cell
truecell scores and only annoy-weighted R labels): the one cell that differs is
split between types (truecell scored it alpha 0.44, ductal 0.32, acinar 0.16),
so a change in which anchors weigh in tips it. The change most likely comes
from Seurat's weighting step: `TransferData` finds each query cell's
nearest anchors with annoy, an approximate search, and has no argument to change
that. Run with an exact search on the R side as well, all 2,394 labels matched
and every `prediction.score.max` agreed within 1e-8.

**A defect this benchmark did not show.** An earlier version of this tutorial
reported 98.87 % agreement against a non-default Seurat call (`k.filter = 200`).
truecell then scaled the query with the query's own means and SDs and
L2-normalised the data before the PCA, where Seurat scales the query with the
reference's statistics and never reads the query's own scaled data. On a query
with every cell type in it the two roughly agree, which is why this benchmark
looked fine. On a query of one cell type they do not: truecell got 41 % of such
a query right where Seurat gets 100 %
([#172](https://github.com/GenomicAI/truecell/issues/172)). It now follows
Seurat step for step, and `tests/test_transfer_vs_seurat.py` checks that on
balanced, skewed and one-type queries, with the anchor filter on and with
`reduction = "cca"`, against stored Seurat 6.0.1 results. The UMAP placement
had the same defect, and one more: it projected the query's own scaled data,
leaving out any reference PCA gene the query had not scaled without a word, and
it skipped `MapQuery`'s correction across the anchors. It too now follows
Seurat, and the same test file checks `ref.pca` against Seurat's
([#173](https://github.com/GenomicAI/truecell/issues/173)).

---

## Running it yourself

```bash
Rscript tutorials/export_seuratdata.R panc8            # one-time counts export (~117 MB SeuratData pkg)
python  tutorials/panc8_reference_mapping_tutorial.py  # writes HVGs, prints accuracy + per-class recall
Rscript tutorials/panc8_reference_mapping_verify.R     # Seurat reference → r_calls.csv + r_*.png
python  tutorials/panc8_reference_mapping_tutorial.py --umap  # re-run → the R-vs-Python concordance, map_query's included
python  tutorials/generate_refmap_plots.py             # Truecell figures → figures_refmap/py_*.png
```

**Figures** (`tutorials/figures_refmap/`, `r_*` = R Seurat, `py_*` = Truecell):

| Figure | Description |
|---|---|
| `py_01_reference_umap_celltype.png` | The reference atlas UMAP, by cell type — the space the query maps into |
| `py_02_query_projected_predicted.png` | The query projected into the reference UMAP, by transferred label |
| `py_03_query_projected_truth.png` | The same projection, by the held-out true label |
| `py_04_perclass_recall.png` | Per-cell-type transfer recall vs support — where it works, where it is noisy |

---

## R Seurat → Truecell API

| Task | R (Seurat) | Python (Truecell) |
|------|-----------|-----------------|
| Transfer anchors | `FindTransferAnchors(reference, query, reduction="pcaproject", dims=1:30)` | `find_transfer_anchors(reference, query, reduction="pcaproject", dims=30)` |
| Transfer labels | `TransferData(anchors, refdata=reference$celltype)` | `transfer_data(anchors, refdata="celltype")` |
| Impute expression | `TransferData(anchors, refdata=GetAssayData(reference)[genes, ])` | `transfer_data(anchors, refdata=ref_expr, refdata_features=genes)` |
| Project into reference UMAP | `ProjectUMAP(query, query.reduction="ref.pca", reference, reference.reduction="pca", reference.dims=<the anchors' dims>, reduction.model="umap")` | `project_umap(query, reference, query_reduction="ref.pca")` (over the anchors' dims, which `ref.pca` records; without `query_reduction` it projects the query's `data` first) |
| Map query (annotate + place) | `MapQuery(anchors, query, reference, refdata=list(id="celltype"), reference.reduction="pca", reduction.model="umap")` | `map_query(anchors, refdata="celltype")` |
| CCA transfer space (cross-modality) | `FindTransferAnchors(..., reduction="cca")` | `find_transfer_anchors(..., reduction="cca")` |

---

## References

Baron M, Veres A, Wolock SL, et al. (2016) **A single-cell transcriptomic map of
the human and mouse pancreas reveals inter- and intra-cell population structure.**
*Cell Systems* 3, 346-360. <https://doi.org/10.1016/j.cels.2016.08.011>

Stuart T, Butler A, Hoffman P, et al. (2019) **Comprehensive integration of
single-cell data.** *Cell* 177, 1888-1902. <https://doi.org/10.1016/j.cell.2019.05.031>
