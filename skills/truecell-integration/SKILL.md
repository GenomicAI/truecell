---
name: truecell-integration
description: Use when combining single-cell datasets in truecell — batch correction with Harmony, CCA or RPCA via integrate_layers or the v4 anchor path, and reference mapping / label transfer with find_transfer_anchors, transfer_data, map_query and project_umap. Includes how to score whether the integration actually worked.
---

# Integration and reference mapping

Load the `truecell` skill first. Two distinct jobs:

- **Integration** — several datasets that should be one, batch effect removed.
  You keep all the cells.
- **Reference mapping** — one annotated reference, one unannotated query. The
  reference is not modified; the query gets labels and coordinates.

## Integration — the v5 path (use this)

```python
import truecell

obj = ref.merge(query, add_cell_ids=["ref", "query"])   # or one object holding both batches
obj.meta_data["batch"] = ["ref"] * len(ref) + ["query"] * len(query)

truecell.normalize_data(obj)
truecell.find_variable_features(obj)
truecell.scale_data(obj)
truecell.run_pca(obj, n_pcs=50)

truecell.integrate_layers(obj, method="harmony", orig_reduction="pca", group_by="batch")
# → obj.reductions["harmony"]

truecell.find_neighbors(obj, reduction="harmony", dims=range(30))
truecell.find_clusters(obj, resolution=0.5)
truecell.run_umap(obj, reduction="harmony", dims=range(30))
```

`method`: `"harmony"` · `"cca"` · `"rpca"`. Every method corrects
`orig_reduction` and writes a **new reduction of the same shape** — which is what
makes them interchangeable behind one call.

- `group_by=` is **required for every method**, not just Harmony.
- `new_reduction` defaults to the method name (`"harmony"`, `"cca"`, `"rpca"`).
- Downstream steps must be pointed at it: `find_neighbors(reduction="harmony",
  dims=range(30))` and `run_umap(reduction="harmony", dims=range(30))`.
  Forgetting that is the single most common way to "integrate" and see no
  change. Like Seurat, `run_umap` has no default `dims`, and `find_neighbors`
  uses the first 10 dimensions unless told otherwise.

Harmony directly:

```python
truecell.run_harmony(obj, group_by="batch", reduction="pca", dims=range(30),
                   reduction_name="harmony", theta=None, max_iter_harmony=10)
```

Needs `pip install truecell[integration]` (harmonypy 2 or newer; 0.x is another method and warns).
For the settings of Seurat's `HarmonyIntegration`, add `max_iter_cluster=20, epsilon_cluster=1e-5`.

### Choosing a method

| Method | When |
|---|---|
| `harmony` | Default. Fast, scales, robust across many batches. |
| `cca` | Batches with genuinely shared structure and modest cell numbers. Aggressive — can over-correct real biology. |
| `rpca` | Large datasets, or batches with limited cell-type overlap. Conservative. |

On the ifnb IFN-β benchmark Harmony and CCA reach batch mixing **0.991** and
**0.992**, and RPCA **0.915**, each within 0.003 of Seurat's own. RPCA's lower
figure is Seurat's too: on RPCA's graph, Seurat's clustering splits CD14
monocytes along the batch, and `find_clusters` returns that partition. Method
choice is about the data's shape, not about accuracy here.

With `cca` and `rpca` the smaller of two batches is corrected onto the larger.
Three or more follow Seurat's guide tree: anchors for every pair, the closest
pair first, then that result with the next. `sample_tree=[[-2, -3], [1, -1]]`
sets the order yourself, written as in R (−1 is the first batch in `group_by`,
1 the result of the first step). With many batches pass `reference=` (a 0-based
index): every other batch is then anchored to that one alone, which is faster.

## Integration — the v4 anchor path

Use when you want the corrected **expression matrix** rather than a corrected
embedding (`IntegrateData` semantics), or when reproducing a v4 pipeline.

```python
anchors = truecell.find_integration_anchors(
    [obj_a, obj_b], anchor_features=None, reduction="cca", dims=30,
    k_anchor=5, k_filter=200, k_score=30,
)
combined = truecell.integrate_data(anchors, new_assay="integrated", k_weight=100)
# integrate_data returns a NEW object — rebind it

# Or correct an existing embedding instead of the expression
# (`obj` holds both datasets' cells, under the names obj_a and obj_b use):
dr = truecell.integrate_embeddings(anchors, reduction=obj.reductions["pca"],
                                 new_reduction="integrated_dr")
```

The objects are combined in the order described above; `reference=0` corrects
every other object onto the first instead.

`reduction="cca"` or `"rpca"`. Each object must be normalized;
`find_integration_anchors` scales each object on the anchor features itself
(`scale=True`, as Seurat), without changing the objects, so objects that
scaled only their own variable features go in as they are. With
`scale=False` it uses `scale.data` as it is: with `"cca"`, each pair on the
anchor features both of its objects scaled, as Seurat does, with a warning that
names the others. SCTransform objects need `normalization_method="SCT"` (next
section). `dims=30` here is a **count**, not a
0-based range; `find_transfer_anchors` takes either.

`reduction="rpca"` reads each object's own `pca`, as Seurat does, so run it on
every object first, with at least `dims` components:

```python
features = truecell.select_integration_features([obj_a, obj_b], nfeatures=2000)
for batch in (obj_a, obj_b):
    truecell.scale_data(batch, features=features)
    truecell.run_pca(batch, n_pcs=30, features=features)
anchors = truecell.find_integration_anchors(
    [obj_a, obj_b], anchor_features=features, reduction="rpca", dims=30)
```

It uses the anchor features found in both objects' loadings, so a PCA on each
object's own variable features leaves some out. `integrate_layers(method="rpca")`
needs none of this: it runs a PCA per batch itself, as `RPCAIntegration` does.

RPCA agrees with **100 % of Seurat's v4 anchors** (654/654) and 30/30 PCs on the
v5 embedding (the 30/30 measured at 86e0df8, 25 Jul 2026, on Seurat 5.5.1, not re-measured on 21 Dec); CCA anchors agree 100 % on Seurat 6.0.1 (99.9 % on 5.5.1).

## Integrating SCTransformed samples

In one object, with one model per sample (split the counts before `sctransform`, or merge
objects that each went through it):

```python
obj.assays["RNA"] = obj.assays["RNA"].split_layers(obj.meta_data["batch"], layer="counts")
truecell.sctransform(obj, assay="RNA")
truecell.run_pca(obj)          # after a merge, set variable_features first (see below)
truecell.integrate_layers(obj, method="cca", group_by="batch",       # or "rpca"
                          normalization_method="SCT")
```

After a merge there are no variable genes: `obj.assays["SCT"].variable_features =
truecell.select_sct_integration_features(obj)`. Without `normalization_method="SCT"` the assay
is treated as log-normalised data, with a warning. Harmony needs no option.

For a corrected expression matrix (the v4 path):

```python
objects = [truecell.sctransform(o, assay="RNA") for o in (obj_a, obj_b)]
genes = truecell.select_integration_features(objects, nfeatures=3000)
objects = truecell.prep_sct_integration(objects, anchor_features=genes)   # new objects
anchors = truecell.find_integration_anchors(objects, anchor_features=genes,
                                            normalization_method="SCT")
combined = truecell.integrate_data(anchors)
truecell.run_pca(combined)     # NOT scale_data first: these are residuals
```

For `reduction="rpca"`, `run_pca(o, features=genes)` on each prepared object first.

A gene one sample hardly has gets no residuals in any sample (a warning names it).
`sctransform(fill_missing=True)`, or `get_residual(obj, genes, fill_missing=True)` after a
merge, keeps it with 0 in that sample.

## Reference mapping

```python
anchors = truecell.find_transfer_anchors(
    reference=ref, query=qry, dims=30,
    reference_reduction="pca",      # the PCA ref already has; leave out to compute one
)

# Labels
pred = truecell.transfer_data(anchors, refdata="cell_type", k_weight=50)
qry.meta_data["predicted.id"] = pred["predicted.id"]
qry.meta_data["prediction.score.max"] = pred["prediction.score.max"]

# Labels + the reference's own UMAP, in one call
pred = truecell.map_query(anchors, refdata="cell_type", reduction_model="umap")
# → qry.reductions["ref.pca"] (corrected across the anchors) and ["ref.umap"]

# UMAP projection alone (no correction across anchors)
truecell.project_umap(qry, ref, reduction="pca", umap_reduction="umap")
```

- `reduction="pcaproject"` (default) projects the query into the reference's PCA
  — the usual choice, and the cheap one. `"cca"` is the alternative when the two
  datasets share little.
- The reference needs normalized data and variable features (the default
  anchor features); the query needs normalized data only. As in Seurat, the
  query is scaled with the *reference's* means and SDs inside the call, so the
  cells of a query of one cell type are projected exactly as they would be
  inside a mixed one. (The anchors still depend on which cells are in the
  query, as in Seurat: they are mutual nearest neighbours.) `project_umap` and
  `map_query` project the query the same way, from its `data`; a reference PCA
  gene the query lacks is left out with a warning that names it.
- `map_query` is Seurat's `MapQuery`: it also corrects the query's projection
  across the anchors (`IntegrateEmbeddings`), stores that as `ref.pca`, and
  places `ref.pca` in the UMAP from each cell's nearest reference cells over
  the anchors' dimensions, as `ProjectUMAP` does (kept in
  `misc["neighbors"]`): as many as the UMAP model was trained with, by cosine
  distance whatever its metric, as in `MapQuery`
  (`projectumap_args={"annoy_metric": ...}` changes the metric).
  `project_umap` on its own takes 30, `ProjectUMAP`'s default
  (`k_param=`, `annoy_metric=`); a `k_param` other than the model's
  `n_neighbors` warns, as in Seurat. To place `ref.pca` with `project_umap`,
  pass `query_reduction="ref.pca"`: its `misc["ref.dims"]` gives the anchors'
  `dims`. Compare `ref.umap` by
  neighbourhood, not coordinates: umap-learn's placement moves cells by
  several units for differences in the last digits. `project_umap` alone does no correction, so a batch
  shift stays in its placement. With `"cca"` anchors `map_query` skips the
  correction, as Seurat does, and places the query's canonical vectors,
  stored as `cca` whatever `new_reduction_name` says; `project_umap` does not
  take them as `query_reduction` (they are not PCA dimensions).
- Give `find_transfer_anchors` the reference's PCA
  (`reference_reduction="pca"`) whenever `map_query` follows, as Seurat's
  `MapQuery` requires. The anchors, the weights and `ref.pca` then share one
  space, whatever genes that PCA was run on. PCA genes the query lacks, or that
  are not among the anchor features, are left out with a warning. Without it a
  PCA is computed for the anchors on the shared features, and `map_query` warns
  when that is not the stored one (its `ref.pca` is then not Seurat's).
  `dims` beyond the stored PCA are an error.
- SCTransform: `normalization_method="SCT"`, with the reference's SCT assay
  active and a PCA run on it. The query needs only raw counts: its residuals
  are computed under the reference's model, also when the query was
  SCTransformed itself (`recompute_residuals=False` keeps its own). Keep the
  query's `nCount_<assay>` column: without it truecell sums all of a cell's
  counts, Seurat only the anchor features, and the anchors differ slightly.
  `map_query` needs `reference_reduction="pca"` on these anchors. With
  `"LogNormalize"` one SCTransform assay alone is refused, and two switch to
  `"SCT"` with a warning, as in Seurat. `project_umap` projects log-normalised
  `data` only; for SCT use `map_query`, or `query_reduction="ref.pca"`.
  `"cca"` with `"SCT"`, `"rpca"` and `"lsiproject"` are not offered.
- The anchor filter is off by default (`k_filter=None`, Seurat's `k.filter =
  NA`). `layer=` is deprecated and ignored.
- `refdata` is a metadata column name on the reference, an array in its cells' order, or a
  `Series`. A `Series` with the cells as index is matched by name, in any order; other names
  raise `ValueError`. Pass `refdata_features=` and an expression matrix to
  **impute** reference expression onto the query instead of labels. The matrix is
  features × reference cells, in the reference's cell order; a `DataFrame` with the
  cells as column names is matched by name. Another width, or other names, raises
  `ValueError`.
- `transfer_data` returns a DataFrame — assign the columns you want yourself. `map_query`
  writes them to the query, in place of an earlier call's.
- **`predicted.id` can be missing (NaN)**, with a warning that gives the count: every score
  of that cell is 0, usually because the anchors near it are reference cells without a
  label. Seurat names the first cell type there. Plots show such cells as a group of their own, and
  `average_expression` and `pd.crosstab` leave them out. `.astype(str)` turns NaN into the
  text `"nan"`, so test with `.isna()` first.
- `k_weight` is at least 2.
- `map_query` needs the reference to carry a fitted UMAP model
  (`run_umap` on the reference, before mapping).

On the panc8 cross-technology benchmark, with exact neighbours on the R side
(`nn.method = "rann"`), label transfer finds **as many anchors as R
Seurat (2,654)** and gives 2,393 of 2,394 query cells the same label (the one
difference most likely comes from Seurat's approximate neighbour search inside
`TransferData`); both are
~98.7 % accurate against held-out ground truth. `map_query`'s `ref.pca` matches
Seurat 6.0.1's `MapQuery` to 1.1e-7. Balanced, skewed and one-type queries, the anchor filter,
`reduction="cca"`, `reference_reduction`, SCT mapping (given the same model
parameters) and `map_query` are tested against stored Seurat results.

**A high prediction score does not mean the reference has the cell's type.** The scores
compare the reference's own types with each other and sum to 1, so a cell of a type the
reference lacks goes to the nearest one, often with a high score. With one type at a time
taken out of a pancreas reference, most of its query cells usually still scored above 0.5.
A low `prediction.score.max` is a warning, but a high one is no all-clear. Keep the score,
and look for missing types separately:

- Before mapping, check that the reference holds every type you expect in the query.
- Cluster the query on its own (`find_clusters`), and compare the clusters with the labels:

  ```python
  import pandas as pd
  pd.crosstab(qry.meta_data["seurat_clusters"], qry.meta_data["predicted.id"])
  markers = ["CD3D", "MS4A1", "LYZ", "NKG7"]       # one or more for every type you expect
  truecell.dot_plot(qry, markers, group_by="seurat_clusters")
  ```

  A cluster that lacks the markers of its label is a type the reference does not have, or a
  wrong label. Read the colour (mean expression), since ambient RNA makes the dots large.
  Do not group by `predicted.id`: the misplaced cells are then averaged with the true ones,
  and every label looks right.

## Did it work? Score it

Never judge integration by looking at a UMAP.

```python
import numpy as np
from sklearn.metrics import adjusted_rand_score, silhouette_score

emb = obj.embeddings("harmony", dims=list(range(30)))

# Batch mixing: 1 - normalized batch silhouette. Higher is better mixed.
batch_sil = silhouette_score(emb, obj.meta_data["batch"])
batch_mix = 1 - (batch_sil + 1) / 2

# Biology kept: clusters should still recover known cell types
ari = adjusted_rand_score(obj.meta_data["cell_type"], obj.meta_data["seurat_clusters"])
```

Both numbers together, always. Batch mixing alone is maximised by destroying the
biology; cell-type ARI alone is maximised by not integrating at all.

## Traps

| Symptom | Cause |
|---|---|
| Integration "does nothing" | Downstream `find_neighbors` / `run_umap` still on `reduction="pca"`. |
| `TypeError` / missing batch | `group_by=` omitted — required for all three `integrate_layers` methods. |
| `< 2 levels; nothing to integrate` | Every cell is in one batch of `group_by`. All three methods stop, as Seurat's do. |
| Anchor finding crashes or is empty | No shared variable features, or `scale=False` with objects scaled on different genes (the warning names the features each pair leaves out). |
| Cell types merge that shouldn't | CCA over-correcting; try `rpca`, or reduce `k_anchor`. |
| Query cells confidently mislabelled | A type missing from the reference. `prediction.score.max` can be high for these: check marker genes in the query. |
| Clusters differ from Seurat's | `find_clusters` runs Seurat's own modularity optimiser, so the same graph gives Seurat's partition. Look at the graph: Seurat's default annoy neighbours are approximate (`nn.method = "rann"` for a like-for-like check), or the embeddings differ. On ifnb RPCA both tools split CD14 Mono **on batch**; `optimizer="igraph"`'s shallower single pass does not. |

## Reference

- [Batch integration](https://genomicai.github.io/truecell/tutorials/integration_vignette/) — Harmony/CCA/RPCA on ifnb, with the scoring code.
- [Reference mapping](https://genomicai.github.io/truecell/tutorials/refmap_vignette/) — panc8 celseq2 → smartseq2.
- [Several samples with SCTransform](https://genomicai.github.io/truecell/tutorials/sct_integration_vignette/) — ifnb, raw counts to marker genes.
- [Mapping onto an SCT-integrated reference](https://genomicai.github.io/truecell/tutorials/sct_reference_vignette/) — panc8, three technologies → smartseq2.
- [Anchor internals](https://genomicai.github.io/truecell/tutorials/anchors_vignette/) — the anchors and embeddings themselves, against Seurat.
