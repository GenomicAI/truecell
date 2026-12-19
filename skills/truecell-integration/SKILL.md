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

obj = ref.merge(query)                       # or build one object holding both batches
obj.meta_data["batch"] = ...                 # the batch column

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
- Downstream steps must be pointed at it: `find_neighbors(reduction="harmony")`
  and `run_umap(reduction="harmony")`. Forgetting that is the single most common
  way to "integrate" and see no change.

Harmony directly:

```python
truecell.run_harmony(obj, group_by="batch", reduction="pca", dims=range(30),
                   reduction_name="harmony", theta=None, max_iter_harmony=10)
```

Needs `pip install truecell[integration]` (harmonypy).

### Choosing a method

| Method | When |
|---|---|
| `harmony` | Default. Fast, scales, robust across many batches. |
| `cca` | Batches with genuinely shared structure and modest cell numbers. Aggressive — can over-correct real biology. |
| `rpca` | Large datasets, or batches with limited cell-type overlap. Conservative. |

On the ifnb IFN-β benchmark Harmony and CCA reach batch mixing **0.991** and
**0.992**, and RPCA **0.917**, each within 0.001 of Seurat's own. RPCA's lower
figure is Seurat's too: on RPCA's graph, Seurat's clustering splits CD14
monocytes along the batch, and `find_clusters` returns that partition. Method
choice is about the data's shape, not about accuracy here.

## Integration — the v4 anchor path

Use when you want the corrected **expression matrix** rather than a corrected
embedding (`IntegrateData` semantics), or when reproducing a v4 pipeline.

```python
anchors = truecell.find_integration_anchors(
    [obj_a, obj_b], anchor_features=None, reduction="cca", dims=30,
    k_anchor=5, k_filter=200, k_score=30, reference=0,
)
combined = truecell.integrate_data(anchors, new_assay="integrated", k_weight=100)
# integrate_data returns a NEW object — rebind it

# Or correct an existing embedding instead of the expression:
dr = truecell.integrate_embeddings(anchors, reduction=obj.reductions["pca"],
                                 new_reduction="integrated_dr")
```

`reduction="cca"` or `"rpca"`. Each object must be normalized;
`find_integration_anchors` scales each object on the anchor features itself
(`scale=True`, as Seurat), without changing the objects, so objects that
scaled only their own variable features go in as they are. With
`scale=False` it uses `scale.data` as it is: each pair on the anchor features
both of its objects scaled, as Seurat does, with a warning that names the
others. `scale=True` refuses SCTransform objects: Seurat integrates them
with `normalization.method = "SCT"` (`PrepSCTIntegration`, anchors on the
residuals), which truecell does not offer, and `scale=False` is not that
route. `dims=30` here is a **count**, not a
0-based range — one of the few places in the API where that is true.

RPCA agrees with **100 % of Seurat's v4 anchors** (649/649) and 30/30 PCs on the
v5 embedding; CCA anchors agree 99.9 %.

## Reference mapping

```python
anchors = truecell.find_transfer_anchors(
    reference=ref, query=qry, reduction="pcaproject", dims=30,
)

# Labels
pred = truecell.transfer_data(anchors, refdata="cell_type", k_weight=50)
qry.meta_data["predicted.id"] = pred["predicted.id"]
qry.meta_data["prediction.score.max"] = pred["prediction.score.max"]

# Labels + the reference's own UMAP, in one call
pred = truecell.map_query(anchors, refdata="cell_type",
                        reference_reduction="pca", reduction_model="umap")
# → qry.reductions["ref.umap"]

# UMAP projection alone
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
  query, as in Seurat: they are mutual nearest neighbours.) `project_umap` / `map_query` still project the query's
  own `scale.data`, so its UMAP placement still depends on which cells are in
  the query (issue #173).
- The anchor filter is off by default (`k_filter=None`, Seurat's `k.filter =
  NA`). `layer=` is deprecated and ignored.
- `refdata` is a metadata column name on the reference, or an array/Series
  aligned to its cells. Pass `refdata_features=` and an expression matrix to
  **impute** reference expression onto the query instead of labels.
- `transfer_data` returns a DataFrame — assign the columns you want yourself.
- `map_query` needs the reference to carry a fitted UMAP model
  (`run_umap` on the reference, before mapping).

On the panc8 cross-technology benchmark, with exact neighbours on the R side
(`nn.method = "rann"`), label transfer finds the **same 2,654 anchors** as R
Seurat and gives 2,393 of 2,394 query cells the same label (the one difference
is Seurat's approximate neighbour search inside `TransferData`); both are
~98.7 % accurate against held-out ground truth. Balanced, skewed and one-type
queries, the anchor filter and `reduction="cca"` are tested against stored
Seurat results.

**Always keep the prediction score.** `prediction.score.max` is how you find the
query cells whose type is absent from the reference — they get a confident-looking
label and a low score. A mapping result reported without its score distribution
is not a finished analysis.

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
| Anchor finding crashes or is empty | No shared variable features, or `scale=False` with objects scaled on different genes (the warning names the features each pair leaves out). |
| Cell types merge that shouldn't | CCA over-correcting; try `rpca`, or reduce `k_anchor`. |
| Query cells confidently mislabelled | A type missing from the reference. Check `prediction.score.max`. |
| Clusters differ from Seurat's | `find_clusters` runs Seurat's own modularity optimiser, so the same graph gives Seurat's partition. Look at the graph: Seurat's default annoy neighbours are approximate (`nn.method = "rann"` for a like-for-like check), or the embeddings differ. On ifnb RPCA both tools split CD14 Mono **on batch**; `optimizer="igraph"`'s shallower single pass does not. |

## Reference

- [Batch integration](https://genomicai.github.io/truecell/tutorials/integration_vignette/) — Harmony/CCA/RPCA on ifnb, with the scoring code.
- [Reference mapping](https://genomicai.github.io/truecell/tutorials/refmap_vignette/) — panc8 celseq2 → smartseq2.
- [Anchor internals](https://genomicai.github.io/truecell/tutorials/anchors_vignette/) — the anchors and embeddings themselves, against Seurat.
