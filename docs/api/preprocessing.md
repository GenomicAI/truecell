# Preprocessing

Counts to something you can do statistics on. Two routes, both of Seurat's:
log-normalize → find variable features → scale, or `sctransform` in one call.

`find_variable_features` has two selectors and they honour different arguments —
`"vst"` and `"disp"` take `nfeatures`, `"mvp"` takes the mean and dispersion
cutoffs. That is Seurat's behaviour, not a quirk of the port; the docstring says
which is which.

Verified against Seurat in [PBMC 3k](../tutorials/pbmc3k_tutorial.md) and, for the
regularized-NB route, per fitted gene in
[SCTransform](../tutorials/sctransform_vignette.md).

## Log-normalize workflow

::: truecell.preprocessing.normalize_data

::: truecell.preprocessing.find_variable_features

::: truecell.preprocessing.scale_data

::: truecell.preprocessing.percentage_feature_set

## Regularized negative binomial

::: truecell.sctransform.sctransform

Run `prep_sct_find_markers` before differential expression on an object
that carries more than one SCT model — the state you get by SCTransforming
several objects separately and merging them. Without it, a fold change
across the merge partly measures how deeply each batch was sequenced, and
`find_markers` raises, as Seurat's does.

::: truecell.sctransform.prep_sct_find_markers

## Several samples through SCTransform { #several-samples }

Split the raw counts by sample first, and each sample gets a model of its own:

```python
import truecell

pbmc.meta_data["sample"] = ["s1", "s2"] * (len(pbmc.cell_names()) // 2)
a, b = truecell.split_object(pbmc, "sample").values()       # for the second way, below

rna = pbmc.assays["RNA"]
pbmc.assays["RNA"] = rna.split_layers(pbmc.meta_data["sample"], layer="counts")
truecell.sctransform(pbmc)                      # one model per sample
```

Or run `sctransform` on each object and merge them. The merged assay has no variable
genes, as in Seurat, so choose the ones the samples share before the PCA:

```python
truecell.sctransform(a)
truecell.sctransform(b)
merged = a.merge(b)
genes = truecell.select_sct_integration_features(merged, nfeatures=3000)
merged.assays["SCT"].variable_features = genes
truecell.run_pca(merged, n_pcs=5)
```

To correct a batch effect, pass `normalization_method="SCT"` to
[`integrate_layers`](integration.md) with `method="cca"` or `"rpca"`. Harmony needs no option.

A gene that one sample's model lacks has no residuals in any sample, and a warning names it.
`fill_missing=True`, in `sctransform` and `get_residual`, keeps such a gene with a residual of
0 in the samples without it.

Splitting first or merging afterwards gives the same models and corrected counts. The
residuals can differ in cells far from their gene's mean, because the clip is wider for more
cells: ±√(cells / 30), counted over the whole assay in the first way and per sample in the
second. Give `clip_range` to make them the same.

`scale.data` holds residuals for the variable genes only. `fetch_residuals` gives them for
any other gene the models have, and `get_residual` adds them to the assay.

::: truecell.sct_residuals.select_sct_integration_features

::: truecell.sct_residuals.fetch_residuals

::: truecell.sct_residuals.get_residual
