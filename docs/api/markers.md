# Differential expression

`find_markers` implements all nine of Seurat's tests: `wilcox` (tie-corrected),
`t`, `bimod`, `LR`, `negbinom`, `poisson`, `roc`, `mast` and `deseq2`. On PBMC 3k
the eight that return a p-value reproduce Seurat's top 50 genes exactly, and
`roc` its AUCs to Seurat's three-decimal rounding — see
[the DE vignette](../tutorials/de_vignette.md). `deseq2` tests every cell as a
replicate, as Seurat's `DESeq2DETest` does; `sample_col` sums each sample's cells
first and makes it a pseudobulk test, whose table also has Benjamini-Hochberg
p-values, `p_val_adj_bh`.

Three things to know before reading a result table:

- **`avg_log2FC` carries Seurat's pseudocount on the group *sum*, not the group
  mean.** Getting that backwards shifts every fold change and also changes which
  genes clear `logfc_threshold`, so it silently changes the returned gene set,
  not just a column.
- **`pct.1` and `pct.2` are rounded to three decimals** before `min_pct` filters
  on them, as Seurat's `FoldChange` rounds them, and by R's rule rather than
  NumPy's. A gene detected in 19 of 2,000 cells (0.0095) therefore passes
  `min_pct=0.01` in both tools, and the two columns match Seurat's exactly.
- **The fold change and both percentages come from `fc_layer`, `data` by
  default, whichever `layer` is tested**, as from Seurat's `fc.slot`. Each group
  is averaged as the recorded normalisation says: log-normalised data is
  un-logged (`expm1`) before summing; CLR and RC data and `counts` are summed as
  they are. From `scale.data` the column is `avg_diff`: the plain difference of
  the means for log-normalised data, the CLR/RC rule for CLR or RC data. Checked
  against Seurat 6.0.1 on nine `FindMarkers` and two `FindAllMarkers` runs
  (`tests/test_markers_fold_change_vs_seurat.py`).

## Choosing a test for your question

- **Cluster markers:** the default, `wilcox`.
- **Conditions, with several donors or samples in each:** subset to one cell type, then
  `test_use="deseq2"` with `sample_col=`, and call genes on `p_val_adj_bh`. A per-cell test
  counts every cell as a replicate, so differences between donors come out as differences
  between conditions. Over all cell types together, so do differences in cell proportions.
- **Groups sequenced to different depth:** `mast`, `bimod`, `negbinom` and `poisson` call
  many genes that do not differ. Use `wilcox`, or give the depth as a covariate:
  `latent_vars="nFeature_RNA"` with `mast`, `latent_vars="nCount_RNA"` with `LR` or
  `negbinom`. This was measured with one group at 60 % of the other's depth. At 30 %,
  `wilcox` too calls hundreds of genes that do not differ, and no per-cell test is
  reliable. With several donors in each group, use the donor-level test above: it scales
  each sample for its depth.
- **A few dozen cells against many:** not `t`. Use `wilcox`, or even the groups out with
  `max_cells_per_ident`.

## Per-cluster and per-pair tests

::: truecell.markers.find_markers

::: truecell.markers.find_all_markers

::: truecell.markers.find_conserved_markers

## Group summaries

`AggregateExpression` **sums raw counts** and is what pseudobulk differential
expression wants. `AverageExpression` **means the back-transformed values** and
is what a per-group expression summary wants. They are different functions, not
two scalings of one — see each docstring.

Both read every assay unless `assays=` says otherwise, and form and name the
groups as Seurat 6.0.1 does: a cell with a missing `group_by` value is left out,
and a name that does not start with a letter gets a `g`, so clusters `0`, `1`, …
come back as `g0`, `g1`, …. Each comes with Seurat's message as a warning.

On an assay only some cells have, as `merge` keeps a protein assay one object
had, both read the assay's own cells by name, and a group with none of them has
no column, as in Seurat. With several assays, each frame has its own groups. A
v5 layer that holds only some of the assay's cells is summed over its cells, and
`average_expression` divides by the group's cells in the assay, as Seurat's
`AverageExpression` does.

::: truecell.aggregate.aggregate_expression

::: truecell.aggregate.average_expression
