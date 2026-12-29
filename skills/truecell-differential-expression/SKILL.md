---
name: truecell-differential-expression
description: Use when finding marker genes or running differential expression in truecell — find_markers, find_all_markers, find_conserved_markers, aggregate_expression, choosing among the nine test_use options (wilcox, t, bimod, LR, negbinom, poisson, mast, deseq2, roc), pseudobulk DE with sample_col, or interpreting the output columns and fold changes.
---

# Differential expression in truecell

Load the `truecell` skill first. All four functions here **return** a DataFrame;
none mutate the object.

## The three entry points

```python
import truecell

# One group against another (None = against all other cells)
markers = truecell.find_markers(obj, ident_1="1")
markers = truecell.find_markers(obj, ident_1="1", ident_2="3")

# Every cluster against all others
all_markers = truecell.find_all_markers(obj, only_pos=True, min_pct=0.25, logfc_threshold=0.25)

# Up in cluster 1 in *every* condition (per-condition test, one combined p)
conserved = truecell.find_conserved_markers(obj, ident_1="1", grouping_var="condition")
```

`ident_1` / `ident_2` match the **active identity** (`obj.idents`), which
`find_clusters` sets to the cluster labels. A number stands for the cluster of that
name, as in Seurat: `ident_1=1` is `ident_1="1"`, and `[0, 1]` works too. A label no
cell has is an error that names it, and so is a label in both groups. To test something else, set the identity first:

```python
obj.stash_ident("clusters")                    # keep the clusters, as a metadata column
obj.idents = obj.meta_data["condition"]        # test another column
obj.idents = obj.meta_data["clusters"]         # and back
obj.rename_idents({"0": "T", "1": "Mono"})     # or give the clusters names
```

## Choosing `test_use`

Nine tests, all of them Seurat's. The eight that return a p-value were verified
to reproduce Seurat's **top 50 genes exactly** on a shared cluster assignment,
with `avg_log2FC` agreeing to 1.8e-15.

| `test_use` | What it is | Reach for it when |
|---|---|---|
| `"wilcox"` | Tie-corrected rank-sum, computed as presto (which Seurat uses) does. **Default.** | Almost always. Fast, non-parametric, the field's convention. |
| `"t"` | Welch's t on log-normalized data, as Seurat's `t` | A parametric cross-check on `wilcox`, for groups of similar size. |
| `"bimod"` | McDavid 2013 bimodal likelihood-ratio test | Genes that are bimodal rather than shifted — on/off rather than up/down. |
| `"LR"` | Logistic-regression LRT | You need covariates: pass `latent_vars=["percent.mt"]`. |
| `"negbinom"` | Negative-binomial GLM Wald test **on counts**, fitted as `MASS::glm.nb` fits it, including where it stops short on rare genes | UMI counts directly, no normalization assumption. Slow. |
| `"poisson"` | Poisson GLM Wald test **on counts** | Counts, when speed matters more than calibration. Anti-conservative on overdispersed UMIs — prefer `negbinom`. |
| `"mast"` | MAST two-part hurdle LRT with MAST's default priors, as Seurat runs it | The hurdle model — detection and magnitude tested jointly. Supports `latent_vars`. The variance prior is estimated from the genes tested, so the filters and `features=` move its p-values. |
| `"deseq2"` | DESeq2 as Seurat runs it, on counts | Reproducing a Seurat DESeq2 result (every cell a replicate), or sample-level inference with `sample_col=`. Needs `pip install truecell[deseq2]`. |
| `"roc"` | AUC classifier power | Ranking markers by how well they separate, with no p-value at all. |

Practical default: `wilcox` for discovery, `deseq2` with `sample_col` for
anything where a claim depends on replicate-level significance. If the groups
differ in depth or size, read "Depth and group size" below first.

## Before DE on a merged SCT assay

If the object carries **more than one** SCT model — several objects
SCTransformed separately, then merged — run `prep_sct_find_markers(obj)` first:

```python
merged = a.merge(b, add_cell_ids=["ctrl", "stim"])
truecell.prep_sct_find_markers(merged)          # once, before any find_markers
truecell.find_markers(merged, "0", "1", assay="SCT")
```

SCTransform corrects each object's counts to *its own* median sequencing depth,
so without this a fold change across the merge partly measures how deeply each
batch was sequenced. It is a no-op on a single-model object, so it is safe to
call unconditionally. As in Seurat, `find_markers` raises "Object contains multiple
models with unequal library sizes" when it was not run; `find_all_markers` returns an
empty table and gives that reason in a warning per cluster. A **subset** of a prepared
object raises too, because its medians moved: pass `recorrect_umi=False` to keep the
prepared counts, as Seurat advises.

## The `data` layer must exist

`find_markers` raises "Layer 'data' is empty" on an object that was never normalised
(it used to test the raw counts as if they were log values). Run `normalize_data`
first. `layer="counts"` alone still needs `data`, for the fold change; to compare raw
counts pass `layer="counts", fc_layer="counts"`. Any other layer you name must exist
too, and split layers must be joined.

## An assay only some cells have

After a merge where only one object had, say, a protein assay, `find_markers` on
it compares only the cells that have it, as Seurat does. A group with none of
them raises `ValueError`, and `find_all_markers` leaves that cluster out with a
warning. `aggregate_expression` and `average_expression` sum or average the cells
that have it, and a group with none of them has no column.

## Output columns

For `wilcox` / `t` / `bimod` / `LR` / `negbinom` / `poisson` / `mast` / `deseq2`,
sorted by `p_val`, with ties going to the larger `|pct.1 - pct.2|`, as in Seurat 5.
The strongest markers are the ones that tie, so this decides a "top N":

| Column | Meaning |
|---|---|
| `p_val` | Raw p-value |
| `avg_log2FC` | log2 fold change, group 1 over group 2 (`avg_diff`, a difference of means, when `fc_layer="scale.data"`) |
| `pct.1` | Fraction of group-1 cells detecting the gene |
| `pct.2` | Fraction of group-2 cells detecting the gene |
| `p_val_adj` | Bonferroni: `p_val` times the number of features in the layer tested, capped at 1 |
| `p_val_adj_bh` | Only with `test_use="deseq2", sample_col=`: Benjamini-Hochberg over the genes tested, DESeq2's `padj` without its independent filtering |

`roc` returns a different frame — `myAUC`, `avg_diff`, `power`, `avg_log2FC`,
`pct.1`, `pct.2`, sorted by `power`, **with no p-value**. Matching Seurat. Code
that assumes `p_val` exists breaks on `roc`. Its `avg_diff` is the difference between
the groups' `log(mean(expm1(x)) + 1)` in the layer tested, a natural log; use
`avg_log2FC` for the fold change.

`find_all_markers` adds `cluster` and `gene` columns and keeps rows with
`p_val < return_thresh` (0.01). For `roc`, which has no p-value, it keeps `myAUC`
above 0.7 or below 0.3: Seurat swaps the default threshold to 0.7 for that test.
A mistyped `test_use` raises before any cluster runs. A cluster whose test fails
with a `ValueError` is left out with a `RuntimeWarning` that names it and the
reason (other errors raise), and an empty table warns "No DE genes identified",
as in Seurat: read the warnings before taking an empty table as "no markers".

### `avg_log2FC` is computed Seurat's way

Seurat's pseudocount goes on the **summed** expression per group, not on the
group mean. truecell once had it on the mean; the fix changed not only the values
but *which genes passed `logfc_threshold`*. If you are reimplementing the
comparison, match the summation, not just the formula's shape.

The fold change and `pct.1`/`pct.2` come from `fc_layer` (`data` by default),
**whichever layer is tested**: `layer="counts"` or `layer="scale.data"` changes
the p-values, not the fold change. How each group is averaged follows the
normalisation `normalize_data` recorded, as Seurat's `FoldChange` does:

| `fc_layer` | Normalisation | Per-group value |
|---|---|---|
| `data` | LogNormalize | `log2((sum(expm1(x)) + 1) / n)` |
| `data` | CLR or RC | `log2((sum(x) + 1) / n)`, not un-logged |
| `counts` | any | `log2((sum(x) + 1) / n)` |
| `scale.data` | LogNormalize or none | mean of `x`; the column is `avg_diff` |
| `scale.data` | CLR or RC | `log2((sum(x) + 1) / n)`, as Seurat; the column is `avg_diff` |

So a CLR protein assay gets Seurat's fold change without extra arguments. A gene
whose fold change is NaN never passes `logfc_threshold`, even at 0, as in
Seurat. `scale.data` usually holds only the variable features: testing it
leaves out, with a warning, genes that pass the filters but are not in it, where
Seurat stops; pass `features=` to test only those it holds.

## Two conditions within one cell type or cluster

```python
truecell.find_markers(obj, "stim", "ctrl", group_by="condition", subset_ident="1")
```

`group_by` takes the groups from a metadata column and leaves the identities alone;
`subset_ident` keeps the cells of some identities. `subset_ident` without `group_by` raises,
where Seurat ignores it. `find_all_markers(obj, group_by="condition")` works too. Cells are not
independent samples: with several donors, prefer the pseudobulk test below.

## Filters

```python
truecell.find_markers(obj, ident_1="1", min_pct=0.01, logfc_threshold=0.1, only_pos=False)
```

These are Seurat 5's defaults. Seurat 4 used `min_pct=0.1` and
`logfc_threshold=0.25`; pass those explicitly to reproduce an analysis run on it.

- `min_pct=0.01` — the gene must be detected in ≥1 % of cells in **either** group.
  The fraction is rounded to three decimals first, exactly as Seurat rounds it.
- `logfc_threshold=0.1` — |log2FC| floor, applied **before** testing. It is a
  speed filter with statistical consequences: raise it and you lose genuinely
  significant small-effect genes.
- `only_pos=True` — up in group 1 only. Standard for cluster markers.
- `features=[...]` — restrict to a gene list, e.g. a pathway, or to one gene
  (`features="CD3E"`).
- `max_cells_per_ident=N` — test on at most N cells of each group; use on huge
  objects and record that you did. It changes the p-values (for `roc`, `myAUC`,
  `avg_diff` and `power`) only: the fold change, the percentages and the genes that
  pass the filters come from every cell, as in Seurat.

- `min_cells_group=3` — the fewest cells a group may have, as in Seurat.
  `find_markers` raises `ValueError` for a smaller one; `find_all_markers` leaves the
  cluster out, and `find_conserved_markers` the level, with a `RuntimeWarning`. A
  cluster missing from the table may be one of these: check
  `obj.idents.value_counts()`.

## Covariates

```python
truecell.find_markers(obj, ident_1="stim", ident_2="ctrl",
                    test_use="LR", latent_vars=["percent.mt", "nCount_RNA"])
```

`latent_vars` is honoured by `LR`, `negbinom`, `poisson` and `mast` only —
the same four as Seurat's `DEmethods_latent()`. The other tests warn and ignore it, as
in Seurat: their p-values are not adjusted. `find_all_markers` and
`find_conserved_markers` do not take it.

- **A batch column must be text or categorical.** Those are fitted as in R, one effect per
  level. A batch stored as the numbers 1, 2, 3 is fitted as a number, a straight line through
  the codes, here and in Seurat:
  `obj.meta_data["batch"] = obj.meta_data["batch"].astype("category")`.
- **Each batch in one group only is an error.** The groups cannot be told from the batches.
  Seurat returns p-values that mean nothing. Use pseudobulk with the batches as replicates.
- A covariate that splits the cells exactly as the groups do is left out with a warning
  (`LR`: an error). Read it: the p-values are not adjusted.
- A missing value leaves the cell out of the `LR` fits, with a warning, and is an error in
  the others.
- `mast` leaves out date-times minutes apart, with a warning, as MAST does: subtract the first.
- Genes and components work too: `latent_vars=["PC_1"]`.
- `mast` alone depends on the first level: the first category, or the first text value in
  the C locale (capitals before small letters). Another one moves most p-values by 1 % or
  less, and a few by several times. To compare with an R session in
  another locale, set the categories in R's `levels()` order.

**`mast` on an SCT assay is not comparable gene by gene with Seurat.** Many SCT genes have
one repeated value, and MAST's rounding decides whether they shape the prior every gene
shares; truecell leaves them out. Seurat's p-values for genes with hardly any spread can be
tens of decades smaller. To compare with Seurat, run `mast` on the log-normalised RNA
assay (`assay="RNA"`). On `layer="scale.data"` it warns: the hurdle model needs zeros that
mean "not detected", and scaled data has none.

**A deliberate MAST difference:** Seurat's `MASTDETest` fits `~ condition` alone
and adds **no** cellular detection rate term. Leaving `latent_vars` empty is what
matches Seurat. Adding CDR is the MAST paper's advice and a departure from
Seurat — do it knowingly, and say so in the write-up.

## Pseudobulk

Two things, often confused.

**Aggregate the counts** (for export, or for an external DE tool):

```python
pb = truecell.aggregate_expression(obj, group_by=["cell_type", "donor"], layer="counts")
pb_obj = truecell.aggregate_expression(obj, group_by="cell_type", return_object=True)
```

Sums counts per group. `return_object=True` gives a Truecell object with one cell
per group instead of a matrix, log-normalised. With `features=` too, pass
`totals_from_all_features=True`: by default each group is divided by the total of the
genes asked for, as in Seurat, so a gene's `data` value depends on the rest of the list, and
a short list can hide a difference between the groups (there is a warning).

Both functions group and name as Seurat 6.0.1 does. They read **every assay** unless
`assays=` says otherwise, so an object with RNA and ADT gives a dict of two frames.
Cells with a missing `group_by` value are left out, and a `group_by` column with one
value is ignored. The groups follow the column's levels, an `_` in a value becomes
`-`, and a name that does not start with a letter gets a `g`: clusters `0`, `1`, …
come back as `g0`, `g1`, …, so look a cluster up as `avg["g3"]`, not `avg["3"]`.
Each of these comes with Seurat's message as a warning. With `return_object=True`
the `group_by` metadata columns hold those name fields (`g3`), as Seurat's do. A v5
assay without the layer asked for (an ADT never normalised, under
`average_expression`'s default `layer="data"`) gives zeros with Seurat's "No layers
found" warning: normalise it, or pass `assays=`. Split layers (`counts.x`,
`counts.y`) are summed together, as Seurat's are; split `data` layers stop
`average_expression` (Seurat averages them on the log scale): `join_layers()` first.

`average_expression` (Seurat's `AverageExpression`) is the **mean** counterpart —
same grouping arguments, but the per-group *mean* of the `data` layer rather
than the sum of `counts`. Use `aggregate_expression` for anything feeding a
count-based test such as DESeq2, and `average_expression` for a per-group
expression summary you intend to read or plot:

```python
avg = truecell.average_expression(obj, group_by="cell_type")     # genes x groups
```

**Test at the sample level** with DESeq2, one cell type at a time:

```python
one = obj.subset(cells=list(obj.meta_data.index[obj.meta_data["cell_type"] == "T"]))
one.idents = one.meta_data["condition"]        # the two conditions being compared
de = truecell.find_markers(one, ident_1="stim", ident_2="ctrl",
                         test_use="deseq2", sample_col="donor")
```

`sample_col` names the metadata column identifying the biological replicates.
Counts are summed per (group, sample), and those profiles go through the same
DESeq2 test. Every other test ignores it, with a warning.

- **Subset to one cell type first.** Over all cells together, a change in cell
  proportions looks like a change in expression. With monocytes at 70 % in one group and
  40 % in the other, and no gene changed in either cell type, all cells together gave 325
  genes and each type alone none.
- **Call genes on `p_val_adj_bh`.** `p_val_adj` is Seurat's Bonferroni correction, and
  with a few donors it misses many real changes: in our simulation with four donors per
  group, a cut at 0.05 finds 36 % of them, against 65 % on `p_val_adj_bh`. The price is
  some false calls, 7 % there, a little over the nominal 5 %. Say in the write-up which
  one you used.
- **`features=` is for a list you chose beforehand.** Every gene is still tested, because
  DESeq2 needs them all to scale the samples; you get back the rows of your genes, and
  `p_val_adj_bh` corrects over those alone. So do not take the list from the table of a
  first run: false calls would then look real. With `only_pos=True` too, the falling genes
  are dropped after the test.
- **Cells with no value in `sample_col` are left out, with a warning**, as
  `aggregate_expression` leaves them out. Check how many: cells a demultiplexing step could
  not assign have no donor.
- **Fractional counts are fine here.** Ambient-corrected counts are summed per sample and
  the sums rounded. Without `sample_col` they raise, as DESeq2 stops on them.
- **Look at both directions before you trust one.** The false calls gather in the direction
  with fewer real changes. In the same simulation with 90 % of the real changes falling,
  about 10 % of all calls were false, but 40 % of the rising ones. Be careful with a short
  list of rising genes beside a long list of falling ones, or the reverse.
- **`latent_vars` is not used here, and `find_markers` warns.** The model is
  `~ condition` alone. For paired donors (each donor in both conditions), export the
  counts with `aggregate_expression` and fit `~ donor + condition` in DESeq2.

With two or three donors per group the test misses about half of the real changes or more.
More donors help.

**Without `sample_col`, `deseq2` is Seurat's per-cell test.** `DESeq2DETest` gives
DESeq2 one column per cell, and so does truecell. On PBMC 3k it calls 718 of
Seurat's 720 genes at `p_val_adj < 0.05` (the other two sit at 0.049–0.051), with the same top 50. Two things
follow from DESeq2 itself:

- Cells are not independent replicates, so per-cell p-values are
  anti-conservative. Use it to reproduce a Seurat analysis, and `sample_col` for
  a claim about conditions.
- DESeq2's size factors need at least one gene with no zero in any cell. When no
  gene qualifies, `find_markers` raises, as `estimateSizeFactors` stops in R.
  Aggregate with `sample_col`, or compare fewer cells.

`avg_log2FC` is Seurat's fold change on `fc_layer` (`data`) for every test, `deseq2`
included, not DESeq2's own `log2FoldChange`. `negbinom`, `poisson` and `deseq2`
test `counts` whatever `layer` says, as in Seurat.

`negbinom` and `poisson` keep a row for every gene. Seurat's `GLMDETest` drops a
gene detected in fewer than 3 cells in **both** groups, or with no variance, or
whose `glm.nb` fit stops with an error; truecell gives those `p_val = 1`. A real
fit can also give 1 (equal group means), so filtering on `p_val < 1` is close to
Seurat's gene set but not exactly it.

## Conserved markers

```python
conserved = truecell.find_conserved_markers(obj, ident_1="1", grouping_var="condition")
```

Runs the test separately within each level of `grouping_var`, keeps the genes that
pass the filters in **every** level, and combines their p-values. Use it when a
marker must hold in every condition/batch, not just on average across them.

- `meta_method="minimump"` (Seurat's default) sorts by the column `minimump_p_val`.
  It is small when *any* level is significant, so filter on `max_pval`, the worst
  level's p-value, to ask for significance in all of them. `meta_method="sumlog"`
  is Fisher's method, in `sumlog_p_val`. There is no `combined_p_val` column.
- No rows, with a warning, means some level had no gene past `min_pct` and
  `logfc_threshold`; the warning names it. Lower the thresholds or leave the level
  out. Do not read it as an error.
- With only one level that can be tested, it warns and returns that level's
  `find_markers` table, prefixed, without `max_pval` or a combined p-value.

As in Seurat, the level with
the fewest cells is tested first and its columns come first, so read columns by
name (`"<level>_p_val"`), not by position.

## Depth and group size

Some tests call hundreds of genes when nothing differs but the technique. Look at both
before you choose one:

```python
obj.meta_data.groupby(obj.idents)["nCount_RNA"].agg(["size", "median"])
```

Measured on ifnb by splitting one cell type at random (nothing differs, so every call is
false) and giving one half 60 % of the depth, or 40 cells against 1,000:

- **Unequal depth, 60 %:** `mast` and `bimod` call hundreds of genes to over 1,000,
  `negbinom` and `poisson` often hundreds. `wilcox`, `t` and `LR` call up to about 15. Give
  the depth as a covariate: `latent_vars="nFeature_RNA"` with `mast` and
  `latent_vars="nCount_RNA"` with `negbinom` bring them down to about as few. The price is
  power: they found about half as many of the planted changes as `wilcox`. `wilcox` leans
  one way, though: most of what it finds is lower in the shallow group. `bimod` takes no
  covariate.
- **A threefold gap (30 %) is too much for any per-cell test.** `wilcox` then calls about 400
  to 700 genes that do not differ. `LR` with `latent_vars="nCount_RNA"` calls almost none and
  finds almost none of the real changes, or stops because depth alone tells the groups
  apart. Do not read a gene list from such a test. With several donors per group, `deseq2`
  with `sample_col` still works: it scales each sample for its depth.
- **A small group against a large one:** `t` calls about 700, because a rare gene that no
  cell of the small group has looks certain. Use `wilcox`, or even the groups out with
  `max_cells_per_ident`.

## Interpreting results honestly

- `p_val_adj` multiplies by the number of features **in the assay**, not the
  number tested, as Seurat's `FindMarkers` does. Raising `logfc_threshold` or
  passing `features=` leaves the correction alone. Changing the assay or its
  feature set changes it: an SCT assay and an RNA assay correct by different counts.
  `p_val_adj_bh` is the other way round: it corrects over the genes tested, or over
  those in `features=`, so `min_pct` and `features=` change it.
- Per-cell tests treat cells as independent replicates. They are not. Where the
  question is "does this differ between conditions", `deseq2` with `sample_col`
  is the defensible answer and `wilcox` is the exploratory one.
- A marker table is downstream of a clustering. Report which clustering — and
  when comparing tools, hand both sides the **same** cell assignment, or a
  clustering difference will surface as a DE difference and be blamed on the
  wrong function.

## Reference

[The DE test-suite vignette](https://genomicai.github.io/truecell/tutorials/de_vignette/)
runs all nine tests against `FindMarkers` on one shared cluster assignment.
