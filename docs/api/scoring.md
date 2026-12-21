# Signature scoring

Score a gene programme per cell against a background of expression-matched
control genes. `cell_cycle_scoring` is `add_module_score` run twice, on the S and
G2/M lists, plus the discrete phase call.

The control genes are drawn at random from expression bins, so these scores carry
an RNG. Against R Seurat the per-cell phase call is 96.0 % concordant, as close
as two NumPy seeds come to each other, and the continuous scores correlate at
Pearson ≥ 0.997 — the residual is the control draw, and nothing else. [Cell-cycle vignette](../tutorials/cellcycle_vignette.md).

Genes a programme names that are not in the assay are left out with a warning
that names them, as Seurat's `AddModuleScore` does, so read the warnings when
scoring a list made for another dataset or species. If a programme has none of
its genes in the assay, every programme is matched again ignoring case, and a
programme still empty stops with an error rather than a score of 0 in every
cell.

On an assay only some cells have, as `merge` keeps a protein assay one object
had, `add_module_score` scores those cells and gives the others NaN, as Seurat
gives them NA. `cell_cycle_scoring` stops there, as Seurat's does, before it
changes the object; score the assay's cells with
`obj.subset(cells=obj.assays["ADT"].cells())`.

::: truecell.module_score.add_module_score

::: truecell.module_score.cell_cycle_scoring

## The bundled gene lists

Both of the lists Seurat ships, from Tirosh et al. (2016). `CC_GENES`, the
default, is Seurat's `cc.genes.updated.2019`, with current gene symbols; for
data annotated with the older symbols, pass the lists in `CC_GENES_2016`
(Seurat's `cc.genes`).

::: truecell.module_score.CC_GENES

::: truecell.module_score.CC_GENES_UPDATED_2019

::: truecell.module_score.CC_GENES_2016
