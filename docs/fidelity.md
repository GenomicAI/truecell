# Fidelity

A port is only worth as much as its evidence. This page is how `truecell` is
checked against R Seurat, what the checking has found, and where the two tools
genuinely disagree.

## How the checking works

Every [tutorial](tutorials/README.md) is three files, not one:

| File | What it does |
|---|---|
| `tutorials/<name>_tutorial.py` | Runs the analysis in Python and writes a numeric handoff |
| `tutorials/<name>_verify.R` | Runs the same analysis under real Seurat and writes its own |
| `tutorials/<name>_vignette.md` | The write-up, with both sides' code and the comparison |

```bash
python tutorials/pbmc3k_de_tutorial.py            # writes the handoff
Rscript tutorials/pbmc3k_de_verify.R              # reads it, writes R's answers
python tutorials/pbmc3k_de_tutorial.py --report   # compares; exits non-zero if it should
```

**Order matters, and the tools now enforce it.** Python runs first because it
writes the handoff the R script reads. The references were taken on
**Seurat 5.5.1** and every tutorial was re-run on **Seurat 6.0.1** in December 2026;
[what moved](#what-moved-between-seurat-551-and-601) is below. Each R script records the
versions of R, Seurat, SeuratObject and sctransform it ran on in `r_versions.json`. The
comparison prints the Seurat it read, and stops when that is neither 5.5.1 nor 6.0.1, or
when there is no record. The references under `tests/data` carry the same versions, all
6.0.1, and `renv.lock` lists the R packages behind them.

### Seurat's own fixes, checked one at a time

The tutorials only exercise part of what Seurat 5.6 and 6.0 changed. Each of these was
measured in R under both versions, and then against truecell.

| Seurat change | In R | truecell |
|---|---|---|
| `ProjectData` keeps factor levels (6.0.0) | 5.5.1 returned strings; 6.0.1 returns a factor with the source's levels, order and unused levels | **Was wrong, fixed:** a categorical label now comes back categorical, with its levels and `ordered` |
| `PrepSCTFindMarkers` skip rule (6.0.0) | 5.5.1 skipped after a subset lowered the minimum depth and left stale counts (547.5 kept, minimum now 437); 6.0.1 re-corrects | **Was wrong, fixed:** same rule, and `subset` now trims each model's cell table the way `subset.SCTAssay` does, which the rule needs |
| `RunPCA` caps components and drops absent features (5.6.0) | 8 features, `npcs = 20` gives 7 components in both versions | Already matched; now pinned by a test |
| `ImageDimPlot` / `ImageFeaturePlot` orientation (6.0.0) | 5.5.1 swapped x and y; 6.0.1 draws x horizontally with y reversed | Already matched; now pinned by a test |
| `FindNeighbors` cosine distance (5.6.0) | Euclidean distances identical in both versions; cosine distances changed about 2.6-fold | No cosine metric to fix: `find_neighbors` is exact Euclidean only, listed as partial in the parity table |
| `FindSpatiallyVariableFeatures` edge cases (5.6.0) | 6.0.1 drops constant features and warns when none vary, and errors on mismatched cells | Errors on an unknown method and on fewer than three cells. Keeps constant features as rows; **not compared against R** |
| `TransferData` with a named `refdata` | Fixed on Seurat's `main`, after 6.0.1 | Matches a `Series` or a `DataFrame` named with the reference's cells by name. Nothing to compare against yet |

### What moved between Seurat 5.5.1 and 6.0.1

Seurat 5.6.0 rewrote the numerical backends of most core steps (threaded C++ for
normalisation, PCA, neighbours and anchors) and 6.0.0 changed how a seeded
leverage-score sketch is drawn. On 21 Dec 2026 all 18 tutorials were re-run on
truecell `cb68821` against both versions, from the same Python handoff, and the R
output of the two versions compared file by file (kept outside the repository).
truecell's side, run again at `d68daee` after the fixes for #302–#311, gave the same numbers.

**Unchanged to floating point** (differences of 1.3e-9 relative or less, most of them
1e-12 or less; relative means |x − y| / max(|x|, |y|)): LogNormalize and CLR,
variable features, the PCA and ICA values (a component's *sign* flipped in 7 of PBMC
3k's 10 PCA columns, 14 of the dimensionality-reduction tutorial's 20 PCA columns and
2 of its ICA columns, which a sign-free comparison ignores; a few of that tutorial's
near-zero values differ by up to 5.2e-7 relative, under 1e-10 in absolute terms), the SCT model (its
largest move, `residual_mean`, 1.27e-9 relative), WNN weights, cell-cycle scores,
JackStraw (byte-identical), the Xenium and Lazy anchors, the hashing calls
(byte-identical) and the observed Moran's I. All nine `FindMarkers` tests are in
this group too, their p-values within 1.3e-10 relative; a few columns are
bit-identical, most are not. (On the earlier 703/480-cell clusters the `LR` test's
p-values differed by up to 6.4e-5 relative in 560 genes, none crossing 0.05.)

**Moved, and why it does not change a result:**

| What | Size | Cause |
|---|---|---|
| Row order of the `t` and `bimod` tables | Order only (147 and 1,026 rows); values as above | Probably near-ties: the rows that moved have p-values that agree across versions only to about 1e-12 (not isolated). |
| CCA anchors (ifnb) | 2,860 → 2,859 (2,856 shared); mean score 0.52562 → 0.52521 | 5.6.0 rewrote the anchor-scoring code (the runs used one thread, so it is not threading) |
| RPCA anchor scores | Same 654 anchors; mean score 0.57151 → 0.57155 | Same |
| R's clusters on ifnb | ARI between the two Seurat versions 0.97–0.99 | Probably the new nearest-neighbour backend (not isolated). The truecell-against-R table moves in the third or fourth digit (CCA partition ARI 0.9145 on 5.5.1, 0.9088 on 6.0.1). |
| R's t-SNE layout | Different layout; the two versions share 0.911 of each cell's 30 nearest neighbours | Probably the flipped PCA signs it starts from (not isolated). Comparison is by shared neighbours, so nothing fails. |
| `MixscapeLDA` guide assignment (THP-1) | 2 of 20,729 cells assigned differently | Not isolated. truecell matches 6.0.1 on every cell. |
| Reference-mapping scores (panc8) | 2,654 anchors on both versions (counts compared, not the pairs), no label changed, largest score move 0.004; `MapQuery`'s `ref.pca` moved by up to 0.08 (2 of 2,394 cells get a different 30-neighbour set) | Anchor scoring |
| Sketched leverage, sampled cells | Exact leverage identical (rank correlation 1.0); 2,370 of 4,000 sampled cells shared (370 of 2,000 leverage-sketch cells; all 2,000 uniform). `ProjectData` accuracy 0.8991 → 0.9070 | 6.0.0 draws the random projection in blocks, so the same seed gives other numbers. truecell draws as 6.0.1 does (#407). |
| Moran's I p-values (Xenium) | Differ on every run, 14–19 rows, up to 0.8 relative | Not a version effect: `Rfast2::moranI` takes its p-values from unseeded random permutations. The observed values are identical. |
| SCT `min_variance` | recorded as 0.04, not `"umi_median"` | 6.0.0 resolves the floor before storing it. A query mapped with the model still gets 0.04, whatever the model's own floor ([below](#the-least-variance-of-an-sct-query)) |
| `Radius()` on a `VisiumV2` | `NULL` → a value (0.0077 at 38f39e3, 18 Dec 2026; not re-measured on 21 Dec) | Fixed in 5.6.0 ([#10454](https://github.com/satijalab/seurat/pull/10454)) |
| `avg_log2FC` (DE suite) | 1.8e-15 from truecell's on 5.5.1, bit-identical on 6.0.1 | One unit in the last place |

**What this does not show.** The tutorials only exercise some of what 5.6 and 6.0
changed. The PCA feature cap, factor levels in `ProjectData`, SCT re-correction after
subsetting and the 6.0 image orientation are in none of them; they were checked
separately, in [the table above](#seurats-own-fixes-checked-one-at-a-time), and match.
The other fixes, per-feature `RunMarkVario` among them, have no recorded result, so
truecell may still differ from 6.0.1 there. "M0 leftovers" in
[`ROADMAP.md`](https://github.com/GenomicAI/truecell/blob/main/ROADMAP.md) lists them.

### Every function on three datasets { #three-datasets }

The tutorials check most methods on one dataset each. In December 2026 the ported functions
were compared once more with Seurat 6.0.1, on three or more datasets. Each function got Seurat's
own result from the step before, so that a difference could not come from an earlier step, and
Seurat's neighbour search was set to exact. "Exact" means a relative difference of 1e-8 at most,
or the same labels.

| Functions | Datasets | Result |
|---|---|---|
| Readers, normalisation, variable genes, scaling, PCA, neighbours, clusters | PBMC 8k, ifnb, panc8, THP-1 CITE-seq | Exact, but for regression (3e-8) and PCA (at most 5e-7). With each tool's own neighbour search, clusters agree at ARI 0.92 to 0.99. `percent.mt` differs by up to 0.3 % relative when the object holds totals you supplied: Seurat divides by those, truecell by the matrix's own |
| ICA, supervised PCA, t-SNE, JackStraw | PBMC 8k, ifnb, panc8 | ICA and supervised PCA the same up to sign, within 2e-9. The same significant components in JackStraw. t-SNE keeps as many of each cell's neighbours as Seurat's, and so does UMAP |
| SCTransform v2 | PBMC 8k, ifnb, K562 | Same variable genes. Same corrected counts on two; on K562, 10 of 12.6 million differ, by 1 |
| SCTransform v1 | PBMC 8k, ifnb, K562 | Same corrected counts everywhere. Same variable genes on two; 2,983 of 3,000 on ifnb |
| The nine marker tests, with and without covariates; conserved markers | PBMC 8k, ifnb, panc8 | p-values equal, except `mast` (at most 1.4e-4 decades) and `deseq2` on single cells (at most 0.15 on ifnb and, at p = 1e-85, 1.7 on PBMC 8k; panc8 has fractional counts, on which both stop). Seurat rounds the AUC of `roc`, and leaves out up to 5 genes that its `negbinom` and `poisson` cannot fit; here they have p = 1 |
| Pseudobulk sums and means | ifnb (8 donors), panc8 (4 donors), THP-1 (3 replicates) | Exact |
| Donor-level `deseq2` against DESeq2 | the same | 99.5 % of the calls at a 5 % false discovery rate. The p-value of a gene at the limit where DESeq2 calls its dispersion an outlier can differ by up to 9 decades |
| Module and cell-cycle scores | PBMC 8k, panc8, K562 | Exact, with the control genes the same seed gives Seurat |
| Harmony, CCA, RPCA, v4 anchors | ifnb, panc8, PBMC 3k + 8k | Anchors, RPCA and `integrate_data` exact. Harmony r ≥ 0.989, same mixing. CCA: see [below](#what-actually-differs) |
| Label transfer and `map_query` | ifnb, panc8, PBMC 3k → 8k | Same anchors and labels, scores within 7e-9 |
| Leverage scores, sketches, on-disk matrices | PBMC 8k, panc8, Xenium breast (164,000 cells) | Same sketches, leverage and projections |
| WNN | CBMC, THP-1 CITE-seq, PBMC 5k protein | Same weights, graphs and clusters, from the same PCA |
| `hto_demux`, `multiseq_demux` | PBMC hashing, hashed cell lines, THP-1 CITE-seq | Same calls, but for 0.4 % on THP-1 with `kfunc="kmeans"`, and the names of doublets with `autothresh`, which Seurat takes from the wrong rows |
| Mixscape | THP-1 pooled and arrayed, K562 | Same classes, probabilities within 2e-14 |
| Coordinates, Moran's I, mark variogram, niches | Visium brain, kidney and lymph node, Xenium brain and breast | Exact; mark variogram 2e-8. 5 to 527 Visium cells per slide have a tie between neighbours, and the two tools take another one |
| Merge, subset, layers, `fetch_data`, identities, renaming, `diet_truecell`, `top_features`, export to AnnData and back | PBMC 8k, ifnb, panc8 | Exact, but for two deliberate differences: `reorder_ident(reverse=True)` reverses, which does nothing in Seurat, and identities given as text are sorted, where Seurat takes them as they first appear |
| The values given to the violin, ridge, dot, scatter, reduction, loading, elbow and heatmap plots | PBMC 8k, ifnb, panc8 | Exact. This compared values and not curves; [some plots](#what-actually-differs) also smooth them |

It found ten groups of defects, most of them in odd inputs the tutorials do not have. All are fixed
([#432](https://github.com/GenomicAI/truecell/issues/432),
[#434](https://github.com/GenomicAI/truecell/issues/434),
[#436](https://github.com/GenomicAI/truecell/issues/436),
[#438](https://github.com/GenomicAI/truecell/issues/438),
[#440](https://github.com/GenomicAI/truecell/issues/440),
[#442](https://github.com/GenomicAI/truecell/issues/442),
[#444](https://github.com/GenomicAI/truecell/issues/444),
[#446](https://github.com/GenomicAI/truecell/issues/446),
[#448](https://github.com/GenomicAI/truecell/issues/448),
[#450](https://github.com/GenomicAI/truecell/issues/450)). It did not
cover CosMx, MERSCOPE, STARsolo and Parse files, the spatial and Mixscape plots, or GLM-PCA and
Leiden, whose R packages were not at hand. The plots and Leiden have been compared since.

### Two kinds of comparison, deliberately

Some tutorials pin nothing: both sides start from the same 10x bytes and run
their own pipeline end to end. That tests what a user actually experiences — the
same cells surviving QC, the same variable genes, the same clusters. PBMC 3k is
one of these.

Others pin the cells and features and hand them to R explicitly, so a difference
in an earlier stage cannot pose as a difference in the one under test. The DE
suite is the clearest case: all nine tests run on **one shared cluster
assignment**, because otherwise a clustering difference would surface as a DE
difference and be attributed to the wrong function.

### Anchors, not vibes

Each comparison declares specific quantities. An *anchor* is one named number
that must match, at a stated tolerance or exactly. "91 of 91 anchors match, 82
of them with no tolerance" is a claim you can check line by line; "the object model works" is
not.

## What the checking has caught

The tutorials are the debugging apparatus, not a showcase. Each vignette names
the defects its own comparison found, and the table adds those a later review
found in the same area:

| Tutorial | Found |
|---|---|
| [Anchor internals](tutorials/anchors_vignette.md) | **18** — CCA standardizing instead of L2-normalizing, randomized SVD drifting reciprocal-PCA's trailing PCs, `integrate_layers` silently running v4's algorithm behind the v5 name, a symmetrized KNN graph, a missing SNN diagonal; and **1 found by a review** (#174): `find_integration_anchors` used only the anchor features every object had already scaled, where Seurat scales them all |
| [The object model](tutorials/objects_vignette.md) | **11** — a split/join round trip that silently misordered columns, `FetchData` returning sparse objects instead of numbers, an inert command log |
| [Batch integration](tutorials/integration_vignette.md) | **8** — a crash on unequal batch sizes, and a 4× under-integration: RPCA's batch mixing 0.222 → 0.867 → 0.991, on truecell's clusters before `find_clusters` ran Seurat's optimiser (0.915 now; Seurat 0.916–0.917) |
| [Out of core](tutorials/lazy_vignette.md) | **7** — five functions that densified the whole store, so going on disk *raised* peak memory 4.6× |
| [Spatial statistics](tutorials/svf_vignette.md) | **3** — Moran's I on a kNN graph instead of R's inverse-square weights, centroids with no radius, unclosed polygons |
| [Dim-reduction extras](tutorials/dimreduc_vignette.md) | **3** — a too-tight JackStraw null, the wrong aggregation test, and a null refit with a different PCA estimator |
| [Leverage sketching](tutorials/sketch_vignette.md) | **2** — full-rank leverage, anchor-based label transfer. A review later found a third: `project_data` scaled the full data with its own means and SDs, where Seurat uses the sketch's ([#205](https://github.com/GenomicAI/truecell/issues/205)) |
| [Reference mapping](tutorials/refmap_vignette.md) | **2, found by a review rather than by the tutorial** — the query scaled with its own means and SDs, and L2-normalised before the PCA, where Seurat scales it with the reference's. A one-type query came out 41 % right where Seurat gets 100 %. The tutorial's query holds every cell type, and it was compared against a non-default Seurat call (`k.filter = 200`), so it agreed at 98.87 % ([#172](https://github.com/GenomicAI/truecell/issues/172)). The UMAP placement had the same scaling defect, left out reference PCA genes the query had not scaled without a warning, and skipped `MapQuery`'s correction across the anchors; the tutorial compared only the pictures ([#173](https://github.com/GenomicAI/truecell/issues/173)) |
| [The DE test suite](tutorials/de_vignette.md) | **2** — Seurat's pseudocount applied to the group mean instead of the sum, which also changed *which genes* `logfc_threshold` returned |
| [Visium](tutorials/visium_vignette.md) | **1 in truecell, and 1 in Seurat** — the first tutorial where R is the one that's wrong |

Two lessons worth stating outright, because both cost real time:

**A documented caveat is where a defect hides.** Twice, a genuine bug sat behind
a comment explaining it as an expected language difference — the SCTransform
model was one, JackStraw's null another. A "known difference" nobody has measured
is a hypothesis, not a finding.

**A fix can make the headline number worse and still be the fix.** Sketching's
`project_data` scored *above* Seurat while it was broken. When a divergence
flatters the port, that is a reason to look harder, not to keep it.

## Known differences still open { #known-differences }

Defects and gaps, as opposed to choices, are listed here while their issue is open. The
comparison is with Seurat 6.0.1. None is open now.

Arguments of Seurat's that a ported function does not take are in
[`tests/data/seurat_arguments_not_ported.json`](https://github.com/GenomicAI/truecell/blob/main/tests/data/seurat_arguments_not_ported.json),
with the reason, and functions not ported yet are in the
[parity table](parity.md).

## What actually differs { #what-actually-differs }

Real, understood, and not going away:

**Clusters differ only where the graphs do.** `find_clusters` runs Seurat's own
modularity optimiser, so the same graph gives the same partition: every one of 12
runs on PBMC 3k's SNN graph, and Seurat's 16 clusters on ifnb's RPCA graph (exact `rann` neighbours), cell
for cell. End to end each tool builds its own graph, and on PBMC 3k the two
partitions agree at ARI 0.957, nine clusters on both sides. Where edge weights tie
exactly, Seurat's own partition depends on the processor: built for arm64, its C++
fuses a multiply-add that flips near-tied moves. truecell follows the x86_64 build,
as it does for `clara`.

**Leiden uses the graph's weights, and Seurat's default does not.** `FindClusters(algorithm = 4)`
runs `leidenbase` without handing it the weights of the edges, so two cells that share one
neighbour count as much as two that share twenty: setting every weight to 1 gives the same
clusters. truecell uses the weights, as Seurat's own `leiden_method = "igraph"` does, and
as leidenbase does when it is given them. On a small graph whose blocks only the weights
tell apart, those three find the four blocks and Seurat's default finds two. On the shared nearest
neighbour graphs of PBMC 3k and 8k, at resolutions 0.4 to 1.2:

| Compared on the same graph | Agreement (ARI) |
|---|---|
| truecell and Seurat's default | 0.64 to 0.94 |
| the same, with truecell given no weights either | 0.83 to 0.997 |
| truecell and Seurat's `igraph` method | 0.66 to 0.97 |
| one tool with itself, two seeds | 0.66 to 0.999 |

So the seed can move Leiden's clusters as much as the choice of tool. Seurat counts its clusters
from 1 and truecell from 0, the largest first. The default, `algorithm=1`, gives Seurat's own
clusters on the same graph.

**Smoothed curves in plots.** `ridge_plot` draws Seurat's curves, with the
first group at the top where Seurat has it at the bottom, and `plot_perturb_score` draws them too.
`vln_plot` differs for a gene that is 0 in more than three quarters of a group's cells. Seurat takes
its smoothing width from the quartiles, which are then equal but for the noise of 1e-5 it
adds, so the violin is a line. truecell uses the standard deviation there, which is R's own rule
without the noise, and draws a shape. Other violins agree to 0.2 % of their width. On a log axis
(`log=True`) Seurat's noise is 1/200, and they agree to 3 %.

The default colours of a violin or ridge plot are also those of the other plots here. Seurat leaves
a group of one cell, which has no curve, out of the colours, so the others change theirs.

**`fov.crop` takes the coordinates as they are stored,** as `Crop(coords = "tissue")` does. Seurat's
default is `coords = "plot"`, which swaps x and y, as its plots do.

**Options that do what they say, where Seurat's do not.** The numbers behind each plot are
Seurat's, but for these:

| Option | Seurat 6.0.1 | truecell |
|---|---|---|
| `obj.idents = "name"`, not a column | Every cell gets that identity, so a misspelt column merges them all | `KeyError` |
| `downsample`, with cells that have no identity | Each identity can get fewer cells than there are | As many as asked for, or all there are |
| `sort` in violins and ridges | `"increasing"` puts the highest mean first, and `"decreasing"` the lowest | The other way round. `True` is the highest first in both |
| Colours and sizes of highlighted groups | Colours go to the groups from the last name to the first, sizes in the order given | Both in the order given |
| `cols` of `dot_plot(split_by=...)` | In the order the conditions come up in the cells | In the order of the conditions' levels |
| `cluster_idents` with `group_by` | The order found is put on the active identities | The groups drawn are put in it |
| `split_plot`, when a group lacks one of the conditions | The halves after it change sides | Each condition keeps its side |
| `log` with `y_max` | `y_max` is not used | It is |

`feature_plot(blend=True)` follows Seurat in having two steps for each gene: a cell gets the
gene's colour when it is above the middle of the gene's range. The key beside it shows more shades
than are drawn, in both tools.

**The size of a dot means the same in every `dot_plot`.** It runs from 0 to 100 % of cells. Seurat
stretches it over the percentages in the plot, so its smallest dot has no size even when most of
the group's cells have the gene. `scale_min=None, scale_max=None` does that here.

**CCA on small batches can differ when a batch lacks a gene.** A gene that a batch
does not express has one constant value there in the joint `scale.data`. Seurat leaves
the gene out if its computed variance is exactly 0, which hangs on the value's last
digits, and those depend on the processor Seurat was built for. truecell keeps every
such gene, so its result is the same on every machine. With
`integrate_layers(method="cca")` on a planted case, one gene absent from a batch of 75
cells moved that batch, and most of a batch combined with it, by up to 0.4. The whole
of ifnb is not affected. With 1,500 cells of each of its two conditions, and with up to 1,500 of
each of panc8's five technologies, some cells moved by up to 0.46 and 1.5 (median 4e-8 and
5e-3). The batches mixed, and the cell types stayed together, as in Seurat to 0.001 ([#361](https://github.com/GenomicAI/truecell/issues/361)).

**A very small batch gets a warning here and an error in Seurat.** The anchor score looks at
`k_score` neighbours of a cell in its own batch, 30 by default. Seurat stops with "Cannot find
more nearest neighbours than there are points" when a batch has 30 cells or fewer. truecell
scores such a batch on the neighbours it has, and a warning names the batch, its size and the
setting. With a `k_score` below the size of the smallest batch, the warning goes and Seurat
runs too. `find_transfer_anchors` stops in both tools.

**Genes that a dataset lacks are left out of the integration.** If you name anchor genes that
one dataset does not have, `find_integration_anchors` leaves them out and a warning names them.
Seurat keeps them, and `IntegrateData` then gives the cells of that dataset values for genes
nobody measured there. With 10 of 60 genes missing from one of two batches, those values also
moved the other 50 genes, by up to 1.6 on the log scale. truecell's result is Seurat's on the
50 genes both batches have.

**A cell without counts has no place in the anchor filter.** `k_filter` keeps an anchor when its
cells are near each other in normalised expression, and an empty cell is as far from one cell as
from any other. Rounding decides which of its anchors stay: in a planted case of 720 cells one of
2,684 differed, which moved the other scores by up to 4e-4. Without the filter, as in
`integrate_layers`, both tools agree. Quality control removes such cells.

**Labels in `transfer_data` can be numbers, and score columns keep the label as it is.** Seurat
refuses a vector of numbers, such as cluster numbers, with "None of the provided refdata elements
are valid"; truecell uses them as labels. The score of a label `T cell_1` is in
`prediction.score.T cell_1`, where R writes `prediction.score.T.cell_1`.

**`HarmonyIntegration` clusters for longer than Harmony's own default.** Seurat sets
`max.iter.cluster = 20` and `epsilon.cluster = 1e-5`. harmonypy, which truecell calls, and R's own
`RunHarmony` use 4 and 1e-3, and so does truecell. To get Seurat's settings, pass them to
`run_harmony` or `integrate_layers`: `max_iter_cluster=20, epsilon_cluster=1e-5`. The other
settings are the same in both. On 720 cells in three batches the seed matters far more: with the
same seed the two settings share 99 % of each cell's 15 nearest neighbours, and two seeds with
the same settings share 84 %, in R as in truecell.

**Harmony follows Seurat only with harmonypy 2.0 or newer.** `truecell[integration]` asks for it.
Harmony 2, in R and in Python, fits the strength of the correction (`lambda`) to each cluster.
harmonypy 0.x is Harmony 1, which uses 1 for all. If an older installation still has it, `run_harmony`
warns. On the same 720 cells it moves the cells about 40 % further, and its result shares 71 % of the
neighbours with R's in place of 84 %, about as many as the uncorrected PCA does (70 %).

**Fewer genes in `integrate_data(features_to_integrate=)` do not change their values.** With three
or more datasets, or with a reference, Seurat finds the anchor weights of a later step on those
anchor genes alone that were asked for. The same gene then has another value in a shorter list: with
20 of the 60 anchor genes of three batches, by up to 2.2 on the log scale. truecell weights on
every anchor gene, so a gene's values are those of the full call. When the list holds every anchor
gene, the two tools agree.

**`weight_reduction` in the integration is read for the cells being corrected.** Seurat reads the
second entry of `weight.reduction` in every step, and stops when that lacks the cells of the step.
truecell takes the entry of the dataset it corrects, and one `DimReduc` with all cells can be given
once. A step that corrects several datasets together needs that, as their own reductions do not
compare.

**`map_query` refuses anchors found with `project_query=True`.** `MapQuery` runs on them, but it
looks for the query's neighbours in the query's own PCA and the reference's in the reference's, two
spaces with nothing in common. `transfer_data` takes such anchors in both tools.

**`map_query` pairs `reference_dims` and `query_dims` by dimension.** With `reference_dims` alone, the
query's columns that hold those dimensions are used, and a dimension the anchors lack stops the call.
`MapQuery` pairs by position, and replaces `query.dims` when the numbers differ. When both name
the same dimensions, the neighbours are the same.

**UMAP options are umap-learn's.** `run_umap` passes `spread`, `a`, `b` and the others to
umap-learn, and the curve it fits to `spread` and `min_dist` is Seurat's. Two arguments have no
counterpart: `uwot.sgd` and `uwot.approx_pow` make uwot faster and less exact, and umap-learn has
nothing like them. `init` is Seurat's `uwot.init`, for the starts both libraries have (`"spectral"`,
`"random"`, `"pca"`, or positions); uwot's others, such as `"lvrandom"`, stop with a message.
A densMAP (`densmap=True`) is umap-learn's in Seurat too, and neither places new cells in one.

**`run_tsne` stops when it gets two inputs.** `RunTSNE` uses a distance matrix before `dims`, and
`dims` before `features`. As `dims` has a default, `features` alone does nothing there without
`dims = NULL`. truecell uses `features` when `dims` is left out.

**`run_umap(graph=)` optimises the layout; Seurat's `RunUMAP.Graph` does
not.** It passes `n.epochs %||% 0` to umap-learn. In the installed umap-learn
0.5.12, 0 epochs means no optimisation, so Seurat's layout is the spectral
start, rescaled to a 10 × 10 box. truecell optimises for 200 epochs unless given
`n_epochs`; `run_umap(graph=..., n_epochs=0)` gives Seurat's layout, the same
call to umap-learn's `simplicial_set_embedding` as Seurat's, then centred as
Seurat centres it (#274). Seurat 6.0.1's own call does not run on umap-learn
0.5.12, which does not accept its `approx_pow`, so that comparison is with
Seurat's arguments made from Python; R's `RunUMAP(nn.name = "weighted.nn")`, the
WNN vignette's path, goes through `uwot` instead.

**Variable-feature selection breaks exact ties the way the BLAS does.** vst's
loess is R's own interpolating fit, so standardized variances agree with
Seurat's to about 1e-13, and 1,999 of 2,000 genes are shared on PBMC 3k. The
one that swaps is an exact tie: two genes with identical counts, which R orders
by its last bit, and that bit depends on the BLAS R was linked against. Harmless
in itself, but it changes which genes a later stage sees, which is why references have to be
regenerated together rather than piecemeal.

**The Wilcoxon test is presto's, so it follows Seurat only where presto is
installed.** Seurat 6.0.1 runs its default test through presto when it finds it,
otherwise through limma, otherwise base R's `wilcox.test`. truecell computes it
as presto does: values ranked as single-precision floats, and no tie correction
for the group tied at the top (#236). Against `wilcox.test` that is up to 0.36 %
on the transfer bundle's log-normalised data and 5e-5 on its counts; against a
presto run, 5e-12. One presto behaviour is not copied: on a sparse layer holding
negative values it ranks every stored value above the zeros, and truecell ranks
values in order. Normalised `data` is never negative, and `scale.data`, which is,
goes through presto's dense path, which ranks in order. The two differ only for a v5
assay whose `data` you filled yourself with negative values, which Seurat stores as
sparse.

**`negbinom` follows `glm.nb` to where it stops, not to the maximum.** Seurat's
`GLMDETest` keeps whatever `MASS::glm.nb` returns, warnings and all. On a gene
with few non-zero cells `glm.nb` lets theta run out to 1e4 or more (a nearly
Poisson fit, where the likelihood's maximum is at theta below 1) and stops at its
iteration limit; the Wald p-value Seurat reports is the one from there, which is
why truecell's fit to the true maximum was up to 1e8-fold away on rare genes
(#235). truecell now runs the same method with the same starting values, limits
and convergence tests, and so does `poisson`. Against Seurat on PBMC 3k every
`negbinom` p-value agrees to 1.2e-9 relative and every `poisson` one to 3.3e-11; on
the transfer bundle, 1.4e-8. With `nCount_RNA` and `percent.mt` as covariates,
99.95 % of the `negbinom` p-values agree to 5e-8 and the furthest is 4.8e-6 away.
What is left is rounding. At large theta its score is a small difference of large
terms, which magnifies last-bit differences in the digamma values, in the fitted
means (about 4e-14 apart, from another QR solver) and in the order of the
arithmetic; with covariates, rounding can also make the fit stop a few rounds
earlier or later than R's. Genes Seurat skips (fewer than 3 expressing cells in both groups, no
variance, or a fit that stops with an error) get `p_val = 1` rather than no row.

A covariate that depends on earlier columns, such as a constant one or a batch equal
to the group, is left out in both tools. On genes with no counts in one group R's
check can miss a repeated column, and Seurat's p-value is then 0, or 1 to 12 digits, or
the gene is dropped; truecell gives the p-value of the model without that column.

**`bimod` can give p = 1 where Seurat gives 0 or NaN, on a gene whose detected values
are all equal in a group.** The test fits a normal distribution to the values of the
cells that have the gene. If those are all the same, their standard deviation is 0 and
Seurat's likelihood is infinite. `FindMarkers` then reports a p-value of exactly 0, or
NaN when the two groups share that one value. truecell uses a standard deviation of 1
there, on purpose: a few equal values are no evidence of a difference. Between clusters
0 and 1 of PBMC 3k it is two genes of 13,714. ZSCAN5A is in four cells of one group and
two of the other, and those two have the same value; CTD-2201I18.1 is in two cells with
the same value and in one. Seurat gives both p = 0 and truecell gives both p = 1.

**`mast`'s p-values agree to about 1e-4, and depend on which genes are tested.** Seurat
runs MAST with its defaults: each gene's variance is shrunk towards one estimated from
every gene tested, and the logistic coefficients have a weak prior. truecell does the
same, written from the published methods, MAST's help pages and its output, not its GPL
source (#374). On PBMC 3k every p-value is within 5.2e-5 of Seurat's, relative; the rest
comes from where MAST's optimiser stops. These cases can differ by more:

- **SCT data: not comparable gene by gene.** A gene whose detected values are all equal has
  no variance to learn from, and truecell leaves it out of the prior. MAST does so only when
  the variance it computes is exactly 0, which depends on rounding. In log-normalised data
  such genes are rare; on an SCT assay about 2,000 of the 8,000 genes tested hold one value,
  log(2). They pull MAST's prior towards no variance at all, and genes with hardly any
  spread then get far smaller p-values in Seurat. On PBMC 3k's SCT assay, each of 12
  clusters against the rest with the default filters, the largest gap was over 15 decades
  in 8 (RNFT1, cluster 10: 1e-76 in truecell, 6e-135 in Seurat) and 0.2 to 0.8 in the other
  4. Up to 4 genes per cluster were significant in Seurat only. The typical gene differs by less
  than 0.1 %. With those genes left out, the two agree to 4e-4 on cluster 10.
- **Small units.** truecell's p-values do not depend on the unit of the data. Seurat's do when
  the values are small: PBMC 3k's divided by 10 agree as before, but divided by 100 MAST's
  optimiser stops at another prior, and p-values end up to 20 decades from truecell's.
- **A few genes.** When the genes' variances are no more spread than chance makes them, the
  prior has no finite best weight, and each tool returns the large number it stopped at. In
  random panels of PBMC 3k's genes, a p-value differed by more than 1 % in 17 of 199 panels
  of three genes and 5 of 199 of five or ten (37 % and 42 % at most), and in none of 80 of
  thirty. In 2 panels of 480 MAST stopped with an error instead.
- With one gene left to test, `FindMarkers` stops with an error and truecell gives its
  p-value.
- **`scale.data`: not comparable.** The hurdle model needs zeros that mean "not detected", and
  scaled values have none. MAST fits its variance prior to every value that is not exactly 0,
  truecell to the positive ones, and p-values were up to 28 decades apart on made-up data.
  Neither means much, so truecell warns.

**`t` gives p = 0, with a warning, where Seurat stops on a gene with one value per group.**
If every cell of group 1 has one value and every cell of group 2 another, there is no spread
to judge the difference by. R's `t.test` stops with "data are essentially constant", and
`FindMarkers` with it, whatever the other genes. truecell tests the others, gives this one the
p-value of an infinite t statistic, and names it.

**Donor-level `deseq2` (`sample_col`) is truecell's own.** Seurat's `FindMarkers` has no such
argument. Its result is DESeq2's on the counts `aggregate_expression` gives: summed per group
and sample, rounded after summing, without the cells that have no sample. All genes that pass
the filters are tested, whatever `only_pos` and `features` ask for.

With 2 against 2 or 2 against 3 donors, DESeq2 finds the variance of its dispersion prior by
simulation. truecell finds the same quantity by maximum likelihood, without random numbers. On
40 simulated sets of dispersions with a known variance, truecell's estimate was off by 0.04 on
average and DESeq2's by 0.07. In 21 small comparisons made from ifnb, panc8 and THP-1 donors, 0 to
8 % of the genes at a 5 % false discovery rate were called by one of the two only.

**`LR` gives the exact p-value where a cell lies far from its group.** To compute the deviance of
a fit, R's `glm` limits each cell's linear predictor to 30 in size. A cell of one group that looks
entirely like the other, such as one without reads, can lie beyond that, and then counts by a wrong
amount. On 358 cells of made-up data, one of them empty, both tools fitted the same coefficients, and the
p-values of 8 of 86 genes differed by a factor of up to 220, all of them below 1e-77. truecell's are
those of the deviance written out. Genes this strong keep their place at the top, but can change order
among themselves.

**`roc` keeps the exact AUC.** Seurat rounds `myAUC` to three decimals before it sorts. The values are
equal after rounding truecell's, but genes that tie in Seurat do not tie here, so their rows can come
in another order.

**`find_all_markers` lists text identities in sorted order.** Seurat takes them in the order in which
they first appear among the cells. The genes and values of each cluster, and their order in it, are the same. An
order you declare, as with a categorical, is followed by both.

**`find_all_markers` treats a cell without an identity as `find_markers` does.** It is one of
the other cells of every cluster. Seurat's `FindMarkers` does that too, but its `FindAllMarkers`
leaves such cells out of the `wilcox` test while it counts them in the fold changes and
percentages, and stops with "subscript out of bounds" for the other tests.

**`subset_ident` needs `group_by`.** Seurat ignores `subset.ident` without it and compares
every cell. truecell raises an error.

**`scale_data(split_by=)` gives each cell its own values when it also regresses.** With
`vars.to.regress`, Seurat 6.0.1 puts the regressed groups one after another and then names the
columns as if no cell had moved. Unless the cells already stand in the order of the groups, they get
each other's values, up to 10.6 apart in the check. truecell's are those Seurat gives
to each group scaled as an object of its own. Cells without a group are 0 in both; with
`vars.to.regress` Seurat stops on them.

**`scale_data(model_use=)` gives 0 to a gene with the same count in every cell**, such as one no
cell has. Its residuals are rounding errors, which Seurat scales up to values of ordinary size. The other genes agree to 1e-13, and with
`"negbinom"` to about 1e-8.

**`loess_span` and `clip_max` of `find_variable_features` do something.** On its v5 assay, the
default, Seurat 6.0.1 accepts `loess.span` and `clip.max` and ignores both. truecell gives what
Seurat gives on a v3 assay.

**`latent_vars` stops where Seurat's p-values mean nothing.** Text and categorical
covariates are fitted as in R, one effect per level, and the p-values are Seurat's (#382).
When every batch is in one group only, the groups cannot be told from the batches: Seurat
returns p = 1 for every gene with `LR`, and with `negbinom`, `poisson` and MAST a p-value
that changes with the order of the levels. truecell raises an error. It also raises one for a
name it cannot find when others are found; Seurat warns and fits without it. A gene or
column name with a dash (`HLA-A`) works here, and stops Seurat, which pastes it into a formula.
A missing value is an error for `negbinom` and `poisson`; Seurat stops on it with one covariate,
and with two or more fits without the cell.

Only `mast` depends on the first level, which for text is the first in R's C locale. On panc8,
alpha against beta cells (600 each, 3,001 genes) with `tech` or `dataset` as the covariate,
each other choice of first level moved the p-values by a median of 0.1 to 1.2 % and by 4 to 80 %
at the 99th percentile, 8.7 times at most. At most 2 genes changed significance. On 20 made-up
genes, the order of an en_US locale moved them by up to 3 %.

When one covariate gives another, as `dataset` gives `tech`, the second adds nothing, and
truecell's p-values are Seurat's with the first left out. Seurat's own `negbinom` and `poisson`
can differ for a gene that some batch does not express: rounding lets R keep the repeated
column. With `["tech", "dataset"]` there, `negbinom` moved for 11 of 149 genes, 8 times at most.

**Where Seurat draws with R's `sample()`, truecell draws the same.** The control
genes of `add_module_score` and `cell_cycle_scoring`, JackStraw's permutations, the
cells of `max_cells_per_ident`, and the sketch of `leverage_score` and `sketch_data`
come from R's generator, seeded as Seurat seeds it (#407). Until then they were
NumPy's and this page called what followed a difference in RNG: cell-cycle phases
agreed for 96.0 % of cells, and now agree for all. Seurat 5.5.1 drew the leverage
sketch in another order than 6.0.1, so its sketched scores and cells differ from
truecell's as they do from 6.0.1's.

UMAP, t-SNE and Harmony take their random numbers from their own libraries. There,
differences get proved distribution-against-distribution over matched seeds, never
from a single pair.

SCTransform draws its step-1 cells and genes as R's `sample()` does after Seurat's
`set.seed(1448145)` (#263). The cells are always R's. **The genes are not, on many data sets.** They
are weighted by a density that comes out of an FFT, and R's FFT rounds
differently from NumPy's, so genes whose weights agree to the last bits can
change places. Measured on one Mac against Seurat 6.0.1:

| Counts | Step-1 genes that differ, of 2,000 | Theta, largest difference | Variable features shared |
|---|---|---|---|
| PBMC 3k, PBMC 8k, ifnb | 0 | 2e-9 relative | 3,000 of 3,000, same order |
| PBMC 8k, first 2,500 cells | 95 | 5.9 % | 2,999 of 3,000, another order |
| Two rounds of 24 planted sets | more than 0 in 13 and in 23 sets, up to 123 | not measured | not measured |

The computer matters as well: where its FFT rounds the other way, 90 genes
change on PBMC 3k, which moves theta by up to 1.2 %. With 2,000 candidate genes
or fewer nothing is drawn, and this does not arise.

**A second cause shows on deep full-length data, and there truecell does not follow Seurat.** R's
`glm.nb` fits a gene, then fits it once more only to report a null deviance. On a gene with thousands
of reads in few cells that extra fit can diverge and stop with an error. `sctransform` then has no
result, and takes the gene as not overdispersed (theta infinite). truecell gets the same theta at
every step and keeps it. On panc8's Fluidigm C1 cells (638 cells, 1.5 million reads in the median
cell) both tools draw the same 2,000 genes, and this happens to 5 of them. Smoothing spreads it: theta
moves by up to 2.4 %, and 2,948 of the 3,000 variable features are shared. With truecell made to drop
the same five fits, [the mapping tutorial](tutorials/sct_reference_vignette.md)'s integration genes
and labels are all Seurat's. CEL-seq and CEL-seq2 have no such gene and agree to 2e-10. Measured on
28 December 2026 with Seurat 6.0.1 and without glmGamPoi; with glmGamPoi installed `sctransform` fits
another way, which was not measured.

#### The least variance of an SCT query

SCTransform keeps a gene's expected variance above a floor. For the data a model is fitted on, `"v2"`
takes (median non-zero count / 5)², which is 0.1613 for panc8's CEL-seq2. For a query mapped with
that model Seurat 6.0.1 takes the median as 1 whatever it is, so the floor is 0.04, and truecell does
the same. `tests/test_transfer_reduction_vs_seurat.py` checks it against Seurat's projection, with a
model whose own floor is 0.64: with that floor in the query, three of its tests fail.

The table is for the default model, `vst_flavor="v2"`. `"v1"` draws its genes the same way. On
PBMC 8k and K562 it draws Seurat's: theta is within 1e-11 (relative), and the 3,000 variable
features are the same, in the same order. On ifnb 18 of the 2,000 differ, and 2,983 variable
features are shared. Two things are better than Seurat's on purpose. On
cells that all have one depth, v1 gives a gene its average as the fitted mean, where Seurat's
slopes are noise. And zeros stored in a sparse counts matrix change nothing, where Seurat counts
them as UMIs when it takes the median.

`aggregate_expression(features=, return_object=True)` divides each group by the total of the
features asked for, as Seurat does, and warns: the same gene gets another value in each list,
and one gene alone the same value in every group that has counts of it, however different they
are.
`totals_from_all_features=True`, which Seurat does not have, divides by the total of every
feature instead (#473). It is off by default.

Corrected counts are what the model expects at the median depth, not reads. In a cell much
shallower than that, a raw count of 0 can come back as 1 or more, in truecell as in Seurat.
On PBMC 3k and 8k, ifnb and panc8, each fitted whole, this is in at most about 8 % of the cells
for any gene, and on a Visium section of a mouse brain in up to 14 % (v2). A shallow sample next
to a deep one can get counts in all its cells for a gene none of them had a read of. Two things
here are not in Seurat (#470): a warning that names the genes when it happens in 10 % or more
of the cells and at least 10 of them, counted in each sample with `sample_col=`, and
`sctransform(keep_zeros=True)`, which leaves those zeros. It is off by default, so the counts
are Seurat's.

`fetch_residuals` and `get_residual` give Seurat's numbers, and differ in what they accept
(#483). Seurat's `FetchResiduals` needs the raw counts split into one layer for each model, and
its `GetResidual` stops on split counts whose samples have different genes; truecell finds each
model's cells by name in either. `FetchResiduals(reference.SCT.model =)` stops in Seurat 6.0.1,
so `reference_model=` is checked against `FetchResidualSCTModel`, the function under it. Where
the raw counts are missing, or no gene asked for has residuals, Seurat returns the stored
`scale.data` whatever was asked, and `fetch_residuals` raises. A gene left out because a model
lacks it is named in a warning; `FetchResiduals` says so only when no gene is left.

A gene that is variable in one sample and that another sample's model lacks has no residuals
in any sample, in truecell as in Seurat, whether the samples were split or merged. truecell
names such genes in a warning. `fill_missing=True` (#488), which Seurat does not have, keeps
them with a residual of 0 in the samples without them: residuals are centred within each
sample, so 0 says that the gene does not vary there. The two routes give the same models and
corrected counts. Their residuals are clipped at ±√(cells / 30), over the whole assay when the
counts are split and over each sample when it was transformed alone, in Seurat too.

SCT integration (#486, #487) differs from Seurat in what it checks, not in its numbers:

- `integrate_data` integrates the residuals when the anchors were found on them. Seurat's
  `IntegrateData` has to be told again, and otherwise corrects `data` without a word.
- `find_integration_anchors` stops when any anchor gene lacks residuals. Seurat looks for the
  record of a `PrepSCTIntegration` call, and accepts other genes if one of them matches in place.
- `integrate_layers` takes the samples from `group_by`, as for its other methods, where
  `IntegrateLayers` takes one sample per model. On an SCT assay without
  `normalization_method="SCT"` it says that the option exists; Seurat does not.

A gene whose variance equals its mean exactly is modelled as Poisson or not by the
last bit of the two. truecell rounds them as R does on an ARM Mac, where 2,000
planted genes of this kind all fall on R's side. An x86 processor can round R's sum
once more, so R there may decide some of them differently; that was not measured.

Where a small panel leaves a wide gap in expression between the genes the model is
estimated on, Seurat returns no model for the genes in the gap, and then no corrected
counts or variable features at all. truecell interpolates their model and warns.
Treat those genes' values as rough; the other genes are fitted as usual.

**A query cell with nothing to go on gets no label.** Where every prediction score is 0,
as when a query cell's anchors are all reference cells without a label, Seurat's
`TransferData` and `MapQuery` name the first cell type, because `which.max` of all zeros
is 1. `transfer_data` and `map_query` leave `predicted.id` missing (NaN) and warn with the
number of cells. Seurat did this for all 42 such cells in the case it was run on. They also
refuse `k_weight` below 2, and so does `integrate_data`: a single anchor always has weight
0. Seurat's `TransferData` stops there too; its `IntegrateData` returns only NaN.

**Mixscape runs with fewer control cells than Seurat accepts.** `CalcPerturbSig` stops when
a `split.by` group has fewer non-targeting cells than `num.neighbors`. `calc_perturb_sig`
averages all the group has and warns with the count; with none it stops too. In
`run_mixscape`'s posterior column the cells no mixture was fit to are NaN, where Seurat
writes 0.

**One hashtag is not enough to demultiplex.** Seurat's `HTODemux` and `MULTIseqDemux` call cells with
a single hashtag, though never a doublet, since nothing tells one from a singlet (with
`autoThresh = TRUE` `MULTIseqDemux` stops). `hto_demux` and `multiseq_demux` ask for two.

**A cell without counts does not stop `sctransform`.** Seurat's `SCTransform` stops on the first one,
because the logarithm of its total is not finite. truecell takes the total as 1, warns with
the number of such cells, and keeps them. Their corrected counts are what the model expects of
any cell, not reads: 456 of them for an emptied cell of a made-up panel. Leave such cells out first.

**Leverage scores of small data are exact.** Below 1.5 × `nsketch` cells, 7,500 by default, Seurat's
`LeverageScore` takes the leading 50 components from `irlba`, a solver that starts at random and
stops when it is close. `leverage_score` computes them to rounding. On 360 cells and 150 genes
Seurat's scores were 2e-5 to 9e-5 from an exact decomposition. With 30 genes, where 29 of the 30
components are wanted, `irlba` warned that it had not converged; the scores were 0.07 to 0.24 off,
on a scale from 0 to 1, and different in each run, whatever the `seed`. Above that size both tools
sketch, with the same draws and the same scores.

**Moran's I needs every cell in a place of its own.** Two cells in the same place have an infinite
weight. Seurat's `FindSpatiallyVariableFeatures(selection.method = "moransi")` then has no value for
any gene, and still ranks them in the order they came in, without a warning.
`find_spatially_variable_features(method="moransi")` stops and says why. The mark variogram has no
such weight and gives Seurat's values there.

A grid (`x_cuts=` and `y_cuts=`, Seurat's `x.cuts` and `y.cuts`) also gives an answer for such cells.
With one of the two given, Seurat makes no grid and does not say so. truecell uses it for both.

**Naming the genes in `sctransform` changes nothing but which residuals are kept.** With
`residual.features`, Seurat's `SCTransform` stores the raw counts as the assay's corrected `counts`,
and `data` as their logarithm. It also takes the floor on the variance from the named genes'
counts alone, so a gene's residuals depend on which others are named: weakly expressed genes
named together with strongly expressed ones moved by up to 2.5 on a made-up panel.
`sctransform(residual_features=)` keeps the corrected counts and the floor it has without the
argument. The variable genes are the same, and so are the residuals where the floors are.

**Sketched layers remember their own variable genes.** `leverage_score` and `sketch_data` score each
part of a split layer on the variable genes `find_variable_features` found in it, as Seurat does. If
you then set `variable_features` yourself, truecell scores on those. Seurat's `LeverageScore`
ignores them, for a layer in one piece too: it goes on with the ones it had found, or takes every
gene when there are none. `ncells` with a wrong number of entries or an unknown name stops here;
Seurat drops a surplus number, and stops on `c(x = 50)` where it wants `c(data.x = 50)`.

**Antibodies on a Visium slide can have an assay of their own.** For a bundle of genes and
antibodies, Seurat's `Load10X_Spatial` keeps one assay with a layer for each feature type.
`load_visium(separate_assays=True)` keeps the genes in `Spatial` and puts the antibodies in
`AntibodyCapture`. The normalised values are the same in both, to 5e-15 on a planted bundle,
because `NormalizeData` divides each layer by its own total. The totals are not:
`nCount_Spatial` is the genes' alone here, and genes and antibodies together in Seurat. By
default `load_visium` still puts every feature in one layer, with a warning, and each gene is
then divided by a total that includes the antibodies, which Seurat does not do. The next major
release will separate them by default. A bundle with several types and no genes stops with
`separate_assays=True`; Seurat loads it
([#471](https://github.com/GenomicAI/truecell/issues/471)).

**Control probes can be left out, or kept apart.** `load_cosmx` counts the control probes as
genes by default, as Seurat's `LoadNanostring` does. With `keep_controls="separate"` they get
assays of their own, `NegativeProbe` and `SystemControl`, which Seurat has no argument for, and
with `keep_controls=False` they are dropped. In both a cell with counts of control probes only
is dropped too. `load_xenium` drops the control features by default; `keep_controls="separate"`
gives them Seurat's assays. It keeps two kinds that `LoadXenium` loses: `Deprecated Codeword`,
which it leaves out, and `Blank Codeword` in a file that also holds `Unassigned Codeword`,
where it gives both one assay name and the second replaces the first. Protein counts can
differ: `LoadXenium` reads `cell_feature_matrix.h5` when there is one and divides its protein
counts by the file's `protein_scaling_factor`, and `load_xenium` reads the matrix folder and
does not scale them. With `"separate"`, and with `load_visium(separate_assays=True)`, a feature
the file gives no type counts as a gene, where Seurat leaves it out of the genes ([#472](https://github.com/GenomicAI/truecell/issues/472)).

**R's `clara` is architecture-dependent.** It gives different answers on arm64
and x86_64. The port targets IEEE/x86_64 semantics on purpose rather than
emulating whichever one a given laptop produces.

**Seurat's numbers depend on the machine more than truecell's do.** Every
tutorial was run on an Apple M5 Pro and again on Linux x86-64: the same code, and
the same package versions except four Bioconductor infrastructure packages one
patch release apart. truecell's deterministic steps gave the same cells,
variable genes, clusters, labels and marker rows on both. Seurat's moved: the
CITE-seq RNA clusters went from 16 on the Mac to 15 on Linux, PBMC 3k's cluster
agreement from ARI 0.928 to 0.969, and hashing from 99.81 % to 100 % (those were
measured before #165 and #169; on the Mac today PBMC 3k reads ARI 0.957).
Some of truecell's steps moved as well, each one that turns rounding into a
different choice: the sketch's sampling, JackStraw's p-values, Harmony in the
fourth decimal place, and which cell pairs become integration anchors. These
pages quote the Mac. [The tutorial index](tutorials/README.md#which-machine-the-numbers-come-from)
has both machines side by side.

**Seurat's default neighbour search is approximate.** `annoy` against an exact
search is a difference in the *reference*, not in either implementation. The
PBMC 3k, PBMC 8k and object-model verify scripts build their graphs with
`nn.method = "rann"`, the anchor one makes every search exact, and the reference-mapping
one finds its anchors with an exact search. The CITE-seq, integration, SCTransform, Xenium
and sketch ones do not, so their R neighbour graphs are approximate (the sketch script
switches only `ProjectData`'s neighbour search to `rann`). Two of them take a switch.
`IFNB_EXACT_NN=1` makes the integration script's searches exact, and its CCA and RPCA
clusters are then truecell's on Seurat 6.0.1. `CBMC_EXACT_NN=1` does so for the CITE-seq
script; given Seurat's variable genes too, whose last places are an exact tie, truecell
gives every cell Seurat's RNA cluster and label. Skipping it once cost one script a
false negative of 182 SNN edges. One step cannot be switched: `TransferData` calls
`FindWeights` without passing `nn.method`, so Seurat 6.0.1 always finds each
query cell's nearest anchors with annoy. That is the most likely reason 1 of the
2,394 transferred labels on panc8 differs, with 2,654 anchors on each side: an
earlier run with an exact search there too (2029428, 19 Dec 2026; not re-measured
on 21 Dec) matched every label.

## What is deliberately not compared, and why { #not-compared }

**UMAP coordinates.** `run_umap` is validated as an *implementation
correspondence* — same algorithm, same parameters, same input embedding — and its
output coordinates are deliberately excluded from every agreement metric in this
project. Which cells end up near each other is compared, [below](#layout-neighbours). That is a statement about UMAP, not about the port.

A UMAP embedding is not identified up to anything stronger than its topology. The
optimisation is stochastic and non-convex, so the layout is fixed only up to
rotation, reflection and the particular local optimum a run lands in; R Seurat
drives [`uwot`](https://github.com/jlmelville/uwot) and truecell drives
[`umap-learn`](https://umap-learn.readthedocs.io), and the two differ in
initialisation strategy, neighbour-graph construction and optimisation detail.
Two runs of the *same* library on the same data with different seeds already
disagree on coordinates. A coordinate-level agreement number would therefore
measure the seed and the library, and a *high* one would be the surprising
result.

What carries the weight instead is everything either side of it: the neighbour
graph the embedding is computed from is compared directly, and the cluster
assignments plotted on it are scored by ARI. If those agree, the picture agrees
in the only sense a UMAP picture means anything — which clusters exist and which
cells are in them, not where on the page they landed.

The same reasoning applies to any figure-level comparison: plots are checked for
*what they encode*, never for pixel agreement.

### Layouts are compared by their neighbours { #layout-neighbours }

What two runs of UMAP, t-SNE or Harmony should have in common is which cells lie next to each
other. So the test takes each cell's 15 nearest neighbours in one layout and counts how many are
also among its 15 in the other. R's own runs with different seeds set the standard. On 720 cells
in three batches, with 20 seeds in each tool:

| | Two runs of R | One of truecell, one of R | A wrong setting |
|---|---|---|---|
| `run_umap` | 61 % | 61 % | 55 % (Euclidean distances) |
| `run_tsne` | 80 % | 81 % | 72 % (half the perplexity) |
| Harmony | 84 % | 84 % | 77 % (one round only) |

`tests/test_embeddings_vs_seurat.py` holds truecell to a floor between the last two columns:
57 %, 77 % and 79 %. For UMAP this does not see everything: 15 neighbours in place of 30, or a
`min_dist` of 0.01 in place of 0.3, change the share by 2 points at most, so other tests hold those
settings. The curve UMAP fits to `min_dist` and
`spread` is not random, and agrees with Seurat's to 3e-6 for five values of `min_dist`.
`tests/test_layout_options_vs_seurat.py` does the same for a UMAP and a t-SNE from genes, for a t-SNE of
some of the cells or from distances, for Harmony with `tau`, and for the curve at three values of `spread`.

## Numbers that move are declared as bands { #bands }

A comparison that legitimately varies used to carry a prose caveat — "expect
around 22 of 50 here" — and prose does not fail a build. A regression landing
inside the expected spread read as normal variation.

`tutorials/bands.py` replaces those caveats with `Band` objects carrying a range
**and the reason for it**. Every tutorial declares one for each number it publishes, and
its `--report` prints a verdict per band and exits non-zero outside one. A number that is
printed without a band is in the script's `NOT_BANDED` table, with the reason. Three rules
make them worth having:

- **A band on a number that moves came from a sweep, not from one run.** The
  Harmony band is 30 seeds. The band ends a little outside the sweep, and its reason
  quotes the sweep.
- **A number no seed moves gets the narrowest band its cause allows**: a single value for a
  count, 1e-11 where only rounding is left, and otherwise the measured value with the cause
  of the difference.
- **A missing measurement fails.** `Band.holds(nan)` is `False`, because a
  measurement that quietly vanished is exactly how a stale reference goes
  unnoticed. So does a lost row: how much was compared has a band of its own.

| Band | Range | Why it is where it is |
|---|---|---|
| JackStraw PC cutoff | truecell = R | `jack_straw` makes R's permutations with R's seeds (#407), so all 20 scores agree to 2e-13 and both tools keep 14 PCs. Another permutation is another answer: over 60 seeds of independent draws both tools keep 10 to 16. |
| The eight DE p-value tests | exactly 50 | One dropped gene is a regression. All eight gave 50 of 50 both before and after `find_clusters` began running Seurat's optimiser, which moved cells between the two clusters. At `deseq2`'s cut the 50th and 51st genes sit 1.2 decades apart in both tools (5.0 and 4.9 on the earlier 703/480 clusters); within three ranks of it IFI6 differs by 1.8 decades and SPI1 by 0.2. |
| `roc` max ∆AUC | ≤ 5e-4 | Half a unit in Seurat's third decimal. Measured 5.0e-4 (0.0005000000000000004) against both Seurat 5.5.1 and 6.0.1 — bands are inclusive by design, and this one sits on its boundary. |
| PBMC 3k clusters, ARI | ≥ 0.85 to ≥ 0.91, by resolution | Louvain's seed. The floor sits below the lowest of seeds 0-29; see `CLUSTER_BANDS`. |
| Harmony clusters, ARI, the best of five `find_clusters` seeds | ≥ 0.95 | 0.974-0.977 over 30 seeds taken five at a time. RPCA's clusters would score 0.77 and CCA's 0.94. At four of Harmony's own seeds 0-10 its embedding gives another near-equal clustering, which splits CD14 Mono on batch, at every clustering seed (0.76-0.78); the default is not one of them. RPCA's embedding has the same two answers and `find_clusters`' seed picks (7 of 30 at 0.79), so its band, ≥ 0.93, is on the best of five as well. |
| Module scores, Pearson and Spearman | ≥ 0.999999 | The control genes are Seurat's own draw (#407), so rounding is all that is left. |
| Sketched leverage, Spearman | ≥ 0.999999 on Seurat 6.0.1, ≥ 0.935 on 5.5.1 | truecell makes 6.0.1's draws (#407). 5.5.1 made them in another order: 0.944-0.948 over 20 seeds of independent draws. |
| SCTransform's theta, Pearson | ≥ 0.994 | sctransform fits 2,000 genes it draws: 0.9956-0.9991 over 21 seeds. |
| ICA components, mean and lowest matched \|r\| | ≥ 0.999999 | `run_ica` takes `icafast`'s steps from `icafast`'s start (#270), so no seed moves it: 1 to 4e-15, and at most 2.9e-10 in a cell's value. |
| Cells, genes, proteins or anchors compared | one value | A row one tool lost, or a NaN, is left out of every correlation, share and largest difference, so each script counts what those rest on. |

`max |Δlog2FC|` is one band over every test, `deseq2` included: all of them
report Seurat's fold change on the same matrix, so all of them agree to 1.8e-15 against Seurat 5.5.1 and exactly against 6.0.1,
one unit in the last place of a double, read against R's hex-float tables.

## The reference has to be the one the handoff asked for

Three of the comparison paths would silently accept an out-of-date R reference,
and one was actively doing so: a Python run from 25 July compared against R files
from 19 July, taken on a *different* cluster assignment, printing a full parity
table that showed `wilcox` at 48 of 50 with p-value Spearman 0.907. Against a
matching R run it is 50 of 50 at 1.000000. The regression was in the reference.

The guards now in `tutorials/bands.py`:

- **DE**: `pct.1` and `pct.2` must agree to 5e-4. They are counts of detected
  cells per group with no statistics in the way, which is what makes them the
  discriminator — they had differed for 12,491 of 13,712 genes. Seurat rounds
  them to three decimals and truecell now rounds them the same way, so a current
  run agrees exactly; the 5e-4 allows for a table written before it did.
- **Dim-reduction**: exact cell-set and feature-set equality. The old code
  reindexed R's frame onto Python's cells, which filled absent barcodes with NaN
  and printed `nan` correlations without complaint.
- **`pytest` no longer corrupts the handoff.** `prep()` wrote the HVG and cell
  lists unconditionally, so running the test suite replaced 2,000 real variable
  features with 100 synthetic genes named `GENE171` — which the R verify script
  then read.

## The annotations that only exist for readers { #the-annotations-that-only-exist-for-readers }

Three groups of annotations in this package name symbols that do not exist at
runtime. All are guarded by `if TYPE_CHECKING:`, and all are deliberate:

- `matplotlib.figure.Figure`, on all 17 plotting functions, so matplotlib stays
  an optional dependency;
- `Neighbor` in `graph.py`, because `Graph` and `Neighbor` convert into each
  other and a module-scope import would be a genuine cycle;
- `Truecell` in `compat/anndata.py`, for the same reason.

**`typing.get_type_hints()` raises `NameError` on all 19 of them**, and that was
recorded as a blocker for this documentation site. It turned out not to be one.
mkdocstrings reads annotations *statically*, through griffe, without importing
the module — so the signatures render and the types cross-link precisely
*because* the deferred imports are there. Runtime resolution is a separate
question that nothing here needs an answer to.

## Reproducing any of it

```bash
git clone https://github.com/GenomicAI/truecell.git
cd truecell && uv sync --all-extras --locked && source .venv/bin/activate

python tutorials/pbmc3k_de_tutorial.py
Rscript tutorials/pbmc3k_de_verify.R
python tutorials/pbmc3k_de_tutorial.py --report
```

Every vignette's header names the datasets it needs and the R packages beyond
Seurat, and `renv.lock` has the versions the references were made with. That file is
written from an installed library, and `renv::restore()` has not been tried on it. Data downloads on first run to `~/.truecell_data/`; the full set is about
770 MB.
