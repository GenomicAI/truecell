# Batch integration — Harmony, CCA & RPCA (R Seurat vs Truecell)

A side-by-side port of Seurat's [integration vignette](https://satijalab.org/seurat/articles/integration_introduction)
on the Kang et al. 2018 PBMC dataset (`ifnb`): ~14,000 human blood cells, half
left resting (**CTRL**) and half stimulated for six hours with interferon-β
(**STIM**). Interferon drives a strong, near-global transcriptional response, so
without correction the cells split first by *condition* and only then by *cell
type* — the textbook batch effect.

The task integration solves: **make the same cell type from the two conditions
overlap, without erasing the biology that separates cell types.** Truecell ships
three integration paths, and this walkthrough runs all three against their Seurat
references on identical counts:

- **`run_harmony`** ↔ `RunHarmony` / `HarmonyIntegration` — iteratively nudges the
  PCA embedding so batches mix while clusters hold.
- **`integrate_layers(method="cca")`** ↔ `FindIntegrationAnchors(reduction="cca")`
  + `IntegrateData` — anchors are mutual nearest neighbours in a shared
  canonical-correlation space.
- **`integrate_layers(method="rpca")`** ↔ `RPCAIntegration` — the reciprocal-PCA
  variant: each dataset is projected into the other's PCA space before the
  mutual-nearest-neighbour search.

> **Why this tutorial exists.** Every integration function landed in v0.2.0 and
> had only ever been checked against synthetic fixtures with *balanced* batches.
> This is the first time they meet a real dataset with a Seurat reference and
> unequal batch sizes (CTRL 6,548 vs STIM 7,451). Integration embeddings are
> *not* expected to be coordinate-identical — harmonypy and R's harmony are
> separate implementations — so the target is *do the two tools recover the same
> structure*: the same collapse in batch separation, the same recovery of cell
> type, cluster partitions that agree. **This tutorial is also the first in the
> initiative to find real defects** — see the concordance section.

---

## The data — ifnb, through the export bridge

`ifnb` is a curated SeuratData object with no clean raw source, so both languages
read the **same counts**, exported once from R by `tutorials/export_seuratdata.R`
into a 10x-style matrix folder. That guarantees byte-identical input and cell
order — the same discipline every other tutorial gets from a shared GEO download.

```
14,053 genes × 13,999 cells   ·   CTRL 6,548 / STIM 7,451   ·   13 cell types
```

The `stim` column is the batch to remove; `seurat_annotations` is the cell-type
label to preserve — both ship with the dataset, so the two tools start from the
identical annotated state.

---

## Step 1 · Load and prep to PCA — one shared variable-feature basis

Standard prep is the uncorrected starting point every method shares. One wrinkle
makes the cross-tool comparison fair, exactly as in the Mixscape tutorial: **both
tools use the same variable features.** The Python run writes the 2,000 HVGs it
selected to `figures_integration/hvg_features.txt`, and the R script reads them
back — so the only divergences left are the genuinely method-level ones (PCA
numerics, the integration algorithms, and R's approximate annoy neighbour
search).

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr><td>

```r
# same exported counts Python reads
counts <- Read10X("~/.truecell_data/ifnb")
obj <- CreateSeuratObject(counts, min.cells = 3,
                          meta.data = meta)

hvg <- readLines("figures_integration/hvg_features.txt")
obj <- NormalizeData(obj, verbose = FALSE)
VariableFeatures(obj) <- hvg          # Python's HVGs
obj <- ScaleData(obj, features = hvg, verbose = FALSE)
obj <- RunPCA(obj, features = hvg, npcs = 30,
              verbose = FALSE)
```

</td><td>

```python
from truecell.datasets import ifnb
from truecell.truecell import create_truecell_object
from truecell.preprocessing import (
    normalize_data, find_variable_features, scale_data)
from truecell.reduction import run_pca

counts, genes, cells, meta = ifnb()
obj = create_truecell_object(counts=counts, assay="RNA",
        min_cells=3, feature_names=genes,
        cell_names=cells, meta_data=meta)

normalize_data(obj, assay="RNA")
find_variable_features(obj, assay="RNA", nfeatures=2000)
scale_data(obj, assay="RNA")
run_pca(obj, assay="RNA", n_pcs=30)   # writes hvg file
```

</td></tr>
</table>

---

## Step 2 · Integrate — three ways

Harmony corrects the existing PCA in place; CCA and RPCA split the object by
condition, anchor the two batches, and rebuild a corrected reduction. Each result
is stored under its own name and clustered identically (Louvain, resolution 0.5,
neighbours on 30 dims) so the comparison is like-for-like.

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr><td>

```r
obj[["RNA"]] <- split(obj[["RNA"]], f = obj$stim)

obj <- IntegrateLayers(obj, method = HarmonyIntegration,
        orig.reduction = "pca", new.reduction = "harmony")
obj <- IntegrateLayers(obj, method = CCAIntegration,
        orig.reduction = "pca", new.reduction = "cca")
obj <- IntegrateLayers(obj, method = RPCAIntegration,
        orig.reduction = "pca", new.reduction = "rpca")
```

</td><td>

```python
from truecell.integration import run_harmony, integrate_layers

run_harmony(obj, group_by="stim", reduction="pca",
            reduction_name="harmony")
integrate_layers(obj, method="cca", group_by="stim",
                 new_reduction="cca")
integrate_layers(obj, method="rpca", group_by="stim",
                 new_reduction="rpca")
```

</td></tr>
</table>

---

## Step 3 · Score the integration

Two rotation-invariant summaries tell the story. **Batch separation** (silhouette
by `stim`, *lower is better* — a good integration mixes the conditions) and
**cell-type preservation** (silhouette by cell type, and the adjusted Rand index
of the clusters against the known annotations, *higher is better*). The Truecell
scoreboard:

| method | sil_batch ↓ | sil_celltype ↑ | n_clusters | ARI→celltype ↑ | batch-mix ↑ |
|--------|---:|---:|---:|---:|---:|
| uncorrected (PCA) | 0.1071 | 0.1407 | 17 | 0.5213 | 0.1546 |
| **Harmony** | **0.0078** | 0.1935 | 13 | **0.9361** | **0.9908** |
| **CCA** | **0.0038** | 0.2315 | 14 | **0.9220** | **0.9916** |
| **RPCA** | **0.0052** | 0.2182 | 15 | 0.7369 | 0.9152 |

Uncorrected, the cells separate by condition (batch-mix 0.15 — clusters are
mostly single-condition). All three methods remove that separation from the
embedding (sil_batch 0.004–0.008). Harmony and CCA go on to mix the clusters
fully and raise cell-type recovery to 0.92–0.94. RPCA's clusters mix less and
recover cell types less, and so do Seurat's own on its RPCA embedding; the
concordance section below shows why.

<table>
<tr><th>R — uncorrected, by condition</th><th>Truecell — uncorrected, by condition</th></tr>
<tr>
<td><img src="figures_integration/r_01_uncorrected_stim.png" width="420"/></td>
<td><img src="figures_integration/py_01_uncorrected_stim.png" width="420"/></td>
</tr>
</table>

The two conditions form two clouds — the interferon shift dominates the embedding.
After Harmony they interleave, while the cell types stay apart:

<table>
<tr><th>R — Harmony, by condition</th><th>Truecell — Harmony, by condition</th></tr>
<tr>
<td><img src="figures_integration/r_02_harmony_stim.png" width="420"/></td>
<td><img src="figures_integration/py_02_harmony_stim.png" width="420"/></td>
</tr>
</table>

<table>
<tr><th>R — Harmony, by cell type</th><th>Truecell — Harmony, by cell type</th></tr>
<tr>
<td><img src="figures_integration/r_03_harmony_celltype.png" width="420"/></td>
<td><img src="figures_integration/py_03_harmony_celltype.png" width="420"/></td>
</tr>
</table>

---

## The headline · R-vs-Python concordance, and four RPCA bugs (all fixed)

Because integration embeddings are not coordinate-comparable across tools, the
concordance is **partition-based**: the adjusted Rand index between the two tools'
clusterings (`ARI(py,R)`, 1 = identical), each tool's own cell-type recovery
(`ARI→type` — the biological check, the two columns should track), and each tool's
batch mixing (`mix`, 1 = fully mixed). All are computed from the cluster labels
`report_concordance()` reads out of the verify script's `r_calls.csv`.

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell with #230, 22 Dec 2026).**

Cells with two numbers are truecell / Seurat. The seeds are `find_clusters`': the same
graph can be cut in more than one near-equal way, and the seed picks (see below), so the
table gives the default seed, 0, and the best of five. The two rows under them are of the
best one.

| method · metric | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| PCA (baseline): ARI(py,R), seed 0 | 0.9775 | 0.9794 |
| PCA: ARI(py,R), best of seeds 0-4 | 0.9775 (seed 0) | 0.9794 (seed 0) |
| PCA: ARI→type, py / R | 0.5213 / 0.5191 | 0.5213 / 0.5180 |
| PCA: mix, py / R | 0.1546 / 0.1622 | 0.1546 / 0.1594 |
| **Harmony**: ARI(py,R), seed 0 | 0.9755 | 0.9744 |
| **Harmony**: ARI(py,R), best of seeds 0-4 | 0.9755 (seed 0) | 0.9757 (seed 2) |
| **Harmony**: ARI→type, py / R | 0.9361 / 0.9325 | 0.9351 / 0.9309 |
| **Harmony**: mix, py / R | **0.9908 / 0.9904** | **0.9908 / 0.9910** |
| **CCA**: ARI(py,R), seed 0 | 0.9145 | 0.9088 |
| **CCA**: ARI(py,R), best of seeds 0-4 | 0.9168 (seed 3) | 0.9114 (seed 3) |
| **CCA**: ARI→type, py / R | 0.9201 / 0.8662 | 0.9201 / 0.8630 |
| **CCA**: mix, py / R | **0.9917 / 0.9907** | **0.9917 / 0.9912** |
| **RPCA**: ARI(py,R), seed 0 | 0.9419 | 0.9484 |
| **RPCA**: ARI(py,R), best of seeds 0-4 | 0.9524 (seed 2) | 0.9606 (seed 1) |
| **RPCA**: ARI→type, py / R | 0.7306 / 0.7288 | 0.7312 / 0.7302 |
| **RPCA**: mix, py / R | 0.9143 / 0.9173 | 0.9146 / 0.9162 |

**Harmony and RPCA match Seurat closely on every axis**, partition agreement
included, and all three match it on batch mixing (within 0.003). CCA's partition
agreement is lower, at ARI 0.9145 (5.5.1) and 0.9088 (6.0.1). Both tools' CCA
clusters moved with one variable gene. #165's vst loess swapped the 2,000th
variable gene on ifnb, CD3G out and CCNB1IP1 in, and Seurat 5.5.1 and 6.0.1
pick exactly that set themselves (CCNB1IP1 scores 1.119459 against CD3G's
1.119193), so truecell moved toward Seurat. The R script reads truecell's
variable-gene list, so it moved too: given the list from before #165 it
reproduces its earlier clusters byte for byte on both versions, and given
today's its CCA cell-type ARI falls from 0.927 / 0.926 to 0.866 / 0.863.
truecell's went from 0.928 to 0.922. CCA clustering on ifnb at resolution 0.5
is sensitive to that one boundary gene in both tools. #230 then gave a cell's
anchors Seurat's order when the smaller batch comes first, as CTRL does here:
920 cells of the RPCA embedding and 2,737 of the CCA one moved, by up to 0.12,
and the CCA and RPCA rows with them (RPCA's cell-type ARI at seed 0 from 0.728 to 0.737).
The uncorrected baseline, which neither tool is meant to get right, agrees at
ARI 0.9775 / 0.9794.

**With exact neighbours in Seurat too, truecell's CCA and RPCA clusters are Seurat
6.0.1's, cell for cell.** The table above uses Seurat's default search, `annoy`, which is
approximate; truecell's is exact. Running the verify script with `IFNB_EXACT_NN=1` makes
Seurat's exact:

| exact search on both sides | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| **CCA**: ARI(py,R), seed 0 · best of seeds 0-4 | 0.9884 · 0.9919 | **1.0000** · **1.0000** |
| **CCA**: ARI→type, py / R | 0.9204 / 0.9184 | 0.9220 / 0.9220 |
| **CCA**: mix, py / R | 0.9915 / 0.9915 | 0.9916 / 0.9916 |
| **RPCA**: ARI(py,R), seed 0 · best of seeds 0-4 | 0.7885 · 0.8047 | **1.0000** · **1.0000** |
| **RPCA**: ARI→type, py / R | 0.7306 / 0.9232 | 0.7369 / 0.7369 |
| **RPCA**: mix, py / R | 0.9143 / 0.9913 | 0.9152 / 0.9152 |

So the CCA gap above, 0.911 to 0.917, is Seurat's approximate search: on 6.0.1 its own
clusters agree with its exact ones at 0.909. RPCA on 5.5.1 is another matter. Its corrected
embedding differs from 6.0.1's, and at this resolution that is enough to pick the other of
the two near-equal clusterings described next: Seurat 5.5.1 with exact search agrees with
Seurat 5.5.1 with its default search at only 0.788. Ten random seeds of Seurat 6.0.1's
`FindClusters` on one graph agree with each other at 0.79 to 0.996.

**Why the best of five seeds.** Clustering has two near-equal answers on RPCA's embedding,
one that splits CD14 Mono on batch and one that does not. Seurat's saved run and truecell's
seed 0 picked the same one. Over seeds 0-29 of `find_clusters`, truecell picks the other in
seven, and its ARI with Seurat is then 0.79. A range that lets both through would also let
RPCA's clusters pass for Harmony's (0.77), so `--report` judges the best of seeds 0-4. Over
the 30 seeds taken five at a time that is 0.977-0.981 for PCA, 0.974-0.977 for Harmony,
0.909-0.917 for CCA and 0.942-0.964 for RPCA, and the lowest it accepts is 0.96, 0.95, 0.90
and 0.93 (`BANDS` in `ifnb_integration_tutorial.py`). Harmony has the same two answers, but
there its own seed picks: at 1, 3, 5 and 9 of its seeds 0-10 the embedding gives the other
one at every clustering seed (0.76-0.78). `run_harmony`'s default, 0, is not one of them.

**What these ranges let through.** Clusters do not show every wrong setting. RPCA with
`k_score=10` or `sd_weight=5` scores 0.944-0.948 at the best seed and passes;
[the anchor tutorial](anchors_vignette.md), which compares the anchors themselves, catches
both. Harmony with `sigma=0.3` in place of 0.1 passes too, at 0.974, and nothing else in the
series compares Harmony with Seurat's.

**RPCA took four bugs to get here, in two rounds.** The first two were caught
by an earlier pass of this tutorial and are described in
[the anchor-internals vignette](anchors_vignette.md): a crash on unequal batch
sizes (#41), and an under-integration where truecell scaled batches globally
instead of per-object and searched the raw reciprocal projection instead of
Seurat's SD-standardized, L2-normalized one (#42). Those took RPCA's batch
mixing from 0.222 to **0.867** and cell-type recovery from 0.444 (below the
uncorrected baseline) to **0.677** — real fixes, but still short of Seurat's
0.914 / 0.735. At the time that residual read as "the expected implementation
gap" — exact vs. approximate neighbours, scikit-learn vs. irlba PCA.

**It wasn't a gap. It was two more bugs**, found by
[T-int](anchors_vignette.md) treating "the expected implementation gap" as a
claim to verify rather than a place to stop:

1. **`integrate_layers` was running the wrong algorithm.** Seurat v5's
   `IntegrateLayers(method = CCAIntegration/RPCAIntegration)` does not call
   `IntegrateData` — it calls **`IntegrateEmbeddings`**, which corrects the
   *PCA embedding itself* by transposing it into a fake assay and running the
   same anchor machinery over it. truecell was running the v4 workflow instead
   (correct expression, re-scale, re-run PCA) — a different object with the
   same shape, which is why the two agreed on only 1 of 30 output dimensions
   above \|r\| = 0.99 on a matched-size probe.
2. **`run_pca` used sklearn's randomized SVD.** It switches solvers once
   `max(shape) > 500`, accurate in the leading components and drifting in the
   trailing ones — only 15 of 30 PCs matched Seurat's irlba above \|r\| = 0.99,
   with one PC down at 0.006. Harmless when only the leading PCs matter
   downstream, but `IntegrateEmbeddings` corrects the embedding directly, so
   the drift landed straight in the output. Swapping in ARPACK (deterministic,
   6× faster on this data, and exact enough to match irlba on all 30 PCs)
   fixed it without slowing the normal path.

Fixing both took embedding agreement from 1/30 to **30/30 PCs above \|r\| = 0.99**
on the full 13,999-cell, unequal-batch dataset (STIM 7,451 is the reference,
Seurat's own `PairwiseIntegrateReference` rule), reference-half cells copied
through at **exactly** zero difference.

**That left a clustering gap, now closed.** With the embeddings in agreement,
`ARI(py,R)` for RPCA still stood at 0.774: truecell's clusters scored cell-type
recovery 0.922 and batch mixing 0.991, Seurat's 0.736 and 0.917. Clustering
**Seurat's own** RPCA embedding with truecell gave truecell's numbers, not
Seurat's, so the gap sat in `find_clusters` itself. Since `find_clusters` became
Seurat's own modularity optimiser, RPCA agrees at **ARI 0.942** (Seurat 5.5.1)
and **0.948** (6.0.1), and both tools'
clusters score about 0.73–0.74 for cell types and about 0.92 for batch mixing
(truecell 0.915, Seurat 0.916–0.917).

---

## The clustering divergence, and why it was closed

The investigation ran Seurat's own RPCA embedding through both tools in three
stages — neighbours, graph, community detection — with `nn.method = "rann"` on
the R side so the neighbour search is exact on both.

**Stages one and two agree.** The k-nearest-neighbour indices are *identical*,
cell for cell. Fed the same neighbour table, the two SNN graphs agree
off-diagonal to 2.8e-08 — pure float32 rounding, since fixed. Whatever was
happening, it was not the graph.

**Stage three is where they parted**, in how hard each searched. Seurat's
`FindClusters` runs its own modularity optimiser with `n.start = 10` restarts and
keeps the best; truecell ran a single pass of igraph's multilevel Louvain. On
Seurat's graph, Seurat's partition scores **0.899903** and the single pass's
**0.898336** under igraph's own modularity at γ = 0.5, and none of 20 seeds of
the single pass reaches Seurat's.

**The deeper optimum does not look like the better answer.** Seurat's 16
clusters here (exact `rann` neighbours; the tutorial script's own R RPCA run
now gives 15) split **CD14 Mono** in two, along the batch axis:

| Seurat cluster | cells | CD14 Mono | CTRL | STIM |
|---|---|---|---|---|
| 1 | 2,607 | 99.2% | **73.8%** | 26.2% |
| 2 | 1,740 | 99.4% | 16.7% | **83.3%** |
| *dataset* | 13,999 | | 46.8% | 53.2% |

The extra 0.17% of modularity is bought by re-discovering the batch effect that
integration just removed. Against the dataset's `seurat_annotations`, the single
pass's 15 clusters score **ARI 0.9195** to Seurat's **0.7368**, and batch mixing
**0.990** to **0.916**, and 85% of 20 seeds of the single pass beat Seurat's
cell-type ARI.

In July that was the reason to leave truecell's search alone. The Frontiers
revision reversed the decision: a port is judged by whether it returns what
Seurat returns, and a user comparing the two tools should see the same clusters,
batch split included. `find_clusters` now runs a translation of Seurat's
optimiser, and on Seurat's own RPCA graph it returns Seurat's partition exactly,
all 13,999 cells. The single igraph pass remains available as
`optimizer="igraph"`.

Neither search is stable across seeds on this graph. Over 10 seeds, Seurat's
optimiser scores cell-type ARI 0.735–0.930; over 20, the single pass scores
0.72–0.93. If the answer matters more than the reproduction, cluster at a few
seeds and compare.

### Four graph defects found on the way

Establishing that the graphs agree meant comparing them to Seurat's element by
element, which turned up four things that were simply wrong. None changed
`find_clusters` output — it reads one triangle of the graph,
which silently discarded the very entries that were missing — but the graphs
are stored objects users read directly.

| | was | Seurat | now |
|---|---|---|---|
| `nn` graph | symmetrised | directed, `nnz` = n·k exactly | directed |
| `snn` diagonal | dropped | `SNN[i,i] = 1`, all 13,999 | kept |
| `snn` precision | float32 (~3e-08 off) | double | float64 (4.4e-16) |
| singletons | left alone | `GroupSingletons` absorbs them | ported |

Symmetrising the KNN graph was the costliest: Seurat's `nn` is the raw ranked
table, so every row sums to `k` while column sums vary from 21 to 68 — that
spread *is* the in-degree, the signal that says which cells are hubs, and
`mat + mat.T` erased it. Neither of Seurat's graph consumers symmetrises:
`RunUMAP.Graph` passes the graph as given, both as the data and as the graph it
lays out, and `RunSPCA` uses it as given in `X G Xᵀ`. truecell's `run_spca` now
does the same ([#311](https://github.com/GenomicAI/truecell/issues/311)).
`run_umap` passes the graph as given as the data
([#307](https://github.com/GenomicAI/truecell/issues/307)) but still lays out its
symmetrised form ([#274](https://github.com/GenomicAI/truecell/issues/274)).

Restoring the SNN diagonal also required following Seurat to the consumer:
`RunUMAP.Graph` opens with `diag(x = object) <- 0`, so `run_umap` now strips it
rather than feeding the layout n zero-length self-edges.

`find_clusters` gains `group_singletons` (default `True`), porting Seurat's
rule: a size-1 cluster joins whichever non-singleton cluster it is most
connected to, scored by **mean** SNN weight — a sum would just hand it to the
biggest cluster — with the candidate list fixed before the loop so one
singleton cannot absorb another. ifnb has no singletons at this resolution, so
none of this moved its numbers; it fires on smaller or sparser graphs.

---

## Running it yourself

```bash
Rscript tutorials/export_seuratdata.R ifnb        # one-time counts export (~394 MB SeuratData pkg)
python  tutorials/ifnb_integration_tutorial.py    # writes HVGs, prints the scoreboard
Rscript tutorials/ifnb_integration_verify.R       # Seurat reference → r_calls.csv + r_*.png
python  tutorials/ifnb_integration_tutorial.py --report  # re-run: now prints the R-vs-Python concordance
python  tutorials/generate_integration_plots.py   # Truecell figures → figures_integration/py_*.png
```

The R reference needs the `harmony` package and enough headroom for Seurat v5's
parallel integration (`options(future.globals.maxSize = 3 * 1024^3)`, set in the
script).

**Figures** (`tutorials/figures_integration/`, `r_*` = R Seurat, `py_*` = Truecell):

| Figure | Description |
|---|---|
| `py_01_uncorrected_stim.png` | UMAP of raw PCA, coloured by condition — the batch effect |
| `py_02_harmony_stim.png` | UMAP after Harmony, by condition — now mixed |
| `py_03_harmony_celltype.png` | Same map by cell type — the biology survived |
| `py_04_scoreboard.png` | Batch mixing vs cell-type recovery, per method |

---

## R Seurat → Truecell API

| Task | R (Seurat) | Python (Truecell) |
|------|-----------|-----------------|
| Harmony | `RunHarmony(obj, "stim")` / `IntegrateLayers(method=HarmonyIntegration)` | `run_harmony(obj, group_by="stim")` / `integrate_layers(method="harmony")` |
| CCA anchors | `FindIntegrationAnchors(list, reduction="cca")` + `IntegrateData` / `IntegrateLayers(method=CCAIntegration)` | `find_integration_anchors(objs, reduction="cca")` + `integrate_data` / `integrate_layers(method="cca")` |
| RPCA | `IntegrateLayers(method=RPCAIntegration)` | `integrate_layers(method="rpca")` |
| Neighbours on a reduction | `FindNeighbors(obj, reduction="harmony", dims=1:30)` | `find_neighbors(obj, reduction="harmony", dims=range(30))` |
| Cluster | `FindClusters(obj, resolution=0.5)` | `find_clusters(obj, resolution=0.5)` |
| UMAP on a reduction | `RunUMAP(obj, reduction="harmony", dims=1:30)` | `run_umap(obj, reduction="harmony", dims=range(30))` |

---

## References

Kang HM, Subramaniam M, Targ S, et al. (2018) **Multiplexed droplet single-cell
RNA-sequencing using natural genetic variation.** *Nature Biotechnology* 36,
89-94. <https://doi.org/10.1038/nbt.4042>

Korsunsky I, Millard N, Fan J, et al. (2019) **Fast, sensitive and accurate
integration of single-cell data with Harmony.** *Nature Methods* 16, 1289-1296.
<https://doi.org/10.1038/s41592-019-0619-0>
