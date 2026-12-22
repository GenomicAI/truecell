# Mixscape — Separating true knockouts from escapers (R Seurat vs Truecell)

A side-by-side port of Seurat's [Mixscape vignette](https://satijalab.org/seurat/articles/mixscape_vignette).
In a **pooled CRISPR screen** (Perturb-seq / ECCITE-seq) every cell receives one
guide RNA against one gene, and the whole pool is sequenced together. The catch:
**carrying a guide is not the same as being perturbed.** A cell can pick up a
`STAT1` guide and still escape the knockout — the edit fails, one allele survives
— so the cells labelled `STAT1` are a *mixture* of true knockouts (**KO**) and
non-perturbed escapers (**NP**) that look just like controls. Averaging over that
mixture dilutes, and can entirely mask, the phenotype.

**Mixscape** (Papalexi, Mimitou et al. 2021) separates the two. Truecell ships all
three of its steps, and this walkthrough runs them against their R references on
the same GEO bytes:

- **`calc_perturb_sig`** ↔ `CalcPerturbSig` — subtract each cell from the mean of
  its nearest non-targeting (NT) neighbours, leaving the **local perturbation
  signature** with technical variation cancelled out.
- **`run_mixscape`** ↔ `RunMixscape` — per target gene, an iterative
  two-component normal mixture over the perturbation score splits KO from NP, so
  each guide gets a knockout *rate* instead of an assumption.
- **`mixscape_lda`** ↔ `MixscapeLDA` — one supervised map on which each guide
  population forms its own cloud.

> **Why this tutorial exists.** Every Mixscape feature landed after PR #10 and had
> only ever been checked against synthetic fixtures with a *known* KO/NP truth.
> This is the first time the three functions meet real screen data with a Seurat
> reference. Mixscape is a multi-stage pipeline (kNN, per-gene DE, an EM-refined
> mixture with random starting weights), so the first target was *do the two tools
> recover the same biology*. Each stage now follows Seurat's own code, R's random
> draws included, and the calls match R's cell for cell.

---

## The data — THP-1 ECCITE-seq, from raw GEO

`truecell.datasets.thp1_eccite` reads the **original GEO matrices** (GSE153056,
Papalexi et al. 2021) — the cDNA + protein counts and the published per-cell
metadata — *not* SeuratData's pre-built `thp1.eccite` object, whose internal
processing has no clean cross-language form. Both languages read identical counts.
The metadata already carries each cell's guide assignment, so both tools start
from the same annotated state.

```
18,649 genes × 20,729 cells   ·   25 target guides + NT   ·   3 replicates
```

The `gene` column is the label Mixscape works from: `NT` for the 2,386 controls,
or the targeted gene for the rest. Twenty-five genes were targeted — immune
checkpoints and the interferon-γ response pathway that regulates them.

---

## Step 1 · Load, build the object, prep to PCA

Standard RNA prep (the reduction the signature needs), with one wrinkle that makes
the cross-tool comparison fair: **both tools use the same variable-feature set.**
The Python run writes the 2,000 HVGs it selected to `figures_mixscape/hvg_features.txt`,
and the R script reads them back — so the perturbation-signature basis is
byte-identical and the only divergences left are genuinely method-level (PCA
numerics, kNN ties, the DE test, the EM mixture).

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr><td>

```r
# same GEO cDNA bytes Python reads (dense, fread'd
# then sparsified); metadata carries the guide labels
obj <- CreateSeuratObject(counts = counts, min.cells = 3,
                          meta.data = meta)

hvg <- readLines("figures_mixscape/hvg_features.txt")
obj <- NormalizeData(obj, verbose = FALSE)
VariableFeatures(obj) <- hvg          # Python's HVGs
obj <- ScaleData(obj, features = hvg, verbose = FALSE)
obj <- RunPCA(obj, features = hvg, npcs = 50,
              verbose = FALSE)
```

</td><td>

```python
from truecell.datasets import thp1_eccite
from truecell.truecell import create_truecell_object
from truecell.preprocessing import (
    normalize_data, find_variable_features, scale_data)
from truecell.reduction import run_pca

rna, genes, adt, adt_names, meta, cells = thp1_eccite()
obj = create_truecell_object(counts=rna, assay="RNA",
        min_cells=3, feature_names=genes,
        cell_names=cells, meta_data=meta)

normalize_data(obj, assay="RNA")
find_variable_features(obj, assay="RNA", nfeatures=2000)
scale_data(obj, assay="RNA")
run_pca(obj, assay="RNA", n_pcs=50)   # writes hvg file
```

</td></tr>
</table>

---

## Step 2 · CalcPerturbSig — the local perturbation signature

Guide assignment is confounded by everything else that varies between cells: cell
cycle, sequencing depth, replicate, ambient RNA. To strip that away, each cell is
subtracted from the mean expression of its 20 nearest **NT** cells — found in
PCA space (first 40 PCs), *within its own replicate* so batch is never mistaken
for signal. As in Seurat's `PerturbDiff`, the mean is taken in count space,
`log1p(mean(expm1(x)))`. What remains is the deviation from the controls the cell
most resembles, stored as a new `PRTB` assay over the 2,000 variable genes. Both
tools keep each cell's neighbours, because the next two steps add genes to it.

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr><td>

```r
obj <- CalcPerturbSig(obj, assay = "RNA",
        features = hvg, slot = "data",
        gd.class = "gene", nt.cell.class = "NT",
        reduction = "pca", ndims = 40,
        num.neighbors = 20, split.by = "replicate",
        new.assay.name = "PRTB")
```

</td><td>

```python
from truecell.mixscape import calc_perturb_sig

calc_perturb_sig(obj, assay="RNA", features=hvg,
        labels="gene", nt_class="NT",
        reduction="pca", ndims=40,
        num_neighbors=20, split_by="replicate",
        new_assay="PRTB")
```

</td></tr>
</table>

---

## Step 3 · RunMixscape — knockout vs escaper, per guide

Working on the signature, each target gene is handled independently: its cells are
tested for differential expression against NT (a gene with too few DE genes has no
detectable phenotype, and all its cells are called NP); then an **iterative
two-component normal mixture** over the cells' projection onto the perturbation
vector splits the high (KO) mode from the low (NP) one. As in `RunMixscape`, the NP
component is pinned at the NT cells' mean and SD (`mixtools::normalmixEM` with
`mean.constr` / `sd.constr`), and each round starts from the same random weights R
draws after `set.seed(1)`, so the fit is R's.

Most DE genes are not among the 2,000 the signature was built on. Seurat's
`GetMissingPerturb` computes their signature on the stored neighbours, and so
does truecell, so `PRTB` grows from 2,000 genes to 4,191 (truecell's count on 21
Dec; the R script does not print R's, so that run did not re-check the rows). When
truecell ported it (2f688d6, 19 Dec, before #165 moved the variable features) the
4,193 rows were R's, in R's order and with the same values.

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr><td>

```r
obj <- RunMixscape(obj, assay = "PRTB",
        slot = "scale.data", labels = "gene",
        nt.class.name = "NT", de.assay = "RNA",
        min.de.genes = 5, iter.num = 10,
        prtb.type = "KO")
table(obj$mixscape_class.global)
#     KO    NP    NT
#   5106 13237  2386
```

</td><td>

```python
from truecell.mixscape import run_mixscape

run_mixscape(obj, assay="PRTB", labels="gene",
        nt_class="NT", de_assay="RNA",
        min_de_genes=5, iter_num=10,
        prtb_type="KO")
obj.meta_data["mixscape_class.global"].value_counts()
#  NP    13237
#  NT     2386
#  KO     5106
```

</td></tr>
</table>

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at cb68821, 21 Dec 2026).**

| Global class | Truecell | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|---:|
| KO | 5,106 | 5,106 | 5,106 |
| NP | 13,237 | 13,237 | 13,237 |
| NT | 2,386 | 2,386 | 2,386 |

These counts moved from 5,109 / 13,234 with #165's vst loess, which swapped two
of the shared HVGs; both tools moved together. (Re-running the tutorial's Python
at 2fd33ef without and with #165 merged in gives 5,109 and 5,106; the R script is
unchanged and reads the HVG file, which changes only at #165.)

The **per-guide knockout rate** is the headline: how often the edit actually took.
Both tools sort the *same eleven* guides into "has a detectable phenotype" and the
*same fourteen* to a flat zero — the checkpoint genes whose effect is at the
protein, not RNA, level (`CD86`, `PDCD1LG2`, `CMTM6` …), which is exactly why the
original screen also measured protein.

| gene | KO rate, Truecell | KO rate, Seurat 5.5.1 | KO rate, Seurat 6.0.1 |
|------|---:|---:|---:|
| SMAD4 | 0.82 | 0.82 | 0.82 |
| STAT2 | 0.80 | 0.80 | 0.80 |
| JAK2 | 0.78 | 0.78 | 0.78 |
| STAT1 | 0.75 | 0.75 | 0.75 |
| IFNGR2 | 0.75 | 0.75 | 0.75 |
| IFNGR1 | 0.73 | 0.73 | 0.73 |
| IRF1 | 0.67 | 0.67 | 0.67 |
| BRD4 | 0.45 | 0.45 | 0.45 |
| SPI1 | 0.44 | 0.44 | 0.44 |
| CUL3 | 0.38 | 0.38 | 0.38 |
| MYC | 0.24 | 0.24 | 0.24 |
| *(14 more)* | 0.00 | 0.00 | 0.00 |

The **perturbation-score density** for `IFNGR2` is the diagnostic for *why*
Mixscape split a guide the way it did: NT controls and the NP escapers share the
low mode, while genuine knockouts pull away into a high mode. The mixture model
finds exactly that structure.

<table>
<tr><th>R — <code>PlotPerturbScore</code></th><th>Truecell — <code>plot_perturb_score</code></th></tr>
<tr>
<td><img src="figures_mixscape/r_01_perturb_score.png" width="420"/></td>
<td><img src="figures_mixscape/py_01_perturb_score.png" width="420"/></td>
</tr>
</table>

The genes underneath the score — DE between `NT` and `IFNGR2 KO`, each class one
block of cells ordered by their knockout probability — show the expression block turning on in step
with the posterior, the escapers at the low-probability end still looking like
control.

<table>
<tr><th>R — <code>MixscapeHeatmap</code></th><th>Truecell — <code>mixscape_heatmap</code></th></tr>
<tr>
<td><img src="figures_mixscape/r_03_heatmap.png" width="420"/></td>
<td><img src="figures_mixscape/py_03_heatmap.png" width="420"/></td>
</tr>
</table>

---

## Step 4 · MixscapeLDA — separating the guide populations

Where `run_mixscape` asks *which cells are perturbed*, the LDA asks *how do the
whole guide populations differ from each other and from control*, and answers with
one supervised map. It reads only the perturbation signature and the raw guide
labels — the KO/NP calls are not used.

<table>
<tr><th>R — <code>MixscapeLDA</code> → <code>DimPlot</code></th><th>Truecell — <code>mixscape_lda</code> → <code>dim_plot</code></th></tr>
<tr>
<td><img src="figures_mixscape/r_02_lda.png" width="420"/></td>
<td><img src="figures_mixscape/py_02_lda.png" width="420"/></td>
</tr>
</table>

Read this map **visually, not as a per-cell accuracy.** Escaper (NP) cells resemble
NT *by design* — that is the whole point of separating them — so they fall onto
the NT cloud, and any "how often does the LDA label a guide cell with its own
guide" score is meant to be low. What the map shows is the genuine knockouts of the
strong guides pulling away into their own territory.

---

## The headline · R-vs-Python concordance

Every cell, compared call-for-call against the Seurat reference on shared input and
a shared variable-feature basis (`report_concordance()` reads the `r_calls.csv` the
verify script writes):

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at cb68821, 21 Dec 2026).**

| Comparison | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| **Mixscape** global class (KO/NP/NT)       | **100.00 %** | **100.00 %** |
| **Mixscape** full class (`<gene> KO`/`NP`) | **100.00 %** | **100.00 %** |
| **MixscapeLDA** guide assignment           | 99.99 % (2 cells) | **100.00 %** |

The two LDA cells on 5.5.1 are cells where Seurat 5.5.1 and 6.0.1 themselves
assign different guides; truecell matches 6.0.1 on both.

Mixscape global — Truecell (rows) × R (cols), the same on both Seurat versions:

|          | R KO | R NP | R NT |
|---|---:|---:|---:|
| **KO** | 5,106 |     0 |     0 |
| **NP** |     0 | 13,237 |    0 |
| **NT** |     0 |     0 | 2,386 |

**Every step is Seurat's.** On the same counts, every one of the 20,729 cells gets
R's Mixscape call, and the LDA assigns every cell as `MixscapeLDA` does on Seurat
6.0.1. `PRTB` grows to 4,191 rows (truecell's count; the R script does not print
R's, so this run did not re-check the rows against R's). Not re-measured on 21 Dec,
because `r_calls.csv` holds the labels only: KO posteriors within 1e-13 of R's
(2fd33ef, 19 Dec, Seurat 6.0.1 as its test header records), and every guide's
DE-gene count equal to R's, and LDA posteriors within 1e-10 (2f688d6, 19 Dec; the commit
records no Seurat version, most likely 6.0.1, on which the R references were
re-baselined in 38f39e3, 18 Dec).

The mixture is `normalmixEM` as `RunMixscape` calls it: the NP component pinned at
the NT cells' mean and SD, the ECM updates, a posterior from the likelihood ratio
alone (the mixing weights left out), and R's rule that a guide left with fewer than
`min_cells` KO cells is called `NP`. `normalmixEM` starts from random weights, and
`RunMixscape` calls `WhichCells(seed = 1)`, which runs `set.seed(1)`, before every
fit. truecell draws the same numbers from a copy of R's Mersenne Twister, so every
fit starts where R's does.

> History. With a free two-component `GaussianMixture` in place of `normalmixEM`,
> the calls agreed for 98.53 % of cells (304 differ, 282 of them KO in R and NP in
> truecell; `MYC` 17 %, `BRD4` 12 %, `CUL3` 10 % of their cells). Before
> `GetMissingPerturb` was ported, truecell kept only the DE genes
> already in the 2,000-gene signature, about 30 % of Seurat's, and its signature
> had the opposite sign and a log-space neighbour mean. Agreement was 97.68 % (481
> cells) for the calls and 73.7 % for the LDA, which had nine guides where R has
> ten (MYC had 7 DE genes of R's 36). Before `run_mixscape` scaled each target
> gene's DE genes, as `RunMixscape`'s default `slot = "scale.data"` does, the
> calls agreed for 97.46 % (527 cells).

---

## Running it yourself

```bash
python tutorials/thp1_mixscape_tutorial.py    # downloads ~66 MB, writes HVGs, prints the report
Rscript tutorials/thp1_mixscape_verify.R      # Seurat reference → r_calls.csv + r_*.png
python tutorials/thp1_mixscape_tutorial.py --report  # re-run: now prints the R-vs-Python concordance
python tutorials/generate_mixscape_plots.py   # Truecell figures → figures_mixscape/py_*.png
```

The R reference needs the `mixtools` package (`RunMixscape`'s mixture backend):
`install.packages("mixtools")`.

**Figures** (`tutorials/figures_mixscape/`, `r_*` = R Seurat, `py_*` = Truecell):

| Figure | Description |
|---|---|
| `py_01_perturb_score.png` | IFNGR2 perturbation-score density — KO vs NP vs NT |
| `py_02_lda.png` | MixscapeLDA map, coloured by global class |
| `py_03_heatmap.png` | DE heatmap, NT vs IFNGR2 KO, cells by KO probability |
| `py_04_ko_rate.png` | Per-guide knockout rate — which edits actually took |

---

## R Seurat → Truecell API

| Task | R (Seurat) | Python (Truecell) |
|------|-----------|-----------------|
| Perturbation signature | `CalcPerturbSig(obj, gd.class="gene", nt.cell.class="NT", ndims=40, num.neighbors=20, split.by="replicate")` | `calc_perturb_sig(obj, labels="gene", nt_class="NT", ndims=40, num_neighbors=20, split_by="replicate")` |
| Classify KO / NP | `RunMixscape(obj, labels="gene", nt.class.name="NT", min.de.genes=5, prtb.type="KO")` | `run_mixscape(obj, labels="gene", nt_class="NT", min_de_genes=5, prtb_type="KO")` |
| LDA visualization | `MixscapeLDA(obj, labels="gene", nt.label="NT", npcs=10)` | `mixscape_lda(obj, labels="gene", nt_class="NT", npcs=10)` |
| Global / full class | `obj$mixscape_class.global` / `obj$mixscape_class` | `obj.meta_data["mixscape_class.global"]` / `["mixscape_class"]` |
| Perturbation-score plot | `PlotPerturbScore(obj, target.gene.ident="IFNGR2")` | `plot_perturb_score(obj, "IFNGR2")` |
| DE heatmap | `MixscapeHeatmap(obj, ident.1="NT", ident.2="IFNGR2 KO")` | `mixscape_heatmap(obj, ident_1="NT", ident_2="IFNGR2 KO")` |

---

## Reference

Papalexi E, Mimitou EP, Butler AW, et al. (2021) **Characterizing the molecular
regulation of inhibitory immune checkpoints with multimodal single-cell screens.**
*Nature Genetics* 53, 322-331. <https://doi.org/10.1038/s41588-021-00778-2>
