# Cell Hashing — Demultiplexing pooled samples (R Seurat vs Truecell)

A side-by-side port of Seurat's [hashing vignette](https://satijalab.org/seurat/articles/hashing_vignette).
**Cell Hashing** (Stoeckius et al. 2018) tags each *sample* with a distinct
antibody-conjugated oligo — a **hashtag** (HTO) — before pooling many samples on
one droplet lane. Every droplet then carries, on top of its mRNA, a barcode of
hashtag counts saying which sample it came from. **Demultiplexing** turns that
back into a per-cell call: a **singlet** from sample 3, a **doublet** of samples
1 and 2, or a **negative** empty-ish droplet.

Truecell ships both of Seurat's demultiplexers, and this walkthrough runs them
against their R references on byte-identical input:

- **`hto_demux`** ↔ `HTODemux` — a negative-binomial cutoff per hashtag, learned
  from the tag's background cluster.
- **`multiseq_demux`** ↔ `MULTIseqDemux` — a kernel-density cutoff per barcode
  instead (McGinnis et al.).

> **Why this tutorial exists.** Every hashing feature landed after PR #10 and had
> only ever been checked against synthetic fixtures. This is the first time
> `hto_demux` / `multiseq_demux` meet real data with a Seurat reference — a direct
> test of the CLR-margin fix (#32) and the `clara` k-medoids default (#34). The
> target is **R-vs-Python call concordance**, not a headline cell count.

---

## The data — a raw barnyard, not the vignette's filtered PBMC

The vignette downloads a pre-filtered `pbmc_umi_mtx.rds` from Dropbox — an R
binary with no clean cross-language form. So `truecell.datasets.pbmc_hashing` uses
the **original GEO matrices** (GSE108313) instead, which both languages read
identically. Two consequences worth stating up front:

1. **These are raw, unfiltered barcodes.** The list is dominated by empty-ish
   droplets, so the **Negative** rate is high (~42 %). That is expected and does
   not affect the R-vs-Python comparison — both tools see the same droplets. In your
   own analysis, filter the barcodes (say, at least 200 genes) before MULTIseqDemux:
   it then finds more of the doublets.
2. **The RNA is aligned to a combined human + mouse genome.** That is deliberate:
   a droplet with both human and mouse transcripts is a species-mixed multiplet
   *no hashtag was consulted for* — an independent doublet signal (used in Step 4).

```
34,456 genes × 39,842 cells   ·   8 hashtags: BatchA … BatchH
```

The raw matrix holds 40,899 genes; the 34,456 printed are those detected in at
least 3 cells (`min_cells=3`).

---

## Step 1 · Load, build the object, attach & CLR-normalise the HTO assay

Hashtag counts are compositional, so they are **centered-log-ratio (CLR)**
normalised — margin 1 (per hashtag across cells), which is Seurat's default and
what the hashing vignette uses. Both demultiplexers read that normalised layer.

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr><td>

```r
# HTODemux needs only the HTO assay; the RNA text is
# ~41k x 50k dense (~13 GB), so read just its header
# for the barcode set the Python loader intersects to.
hdr <- readLines(gzfile(RNA_TSV), n = 1)
rna_cells <- strsplit(hdr, "\t")[[1]][-1]

hto <- read.csv(gzfile(HTO_CSV), row.names = 1,
                check.names = FALSE)
hto <- hto[!rownames(hto) %in%
           c("bad_struct","no_match","total_reads"), ]
common <- intersect(rna_cells, colnames(hto))
hto <- as.matrix(hto[, common])
rownames(hto) <- sub("-.*$", "", rownames(hto))

obj <- CreateSeuratObject(counts = as.sparse(hto),
                          assay = "HTO")
obj <- NormalizeData(obj, assay = "HTO",
        normalization.method = "CLR", margin = 1)
```

</td><td>

```python
from truecell.datasets import pbmc_hashing
from truecell.truecell import create_truecell_object
from truecell.assay5 import create_assay5_object
from truecell.preprocessing import normalize_data

# downloads ~34 MB, drops the 3 QC rows, aligns
# the RNA and HTO matrices on shared barcodes
rna, genes, hto, hto_names, cells = pbmc_hashing()

obj = create_truecell_object(counts=rna, assay="RNA",
        min_cells=3, feature_names=genes, cell_names=cells)
obj.assays["HTO"] = create_assay5_object(
        counts=hto, feature_names=hto_names,
        cell_names=cells, key="hto_")
normalize_data(obj, assay="HTO",
        normalization_method="CLR", margin=1)
```

</td></tr>
</table>

The tutorial shortens each hashtag name (`BatchA-AGGACCATCCAA` → `BatchA`) on
both sides so names, `hash.ID` values and plot labels line up. The R reference
reads only the RNA *header* because the dense RNA text would need ~13 GB in
memory — and the RNA has no bearing on the hashtag calls anyway.

---

## Step 2 · HTODemux — negative-binomial threshold per hashtag

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr><td>

```r
obj <- HTODemux(obj, assay = "HTO",
                positive.quantile = 0.99)
table(obj$HTO_classification.global)
#  Doublet Negative  Singlet
#     3916    16575    19351
```

</td><td>

```python
from truecell.hto import hto_demux

hto_demux(obj, assay="HTO",
          positive_quantile=0.99, normalize=False)
obj.meta_data["HTO_classification.global"].value_counts()
#  Singlet     19346
#  Negative    16601
#  Doublet      3895
```

</td></tr>
</table>

| Global class (truecell · R) | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| Singlet  | 19,346 · 19,351 | 19,346 · 19,351 |
| Doublet  |  3,895 · 3,916 |  3,895 · 3,916 |
| Negative | 16,601 · 16,575 | 16,601 · 16,575 |

The eight samples come out balanced (Truecell `hash.ID`): BatchA 2,470 · BatchB
2,807 · BatchC 2,529 · BatchD 2,305 · BatchE 2,080 · BatchF 2,089 · BatchG
2,465 · BatchH 2,601.

The **ridge plot** is the canonical QC read: each hashtag lights up *only* in the
sample it was assigned to; the `Doublet` row shows elevated background, the
`Negative` row sits at zero.

<table>
<tr><th>R — <code>RidgePlot</code></th><th>Truecell — <code>ridge_plot</code></th></tr>
<tr>
<td><img src="figures_hashing/r_01_ridge.png" width="420"/></td>
<td><img src="figures_hashing/py_01_ridge.png" width="420"/></td>
</tr>
</table>

Two hashtags against each other separate the singlet arms (on the axes) from the
doublet cloud (interior); total hashtag counts run higher for doublets.

<table>
<tr><th>R — <code>FeatureScatter</code></th><th>Truecell — <code>feature_scatter</code></th></tr>
<tr>
<td><img src="figures_hashing/r_02_scatter.png" width="400"/></td>
<td><img src="figures_hashing/py_02_scatter.png" width="400"/></td>
</tr>
<tr><th>R — <code>VlnPlot(nCount_HTO)</code></th><th>Truecell — <code>vln_plot("nCount_HTO")</code></th></tr>
<tr>
<td><img src="figures_hashing/r_03_ncount_violin.png" width="400"/></td>
<td><img src="figures_hashing/py_03_ncount_violin.png" width="400"/></td>
</tr>
</table>

---

## Step 3 · MULTIseqDemux — kernel-density threshold per barcode

Same normalised input, a different rule for the cutoff: a Gaussian KDE over each
barcode's values, thresholded between its background mode (the tallest low peak)
and its positive mode (the rightmost peak).

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr><td>

```r
obj <- MULTIseqDemux(obj, assay = "HTO",
                     quantile = 0.7)
#  Singlet 16388 · Negative 21231 · Doublet 2223
```

</td><td>

```python
from truecell.multiseq import multiseq_demux

multiseq_demux(obj, assay="HTO",
               quantile=0.7, normalize=False)
#  Singlet 16388 · Negative 21231 · Doublet 2223
```

</td></tr>
</table>

| Global class (truecell · R) | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| Singlet  | 16,388 · 16,388 | 16,388 · 16,388 |
| Doublet  |  2,223 · 2,223 |  2,223 · 2,223 |
| Negative | 21,231 · 21,231 | 21,231 · 21,231 |

MULTIseq is the more conservative of the two methods here (more Negatives, fewer
Doublets). In truecell's calls every HTODemux Negative is a MULTIseq Negative too,
and the 14,983 cells both call a singlet get the same sample from both. MULTIseq
leaves the other 4,363 HTODemux singlets Negative.

---

## Step 4 · Cross-species ground truth

Because the RNA is a combined human+mouse alignment, a droplet's **species mix**
is a doublet signal the hashtags never saw. `pbmc_hashing` splits the genes by
symbol case (all-upper = human, title-case / `…Rik` / `mt-` = mouse) and labels
each cell human / mouse / `mixed`.

<img src="figures_hashing/py_04_species_scatter.png" width="440"/>

| HTODemux \ species | human | mixed | mouse |
|---|---:|---:|---:|
| Singlet  | 19,055 | 218 | 73 |
| Doublet  |  3,832 |  45 | 18 |
| Negative | 15,799 | 734 | 68 |

**Read this honestly:** of 997 species-`mixed` droplets, HTODemux calls only 45
`Doublet` — most (734) are `Negative`. At raw-barcode depth the mixed pool is
dominated by low-count ambient droplets, not genuine two-cell doublets, so this
is a **weak sanity check, not a clean doublet benchmark**. It confirms the
pipeline runs on real barnyard data; it does not adjudicate the demux calls.

---

## The headline · R-vs-Python call concordance

Every cell, compared call-for-call against the Seurat reference on identical
input (`report_concordance()` reads the `r_calls.csv` the verify script writes):

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at cb68821, 21 Dec 2026;
run again with the MULTIseqDemux fix of #204, 22 Dec 2026).**

| Comparison | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| **HTODemux** global class (Singlet/Doublet/Negative) | **99.81 %** | **99.81 %** |
| **HTODemux** sample assignment (`hash.ID`)           | **99.81 %** | **99.81 %** |
| **MULTIseqDemux** call (`MULTI_ID`)                  | **100 %** | **100 %** |

Seurat 5.5.1 and 6.0.1 write a byte-identical `r_calls.csv`, so these figures,
and the cross-tab below, hold for both.

HTODemux global — Truecell (rows) × R (cols):

| | Seurat 5.5.1: R Doublet · Negative · Singlet | Seurat 6.0.1: R Doublet · Negative · Singlet |
|---|---:|---:|
| **Doublet**  | 3,889 · 0 · 6 | 3,889 · 0 · 6 |
| **Negative** | 0 · 16,566 · 35 | 0 · 16,566 · 35 |
| **Singlet**  | 27 · 9 · 19,310 | 27 · 9 · 19,310 |

**HTODemux reproduces Seurat to 99.81 %** — just 77 of 39,842 cells differ, for
both the global class *and* the per-sample assignment. That residual is most
likely R's `clara` itself, which is deterministic (its own 16-bit generator,
seeded to 0) but not the same on every processor: built for arm64, as on this
Mac, `clara.c` fuses a multiply-add that flips near-tied swaps, and truecell
follows the x86_64 build; the Linux x86-64 run before 2.0.0 gave 100.00 % (see
`truecell._clara`). It is comfortably inside the ~1 % the docstring promises. **This is the confirmation the initiative was built to get: the CLR fix
(#32) and the `clara` default (#34) hold up against real Seurat.**

**MULTIseqDemux agrees on every cell.** Until #204 it agreed on 94.67 %, and this
page put the gap down to scipy's `gaussian_kde` against R's `density()`. That was
wrong: Seurat does not call `density()`. Its `ClassifyCells` differs from what
truecell did in three ways, and with all three followed none of the 39,842 calls
differs:

- the positive mode is the **rightmost** peak of the density, not one of the two
  tallest;
- the density is read between the barcode's 0.1 % and 99.9 % quantiles, not from its
  minimum to its maximum, where a few outlying cells would be the rightmost peak;
- the density is `KernSmooth::bkde`.

They work together. Of the 2,125 calls that differed, following only the last two
leaves 2,077 and following only the first two leaves 718. The first without the
second is worse than before.

`MULTI_classification`, which names a doublet's two barcodes, differs from Seurat's
for 48 of the 2,223 doublets, on purpose. Seurat lines these names up with the
cells by position, and one droplet, with counts for a single hashtag, has a
seven-way tie for second place. It contributes seven names instead of one, so
doublets after it are given another cell's second barcode. truecell names each
doublet by its own two highest.

---

## Running it yourself

```bash
python tutorials/pbmc_hashing_tutorial.py     # downloads ~34 MB, prints the report
Rscript tutorials/pbmc_hashing_verify.R       # Seurat reference → r_calls.csv + r_*.png
python tutorials/pbmc_hashing_tutorial.py --report  # re-run: now prints the R-vs-Python concordance
python tutorials/generate_hashing_plots.py    # Truecell figures → figures_hashing/py_*.png
```

**Figures** (`tutorials/figures_hashing/`, `r_*` = R Seurat, `py_*` = Truecell):

| Figure | Description |
|---|---|
| `py_01_ridge.png` | Hashtag CLR enrichment per assigned sample |
| `py_02_scatter.png` | Two hashtags, coloured by HTODemux global class |
| `py_03_ncount_violin.png` | Total hashtag counts per global class |
| `py_04_species_scatter.png` | Human vs mouse UMIs — the barnyard ground truth |

---

## R Seurat → Truecell API

| Task | R (Seurat) | Python (Truecell) |
|------|-----------|-----------------|
| CLR-normalise hashtags | `NormalizeData(obj, assay="HTO", method="CLR", margin=1)` | `normalize_data(obj, assay="HTO", normalization_method="CLR", margin=1)` |
| Demultiplex (HTODemux) | `HTODemux(obj, assay="HTO", positive.quantile=0.99)` | `hto_demux(obj, assay="HTO", positive_quantile=0.99)` — both default `kfunc="clara"` |
| Demultiplex (MULTI-seq) | `MULTIseqDemux(obj, assay="HTO", quantile=0.7)` | `multiseq_demux(obj, assay="HTO", quantile=0.7)` |
| Global class | `obj$HTO_classification.global` | `obj.meta_data["HTO_classification.global"]` |
| Sample assignment | `obj$hash.ID` | `obj.meta_data["hash.ID"]` |

---

## Reference

Stoeckius M, Zheng S, Houck-Loomis B, et al. (2018) **Cell Hashing with barcoded
antibodies enables multiplexing and doublet detection for single cell genomics.**
*Genome Biology* 19, 224. <https://doi.org/10.1186/s13059-018-1603-1>
