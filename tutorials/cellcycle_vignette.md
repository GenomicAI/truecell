# Cell-cycle & module scoring (R Seurat vs Truecell)

A side-by-side port of Seurat's [cell-cycle vignette](https://satijalab.org/seurat/articles/cell_cycle_vignette)
and `AddModuleScore`, run on the THP-1 ECCITE-seq dataset (**GSE153056**,
Papalexi et al. 2021). THP-1 is a proliferating monocytic-leukemia line, so —
unlike the resting PBMCs of the earlier tutorials — it carries substantial S and
G2/M populations, which is what makes cell-cycle scoring a *meaningful* test
rather than "everything is G1". (We reuse the [Mixscape tutorial](mixscape_vignette.md)'s
counts; the perturbation labels are irrelevant here — only the raw RNA matters.)

The task these two functions solve: **score a gene program per cell against a
matched control set**, so the score reflects the program and not a cell's overall
depth or its genes' baseline abundance.

- **`add_module_score`** ↔ `AddModuleScore` — the general primitive: a program's
  score is its genes' mean expression minus the mean of control genes drawn from
  the *same average-expression bins*, so highly- and lowly-expressed programs are
  put on the same footing.
- **`cell_cycle_scoring`** ↔ `CellCycleScoring` — module scoring applied to the
  Tirosh 2016 S and G2/M gene sets (Seurat's `cc.genes.updated.2019`), then a
  discrete `Phase` per cell: `G1` when both scores are below 0, else whichever of
  S / G2M is larger.

> **Why this tutorial exists.** `add_module_score` / `cell_cycle_scoring` landed
> with only synthetic fixtures. This is the first time they meet a real dataset
> with a Seurat reference. Both functions **sample control genes at random**
> (binned by expression). truecell draws them with R's generator, seeded as
> Seurat seeds it, so on the same counts and gene lists it takes the same genes:
> the scores agree to rounding and every cell gets the same `Phase`. Until #407
> it drew with NumPy's generator, and 96 % of cells got the same phase.

---

## The data — THP-1, a proliferating line

Both tools read the **same GEO counts** the Mixscape tutorial caches. THP-1
divides actively in culture, so a real minority of cells sit in S and G2/M:

```
~18.4k genes × 20,729 cells   ·   G1 71% / S 16% / G2M 13%
```

To rule out gene-list drift as a second source of divergence, the Python run
writes the exact S / G2M / interferon gene symbols it resolved against the assay
to `figures_cellcycle/*.txt`. The R script takes Seurat's own
`cc.genes.updated.2019`, keeps the genes the assay has, and stops unless they
are exactly the Python run's S and G2/M lists (41 of 43 and 52 of 54 genes:
THP-1's annotation has no UHRF1 or CASP8AP2, and has PIMREG and JPT1 only under
their old names, FAM64A and HN1); it reads the
interferon program back as written. The dataset also ships Papalexi's
own published `Phase` (from their Seurat run); we keep it for a bonus external
sanity check, but the controlled comparison is truecell vs a fresh R
`CellCycleScoring` on identical input.

---

## Step 1 · Load and normalize

Cell-cycle and module scoring run on the log-normalized `data` layer — no
variable features, scaling or PCA required.

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr><td>

```r
counts <- <the same GEO cDNA matrix Python reads>
obj <- CreateSeuratObject(counts, min.cells = 3, meta.data = meta)
obj <- NormalizeData(obj, verbose = FALSE)
```

</td><td>

```python
from truecell.datasets import thp1_eccite
from truecell.truecell import create_truecell_object
from truecell.preprocessing import normalize_data

rna, genes, *_ , cells = thp1_eccite()
obj = create_truecell_object(counts=rna, assay="RNA", min_cells=3,
        feature_names=genes, cell_names=cells)
normalize_data(obj, assay="RNA")
```

</td></tr>
</table>

---

## Step 2 · Score the cell cycle and a module

`CellCycleScoring` writes `S.Score` / `G2M.Score` / `Phase`; `AddModuleScore`
scores any program — here a compact interferon-response signature, apt for a
dataset whose screen targets interferon-γ regulators. Both tools score the
**same resolved gene lists**: Seurat's `cc.genes.updated.2019` on both sides,
checked to match, and the interferon program written by the Python run.

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr><td>

```r
s   <- intersect(cc.genes.updated.2019$s.genes, rownames(obj))
g2m <- intersect(cc.genes.updated.2019$g2m.genes, rownames(obj))
stopifnot(identical(s, readLines("figures_cellcycle/s_genes.txt")),
          identical(g2m, readLines("figures_cellcycle/g2m_genes.txt")))
ifn <- readLines("figures_cellcycle/ifn_genes.txt")

obj <- CellCycleScoring(obj, s.features = s, g2m.features = g2m)
obj <- AddModuleScore(obj, features = list(ifn),
                      name = "IFN.Response", seed = 1)
```

</td><td>

```python
from truecell.module_score import (
    add_module_score, cell_cycle_scoring, CC_GENES)

cell_cycle_scoring(obj, s_features=s, g2m_features=g2m)   # S.Score/G2M.Score/Phase
add_module_score(obj, features={"IFN.Response": ifn})
# cell_cycle_scoring defaults to CC_GENES (= cc.genes.updated.2019)
```

</td></tr>
</table>

---

## Step 3 · Read the scores

The classic read is `S.Score` against `G2M.Score`, coloured by the assigned
phase: G1 cells cluster near the origin (both scores below 0), S cells fan out along
the x-axis, G2/M cells up the y-axis.

<table>
<tr><th>R — scores by phase</th><th>Truecell — scores by phase</th></tr>
<tr>
<td><img src="figures_cellcycle/r_01_score_scatter.png" width="420"/></td>
<td><img src="figures_cellcycle/py_01_score_scatter.png" width="420"/></td>
</tr>
</table>

The phase split is the same on both sides — a genuinely cycling population, not
the flat all-G1 that resting PBMCs would give:

<table>
<tr><th>R — phase distribution</th><th>Truecell — phase distribution</th></tr>
<tr>
<td><img src="figures_cellcycle/r_02_phase_bar.png" width="360"/></td>
<td><img src="figures_cellcycle/py_02_phase_bar.png" width="360"/></td>
</tr>
</table>

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell with #407, 22 Dec 2026).**

| phase | Truecell | Seurat 5.5.1 | Seurat 6.0.1 |
|-------|---:|---:|---:|
| G1 | 71.1 % | 71.1 % | 71.1 % |
| S | 16.3 % | 16.3 % | 16.3 % |
| G2M | 12.7 % | 12.7 % | 12.7 % |

`add_module_score` on the interferon program scores most cells above zero, around 0.5,
with a small group below it:

<img src="figures_cellcycle/py_03_ifn_hist.png" width="440"/>

---

## The headline · R-vs-Python concordance

Both functions sample control genes at random. truecell makes the draw Seurat
makes, so the per-cell scores are the same to rounding, and the phases with them.

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell with #407, 22 Dec 2026).**

| metric (Pearson / Spearman) | Seurat 5.5.1 | Seurat 6.0.1 |
|--------|---:|---:|
| `S.Score` | **1.0000** / 1.0000 | **1.0000** / 1.0000 |
| `G2M.Score` | **1.0000** / 1.0000 | **1.0000** / 1.0000 |
| `IFN.Response` (`add_module_score`) | **1.0000** / 1.0000 | **1.0000** / 1.0000 |
| Per-cell `Phase` concordance | **1.0000** (20,729 / 20,729) | **1.0000** (20,729 / 20,729) |

The two Seurat versions give the same R output: no phase call differs, and the
scores agree to 1.1e-14 (largest difference 1.02e-14).

> **Per-cell Phase concordance: 1.0000 (20,729 / 20,729 cells).**
> (Agreement with Papalexi's *published* phase — a different pipeline — is 0.87,
> for context.)

### What a different draw is worth

Until #407 truecell drew its control genes with NumPy's generator. The scores then
had Pearson 0.9973 (S), 0.9990 (G2M) and 0.9995 (interferon) with Seurat's, and
95.98 % of cells got the same phase. That is what the draw alone moves: truecell
agreed with *itself* across four seeds for 95.78–96.06 % of cells (e52b739, 20 Dec),
and Seurat with itself for 95.58–96.10 % over 20 seeds. Another `seed` still moves
the scores that much, in either tool.

`CellCycleScoring` draws as many control genes per scored gene as the smaller
gene set has: 41 here, the S genes found on this panel. `AddModuleScore`'s own
default is 100.

These numbers are on Seurat's `cc.genes.updated.2019`. Until truecell's
`CC_GENES` became that list (#202), it mixed Seurat's two lists, and both
tools scored truecell's mix.

### With no draw at all

One setting has no randomness in it. `nbin = 1` puts every gene
in a single bin, and `ctrl` equal to the pool size then draws that whole bin:
`sample(n, n)` is a permutation, so the control **set** is forced and only its
summation order is free. This was the only exact check while the draws differed:

| max \|Δ\| across 20,729 cells | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| `nbin = 1`, `ctrl` = pool (control set forced) | **5.8e-15** | **5.3e-15** |

That is floating-point associativity over 18,381 genes. R shows 6.2e-15 between
two of *its own* seeds in this regime (aab6bd5, 8 Aug). The general case has no such
setting: `cut_number` produces uneven bins, R errors if `ctrl` exceeds the smallest
bin's population, and no single `ctrl` both fits the smallest and exhausts the
largest.

### Three programs in one call, at non-default settings

Everything above runs one program at a time at `nbin = 24`, with `ctrl` at
Seurat's 41 for the cell cycle and 100 for the interferon program. Scoring
S, G2/M and interferon in a single call at `nbin = 12, ctrl = 40` exercises both
the multi-program path and settings nothing had used: Pearson 1.0000 for all
three, with column order preserved. Order is the part worth pinning — programs
are identified by position alone, so a transposition would leave every
correlation high and every label wrong.

**Every cell gets the same phase call**, and every score agrees to rounding.

---

## Running it yourself

```bash
python  tutorials/thp1_cellcycle_tutorial.py    # downloads ~66 MB (shared with Mixscape), writes gene lists
Rscript tutorials/thp1_cellcycle_verify.R       # Seurat reference → r_calls.csv + r_*.png
python  tutorials/thp1_cellcycle_tutorial.py --report  # re-run → prints the R-vs-Python concordance
python  tutorials/generate_cellcycle_plots.py   # Truecell figures → figures_cellcycle/py_*.png
```

**Figures** (`tutorials/figures_cellcycle/`, `r_*` = R Seurat, `py_*` = Truecell):

| Figure | Description |
|---|---|
| `py_01_score_scatter.png` | S.Score vs G2M.Score, coloured by assigned phase |
| `py_02_phase_bar.png` | Cell count per phase (G1/S/G2M) |
| `py_03_ifn_hist.png` | Interferon-response module-score distribution (AddModuleScore) |

---

## R Seurat → Truecell API

| Task | R (Seurat) | Python (Truecell) |
|------|-----------|-----------------|
| Module score | `AddModuleScore(obj, features=list(program), name="X")` | `add_module_score(obj, features={"X": program})` |
| Cell-cycle score | `CellCycleScoring(obj, s.features, g2m.features)` | `cell_cycle_scoring(obj, s_features, g2m_features)` |
| Bundled cc genes | `cc.genes.updated.2019$s.genes` / `$g2m.genes` | `truecell.module_score.CC_GENES["s_genes"]` / `["g2m_genes"]` |
| Set phase as identity | `CellCycleScoring(..., set.ident = TRUE)` | `cell_cycle_scoring(..., set_ident=True)` |
| Regress out cell cycle | `ScaleData(obj, vars.to.regress=c("S.Score","G2M.Score"))` | `scale_data(obj, vars_to_regress=["S.Score","G2M.Score"])` |

---

## References

Tirosh I, Izar B, Prakadan SM, et al. (2016) **Dissecting the multicellular
ecosystem of metastatic melanoma by single-cell RNA-seq.** *Science* 352,
189-196. <https://doi.org/10.1126/science.aad0501>

Papalexi E, Mimitou EP, Butler AW, et al. (2021) **Characterizing the molecular
regulation of inhibitory immune checkpoints with multimodal single-cell
screens.** *Nature Genetics* 53, 322-331. <https://doi.org/10.1038/s41588-021-00778-2>
