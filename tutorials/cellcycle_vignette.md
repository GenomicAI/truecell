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
> with a Seurat reference. The wrinkle worth stating up front: both functions
> **sample control genes at random** (binned by expression), and NumPy's RNG is
> not R's — so on identical counts and identical gene lists the per-cell *scores*
> are **not** byte-identical. They do correlate almost perfectly (the algorithm
> is the same; only the control draw differs), and the discrete `Phase` — a
> thresholding of those scores — is robust to the small score wobble. So the
> comparison targets are **per-cell Phase concordance** and **score correlation**,
> the same "faithful port, RNG-driven residual" story as `clara` (hashing) and
> the KDE step (MULTI-seq).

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
interferon program back as written. So the only thing left to differ is the
control-gene RNG. The dataset also ships Papalexi's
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

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at cb68821, 21 Dec 2026).**

| phase | Truecell | Seurat 5.5.1 | Seurat 6.0.1 |
|-------|---:|---:|---:|
| G1 | 70.8 % | 71.1 % | 71.1 % |
| S | 16.4 % | 16.3 % | 16.3 % |
| G2M | 12.8 % | 12.7 % | 12.7 % |

`add_module_score` on the interferon program produces the expected distribution —
most cells near zero, a positive tail of responders:

<img src="figures_cellcycle/py_03_ifn_hist.png" width="440"/>

---

## The headline · R-vs-Python concordance

Both functions sample control genes at random, and NumPy's RNG is not R's, so the
per-cell scores are **not** expected to be identical — only to track. They track
extremely tightly, and the discrete phase is robust to the residual wobble.

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at cb68821, 21 Dec 2026).**

| metric (Pearson / Spearman) | Seurat 5.5.1 | Seurat 6.0.1 |
|--------|---:|---:|
| `S.Score` | **0.9973** / 0.9757 | **0.9973** / 0.9757 |
| `G2M.Score` | **0.9990** / 0.9776 | **0.9990** / 0.9776 |
| `IFN.Response` (`add_module_score`) | **0.9995** / 0.9993 | **0.9995** / 0.9993 |
| Per-cell `Phase` concordance | **0.9598** (19,896 / 20,729) | **0.9598** (19,896 / 20,729) |

The two Seurat versions give the same R output: no phase call differs, and the
scores agree to 1.1e-14 (largest difference 1.02e-14).

> **Per-cell Phase concordance: 0.9598 (19,896 / 20,729 cells).**
> (Agreement with Papalexi's *published* phase — a different pipeline — is 0.86,
> for context.)

### Why per-cell agreement stops near 96 %

`CellCycleScoring` draws as many control genes per scored gene as the smaller
gene set has: 41 here, the S genes found on this panel. truecell used to pass
`AddModuleScore`'s own 100. Matching Seurat moved the phase split onto R's: at
100 controls truecell called 73.9 / 13.9 / 12.2 % of cells G1 / S / G2M (e52b739,
20 Dec, not re-measured on 21 Dec); at 41 it calls 70.8 / 16.4 / 12.8 %, against R's 71.1 / 16.3 / 12.7 %.

About 96 % is the ceiling the control draw sets. With 41 controls, truecell
agrees with *itself* across four NumPy seeds (1 to 4) 95.78–96.06 % of the
time, and with R 95.82–95.98 %: as often as with itself. With 100 it agrees with
itself 97.65–97.80 %, but with R only 95.79–96.23 %, short of its own ceiling by
the parameter difference. (This seed sweep is from e52b739, 20 Dec, and was not
re-measured on 21 Dec.)

These numbers are on Seurat's `cc.genes.updated.2019`. Until truecell's
`CC_GENES` became that list (#202), it mixed Seurat's two lists, and both
tools scored truecell's mix.

### Taking the RNG out, so the algorithm can be checked exactly

The correlations above are the strongest result available *while the control set
is random* — and that is a real limit, not a formality. A correlation of 0.9995
cannot separate a faithful port from one whose binning is subtly wrong, because
binning error and sampling noise land in the same residual.

There is one regime where the randomness disappears. `nbin = 1` puts every gene
in a single bin, and `ctrl` equal to the pool size then draws that whole bin:
`sample(n, n)` is a permutation, so the control **set** is forced and only its
summation order is free. Scored that way, the two tools must produce the same
number, not a correlated one:

| max \|Δ\| across 20,729 cells | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| `nbin = 1`, `ctrl` = pool (control set forced) | **6.66e-15** | **6.66e-15** |

With the draw left random, `ctrl = 8` (bins ≈ 8 genes) moves R's own scores by
1.8e-01 between two seeds. 6.66e-15 is floating-point associativity over 18,649
genes — R shows 6.2e-15 between two of *its own* seeds in this regime, and
truecell 3.6e-15. (The 1.8e-01, 6.2e-15 and 3.6e-15 are from aab6bd5, 8 Aug,
and were not re-measured on 21 Dec.) So the binning, the control-set selection and the mean
subtraction are exact; the 0.9995 above is the RNG and nothing else.

There is no exact regime in the general case, which is worth stating so nobody
looks for one: `cut()` produces uneven bins, R errors if `ctrl` exceeds the
smallest bin's population, and no single `ctrl` both fits the smallest and
exhausts the largest.

### Three programs in one call, at non-default settings

Everything above runs one program at a time at `nbin = 24`, with `ctrl` at
Seurat's 41 for the cell cycle and 100 for the interferon program. Scoring
S, G2/M and interferon in a single call at `nbin = 12, ctrl = 40` exercises both
the multi-program path and settings nothing had used: Pearson 0.9972 / 0.9989 /
0.9984, with column order preserved. Order is the part worth pinning — programs
are identified by position alone, so a transposition would leave every
correlation high and every label wrong.

The scores correlate at Pearson ≥ 0.997 — the algorithm is faithfully ported, and
the only reason the numbers are not bit-identical is the random control set.
**95.98 % of cells get the same phase call**, and the ~4.0 % that differ sit right
on the phase boundary (`S.Score` or `G2M.Score` near 0), where the small
RNG-driven score shift tips the discrete call one way or the other — the same
boundary-sensitivity as Mixscape's weak guides. **No defect found**:
`cell_cycle_scoring` and `add_module_score` reproduce Seurat on their first
real-data benchmark, with a residual that is the documented control-gene RNG and
nothing more (the same "don't chase the RNG" spirit as `clara` and the MULTI-seq
KDE).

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
