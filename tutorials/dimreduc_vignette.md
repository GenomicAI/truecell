# Dimensional-Reduction Extras — R Seurat vs Truecell (Python)

The three reductions that sit *beside* the standard PCA → UMAP path, and the one
question every guided-clustering run has to answer first: **how many PCs are
real?** Every R Seurat call is paired with the Truecell equivalent and both outputs
are shown side by side.

> **Dataset:** PBMC 3k — 2,700 peripheral blood mononuclear cells, 10x Genomics
> (2016), the same section used in [Tutorial 1](pbmc3k_tutorial.md).
> Auto-downloads (~8 MB).
> **R reference:** Seurat 5.5.1 and 6.0.1 · **Python:** Truecell

| Seurat | Truecell |
|---|---|
| `JackStraw(obj, dims = 20)` | `jack_straw(obj, dims=20)` |
| `ScoreJackStraw(obj, dims = 1:20)` | `score_jackstraw(obj, dims=20)` |
| `RunICA(obj, nics = 20)` | `run_ica(obj, nics=20)` |
| `RunTSNE(obj, dims = 1:10)` | `run_tsne(obj, dims=range(10))` |

> **This tutorial found and fixed three defects.** `jack_straw` built its
> permutation null the wrong way, and `score_jackstraw` aggregated it with the
> wrong statistic. Together they made truecell keep **all 20** PCs where Seurat
> keeps 14 — the function could not do the one thing it exists for. Once those were
> fixed, a seed sweep of R itself showed that the null's PCA refit still used a
> different estimator from R's, which left truecell's cutoff one PC low. All three
> [findings](#what-this-tutorial-found) are written up below with before-and-after
> numbers.

---

## Headline

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell with #407, 22 Dec 2026).**

| Metric | Seurat 5.5.1 | Seurat 6.0.1 | Band |
|---|---|---|---|
| **PCs kept** (run before the drop-off) | **truecell 14 · R 14** | **truecell 14 · R 14** | Δ = **0** |
| PCs significant at α = 0.05 | 1-14 + 19 in both (Jaccard **1.00**) | 1-14 + 19 in both (Jaccard **1.00**) | = **1** |
| PCA bases matched one-to-one and in order | through PC **20** of 20, min \|r\| **1.0000** | through PC **20** of 20, min \|r\| **1.0000** | through ≥ PC **14**; median \|r\| ≥ **0.999999** |
| ICA, matched \|Pearson r\| over 20 components | **1.0000**, every pair, in R's order¹ | **1.0000**, every pair, in R's order¹ | mean and lowest \|r\| ≥ **0.999999**; largest difference ≤ **1e-6** |
| t-SNE, 30-NN retained from PCA | truecell **0.477** · R **0.482** | truecell **0.477** · R **0.481** | \|Δ\| ≤ **0.02** |
| t-SNE, 30-NN shared between the two tools | 0.890 | 0.886 | ≥ **0.87** |

R's JackStraw output is byte-identical under the two versions, and its PCA and
ICA agree up to sign; only R's t-SNE layout changed between them.

¹ Re-run on 22 Dec 2026 after #270, against both versions; only the ICA row
moved. `run_ica` now runs scikit-learn's `FastICA` as Seurat's default ICA
(`icafast`) runs, so every component agrees with R's to 3e-10 (of values up to
29), up to its sign. Neither tool converges here in its 100 iterations; they
agree because both take the same steps. With `FastICA`'s own defaults, before
#270, the mean was 0.9997 and the worst pair 0.9984.

The **Band** column is the range each number has to fall in: the tutorial's run
after the R script checks every row and exits non-zero outside it. JackStraw's
permutations are R's (#407), and PCA and ICA have no seed in them, so these get no room
beyond rounding. The t-SNE rows have a range, and so does the number of PCs that match in order. Two more bands hold the p-values of
the 2,000 features (Spearman ≥ 0.99999 on every PC) and how much was compared: 2,700 cells, 20 PCs, 2,000 features and
20 components. The reason for each is in `BANDS` in `pbmc3k_dimreduc_tutorial.py`.

---

## Setup

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
library(Seurat)

pbmc <- CreateSeuratObject(
  Read10X(data.dir), min.cells = 3, min.features = 200)
pbmc <- NormalizeData(pbmc)
VariableFeatures(pbmc) <- hvg      # shared with Python
pbmc <- ScaleData(pbmc, features = hvg)
pbmc <- RunPCA(pbmc, features = hvg, npcs = 50)
```

</td>
<td>

```python
from truecell.datasets import pbmc3k
from truecell.truecell import create_truecell_object
from truecell.preprocessing import (
    normalize_data, find_variable_features, scale_data)
from truecell.reduction import run_pca

counts, genes, cells = pbmc3k()
obj = create_truecell_object(
    counts=counts, assay="RNA", min_cells=3, min_features=200,
    feature_names=genes, cell_names=cells)
normalize_data(obj)
find_variable_features(obj, nfeatures=2000)
hvg = list(obj.assays["RNA"].variable_features)
scale_data(obj, features=hvg)
run_pca(obj, n_pcs=50, features=hvg)
```

</td>
</tr>
</table>

### The shared basis, and why it comes first

JackStraw's null is built from the scaled matrix and the PCA basis, so if the two
tools disagree about which cells or genes are in play, nothing downstream is
interpretable. The Python run writes the exact barcodes and HVGs it used to
`figures_dimreduc/cells.txt` and `hvg_features.txt`; the R script reads them back
and subsets to them. (Seurat's assay constructors rewrite underscores in feature
names — pbmc3k's `Y_RNA` becomes `Y-RNA` — and truecell's factories now apply the
same rule; both sides still normalise through it before matching, so a handoff
written before the change lines up too.)

Step 0 of the comparison then checks the bases actually agree:

```
Per-PC |correlation| over 20 PCs: median 1.0000
Matched one-to-one and in the same order through PC 20 (min |r| there: 1.0000).
```

All 20 PCs match one-to-one, to 1 − 3e-15 at worst: **the comparison is decisive
across the whole range**, so any JackStraw difference below belongs to JackStraw.

This is the number that moved most since the tutorial was written, and it moved
because of a check that did not exist then. It used to read `median 0.9759,
matched through PC 15`, with the noise tail permuting past that point. The cause
was not PCA: the R reference had been generated from an older
`hvg_features.txt`, and `find_variable_features` had since reshuffled **6 of the
2,000** HVGs across the selection boundary — all twelve genes involved rank
between 1916 and 2016, where the standardized variances differ in the third
decimal. Six genes in, six genes out, and the whole tail of the basis
comparison degraded. `check_same_features` now refuses to compare against a
reference built on a different feature set, so this cannot be read as a PCA
divergence again.

The bands below rest on that: `pca_basis_aligned_through` is declared as a
**precondition** (≥ 14, R's own cutoff) rather than as a result. A per-PC
JackStraw comparison past the point where the two tools number components
differently is not comparing like with like.

---

## JackStraw — how many PCs are significant?

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
pbmc <- JackStraw(pbmc, dims = 20, num.replicate = 100)
pbmc <- ScoreJackStraw(pbmc, dims = 1:20)

score <- JS(pbmc[["pca"]], slot = "overall")[, "Score"]
which(score <= 0.05)
#>  [1]  1  2  3  4  5  6  7  8  9 10 11 12 13 14 19
```

</td>
<td>

```python
from truecell.jackstraw import jack_straw, score_jackstraw
# significant_dims is this tutorial's helper, not a truecell export
from tutorials.pbmc3k_dimreduc_tutorial import significant_dims

js = jack_straw(obj, dims=20, num_replicate=100)
scores = score_jackstraw(obj, dims=20)

significant_dims(scores, alpha=0.05)
#> array([ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 19])
```

</td>
</tr>
</table>

The R columns are the same under Seurat 5.5.1 and 6.0.1:

| PC | truecell score | R score | truecell features ≤ 1e-5 | R features ≤ 1e-5 |
|---:|---:|---:|---:|---:|
| 1 | 4.0e-136 | 4.0e-136 | 536 | 536 |
| 5 | 4.3e-124 | 4.3e-124 | 494 | 494 |
| 9 | 2.1e-05 | 2.1e-05 | 20 | 20 |
| 13 | 5.0e-04 | 5.0e-04 | 14 | 14 |
| **14** | **8.6e-04** | **8.6e-04** | 13 | 13 |
| 15 | 0.133 | 0.133 | 4 | 4 |
| 16 | 0.073 | 0.073 | 5 | 5 |
| 17 | 1.000 | 1.000 | 1 | 1 |
| 19 | 0.013 | 0.013 | 8 | 8 |
| 20 | 0.479 | 0.479 | 2 | 2 |

All 20 scores agree to 2e-13 of their value, and 38,417 of the 40,000 per-feature
p-values are the same. The rest are on PCs 17-20 and differ by at most 0.002, where R's
`irlba` stops short of the exact SVD. Both tools fall off the cliff after PC 14, and both
have the same stray PC past it, 19: a noise-tail draw, which is why the number to act on
is the run before the first drop-off.

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td><img src="figures_dimreduc/r_01_jackstraw_scores.png" width="100%"></td>
<td><img src="figures_dimreduc/py_01_jackstraw_scores.png" width="100%"></td>
</tr>
</table>

The `features ≤ 1e-5` column is computed the same way from either tool's per-feature
p-value matrix, so it separates a difference in the *null* from a difference in the
*aggregation*, which moves only the scores. That distinction is what located the first
two defects below.

![features below threshold, per PC](figures_dimreduc/py_02_nsig_compare.png)

### What the draw is worth

R's `JackRandom` seeds each replicate from its loop index, so `JackStraw` in R is
**deterministic** — verified here: `set.seed(1)` and `set.seed(999)` give
byte-identical scores. truecell's default, `seed=0`, uses those same seeds (#407);
another `seed` offsets them.

So R's answer is one draw of many. Until #407 truecell drew with NumPy's generator, and
the two were compared over seeds: R's internals were called directly, with replicate *x*
seeded from *x* + 1000*k* for *k* = 1..60 (*k* = 0 reproduces the reference exactly), and
truecell run at 60 seeds of its own. Same object, `dims = 20`, `num.replicate = 100`:

| PCs kept | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|
| R, seeds offset (of 60) | 1 | · | · | 5 | 19 | **30** | 5 |
| truecell (of 60) | 2 | · | · | 9 | 16 | **29** | 4 |
| truecell before the refit fix | 2 | 1 | 3 | **31** | 12 | 10 | 1 |

The two distributions agree (Mann-Whitney p = 0.46), and so does every PC's
count of features past the null maximum (p ≥ 0.13 on PCs 1-20). Before the refit
fix they did not. Truecell's mode was 13 against R's 15 (p = 1e-8), and PCs
10-20 had fewer features past the null maximum (12-14 % fewer on PCs 10-12, 43 %
on PC 14: 5.3 against R's 9.3 on average)
([finding 3](#3-the-null-was-refit-with-a-different-pca)).

Read the table as the uncertainty of the cutoff itself: with other permutations the same
data keep 10 to 16 PCs, most often 15, in either tool. A run of `jack_straw` at a few
seeds shows it for your own data.

---

## What this tutorial found

All three defects were caught by comparing against R, not by the test suite,
which was green through all of them on synthetic fixtures. The first two were
the third and fourth defects this initiative surfaced, after the two RPCA bugs.
The tables under 1 and 2 record the numbers as they stood when each was fixed.

### 1. The permutation null was too tight

R's `JackRandom` permutes the selected rows and then **re-runs a full PCA** on the
modified matrix, taking the null loadings from that refit basis. Truecell projected
the permuted rows onto the **fixed** original embedding — much cheaper, but a
fixed basis cannot rotate to absorb the scrambled signal, so the permuted
loadings come out too small. Against a null that tight, ordinary noise features
look extreme.

| features ≤ 1e-5, PCs 14-20 (pure noise) | |
|---|---|
| truecell, before | 167, 203, 112, 109, 182, 155, 120 |
| truecell, after | 4, 3, 1, 3, 7, 1, 2 |
| **R Seurat** | **3, 5, 0, 1, 4, 5, 4** |

### 2. The aggregation was the wrong test

`ScoreJackStraw` in R runs `prop.test` on the count of features below
`score.thresh` against the count expected under a uniform null,
`floor(n × thresh)`. Truecell ran a one-sided KS test against Uniform(0, 1) —
a far more sensitive statistic on thousands of features. Its **largest** score
across all 20 PCs was `8.1e-112`, so nothing ever failed the threshold:

| | truecell, before | truecell, after | R Seurat |
|---|---|---|---|
| PC 1 (real signal) | 0 | 2.0e-157 | 5.1e-155 |
| PC 16 (pure noise) | 1.1e-168 | **1.000** | **1.000** |
| PCs called significant | **20 of 20** | 1-15 + 17 | 1-14 + 19 |

R's `prop.test` is ported exactly rather than approximated — `ScoreJackStraw`'s
output *is* that p-value — and reproduces R to nine significant figures across
the full range (1e-143 to 1.0).

A smaller gap closed alongside them: `JackStrawData.fake_reduction_scores`
was declared but never populated, where R stores the null.

### 3. The null was refit with a different PCA

Fixing 1 made the null a refit, but the refit used `sklearn.decomposition.PCA`.
R's `JackRandom` calls `RunPCA`, which is the uncentred `irlba` fit that
produced the observed loadings. In `run_pca` truecell matches that with
`_truncated_svd`. The sklearn estimator differs from it twice:

* it **centres** each feature, and `scale.data` rows are not zero-mean once
  ScaleData has clipped at `scale.max = 10` (pbmc3k row means reach −0.025);
* on a 2,700 × 2,000 input it takes the **randomized** solver, which `run_pca`
  had already been moved off because it drifts on trailing components.

To take RNG out of the picture, R's own permuted matrices for the 100 replicates
of the reference run were exported, and each refit was replayed on exactly those
rows:

| max \|null loading − R's\|, over 2,000 null values | PC 1 | PC 8 | PC 12 | PC 14 | PC 16 | PC 20 |
|---|---|---|---|---|---|---|
| sklearn `PCA` (before) | 8e-06 | 7e-03 | 5e-02 | 7e-02 | 7e-02 | 8e-02 |
| exact but centred | 8e-06 | 3e-04 | 1e-02 | 3e-03 | 2e-03 | 1e-03 |
| `_truncated_svd` (after) | 2e-16 | 2e-15 | 2e-13 | 1e-13 | 7e-10 | 7e-04 |

Errors of 0.07 are as large as the null loadings themselves. They mostly pushed
the null maximum up: on PC 14 it was 0.079 against R's 0.068. Fewer observed
loadings cleared the inflated maximum, so the count behind `ScoreJackStraw`
fell on PCs 10-20 (PC 17 aside), and the cutoff dropped a PC. After the fix, what is left
on PCs 17-20 is R's own `irlba` tolerance: R differs from an exact SVD there by
the same 1e-5 to 1e-3.

---

## ICA — the same components

Independent components are defined only up to sign and order, so a column-wise
comparison proves nothing by itself: component 3 of one run may be component 11,
negated, of another. The components are matched one-to-one by \|Pearson r\| with the Hungarian
algorithm, which asks the question that *is* well posed.

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
pbmc <- RunICA(pbmc, features = hvg, nics = 20)
ica <- Embeddings(pbmc, "ica")
```

</td>
<td>

```python
from truecell.reduction import run_ica

run_ica(obj, nics=20)
ica = obj.reductions["ica"].cell_embeddings
```

</td>
</tr>
</table>

`run_ica` runs scikit-learn's `FastICA` the way `icafast`, the function Seurat's
`RunICA` calls, runs by default: from the identity rotation, with parallel
updates, to the same tolerance and iteration limit. Given the same scaled data,
the two return the same components in the same order, each up to its sign
(**matched \|r\| = 1.0000**, every pair, against Seurat 5.5.1 and 6.0.1; the
components differ by 3e-10 at most). Neither converges in 100 iterations on
these 20 components, and `run_ica` warns about that: an unconverged run can part
from R's. With `FastICA`'s own defaults, before #270, the mean was 0.9997 and
the worst pair 0.9984. The
sign is LAPACK's choice in each tool, which is why both components run the
other way in the two panels below.

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td><img src="figures_dimreduc/r_04_ica.png" width="100%"></td>
<td><img src="figures_dimreduc/py_05_ica.png" width="100%"></td>
</tr>
</table>

---

## t-SNE — structure, not coordinates

R's `Rtsne` is Barnes-Hut; truecell calls scikit-learn. The coordinates are not
comparable across implementations and never will be, so the comparison is on
neighbourhood structure: what fraction of each cell's 30 nearest neighbours the
embedding preserves from the PCA space it was built from. That number is each
tool judged against its own input, so the two are directly comparable.

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td>

```r
pbmc <- RunTSNE(pbmc, dims = 1:10)
```

</td>
<td>

```python
from truecell.reduction import run_tsne

run_tsne(obj, dims=range(10), reduction="pca")
```

</td>
</tr>
</table>

| | truecell | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---|---|---|
| 30-NN retained from PCA | **0.477** | **0.482** | **0.481** |
| 30-NN shared between the tools | | 0.890 | 0.886 |

Both panels are coloured by *LYZ* rather than by cluster — cluster labels are
arbitrary integers that would not correspond between tools, whereas this gene's
value on this cell is the same number on both sides.

<table>
<tr><th>R (Seurat)</th><th>Python (Truecell)</th></tr>
<tr>
<td><img src="figures_dimreduc/r_03_tsne.png" width="100%"></td>
<td><img src="figures_dimreduc/py_04_tsne.png" width="100%"></td>
</tr>
</table>

---

## Reproducing this

```bash
python tutorials/pbmc3k_dimreduc_tutorial.py   # downloads ~8 MB, writes the shared lists
Rscript tutorials/pbmc3k_dimreduc_verify.R     # slow: 100 PCA refits, ~2 min
python tutorials/pbmc3k_dimreduc_tutorial.py --report  # re-run → the R-vs-Python comparison and bands
python tutorials/generate_dimreduc_plots.py    # figures + the side-by-side numbers
```

`JackStraw` is genuinely expensive on both sides — it re-runs a full PCA per
replicate, 100 times by default. Lower `num_replicate` when iterating, but note
it also sets the p-value resolution: the smallest non-zero empirical p is
`1 / (num_replicate × n_permuted)`.

---

## Notes

- **The elbow plot is still the cheap first look.** `figures_dimreduc/py_03_elbow.png`
  and `r_02_elbow.png` show it; JackStraw is what you reach for when the elbow is
  ambiguous, which on pbmc3k it somewhat is.
- **`prop_freq` has a floor.** R falls back to 3 features when
  `nrow × prop.use < 3`; truecell matches that, and also truncates rather than
  rounds up, as R's `sample(size = nrow * prop.use)` does.
- **`jack_straw` needs stored feature loadings** — it uses them as the observed
  statistic, exactly as R takes `Loadings(object[[reduction]], projected = FALSE)`.
  It raises rather than silently falling back if they are absent.
- **It tests a PCA only**, whatever its name, because the null comes from PCAs of
  permuted data. It raises on ICA, sPCA and SCT assays, where Seurat stops.
