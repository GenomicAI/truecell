---
name: truecell-at-scale
description: Use when a dataset is too large to analyse in RAM with truecell — leverage-score sketching (leverage_score, sketch_data, project_data) to analyse a representative subset and extend the result to every cell, and LazyMatrix (write_lazy_matrix, open_lazy_matrix, col_blocks) to keep the counts matrix memory-mapped on disk.
---

# Working at scale

Load the `truecell` skill first. Two independent tools; they compose.

- **Sketching** — reduce the number of *cells* you compute on, keeping the rare
  states a uniform sample would drop.
- **`LazyMatrix`** — keep the matrix *on disk*, so peak RAM is a function of the
  block size rather than the dataset size.

---

# 1 · Leverage-score sketching

## The pattern

```python
import truecell

# obj is normalized, with variable features selected
sketch = truecell.sketch_data(obj, ncells=50_000, method="LeverageScore")
# sketch is a NEW standalone Truecell object — rebind it

# Run the expensive analysis on the sketch only
truecell.scale_data(sketch)
truecell.run_pca(sketch, n_pcs=50)
truecell.find_neighbors(sketch, dims=range(30))
truecell.find_clusters(sketch, resolution=0.5)
truecell.run_umap(sketch, dims=range(30))

# Extend it to every cell in the full object
truecell.project_data(
    obj, sketch,
    reduction="pca", full_reduction="pca.full",
    umap_reduction="umap", full_umap_reduction="ref.umap",
    refdata={"projected.celltype": "seurat_clusters"},
)
```

## Why leverage weighting

Each cell is sampled without replacement with probability proportional to its
**statistical leverage** — how much of the data's variance it accounts for. Rare
populations are kept and indeed over-represented, where uniform sampling would
lose them. Leverage tracks rarity at **−0.918** in both truecell and Seurat.

`method="Uniform"` is the control, not a lesser option: run it to see what
leverage weighting is buying you on *your* data.

```python
scores = truecell.leverage_score(obj, features=hvg, nsketch=5000, seed=123)
```

`leverage_score` reads the **`data`** layer, not `scale.data` — matching Seurat.
Computed via a CountSketch, so no full SVD. Scores are written back to
`meta_data["leverage.score"]`.

## `sketch_data` differs from Seurat by design

Seurat stores the sketch as an extra assay on the same object. **truecell returns a
separate object**, matching its `subset` model. The sketch's active assay is
renamed to `sketched_assay` (default `"sketch"`) so the provenance is visible, and
`obj.misc["sketch"]` records how it was drawn.

With `data` split into layers, `sketch_data` scores each layer by itself, on its own
variable genes, and keeps `ncells` cells **of each layer**, as Seurat does. This is the way to
sketch several samples: joined, a small sample can end up with few cells. `ncells=[5000, 2000]`
or `{"b1": 5000, "b2": 2000}` gives each its own number.

```python
obj.assays["RNA"] = obj.assays["RNA"].split_layers(obj.meta_data["batch"])
truecell.normalize_data(obj)
truecell.find_variable_features(obj)
sketch = truecell.sketch_data(obj, ncells=5000)     # 5,000 of each batch
obj.assays["RNA"] = obj.assays["RNA"].join_layers()  # one matrix again
```

## `project_data` does three things

1. **PCA** — every full-dataset cell's `data` is scaled with the **sketch's**
   means and SDs and pushed through the sketch's loadings →
   `full.reductions[full_reduction]`. The full object needs no `scale.data`;
   scale the sketch, not the full data. `dims=` picks the dimensions: a list or
   `range(30)`, not `30`. `data` may be split into layers in either object.
2. **Labels** — when `refdata=` is given: a weighted vote over each cell's
   `k_weight` nearest sketch cells *inside the projected reduction*, with the
   sketch's own rows as reference (Seurat's `TransferSketchLabels`). `refdata`
   is a sketch column, a list of them, or `{new column: sketch column}`. Written
   to `full.meta_data`.
3. **UMAP** — when `project_umap=True` and the sketch has a fitted UMAP model:
   the model places each cell from those same neighbours, as many as it was
   trained with → `full.reductions[full_umap_reduction]`. With `k_weight`
   below the model's `n_neighbors` it places from `k_weight` and warns, as
   Seurat does.

Step 2 is deliberately **not** the anchor path. Finding anchors between the
sketch and the full dataset costs exactly what sketching exists to avoid — on a
million-cell object the anchor route is unusable, not merely different. Given
Seurat's own sketch, with exact neighbours on both sides, truecell gives every
one of ifnb's 13,999 cells Seurat's label (99.7 % against Seurat's default,
approximate, search). An SCTransform sketch or full object is refused, and
`k_weight` must be between 2 and the sketch's cell count.

`project_data` takes no `seed`: the label vote is deterministic.

## Sizing

- `ncells` — the sketch. Big enough that the rarest population you care about
  survives with enough cells to cluster. Sanity-check afterwards:
  `sketch.meta_data["known_type"].value_counts()`.
- `nsketch=5000` — the CountSketch dimension used to *compute* leverage. Separate
  knob; the default is fine unless leverage looks degenerate.

Measured against Seurat: exact-regime Spearman **1.000000**; projected label
accuracy 0.9067 in truecell and 0.9070 in Seurat 6.0.1. Both sample the same cells
at the same seed; the 0.0003 is Seurat's approximate neighbour search.

**Cautionary note from this feature's own history.** `project_data` scored
*above* Seurat while it was broken. A divergence that flatters the port is a
reason to look harder, not to keep it.

---

# 2 · `LazyMatrix` — out-of-core matrices

BPCells-style, built on NumPy memory-mapping. **No new dependency.**

## The pattern

```python
from truecell import write_lazy_matrix, open_lazy_matrix, is_lazy

assay = obj.get_assay()

write_lazy_matrix(assay.layers["counts"], "counts.mat")   # persist to a directory
lazy = open_lazy_matrix("counts.mat")                     # maps, does not read
assay.set_layer_data("counts", lazy)                      # a LazyMatrix is a valid layer

# Slicing reads only the touched cells' non-zeros off disk, returning scipy sparse
block = assay.layer_data("counts", cells=obj.cell_names()[:1000])

# Reductions stream in one pass, without materialising
per_cell = lazy.sum(axis=0)
per_gene = lazy.mean(axis=1)
nnz_col  = lazy.nnz_per_col()

# The streaming primitive — a million cells at bounded RAM
for start, stop, chunk in lazy.col_blocks(block_size=50_000):
    ...        # chunk is a csc_matrix of those cells
```

Attributes: `shape`, `nrow`, `ncol`, `nnz`, `dtype`, `path`, `ndim`.
Methods: `sum`, `mean`, `nnz_per_col`, `nnz_per_row`, `col_blocks`, `to_scipy`,
`toarray`, `close`.

**Detected genes: on disk counts stored entries, in memory counts `> 0`.**
`nnz_per_col` and `nnz_per_row` count stored entries, a stored zero or a
negative value included, read from the store's `indptr` / `indices`. For counts
on disk, `create_truecell_object`'s `nFeature`, `min_features` and `min_cells`
use exactly these, as Seurat 6.0.1 does for a BPCells matrix
(`BPCells::matrix_stats(..., "nonzero")`), and keep that rule after a filter
has read the kept cells into memory. Counts on disk always make a v5 assay:
`use_v5=False` gives an `Assay5` with a `UserWarning`, as Seurat builds a v5
assay for a BPCells matrix with assay version "v3". The same counts in memory (a `scipy.sparse`
or dense matrix, a `dgCMatrix` in R) count entries `> 0` instead (#305). The two
agree unless the matrix stores zeros or holds negative values, which
`read_10x` output does not; on a store that does, the on-disk object
can keep more genes and cells, and reports a larger or equal nFeature, than the
in-memory one, in R as here.

## Why compressed-sparse-**column**

truecell matrices are features × cells, and the operations that dominate at scale
— sketching, cell subsetting, per-cell normalisation — select *cells*, i.e.
columns. CSC stores each column contiguously, so reading an arbitrary set of
cells costs only their own non-zeros.

Selecting *features* (rows) still scans the touched columns, which is why
`m[np.ix_(genes, cells)]` narrows to cells first and applies the gene filter to a
small in-memory block.

## Rules

- **Build the object on the lazy layer, or swap it in — either works**, but check
  it stayed lazy: `is_lazy(obj.get_assay().layers["counts"])`. A constructor that
  densified on the way in was a real defect; the natural path is tested now, but
  verify rather than assume.
- **`np.asarray(lazy)` / `as_dense(lazy)` materialises the whole matrix.** That
  is the deliberate escape hatch — fine on a small dataset, fatal on the
  million-cell path. If a step is unexpectedly slow, check whether something
  densified.
- **Save with `save_truecell(obj, file)`, read with `load_truecell(file)`.** The file refers
  to the matrix's folder, so keep the folder; `on_disk="copy"` puts a copy next to the file,
  to send both. `pickle` writes the whole matrix into the file and loads it into memory.
- **Measure peak memory, don't infer it.** Going on disk once *raised* peak RAM
  4.6× because five functions densified the whole store. The bug was found only
  because someone measured and the number came out backwards.

truecell's on-disk and in-memory paths are **bit-identical**. (Seurat's differ by
1.0e-06, because BPCells computes in single precision, and on the Mac the
tutorials were measured on that was enough to swap one variable feature; on
Linux x86-64 it swapped none. The comparison worth knowing if you are
reconciling the two.)

---

## Composing them

The intended million-cell shape: counts on disk as a `LazyMatrix`, a
leverage-weighted sketch pulled into memory for the expensive work, results
projected back to every cell.

```python
lazy = open_lazy_matrix("counts.mat")
obj.get_assay().set_layer_data("counts", lazy)
truecell.normalize_data(obj)
truecell.find_variable_features(obj)

sketch = truecell.sketch_data(obj, ncells=50_000)
# ... full analysis on `sketch` ...
truecell.project_data(obj, sketch, refdata={"celltype": "seurat_clusters"})
```

## Reference

- [Leverage-score sketching](https://genomicai.github.io/truecell/tutorials/sketch_vignette/) — both of Seurat's regimes, with the uniform control.
- [Out of core: `LazyMatrix` vs BPCells](https://genomicai.github.io/truecell/tutorials/lazy_vignette/) — 15 of 15 anchors, and the memory measurements.
