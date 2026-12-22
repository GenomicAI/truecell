---
name: truecell
description: Use when writing, reading, debugging or reviewing Python single-cell analysis code that uses the truecell package (a port of R Seurat) — creating Truecell objects, the QC → normalize → HVG → scale → PCA → neighbours → clusters → UMAP → markers pipeline, or translating Seurat code to Python. Start here; it carries the API contracts that break code silently and routes to the task-specific truecell skills.
---

# truecell

`truecell` is a Python port of [Seurat](https://satijalab.org/seurat/) v5 — the same
data structures and the same algorithms, checked against R Seurat (5.5.1, re-run on 6.0.1) test by
test. Python **3.12+**, MIT; `truecell.__version__` is the installed release.

- Docs: <https://genomicai.github.io/truecell/> · Repo: <https://github.com/GenomicAI/truecell>
- Every name in `truecell.__all__` is importable from the package root.
  Most of the generics are not among them (see contract 6 below).

```bash
pip install truecell                 # core: objects, preprocessing, PCA, markers
pip install "truecell[analysis]"     # + clustering, UMAP, plotting  ← the usual one
pip install "truecell[anndata]"      # + AnnData interop
pip install "truecell[integration]"  # + Harmony (harmonypy)
pip install "truecell[deseq2]"       # + DESeq2 (pydeseq2)
pip install "truecell[all]"          # everything, incl. dev + docs tooling
```

## The six contracts

Almost every mistake made against this API is one of these. Check them before
writing anything.

**1. Analysis functions mutate in place and return `None`.**

```python
truecell.normalize_data(pbmc)          # correct — call for effect
pbmc = truecell.normalize_data(pbmc)   # WRONG — pbmc is now None
```

Applies to `normalize_data`, `find_variable_features`, `scale_data`,
`percentage_feature_set`, `run_pca` / `run_ica` / `run_spca` / `run_tsne` /
`glm_pca`, `find_neighbors`, `find_multi_modal_neighbors`, `find_clusters`,
`run_umap`, `run_harmony`, `integrate_layers`.

Rebind **only** for the functions that build a new object. Without rebinding, the
result is lost:
`subset`, `merge`, `rename_cells`, `diet_truecell`, `split_object` (a dict of objects),
`sketch_data`, `integrate_data`; and on an assay, `split_layers`, `join_layers`,
as in `obj.assays["RNA"] = obj.assays["RNA"].join_layers()`. (`sketch_data` also
writes the `leverage.score` column to the object you pass in.)

A third group mutates in place *and* returns the same object it mutated
(`sctransform`, `prep_sct_find_markers`, `add_module_score`, `cell_cycle_scoring`,
`hto_demux`, `multiseq_demux`, `calc_perturb_sig`, `run_mixscape`, `mixscape_lda`,
`build_niche_assay`, `project_data`, `regroup_idents`, and the object's own
`rename_idents`, `stash_ident`, `reorder_ident`, `add_meta_data`). Rebinding
is harmless there but is not the idiom — call for effect everywhere except the
list above.

Functions that compute a *result* return it: `find_markers`,
`find_all_markers`, `find_conserved_markers`, `aggregate_expression`,
`average_expression`, `transfer_data`, `find_spatially_variable_features`,
`composition_test`, `top_features`, `hvf_info`, and every plotting function
(→ `matplotlib.figure.Figure`). `map_query`, `leverage_score` and `jack_straw`
do both: they return a result and store it on the object.

**2. `dims` is 0-based.** `range(10)` here is `1:10` in R, on purpose. So are a
`Neighbor`'s indices. Where one PC is named by its number, truecell counts from 1
as Seurat does: `dims=[1, 2]` is PCs 1 and 2 in `dim_heatmap` and
`viz_dim_loadings`, which refuse a 0, and so is `dim=` in `top_features` and
`top_cells`.

**3. Matrices are features × cells** — genes as rows, same as Seurat, transposed
relative to AnnData/scanpy. `create_truecell_object(counts, ...)` expects
genes × cells.

**4. Expression lives in named layers**, not attributes: `counts` (raw),
`data` (log-normalized), `scale.data` (z-scored). Read them with
`obj.get_assay().layer_data("data")`. A function whose layer is missing stops and
names it; it does not read another. So `run_pca` needs `scale_data` first, and
variable features or `features=`. Only `vln_plot`, `dot_plot` and
`image_feature_plot` fall back, with a warning.

**5. Names are snake_case ports of Seurat's**: `FindMarkers` → `find_markers`,
`RunPCA` → `run_pca`, `nn.method` → `nn_method`. Parameters that collide with
Python keywords get a trailing underscore (`lambda_`, `type_`).

**6. The generics are not top-level.** `cells`, `features`, `idents`,
`fetch_data`, `layer_data`, `layers`, `split_layers`, `join_layers`,
`embeddings`, `loadings`, `stdev`, `variable_features`, `which_cells`,
`rename_idents` and the rest live in `truecell.generics`:

```python
import truecell
truecell.generics.features(pbmc)     # correct
truecell.features(pbmc)              # AttributeError
```

Same for the loaders: `from truecell.io import read_10x`,
`from truecell.datasets import pbmc3k`, `from truecell.compat.anndata import as_anndata`.
The API reference's generics and loader pages show these module paths.

## The canonical pipeline

```python
import truecell
from truecell.datasets import pbmc3k

counts, genes, cells = pbmc3k()            # caches to ~/.truecell_data/ (~24 MB)
pbmc = truecell.create_truecell_object(
    counts=counts, feature_names=genes, cell_names=cells,
    project="pbmc3k", min_cells=3, min_features=200,
)

# QC
truecell.percentage_feature_set(pbmc, pattern=r"^MT-", col_name="percent.mt")
md = pbmc.meta_data
keep = (md["nFeature_RNA"] > 200) & (md["nFeature_RNA"] < 2500) & (md["percent.mt"] < 5)
pbmc = pbmc.subset(cells=list(md.index[keep]))     # subset RETURNS a new object

# Normalize → select → scale
truecell.normalize_data(pbmc, normalization_method="LogNormalize", scale_factor=10000)
truecell.find_variable_features(pbmc, selection_method="vst", nfeatures=2000)
truecell.scale_data(pbmc)                    # defaults to the variable features

# Reduce → graph → cluster → embed
truecell.run_pca(pbmc, n_pcs=50)
truecell.find_neighbors(pbmc, dims=range(10), k_param=20)   # writes RNA_nn, RNA_snn
truecell.find_clusters(pbmc, resolution=0.5)                # writes seurat_clusters + idents
truecell.run_umap(pbmc, dims=range(10), seed=42)

# Markers
markers = truecell.find_all_markers(pbmc, only_pos=True, min_pct=0.25, logfc_threshold=0.25)

fig = truecell.dim_plot(pbmc, reduction="umap", label=True)
fig.savefig("umap.png", dpi=150, bbox_inches="tight")
```

Where results land: `pbmc.meta_data` (per-cell columns), `pbmc.reductions`
(`"pca"`, `"umap"`), `pbmc.graphs` (`"RNA_nn"`, `"RNA_snn"`), `pbmc.idents`,
`pbmc.commands` (the audit log), `pbmc.misc` (stashed fit details).

## Which skill to load

| Task | Skill |
|---|---|
| Standard scRNA-seq run, QC thresholds, how many PCs, resolution choice | `truecell-workflow` |
| Marker genes, the nine DE tests, pseudobulk, conserved markers | `truecell-differential-expression` |
| Batch correction (Harmony/CCA/RPCA), label transfer, reference mapping | `truecell-integration` |
| CITE-seq / WNN, cell hashing demultiplexing, pooled CRISPR (Mixscape) | `truecell-multimodal` |
| Xenium / Visium / CosMx / MERSCOPE, niches, spatially variable features | `truecell-spatial` |
| Datasets too big for RAM — leverage sketching, on-disk `LazyMatrix` | `truecell-at-scale` |
| Any figure | `truecell-plotting` |
| Porting existing R Seurat code, or comparing the two tools' output | `truecell-from-seurat` |
| Contributing to truecell itself — tests, lint, docs, fidelity method, release | `truecell-dev` |

## Bundled reference

- [`reference/api-map.md`](reference/api-map.md) — every public function with its
  real signature and its Seurat equivalent. Read this before guessing a parameter name.
- [`reference/object-model.md`](reference/object-model.md) — the `Truecell` /
  `Assay5` / `DimReduc` / `Graph` containers, the generics, subsetting, layers,
  AnnData interop.

## When it crashes

A segmentation fault, or a Jupyter kernel that dies, is compiled code failing.
The one reported so far was in `run_umap`, which runs numba code on parallel
threads. Rerun the script with `python -X faulthandler` to get the Python line,
and put `truecell.show_versions()`'s output in the report. It records numba's
threading layer and the OpenMP runtimes loaded, and warns about known causes.
The workaround to try first is `NUMBA_THREADING_LAYER=workqueue`, set before
anything imports numba. Details: <https://genomicai.github.io/truecell/troubleshooting/>.

## Known, deliberate differences from Seurat

Not bugs; do not "fix" them, and do not report them as regressions. (Differences that
*are* open defects have a list of their own:
<https://genomicai.github.io/truecell/fidelity/#known-differences>.)

- **Seurat's own clustering depends on the processor when edge weights tie exactly.**
  `find_clusters` is Seurat's optimiser and gives its labels on the same graph, but
  Seurat built for arm64 fuses a multiply-add that flips near-tied moves; truecell
  follows the x86_64 build. PBMC 3k's SNN graph is unaffected.
- **Variable-feature selection ties at the boundary.** 1,999 of 2,000 genes
  shared on PBMC 3k; the other is an exact tie at rank 2,000 (HEMGN and GINS2
  have identical counts), broken by R at its last bit.
- **UMAP, t-SNE and Harmony start from their own random numbers.** Where Seurat
  itself calls `sample()`, truecell draws what Seurat 6.0.1 draws with the same seed:
  `add_module_score`, `cell_cycle_scoring`, `jack_straw`, `sctransform`,
  `leverage_score`, `sketch_data` and `max_cells_per_ident`.
- **truecell's neighbour search is exact; Seurat's default `annoy` is approximate.**
  When comparing, pass `nn.method = "rann"` on the R side.

Full evidence, with the numbers: <https://genomicai.github.io/truecell/fidelity/>.
