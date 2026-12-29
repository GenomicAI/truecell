<!-- The image URLs are absolute on purpose. This file is also the PyPI long
     description, where it is rendered on its own and a relative path resolves
     against pypi.org rather than against the repository. The lockup is a card
     with its own cream ground, not a light/dark `<picture>` pair: the
     `prefers-color-scheme` a `<picture>` follows is the browser's, not GitHub's
     theme, so a light GitHub page could be handed the cream-ink lockup, and
     PyPI drops `<picture>` anyway. -->
<p align="center">
  <img src="https://raw.githubusercontent.com/GenomicAI/truecell/main/docs/assets/logo/truecell-lockup-card-1200.png"
       alt="truecell" width="420">
</p>

# Truecell — Python Single-Cell Genomics Toolkit

[![PyPI](https://img.shields.io/pypi/v/truecell.svg)](https://pypi.org/project/truecell/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Docs](https://img.shields.io/badge/docs-genomicai.github.io%2Ftruecell-17423a.svg)](https://genomicai.github.io/truecell/)

📖 **[Documentation](https://genomicai.github.io/truecell/)** — API reference, all
twenty tutorials, and [how the port is checked against R
Seurat](https://genomicai.github.io/truecell/fidelity/).

📄 **Citing Truecell?** See [Citation](#citation): the paper is in *Frontiers in
Bioinformatics* ([doi:10.3389/fbinf.2026.1966114](https://doi.org/10.3389/fbinf.2026.1966114)).

**Truecell** is a Python port of the [Seurat](https://satijalab.org/seurat/) single-cell RNA-seq
analysis framework, implementing Seurat's core data structures, preprocessing pipeline,
dimensionality reduction, clustering, and marker detection — entirely in Python.

> The package is spiritually and algorithmically faithful to Seurat v5 while providing a
> pure-Python, pip-installable alternative that integrates naturally with NumPy, SciPy,
> and AnnData ecosystems.

<p align="center">
  <a href="https://www.youtube.com/watch?v=WI945GTG0CY">
    <img src="https://img.youtube.com/vi/WI945GTG0CY/maxresdefault.jpg"
         alt="Watch the video: Can an AI agent run your single-cell analysis? Truecell, Seurat in Python"
         width="560">
  </a>
  <br>
  🎬 <a href="https://www.youtube.com/watch?v=WI945GTG0CY">Watch the video</a> —
  <em>Can an AI agent run your single-cell analysis? Truecell, Seurat in Python</em>
  (<a href="https://www.youtube.com/@GenomicAI">Genomic AI</a> on YouTube)
</p>

---

## Features

- **Truecell object** — mirrors the R `Seurat` S4 class with `__slots__`-based Python classes
- **Assay5** — sparse-matrix-backed multi-layer assay (counts, data, scale.data)
- **Object slimming** — `diet_truecell` (Seurat's `DietSeurat`) strips an object to chosen assays, layers, features, reductions and graphs for saving or sharing. Returns a new object and leaves the input alone, sharing the surviving layers rather than copying them. **Note that `dimreducs` and `graphs` are keep-lists — calling it with no arguments removes every reduction and graph**, which is Seurat's behaviour too; name what you want kept
- **Preprocessing** — `normalize_data`, `find_variable_features` (VST), `scale_data`, `percentage_feature_set`
- **SCTransform** — `sctransform` (regularized negative-binomial Pearson residuals; `vst_flavor="v2"` by default, as Seurat 5, or `"v1"` for the 2019 model)
- **Multi-sample SCT** — `prep_sct_find_markers` (Seurat's `PrepSCTFindMarkers`). SCTransform corrects each object's counts to *its own* median sequencing depth, so merging two SCTransformed objects leaves the halves on different scales and a fold change across the merge partly measures how deeply each batch was sequenced. Run it once after the merge, before any `find_markers` on the SCT assay; it re-corrects every cell to the minimum median UMI across the models and is a no-op on a single-model object. Given Seurat 5.5.1's own fitted models, **0 of 13,953,800 entries differ**. It changes nothing when every model already has the minimum depth, as in Seurat 6.0.1
- **Signature scoring** — `add_module_score`, `cell_cycle_scoring` (S/G2M + Phase)
- **Dimensionality reduction** — `run_pca`, `run_spca` (supervised, off a cell graph), `run_ica`, `run_tsne`, `glm_pca` (Poisson or negative binomial, straight on counts)
- **Batch correction / integration** — `run_harmony` (via harmonypy), CCA/RPCA anchors (`find_integration_anchors` + `integrate_data`), and the `integrate_layers` dispatcher (`method="harmony"|"cca"|"rpca"`), onto one reference batch or several
- **Reference mapping** — `find_transfer_anchors` (project a query into a reference, on log-normalised data or SCTransform residuals; `pcaproject`, into the reference's stored PCA if asked, or `cca`) + `transfer_data` (annotate the query with one or several sets of reference labels, or impute reference expression onto it); `map_query` corrects the query's projection across the anchors and places it in the reference's own UMAP in one call (`project_umap` places it without the correction)
- **Scale (sketching)** — `sketch_data` draws a leverage-weighted subset of a huge dataset (rare states kept, not lost), `leverage_score` computes the per-cell scores via a CountSketch (no full SVD), and `project_data` extends the sketch's PCA/UMAP/labels back to every cell
- **Scale (lazy on-disk matrices)** — `LazyMatrix` keeps a matrix out-of-core as memory-mapped compressed-sparse-column arrays (BPCells-style); `write_lazy_matrix` / `open_lazy_matrix` persist and map it, a slice reads only the touched cells off disk, `col_blocks` streams a million cells at bounded RAM, and it drops straight into an `Assay5` layer — no new dependency
- **Cell hashing (demultiplexing)** — `hto_demux` (Seurat's `HTODemux`) demultiplexes pooled samples from hashtag counts: CLR normalize → cluster into `k = n_hashtags + 1` groups (`kfunc="clara"`, Seurat's k-medoids, or `"kmeans"`) → per-hashtag negative-binomial background threshold → singlet / doublet / negative calls, written to `meta_data` (`HTO_maxID`, `HTO_classification`, …) plus a `hash.ID` identity. `multiseq_demux` (Seurat's `MULTIseqDemux`) is the MULTI-seq alternative — a Gaussian-KDE quantile threshold per barcode, with an `autothresh` sweep — writing `MULTI_ID` / `MULTI_classification`
- **Pooled CRISPR screens (Mixscape)** — `calc_perturb_sig` (Seurat's `CalcPerturbSig`) subtracts each cell's nearest non-targeting controls to isolate its perturbation signature, then `run_mixscape` (Seurat's `RunMixscape`) separates true knockouts from non-perturbed escapers per guide — gene-vs-NT DE, then an iterative 2-component normal mixture over the perturbation score, its non-perturbed component pinned at the NT cells as Seurat's `normalmixEM` pins it — writing `mixscape_class` (`"<gene> KO"` / `NP` / `NT`, also the identity), `mixscape_class.global`, and `mixscape_class_p_ko`. `mixscape_lda` (Seurat's `MixscapeLDA`) adds the supervised map on which each guide population forms its own cloud — per-guide DE-gene PCA subspaces, every cell projected onto each, then one linear discriminant analysis over the concatenation → an `lda` reduction plus `lda_assignments` / `LDAP_<class>`. Two diagnostics complete the workflow: `plot_perturb_score` (Seurat's `PlotPerturbScore`) overlays the NT control density against one guide's own along the perturbation score — the axis mixscape actually splits on, bimodal when the guide has a real effect — and `mixscape_heatmap` (Seurat's `MixscapeHeatmap`) shows the DE genes underneath it with every cell ordered by its knockout probability
- **Nearest-neighbour graph** — `find_neighbors` (KNN + SNN). `return_neighbor=True` (Seurat's `return.neighbor`) stores the raw KNN — indices *and* distances — as a `Neighbor` under `<assay>.nn` instead of building graphs, and `compute_snn` controls the SNN independently. On pbmc3k **all 54,000 of Seurat 5.5.1's neighbour indices match**, distances to 1.1e-13; 6.0.1 gives the same Euclidean distances
- **Multimodal WNN** — `find_multi_modal_neighbors` (full two-stage port: per-cell RNA/protein weights via exponential kernel + softmax, then a joint neighbour search building the `wknn`/`wsnn` graphs)
- **Clustering** — `find_clusters` runs Seurat's own modularity optimiser (Louvain, Louvain with multilevel refinement, smart local moving), translated from its C++ with the same restarts and random stream, so the same graph gives Seurat's partition label for label; Leiden via leidenalg, one run as in Seurat or the best of `n_start`
- **UMAP** — `run_umap` (via umap-learn; embeds a reduction or a precomputed graph)
- **PC significance** — `jack_straw`, `score_jackstraw` (JackStraw permutation test)
- **Differential expression** — `find_markers`, `find_all_markers` and `find_conserved_markers` (cross-condition, with Seurat's combined p-value), with **all nine** of Seurat's tests: `wilcox` (tie-corrected, the default), `t`, `bimod`, `LR`, `negbinom`, `poisson`, `mast` hurdle, `deseq2`, and `roc`. Eight of them — every p-value test — reproduce Seurat's top 50 genes exactly on PBMC 3k, and `roc` agrees within Seurat's own 3-dp AUC rounding. `deseq2` is Seurat's `DESeq2DETest`, every cell a replicate, and `sample_col` makes it a pseudobulk test. `poisson` and `negbinom` are Seurat's two `GLMDETest` families and both run on the **counts** layer — prefer `negbinom`, since fixing the dispersion at 1 makes `poisson` anti-conservative on overdispersed UMI counts
- **Pseudobulk** — `aggregate_expression` (sum counts per group → matrix or one-cell-per-group object), pseudobulk DESeq2 via `find_markers(test_use="deseq2", sample_col=...)`
- **Plotting** — `dim_plot`, `feature_plot`, `vln_plot`, `dot_plot`, `elbow_plot`, `do_heatmap`, `dim_heatmap`, `feature_scatter`, `variable_feature_plot`, `ridge_plot`, `plot_perturb_score`, `mixscape_heatmap` (matplotlib/seaborn)
- **AnnData interoperability** — `truecell.compat.anndata.as_anndata` and `from_anndata`, with spatial coordinates, FOVs and Visium images in the layout Scanpy and Squidpy read, plus recipes for SpatialData ([AnnData, Scanpy and SpatialData](https://genomicai.github.io/truecell/interop/))
- **Spatial (Xenium / Visium / CosMx / MERSCOPE)** — `load_xenium`/`load_visium`/`load_cosmx`/`load_merscope`, `get_tissue_coordinates`, `nearest_neighbor_distance`, `local_neighborhood`, `build_niche_assay`, `find_spatially_variable_features` (Moran's I + mark variogram), `composition_test`, `image_dim_plot`, `image_feature_plot`
- **Visium tissue images** — `load_visium` reads the H&E PNG + `scalefactors_json.json` into a `VisiumV2` image (Seurat v5's class): `get_image()`, `scale_factors`, `radius()`, `scale_coordinates()`; `spatial_dim_plot` / `spatial_feature_plot` draw spots over that image at their true diameter
- **PBMC 3k tutorial** — end-to-end validated against the official Seurat tutorial
- **PBMC 8k advanced tutorial** — larger dataset + T/NK subclustering workflow
- **CITE-seq multimodal tutorial** — RNA + surface protein (ADT) with CLR normalization and WNN joint clustering
- **Cell-hashing tutorial** — `hto_demux` + `multiseq_demux` demultiplexing, 99.81% call-concordant with R Seurat's `HTODemux` and 100% with its `MULTIseqDemux`
- **Mixscape tutorial** — pooled-CRISPR `calc_perturb_sig` + `run_mixscape` + `mixscape_lda`, the same call as R Seurat for all 20,729 cells of the THP-1 ECCITE-seq screen
- **Integration tutorial** — `run_harmony` / `integrate_layers` on the ifnb IFN-β benchmark; batch mixing lands within 0.003 of Seurat's for all three methods (Harmony 0.991, CCA 0.992, RPCA 0.915). The first tutorial to catch real defects: four RPCA-path bugs, all fixed — a crash on unequal batch sizes, a 4× under-integration, `integrate_layers` silently running v4's `IntegrateData` algorithm behind the v5 `IntegrateEmbeddings` API, and sklearn's randomized SVD drifting `run_pca`'s trailing components (RPCA's batch mixing rose from 0.222 to 0.867 as the first two were fixed)
- **Reference mapping tutorial** — `find_transfer_anchors` / `transfer_data` / `map_query` on the panc8 cross-technology benchmark; with exact neighbours for the anchors, as many anchors as R Seurat (2,654) and the same label for 2,393 of 2,394 query cells, both ~98.7% accurate against the held-out cell types; `map_query`'s corrected projection (`ref.pca`) within 1.1e-7 of Seurat 6.0.1's `MapQuery`
- **Cell-cycle & module-score tutorial** — `cell_cycle_scoring` / `add_module_score` on the proliferating THP-1 line; the same phase as R Seurat for every one of 20,729 cells, and the same S, G2M and module scores (Pearson 1.0000), because truecell draws the control genes Seurat draws
- **Xenium spatial tutorial** — spatial neighbourhood/niche analysis, verified to 8 s.f. against R Seurat

---

## Installation

Truecell is published on [PyPI](https://pypi.org/project/truecell/) — `pip install truecell` just works.

**Requires Python 3.12 or newer**, and CI tests 3.12, 3.13 and 3.14. The floor follows
[SPEC 0](https://scientific-python.org/specs/spec-0000/), the support window
numpy, scipy, pandas and scikit-learn themselves keep — three years past each
Python release — rather than CPython's longer EOL calendar. On 3.10 or 3.11,
`pip` resolves to **0.2.0**, the last release that declared `>=3.10`.

Python 3.14 needs [`harmonypy`](https://pypi.org/project/harmonypy/) 2.1.0 or
newer, the first release with cp314 wheels; `truecell[integration]` asks for it
there. Python 3.15 is not tested yet: `h5py` and `harmonypy` have no 3.15 wheels.

If truecell crashes (a segmentation fault, or a Jupyter kernel that dies), the
[Troubleshooting](https://genomicai.github.io/truecell/troubleshooting/) page covers
the known causes, and `truecell.show_versions()` prints what a bug report needs.

For an install that does not change when numpy or pandas release, pin a release
to the versions it was tested with, from 2.1.0 on
([why and how](https://genomicai.github.io/truecell/installation/#an-install-that-does-not-change)):

```bash
pip install "truecell[analysis]==X.Y.Z" \
    -c https://raw.githubusercontent.com/GenomicAI/truecell/vX.Y.Z/constraints.txt
```

> **Releases and `main`.** [PyPI](https://pypi.org/project/truecell/) has the
> latest release, and this README follows `main`.
> [`CHANGELOG.md`](https://github.com/GenomicAI/truecell/blob/main/CHANGELOG.md)
> says what shipped in each release, and lists what is on `main` only under
> **Unreleased**.

### From PyPI — the released core

```bash
pip install truecell                 # core: object model, preprocessing, PCA, markers
pip install "truecell[analysis]"     # + clustering, UMAP, plotting (matplotlib/seaborn)
pip install "truecell[anndata]"      # + AnnData interoperability
pip install "truecell[integration]"  # + Harmony batch correction (harmonypy)
pip install "truecell[deseq2]"       # + find_markers(test_use="deseq2") (pydeseq2)
pip install "truecell[all]"          # everything (all of the above + dev/test and docs tooling)
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
uv pip install "truecell[analysis]"
```

### From source — everything above

```bash
git clone https://github.com/GenomicAI/truecell.git
cd truecell
uv sync --all-extras --locked   # editable install + tests/linting, at uv.lock's versions
source .venv/bin/activate       # Windows: .venv\Scripts\activate
```

`--locked` installs the versions CI tests and the tutorial figures were drawn
with; resolving fresh can give a different scientific stack.

With `pip` instead of `uv`:

```bash
git clone https://github.com/GenomicAI/truecell.git
cd truecell
pip install -e ".[analysis]"
```
---

## Quick Start

```python
import scipy.sparse as sp
import numpy as np
from truecell import create_truecell_object

# Create a Truecell object from a counts matrix
counts = sp.random(2000, 500, density=0.2, format="csc")
sobj = create_truecell_object(counts, project="my_project", min_cells=3, min_features=200)
print(sobj)
# Truecell object — my_project
#   500 cells × 2000 features
#   Active assay: 'RNA'
#   Reductions: []
#   Version: 5.4.0

# Access metadata
print(sobj.meta_data.head())
```

---

## Tutorials

Twenty end-to-end tutorials — from basic guided clustering through multimodal
CITE-seq, cell-hashing demultiplexing, pooled-CRISPR Mixscape, batch integration,
reference mapping, cell-cycle scoring, PC-significance testing, leverage-score
sketching and the object model itself to Xenium spatial — each pairing R Seurat
code side-by-side with the Python Truecell equivalent.
See **[`tutorials/README.md`](https://github.com/GenomicAI/truecell/blob/main/tutorials/README.md)** for the full index.

| # | Tutorial | Dataset | Complexity |
|---|----------|---------|-----------|
| 1 | [PBMC 3k — Guided Clustering](https://github.com/GenomicAI/truecell/blob/main/tutorials/pbmc3k_tutorial.md) | 3k PBMCs · 10x Genomics | Beginner |
| 2 | [PBMC 8k — Advanced Subclustering](https://github.com/GenomicAI/truecell/blob/main/tutorials/advanced_pbmc8k_subclustering.md) | 8k PBMCs · GRCh38 | Intermediate |
| 3 | [CBMC CITE-seq — Multimodal](https://github.com/GenomicAI/truecell/blob/main/tutorials/multimodal_citeseq.md) | 8,600 CBMCs · RNA + 13 proteins | Advanced |
| 4 | [PBMC 3k — SCTransform](https://github.com/GenomicAI/truecell/blob/main/tutorials/sctransform_vignette.md) | 3k PBMCs · 10x Genomics | Advanced |
| 5 | [Xenium — Spatial (R vs Python)](https://github.com/GenomicAI/truecell/blob/main/tutorials/xenium_spatial_tutorial.md) | 36k cells · 10x Xenium mouse brain | Spatial |
| 6 | [Cell Hashing — Demultiplexing](https://github.com/GenomicAI/truecell/blob/main/tutorials/hashing_vignette.md) | 39,842 cells · 8 HTOs · GSE108313 | Advanced |
| 7 | [Mixscape — Pooled CRISPR Screen](https://github.com/GenomicAI/truecell/blob/main/tutorials/mixscape_vignette.md) | 20,729 cells · 25 guides · GSE153056 | Advanced |
| 8 | [Batch Integration — Harmony/CCA/RPCA](https://github.com/GenomicAI/truecell/blob/main/tutorials/integration_vignette.md) | 13,999 cells · CTRL/STIM · ifnb | Advanced |
| 9 | [Reference Mapping — Label Transfer](https://github.com/GenomicAI/truecell/blob/main/tutorials/refmap_vignette.md) | 4,679 cells · celseq2→smartseq2 · panc8 | Advanced |
| 10 | [Cell-cycle & Module Scoring](https://github.com/GenomicAI/truecell/blob/main/tutorials/cellcycle_vignette.md) | 20,729 cells · THP-1 · GSE153056 | Advanced |
| 11 | [Dimensional-Reduction Extras](https://github.com/GenomicAI/truecell/blob/main/tutorials/dimreduc_vignette.md) | 2,700 PBMCs · 10x Genomics | Advanced |
| 12 | [Leverage-Score Sketching](https://github.com/GenomicAI/truecell/blob/main/tutorials/sketch_vignette.md) | 13,999 cells · CTRL/STIM · ifnb | Advanced |
| 13 | [The Object Model Itself](https://github.com/GenomicAI/truecell/blob/main/tutorials/objects_vignette.md) | 2,700 PBMCs · 10x Genomics | Advanced |
| 14 | [Spatial Statistics & the Spatial Container](https://github.com/GenomicAI/truecell/blob/main/tutorials/svf_vignette.md) | 36,602 cells · 10x Xenium mouse brain | Advanced |
| 15 | [The Differential-Expression Test Suite](https://github.com/GenomicAI/truecell/blob/main/tutorials/de_vignette.md) | 2,700 PBMCs · 10x Genomics | Advanced |
| 16 | [Out of Core — `LazyMatrix` vs BPCells](https://github.com/GenomicAI/truecell/blob/main/tutorials/lazy_vignette.md) | 2,700 PBMCs · 10x Genomics | Advanced |
| 17 | [Visium — the Spatial Container](https://github.com/GenomicAI/truecell/blob/main/tutorials/visium_vignette.md) | 2,695 spots · 10x mouse brain | Spatial |
| 18 | [Anchor Internals — CCA & RPCA](https://github.com/GenomicAI/truecell/blob/main/tutorials/anchors_vignette.md) | 2,400 cells · ifnb | Advanced |
| 19 | [Several Samples with SCTransform — Counts to Markers](https://github.com/GenomicAI/truecell/blob/main/tutorials/sct_integration_vignette.md) | 13,999 cells · CTRL/STIM · ifnb | Intermediate |
| 20 | [Mapping onto an SCT-Integrated Reference](https://github.com/GenomicAI/truecell/blob/main/tutorials/sct_reference_vignette.md) | 6,321 cells · 3 technologies→smartseq2 · panc8 | Advanced |

Not a fidelity check, but a template for your own data: the
[end-to-end example](https://github.com/GenomicAI/truecell/blob/main/tutorials/run_scrna_pipeline.md)
takes a 10x folder, an `.h5ad` file or the built-in PBMC 3k and writes cell
metadata, marker tables, plots and a `summary.json`.

Each line below runs a tutorial's Python side. The R side, and the `--report`
step that compares the two, are in each tutorial's section of
[`tutorials/README.md`](https://github.com/GenomicAI/truecell/blob/main/tutorials/README.md).

```bash
# Tutorial 1 — PBMC 3k
python tutorials/pbmc3k_tutorial.py && python tutorials/generate_plots.py

# Tutorial 2 — PBMC 8k subclustering
python tutorials/pbmc8k_subclustering_tutorial.py && python tutorials/generate_advanced_plots.py

# Tutorial 3 — CITE-seq multimodal
python tutorials/cbmc_citeseq_tutorial.py && python tutorials/generate_multimodal_plots.py

# Tutorial 4 — SCTransform
python tutorials/pbmc3k_sctransform_tutorial.py && python tutorials/generate_sctransform_plots.py

# Tutorial 5 — Xenium spatial (auto-downloads ~20 MB)
python tutorials/generate_spatial_plots.py

# Tutorial 6 — Cell hashing demultiplexing (auto-downloads ~34 MB)
python tutorials/pbmc_hashing_tutorial.py && python tutorials/generate_hashing_plots.py

# Tutorial 7 — Mixscape pooled-CRISPR screen (auto-downloads ~66 MB)
python tutorials/thp1_mixscape_tutorial.py && python tutorials/generate_mixscape_plots.py

# Tutorial 8 — Batch integration (needs a one-time `Rscript tutorials/export_seuratdata.R ifnb`)
python tutorials/ifnb_integration_tutorial.py && python tutorials/generate_integration_plots.py

# Tutorial 9 — Reference mapping (needs a one-time `Rscript tutorials/export_seuratdata.R panc8`)
python tutorials/panc8_reference_mapping_tutorial.py && python tutorials/generate_refmap_plots.py

# Tutorial 10 — Cell-cycle & module scoring (downloads ~66 MB, shared with Mixscape)
python tutorials/thp1_cellcycle_tutorial.py && python tutorials/generate_cellcycle_plots.py

# Tutorial 11 — Dimensional-reduction extras (downloads ~8 MB)
python tutorials/pbmc3k_dimreduc_tutorial.py && python tutorials/generate_dimreduc_plots.py

# Tutorial 12 — Leverage-score sketching (needs the one-time ifnb export, as Tutorial 8)
python tutorials/ifnb_sketch_tutorial.py && python tutorials/generate_sketch_plots.py

# Tutorial 13 — The object model (downloads ~24 MB, shared with Tutorial 1)
python tutorials/pbmc3k_objects_tutorial.py && python tutorials/generate_objects_plots.py

# Tutorial 14 — Spatial statistics & the container (downloads ~14 MB, shared with Tutorial 5)
python tutorials/xenium_svf_tutorial.py && python tutorials/generate_svf_plots.py

# Tutorial 15 — The DE test suite (downloads ~24 MB, shared with Tutorial 1)
python tutorials/pbmc3k_de_tutorial.py && python tutorials/generate_de_plots.py

# Tutorial 16 — Out of core (downloads ~24 MB, shared with Tutorial 1)
python tutorials/lazy_bpcells_tutorial.py && python tutorials/generate_lazy_plots.py

# Tutorial 17 — Visium (downloads ~64 MB)
python tutorials/visium_tutorial.py && python tutorials/generate_visium_plots.py

# Tutorial 18 — Anchor internals (needs the one-time ifnb export; its figures need the R side)
python tutorials/anchors_tutorial.py

# Runnable application example — counts in, deliverable files out
python tutorials/run_scrna_pipeline.py                                  # built-in PBMC 3k
python tutorials/run_scrna_pipeline.py --input path/to/10x_matrix_dir  # your own 10x data
python tutorials/run_scrna_pipeline.py --input data.h5ad --h5ad       # AnnData in, AnnData out

# Tutorial 19 — Several samples with SCTransform (needs the one-time ifnb export, as Tutorial 8)
python tutorials/ifnb_sct_integration_tutorial.py && python tutorials/generate_sct_integration_plots.py

# Tutorial 20 — Mapping onto an SCT-integrated reference (needs the one-time panc8 export, as Tutorial 9)
python tutorials/panc8_sct_reference_tutorial.py && python tutorials/generate_sct_reference_plots.py
```

---

## API Reference

### Object creation

```python
from truecell import create_truecell_object

pbmc = create_truecell_object(
    counts,               # scipy.sparse, numpy or a DataFrame (genes × cells)
    feature_names=genes,  # a DataFrame names its own genes and cells
    cell_names=cells,
    project="pbmc3k",
    min_cells=3,          # filter genes present in fewer than N cells
    min_features=200,     # filter cells with fewer than N detected genes
)
```

### Preprocessing

```python
from truecell.preprocessing import (
    normalize_data,
    find_variable_features,
    scale_data,
    percentage_feature_set,
)

percentage_feature_set(pbmc, pattern=r"^MT-", col_name="percent.mt")
normalize_data(pbmc, normalization_method="LogNormalize", scale_factor=10000)
find_variable_features(pbmc, selection_method="vst", nfeatures=2000)
scale_data(pbmc)
```

### Dimensionality reduction & clustering

```python
from truecell.reduction import run_pca
from truecell.neighbors import find_neighbors
from truecell.clustering import find_clusters
from truecell.umap import run_umap

run_pca(pbmc, n_pcs=50)
find_neighbors(pbmc, dims=range(10), k_param=20)
find_clusters(pbmc, resolution=0.5)
run_umap(pbmc, dims=range(10))

# Seurat's `return.neighbor`: keep the raw KNN — indices and distances — instead
# of building graphs. Stored as a `Neighbor` under "RNA.nn" (a dot; the graphs
# use an underscore). Indices are 0-based, where R's `Indices()` are 1-based.
find_neighbors(pbmc, dims=range(10), return_neighbor=True)
nn = pbmc.neighbors["RNA.nn"]
nn.indices()      # (cells × k), the cell itself first
nn.distances()    # (cells × k), 0.0 in column 0
```

### Differential expression

```python
from truecell import (
    find_markers, find_all_markers, find_conserved_markers, aggregate_expression,
)

markers = find_markers(pbmc, ident_1="1")          # ident_1=1 works too
all_markers = find_all_markers(pbmc, only_pos=True, logfc_threshold=0.25)

# Any of Seurat's nine tests. `negbinom` and `poisson` are its two GLM families
# and read the counts layer; prefer `negbinom` — holding the dispersion at 1
# makes `poisson` anti-conservative on overdispersed UMI counts.
markers = find_markers(pbmc, ident_1="1", test_use="poisson")
markers = find_markers(pbmc, ident_1="1", test_use="LR", latent_vars=["percent.mt"])

# Markers up in cluster 1 across every condition (one combined p per gene).
conserved = find_conserved_markers(pbmc, ident_1="1", grouping_var="condition")

# Pseudobulk counts summed per (cell type × donor) — input for sample-level DE.
pseudobulk = aggregate_expression(pbmc, group_by=["cell_type", "donor"])

# Pseudobulk DESeq2 between two conditions, one summed profile per donor (needs
# `pip install truecell[deseq2]`). One cell type at a time: over all cells, a change in
# cell proportions looks like a change in expression. The identities must be the two
# conditions. Without sample_col every cell is a replicate, as in Seurat's FindMarkers.
t_cells = pbmc.subset(cells=list(pbmc.meta_data.index[pbmc.meta_data["cell_type"] == "T"]))
t_cells.idents = t_cells.meta_data["condition"]
de = find_markers(t_cells, ident_1="stim", ident_2="ctrl",
                  test_use="deseq2", sample_col="donor")
de = de[de["p_val_adj_bh"] < 0.05]      # Benjamini-Hochberg; p_val_adj is Bonferroni
```

### Multi-sample SCT, and slimming an object

```python
import truecell

# Two samples SCTransformed separately, then merged. Each was corrected to its
# OWN median sequencing depth, so the two halves of the SCT counts layer are on
# different scales — a fold change across the merge would partly measure how
# deeply each batch was sequenced.
merged = ctrl.merge(stim, add_cell_ids=["ctrl", "stim"])
truecell.prep_sct_find_markers(merged)          # once, before any find_markers
de = truecell.find_markers(merged, "0", "1", assay="SCT")

# Slim an object before saving or sharing it. `pbmc` here is the object from the
# blocks above, which already has a `pca` and its two graphs.
#
# NOTE: `dimreducs` and `graphs` are keep-LISTS — with neither named, every
# reduction and graph is dropped (this is Seurat's behaviour too). Name what you
# want to keep, or you will lose your embedding.
slim = truecell.diet_truecell(pbmc, layers="counts", dimreducs="pca")
# -> keeps the counts layer and `pca`; drops data, scale.data and both graphs
```

### Plotting

All plotting functions return a `matplotlib.figure.Figure` — save or display as needed.

```python
from truecell.plotting import (
    dim_plot,            # DimPlot   — cells on UMAP/PCA coloured by ident
    feature_plot,        # FeaturePlot — gene expression on embedding
    vln_plot,            # VlnPlot   — violin plots per cluster
    elbow_plot,          # ElbowPlot — stdev per PC
    feature_scatter,     # FeatureScatter — two features vs each other
    variable_feature_plot, # VariableFeaturePlot — mean-variance HVG plot
    dim_heatmap,         # DimHeatmap — top loading genes per PC
    do_heatmap,          # DoHeatmap  — expression heatmap sorted by cluster
    ridge_plot,          # RidgePlot  — ridgeline plots per cluster
)

# Quick examples
fig = dim_plot(pbmc, reduction="umap", label=True)
fig = feature_plot(pbmc, ["LYZ", "MS4A1", "NKG7"], reduction="umap", ncol=3)
fig = vln_plot(pbmc, ["LYZ", "CD3D", "PPBP"], group_by=None)
fig = elbow_plot(pbmc, ndims=20)
fig = do_heatmap(pbmc, top_marker_genes)   # draws scale.data: genes not scaled are left out, with a warning
fig.savefig("output.png", dpi=150, bbox_inches="tight")
```

| Truecell function | R Seurat equivalent |
|-----------------|---------------------|
| `dim_plot` | `DimPlot` |
| `feature_plot` | `FeaturePlot` |
| `vln_plot` | `VlnPlot` |
| `dot_plot` | `DotPlot` |
| `elbow_plot` | `ElbowPlot` |
| `feature_scatter` | `FeatureScatter` |
| `variable_feature_plot` | `VariableFeaturePlot` |
| `dim_heatmap` | `DimHeatmap` |
| `do_heatmap` | `DoHeatmap` |
| `ridge_plot` | `RidgePlot` |

---

## Data Structures

```
Truecell
├── assays: dict[str, Assay5]
│   └── "RNA"
│       ├── layers["counts"]    # raw integer counts (genes × cells)
│       ├── layers["data"]      # log-normalized (genes × cells)
│       └── layers["scale.data"] # z-scored (genes × cells)
├── meta_data: pd.DataFrame     # per-cell metadata
├── reductions: dict
│   ├── "pca": DimReduc         # PCA embeddings + loadings
│   └── "umap": DimReduc        # UMAP embeddings
├── graphs: dict
│   ├── "RNA_nn": Graph         # KNN graph
│   └── "RNA_snn": Graph        # SNN graph
└── commands: list[TruecellCommand]  # audit log
```

---

## Roadmap

See **[`ROADMAP.md`](https://github.com/GenomicAI/truecell/blob/main/ROADMAP.md)** for what comes
next, and **[`CHANGELOG.md`](https://github.com/GenomicAI/truecell/blob/main/CHANGELOG.md)**
for what has actually shipped. The milestones below are finished. They are planning labels,
not release versions: the last of them was released in 0.9.0, and the current release is
**3.0.0**. Their notes and measurements are in the
[roadmap history](https://genomicai.github.io/truecell/roadmap-history/). Milestones:

| Milestone | Focus |
|-----------|-------|
| v0.2.0 | Batch correction — Harmony, CCA/RPCA anchors, `IntegrateLayers` dispatcher ✅ *(released in 0.2.0)* |
| v0.3.0 | Reference mapping — `FindTransferAnchors`, `TransferData`, `MapQuery`/`ProjectUMAP` ✅ *(released in 0.9.0)* |
| v0.4.0 | Multimodal WNN — `FindMultiModalNeighbors`, joint UMAP/clustering ✅ *(released in 0.9.0 — see Tutorial 3)* |
| v0.5.0 | Additional reductions — t-SNE, ICA, `run_spca`, `glm_pca` (Poisson + negative binomial) ✅ *(released in 0.9.0)* |
| v0.6.0 | Pseudobulk & advanced DE — `AggregateExpression`, `FindConservedMarkers`, DESeq2 (`test_use="deseq2"`), MAST (`test_use="mast"`), bimod (`test_use="bimod"`) ✅ *(released in 0.9.0)* |
| v0.7.0 | Spatial — Xenium/Visium/CosMx/MERSCOPE loaders, niche/neighbourhood analysis, `find_spatially_variable_features` (Moran's I + markvariogram), `image_*` plots, `VisiumV2` tissue images, `spatial_*` H&E plots ✅ *(released in 0.9.0 — see Tutorial 5)* |
| v0.8.0 | Scale — `SketchData`/`ProjectData` (leverage-score sketching) ✅; BPCells-style lazy on-disk matrices (`LazyMatrix`) ✅ *(released in 0.9.0)* |
| v0.9.0 | Specialized — `HTODemux` ✅ + `MULTIseqDemux` ✅ (cell hashing); Mixscape ✅ (`CalcPerturbSig` + `RunMixscape` + `MixscapeLDA` + `PlotPerturbScore` + `MixscapeHeatmap`, CRISPR screens) — **released in 0.9.0** |
| v0.10.0 | Infrastructure — PyPI ✅, GitHub Actions CI ✅ (3.12–3.13 matrix, since extended to 3.14, wheel build + clean-install verification, coverage), [`CHANGELOG.md`](https://github.com/GenomicAI/truecell/blob/main/CHANGELOG.md) ✅, `mypy` in CI ✅, the [documentation site](https://genomicai.github.io/truecell/) ✅ |

The releases since then have been about fidelity to Seurat rather than new milestones:

| Release | Focus |
|---------|-------|
| 1.0.0 | The rename from `shanuz` to `truecell`: same code, re-verified |
| 1.1.0 | Plotting parity with Seurat, with fixes to the categorical palette, `vln_plot` and `aggregate_expression`; CI installs from `uv.lock` |
| 1.2.0 | The last unblocked API gaps: all nine `find_markers` tests, `prep_sct_find_markers`, `diet_truecell`, `find_neighbors(return_neighbor=True)` |
| 2.0.0 | Defaults brought to Seurat 5's, and a test that fails on any undocumented difference. A major version because default results change |
| 2.1.0 | Six defects found on a real 46,700-cell colon dataset, `composition_test(sample_col=)`, and a `constraints.txt` with every release |
| 2.2.0 | Python 3.14 support; no result changes on 3.12 or 3.13 |
| 3.0.0 | About 140 issues from a review against Seurat 6.0.1, fixed. A major version because results change and calls that used to fall back silently now stop; see [Upgrading from 2.2.0](https://github.com/GenomicAI/truecell/blob/main/CHANGELOG.md#300---2026-12-24) |

What comes next is in [`ROADMAP.md`](https://github.com/GenomicAI/truecell/blob/main/ROADMAP.md): what to do first, parity with Seurat 6.0.1, then features Seurat does not have.

---

## Running Tests

```bash
uv sync --all-extras --locked
uv run pytest tests/ -q
```

CI runs them on Python 3.12, 3.13 and 3.14.

A further smoke suite runs the tutorials end to end against real data. It is opt-in:
it needs the cached datasets and takes minutes. CI runs the part that needs only
PBMC 3k; the rest runs on a developer's machine before each release:

```bash
TRUECELL_TUTORIAL_SMOKE=1 pytest tests/test_tutorial_smoke.py -v
```

A green unit suite says nothing about the tutorials on its own.

---

## Dependencies

| Package | Purpose |
|---------|---------|
| numpy, scipy, pandas | Core numerics and data frames |
| statsmodels | The `LR` DE test |
| scikit-learn | PCA |
| umap-learn | UMAP embedding |
| numba | Seurat's modularity optimiser (`find_clusters`) |
| python-igraph | Leiden clustering; `find_clusters(optimizer="igraph")` |
| leidenalg | Leiden clustering |
| packaging | Version handling |

---

## Contributing

Truecell welcomes issues and pull requests from people who work with biological or
single-cell data. Please read the
[contributing guide](https://github.com/GenomicAI/truecell/blob/main/CONTRIBUTING.md) first.
Report a security problem
[privately](https://github.com/GenomicAI/truecell/blob/main/SECURITY.md), not in an issue.

## Citation

If you use Truecell in published work, please cite the paper that describes it:

> Ismail N, Amarasoma S, Galeas-Pena M and Glover SC (2026).
> **Truecell reproduces R Seurat's single-cell analysis outputs natively in the Python ecosystem.**
> *Frontiers in Bioinformatics*, 6, 1966114.
> https://doi.org/10.3389/fbinf.2026.1966114

```bibtex
@article{ismail2026truecell,
  author  = {Ismail, Nuzla and Amarasoma, Shanika and Galeas-Pena, Michelle and Glover, Sarah C.},
  title   = {Truecell reproduces {R} {Seurat}'s single-cell analysis outputs natively in the {Python} ecosystem},
  journal = {Frontiers in Bioinformatics},
  volume  = {6},
  pages   = {1966114},
  year    = {2026},
  doi     = {10.3389/fbinf.2026.1966114}
}
```

The article is open access. To cite the exact release you used, add the version from
`truecell.__version__` (or `pip show truecell`). Truecell is a port of Seurat, so please
also cite the Seurat papers listed under [Credits](#credits).

---

## Credits

**Development assistance:** This package was developed with the help of
[Claude](https://claude.ai) (Anthropic's AI assistant) — initially
`claude-sonnet-4-6`, and subsequently `claude-opus-4-8` — which assisted in
porting the R Seurat codebase to Python, implementing the VST algorithm,
degree-2 LOESS, Louvain clustering, the anchor-based integration and transfer
machinery, and validating results against real R Seurat runs.

**Human in the loop.** All development was carried out under strong
human-in-the-loop (HITL) supervision. Every change was directed, reviewed and
accepted by the maintainer; nothing was merged unattended. That review is the
reason the fidelity claims in this repository are worth reading — each one is
pinned to a side-by-side run against R Seurat with the numbers recorded, and
several were sent back and re-derived when the first answer did not hold up.
Where a difference from Seurat remains, it was examined and is documented as
either a deliberate choice or an open question, rather than quietly absorbed.

**Original R Seurat package:**  
The algorithms and data structures in Truecell are direct Python translations of the
R [Seurat](https://satijalab.org/seurat/) package by the Satija Lab.
Please cite the original Seurat papers if you use Truecell in published work:

> Hao Y, Stuart T, Kowalski MH, et al. (2024).
> **Dictionary learning for integrative, multimodal and scalable single-cell analysis.**
> *Nature Biotechnology*, 42, 293–304.
> https://doi.org/10.1038/s41587-023-01767-y

> Hao Y, Hao S, Andersen-Nissen E, et al. (2021).
> **Integrated analysis of multimodal single-cell data.**
> *Cell*, 184(13), 3573–3587.
> https://doi.org/10.1016/j.cell.2021.04.048

> Stuart T, Butler A, Hoffman P, et al. (2019).
> **Comprehensive Integration of Single-Cell Data.**
> *Cell*, 177(7), 1888–1902.
> https://doi.org/10.1016/j.cell.2019.05.031

> Butler A, Hoffman P, Smibert P, Papalexi E, Satija R. (2018).
> **Integrating single-cell transcriptomic data across different conditions, technologies, and species.**
> *Nature Biotechnology*, 36, 411–420.
> https://doi.org/10.1038/nbt.4096

**PBMC 3k dataset:**  
10x Genomics. (2016). *3k PBMCs from a Healthy Donor*.
https://www.10xgenomics.com/resources/datasets/3-k-pb-mcs-from-a-healthy-donor-1-standard-1-1-0

---

## License

MIT License — see [LICENSE](https://github.com/GenomicAI/truecell/blob/main/LICENSE) for details.

This software is an independent reimplementation for educational and research purposes.
It is not affiliated with, endorsed by, or maintained by the Satija Lab or 10x Genomics.
