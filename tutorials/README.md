# Truecell Tutorials

Twenty end-to-end tutorials covering increasingly complex single-cell analysis workflows,
each pairing **R Seurat** code side-by-side with the equivalent **Python Truecell** code.

---

## New here? Start with the notebook

[**A vial of blood, and nobody told you what's in it**](truecell_guided_tour.ipynb) —
a guided tour of the whole package in one runnable notebook.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GenomicAI/truecell/blob/main/tutorials/truecell_guided_tour.ipynb)

It takes an unlabelled 32,738 × 2,700 matrix and ends with a named map of the human
immune system, explaining *why* each step exists rather than only which function to
call: the object model and its layers, QC, normalization, feature selection, PCA,
graph clustering, UMAP, marker detection, annotation, pseudobulk, module scores and
the DE test menu — then a catalogue of everything one PBMC sample cannot demonstrate
(integration, reference mapping, CITE-seq, hashing, Mixscape, spatial, sketching,
out-of-core) and a Seurat → truecell translation table.

**It is committed with its outputs**, so all twelve figures and every printed table
render on GitHub without running anything. Click the badge to get a live copy — it
downloads its own data and needs about 3–5 minutes end to end.

How it differs from the twenty below: this is an **on-ramp**, not a verification.
The tutorials in the table each run the same analysis in R and in Python and report
how far apart the two land; the notebook teaches the workflow and the judgement calls
around it — where QC thresholds come from, why `resolution` has no correct value, why
a UMAP's between-cluster distances mean nothing, and why `find_markers` sorted by
p-value hands you ribosomal genes.

> The notebook is **generated** by [`build_guided_tour.py`](build_guided_tour.py).
> Edit that and regenerate; patching the `.ipynb` directly gets reverted on the next
> build. Its prose quotes numbers the run produces, so re-run and reconcile the text
> if you change the pipeline.

---

## Tutorial Overview

The numbers below were measured on an Apple M5 Pro.
[Which machine the numbers come from](#which-machine-the-numbers-come-from) has the
same runs on Linux x86-64.

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at cb68821, 21 Dec 2026).**
truecell's side was run again at d68daee, after the fixes for #302–#311, against the same
6.0.1 output, and every comparison printed the same numbers.

**`--report` checks these numbers.** Each script declares the range every number has to fall
in (`BANDS`, with the reason for each) and exits with an error when one is outside it or
missing. How many cells, genes or proteins were compared has a range too, so a tool that
loses some fails. The numbers printed without a range are in `NOT_BANDED`, also with the reason.
Tutorials 6 to 13 run the analysis and compare it with R's saved output in one go; for them
`--report` makes that comparison required. For Tutorial 5 the script is
`compare_xenium_anchors.py`.

| # | Tutorial | Dataset | Key Concepts | Seurat 5.5.1 | Seurat 6.0.1 | Complexity |
|---|----------|---------|--------------|--------------|--------------|-----------|
| 1 | [PBMC 3k — Guided Clustering](pbmc3k_tutorial.md) | 3,000 PBMCs · 10x Genomics (2016) | QC · Normalization · HVG/VST · PCA · Louvain · UMAP · Markers. **Compared end to end**, both sides running their own pipeline from the same 10x bytes | same 2,638 barcodes after QC; 1,999/2,000 variable features (the other an exact tie); PCA matched \|r\| **0.9994**; clusters **ARI 0.957** (9 v 9), and **1.000** on Seurat's own variable features; markers on the three clusters whose cells match exactly: **identical gene sets**, to 4.6e-14 | same 2,638 barcodes after QC; 1,999/2,000 variable features (the other an exact tie); PCA matched \|r\| **0.9994**; clusters **ARI 0.957** (9 v 9), and **1.000** on Seurat's own variable features; markers on the three clusters whose cells match exactly: **identical gene sets**, to 4.6e-14 | Beginner |
| 2 | [PBMC 8k — Advanced Subclustering](advanced_pbmc8k_subclustering.md) | 8,400 PBMCs · GRCh38 · 10x Genomics | All of Tutorial 1 + subclustering, hierarchical cell-type gating, T/NK annotation. **Both stages compared by barcode**: both stages match Seurat cell for cell | same 7,475 cells after QC; global clusters **ARI 1.0000**, global PC stdev 4.6e-14; T/NK compartment **Jaccard 1.0000** (all 4,635 cells); subclusters **ARI 1.0000** | same 7,475 cells after QC; global clusters **ARI 1.0000**, global PC stdev 9.1e-14; T/NK compartment **Jaccard 1.0000** (all 4,635 cells); subclusters **ARI 1.0000** | Intermediate |
| 3 | [CBMC CITE-seq — Multimodal](multimodal_citeseq.md) | 8,600 CBMCs · RNA + 13 surface proteins | Multi-assay objects · CLR normalization · Protein feature plots · RNA-protein comparison · WNN joint clustering. **Compared per protein and per cell**. Settled the long-open progenitor question — it was a labelling difference, not a WNN one | CLR to **4.9e-15**; WNN modality weights Pearson **0.9902** over 8,617 shared barcodes; cell-type labels **99.58 %**, and **100 %** with exact neighbours and Seurat's variable genes; 21 v 21 WNN and 16 v 16 RNA clusters | CLR to **4.9e-15**; WNN modality weights Pearson **0.9902** over 8,617 shared barcodes; cell-type labels **99.58 %**, and **100 %** with exact neighbours and Seurat's variable genes; 21 v 21 WNN and 16 v 16 RNA clusters | Advanced |
| 4 | [PBMC 3k — SCTransform](sctransform_vignette.md) | 3,000 PBMCs · 10x Genomics (2016) | Regularized NB normalization · Pearson residuals · `vars.to.regress` · 30-PC workflow · SCT-vs-LogNormalize. The **fitted model is compared per gene** against Seurat's `SCTModel` feature attributes | `detection_rate`/`gmean` to 5.0e-16 · 4.6e-14; theta to 4.5e-11 and intercept to 6.5e-14 relative; the 3,848 non-overdispersed genes the same set; residual variance to 9.8e-12; 3,000/3,000 variable features; clusters 12 v 12 (SCT) and 11 v 11 (LogNormalize) | `detection_rate`/`gmean` to 5.0e-16 · 4.6e-14; theta to 4.5e-11 and intercept to 6.5e-14 relative; the 3,848 non-overdispersed genes the same set; residual variance to 9.8e-12; 3,000/3,000 variable features; clusters 12 v 12 (SCT) and 11 v 11 (LogNormalize) | Advanced |
| 5 | [Xenium — Spatial (R vs Python)](xenium_spatial_tutorial.md) | 36,602 cells · 10x Xenium mouse brain (CTX+HP) | `load_xenium` · `ImageDimPlot`/`ImageFeaturePlot` · nearest-neighbour distance · local density · `BuildNicheAssay` · `composition_test` | every deterministic anchor to **8 s.f.** (largest relative diff among them 3.6e-14); clusters 19 v 20, niches ARI 0.9991 (stochastic) | every deterministic anchor to **8 s.f.** (largest relative diff among them 3.6e-14); clusters 19 v 20, niches ARI 0.9991 (stochastic) | Spatial |
| 6 | [Cell Hashing — Demultiplexing](hashing_vignette.md) | 39,842 cells · 8 HTOs · GSE108313 (human+mouse) | Hashtag assay · CLR (margin 1) · `HTODemux` ↔ `hto_demux` · `MULTIseqDemux` ↔ `multiseq_demux` · cross-species doublet ground truth | `HTODemux` **99.81 %** call-concordant (77 cells differ); `MULTIseqDemux` **100 %** | `HTODemux` **99.81 %** call-concordant (77 cells differ); `MULTIseqDemux` **100 %** | Advanced |
| 7 | [Mixscape — Pooled CRISPR Screen](mixscape_vignette.md) | 20,729 cells · 25 guides + NT · GSE153056 (THP-1 ECCITE-seq) | Perturbation signature (`CalcPerturbSig`) · KO-vs-escaper mixture (`RunMixscape`) · guide-separating LDA (`MixscapeLDA`) · `PlotPerturbScore` / `MixscapeHeatmap` | Mixscape calls **100 %** per cell; LDA 99.99 % (2 cells, where Seurat 5.5.1 and 6.0.1 themselves differ); KO / NP / NT 5,106 / 13,237 / 2,386 in both tools | Mixscape calls **100 %** per cell; LDA **100 %**; KO / NP / NT 5,106 / 13,237 / 2,386 in both tools | Advanced |
| 8 | [Batch Integration — Harmony/CCA/RPCA](integration_vignette.md) | 13,999 cells · CTRL/STIM · ifnb (Kang 2018) | Batch correction (`RunHarmony` ↔ `run_harmony`) · CCA/RPCA anchors (`IntegrateLayers` ↔ `integrate_layers`) · silhouette + cluster-ARI scoring — **caught eight bugs, all fixed** (a crash, an under-integration, and — found chasing what looked like the remaining implementation gap — `IntegrateLayers` silently running the v4 algorithm, a randomized-SVD PC drift in `run_pca`, and four in the neighbour graphs). The last gap standing was the clustering search, not a defect: Seurat's deeper modularity search splits CD14 Mono on batch, and now that `find_clusters` runs Seurat's own optimiser RPCA's clusters include that split | batch mixing truecell / Seurat, within 0.003 for all three: Harmony **0.991** / 0.990, CCA **0.992** / 0.991, RPCA **0.914** / 0.917; cluster ARI with Seurat 0.9755 · 0.9145 · 0.9419 (Harmony · CCA · RPCA); with exact neighbours CCA 0.988, RPCA 0.788 | batch mixing truecell / Seurat, within 0.003 for all three: Harmony **0.991** / 0.991, CCA **0.992** / 0.991, RPCA **0.914** / 0.916; cluster ARI with Seurat 0.9744 · 0.9088 · 0.9484 (Harmony · CCA · RPCA); with exact neighbours CCA and RPCA **1.0000** | Advanced |
| 9 | [Reference Mapping — Label Transfer](refmap_vignette.md) | 4,679 cells · celseq2→smartseq2 · panc8 (Baron 2016) | Cross-technology annotation transfer (`FindTransferAnchors` ↔ `find_transfer_anchors`) · `TransferData` ↔ `transfer_data` · `MapQuery`/`ProjectUMAP` ↔ `map_query`/`project_umap`, with exact neighbours | 2,654 anchors on each side; **2,393 of 2,394** labels the same; accuracy vs ground truth 98.71 % / 98.75 %; `ref.pca` within 8e-2, 2,392 of 2,394 cells placed from the same 30 reference cells (the gap is Seurat 5.5.1 against 6.0.1) | 2,654 anchors on each side; **2,393 of 2,394** labels the same; accuracy vs ground truth 98.71 % / 98.75 %; `ref.pca` within **1.1e-7**, **2,394 of 2,394** cells placed from the same 30 reference cells | Advanced |
| 10 | [Cell-cycle & Module Scoring](cellcycle_vignette.md) | 20,729 cells · THP-1 · GSE153056 (Papalexi 2021) | Gene-program scoring (`AddModuleScore` ↔ `add_module_score`) · cell-cycle phase (`CellCycleScoring` ↔ `cell_cycle_scoring`) · S/G2M scores + discrete phase | `Phase` the same for **100 %** of cells; S / G2M / IFN scores Pearson **1.0000** | `Phase` the same for **100 %** of cells; S / G2M / IFN scores Pearson **1.0000** | Advanced |
| 11 | [Dimensional-Reduction Extras](dimreduc_vignette.md) | 2,700 PBMCs · 10x Genomics (2016) | PC significance (`JackStraw`/`ScoreJackStraw` ↔ `jack_straw`/`score_jackstraw`) · `RunICA` ↔ `run_ica` · `RunTSNE` ↔ `run_tsne` — **caught three JackStraw bugs, all fixed** (a too-tight null, the wrong aggregation test, and a null refit with a different PCA estimator) | JackStraw keeps **14** PCs in both, all 20 scores to 2e-13; ICA matched \|r\| **1.0000**; t-SNE 30-NN shared 0.890 | JackStraw keeps **14** PCs in both, all 20 scores to 2e-13; ICA matched \|r\| **1.0000**; t-SNE 30-NN shared 0.886 | Advanced |
| 12 | [Leverage-Score Sketching](sketch_vignette.md) | 13,999 cells · CTRL/STIM · ifnb (Kang 2018) | Scaling to atlas size (`LeverageScore` ↔ `leverage_score` · `SketchData` ↔ `sketch_data` · `ProjectData` ↔ `project_data`) · both of Seurat's regimes · uniform-sampling control · on-disk `LazyMatrix` — **caught two bugs, both fixed** (full-rank leverage + anchor-based label transfer); a review later found a third, `project_data` scaling with the full data's own means and SDs, also fixed (#205) | exact-regime Spearman **1.000000**; leverage tracks rarity at **−0.918** in both tools; `project_data` **100 %** on R's sketch (94.7 % with each tool's own) | exact-regime Spearman **1.000000**; leverage tracks rarity at **−0.918** in both tools; `project_data` **100 %** on R's sketch (99.7 % with each tool's own); the same 2,000 sketch cells | Advanced |
| 13 | [The Object Model Itself](objects_vignette.md) | 2,700 PBMCs · 10x Genomics (2016) | The **container**, not an algorithm: `Cells`/`Features` · the v5 layered assay (`Layers`/`LayerData`/`split`/`JoinLayers`) · `Key` · `Embeddings`/`Loadings`/`Stdev` · `Graphs` · `FetchData` · `Idents`/`WhichCells`/`RenameIdents`/`subset` · `Command` — **caught eleven bugs, all fixed** (a split/join round trip that silently misordered columns, `FetchData` returning sparse objects instead of numbers, an inert command log) | **91 of 91 anchors match** (the two neighbour-graph anchors closed by PR #55); `RNA_snn` 198,616 edges on both | **91 of 91 anchors match**; `RNA_snn` 198,616 edges on both | Advanced |
| 14 | [Spatial Statistics & the Spatial Container](svf_vignette.md) | 36,602 cells · 248 genes · 10x Xenium mouse brain | The spatial **container** and the one spatial **statistic** never checked against R: `LoadXenium` ↔ `load_xenium` · `CreateFOV`/`CreateCentroids`/`CreateSegmentation` ↔ `create_fov`/`create_centroids`/`create_segmentation` · `GetTissueCoordinates` · `Radius` · `FindSpatiallyVariableFeatures` ↔ `find_spatially_variable_features`, on a slide R cannot hold in memory — **caught three bugs, all fixed** (Moran's I on a kNN graph instead of R's inverse-square weights, centroids with no radius, unclosed polygons) | **39 of 39 anchors match exactly**; Moran's I to **1.6e-14**; 10 / 10 of Seurat's top genes | **39 of 39 anchors match exactly**; Moran's I to **1.6e-14**; 10 / 10 of Seurat's top genes | Advanced |
| 15 | [The Differential-Expression Test Suite](de_vignette.md) | 2,700 PBMCs · 10x Genomics (2016) | All **nine** `find_markers` tests against `FindMarkers` — `wilcox` · `t` · `bimod` · `LR` · `negbinom` · `poisson` · `roc` · `MAST` · `DESeq2` — on a shared cell assignment so no clustering difference can pose as a DE difference; `DESeq2` runs Seurat's per-cell test. **Caught two bugs, both fixed** (Seurat's pseudocount on the group mean instead of the sum, which also changed which genes `logfc_threshold` returned; and a moment-dispersion LRT where Seurat runs an ML-dispersion Wald test) | **all 8** p-value tests reproduce Seurat's top 50 exactly; `avg_log2FC` to **1.8e-15**; `wilcox` p-values to **1.4e-13**, `negbinom` to **1.2e-9**, `mast` to **5.2e-5**; `DESeq2` calls 718 of Seurat's 720 genes | **all 8** p-value tests reproduce Seurat's top 50 exactly; `avg_log2FC` **0** (bit-identical); `wilcox` p-values to **1.4e-13**, `negbinom` to **1.2e-9**, `mast` to **5.2e-5**; `DESeq2` calls 718 of Seurat's 720 genes | Advanced |
| 16 | [Out of Core — `LazyMatrix` vs BPCells](lazy_vignette.md) | 2,700 PBMCs · 10x Genomics (2016) | truecell's on-disk layer against **BPCells**, Seurat's: `write_lazy_matrix`/`open_lazy_matrix` ↔ `write_matrix_dir`/`open_matrix_dir` · streaming `LogNormalize`/`VST`/`ScaleData` ↔ Seurat's `IterableMatrix` methods · `.CalcN` · storage formats. The finding is each tool against *itself*: truecell's on-disk and in-memory paths are **bit-identical**, Seurat's differ by 1.0e-06 and pick a different variable feature. **Caught seven bugs, all fixed** (five functions that densified the whole store — so going on disk *raised* peak memory 4.6× — a constructor that ended laziness before analysis began, and a LOESS whose fit moved 28.8 % under a 1e-15 nudge) | **15 of 15 anchors match** (8 exactly); 1,999/2,000 variable features shared (the other an exact tie); `variance.standardized` to 2.6e-13 | **15 of 15 anchors match** (8 exactly); 1,999/2,000 variable features shared (the other an exact tie); `variance.standardized` to 2.6e-13 | Advanced |
| 17 | [Visium — the Spatial Container](visium_vignette.md) | 2,695 spots · 10x V1_Mouse_Brain_Sagittal_Anterior | The Visium loader and container: `Load10X_Spatial`/`Read10X_Image` ↔ `load_visium` · `VisiumV2` · `ScaleFactors` · `Radius` · `GetTissueCoordinates` · `SpatialDimPlot` ↔ `spatial_dim_plot`. **The first tutorial where Seurat is the one that's wrong**: it stores `spot_diameter_fullres` in the FOV's `radius`, which the slide's fixed 100 µm pitch shows is a diameter. **Caught one truecell bug** (the tissue image came back 255× apart depending on whether matplotlib or Pillow was installed) and **aligned three defaults** to Seurat | **26 of 26 anchors match**, 17 exactly; coordinates to `max\|dx\| = 0`; 2,000/2,000 variable features; PCA stdev to 3.2e-15; `Radius()` on its own `VisiumV2` returns `NULL` | **26 of 26 anchors match**, 17 exactly; coordinates to `max\|dx\| = 0`; 2,000/2,000 variable features; PCA stdev to 7.8e-15; `Radius()` on its own `VisiumV2` returns a value | Spatial |
| 18 | [Anchor Internals — CCA & RPCA](anchors_vignette.md) | 2,400 cells · CTRL/STIM · ifnb (Kang 2018) | Both anchor paths at the level of the anchors and embeddings themselves, not the clustering they produce: v4 `FindIntegrationAnchors` ↔ `find_integration_anchors` · `IntegrateData` ↔ `integrate_data` · `RunCCA` · `ReciprocalProject` · `ScoreAnchors` · `FilterAnchors` · `FindWeights`; v5 `IntegrateLayers` ↔ `integrate_layers` · `IntegrateEmbeddings` — **30/30 PCs** on the v5 embedding, up from 1/30 (86e0df8, 25 Jul 2026, Seurat 5.5.1; not re-measured on 21 Dec), and CCA v4 anchors up from 70.0 %. **Caught eighteen bugs, all fixed** — CCA standardizing vs L2-normalizing, sklearn's randomized SVD drifting reciprocal-PCA's trailing PCs, `integrate_layers` silently running v4's `IntegrateData` behind the v5 `IntegrateEmbeddings` name, and a symmetrized KNN graph plus a missing SNN diagonal | **RPCA 100 % of Seurat's v4 anchors** (654/654, score r 0.99997); CCA v4 anchors **99.9 %** (2,856 of 2,860) | **RPCA 100 % of Seurat's v4 anchors** (654/654, score r 1.00000); CCA v4 anchors **100 %** (2,859 of 2,859) | Advanced |
| 19 | [Several Samples with SCTransform — Counts to Markers](sct_integration_vignette.md) | 13,999 cells · CTRL/STIM · ifnb (Kang 2018) | The whole multi-sample route on one page: `SCTransform` by sample ↔ `sctransform` on split counts · `IntegrateLayers(normalization.method = "SCT")` ↔ `integrate_layers(normalization_method="SCT")` · clusters · `PrepSCTFindMarkers` ↔ `prep_sct_find_markers` · markers, and the response inside one cluster. When to choose it, and why corrected counts are not reads | not run | the same 3,000 variable genes; residuals to 3.1e-13; clusters **ARI 1.0000** before and after integration; the same 30,081 marker rows, fold changes to 8.9e-16 | Intermediate |
| 20 | [Mapping onto an SCT-Integrated Reference](sct_reference_vignette.md) | 6,321 cells · celseq + celseq2 + fluidigmc1→smartseq2 · panc8 | `PrepSCTIntegration` ↔ `prep_sct_integration` · `FindIntegrationAnchors`/`IntegrateData` with `"SCT"` · `FindTransferAnchors(normalization.method = "SCT")` ↔ `find_transfer_anchors(normalization_method="SCT")` · `TransferData`. **The gap that is left is five genes** whose fit R loses to an error | not run | **2,391 of 2,394** labels the same; accuracy 98.37 % / 98.33 %; integration anchors 7,925 / 7,932 | Advanced |

Not in the table because it compares nothing with R: the
[end-to-end example](#end-to-end-example-your-own-data) is a template for
running the same pipeline on your own data.

---

## Quick Start

Clone the repo and install dependencies once, then pick any tutorial script:

```bash
git clone https://github.com/GenomicAI/truecell.git
cd truecell
uv sync --all-extras --locked          # the versions the figures were drawn with
source .venv/bin/activate              # Windows: .venv\Scripts\activate
```

The scripts don't need the editable install. From a checkout of a release's tag
they also run against that release installed from PyPI (add the `deseq2` extra for
the DE tutorial), and CI runs the two PBMC 3k tutorials that way against every
change.

Each tutorial has a **Python script** that runs the analysis and prints validation output,
and a **figure-generation script** that writes plots to a `figures_*/` subfolder.

The datasets download automatically on first run, to `~/.truecell_data/` (about
770 MB with every dataset cached).

### Checking the tutorials still run

Two layers, because the fast one cannot reach everything:

```bash
pytest tests/test_tutorial_marker_tables.py      # fast, no data, runs in CI
TRUECELL_TUTORIAL_SMOKE=1 pytest tests/test_tutorial_smoke.py -v   # real runs, needs the cached data
```

The first covers the presentation helpers with synthetic frames. The second
actually executes each tutorial and takes a few minutes; it is opt-in rather than
"skip when the data is missing", so a skip always means nobody asked for it and
never that it passed. **Run the second before cutting a release** — the unit
suite passing tells you nothing about whether these scripts still work end to end.

### Dataset loaders and the R export bridge

Every tutorial pairs R and Python on the **same counts**. Two ways that happens:

- **Original public files** — `truecell.datasets` downloads the dataset's own
  GEO/10x files, which R and Python both read directly. This covers `pbmc3k`,
  `pbmc8k`, `cbmc_citeseq`, `xenium_mouse_brain`, and the two hashing/perturbation
  datasets, `pbmc_hashing` (GSE108313) and `thp1_eccite` (GSE153056). Nothing extra
  to run — they cache to `~/.truecell_data/` on first use.

- **The R bridge** — a few datasets exist only as curated SeuratData `.rda`
  objects with no clean cross-language raw source (`ifnb`, `panc8`). For those,
  run the one-time export first, which writes a gzipped 10x folder both languages
  read so the counts are byte-identical:

  ```bash
  Rscript tutorials/export_seuratdata.R ifnb     # ~394 MB, first run only
  Rscript tutorials/export_seuratdata.R panc8    # ~117 MB
  ```

  Then `truecell.datasets.ifnb()` / `panc8()` load that export in Python. (This is
  the mirror of the `*_verify.R` scripts, where R instead depends on the Python
  download.) Needs R with `Seurat` + `SeuratData`.

---

## Which machine the numbers come from

Every number on these pages was measured on an **Apple M5 Pro**: macOS 27, R 4.6.1
linked against Apple's Accelerate BLAS, and Python from `uv.lock`. Before 2.0.0 all
first eighteen tutorials were also run, unchanged, on **Linux x86-64**: Ubuntu 24.04 on 8
cores, R 4.6.1 on OpenBLAS 0.3.26, and the same `uv.lock`. The R packages were the
Mac's, version for version, except four Bioconductor infrastructure packages one
patch release ahead (S4Vectors, rhdf5, rhdf5filters and h5mread). Each tutorial ran
Python, then R, then its report, as on the Mac.

**truecell gave the same answer on both machines wherever its path is
deterministic**: the same cells, the same 2,000 variable genes (a few that tie to
1e-12 swap rank), PBMC 3k's nine clusters and all 2,638 of its labels, the same
3,467 marker rows, and PCA, WNN weights, SCTransform's fitted model and fold
changes within 2.4e-12. **Seurat moved more**, mostly towards truecell's answers
but not always:

| Tutorial | Measure | Mac | Linux |
|---|---|---|---|
| 1 · PBMC 3k | cluster agreement (ARI), 9 clusters on both sides | 0.928 | 0.969 |
| | cell-type labels agreeing | 97.1 % | 98.8 % |
| | Seurat's marker rows, against truecell's 3,467 | 3,470 | 3,446 |
| 3 · CITE-seq | RNA clusters, truecell v Seurat | 15 v 16 | 15 v 15 |
| | cell-type labels agreeing | 98.72 % | 99.91 % |
| 5 · Xenium | clusters, truecell v Seurat | 19 v 20 | 19 v 19 |
| 6 · Cell hashing | `HTODemux` calls agreeing | 99.81 % | 100.00 % |
| 8 · Integration | cluster agreement (ARI): uncorrected · Harmony · CCA · RPCA | 0.952 · 0.964 · 0.983 · 0.942 | 0.946 · 0.976 · 0.981 · 0.957 |
| 16 · Out of core | variable genes Seurat's on-disk run shares with its in-memory one | 1,999 | 2,000 |

Rows 1, 3 and 8 were measured before vst's loess and the `scale_data` clip were fixed
(#165, #169). Re-running truecell before and after the merges, against today's
Seurat output, shows #165 is what moved its side of row 3 and of row 8's CCA and
RPCA. On the Mac today (21 Dec 2026) PBMC 3k and CITE-seq read the same on
Seurat 5.5.1 and 6.0.1: PBMC 3k reads ARI 0.957, labels 98.33 %, and truecell 3,440 marker rows against Seurat's
3,470; CITE-seq reads 16 v 16 RNA clusters and labels 99.58 %. Integration reads
0.9775 · 0.9755 · 0.9145 · 0.9419 on Seurat 5.5.1 and 0.9794 · 0.9744 · 0.9088 · 0.9484 on 6.0.1
(CCA and RPCA with the anchor order of #230, 22 Dec 2026), at `find_clusters`' default seed.

truecell moved as well in four places, each a step that turns rounding into a
different choice:

- **Sketching** (12): the leverage-weighted sketch drew different cells. Before
  #205 its projected labels were 90.7 % accurate on the Mac and 91.0 % on Linux;
  Seurat's sketch, and its 90.3 %, were the same on both. With Seurat 6.0.1's draws
  (#407) the Mac gives truecell 90.67 % against Seurat's 90.70 % (89.91 % on
  5.5.1); Linux not re-measured.
- **JackStraw** (11): the permutation p-values moved in both tools. Before #165
  and #166 truecell kept 14 PCs on the Mac and 13 on Linux, and Seurat 13 on
  both. With Seurat's permutations (#407) both keep 14 on the Mac; Linux not
  re-measured.
- **Anchors** (18): each tool chose a different anchor set on each machine, since
  near-tied neighbours break differently. On each machine truecell still found
  nearly all of Seurat's: 2,811 of 2,814 CCA anchors on the Mac and 2,791 of 2,792
  on Linux, and every RPCA anchor on both (649, then 625). These are Seurat 5.5.1
  runs from before #165's vst loess changed the anchor features; the Mac now gives
  2,856 of 2,860 on 5.5.1 and 2,859 of 2,859 on 6.0.1, RPCA 654 of 654 on both.
- **Harmony** (8): harmonypy's result moved in the fourth decimal place (cell-type
  ARI 0.9217 on the Mac, 0.9221 on Linux, before #165; 0.9361 on the Mac today).

The other nine (PBMC 8k, SCTransform, Mixscape, reference mapping, cell cycle, the
object model, spatial statistics, differential expression and Visium) reached the
same results on both machines. What moved there was confined to the
finest-grained agreement statistics, such as the DE vignette's p-value
correlations with Seurat, in their fifth decimal place.

The pages quote the Mac. On Linux x86-64, expect the right-hand column above. And
compare the two tools on one machine: both move between machines, Seurat more.

Every R script runs on Linux as shipped. The two THP-1 verify scripts called macOS's
`gzcat` until 2.0.0 and now call `gzip -dc`, as the benchmark already did.

---

## Tutorial 1 — PBMC 3k Guided Clustering

> **Walkthrough:** [`pbmc3k_tutorial.md`](pbmc3k_tutorial.md)

A step-by-step port of the official
[Seurat PBMC 3k tutorial](https://satijalab.org/seurat/articles/pbmc3k_tutorial).
Covers every step from raw counts to annotated cell types — the entry point for new users.

```bash
python tutorials/pbmc3k_tutorial.py    # runs analysis + validation
python tutorials/generate_plots.py     # writes tutorials/figures/
```

**What you'll learn:**
- Load 10x Genomics data and create a Truecell object
- Compute QC metrics (percent mitochondrial reads) and filter low-quality cells
- Normalize counts (`LogNormalize`), select highly variable genes (VST), and scale data
- Run PCA, build the KNN/SNN neighbor graph, and cluster with Louvain
- Embed with UMAP and visualize clusters
- Find cluster markers with Wilcoxon rank-sum and annotate Seurat's nine cell types

**Key output figures** (in `tutorials/figures/`):

| Figure | Description |
|--------|-------------|
| `01_qc_violin.png` | QC metrics violin plot |
| `03_variable_features.png` | HVG mean–variance plot |
| `07_umap_clusters.png` | UMAP coloured by cluster |
| `08_feature_plots.png` | Canonical marker feature plots |
| `10_marker_heatmap.png` | Top-10 markers per cluster heatmap |
| `11_umap_labeled.png` | UMAP with cell-type labels |

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at cb68821, 21 Dec 2026).**

Run `Rscript tutorials/pbmc3k_verify.R` then `python tutorials/pbmc3k_tutorial.py --report`.
Both sides run their own pipeline from the same 10x bytes; nothing is pinned across them.

| Step | Seurat 5.5.1 | Seurat 6.0.1 |
|------|--------------|--------------|
| Cells surviving QC | **the same 2,638 barcodes**, nCount/nFeature exact, percent.mt to 5.3e-15 | **the same 2,638 barcodes**, nCount/nFeature exact, percent.mt to 5.3e-15 |
| VST per gene, all 13,714 | mean 5.0e-15, variance 4.9e-15, `variance.expected` 2.6e-13 and `variance.standardized` 2.6e-13 relative — the LOESS is R's interpolating surface, ported | mean 5.0e-15, variance 4.9e-15, `variance.expected` 2.6e-13 and `variance.standardized` 2.6e-13 relative — the LOESS is R's interpolating surface, ported |
| The 2,000 variable features | **1,999 shared**; the other is an exact tie at rank 2,000 (HEMGN and GINS2 have identical counts), which R breaks by one ulp | **1,999 shared**; the other is an exact tie at rank 2,000 (HEMGN and GINS2 have identical counts), which R breaks by one ulp |
| PCA, the 10 dims clustering uses | matched \|r\| mean **0.9994**, min 0.9950, no reordering; stdev of the first 10 PCs to 3.1e-3 (each tool on its own 2,000 features) | matched \|r\| mean **0.9994**, min 0.9950, no reordering; stdev of the first 10 PCs to 3.1e-3 (each tool on its own 2,000 features) |
| kNN graph | **52,760 = 2,638 × 20 on both** | **52,760 = 2,638 × 20 on both** |
| Clusters at resolution 0.5 | truecell **9**, Seurat **9**, numbered alike — ARI **0.957**, 2,594/2,638 cells agree | truecell **9**, Seurat **9**, numbered alike — ARI **0.957**, 2,594/2,638 cells agree |
| Clusters across the sweep | 0.4 → 9 vs 9 (ARI 0.945) · 0.8 → 11 vs 11 (0.966) · 1.2 → 11 vs 12 (0.942) | 0.4 → 9 vs 9 (ARI 0.945) · 0.8 → 11 vs 11 (0.966) · 1.2 → 11 vs 12 (0.942) |
| Markers on the three clusters whose cells match exactly | **identical gene sets** (151/151, 927/927 and 242/242), `avg_log2FC` to 4.9e-15, 5.3e-15 and 4.6e-14 respectively | **identical gene sets** (151/151, 927/927 and 242/242), `avg_log2FC` to 6.4e-15, 6.7e-15 and 4.6e-14 respectively |

Over 30 clustering seeds the medians are 0.968 / 0.957 / 0.909 / 0.943 at
0.4 / 0.5 / 0.8 / 1.2 (one offline sweep of seeds 0–29 at c0fea0e, #169, 19 Dec;
not re-measured on 21 Dec).

The tied gene is the whole difference: on Seurat's 2,000 variable features
(`--seurat-genes`) every cluster at the four resolutions is Seurat's, ARI 1, with the same
3,470 marker rows ([Accuracy](pbmc3k_tutorial.md)).

What is left on each tool's own features is the Naive CD4 T / CD8 T boundary (683/297 cells here, 711/270 in
Seurat), downstream of the one tied variable feature. The 32-cell dendritic-cell
population, which used to sit on a boundary, holds the same 32 cells in both
runs. In Tutorial 2, a harder dataset, both stages match Seurat cell for cell.

---

## Tutorial 2 — PBMC 8k Advanced Subclustering

> **Walkthrough:** [`advanced_pbmc8k_subclustering.md`](advanced_pbmc8k_subclustering.md)

A larger dataset (~8,400 cells) that demonstrates the standard Seurat **subclustering**
workflow. After global clustering and broad annotation, the T/NK lymphoid compartment is
isolated and re-analysed to resolve four functionally distinct subsets that global
clustering merges into one cluster.

```bash
python tutorials/pbmc8k_subclustering_tutorial.py   # analysis + validation
python tutorials/generate_advanced_plots.py         # writes tutorials/figures_advanced/
```

**What you'll learn:**
- Run the full pipeline on a larger dataset and use z-scored relative enrichment for
  automated cluster annotation (avoids bias from high-magnitude housekeeping genes)
- Subset a cell lineage and re-run HVG → PCA → neighbors → clusters → UMAP within it
- Apply hierarchical gating to annotate T/NK subsets:
  NK cells (CD3⁻ NKG7/GNLY⁺) → CD8 T (CD8A/B⁺ or cytotoxic CD3⁺, incl. γδ T and MAIT) →
  CD4 Naive (CCR7/SELL⁺) → CD4 Memory

**Key output figures** (in `tutorials/figures_advanced/`):

| Figure | Description |
|--------|-------------|
| `03_umap_global_clusters.png` | UMAP — global clusters |
| `04_umap_global_celltypes.png` | UMAP — broad cell types |
| `07_umap_tnk_subclusters.png` | T/NK subcluster UMAP |
| `08_umap_tnk_subsets.png` | T/NK subsets annotated |
| `09_tnk_subset_featureplots.png` | CD3, CD4, CD8A, CCR7, NKG7 feature plots |
| `11_tnk_markers_heatmap.png` | T/NK subset marker heatmap |

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at cb68821, 21 Dec 2026).**

Run `Rscript tutorials/pbmc8k_subclustering_verify.R` then
`python tutorials/pbmc8k_subclustering_tutorial.py --report`.

| Step | Seurat 5.5.1 | Seurat 6.0.1 |
|------|--------------|--------------|
| Cells surviving QC | **the same 7,475 barcodes**, metrics exact to 5.3e-15 | **the same 7,475 barcodes**, metrics exact to 5.3e-15 |
| Stage 1 — global clusters | truecell **12**, Seurat **12**; ARI **1.0000**, all 7,475 cells agree; SNN graph 523,663 entries on both | truecell **12**, Seurat **12**; ARI **1.0000**, all 7,475 cells agree; SNN graph 523,663 entries on both |
| Broad lineage label, per cell | **1.0000** | **1.0000** |
| **The compartment handed to stage 2** | **Jaccard 1.0000** — all 4,635 T/NK cells are the same barcodes | **Jaccard 1.0000** — all 4,635 T/NK cells are the same barcodes |
| Stage 2 — T/NK subclusters | truecell **11**, Seurat **11**; ARI **1.0000**; 3,468 markers on both | truecell **11**, Seurat **11**; ARI **1.0000**; 3,468 markers on both |
| T/NK subset label, per cell | **1.0000**; every subset the same size | **1.0000**; every subset the same size |
| kNN graph | **149,500 = 7,475 × 20 on both** | **149,500 = 7,475 × 20 on both** |

The compartment Jaccard is the load-bearing number. Everything in stage 2 is
conditioned on which cells stage 1 handed it, so a subclustering fed from the
wrong global clusters would still produce a compartment, still produce
subclusters, and still pass a count check — which is why the handoff compares
barcodes rather than sizes.

Nothing is left to explain. The last difference was `scale_data` clipping
the negative tail at −10, which Seurat leaves alone; with that clip stage 1 sat
at ARI 0.9975 and stage 2 at 0.9518. Seurat's 100-cell Platelet/DC cluster 11 is
the same 100 cells in truecell.

---

## Tutorial 3 — CBMC CITE-seq Multimodal

> **Walkthrough:** [`multimodal_citeseq.md`](multimodal_citeseq.md)

A Python port of Seurat's
[multimodal vignette](https://satijalab.org/seurat/articles/multimodal_vignette)
on the **CBMC CITE-seq** dataset (GSE100866, Stoeckius et al. 2017): ~8,600 cord-blood
mononuclear cells profiled simultaneously for the transcriptome and **13 surface proteins**.

```bash
python tutorials/cbmc_citeseq_tutorial.py     # analysis + validation
python tutorials/generate_multimodal_plots.py # writes tutorials/figures_multimodal/
```

**What you'll learn:**
- Load and align RNA + ADT matrices (handles the mouse spike-in gene prefix)
- Attach a second `ADT` assay to the Truecell object
- CLR-normalize the surface protein counts (`margin=2` centers each cell across the
  protein panel, matching Seurat's flag exactly — axis included)
- Overlay protein expression on the RNA UMAP — protein gives smooth, high-SNR signal
  where the encoding mRNA is sparse
- Annotate cells with a protein-priority gating strategy + RNA fallback for populations
  the 13-protein panel cannot resolve (platelets, erythroid, pDC, cycling cells)
- Cluster both modalities jointly with WNN, and read the per-cell modality weights
  to see which lineages are decided by protein and which fall back to RNA

**Key output figures** (in `tutorials/figures_multimodal/`). Each has an `r_`-prefixed
R Seurat counterpart for the side-by-side comparisons in the walkthrough:

| Figure | Description |
|--------|-------------|
| `01_rna_umap_clusters.png` | UMAP — RNA clusters |
| `02_rna_umap_celltypes.png` | UMAP — protein + RNA cell types |
| `03_adt_featureplots.png` | 8 surface protein feature plots on RNA UMAP |
| `04_protein_vs_rna.png` | Protein vs RNA side-by-side (CD19, CD3, CD8, CD14) |
| `05_adt_ridgeplots.png` | ADT ridge plots by cell type |
| `06_adt_scatter_CD4_CD8.png` | CD4 vs CD8 protein scatter |
| `07_adt_scatter_CD19_CD3.png` | CD19 vs CD3 protein scatter |
| `08_wnn_umap_clusters.png` | WNN joint clusters on the joint embedding |
| `09_wnn_vs_rna_umap.png` | Same cells and labels — RNA-only vs WNN joint UMAP |
| `10_adt_weight_by_celltype.png` | Learned per-cell ADT weight, by cell type |

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at cb68821, 21 Dec 2026).**

Run `Rscript tutorials/cbmc_citeseq_verify.R` then
`python tutorials/cbmc_citeseq_tutorial.py --report`.

| Step | Seurat 5.5.1 | Seurat 6.0.1 |
|------|--------------|--------------|
| ADT CLR, per-protein mean · sd · min · max | max abs diff **4.9e-15** | max abs diff **4.9e-15** |
| WNN ADT weight, per cell on 8,617 shared barcodes | Pearson **0.9902** · Spearman 0.9896 · median abs diff 0.0071 | Pearson **0.9902** · Spearman 0.9896 · median abs diff 0.0071 |
| Mean ADT weight, whole panel | 0.5539 against 0.5556, relative 3.1e-03 | 0.5539 against 0.5556, relative 3.1e-03 |
| Cell-type label, per cell | **99.58 %** (8,581 / 8,617) | **99.58 %** (8,581 / 8,617) |
| RNA clusters · WNN clusters | 16 v 16 · 21 v 21 | 16 v 16 · 21 v 21 |

**What is left is two choices of Seurat's.** Its default neighbour search (`annoy`) is
approximate, and its list of variable genes ends in an exact tie: 21 genes with the same
variance compete for the last 19 places, and rounding picks KIAA1211 in truecell and TEX15
in Seurat. Take each away in turn, with `CBMC_EXACT_NN=1` for the R script and
`--seurat-genes` for the Python one:

| exact search on both sides, Seurat 5.5.1 and 6.0.1 alike | each tool's own variable genes | Seurat's variable genes in both |
|---|---:|---:|
| RNA clusters, ARI with Seurat | 0.905 | **1.000000** |
| Cell-type label, per cell | 98.24 % | **100 %** (8,617 / 8,617) |
| WNN ADT weight, Pearson | 0.9996 | **1.0000** |
| WNN ADT weight, median · largest difference | 5.0e-5 · 0.22 | 2.8e-7 · 5.4e-4 |

The weights, labels and RNA cluster count moved from 0.9838, 98.72 % and 15 v 16
with #165's vst loess (truecell re-run just before and after that merge, against
today's Seurat output; today's truecell weights are byte-identical to those right after it).

---

## Tutorial 4 — PBMC 3k SCTransform

> **Walkthrough:** [`sctransform_vignette.md`](sctransform_vignette.md)

A Python port of Seurat's
[sctransform vignette](https://satijalab.org/seurat/articles/sctransform_vignette).
`SCTransform` replaces the `NormalizeData → FindVariableFeatures → ScaleData`
trio with a single regularized negative-binomial model whose **Pearson
residuals** are the normalized values, then clusters over 30 PCs. The tutorial
runs SCTransform *and* the standard log-normalization workflow on the same cells
to compare their resolution.

```bash
python tutorials/pbmc3k_sctransform_tutorial.py   # analysis + SCT-vs-std comparison
python tutorials/generate_sctransform_plots.py    # writes tutorials/figures_sctransform/
```

**What you'll learn:**
- Run `sctransform(vars_to_regress=["percent.mt"])` — one call replacing three,
  producing a new `SCT` assay with corrected counts and residual `scale.data`
- Cluster over 30 PCs (the vignette's deeper embedding) and read the resulting
  cytotoxicity gradient: Naive CD4 → Memory CD4 → CD8 Effector → NK
- Compare SCTransform against log-normalization on identical cells

**Key output figures** (in `tutorials/figures_sctransform/`):

| Figure | Description |
|--------|-------------|
| `01_sct_umap_clusters.png` | UMAP — SCT clusters |
| `02_sct_umap_celltypes.png` | UMAP — annotated cell types |
| `03_sct_featureplots_1.png` | CD8A, GZMK, CCL5, S100A4, ANXA1, CCR7 |
| `04_sct_featureplots_2.png` | CD3D, ISG15, TCL1A, FCER2, XCL1, FCGR3A |
| `05_sct_violins.png` | Vignette marker violins per cluster |
| `06_sct_vs_std_umap.png` | SCTransform vs LogNormalize, side by side |

**Accuracy vs R:** verified against live Seurat 5.5.1 and 6.0.1 runs
(sctransform 0.4.3) on the same cells, which fit the same model to 7e-13 absolute (1.3e-9 relative). The
regularized theta agrees to 4.5e-11, the intercept to 6.5e-14 and residual variance to
9.8e-12, and **all 3,000 variable features** are R's, in R's order. The step-1 genes
drawn are R's here, but not on every data set: R's FFT rounds their weights differently,
and on the first 2,500 cells of PBMC 8k 95 of the 2,000 differ, with theta up to 5.9 %
off and 2,999 of 3,000 variable features shared, in another order (#263). Like Seurat 5,
`sctransform` defaults to `vst_flavor="v2"`. Both arms land on R's cluster
counts: 12 under SCTransform and 11 under LogNormalize.

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at f2eb8de, 22 Dec 2026).**

| Step | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---|---|
| `detection_rate` · `gmean`, max abs diff | 5.0e-16 · 4.6e-14 | 5.0e-16 · 4.6e-14 |
| Regularized intercept, max relative diff | 6.5e-14 | 6.5e-14 |
| Theta, max relative diff (8,724 finite) | 4.5e-11 | 4.5e-11 |
| Non-overdispersed genes (theta = Inf) | 3,848, same set (Jaccard 1.0000) | 3,848, same set (Jaccard 1.0000) |
| Residual variance, max relative diff | 9.8e-12 | 9.8e-12 |
| Variable features shared | 3,000 of 3,000, same order | 3,000 of 3,000, same order |
| Corrected counts: sum · non-zero entries | 5,919,506 · 2,192,268, identical | 5,919,506 · 2,192,268, identical |
| Clusters, SCT arm, truecell v R | 12 v 12 | 12 v 12 |
| Clusters, LogNormalize arm, truecell v R | 11 v 11 | 11 v 11 |

---

## Tutorial 5 — Xenium Spatial (R vs Python)

> **Walkthrough:** [`xenium_spatial_tutorial.md`](xenium_spatial_tutorial.md)

The spatial counterpart to the others: a 10x **Xenium** section (mouse brain
coronal CTX+HP subset — the dataset in Seurat's spatial vignette, **36,602 cells
× 248 genes**) analysed side by side in R Seurat and Truecell. It reproduces the
style of an internal Xenium mast-cell/neighbourhood workflow on fully public
data, exercising the spatial Seurat-parity layer end to end.

```bash
python tutorials/generate_spatial_plots.py     # auto-downloads ~20 MB → figures_spatial/
Rscript tutorials/xenium_spatial_verify.R      # R reference figures + r_reference.json
python tutorials/compare_xenium_anchors.py     # the R-vs-Python parity table; exits non-zero on a difference
```

`figures_spatial/` is the one folder whose R numbers are in the repository. Its version
record, `r_versions.json`, was added after `r_reference.json`, and a run on Seurat 6.0.1
on 22 December 2026 reproduced both files byte for byte. Seurat 5.5.1 writes the same
`r_reference.json`, so the record's checksum cannot tell which of the two wrote it.

**What you'll learn:**
- `load_xenium` — build an object with expression **and** centroids, keeping only
  `Gene Expression` features (like `LoadXenium`)
- Deterministic marker-panel cell typing (the `KIT+ TPSAB1+`-style rule)
- `image_dim_plot` / `image_feature_plot` — plot cells in tissue space (immune to
  the `ggplot2` 4.x `ImageDimPlot` blank-render bug)
- `nearest_neighbor_distance` / `local_neighborhood` — `FNN::get.knn` idioms
- `build_niche_assay` — neighbourhood-composition niches (`BuildNicheAssay`)
- `composition_test` — Fisher + BH enrichment across a spatial split

**Key output figures** (in `tutorials/figures_spatial/`, `r_*` = R Seurat):

| Figure | Description |
|--------|-------------|
| `03_image_celltype.png` | Marker cell types in tissue space |
| `05_image_feature_Slc17a7.png` | Excitatory-neuron marker in space |
| `06_image_niches.png` | Neighbourhood niches |
| `07_image_focal.png` | Focal (Vascular) cells highlighted |

**Accuracy vs R:** every deterministic anchor matches **to 8 significant
figures** — cell counts, all cell-type counts, nearest-neighbour distances, local
density, and the composition test (log2 ratios, Fisher p, BH padj, χ² p).
Clustering and UMAP are stochastic and agree in structure only, the same caveat as
the other tutorials. The niches agree with an adjusted Rand index of 0.9991.

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at cb68821, 21 Dec 2026).**

| Step | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---|---|
| Cells raw / after QC · genes | 36,602 / 36,419 · 248, exact | 36,602 / 36,419 · 248, exact |
| Cell-type counts (×8) | exact | exact |
| Vascular NN median · mean (µm) | 24.073884 · 30.561227, match | 24.073884 · 30.561227, match |
| Vascular local density mean | 0.18106764, match | 0.18106764, match |
| Composition log2 ratio · Fisher p · BH padj (×8), χ² p | all match; χ² p 1.138165e-163 | all match; χ² p 1.138165e-163 |
| Clusters, truecell v R (stochastic) | 19 v 20 | 19 v 20 |
| Cells with identical niche counts · adjusted Rand index of the 6 niches (22 Dec 2026, #207) | 36,406 of 36,419 · 0.9991 | 36,406 of 36,419 · 0.9991 |

Seurat 5.5.1 and 6.0.1 write a byte-identical `r_reference.json`, so these figures hold for both.
The committed file's record, `r_versions.json`, names 6.0.1.

---

## Tutorial 6 — Cell Hashing Demultiplexing (R vs Python)

> **Walkthrough:** [`hashing_vignette.md`](hashing_vignette.md)

A port of Seurat's [hashing vignette](https://satijalab.org/seurat/articles/hashing_vignette):
eight samples, each tagged with an antibody **hashtag** (HTO), pooled on one
lane. Both of Truecell's demultiplexers run against their R references on
byte-identical GEO input (**GSE108313**, Stoeckius et al. 2018 — the original
plain-text matrices, **not** the vignette's binary `.rds`). It is the first
real-data check of the CLR-margin fix (#32) and the `clara` default (#34).

```bash
python tutorials/pbmc_hashing_tutorial.py     # downloads ~34 MB, prints the report
Rscript tutorials/pbmc_hashing_verify.R       # Seurat reference → r_calls.csv + r_*.png
python tutorials/pbmc_hashing_tutorial.py --report  # re-run → prints the R-vs-Python concordance
python tutorials/generate_hashing_plots.py    # Truecell figures → figures_hashing/py_*.png
```

**What you'll learn:**
- Attach a hashtag panel as an `"HTO"` assay and CLR-normalise it (margin 1 — per
  hashtag across cells, Seurat's default for hashing)
- `hto_demux` — Seurat's `HTODemux`: a negative-binomial cutoff per hashtag,
  learned from its background cluster
- `multiseq_demux` — Seurat's `MULTIseqDemux`: a kernel-density cutoff instead,
  and where the two methods diverge
- Reading a **combined human+mouse** alignment as an independent cross-species
  doublet signal the hashtags never saw

**Key output figures** (in `tutorials/figures_hashing/`, `r_*` = R Seurat):

| Figure | Description |
|--------|-------------|
| `py_01_ridge.png` | Hashtag CLR enrichment per assigned sample (the canonical QC read) |
| `py_02_scatter.png` | Two hashtags, coloured by HTODemux global class |
| `py_03_ncount_violin.png` | Total hashtag counts per global class |
| `py_04_species_scatter.png` | Human vs mouse UMIs — the barnyard ground truth |

**Accuracy vs R** (call-for-call on identical input, 39,842 cells).

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at cb68821, 21 Dec 2026;
run again with the MULTIseqDemux fix of #204, 22 Dec 2026).**

| Comparison | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| `HTODemux` global class & sample assignment | **99.81 %** (77 cells differ) | **99.81 %** (77 cells differ) |
| `MULTIseqDemux` call (`MULTI_ID`) | **100 %** | **100 %** |

Seurat 5.5.1 and 6.0.1 write a byte-identical `r_calls.csv`, so these figures hold for both.

HTODemux reproduces Seurat almost exactly — the 0.2 % residual is most likely
R's `clara` rounding differently on arm64 than on x86_64, the build truecell
follows (100.00 % on the Linux x86-64 run above). MULTIseqDemux gives the same call
for every cell since #204; it read 94.67 % while truecell took a barcode's two tallest
density peaks as its modes, where Seurat takes the rightmost as the positive one.
Because these are raw unfiltered barcodes, the Negative rate is high (~42 %) and the
totals do **not** match the vignette's pre-filtered PBMC headline — by design.

---

## Tutorial 7 — Mixscape Pooled CRISPR Screen (R vs Python)

> **Walkthrough:** [`mixscape_vignette.md`](mixscape_vignette.md)

A port of Seurat's [Mixscape vignette](https://satijalab.org/seurat/articles/mixscape_vignette):
the THP-1 ECCITE-seq screen (**GSE153056**, Papalexi et al. 2021), 20,729 cells
each carrying one guide against one of 25 immune-regulatory genes. Mixscape solves
the problem that **carrying a guide is not the same as being perturbed** — it
separates true knockouts (KO) from non-perturbed escapers (NP) that look like
controls. Run against the R reference on the same GEO bytes and a shared
variable-feature basis.

```bash
python tutorials/thp1_mixscape_tutorial.py    # downloads ~66 MB, writes HVGs, prints the report
Rscript tutorials/thp1_mixscape_verify.R      # Seurat reference → r_calls.csv + r_*.png
python tutorials/thp1_mixscape_tutorial.py --report  # re-run → prints the R-vs-Python concordance
python tutorials/generate_mixscape_plots.py   # Truecell figures → figures_mixscape/py_*.png
```

**What you'll learn:**
- `calc_perturb_sig` — Seurat's `CalcPerturbSig`: subtract each cell from its
  nearest-NT mean (over 40 PCs, within replicate) to leave the local perturbation
  signature, which the later steps extend to every DE gene as Seurat does
- `run_mixscape` — Seurat's `RunMixscape`: an iterative two-component normal
  mixture per guide, its NP component pinned at the NT cells as `normalmixEM`
  pins it, splitting KO from NP by perturbation score
- `mixscape_lda` — Seurat's `MixscapeLDA`: a supervised map of the guide populations
- Reading a per-guide **knockout rate** — which edits actually took, and why the
  checkpoint genes read as zero at the RNA level (their effect is on protein)

**Key output figures** (in `tutorials/figures_mixscape/`, `r_*` = R Seurat):

| Figure | Description |
|--------|-------------|
| `py_01_perturb_score.png` | IFNGR2 perturbation-score density — the KO/NP/NT split |
| `py_02_lda.png` | MixscapeLDA map, coloured by global class |
| `py_03_heatmap.png` | DE heatmap, NT vs IFNGR2 KO, cells ordered by KO probability |
| `py_04_ko_rate.png` | Per-guide knockout rate — the headline result |

**Accuracy vs R** (call-for-call on shared input + shared HVG basis, 20,729 cells):

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at cb68821, 21 Dec 2026).**

| Comparison | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| Mixscape global class (KO/NP/NT) | **100.00 %** | **100.00 %** |
| Mixscape full class (`<gene> KO`/`NP`) | **100.00 %** | **100.00 %** |
| MixscapeLDA guide assignment | 99.99 % (2 cells) | **100.00 %** |
| Global class KO / NP / NT, both tools | 5,106 / 13,237 / 2,386 | 5,106 / 13,237 / 2,386 |

Every call is Seurat's: the KO/NP mixture is `normalmixEM` with the NP component
pinned at the NT cells and R's own random starting weights, and the LDA assigns
guides as `MixscapeLDA` does. The 2 LDA cells on 5.5.1 are cells where Seurat
5.5.1 and 6.0.1 themselves assign different guides; truecell matches 6.0.1.
`GetMissingPerturb` grows the signature to 4,191 genes in truecell; R's count is
not printed, so the rows were not re-checked on 21 Dec. Not re-measured on 21 Dec
either (`r_calls.csv` holds labels only): KO posteriors within 1e-13 (2fd33ef, 19
Dec, Seurat 6.0.1 as its test header records), each guide's DE-gene count equal to
R's, and LDA posteriors within 1e-10 (2f688d6, 19 Dec; no Seurat version recorded, most
likely 6.0.1, re-baselined in 38f39e3, 18 Dec).

---

## Tutorial 8 — Batch Integration (R vs Python)

> **Walkthrough:** [`integration_vignette.md`](integration_vignette.md)

A port of Seurat's [integration vignette](https://satijalab.org/seurat/articles/integration_introduction):
the **ifnb** dataset (Kang et al. 2018), ~14,000 PBMCs split CTRL vs
interferon-β-stimulated. Interferon drives a global response, so uncorrected the
cells cluster by *condition* rather than *cell type* — the standard batch-effect
benchmark. Runs all three of Truecell's integration paths against Seurat on identical
counts and a shared variable-feature basis.

```bash
Rscript tutorials/export_seuratdata.R ifnb        # one-time counts export (~394 MB pkg)
python  tutorials/ifnb_integration_tutorial.py    # writes HVGs, prints the scoreboard
Rscript tutorials/ifnb_integration_verify.R       # Seurat reference → r_calls.csv + r_*.png
python  tutorials/ifnb_integration_tutorial.py --report  # re-run → prints the R-vs-Python concordance
python  tutorials/generate_integration_plots.py   # Truecell figures → figures_integration/py_*.png
```

**What you'll learn:**
- `run_harmony` — Seurat's `RunHarmony`: correct the PCA embedding so batches mix
- `integrate_layers(method="cca"/"rpca")` — Seurat's `IntegrateLayers`: anchor-based
  correction in a shared CCA space, or reciprocal-PCA
- Scoring an integration without coordinate-comparable embeddings: silhouette by
  batch (mixing) and by cell type (preservation), and cluster ARI against the
  annotations — all partition-based, so R and Python compare on identical terms

**Key output figures** (in `tutorials/figures_integration/`, `r_*` = R Seurat):

| Figure | Description |
|--------|-------------|
| `py_01_uncorrected_stim.png` | UMAP of raw PCA, by condition — the batch effect |
| `py_02_harmony_stim.png` | UMAP after Harmony, by condition — now mixed |
| `py_03_harmony_celltype.png` | Same map by cell type — the biology survived |
| `py_04_scoreboard.png` | Batch mixing vs cell-type recovery, per method |

**Accuracy vs R** (partition-based, 13,999 cells; `mix` = batch-mixing entropy;
cells are truecell / Seurat):

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell with #230, 22 Dec 2026).**

| method · metric | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| Harmony: mix | **0.9908 / 0.9904** | **0.9908 / 0.9910** |
| Harmony: ARI→celltype | 0.9361 / 0.9325 | 0.9361 / 0.9309 |
| CCA: mix | **0.9916 / 0.9907** | **0.9916 / 0.9912** |
| CCA: ARI→celltype | 0.9220 / 0.8662 | 0.9220 / 0.8630 |
| RPCA: mix | 0.9152 / 0.9173 | 0.9152 / 0.9162 |
| RPCA: ARI→celltype | 0.7369 / 0.7288 | 0.7369 / 0.7302 |

Seurat's default neighbour search is approximate and truecell's is exact. With
`IFNB_EXACT_NN=1` both are exact, and on Seurat 6.0.1 the CCA and RPCA clusters are the
same, cell for cell (22 Dec 2026):

| exact search on both sides | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| **CCA**: ARI(py,R), seed 0 · best of seeds 0-4 | 0.9884 · 0.9919 | **1.0000** · **1.0000** |
| **CCA**: ARI→type, py / R | 0.9204 / 0.9184 | 0.9220 / 0.9220 |
| **CCA**: mix, py / R | 0.9915 / 0.9915 | 0.9916 / 0.9916 |
| **RPCA**: ARI(py,R), seed 0 · best of seeds 0-4 | 0.7885 · 0.8047 | **1.0000** · **1.0000** |
| **RPCA**: ARI→type, py / R | 0.7306 / 0.9232 | 0.7369 / 0.7369 |
| **RPCA**: mix, py / R | 0.9143 / 0.9913 | 0.9152 / 0.9152 |

All three reproduce Seurat's batch mixing closely (within 0.003), and Harmony
and RPCA its cell-type recovery too — the real-data confirmation of
`run_harmony` / `integrate_layers`. On CCA, both tools' clusters moved with the
vst loess of #165, which swapped the 2,000th variable gene (CD3G out, CCNB1IP1 in,
the set Seurat 5.5.1 and 6.0.1 pick themselves) in the list both sides read:
Seurat's cell-type recovery fell from 0.927 / 0.926 to 0.866 / 0.863, truecell's
from 0.928 to 0.922. RPCA's clusters mix less and recover cell
types less on both sides, because Seurat's clustering splits CD14 monocytes by
condition there; the vignette's clustering section shows it. RPCA is also where the
tutorial earned its keep: it surfaced **two defects** — a crash on unequal batch
sizes (fixed in #41) and a deeper under-integration bug (fixed here: per-object
scaling + Seurat's reciprocal-embedding normalization lift batch mixing from
0.222 to 0.867). Both came with regression tests; neither reproduces on any
synthetic fixture, only on the real Seurat comparison.

---

## Tutorial 9 — Reference Mapping (R vs Python)

> **Walkthrough:** [`refmap_vignette.md`](refmap_vignette.md)

A port of Seurat's [reference mapping vignette](https://satijalab.org/seurat/articles/integration_mapping):
the **panc8** pancreatic-islet dataset (Baron et al. 2016), ~14,900 cells across
five sequencing technologies. Reference mapping is integration's asymmetric cousin
— keep an annotated atlas fixed and *borrow* its labels for a new, unlabelled
dataset. The tutorial annotates a **SMART-seq2** query (2,394 cells) from a
**CEL-seq2** reference (2,285 cells) — a genuine cross-chemistry transfer — and,
because the query's true `celltype` ships with the data, scores the result
directly for accuracy. A single-technology reference is used on purpose, to
isolate the transfer machinery from the integration path Tutorial 8 covers.

```bash
Rscript tutorials/export_seuratdata.R panc8            # one-time counts export (~117 MB pkg)
python  tutorials/panc8_reference_mapping_tutorial.py  # writes HVGs, prints accuracy + per-class recall
Rscript tutorials/panc8_reference_mapping_verify.R     # Seurat reference → r_calls.csv + r_*.png
python  tutorials/panc8_reference_mapping_tutorial.py --report  # re-run → the R-vs-Python concordance, map_query's included
python  tutorials/generate_refmap_plots.py             # Truecell figures → figures_refmap/py_*.png
```

**What you'll learn:**
- `find_transfer_anchors` — Seurat's `FindTransferAnchors(reduction="pcaproject")`:
  project the query through the reference's PCA loadings and score the anchors
- `transfer_data` — Seurat's `TransferData`: a distance-weighted, score-scaled vote
  over the reference labels → `predicted.id` + per-class `prediction.score.*`
- `map_query` — Seurat's `MapQuery`: correct the query's projection into the
  reference PCA across the anchors (`ref.pca`), then place it with the
  reference's *fitted* UMAP model so the query lands on the atlas you already
  know how to read. `project_umap` (`ProjectUMAP`) places a query without the
  correction
- Reading a per-class recall table: where a small single-tech reference annotates
  confidently, and where its rare types are too thin to anchor

**Key output figures** (in `tutorials/figures_refmap/`, `r_*` = R Seurat):

| Figure | Description |
|--------|-------------|
| `py_01_reference_umap_celltype.png` | The reference atlas UMAP, by cell type |
| `py_02_query_projected_predicted.png` | The query projected into the reference UMAP, by transferred label |
| `py_03_query_projected_truth.png` | The same projection, by the held-out true label |
| `py_04_perclass_recall.png` | Per-cell-type transfer recall vs support |

**Accuracy vs R** (per-cell label transfer on shared input + shared HVG basis, 2,394 query cells):

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at cb68821, 21 Dec 2026).**

| Comparison | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| Transfer anchors, truecell / Seurat (counts; the pairs were not compared on 21 Dec) | 2,654 / 2,654 | 2,654 / 2,654 |
| Same `predicted.id` per cell (truecell vs Seurat) | **99.96 %** (1 cell differs) | **99.96 %** (1 cell differs) |
| truecell accuracy vs ground-truth `celltype` | **98.71 %** | **98.71 %** |
| Seurat accuracy vs ground-truth `celltype` | **98.75 %** | **98.75 %** |
| `ref.pca` (`MapQuery`'s corrected projection), largest difference | 8e-2 | **1.1e-7** |
| Same 30 reference cells each query cell is placed from (`ProjectUMAP`) | 2,392 of 2,394 | **2,394 of 2,394** |

Seurat 5.5.1's own `ref.pca` differs from 6.0.1's by 8e-2, and the two versions
place 2 of the 2,394 query cells from different reference cells, so the 5.5.1
column's `map_query` gap is the version difference. The labels are the same on
both versions.

With Seurat's defaults (no anchor filter) and exact neighbours on the R side
(`nn.method = "rann"`, as truecell's are), both tools find the same number of
anchors (counts only; the pairs were not compared on 21 Dec) and give 2,393 of
2,394 cells the same label. The one cell that differs most likely comes from
Seurat's weighting step, which always uses annoy's approximate neighbour search;
an earlier run with an exact search there too matched every label (not
re-measured on 21 Dec: today's R labels are annoy-weighted only). Every abundant cell type is
recovered at 96 % or better. Of the 31 cells missed, 8 are the rare epsilon
cells (none recovered) and 2 are quiescent stellate cells; the other 21 are
spread over six abundant types. Seurat's 30 misses are all among them. An earlier
version of this tutorial compared against a non-default Seurat call and missed a
query-scaling defect ([#172](https://github.com/GenomicAI/truecell/issues/172)):
truecell got a one-cell-type query 41 % right where Seurat gets 100 %. It is
fixed and tested against stored Seurat results. So is the UMAP placement
([#173](https://github.com/GenomicAI/truecell/issues/173)), which projected the
query's own scaled data and skipped `MapQuery`'s correction across the anchors.
With exact neighbours on the R side, truecell's `ref.pca` matches Seurat 6.0.1's
`MapQuery` to 1.1e-7 on panc8 (values reach 84), every query cell is placed from
the same 30 reference cells as in Seurat 6.0.1's `ProjectUMAP`, and the same
reference cell type surrounds 99.71 % of the query cells in the two tools'
reference UMAPs (99.75 % against 5.5.1). `panc8_reference_mapping_verify.R` writes Seurat's side, and the
tutorial's `--umap` run compares.

---

## Tutorial 10 — Cell-cycle & Module Scoring (R vs Python)

> **Walkthrough:** [`cellcycle_vignette.md`](cellcycle_vignette.md)

A port of Seurat's [cell-cycle vignette](https://satijalab.org/seurat/articles/cell_cycle_vignette)
and `AddModuleScore`, run on the **THP-1** ECCITE-seq dataset (GSE153056,
Papalexi et al. 2021) — a *proliferating* leukemia line, so unlike the resting
PBMCs of earlier tutorials it has real S and G2/M populations (the right substrate
for cell-cycle scoring). Reuses the Mixscape counts; only the raw RNA matters.

```bash
python  tutorials/thp1_cellcycle_tutorial.py    # downloads ~66 MB (shared with Mixscape), writes gene lists
Rscript tutorials/thp1_cellcycle_verify.R       # Seurat reference → r_calls.csv + r_*.png
python  tutorials/thp1_cellcycle_tutorial.py --report  # re-run → prints the R-vs-Python concordance
python  tutorials/generate_cellcycle_plots.py   # Truecell figures → figures_cellcycle/py_*.png
```

**What you'll learn:**
- `add_module_score` — Seurat's `AddModuleScore`: score a gene program as its mean
  expression minus a control set drawn from the same expression bins
- `cell_cycle_scoring` — Seurat's `CellCycleScoring`: module scoring on the Tirosh
  S / G2M sets (`CC_GENES` = Seurat's `cc.genes.updated.2019`), then a discrete `Phase`
- Where the control genes come from: both functions sample them at random, and
  truecell makes the draw Seurat makes (#407)

**Key output figures** (in `tutorials/figures_cellcycle/`, `r_*` = R Seurat):

| Figure | Description |
|--------|-------------|
| `py_01_score_scatter.png` | S.Score vs G2M.Score, coloured by assigned phase |
| `py_02_phase_bar.png` | Cell count per phase (G1/S/G2M) |
| `py_03_ifn_hist.png` | Interferon-response module-score distribution (AddModuleScore) |

**Accuracy vs R** (identical counts + Seurat's `cc.genes.updated.2019` on both sides, 20,729 cells).

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell with #407, 22 Dec 2026).**

| Comparison | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| Per-cell `Phase` concordance (truecell vs Seurat) | **100 %** (20,729 cells) | **100 %** (20,729 cells) |
| `S.Score` / `G2M.Score` correlation (Pearson) | **1.0000 / 1.0000** | **1.0000 / 1.0000** |
| `IFN.Response` module score correlation (Pearson) | **1.0000** | **1.0000** |
| No draw (`nbin = 1`, `ctrl` = pool), max \|Δ\| | 5.8e-15 | 5.3e-15 |

Until #407 truecell drew the control genes with NumPy's generator, and this table read
95.98 %, 0.9973 / 0.9990 and 0.9995: what another draw is worth, in either tool.

---

## Tutorial 11 — Dimensional-Reduction Extras (R vs Python)

> **Walkthrough:** [`dimreduc_vignette.md`](dimreduc_vignette.md)

The three reductions that sit beside the standard PCA → UMAP path, and the
question every guided-clustering run has to answer first: **how many PCs are
real?** Same PBMC 3k object and HVG basis as Tutorial 1.

```bash
python  tutorials/pbmc3k_dimreduc_tutorial.py   # downloads ~8 MB, writes the shared lists
Rscript tutorials/pbmc3k_dimreduc_verify.R      # slow: 100 PCA refits, ~2 min
python  tutorials/pbmc3k_dimreduc_tutorial.py --report  # re-run → the R-vs-Python comparison and bands
python  tutorials/generate_dimreduc_plots.py    # figures + the side-by-side numbers
```

**What you'll learn:**
- `jack_straw` / `score_jackstraw` — Seurat's `JackStraw`/`ScoreJackStraw`: a
  permutation test for how many PCs carry real signal, not just the elbow guess
- `run_ica` — Seurat's `RunICA`, matched to R one-to-one by |Pearson r| via the
  Hungarian algorithm, since a component's sign and order are not defined
- `run_tsne` — Seurat's `RunTSNE`, compared on neighbourhood structure preserved
  from the PCA space rather than on raw coordinates, which never agree across
  Barnes-Hut and scikit-learn
- How far a permutation draw alone moves the PC count: 60 seeds of each tool keep
  10 to 16 PCs on this data

**Key output figures** (in `tutorials/figures_dimreduc/`, `r_*` = R Seurat):

| Figure | Description |
|--------|-------------|
| `py_01_jackstraw_scores.png` | JackStraw significance score per PC |
| `py_02_nsig_compare.png` | Features below threshold per PC, truecell vs R |
| `py_03_elbow.png` | The cheap first-look elbow plot |
| `py_04_tsne.png` | t-SNE embedding, coloured by *LYZ* |
| `py_05_ica.png` | ICA embedding, coloured by *LYZ* |

**Accuracy vs R** (PCA basis matched through PC 20, |r| ≥ 1.0000).

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell with #407, 22 Dec 2026).**

| Comparison | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| PCs kept, truecell · R | **14 · 14** | **14 · 14** |
| JackStraw scores, 20 PCs, largest relative difference | **2e-13** | **2e-13** |
| ICA, mean matched \|Pearson r\| over 20 components | **1.0000** (every pair) | **1.0000** (every pair) |
| t-SNE, 30-NN retained from PCA (truecell / R) | 0.477 / 0.482 | 0.477 / 0.481 |
| t-SNE, 30-NN shared between the two tools | 0.890 | 0.886 |

R's JackStraw output is byte-identical under the two versions, and its PCA and
ICA agree up to sign; only R's t-SNE layout changed between them. truecell makes R's permutations
with R's seeds (#407); before, with NumPy's, it kept 13.

**Found and fixed three defects** — `jack_straw` built its permutation null
against a fixed PCA basis instead of refitting per replicate, and
`score_jackstraw` ran a KS test where R runs `prop.test`, which together kept
**all 20** PCs where Seurat keeps 14. Both are ported exactly and now match R
to nine significant figures. A third, the null's PCA refit used a different
estimator from R's: over 60 seeds truecell most often kept 13 PCs against R's
mode of 15; also fixed (#166).

---

## Tutorial 12 — Leverage-Score Sketching (R vs Python)

> **Walkthrough:** [`sketch_vignette.md`](sketch_vignette.md)

The Seurat v5 answer to "this atlas has two million cells and I have a
laptop": subsample by statistical leverage rather than uniformly, analyse the
small subset, then push the answers back onto every cell. Reuses the **ifnb**
object from Tutorial 8.

```bash
Rscript tutorials/export_seuratdata.R ifnb      # one-time counts export
python  tutorials/ifnb_sketch_tutorial.py       # writes the shared lists
Rscript tutorials/ifnb_sketch_verify.R          # ~3 min
python  tutorials/ifnb_sketch_tutorial.py --report  # re-run → prints the R-vs-Python concordance
python  tutorials/generate_sketch_plots.py
```

**What you'll learn:**
- `leverage_score` — Seurat's `LeverageScore`: a rank-50 truncated-SVD hat-matrix
  score that decides which cells are worth keeping in a sketch
- `sketch_data` — Seurat's `SketchData`, both `method="LeverageScore"` and the
  uniform-sampling control that proves the leverage sketch is doing something
  a random sample would not
- `project_data` — Seurat's `ProjectData`: extend a sketch's clustering, UMAP
  and labels back onto every cell the sketch never analysed
- Why leverage has to be checked against something the algorithm was never
  told — rarity by cell type — not just against R's numbers

**Key output figures** (in `tutorials/figures_sketch/`, `r_*` = R Seurat):

| Figure | Description |
|--------|-------------|
| `py_01_leverage_by_type.png` | Mean leverage per cell type, rarest to most common |
| `py_02_sketch_enrichment.png` | Leverage sketch vs uniform draw, enrichment by type |
| `py_03_leverage_vs_r.png` | Per-cell leverage score, truecell vs R |
| `py_04_rarity.png` | Leverage vs cell-type abundance |
| `py_05_projected_umap.png` | The sketch's UMAP and labels, projected onto all 13,999 cells |

**Accuracy vs R** (13,999 cells, exact-regime leverage).

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell with #407, 22 Dec 2026).**

| Comparison | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| Leverage, exact regime — per-cell Spearman vs R | **1.000000** (max abs diff 4.7e-6) | **1.000000** (max abs diff 4.7e-6) |
| Leverage, sketched regime — per-cell Spearman vs R | 0.956 (5.5.1 draws in another order) | **1.000000** (max abs diff 1.7e-13) |
| Does leverage track rarity? Spearman(mean leverage, type size) | truecell −0.918 · R −0.918 | truecell −0.918 · R −0.918 |
| `project_data` labels — per-cell agreement with R | **100 %** on R's sketch, exact neighbours (94.7 % with each tool's own sketch) | **100 %** on R's sketch, exact neighbours (99.7 % with each tool's own sketch) |
| `project_data` accuracy vs held-out annotations | truecell 0.9067 · R 0.8991, each from its own sketch; 0.8993 each from R's | truecell 0.9067 · R 0.9070, each from its own sketch; 0.9067 each from R's |

R's own sketch draw differs between the two versions (370 of its 2,000
leverage-sketch cells are shared), which is why the own-sketch rows differ; handed
the same sketch, the tools agree on every cell under both. Seurat 5.5.1 drew its random
matrices in another order; truecell draws them as 6.0.1 does (#407), and samples the
same 2,000 cells. (The exact-regime max abs diff was 3.4e-6 at
delivery, 8c1f6ae, 19 Jul, and 4.0e-6 at d4e6429, 16 Sep; it reads 4.7e-6 on
21 Dec. Not bisected: #165's vst loess, which swapped one variable feature on
ifnb, most likely moved it last, but `truecell/sketch.py` changed in between too.)

**Found and fixed two defects** — `leverage_score` whitened against the full
matrix rank instead of Seurat's rank-50 truncation, which flattened the
sampling weights until leverage sampling was indistinguishable from uniform
sampling. And `project_data` transferred labels through integration anchors,
which is not what Seurat does and costs exactly what sketching exists to
remove — the wrong version even scored higher, which is why it survived
review until this tutorial checked the mechanism, not just the number.

---

## Tutorial 13 — The Object Model Itself (R vs Python)

> **Walkthrough:** [`objects_vignette.md`](objects_vignette.md)

Every other tutorial compares an *algorithm*. This one compares the
**container** — the accessors, the v5 layer machinery, and the bookkeeping
that Seurat's own command cheat sheet is made of. Same PBMC 3k object as
Tutorial 1.

```bash
python tutorials/pbmc3k_objects_tutorial.py     # downloads ~24 MB on first run
Rscript tutorials/pbmc3k_objects_verify.R       # writes r_anchors.json
python tutorials/pbmc3k_objects_tutorial.py --report  # now prints the side-by-side table
python tutorials/generate_objects_plots.py      # figures
```

**What you'll learn:**
- `layers` / `layer_data` / `split_layers` / `join_layers` — Seurat's v5
  layered `Assay`: `Layers`, `LayerData`, `split`, `JoinLayers`
- `fetch_data` — Seurat's `FetchData`, including addressing an embedding
  column by its reduction `Key` (`PC_1`)
- `idents` / `which_cells` / `rename_idents` / `subset` — Seurat's identity
  machinery, compared cell-by-cell and in order, not just by count
- `obj.commands` — Seurat's `Command()` log, and why it is a lookup table
  users query rather than decoration
- Why almost nothing here is stochastic — 82 of 91 anchors are compared with
  no tolerance at all (the other nine are floats, compared at a relative
  tolerance, and on 21 Dec all nine are equal as written), which is what makes
  this the sharpest net in the series

**Key output figures** (in `tutorials/figures_objects/`):

| Figure | Description |
|--------|-------------|
| `py_01_split_join.png` | The `split` → `JoinLayers` round trip, before and after |
| `py_02_concordance.png` | Anchors matching R, by section |
| `py_03_nn_degree.png` | kNN graph degree distribution, truecell vs R |

**Accuracy vs R** (2,700 cells × 13,714 genes, 91 anchors total).

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at cb68821, 21 Dec 2026).**

| Comparison | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| Anchors matching Seurat exactly | **91 / 91** | **91 / 91** |
| Cells — order-sensitive md5 of the barcode vector | identical | identical |
| `nCount_RNA` total | **6,386,518** on both | **6,386,518** on both |
| `FetchData` — `CD3E` column total | **2,831.901591** on both | **2,831.901591** on both |
| `split` → `JoinLayers` round trip | identity — name, cell order and matrix restored | identity — name, cell order and matrix restored |
| kNN / SNN graph edges | `RNA_nn` 54,000, `RNA_snn` 198,616 on both | `RNA_nn` 54,000, `RNA_snn` 198,616 on both |

`RNA_snn` was 199,616 before #165's vst loess swapped 2 of the 2,000 shared variable features.

**Found and fixed eleven defects** — the layered assay's `split`/`JoinLayers`
pair returned the right numbers in the wrong columns, silently; `FetchData`
returned sparse-matrix objects instead of expression values on the
most-called accessor in the library; and the command log and `orig.ident`
had never been wired up at all. All eleven are fixed in the same pull request
as this tutorial; two further neighbour-graph differences it found but did
not fix were closed later, in PR #55.

---

## Tutorial 14 — Spatial Statistics & the Spatial Container (R vs Python)

> **Walkthrough:** [`svf_vignette.md`](svf_vignette.md)

The spatial **container** — `FOV`, `Centroids`, `Segmentation` — and the one
spatial **statistic** in the library, `FindSpatiallyVariableFeatures`,
neither of which [Tutorial 5](xenium_spatial_tutorial.md) checked against R.
Same Xenium mouse-brain slide.

```bash
python  tutorials/xenium_svf_tutorial.py    # writes anchors + cells.txt
Rscript tutorials/xenium_svf_verify.R       # needs Rfast2
python  tutorials/xenium_svf_tutorial.py --report
python  tutorials/generate_svf_plots.py
```

**What you'll learn:**
- `create_centroids` / `create_fov` / `create_segmentation` — Seurat's
  `CreateCentroids`/`CreateFOV`/`CreateSegmentation`, down to auto-radius and
  closed-ring polygon behaviour
- `find_spatially_variable_features` — Seurat's
  `FindSpatiallyVariableFeatures(selection.method="moransi")`, evaluated in row
  blocks so the full n×n weight matrix — 10.7 GB on this slide — is never
  built
- Why a statistic has to match its *weights*, not just look plausible: a
  k-nearest-neighbour approximation scored Pearson 0.986 against R and still
  missed 3 of R's top 10 genes

**Key output figures** (in `tutorials/figures_svf/`):

| Figure | Description |
|--------|-------------|
| `py_01_moransi_vs_r.png` | Moran's I per gene, both weightings against Seurat |
| `py_02_top_n_overlap.png` | Recovery of Seurat's top-N gene ranking |
| `py_03_spot_radius.png` | The centroid spot radius, before and after |

**Accuracy vs R** (36,602 cells × 248 genes, 39 anchors total).

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at cb68821, 21 Dec 2026).**

| Comparison | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| Anchors matching Seurat exactly | **39 / 39** | **39 / 39** |
| Moran's I per gene vs R (2,000-cell shared subset) | max abs diff **1.6e-14**, Pearson 1.0000000000 | max abs diff **1.6e-14**, Pearson 1.0000000000 |
| Moran's I — Seurat's top 10 recovered | **10 / 10**, same order | **10 / 10**, same order |
| `Centroids.radius()` — auto radius vs `.AutoRadius` | 42.82543 vs 42.82543 | 42.82543 vs 42.82543 |

Not re-measured on 21 Dec: full-slide Moran's I with R's exact weights takes
truecell 5.3 s and 0.95 GB, where Seurat needs a 10.7 GB dense matrix (truecell's
own cost, from e071b34, 19 Jul 2026; no Seurat version enters it).

**Found and fixed three defects** — Moran's I was computed on a
k-nearest-neighbour graph instead of Seurat's row-standardised inverse-square
weights, answering a different question under the same name; `Centroids`
never received a radius, which silently disabled every true-to-scale spot
renderer; and `Segmentation` stored polygons open where R closes them. Two
further divergences — the permutation p-value and the FOV `Key` string — are
left standing on purpose, and the reasoning is in the vignette.

---

## Tutorial 15 — The Differential-Expression Test Suite (R vs Python)

> **Walkthrough:** [`de_vignette.md`](de_vignette.md)

All **nine** `find_markers` tests against `FindMarkers`, on a shared cell
assignment so no clustering difference can pose as a DE difference. Runs on
two clusters (683 and 480 cells) from PBMC 3k.

```bash
python  tutorials/pbmc3k_de_tutorial.py     # writes groups.csv and py_<test>.csv
Rscript tutorials/pbmc3k_de_verify.R        # needs MAST + DESeq2
python  tutorials/pbmc3k_de_tutorial.py --report
python  tutorials/generate_de_plots.py
```

**What you'll learn:**
- `find_markers(test_use=...)` — all nine of Seurat's tests: `wilcox` · `t` ·
  `bimod` · `LR` · `negbinom` · `poisson` · `roc` · `mast` · `deseq2`
- Why `avg_log2FC`'s pseudocount placement matters beyond the number it
  reports — it feeds `logfc_threshold`, so a formula error changes **which
  genes come back**, not just how they're described
- Why `mast` is written from the published methods rather than a call to the R
  package, and what it took for `deseq2`, on pydeseq2, to give DESeq2's answer

**Key output figures** (in `tutorials/figures_de/`):

| Figure | Description |
|--------|-------------|
| `py_01_log2fc_vs_r.png` | `avg_log2FC`, before and after, vs R |
| `py_02_threshold_impact.png` | Genes returned at each `logfc_threshold`, truecell vs R |
| `py_03_test_concordance.png` | The eight tests that return a p-value, against Seurat |

**Accuracy vs R** (13,714 shared genes).

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at d141dff, 22 Dec 2026; `mast` as of #374, the same day).**

| Comparison | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| `avg_log2FC` vs Seurat, all genes | max abs diff **1.78e-15** | **0**, bit-identical |
| Tests reproducing Seurat's top 50 genes | **8 of 8** p-value tests (`roc` is AUC-scored) | **8 of 8** p-value tests (`roc` is AUC-scored) |
| `wilcox` / `t` / `bimod` / `LR` — p-value Spearman | 1.000000 / 0.999972 / 0.999995 / 0.999981 | 1.000000 / 0.999972 / 0.999997 / 0.999981 |
| `wilcox` p-values, all genes (presto's statistic, #236) | to **1.4e-13** relative | to **1.4e-13** relative |
| `mast` p-values, all genes (with MAST's default priors, #374) | to **5.2e-5** relative | to **5.2e-5** relative |
| `negbinom` / `poisson` p-values, 11,357 genes (started and stopped as R's fits are, #235) | to **1.2e-9** / **3.3e-11** relative | to **1.2e-9** / **3.3e-11** relative |
| `deseq2` — Spearman, detected >5 % | **0.9999984**; 718 of Seurat's 720 genes at `p_val_adj` < 0.05, none extra | **0.9999984**; 718 of Seurat's 720 genes at `p_val_adj` < 0.05, none extra |

The clusters moved from 703/480 to 683/480 cells with #165's vst loess and #169's `scale_data` clip; on the old clusters the DE code gives the same output as before.

**Found and fixed two defects** — `avg_log2FC` put Seurat's pseudocount on
the group *mean* rather than the group *sum* (Seurat 4's formula, not
Seurat 5's), which floored every fold change and changed which genes
`logfc_threshold` returned; and `negbinom` ran a moment-dispersion
likelihood-ratio test where Seurat runs an ML-dispersion Wald test.

---

## Tutorial 16 — Out of Core: `LazyMatrix` against BPCells (R vs Python)

> **Walkthrough:** [`lazy_vignette.md`](lazy_vignette.md)

Not a port comparison — there is no `LazyMatrix` inside Seurat to match
value-for-value. Instead: does each tool's out-of-core path agree with its
**own** in-memory path, and what does each format cost. Same PBMC 3k counts.

```bash
python tutorials/lazy_bpcells_tutorial.py       # writes anchors + cell list
Rscript tutorials/lazy_bpcells_verify.R         # needs BPCells (not on CRAN)
python tutorials/lazy_bpcells_tutorial.py --report
python tutorials/generate_lazy_plots.py
```

**What you'll learn:**
- `write_lazy_matrix` / `open_lazy_matrix` — truecell's on-disk backend,
  against Seurat's BPCells (`write_matrix_dir`/`open_matrix_dir`)
- Streaming `LogNormalize` / `VST` / `ScaleData` over an on-disk layer without
  ever densifying the whole matrix
- Why "agrees with R to 1e-14" is not the same claim as "agrees with itself" —
  BPCells computes in single precision, so **Seurat's own** on-disk and
  in-memory runs disagree and select a different variable feature; truecell's
  two paths are bit-identical

**Key output figures** (in `tutorials/figures_lazy/`):

| Figure | Description |
|--------|-------------|
| `py_01_self_consistency.png` | Each tool's on-disk run against its own in-memory run |
| `py_02_memory.png` | Peak memory, sparse vs lazy, before and after the fix |
| `py_03_storage.png` | On-disk size: truecell `LazyMatrix` vs BPCells |

**Accuracy vs R** (13,714 genes × 2,638 cells).

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at cb68821, 21 Dec 2026).**

| Comparison | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| Anchors matching Seurat | **15 / 15** (8 exact) | **15 / 15** (8 exact) |
| `variance.standardized`, out of core vs Seurat in memory | 2.6e-13 | 2.6e-13 |
| Variable features shared with Seurat's in-memory run | 1999 / 2000 (the other an exact tie) | 1999 / 2000 (the same tie) |
| truecell on-disk vs in-memory, normalised values | **0 — bit-identical** (Seurat's own: 1.02e-06) | **0 — bit-identical** (Seurat's own: 1.02e-06) |
| truecell on-disk vs in-memory, variable features agreeing | **2000 / 2000** (Seurat's own: 1999 / 2000) | **2000 / 2000** (Seurat's own: 1999 / 2000) |
| DE tests supported out of core | **all 8** (Seurat's IterableMatrix: `wilcox` only) | **all 8** (Seurat's IterableMatrix: `wilcox` only) |

**Found and fixed seven defects** — five functions densified an entire
on-disk layer on read, so going out of core made peak memory **worse**, not
better; object construction ended laziness before any analysis could run; and
a NumPy LOESS fit was chaotically dependent on sort order, moving fitted
values by up to 28.8 % under a 1e-15 input nudge. All are pre-existing bugs
this tutorial was the first to notice, not consequences of going out of core.

---

## Tutorial 17 — Visium: the Spatial Container (R vs Python)

> **Walkthrough:** [`visium_vignette.md`](visium_vignette.md)

The Visium loader and container — and the first tutorial in the series where
**Seurat is the one that's wrong**. 2,695 in-tissue spots, 10x
`V1_Mouse_Brain_Sagittal_Anterior`.

```bash
python  tutorials/visium_tutorial.py    # downloads the bundle (~64 MB)
Rscript tutorials/visium_verify.R
python  tutorials/visium_tutorial.py --report
python  tutorials/generate_visium_plots.py
```

**What you'll learn:**
- `load_visium` — Seurat's `Load10X_Spatial`/`Read10X_Image`, including the
  headerless Space Ranger 1.1.0 `tissue_positions_list.csv` layout
- `VisiumV2.radius()` — reachable where Seurat's own `Radius()` returned `NULL`
  on its current-generation Visium class until 5.6.0
- Why the Visium slide's fixed 100 µm spot pitch settles, from geometry alone
  and without consulting either tool, that Seurat stores a **diameter** in a
  slot named **radius** — and why truecell deliberately does not match that

**Key output figures** (in `tutorials/figures_visium/`):

| Figure | Description |
|--------|-------------|
| `py_01_radius_geometry.png` | Spot spacing and the diameter-vs-radius geometry |
| `py_02_spots_on_tissue.png` | Spots plotted on the tissue image |
| `py_03_pca_isolation.png` | As first measured (fec3832, 20 Jul 2026, Seurat 5.5.1): the PCA gap isolated to the upstream feature-selection difference (closed since by #165) |

**Accuracy vs R** (2,695 spots × 32,285 genes).

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell at cb68821, 21 Dec 2026).**

| Comparison | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| Anchors matching Seurat | **26 / 26** (17 exactly) | **26 / 26** (17 exactly) |
| Spot coordinates | max\|dx\| = max\|dy\| = **0** | max\|dx\| = max\|dy\| = **0** |
| Tissue image, corner pixel · mean (float32 rounding) | **1.68e-08** · 1.74e-08 | **1.68e-08** · 1.74e-08 |
| Variable features shared | **2000 / 2000** | **2000 / 2000** |
| PCA stdev (head), max relative diff | **3.2e-15** | **7.8e-15** |
| `radius()` ratio, truecell vs Seurat (deliberate) | **2.000000** | **2.000000** |
| `Radius()` on a `VisiumV2` | `NULL` | a value (method added in 5.6.0) |

The PCA row was 1.9e-3 just before #165 (e2e2f8d, re-run against the 21 Dec Seurat 6.0.1 reference), when the two tools shared 1,995 of 2,000 variable features; #165's vst loess made both pick the same 2,000 (5f66345: 3.7e-15). Given Seurat's own 2,000 features, e2e2f8d's PCA already agreed to 4.0e-15.

**Found one truecell bug and aligned three defaults to Seurat** — the tissue
image came back 255× apart depending on whether matplotlib or Pillow was
installed, from the same file; and the in-tissue filter, image resolution and
image key defaults were changed to match Seurat's (`filter_by_tissue=True`,
`lowres`, `"slice1"`). Seurat's own radius bug — a diameter stored in a slot
named radius (and, until 5.6.0, `Radius()` returning `NULL` on `VisiumV2`) — is reported,
not matched.

---

## Tutorial 18 — Anchor Internals: CCA & RPCA (R vs Python)

> **Walkthrough:** [`anchors_vignette.md`](anchors_vignette.md)

[Tutorial 8](integration_vignette.md) compares the **clusterings** integration
produces. This one compares the **anchors** underneath them — which
mutual-nearest-neighbour pairs each tool calls an anchor, what score it gives
them, and what the corrected expression comes out as — on both the v4
(`FindIntegrationAnchors`/`IntegrateData`) and v5 (`IntegrateLayers`) paths.
ifnb, 2,400 cells (v4) and the full 13,999 (v5).

```bash
Rscript tutorials/export_seuratdata.R ifnb     # one-time counts export
python  tutorials/anchors_tutorial.py          # writes the cell list + HVGs
Rscript tutorials/anchors_verify.R             # writes the Seurat anchors
python  tutorials/anchors_tutorial.py --report
python  tutorials/generate_anchors_plots.py
```

**What you'll learn:**
- `find_integration_anchors` / `integrate_data` — Seurat's v4
  `FindIntegrationAnchors`/`IntegrateData`, checked anchor-by-anchor rather
  than only by the clustering that follows
- `integrate_layers` — Seurat's v5 `IntegrateLayers`, and why it dispatches to
  a genuinely different algorithm (`IntegrateEmbeddings`) than the v4 path,
  not the same code under a new name
- Reading compiled Seurat internals (`FindWeightsC`, `IntegrateDataC`) by
  calling them directly on controlled input, rather than inferring their
  behaviour from the R wrapper

**Key output figures** (in `tutorials/figures_anchors/`):

| Figure | Description |
|--------|-------------|
| `py_01_anchor_agreement.png` | Anchor recall and precision, truecell vs Seurat |
| `py_02_correction.png` | Corrected expression over the query half, truecell vs Seurat |

**Accuracy vs R** (v4 path, 2,400-cell subsample, 2,000 shared anchor features).

**Measured against R Seurat 5.5.1 and 6.0.1 (truecell with #407, 22 Dec 2026).**

| Comparison | Seurat 5.5.1 | Seurat 6.0.1 |
|---|---:|---:|
| RPCA anchors recovered | **100.0 %** (654/654) | **100.0 %** (654/654) |
| RPCA anchor score, Pearson *r* | **0.99997** (99.5 % identical) | **1.00000** (100.0 % identical) |
| CCA anchors recovered | **99.9 %** (2,856 of 2,860; truecell 2,859) | **100.0 %** (2,859 of 2,859) |
| CCA anchor score, Pearson *r* | 0.99986 (97.5 % identical) | **1.00000** (100.0 % identical) |
| Mean correction, relative difference: CCA · RPCA | 5.1e-05 · 5.2e-06 | **4.3e-10 · 7.4e-11** |

The corrections compare with every neighbour search exact, the one inside `IntegrateData`
too, which takes no `nn.method`; with that one approximate they read 2e-4 and 5e-4.

The v5-path RPCA embedding (full 13,999 cells) matched Seurat on **30 / 30** dims
above \|r\| = 0.99 (86e0df8, 25 Jul 2026, Seurat 5.5.1; not re-measured on 21 Dec);
this tutorial does not re-run the [integration tutorial](integration_vignette.md)'s v5 path.

The anchor counts were CCA 2,814 (Seurat 5.5.1) / 2,815 (Seurat 6.0.1 and truecell)
and RPCA 649 (all three) before #165's vst loess changed 7 of the 2,000 anchor
features both tools read.

**Found and fixed eighteen defects across two rounds** — the dominant one was
`RunCCA` standardizing each cell where truecell L2-normalized it, which rotates
the whole anchor space; on the v5 path, `integrate_layers` was silently
running v4's `IntegrateData` behind the v5 `IntegrateEmbeddings` name, and
`run_pca`'s randomized SVD drifted enough in its trailing components to
corrupt reciprocal PCA, which standardizes per-dimension and is not rotation
invariant. RPCA now agrees with Seurat on every v4 anchor, and on all 30 v5
embedding dimensions, up from 1 of 30 (the 30/30 measured at 86e0df8, 25 Jul
2026; not re-measured on 21 Dec).

---

## Tutorial 19 — Several Samples with SCTransform: Counts to Markers (R vs Python)

> **Walkthrough:** [`sct_integration_vignette.md`](sct_integration_vignette.md)

The multi-sample route on one page: raw counts of ifnb's two samples, `sctransform` by
sample, PCA, CCA integration on the residuals, clusters, `prep_sct_find_markers`, marker
genes, and the response to interferon inside one cluster. It says when to choose this rather
than log-normalization, and why corrected counts are not reads.

```bash
Rscript tutorials/export_seuratdata.R ifnb                   # one-time counts export
python  tutorials/ifnb_sct_integration_tutorial.py           # the route; writes the clusters
Rscript tutorials/ifnb_sct_integration_verify.R              # Seurat's side
python  tutorials/ifnb_sct_integration_tutorial.py --report  # the comparison
python  tutorials/generate_sct_integration_plots.py          # Truecell figures
```

**Accuracy vs R** (Seurat 6.0.1, exact neighbours, 28 Dec 2026): the same 3,000 variable genes,
identical clusters before and after integration, and the same 30,081 marker rows.

---

## Tutorial 20 — Mapping onto an SCT-Integrated Reference (R vs Python)

> **Walkthrough:** [`sct_reference_vignette.md`](sct_reference_vignette.md)

Three panc8 technologies become one reference (`prep_sct_integration`,
`find_integration_anchors` and `integrate_data` with `normalization_method="SCT"`), and the
SMART-seq2 cells, held out, are mapped onto it. [Tutorial 9](refmap_vignette.md) maps the same
query onto one technology after log-normalization.

```bash
Rscript tutorials/export_seuratdata.R panc8                  # one-time counts export
python  tutorials/panc8_sct_reference_tutorial.py            # the route
Rscript tutorials/panc8_sct_reference_verify.R               # Seurat's side
python  tutorials/panc8_sct_reference_tutorial.py --report   # the comparison
python  tutorials/generate_sct_reference_plots.py            # Truecell figures
```

**Accuracy vs R** (Seurat 6.0.1, exact neighbours, 28 Dec 2026): 2,391 of 2,394 labels the same,
98.37 % and 98.33 % of them right. The gap comes from five genes whose fit R loses to an error; the
walkthrough shows it.

---

## End-to-end example: your own data

> **Walkthrough:** [`run_scrna_pipeline.md`](run_scrna_pipeline.md)

Not a fidelity check. It runs the standard pipeline (QC, LogNormalize, variable
features, PCA, neighbours, Louvain clusters, UMAP, Wilcoxon markers) on a 10x
folder, an `.h5ad` file or the built-in PBMC 3k, and writes files someone else
can use: `cell_metadata.csv`, `markers_all.csv`, `markers_top.csv`, a UMAP,
feature and dot plot, `summary.json`, and with `--h5ad` an `analysis.h5ad`.

```bash
python tutorials/run_scrna_pipeline.py                                  # built-in PBMC 3k
python tutorials/run_scrna_pipeline.py --input path/to/10x_matrix_dir  # your own 10x data
python tutorials/run_scrna_pipeline.py --input data.h5ad --h5ad       # AnnData in, AnnData out
python tutorials/run_scrna_pipeline.py --help                          # every flag
```

Output goes to `tutorials/output/` unless you pass `--output-dir`. On PBMC 3k it
ends with 2,638 cells and 9 clusters, as Tutorial 1 does. Contributed by Jing Lin
(#159).

---

## R Seurat → Truecell API Quick Reference

| Task | R (Seurat) | Python (Truecell) |
|------|-----------|-----------------|
| Create object | `CreateSeuratObject(counts, min.cells, min.features)` | `create_truecell_object(counts, min_cells, min_features)` |
| % mito genes | `PercentageFeatureSet(pbmc, pattern="^MT-")` | `percentage_feature_set(pbmc, pattern=r"^MT-")` |
| Normalize | `NormalizeData(pbmc, method, scale.factor)` | `normalize_data(pbmc, normalization_method, scale_factor)` |
| CLR (ADT) | `NormalizeData(pbmc, method="CLR", margin=2)` | `normalize_data(pbmc, normalization_method="CLR", margin=2)` |
| SCTransform | `SCTransform(pbmc, vars.to.regress="percent.mt")` | `sctransform(pbmc, vars_to_regress=["percent.mt"])` |
| HVGs | `FindVariableFeatures(pbmc, selection.method, nfeatures)` | `find_variable_features(pbmc, selection_method, nfeatures)` |
| Scale | `ScaleData(pbmc, features)` | `scale_data(pbmc, features)` |
| PCA | `RunPCA(pbmc, features, npcs)` | `run_pca(pbmc, features, n_pcs)` |
| Supervised PCA | `RunSPCA(pbmc, graph="wsnn")` | `run_spca(pbmc, graph="wsnn")` |
| GLM-PCA | `RunGLMPCA(pbmc, L=10)` | `glm_pca(pbmc, n_components=10)` — Poisson; `family="nb"` for negative binomial |
| Neighbors | `FindNeighbors(pbmc, dims)` | `find_neighbors(pbmc, dims, k_param)` |
| Cluster | `FindClusters(pbmc, resolution)` | `find_clusters(pbmc, resolution, algorithm)` |
| UMAP | `RunUMAP(pbmc, dims)` | `run_umap(pbmc, dims)` |
| Harmony integration | `RunHarmony(pbmc, "batch")` | `run_harmony(pbmc, "batch")` / `integrate_layers(pbmc, method="harmony", group_by="batch")` |
| CCA/RPCA anchors | `FindIntegrationAnchors(list, reduction="cca")` → `IntegrateData(anchors)` | `find_integration_anchors(objs, reduction="cca")` → `integrate_data(anchors)` |
| CCA/RPCA layers | `IntegrateLayers(obj, method=CCAIntegration)` | `integrate_layers(obj, method="cca", group_by="batch")` (or `"rpca"`) |
| Transfer anchors | `FindTransferAnchors(reference, query, reduction="pcaproject")` | `find_transfer_anchors(reference, query, reduction="pcaproject")` (or `"cca"`) |
| Transfer labels | `TransferData(anchors, refdata=reference$celltype)` | `transfer_data(anchors, refdata="celltype")` |
| Project into reference UMAP | `ProjectUMAP(query, query.reduction="ref.pca", reference, reference.reduction="pca", reference.dims=<the anchors' dims>, reduction.model="umap")` | `project_umap(query, reference, query_reduction="ref.pca")` (over the anchors' dims, which `ref.pca` records; without `query_reduction` it projects the query's `data` first) |
| Map query (annotate + place) | `MapQuery(anchors, query, reference, refdata=list(id="celltype"), reference.reduction="pca", reduction.model="umap")` | `map_query(anchors, refdata="celltype")` |
| Leverage scores | `LeverageScore(obj)` | `leverage_score(obj)` |
| Sketch a large dataset | `SketchData(obj, ncells=5000, method="LeverageScore")` | `sketch_data(obj, ncells=5000)` |
| Project sketch → full data | `ProjectData(obj, sketched.assay="sketch", reduction="pca")` | `project_data(full, sketch, refdata={"cluster_full": "seurat_clusters"})` |
| Matrix to disk (out-of-core) | `write_matrix_dir(mat, "counts.mat")` (BPCells) | `write_lazy_matrix(mat, "counts.mat")` |
| Open on-disk matrix | `open_matrix_dir("counts.mat")` (BPCells) | `open_lazy_matrix("counts.mat")` |
| Demultiplex hashtags | `HTODemux(obj, assay="HTO")` | `hto_demux(obj, assay="HTO")` — both default to `kfunc="clara"` |
| Demultiplex (MULTI-seq) | `MULTIseqDemux(obj, assay="HTO")` | `multiseq_demux(obj, assay="HTO")` |
| Perturbation signature | `CalcPerturbSig(obj, gd.class="gene", nt.cell.class="NT")` | `calc_perturb_sig(obj, labels="gene", nt_class="NT")` |
| Mixscape (CRISPR KO calls) | `RunMixscape(obj, labels="gene", nt.class.name="NT")` | `run_mixscape(obj, labels="gene", nt_class="NT")` |
| Mixscape LDA (guide separation) | `MixscapeLDA(obj, labels="gene", nt.label="NT")` | `mixscape_lda(obj, labels="gene", nt_class="NT")` |
| Mixscape perturbation score | `PlotPerturbScore(obj, target.gene.ident="IFNGR2")` | `plot_perturb_score(obj, target_gene_ident="IFNGR2")` |
| Mixscape DE heatmap | `MixscapeHeatmap(obj, ident.1="NT", ident.2="IFNGR2 KO")` | `mixscape_heatmap(obj, ident_1="NT", ident_2="IFNGR2 KO")` |
| Markers | `FindMarkers(pbmc, ident.1)` | `find_markers(pbmc, ident_1)` |
| All markers | `FindAllMarkers(pbmc, only.pos, logfc.threshold)` | `find_all_markers(pbmc, only_pos, logfc_threshold)` |
| Conserved markers | `FindConservedMarkers(pbmc, ident.1, grouping.var)` | `find_conserved_markers(pbmc, ident_1, grouping_var)` |
| Pseudobulk | `AggregateExpression(pbmc, group.by)` | `aggregate_expression(pbmc, group_by)` |
| DESeq2 DE | `FindMarkers(pbmc, test.use="DESeq2")` | `find_markers(pbmc, ident_1, test_use="deseq2")`; `sample_col=` sums each sample's cells first |
| MAST hurdle DE | `FindMarkers(pbmc, test.use="MAST")` | `find_markers(pbmc, ident_1, test_use="mast")` |
| Bimodal LRT DE | `FindMarkers(pbmc, test.use="bimod")` | `find_markers(pbmc, ident_1, test_use="bimod")` |
| Rename idents | `RenameIdents(pbmc, new.ids)` | `pbmc.rename_idents(mapping_dict)` |
| Subset cells | `subset(pbmc, subset = condition)` | `pbmc.subset(cells=keep_list)` |
| Add assay | `pbmc[["ADT"]] <- CreateAssayObject(counts)` | `obj.assays["ADT"] = create_assay5_object(counts, feature_names=proteins, cell_names=obj.cell_names(), key="adt_")` |
| Switch assay | `DefaultAssay(cbmc) <- "ADT"` | `feature_plot(..., assay="ADT")` |
| Access metadata | `pbmc@meta.data` | `pbmc.meta_data` |
| Access assay | `pbmc[["RNA"]]` | `pbmc.assays["RNA"]` |
| HVF statistics | `HVFInfo(pbmc[["RNA"]])` | `pbmc.assays["RNA"].meta_data` |
| Active idents | `Idents(pbmc)` | `pbmc.idents` |

### Beyond PCA — supervised PCA and GLM-PCA

Two reductions that answer questions PCA cannot. Both store a `DimReduc` exactly
as `run_pca` does, so `find_neighbors`, `find_clusters` and `run_umap` take them
with a `reduction=` argument and nothing else changes.

```python
from truecell import run_spca, glm_pca, find_neighbors, run_umap

# Supervised PCA: the gene axes that best explain a graph you already trust.
find_multi_modal_neighbors(cbmc, reduction_list=["pca", "apca"])   # builds "wsnn"
run_spca(cbmc, graph="wsnn", npcs=50)
run_umap(cbmc, reduction="spca", dims=range(30))

# GLM-PCA: a Poisson fit straight on the raw counts — no log, no pseudocount.
glm_pca(pbmc, n_components=10)
find_neighbors(pbmc, reduction="glmpca", dims=range(10))
print(pbmc.reductions["glmpca"].misc["converged"])

# Negative binomial for over-dispersed counts; θ is estimated by ML.
glm_pca(pbmc, n_components=10, family="nb")
print(pbmc.reductions["glmpca"].misc["theta"])          # the fitted dispersion
```

**`run_spca`** maximises `vᵀXᵀGXv` where PCA maximises `vᵀXᵀXv` — the same problem
with the identity swapped for a cell-cell graph `G`. So it finds the gene
directions that reproduce a neighbourhood structure you have already decided is
the right one (typically the WNN graph, which knows about protein as well as RNA).
Hand it `G = I` and you get PCA back exactly. Its value is that the result is a
plain linear map from genes to components, so a query dataset can be projected
into a reference's space with one matrix multiply — which is why Azimuth maps onto
sPCA and not PCA.

**`glm_pca`** models counts as counts. The standard pipeline log-normalises and
then runs PCA, which quietly assumes constant-variance Gaussian data; a gene
averaging 0.1 UMIs and one averaging 100 do not have remotely comparable noise,
and the pseudocount you add to survive `log(0)` distorts exactly the
low-expression genes where most of the zeros are. GLM-PCA drops the transform and
fits `log μ = a[g] + o[c] + U·Vᵀ` with a Poisson likelihood, holding the log
library size as a fixed offset so sequencing depth is a known quantity rather than
something the factors have to spend themselves discovering.

Real UMI counts are usually noisier than Poisson allows — the same gene in two
copies of one cell state still varies more than the mean — and a handful of such
genes will dominate a Poisson fit. `family="nb"` swaps in a negative binomial,
`Var = μ + μ²/θ`, with a single shared dispersion `θ` estimated by maximum
likelihood alongside the factors (pass `optimize_theta=False` and a `theta=` to
pin it). As `θ → ∞` it collapses back onto Poisson. The fitted `θ` lands in
`misc["theta"]`.

> Two things to know. `glm_pca` fits densely in genes × cells, so pass a few
> thousand variable features, as you would to `run_pca`. And it warns when it was
> still improving after `max_iter` rounds, with `misc["converged"]` `False`: raise
> `max_iter`. (With `family="nb"` and `θ` being estimated, the deviance is re-scaled
> as `θ` moves, so `misc["deviance"]` can only be compared from one round to the next
> when you pin `θ` with `optimize_theta=False`.) With `family="nb"` a second warning
> names a gene and a cell when the fit expects far more counts there than any gene has;
> don't trust the factors of such cells, or fit them with `family="poisson"`.

### Integrating datasets — Harmony, CCA, RPCA

Two batches of the same tissue rarely line up: a shared cell type sits in a
different place in each dataset's PCA, so cells cluster by batch before they
cluster by biology. Truecell offers two remedies.

**Harmony** (`run_harmony`) corrects an embedding you already have — it takes the
joint PCA and iteratively pulls the batches together while keeping cell types
apart. It is fast and needs only a `group_by` column.

**Anchor integration** (Seurat's CCA/RPCA) works from scratch, without assuming
the datasets even share a coordinate system. It builds a *shared* space for a
pair of datasets — by canonical correlation (`reduction="cca"`, the SVD of the
cross-covariance) or reciprocal PCA (`reduction="rpca"`) — then keeps only the
*mutual* nearest neighbours across datasets as **anchors**: cell *i* here and
cell *j* there, each among the other's closest matches, are almost certainly the
same state seen twice. Anchors are scored for neighbourhood consistency, filtered
against the raw expression, and then used to pull every query dataset onto the
reference.

```python
from truecell import (
    find_integration_anchors, integrate_data, integrate_layers,
    run_harmony, scale_data, run_pca, find_clusters, run_umap,
)

# --- Harmony: correct an existing joint PCA in place -------------------------
run_harmony(pbmc, group_by="batch")             # stores reductions["harmony"]
run_umap(pbmc, reduction="harmony", dims=range(30))

# --- CCA/RPCA anchors: a list of per-batch objects → a corrected assay -------
# reduction="rpca" also works; it reads each object's own run_pca() result
anchors = find_integration_anchors([ref, query], reduction="cca")
merged = integrate_data(anchors)                # active assay is now "integrated"
scale_data(merged)
run_pca(merged)                                 # clusters by cell type, not batch
find_clusters(merged, resolution=0.5)

# --- One-call Seurat v5 path: split one object by batch, integrate, embed ----
integrate_layers(pbmc, method="cca", group_by="batch", new_reduction="integrated")
run_umap(pbmc, reduction="integrated", dims=range(30))
```

**`find_integration_anchors`** links every pair of datasets, and `integrate_data`
combines them in Seurat's order: the closest pair first, the smaller corrected onto
the larger. With `reference=` every other dataset is anchored to that one and
corrected onto it, which is faster with many datasets. **CCA** shines
when the datasets share structure but differ globally (cross-species, cross-
technology); **RPCA** is stricter and faster, a better fit when the batches are
already similar or very large. Both return the same `IntegrationAnchors`, which
is also what v0.3.0's reference mapping is built to consume. As in Seurat, each
object is scaled on the anchor features inside the call (`scale=True`), so
objects that each scaled their own variable features go in as they are.

> The correction is applied to the log-normalised `data` of the shared anchor
> features and stored as an `"integrated"` assay — so `scale_data` + `run_pca`
> on it is the natural next step. The dataset the others are corrected onto is left
> untouched.

### Reference mapping — annotating a query from an atlas

Integration mixes several datasets into one shared space. Reference mapping is
the asymmetric cousin: you keep an annotated atlas fixed and *borrow* its labels
for a new, unlabelled dataset. The anchor machinery is the same — build a shared
space, find mutual nearest neighbours, score and filter them — but the reference
is never moved and the anchors carry information *reference → query*.

```python
from truecell import find_transfer_anchors, transfer_data

# reference: annotated atlas (has a "celltype" column), normalized, with
# variable features. query: new, unlabelled, normalized. The query needs no
# scale_data: it is scaled with the reference's means and SDs, as in Seurat.
anchors = find_transfer_anchors(reference, query, reduction="pcaproject")

# Classification: predict the query's cell types from the reference labels.
pred = transfer_data(anchors, refdata="celltype")
query.add_meta_data(pred["predicted.id"], col_name="predicted.celltype")
query.add_meta_data(pred["prediction.score.max"], col_name="prediction.score")
# pred also has one prediction.score.<class> column per reference class.

# Imputation: carry reference expression (features × ref-cells) onto the query.
ref_expr = reference.get_assay().layer_data("data", features=["CD3D", "MS4A1"])
imputed = transfer_data(anchors, refdata=ref_expr, refdata_features=["CD3D", "MS4A1"])
```

**`reduction="pcaproject"`** (the default) projects the query through the
*reference's* PCA loadings — the principal axes are learned once on the reference
and the query is pushed through the same map. Because those axes never saw the
query, batch-specific structure the reference lacks simply lands nowhere, which
is what makes projection robust for annotation. **`reduction="cca"`** learns a
joint space instead, for the harder cross-modality / cross-species cases.

> `transfer_data` weights each query cell's anchors with the same
> distance-weighted, score-scaled Gaussian kernel `integrate_data` uses, so a
> query cell surrounded by confident, consistent anchors of one type gets a
> high `prediction.score.max`; one between two types gets a low score you can filter
> on. A cell of a type the reference lacks can score high too, so check marker genes in
> the query's own clusters as well.

#### Placing the query in the reference UMAP

Annotating the query is half the job; the other half is *seeing* it on the atlas
you already know how to read. `project_umap` runs the reference's **fitted** UMAP
model in transform-only mode, so the query cells land in the reference's existing
embedding rather than in a fresh, unrelated one. `map_query` composes the whole
workflow — transfer the labels *and* project the UMAP — in a single call.

```python
from truecell import scale_data, run_pca, run_umap, find_transfer_anchors, map_query, project_umap

# The reference needs a fitted PCA + UMAP; run_umap stashes the umap-learn model
# in reference.reductions["umap"].misc["umap_model"] for transform-only projection.
# The query needs only normalize_data: it is scaled with the reference's means
# and SDs.
scale_data(reference)
run_pca(reference)
run_umap(reference, dims=range(30))      # embeds PCs 1-30 of "pca", keeps the model

anchors = find_transfer_anchors(reference, query, reduction="pcaproject")

# One call: transfer_data writes predicted.id / prediction.score.* onto the
# query's metadata, the query's projection is corrected across the anchors, and
# the reference's UMAP model places it.
pred = map_query(anchors, refdata="celltype")
query.reductions["ref.pca"]               # the corrected projection
query.reductions["ref.umap"]              # the query, on the reference's UMAP

# Or just the projection, without label transfer:
project_umap(query, reference)            # -> query.reductions["ref.umap"]
```

`project_umap` takes three steps, as Seurat's `ProjectUMAP` does. It scales the
query's `data` with the *reference's* means and SDs and projects it through the
reference's PCA loadings, as `find_transfer_anchors` does. It finds each query
cell's 30 nearest reference cells there by cosine distance, `ProjectUMAP`'s
defaults, whatever metric the UMAP model was trained with (`k_param`,
`annoy_metric`; `map_query` takes as many as the model was trained with, as
`MapQuery` does).
And the model places each query cell from those neighbours. Where a cell lands
in the PCA does not depend on which other cells are in the query. Its UMAP
coordinates do: umap-learn drops the neighbour weights below the largest
weight in the whole query over the number of epochs, samples the others
against that largest weight, and (for a model trained without a set
`n_epochs`, as `run_umap`'s) runs 30 epochs instead of 100 above 10,000 query
cells. They are also sensitive to the last digits of the
distances, so compare neighbourhoods rather than coordinates. A reference PCA
gene the query lacks is left out with a warning that names it. On its own, `project_umap` places the query
batch shift and all; `map_query` first corrects the projection across the
anchors, as Seurat's `MapQuery` does with `IntegrateEmbeddings`, and searches
the neighbours over the anchors' dimensions. A query cell that resembles
reference T cells is pinned near the reference's T-cell island and optimised to
sit there.

### Sketching — analysing a million cells through a small subset

A huge atlas is mostly redundant: the common states are thousands of near-identical
cells stacked on top of each other, while the rare states — usually the interesting
ones — are a handful of points each. Sketching picks a small, information-dense
subset, does the expensive clustering / UMAP on *that*, and projects the answers
back onto every cell. The subset is drawn by **leverage**, not uniformly: a cell in
a dense redundant cloud has low leverage (drop it and nothing changes), a cell in a
sparse distinctive corner has high leverage (it is the only evidence that corner
exists) — so leverage sampling keeps the rare states a uniform sample would lose.

```python
from truecell import sketch_data, project_data, scale_data, run_pca, run_umap
from truecell.neighbors import find_neighbors
from truecell.clustering import find_clusters

# full: a large, normalized object. Draw a leverage-weighted sketch.
sketch = sketch_data(full, ncells=5000)   # a standalone object; assay -> "sketch"
# full.meta_data["leverage.score"] now holds the per-cell scores.

# Do the heavy analysis on the small sketch.
scale_data(sketch)                        # the sketch, not the full data
run_pca(sketch, n_pcs=30)
find_neighbors(sketch, dims=range(30))
find_clusters(sketch, resolution=0.8)     # -> sketch.meta_data["seurat_clusters"]
run_umap(sketch, dims=range(30))          # keeps the umap-learn model

# Extend the sketch's PCA, UMAP and cluster labels back to *every* cell.
project_data(full, sketch, refdata={"cluster_full": "seurat_clusters"})
full.reductions["pca.full"]               # every cell in the sketch's PC space
full.reductions["ref.umap"]               # every cell on the sketch's UMAP
full.meta_data["cluster_full"]            # every cell's transferred cluster
```

`leverage_score` computes the scores with a sparse **CountSketch** rather than a
full SVD of the data — the whole reason sketching scales — so it stays cheap on
millions of cells. `project_data` is the mirror image of reference mapping: the
sketch plays the role of the reference. Each full cell is scaled with the
sketch's means and SDs and pushed through the sketch's PCA loadings, a weighted
vote over its nearest sketch cells carries the cluster labels across (Seurat's
`TransferSketchLabels`, no anchors), and the sketch's UMAP model places it from
those same neighbours.

> `leverage_score` and `sketch_data` default to `nsketch=5000`; the CountSketch is
> a faithful embedding once it has more rows than roughly the squared feature
> count, which the default comfortably clears for the few-thousand variable
> features a sketch runs on.

### Lazy on-disk matrices — keeping a million cells out of RAM

Sketching shrinks *how many cells you analyse*; a **lazy matrix** shrinks *how much
of the matrix is in memory at once*. A dense million-by-twenty-thousand `float64`
matrix is 160 GB; even the sparse counts leave no room for the copies each step
makes. Seurat's answer is the `BPCells` package, which keeps the matrix on disk and
streams over it. `LazyMatrix` is the truecell analogue, built on NumPy's
memory-mapping — **no new dependency**.

A matrix is written to a directory as the three memory-mapped arrays of a
compressed-sparse-column matrix (scipy's `csc_matrix` layout). Opening it maps
those arrays without reading them; a slice pulls only the touched cells off disk
and hands back an ordinary `scipy.sparse` block, so it drops straight into an assay
layer:

```python
from truecell import write_lazy_matrix, open_lazy_matrix

assay = obj.get_assay()

# Persist the counts layer out-of-core, then map it back in and swap it in place.
write_lazy_matrix(assay.layers["counts"], "counts.mat")
lazy = open_lazy_matrix("counts.mat")
assay.set_layer_data("counts", lazy)          # a LazyMatrix is a valid layer

# Slicing reads only the selected cells' non-zeros off disk...
block = assay.layer_data("counts", cells=obj.cell_names()[:1000])

# ...and reductions stream in a single pass without materialising the matrix.
per_cell = lazy.sum(axis=0)                    # nCount, one pass over the store
per_gene = lazy.mean(axis=1)                   # per-feature mean

# col_blocks is the streaming primitive: walk a million cells at bounded RAM.
for start, stop, chunk in lazy.col_blocks(block_size=50_000):
    ...                                        # chunk is a csc_matrix of those cells
```

`LazyMatrix` stores **columns** (cells) contiguously, because the operations that
dominate at scale — sketching, cell subsetting, per-cell normalisation — select
cells, and CSC makes reading an arbitrary set of columns cost only their own
non-zeros. `as_dense(lazy)` / `np.asarray(lazy)` still materialise the whole thing
when you genuinely need it — the escape hatch you keep for the small datasets and
avoid on the million-cell path.

### Cell hashing — demultiplexing pooled samples

Cell Hashing (Stoeckius et al.) tags each *sample* with a distinct
antibody-oligo **hashtag** before pooling the samples on one lane. Every droplet
then carries a little vector of hashtag counts saying which sample it came from —
and droplets that caught two cells carry two tags. `hto_demux` (Seurat's
`HTODemux`) turns that hashtag matrix back into per-cell calls: **singlet** (one
tag), **doublet** (two or more), or **negative** (none).

The hashtags live in their own assay alongside the RNA. `hto_demux` learns each
tag's positive cutoff from the data — it CLR-normalizes the counts, clusters the
cells into `k = n_hashtags + 1` groups, fits a negative binomial to each tag's
*background* (the cluster where it is least expressed), and thresholds at the
0.99 quantile:

```python
from truecell import hto_demux

# `obj` has an "HTO" assay of hashtag counts (features = hashtags, columns = cells).
hto_demux(obj, assay="HTO")                    # positive_quantile=0.99 by default

# Per-cell results land in meta_data under the Seurat column names:
obj.meta_data["HTO_classification.global"]     # "Singlet" / "Doublet" / "Negative"
obj.meta_data["HTO_maxID"]                      # the top hashtag per cell
obj.meta_data["HTO_classification"]            # tag name (singlet) or "HTOa_HTOb" (doublet)
obj.meta_data["hash.ID"]                        # tag name / "Doublet" / "Negative"

# hash.ID is also set as the active identity, so keeping only the clean singlets
# of one sample is a one-liner:
singlets = obj.meta_data["HTO_classification.global"] == "Singlet"
sample3 = obj.subset(cells=obj.meta_data.index[
    singlets & (obj.meta_data["hash.ID"] == "HTO-3")
].tolist())

# The learned per-hashtag cutoffs are kept for inspection:
obj.misc["hto_demux"]["HTO"]["cutoffs"]         # {"HTO-1": 6.0, "HTO-2": 5.0, ...}
```

By default `hto_demux` CLR-normalizes internally at `margin=1` — per hashtag,
across cells — which is what Seurat's hashing vignette does and what `HTODemux`
assumes. If you already ran
`normalize_data(obj, normalization_method="CLR", margin=1, assay="HTO")`, pass
`normalize=False` to reuse that `data` layer. (Note this is the *opposite* margin
to the ADT/CITE-seq recipe above, where `margin=2` centers each cell across a
small protein panel; hashing wants each tag centered across cells.) The negative
binomial — not a fixed threshold — is what makes the call robust to each
antibody's own staining background and each run's own depth.

**Choosing the clustering.** The clustering only decides which cluster is each
tag's background, so it rarely changes the calls. truecell ships both and defaults
to `clara` (k-medoids), matching Seurat:

```python
hto_demux(obj, assay="HTO")                    # clara, nsamples=100 -- as in Seurat
hto_demux(obj, assay="HTO", kfunc="kmeans")    # the alternative
```

On synthetic panels the two put ~1% of cells in different classes, rising with
tag count (~3.5% at 12 tags, where `clara` is also the more accurate). Both scale
linearly in cells; `clara` costs a roughly constant 4× (~1.3 s vs ~0.3 s at 100k
cells), so pick on fidelity, not speed.

`clara` takes no `seed` — its sampling runs off a generator R's `set.seed` cannot
reach either, so it is deterministic in the data alone. One caveat worth knowing
if you diff against R: clara accepts a swap on any improvement below zero (R
really does take swaps worth `-2.2e-16`), so its answer is decided at the last
bit, and R's own clara returns different clusterings on arm64 vs x86_64. truecell
follows plain IEEE arithmetic — identical to R's on x86_64, and to R everywhere
the two agree. The measurements are in the
[roadmap history](https://genomicai.github.io/truecell/roadmap-history/#note-claras-answer-depends-on-the-cpu-it-was-compiled-for).

**MULTI-seq — the other demultiplexer.** MULTI-seq (McGinnis et al.) uses
lipid-anchored barcodes instead of antibodies, and Seurat's `MULTIseqDemux` calls
it a different way: rather than a background fit, it reads each barcode's cutoff
straight off the *shape* of its distribution. `multiseq_demux` is a drop-in
alternative that often disagrees with `hto_demux` at the margins, so it is handy
as a second opinion:

```python
from truecell import multiseq_demux

# Same "HTO" assay of barcode counts. For each barcode a Gaussian KDE exposes its
# background and positive modes (the tallest low peak and the rightmost peak); the
# cutoff sits a fraction `quantile` between them.
multiseq_demux(obj, assay="HTO", quantile=0.7)     # 0.7 is the Seurat default

obj.meta_data["MULTI_ID"]                          # barcode name / "Doublet" / "Negative"
obj.meta_data["MULTI_classification"]              # the same, a doublet named "TagA_TagB"
obj.misc["multiseq_demux"]["HTO"]["thresholds"]    # learned per-barcode cutoffs

# Don't want to guess `quantile`? Let it sweep for the value that maximises the
# singlet rate, peeling off negatives and re-thresholding until it settles:
multiseq_demux(obj, assay="HTO", autothresh=True)  # ignores `quantile`
```

Filter out low-quality barcodes first (say, fewer than 200 genes). `autothresh` finds more
doublets than 0.7, and gives more untagged cells a sample.

`MULTI_ID` is set as the active identity, so subsetting one sample's singlets works
exactly as with `hash.ID` above. As with `hto_demux`, pass `normalize=False` to
reuse an existing CLR `data` layer instead of recomputing it.

### Pooled CRISPR screens — Mixscape

In a pooled CRISPR screen every cell carries a guide RNA, but carrying a guide is
not the same as being perturbed: some cells escape the knockout and look just like
controls. Mixscape (Papalexi, Mimitou et al.) separates the true knockouts (KO)
from those non-perturbed escapers (NP) so downstream analysis runs on genuinely
perturbed cells. It is a two-step workflow — build a per-cell **perturbation
signature**, then classify against it — mirroring Seurat's `CalcPerturbSig` +
`RunMixscape`. It expects a guide-assignment column (each cell's target gene, with
the controls labelled `"NT"`) and a computed reduction (`pca`):

```python
from truecell import calc_perturb_sig, run_mixscape

# 1. Local perturbation signature: subtract each cell's 20 nearest NT controls
#    (in PCA space) to cancel cell-cycle / depth / batch variation. Stored as a
#    new "PRTB" assay. `split_by` keeps neighbours within a replicate.
calc_perturb_sig(obj, assay="RNA", labels="gene", nt_class="NT",
                 reduction="pca", ndims=15, num_neighbors=20)   # → obj.assays["PRTB"]

# 2. Per guide: DE vs NT picks the response genes, then an iterative 2-component
#    normal mixture (NP pinned at the NT cells) splits KO from NP.
run_mixscape(obj, assay="PRTB", labels="gene", nt_class="NT", de_assay="RNA")

obj.meta_data["mixscape_class"]           # "IFNGR2 KO" / "IFNGR2 NP" / "NT"
obj.meta_data["mixscape_class.global"]    # "KO" / "NP" / the control label, "NT"
obj.meta_data["mixscape_class_p_ko"]      # KO posterior per guide cell (NaN for NT)
obj.misc["mixscape"]["PRTB"]["genes"]     # per-gene DE-gene / iteration / KO counts
```

`mixscape_class` is set as the active identity, so `obj.subset(idents="IFNGR2 KO")`
pulls just the confirmed knockouts. A guide with too few cells, or too few DE genes
to show a phenotype (`min_de_genes`, default 5), has all its cells called NP. For a
knock-down rather than a knockout screen, pass `prtb_type="KD"` — the class labels
and the `mixscape_class_p_kd` posterior column follow the name.

#### Separating the guide populations — `mixscape_lda`

`run_mixscape` asks which *cells* are perturbed. The complementary question is how
the guide *populations* differ from each other and from control, and `mixscape_lda`
(Seurat's `MixscapeLDA`) answers it with a single supervised map on which each guide
class forms its own cloud. It needs only the `PRTB` signature — it groups cells by
their raw guide label, so the KO/NP calls are not used and it can follow
`calc_perturb_sig` directly:

```python
from truecell import mixscape_lda

# Per guide: DE vs NT picks its response genes, a PCA is fit on that guide's cells
# plus the NT cells, and every cell is projected onto the guide's npcs-dim subspace.
# The blocks are concatenated and one LDA is fit with the guide as the class.
mixscape_lda(obj, assay="PRTB", labels="gene", nt_class="NT", npcs=10)

obj.reductions["lda"]                      # n_classes - 1 discriminant dimensions
obj.reductions["lda"].misc["genes_used"]   # guides that contributed a block
obj.meta_data["lda_assignments"]           # predicted guide class per cell
obj.meta_data["LDAP_IFNGR2"]               # posterior for that class, per cell
```

Plot it like any other reduction — `dim_plot(obj, reduction="lda", group_by="gene")`.
A guide needs at least `npcs + 1` DE genes to contribute a block (it cannot support
`npcs` components otherwise) and is skipped if it falls short; if no guide clears the
bar, `mixscape_lda` raises and you should lower `npcs`. Because the grouping is by
guide rather than by mixscape class, NP escapers stay in their guide's group — and,
being control-like, they generally land on top of the NT cloud, which is itself a
useful read on how much of a guide escaped.

#### Checking the calls — `plot_perturb_score` and `mixscape_heatmap`

Mixscape's KO/NP split is a threshold on one number per cell: the perturbation
score, each cell's projection onto its guide's response axis. `plot_perturb_score`
(Seurat's `PlotPerturbScore`) draws that axis, overlaying the NT control density
against the guide's own — the single most useful check that a guide worked.

```python
from truecell import plot_perturb_score, mixscape_heatmap

fig = plot_perturb_score(obj, target_gene_ident="IFNGR2")
fig.savefig("perturb_score.png", dpi=150, bbox_inches="tight")
```

A guide with a real effect is **bimodal**: one lobe sitting on the NT curve (the
escapers) and one shifted away from it (the knockouts) — exactly the structure the
mixture model is asked to find. A guide that simply did not work is one curve on
top of the controls, and no threshold will rescue it. By default the curves are
coloured by `mixscape_class`, so you see where mixscape actually drew the line;
pass `before_mixscape=True` for the raw guide label instead, which is the view you
would have had without mixscape at all. For a screen spanning several cell types,
`split_by="celltype"` facets it.

`mixscape_heatmap` (Seurat's `MixscapeHeatmap`) then shows the genes underneath
that score — the DE genes between two classes, each class one block of cells
ordered by their knockout probability:

```python
fig = mixscape_heatmap(obj, ident_1="NT", ident_2="IFNGR2 KO",
                       max_genes=20, balanced=True)
```

Read with the class colour bar along the top, a clean screen shows the expression
block turning on in step with the probability, the low-probability escapers at one
end still looking like control. `ident_1` / `ident_2` are `mixscape_class` levels
(`"NT"`, `"IFNGR2 KO"`, `"IFNGR2 NP"`), which `run_mixscape` also leaves as the
active identity. `balanced=True` takes up to `max_genes` from each direction of
the fold change rather than only the up-regulated ones, and `max_cells_group`
downsamples each class for a large screen.

Both plots read the perturbation score that `run_mixscape` stores in
`obj.misc["mixscape"]["PRTB"]["genes"]`, so they need `run_mixscape` to have run —
unlike `mixscape_lda`, which needs only `calc_perturb_sig`. A guide whose cells
were called NP without a mixture fit (too few cells, or too few DE genes) has no
score axis, and `plot_perturb_score` says so rather than drawing an empty panel.

### Pseudobulk & conserved markers

Two multi-sample DE helpers (mirroring Seurat's `AggregateExpression` and
`FindConservedMarkers`):

```python
from truecell import aggregate_expression, find_conserved_markers

# Pseudobulk: sum raw counts per (cell type × donor) → features × groups DataFrame
# (a dict of them, one per assay, when the object has several; assays= picks).
# Pass return_object=True to get a Truecell object with one "cell" per group instead
# (the standard input for pyDESeq2-style sample-level testing).
pb = aggregate_expression(obj, group_by=["cell_type", "donor"])

# Conserved markers: genes up in cluster "B" in *every* condition. Runs FindMarkers
# per level of grouping_var, keeps genes that pass its filters in all, and combines
# their p-values as Seurat does (the `minimump_p_val` column; `max_pval` is the
# worst single-condition p-value). meta_method="sumlog" is Fisher's method.
cons = find_conserved_markers(obj, ident_1="B", grouping_var="condition",
                              only_pos=True)
cons.head()   # per-condition stats + max_pval + minimump_p_val, sorted by minimump_p_val
```

`find_markers(test_use="deseq2")` is Seurat's `DESeq2DETest`: every cell is a
replicate, as `FindMarkers(test.use = "DESeq2")` treats them. To test **between
conditions** at the sample level instead, take one cell type, set its `idents` to the
two conditions and name the replicate column with `sample_col`. The counts are summed
per (condition, sample), and those profiles go through the same test. Over all cells
together, a change in cell proportions looks like a change in expression. Needs
`pip install truecell[deseq2]`:

```python
b_cells = obj.subset(cells=list(obj.meta_data.index[obj.meta_data["cell_type"] == "B"]))
b_cells.idents = b_cells.meta_data["condition"]      # e.g. "stim" vs "ctrl"
de = find_markers(b_cells, ident_1="stim", ident_2="ctrl",
                  test_use="deseq2", sample_col="donor")
de.head()   # p_val (DESeq2's Wald test) / avg_log2FC / pct.1 / pct.2 / p_val_adj, as FindMarkers reports them
de[de["p_val_adj_bh"] < 0.05]   # Benjamini-Hochberg, as DESeq2 adjusts; only with sample_col
```

### Plotting

| R (Seurat) | Python (Truecell) |
|-----------|-----------------|
| `VlnPlot(pbmc, features, slot)` | `vln_plot(pbmc, features, layer)` |
| `FeaturePlot(pbmc, features)` | `feature_plot(pbmc, features, assay)` |
| `DimPlot(pbmc, reduction, label, pt.size)` | `dim_plot(pbmc, reduction, label, pt_size)` |
| `ElbowPlot(pbmc)` | `elbow_plot(pbmc)` |
| `FeatureScatter(pbmc, feature1, feature2)` | `feature_scatter(pbmc, feature1, feature2)` |
| `VariableFeaturePlot(pbmc)` | `variable_feature_plot(pbmc)` |
| `VizDimLoadings(pbmc, dims, reduction)` | `viz_dim_loadings(pbmc, dims, reduction)` |
| `DimHeatmap(pbmc, dims, cells)` | `dim_heatmap(pbmc, dims, cells)` |
| `DoHeatmap(pbmc, features)` | `do_heatmap(pbmc, features)` |
| `RidgePlot(pbmc, features, ncol)` | `ridge_plot(pbmc, features, ncol)` |
| `ImageDimPlot(obj, group.by)` | `image_dim_plot(obj, group_by)` |
| `ImageFeaturePlot(obj, features)` | `image_feature_plot(obj, feature)` |
| `SpatialDimPlot(obj, group.by)` | `spatial_dim_plot(obj, group_by)` — spots over the H&E image |
| `SpatialFeaturePlot(obj, features)` | `spatial_feature_plot(obj, feature)` |

### Spatial

| R (Seurat) | Python (Truecell) |
|-----------|-----------------|
| `LoadXenium(dir)` / `Load10X_Spatial` / `LoadNanostring` | `load_xenium(dir)` / `load_visium(dir)` / `load_cosmx(dir)` |
| `LoadVizgen(dir)` (MERSCOPE) | `load_merscope(dir)` — drops `Blank-*` controls by default |
| `GetTissueCoordinates(obj)` | `get_tissue_coordinates(obj)` |
| `FNN::get.knn(coords, k)` / `get.knnx` | `spatial_knn(coords, k, query)` |
| `FNN::get.knn` (nearest same-type) | `nearest_neighbor_distance(obj, group_by, reference)` |
| *(hand-rolled neighbourhood counts)* | `local_neighborhood(obj, group_by, reference, k)` |
| `BuildNicheAssay(obj, fov, group.by, niches.k)` | `build_niche_assay(obj, group_by, k, niches)` |
| `FindSpatiallyVariableFeatures(obj, method="moransi")` | `find_spatially_variable_features(obj, method="moransi")` |
| `FindSpatiallyVariableFeatures(obj, method="markvariogram", r.metric=5)` | `find_spatially_variable_features(obj, r_metric=5)` — the default method in both |
| *(hand-rolled Fisher + `p.adjust`)* | `composition_test(obj, group_by, split_by)` |
| `GetImage(obj[["slice1"]])` | `obj.images["slice1"].get_image()` — the Visium H&E image |
| `ScaleFactors(obj[["slice1"]])` | `obj.images["slice1"].scale_factors` |
| `SpatialDimPlot(obj)` | `spatial_dim_plot(obj)` |
| `SpatialFeaturePlot(obj, features)` | `spatial_feature_plot(obj, feature)` |

> **Plot output:** R renders to the graphics device automatically. Truecell functions return a
> `matplotlib.Figure` — call `fig.savefig("out.png")` to save or display inline in Jupyter.

#### Visium tissue images

`load_visium` reads the H&E tissue image and `scalefactors_json.json` by default,
giving each image slot a `VisiumV2` (Seurat v5's class) instead of a bare `FOV`:

```python
from truecell import load_visium

obj = load_visium("visium_out/")            # image=True by default
fov = obj.images["slice1"]                  # the key Load10X_Spatial uses

fov.get_image().shape                       # (H, W, 3) — tissue_lowres_image.png
fov.scale_factors.spot                      # spot diameter, full-resolution pixels
fov.radius()                                # spot radius, full-resolution pixels

# Spot coordinates stay in FULL-RESOLUTION pixels, so spatial_knn /
# nearest_neighbor_distance / Moran's I keep measuring real distances.
# Convert to the stored image's pixel space only when you draw:
xy = fov.scale_coordinates()                # x, y scaled onto the PNG
r  = fov.spot_radius()                      # matching spot radius, in image pixels
```

Pass `image_resolution="hires"` for the larger PNG, `image=False` to skip it
entirely, or `filter_by_tissue=False` to keep the spots outside the tissue too (by
default only spots with `in_tissue == 1` are kept, as in `Read10X_Image`). A
bundle with no PNG still loads — you get a plain `FOV`, exactly as before.

#### Plotting spots on the tissue

`spatial_dim_plot` / `spatial_feature_plot` (`SpatialDimPlot` / `SpatialFeaturePlot`)
draw the H&E photo and overlay the spots on top of it — the scaling above happens
for you:

```python
from truecell import spatial_dim_plot, spatial_feature_plot

fig = spatial_dim_plot(obj, group_by="seurat_clusters")
fig = spatial_feature_plot(obj, "Gad1", image_alpha=0.4)   # fade the tissue
fig.savefig("visium.png", dpi=150, bbox_inches="tight")
```

Spots are drawn at their **true diameter** (from `spot_diameter_fullres`), not as
fixed-size points, so they stay registered against the tissue at any zoom.
`pt_size_factor=` (default 1.6, as in Seurat) scales them; `crop=False` shows the
whole slide instead of zooming to the spots. The photo is the one loaded:
`load_visium(image_resolution="hires")` reads the larger PNG, and asking a plot for
the other with `resolution=` raises. `spatial_feature_plot` also takes `min_cutoff=` / `max_cutoff=`, a number or
a quantile such as `"q95"`; left out, the colour scale spans the feature's own range.

Neither function needs an image to work. Plot an object loaded with `image=False`
and you get a plain scatter of the same spots — useful for Xenium/CosMx, or for a
Visium bundle whose PNG is missing.

#### Finding spatially variable genes

`find_spatially_variable_features` (`FindSpatiallyVariableFeatures`) ranks genes by
how strongly their expression is organised in space. Both of R's methods are here:

```python
from truecell import find_spatially_variable_features

# Moran's I — is this gene autocorrelated at all? Comes with a p-value.
svf = find_spatially_variable_features(obj, method="moransi")
svf.head()          # moransi, moransi_pval, moransi_padj, moransi_rank

# Mark variogram, the default — how much of the gene's variance has decayed by distance r?
mv = find_spatially_variable_features(obj, method="markvariogram", r_metric=5)
mv.head()           # markvariogram, markvariogram_rank

fig = spatial_feature_plot(obj, mv.index[0])   # the most spatially variable gene
```

Both return a table sorted so that **rank 1 is the most spatially variable**, and
both also write their columns into the assay's feature metadata, the way
`find_variable_features` does. They score one image, the assay's first unless `image=`
names another, so call them once per section. On a large panel, pass `features=` to score only the
variable genes.

The two statistics ask different questions. Moran's I gives one number for the
whole slide and a p-value with it; genes are ranked by its magnitude, as a negative I
(neighbours that differ) is spatial structure too. The mark variogram is read *at a distance*:
`markvariogram` is the average squared expression difference between cells about
`r_metric` apart, divided by the gene's own variance. So **≈ 1 means no spatial
structure** (two cells that far apart differ as much as any two cells picked at
random) and **below 1 means they still resemble each other**. There is no p-value —
the variogram has no closed-form null, and R does not offer one either.

> **`r_metric` is in the units of the coordinates,** as Seurat's `r.metric` is, so the
> same script reads a different distance on a slide measured in pixels and one in
> microns. The default of 5 is closer than neighbouring cells or spots usually are, and
> compares each with those next to it. To ask about cells further apart, pass the distance, such as
> five times the spot spacing.
