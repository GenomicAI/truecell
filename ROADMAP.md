# Truecell Roadmap

What comes next for truecell. Finished milestones, with their notes and measurements, are
in the [roadmap history](https://genomicai.github.io/truecell/roadmap-history/);
what shipped in each release is in [`CHANGELOG.md`](CHANGELOG.md).

> **Status, 24 December 2026.** 3.0.0 is the latest release. Of Seurat 6.0.1's exports,
> 148 are ported, 31 are covered in part and 88 are planned, each under a milestone below;
> [`docs/parity.md`](https://genomicai.github.io/truecell/parity/) lists them all. M0
> (the move to Seurat 6.0.1) is done except for its leftovers, and M1 has begun: readers
> (#163), object helpers (#164) and the fixes in #165 to #171. The rest has not started.

## Order

1. **[Do next](#do-next):** three open issues, then the four results that can mislead.
2. **M1a**, SCTransform across several samples, with **A**, the audit against R, going on
   beside it.
3. **M3's two memory items.** They do not wait for the benchmark.
4. **M4**, spatial platforms.
5. **Everything else**, as the diagram allows.

Every line below can start now. What stands to the right waits for what is on its left.

```
Do next (one small change each)
A   (per function, in parallel) ─────────── parity gate
M1a (SCTransform across samples) ─┬─ M6
M1b (one export at a time) ───────┘
M2 ── B2
M3 memory;  benchmark rerun ── M3 speed
M4 ── B4 (its Visium HD part)
M5
B0 ── B1, B3, B5 (and gates every B feature)
```

B0, M4, M5 and the engineering items share no files. Two items under *Do next* touch
`spatial/loaders.py`, as M4 does, and one touches `sctransform.py`, as M1a does: finish
those first.

## Do next

### Open issues

- **#466:** `subset(features=)` and `obj[:]` remove the neighbour objects although every
  cell is kept.
- **#467:** no test notices if `integrate_data` gives cells another dataset's prefix, or
  if `subset` ignores projected loadings.
- **#468:** `glm_pca` stops with an `ArpackError` on counts with no structure, instead of
  using its random start.

### G: results that can mislead

Each of these runs without a word today and gives a number that is easy to misread.
The defaults stay Seurat's unless an item says otherwise.

- **Corrected counts must not invent reads.** SCTransform corrects each cell to the
  median depth, so a gene with no reads in a shallow sample can get counts there. On
  planted data, 20 genes absent from a shallow sample were given a count of 1 in 94 to
  100 % of its cells when their mean in the deep sample was 6 or more. `sctransform`
  should report the genes whose raw zeros became counts, sample by sample, and take an
  option that keeps those zeros. Test: sex-linked genes across donors of both sexes.
- **Visium gene and protein bundles.** `load_visium` puts the antibody counts in the
  same assay as the genes, so `nCount_Spatial` is the sum of both, and normalisation
  follows the antibodies where they outnumber the reads. Give `Antibody Capture` its own
  assay, with its own totals.
- **CosMx control probes.** `load_cosmx` counts the negative and system control probes
  as genes, so its totals are higher than the instrument's own. Add `keep_controls=`, as
  `load_xenium` and `load_merscope` have, and an option that puts each kind of probe in
  an assay of its own.
- **Pseudobulk on a few genes.** `aggregate_expression(features=, return_object=True)`
  normalises by the totals of the genes asked for, so a gene's value changes with the
  list it is asked for in. Add an option to normalise by every gene's total, and say in
  the docstring which one is used.

## Part A: parity with Seurat 6.0.1

### A: audit every ported function against R

Re-running the tutorials did not catch the 48 problems that a review found and 3.0.0
fixed ([history](https://genomicai.github.io/truecell/roadmap-history/)): they sat on calls the
tutorials do not make. For each of the 148 ported exports that returns a result:

- run the default call and the common non-default ones (other layers, subsampling,
  unbalanced or single-type input, split layers) through both tools on a small fixed
  input;
- store the R numbers under `tests/data/` with the Seurat version, so CI checks them;
- record the result in the parity table as its own field (which test, which Seurat
  version, what agreement), separate from `ported`.

The parity table should also cover the methods `merge`, `subset`, `split` and `[[`,
and the user-facing `SeuratObject` exports that `Seurat` does not re-export
(`SaveSeuratRds`, `LoadSeuratRds`, `RenameAssays`, and others).

Argument-level gaps are not in the table yet: the defaults checker finds no
same-named parameter for 375 Seurat arguments, many of which exist under another
name; each is recorded in `tests/data/seurat_arguments_not_ported.json`. Examples that
matter: `min.diff.pct` in `FindMarkers`, `weight.reduction` in `TransferData`,
`split.by` and `model.use` in `ScaleData`. `split.by` scales group by group, so its
result must go back to the cells by name: their order in the object is rarely the
groups' order.

### M0 leftovers

- **Seurat 5.6 and 6.0 fixes with no recorded result:** `PercentageFeatureSet`'s
  layer fix, `FindSpatiallyVariableFeatures`'s `nfeatures`, SCT `variable.features.rv.th`,
  `GetResidual` with several models, the SCT query variance floor, and per-feature
  `RunMarkVario`.
- **Handled in code or tests, not recorded in `docs/fidelity.md`:** `LeverageScore`
  under 50 features, SCT `clip.range`, `AddModuleScore` on on-disk assays.

### M1: core scRNA parity

#### M1a: SCTransform across several samples

The largest item in M1. The object fixes it needed are in 3.0.0.

- **Exports (4):** `FetchResiduals`, `GetResidual`, `PrepSCTIntegration`,
  `SelectSCTIntegrationFeatures`.
- **Done when:** variable genes can be chosen by a residual-variance cutoff
  (`variable.features.rv.th`) in each sample; every variable gene has a residual in
  every sample, also in one whose model lacks it; and samples with different genes give
  the same result merged before or after the per-sample step, or the docs say why not.
- **New tutorials:** several samples through SCTransform, integration and marker genes,
  from raw counts, on one page; SCT-integrated reference mapping on panc8.

#### M1b: the other exports and arguments

- **Exports (31):** `AnnotateAnchors`, `BarcodeInflectionsPlot`, `BuildClusterTree`,
  `CalculateBarcodeInflections`, `CellScatter`, `CollapseEmbeddingOutliers`,
  `ColorDimSplit`, `CustomDistance`, `DiscretePalette`, `FastRPCAIntegration`,
  `FindSubCluster`, `FoldChange`, `GroupCorrelation`, `GroupCorrelationPlot`,
  `HTOHeatmap`, `JackStrawPlot`, `JointPCAIntegration`, `LocalStruct`, `MappingScore`,
  `MetaFeature`, `MixingMetric`, `NNPlot`, `PCASigGenes`, `PlotClusterTree`,
  `PolyDimPlot`, `PolyFeaturePlot`, `ProjectDim`, `SampleUMI`,
  `SelectIntegrationFeatures5`, `SubsetByBarcodeInflections`, `UnSketchEmbeddings`.
- **Arguments added in Seurat 5.2 to 5.5:** `FindAllMarkers(group.by)`,
  `ElbowPlot(plot_type)`, `RunUMAP(uwot.init)`, `DimPlot(label.size.cutoff,
  stroke.size)`, `VlnPlot(raster.dpi)`, `DimHeatmap(legend.position)`, the igraph
  Leiden option, `FindTransferAnchors(reduction = "rpca")`.
- **`exclude=` when choosing variable genes** (`find_variable_features`, `sctransform`,
  `select_integration_features`): leave out a list, such as T-cell receptor,
  immunoglobulin or sex-linked genes, and still return the number asked for.
- **`feature_map=` in `find_transfer_anchors`:** match a query to a reference whose
  genes have other names, such as symbols to Ensembl IDs, or one-to-one orthologs
  between species. Names must be identical today. Genes with no match, or several, are
  reported.
- **Map onto part of a reference.** When a reference is subset after `run_umap`,
  `map_query` stops and asks for a new UMAP, which changes the layout. Subset the stored
  model with the cells, so the query lands on the same picture.
- **CLR says which way it went.** `normalize_data(normalization_method="CLR")` centres
  each feature across cells, Seurat's default, while protein panels are usually centred
  within each cell (`margin=2`). Say which one was used when `margin` is not given.
- **Tutorials to extend:** pbmc8k with `FindSubCluster` and `BuildClusterTree`; tutorial
  11 with `JackStrawPlot`; hashing with `HTOHeatmap`.

### M2: Seurat 6 sample-level analysis (scSLIDE) and trajectory

`SketchDataByGroup`, `PrepareSampleObject`, `FindmmNN`, `FindsmNN`,
`GenerateSampleObject`, `NormalizeChiSquared`, `QuickCorTest`, `RunPLS` (with
`kernelpls` and `cppls_ondisk`), `RunDiffusionMap`, `TrajDETest`,
`PlotAnnotatedHeatmap`.

- `RunPLS` ports `pls::kernelpls` and cppls exactly; scikit-learn's PLS uses NIPALS
  and would not match. spls is ported from its paper.
- `RunDiffusionMap` ports destiny's kernel (local sigma, density normalisation);
  eigenvectors must match up to sign.
- `TrajDETest` builds on `_glm_nb.py`, with glmGamPoi's overdispersion estimate in a
  band.
- New tutorial: sample-level analysis on a multi-donor dataset, chosen at the start
  (ifnb has no donor labels).
- The R side needs glmGamPoi, destiny and spls. Keep them in a separate R library
  that only the M2 scripts load: glmGamPoi in the main library changes the path R's
  `SCTransform` takes.

### M3: speed and memory

**Memory, which can start now:**

- **Integration memory.** `integrate_data` holds its anchor weights as a dense anchors ×
  cells table, although a cell uses at most 100 anchors (`k_weight`): 125,000 anchors on
  50,000 cells would take 50 GB. Keep the weights sparse and correct the genes in blocks,
  with results equal to today's.
- **On-disk counts that stay on disk.** Pickling an object with a `LazyMatrix` copies the
  whole matrix into the file, and loading it reads it all into memory. Save the reference
  instead, and let it be pointed to a folder that has moved.

**Speed, after the benchmark rerun:**

- **Benchmark rerun first,** on 3.0.0 or later, with the same number of threads for both
  tools. In the run of 18 December against 6.0.1 Seurat used one thread and truecell all
  its cores. The targets come from this run.
- **Threads:** `setThreads` / `getThreads` as `set_threads` / `get_threads` (numba, BLAS
  through threadpoolctl, joblib); threaded normalise, vst and scale; parallel modularity
  starts.
- **PCA** on an implicitly centred sparse operator.
- **A one-pass Wilcoxon** for `find_all_markers`, 5 to 10.6 times slower than Seurat 6.0.1
  with presto on the benchmark's four datasets.
- **Approximate neighbours** as an option; exact stays the default. They report their
  recall against the exact ones.

**Gate:** each step's wall time at or below Seurat 6.0.1's on PBMC 3k and on a named
dataset of more than 100,000 cells, with the thread setting stated for both tools,
and every anchor unchanged. Peak memory is measured beside the time. Clusters and UMAP
stay the same at any thread count, as they are now on PBMC 3k with 1 and 8 threads.

### M4: spatial platforms

`Read10X_Segmentations`, `Read10X_HD_GeoJson`, `Read10X_Coordinates` (Visium HD, 2,
8 and 16 µm bins, Space Ranger 4 segmentations); `ReadAtera`, `LoadAtera`,
`LoadAteraMolecules`, `LoadAteraSegmentations`, `LoadAteraCodewords`; Xenium gene
and region selection and protein; `LoadAkoya`, `ReadAkoya`, `LoadHuBMAPCODEX`,
`ReadSlideSeq`, `FilterSlideSeq`, `LoadSTARmap`, `LoadCurioSeeker`, `ReadVitessce`;
`SpatialPlot(stroke.alpha)`. Each loader gets an R comparison on a public sample,
cropped where it is several GB. New tutorial: Visium HD.

- **Cell outlines and transcripts.** The Xenium, CosMx and MERSCOPE loaders read cell
  centres only, and the plots draw one point a cell. Load the outlines and transcripts,
  draw cells as outlines, and draw chosen transcripts with or without the cells. A cell
  with no label keeps its shape and is drawn as missing; an outline with a missing
  coordinate is named, not drawn wrong.
- **Stereo-seq reader:** GEF and GEM files, by bin size or by cell.
- **Full-resolution tissue photo.** Read the region being drawn from the original TIFF,
  for samples too small for Space Ranger's `hires` picture.
- **QuPath tables in `LoadAkoya`:** the coordinate columns change name and unit between
  exports, so accept the variants, and name the column when none is found.
- **Spatially variable genes over several slices.** `find_spatially_variable_features`
  scores one image a call. Score each slice, then combine the ranks into one table that
  keeps each slice's score.

### M5: interactive plots (optional `[interactive]` extra)

`HoverLocator`, `CellSelector`, `FeatureLocator`, `IFeaturePlot`, `ISpatialDimPlot`,
`ISpatialFeaturePlot`, `InteractiveSpatialPlot`, `LinkedDimPlot`,
`LinkedFeaturePlot`. There is no R number to compare: tests check the figure data and
the selection callbacks.

### M6: ATAC and bridge integration (after M1)

A light chromatin assay (peaks × cells, optional fragments), TF-IDF and LSI,
`RunSLSI`, `lsiproject` transfer; `PrepareBridgeReference`,
`FindBridgeTransferAnchors`, `FindBridgeIntegrationAnchors`, `ProjectIntegration`,
`ProjectCellEmbeddings`, `ProjectDimReduc`, `BridgeCellsRepresentation`,
`RunGraphLaplacian`, `CountSketch`, `GaussianSketch`, `PredictAssay`; a 10x multiome
h5 reader; ATAC samples integrated from their LSI through `integrate_layers`. Checked
against Signac and Seurat's multiome bridge vignette. Signac's genome-annotation features
stay out of M6.

**Parity gate (end of Part A):** every applicable Seurat 6.0.1 export is ported with a
recorded check (A), or not applicable with a reason, and every tutorial passes its
bands on 6.0.1.

## Part B: beyond Seurat

**B0: a verification standard for features Seurat does not have** (can start now).
Each feature names two oracles: the reference implementation it follows, run on the
same data with anchors and bands, and a simulation with a planted truth. Bands come
from sweeps, a missing measurement fails, and guards are mutation-tested. The
docstring and the parity row name the oracle. truecell is MIT: GPL tools are
reimplemented from their papers, never translated, and bundled resources
(ligand–receptor databases, gene sets, marker lists) each get a licence check.

- **B1, QC:** doublet scores (scDblFinder-style and Scrublet-style), run sample by
  sample, since doublets form within one; ambient RNA (SoupX-style); EmptyDrops-style
  cell calling.
- **B2, trajectory** (needs M2): diffusion pseudotime, a PAGA-style cluster graph,
  Slingshot-style lineages, `traj_de_test` per lineage, Milo-style differential
  abundance building on `composition_test`.
- **B3, communication and enrichment:** a bundled ligand–receptor resource,
  CellPhoneDB-style permutation scoring and LIANA-style consensus, spatially
  restricted communication with `spatial_knn`, offline ORA and preranked GSEA (in
  place of `DEenrichRPlot`).
- **B4, annotation and deconvolution:** marker-set annotation, CellTypist-style
  logistic regression beside `transfer_data`, RCTD-style Visium deconvolution, spatial
  domains building on `build_niche_assay`. The Visium HD part needs M4.
- **B5, gene-level batch correction:** corrected counts for pseudobulk and plots, in the
  style of ComBat-seq or RUV-III-NB. Integration returns embeddings or corrected `data`,
  never counts. Its tests plant a batch effect and a real difference between conditions:
  the first must go, the second must stay.

Later candidates: GPU (CuPy), MuData and SpatialData, Signac's annotation layer, RNA
velocity.

## Project engineering

- **Contributing guide:** how to claim work, what a pull request needs (CI green, a
  changelog entry, an R check for anything that claims Seurat parity), who reviews,
  and the release steps. With two maintainers, each pull request gets an approval
  from the other one.
- **Releases:** a release workflow with trusted publishing.
- **R side:** try `renv::restore()` on `renv.lock`, which has not been done. Keep the
  Seurat 5.5.1 reference snapshot as a release asset rather than on one machine.
- **CI:** ruff and mypy gate (a rule set chosen in `pyproject.toml`); a coverage
  floor; actions pinned by SHA; a `permissions:` block in `ci.yml`; Dependabot; a
  Windows job, since the install page gives a Windows command.
- **Repository:** CONTRIBUTING, SECURITY, issue and pull-request templates; move
  `REVIEW_PLAN.md` out of the root; checksums and atomic writes for dataset downloads; a
  `Development Status` classifier that matches a 3.x release.

## Smaller open items

Candidates, not commitments. Each says why it is open.

- **Name the missing extra in import errors.** On a core-only install,
  `find_markers(test_use="LR")` (statsmodels), `find_neighbors` (scikit-learn) and
  `run_umap` (umap-learn) raise a bare `ModuleNotFoundError` rather than naming the
  extra to install. It has been this way since 1.2.0 at least, and 3.0.0 still does it.
- **`vln_plot`'s median bar.** It always draws one, which Seurat's `VlnPlot` does
  not. Dropping it would change existing plots, so it waits for a release that can
  say so, if it happens at all. The CITE-seq tutorial's R panel draws the bar to
  match (#138). Group order is no longer part of this: the plots follow a categorical
  column's categories since the fix for #143.
- **The Visium radius wording.** Some docs and skills call Seurat's
  diameter-in-a-radius-slot a Seurat error: `skills/truecell-from-seurat`,
  `skills/truecell-spatial`, `skills/truecell-dev` and `tutorials/README.md`. It is
  deliberate upstream (the T-vis entry in the
  [history](https://genomicai.github.io/truecell/roadmap-history/)). truecell's half-size
  radius stays; the wording should call it a convention truecell does not follow.
- **`DEenrichRPlot`** is not ported. It calls the enrichR web service, which would
  put a network dependency in the test path (see B3 for what replaces it).
- **Python 3.15** is deferred. 3.14 shipped (harmonypy 2.1.0 has cp314 wheels). On
  3.15.0rc2 the core and `analysis` pass the suite and a canary leg was green, but
  `h5py` and `harmonypy` have no cp315 wheel and about twenty locked versions
  (numpy, scipy, pandas, scikit-learn, numba) have none, so there is no locked leg
  (checked 2026-12-05).
- **Type annotations:** 2 `mypy` errors on default settings, and `--strict` not
  started.

## How to pick up work

- **Claim an issue by commenting on it** before you start, and open one pull request
  per issue. Unclaimed issues are free to take.
- **Labels:** `priority: high` means a common call gives a wrong result or loses
  data. `changes results` means the fix changes default output, so its changelog
  entry says so and it waits for a major release (see *Releases*).
  `good first issue` marks small, self-contained fixes. The `area:` labels follow
  the lanes below.
- **Lanes.** Issues in different lanes touch different files and can go ahead at
  the same time. Inside one lane, agree the order on the issues first, or keep the
  pull requests small and rebase often.

| Lane (`area:` label) | Main files |
|---|---|
| transfer-integration | `transfer.py`, `mapping.py`, `anchors.py`, `integration.py`, `sketch.py` |
| markers | `markers.py`, `aggregate.py` |
| objects | `assay5.py`, `assay.py`, `truecell.py`, `diet.py`, `compat/anndata.py` |
| preprocessing | `preprocessing.py`, `sctransform.py`, `module_score.py` |
| clustering-reductions | `neighbors.py`, `clustering.py`, `reduction.py`, `umap.py` |
| plotting | `plotting.py` |
| spatial | `spatial/` |
| demultiplexing | `hto.py`, `multiseq.py` |
| tests-ci and docs | `tools/`, `tests/data/`, `tutorials/`, `docs/`, `skills/` |
