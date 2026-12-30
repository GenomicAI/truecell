# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

> **Milestones are not releases.** The [roadmap history](https://genomicai.github.io/truecell/roadmap-history/)
> tracks progress in `v0.N.0` *milestones*, named after the slice of Seurat they port. Those are
> planning labels and never become version numbers on their own. Before 0.9.0
> the two sequences had drifted a long way apart — the tags stopped at 0.2.0
> while the milestones had run through v0.9.0, with a milestone able to span
> releases (v0.7.0's spatial loaders shipped in 0.1.1 while the rest of it was
> still unreleased). The 0.9.0 release below closes that entire gap in one
> jump, which is why its version number happens to match the milestone it
> completes — a coincidence of this one release, not a policy of matching them
> going forward.

## [Unreleased]

### Added

- **Pick cells by a condition, or a few of each identity.** (#535) `obj.subset(subset="nFeature_RNA >
  200 & percent.mt < 5")` and `obj.which_cells(expression=...)` take conditions on metadata, genes and
  reductions, written as in Seurat but in quotes. `downsample` keeps at most so many cells of each
  identity, the same ones Seurat draws for the same `seed`, and `invert` gives all other cells.
  `obj.idents = "cell_type"` takes the identities from a column.
- **`dim_plot` and `feature_plot` take Seurat's most used options.** (#536) Both: `dims`, `cells` and
  `shape_by`. `dim_plot`: `cells_highlight`, `cols_highlight`, `sizes_highlight`, `order` and
  `shuffle`. `feature_plot`: `blend`, for two genes in one panel, `keep_scale`, and `label`.
- **`vln_plot`, `ridge_plot` and `dot_plot` do too.** (#537) `vln_plot` and `ridge_plot`: `idents`,
  `sort`, `log`, `y_max`, `same_y_lims`, and `stack`, for many genes in one figure. `vln_plot`: `flip`, and
  `split_plot`, for two conditions as the halves of a violin. `dot_plot`: `idents`, `split_by`,
  `cluster_idents`, `scale_min` and `scale_max`.
  [Where they differ from Seurat](https://genomicai.github.io/truecell/fidelity/#what-actually-differs)
  is written down, and so is a reason for each option left out.
- **`save_truecell` and `load_truecell` keep on-disk matrices on disk.** (#518) The file holds the
  object and a reference to the folder of each `LazyMatrix`, as `SaveSeuratRds` does. A pickle holds
  the whole matrix, and loads it into memory: 424 MB for 56,000 cells, where the new file is 3 MB and
  loading takes 8 MB. `on_disk="copy"` or `"move"` puts the folders next to the
  file, to send them together, and `load_truecell(file, folder=...)` finds folders that have moved. A folder
  that is missing, or holds another matrix, is named in an error. By default the folders stay where
  they are, where Seurat moves them. Pickle works as before.
- **`sctransform` fits one model per sample when the counts are split.** (#482) It used to stop
  and ask for `join_layers()`. Each layer is now fitted, corrected and centred by itself, as in
  Seurat 6.0.1. The assay holds every sample's corrected counts, also when the samples have
  different genes, residuals for the genes variable in any sample that all the models have, and
  one list of variable genes. `vars_to_regress` and `keep_zeros` work within each sample, and
  the warning about filled zeros names the layer. **Counts in one piece give what they gave.**
- **`sctransform(n_features=None)` keeps every gene whose residual variance reaches
  `variance_cutoff`**, 1.3 as in Seurat (`variable.features.rv.th`). (#484) A sample with little
  structure then gets few variable genes. The default is still 3,000.
- **`fetch_residuals` and `get_residual` give the residuals of any gene an SCTransform model
  has**, from one model or several: Seurat's `FetchResiduals` and `GetResidual`. (#483)
- **`select_sct_integration_features` chooses variable genes for an assay with several
  SCTransform models**, such as a merge, which has none of its own: Seurat's
  `SelectSCTIntegrationFeatures`. (#485) `run_pca` names it where it stopped without saying
  what to do. A model now also keeps its genes' residual variance, so samples fitted by 3.0 or
  older need `sctransform` again first.
- **SCTransformed samples can be integrated on their residuals, as in Seurat.** (#486)
  `prep_sct_integration` (Seurat's `PrepSCTIntegration`) gives every object the residuals of
  every anchor gene, and `find_integration_anchors` and `integrate_data` take
  `normalization_method="SCT"`, for CCA and RPCA. A skipped preparation, or one with other
  genes, is an error that says what to run.
- **`integrate_layers(normalization_method="SCT")` for CCA and RPCA.** (#487) It works on an
  assay `sctransform` made from split counts and on a merge of such assays. Without the
  option an SCT assay is integrated as before, and a warning now names the option.
- **A variable gene that one sample's model lacks is named, and can be kept.** (#488) It has no
  residuals in any sample, as in Seurat, which a merge or `sctransform` now warns about.
  `fill_missing=True` in `sctransform`, `get_residual` and `fetch_residuals` keeps it, with a
  residual of 0 in the samples without it. `select_sct_integration_features(every_model=False)`
  can choose such genes.
- **`find_markers` compares conditions within a cell type in one call.** (#499)
  `find_markers(obj, "STIM", "CTRL", group_by="stim", subset_ident="B")` takes the groups from a
  metadata column and leaves the object's identities as they are. `min_diff_pct` tests only genes
  whose detection differs enough, and `min_cells_feature` sets how many cells must have a gene for
  `negbinom` and `poisson`. `subset_ident` without `group_by`, which Seurat ignores, is an error.
- **`find_all_markers` and `find_conserved_markers` take the options `find_markers` has.** (#500)
  `find_all_markers` gains `group_by`, `features`, `latent_vars`, `min_diff_pct` and
  `min_cells_feature`; `find_conserved_markers` gains `latent_vars`, `max_cells_per_ident`,
  `random_seed`, `min_diff_pct` and `min_cells_feature`.
- **`scale_data(split_by=)` scales each group of cells by itself, and `model_use=` regresses with
  a Poisson or negative binomial model.** (#501) With `split_by` and `vars_to_regress` together,
  Seurat 6.0.1 gives cells each other's values unless they already stand in the groups' order;
  here every cell gets its own (`docs/fidelity.md`).
- **Smaller options of Seurat's:** `percentage_feature_set(features=)`,
  `run_pca(weight_by_var=)`, `find_variable_features(loess_span=, clip_max=)` and
  `find_neighbors(l2_norm=)`. (#502)
- All of these are checked against Seurat 6.0.1. **The defaults are Seurat's, and no
  default result changes.**
- **The parity table says how each function was checked.** (#498) A new column names the test, the
  Seurat version and how close the results are, or says that none is recorded yet. The table now also lists
  SeuratObject's own functions and the methods of a Seurat object, such as `merge`, `subset` and `[[`.
- **The core functions and all marker tests are checked against Seurat 6.0.1 on awkward input:** an
  empty cell, a gene no cell has, a cell type of 3 cells, unequal batches and missing labels. (#496, #497)
  Nothing in truecell had to change. `docs/fidelity.md` explains three differences: `LR` p-values
  below 1e-77 where R's `glm` limits a cell's influence, the exact AUC of `roc`, and the order of
  the clusters in `find_all_markers`.
- **Label transfer, integration, UMAP, t-SNE and Harmony are checked against Seurat 6.0.1 too.**
  (#505, #506, #507) Label transfer and integration get awkward input: an empty cell, genes one
  dataset lacks, a label of 3 cells, missing labels, and batches that differ much in size or share
  no cell type. For UMAP, t-SNE and Harmony the test compares which cells stay neighbours: truecell's
  runs share as many with R's as R's runs share with each other. No result changes.
  `docs/fidelity.md` lists the differences that are deliberate.
- **Hashing, Mixscape, SCTransform, JackStraw, ICA and the spatial statistics are checked against
  Seurat 6.0.1 on awkward input.** (#521, #522, #523, #524) The panel has a hashtag no cell carries,
  guides of 2 and 4 cells, a cell type of 4 cells, a gene without counts, a cell without a tag and
  cells in the same place. No result changes. `docs/fidelity.md` explains three differences: a
  single hashtag, leverage scores, which are exact here and approximate in Seurat, and Moran's I
  with cells in the same place. The parity table now names the check of 82 of the 152 ported
  functions, and the roadmap lists the others.
- **`sketch_data` and `leverage_score` take split layers.** (#525) `method="LeverageScore"` used to stop
  and ask for `join_layers()`. Each layer is now scored by itself, on the variable genes
  `find_variable_features` found in it, and `ncells` cells are drawn from each, the ones Seurat
  6.0.1 draws. `ncells` can also be a list or a dict with a number for each layer. An
  object left with one sample of a split assay is scored on that sample's variable genes too, as in
  Seurat; it used the combined list.
- **`run_mixscape(split_by=, fine_mode=, fine_mode_labels=)`** as in Seurat. (#526) `split_by` classifies
  each cell type or replicate against its own controls. `fine_mode` looks for DE genes guide by guide.
- **`sctransform(return_only_var_genes=False)` keeps the residuals of every gene,
  `residual_features=[...]` those of the genes you name, and `do_scale=True` scales them.** (#526) With
  named genes the corrected counts stay corrected; Seurat stores the raw counts there.
- **`find_spatially_variable_features(x_cuts=, y_cuts=)` averages the cells over a grid first**, as in
  Seurat. (#527) A slide with many cells becomes affordable, and Moran's I has an answer when cells share
  a place. The error for such cells now says so.
- **`sctransform` warns when cells have no counts, with how many they are.** (#523) Seurat's
  `SCTransform` stops there. truecell gave such cells corrected counts and residuals without a
  word. The result is the same as before.
- **Several sets of labels go from a reference to a query in one call.** (#508)
  `transfer_data` and `map_query` take a dict, such as
  `refdata={"broad": "celltype.l1", "fine": "celltype.l2", "adt": "ADT"}`, Seurat's `list`.
  `map_query` then writes `predicted.broad`, `predicted.broad.score` and an assay with the scores.
  `transfer_data` can weight the anchors in another space (`weight_reduction`, `dims`), and
  `find_transfer_anchors` gains `project_query`, `npcs`, `reference_assay` and `query_assay`.
  `map_query` gains `reference_dims` and `query_dims`.
- **Batches can be integrated onto several references.** (#509) `reference=[0, 2]` in
  `find_integration_anchors` and `integrate_layers` combines those first and corrects the others onto
  the result, in Seurat's order. `dims` can be a list, to leave out a dimension that follows a
  technical effect; `find_integration_anchors` also gains `l2_norm`, `max_features` and `assay`,
  `integrate_data` gains `features_to_integrate`, `dims` and `weight_reduction`, and
  `integrate_embeddings` gains `weight_reduction`.
- **`run_umap` has Seurat's remaining options, and can start from genes.** (#510) `spread`, `a`, `b`,
  `learning_rate`, `repulsion_strength`, `negative_sample_rate`, `set_op_mix_ratio`,
  `local_connectivity`, `metric_kwds`, `angular_rp_forest`, `init`, densMAP (`densmap` and its three
  settings), and `features` with `layer`. New cells can still be placed in the UMAP, except in a densMAP,
  which says so.
- **`run_harmony` and `integrate_layers(method="harmony")` take Harmony's other settings**
  (`tau`, `block_size`, `max_iter_cluster`, `epsilon_cluster`, `epsilon_harmony`), **and `run_tsne`
  takes `features`, `cells` and a `distance_matrix`.** (#511) `max_iter_cluster=20,
  epsilon_cluster=1e-5` are the settings of Seurat's `HarmonyIntegration`.
- These options are checked against Seurat 6.0.1, and **no default result changes**.
  `docs/fidelity.md` says where truecell stops or differs on purpose.
- **A batch too small for `k_score` or `k_anchor` is named in a warning.** (#506)
  `find_integration_anchors` and `integrate_layers` scored such a batch on fewer neighbours
  without a word, where Seurat stops: 30 cells or fewer, with the defaults. The result is the same
  as before.
- **Two tutorials for several samples with SCTransform.** (#489, #490) One goes from the raw
  counts of two samples to integrated clusters and marker genes, and says when to choose
  SCTransform over log-normalization. The other builds an SCT-integrated reference from three
  technologies and maps a fourth onto it. Both are compared with Seurat 6.0.1. `docs/fidelity.md`
  now records the least variance an SCT query's genes get, 0.04 in both tools, and why
  dispersions can differ from R's by a few percent on deep full-length data.
- **`load_visium(separate_assays=True)` gives antibodies an assay of their own (#471).** A
  gene and protein bundle was loaded with every feature in one assay, without a word: in the
  issue's example `nCount_Spatial` was 1,050.6 a spot where the genes had 49.4, and
  `normalize_data` divided each gene by that total. The new argument keeps the genes in
  `Spatial` and puts every other feature type in an assay named after it, such as
  `AntibodyCapture`, each with its own `nCount_` and `nFeature_`. It works from the `.h5` file
  and from the matrix folder. **The default result is unchanged**, but a bundle that holds more
  than one type now gives a warning. The next major release will separate them by default;
  `separate_assays=False` keeps one assay and stops the warning.
- **`load_cosmx(keep_controls=)` can leave the control probes out, or apart (#472).** Every
  column of a CosMx expression file was a gene, the negative and system control probes included,
  so the totals and the normalised values counted them. `keep_controls=False` drops them, and
  `keep_controls="separate"` puts them in assays of their own, `NegativeProbe` and
  `SystemControl`, so that the background can still be measured. Both then drop a cell that has
  no counts of genes, and warn when no column is named like a control probe. **The default
  result is unchanged**: `True`, as Seurat's `LoadNanostring`. `load_xenium` takes `"separate"`
  too, and gives the control features the assays Seurat's `LoadXenium` gives them:
  `ControlProbe`, `ControlCodeword`, `BlankCodeword` and `GenomicControl`. On 10x's mouse brain
  slide their counts are Seurat's.
- **`sctransform` says when it gives counts to cells that had no read of a gene, and
  `keep_zeros=True` stops it.** (#470) SCTransform corrects every cell to the median depth. In a
  sample much shallower than the rest, a gene that is clearly expressed elsewhere then gets
  counts in cells with a raw count of 0, even when none of the sample's cells had a read of it:
  XIST can show up in a male donor. Seurat does the same, so the default counts have not
  changed. `sctransform` and `prep_sct_find_markers` now warn when this happens in 10 % or more
  of the cells of a model and at least 10 of them, and name the genes.
  `sctransform(sample_col=)` counts them in each sample, so that a small shallow one is not lost
  among the rest. A tissue section, whose spots differ a lot in depth, can give the warning too.
  `keep_zeros=True` leaves those zeros in `counts` and `data`; the residuals and the other
  counts do not change, and `prep_sct_find_markers` keeps the zeros of every sample fitted with
  it.
- **`aggregate_expression(totals_from_all_features=True)` normalises a few genes by the total of
  all of them.** (#473) With `features=` and `return_object=True` the `data` layer is divided by
  the total of the genes asked for, so a gene has another value in every list: in the issue's
  example 4.04, 6.29 or 8.97. A short list can also hide a difference between the groups: one
  gene alone has the same value in each that has counts of it. Seurat does the same, so the
  default values have not changed, but they now come with a warning. With the new argument a
  gene has the value it has without `features=`.

### Changed

- **The title of `feature_scatter` is the correlation of the two features,** as in Seurat. (#536) It was
  their names, which are on the axes. `plot_cor=False` leaves it out.
- **`plot_perturb_score` draws Seurat's curves.** (#537) They were smoothed by another rule, and up to a
  tenth of their height off, or a third with `split_by` and few cells. All panels now share their axes.
- **`fov.crop` keeps a cell whose outline crosses the box with no corner in it,** or lies all around it,
  as Seurat does. (#535) A small box inside one large cell gave nothing.
- **`ridge_plot` draws Seurat's curves, so every ridge plot looks different.** (#534) All groups share
  one smoothing width, the curves run out to zero, and all have one height scale, on which the
  tallest reaches over the groups above it. Before, each group had its own width, was cut
  at the lowest and highest value, and was stretched to the same height, which hid that a group
  has a sharper peak than the others. No number changes.
- **All 152 of Seurat's functions that truecell has are now accounted for in the
  [parity table](https://genomicai.github.io/truecell/parity/).** (#530, #531, #532, #533) CI compares 127 with
  Seurat 6.0.1, which is new for the helpers that pick or rename cells and identities, `diet_truecell`,
  the spatial containers, Leiden and what the plots draw. The other 25 have no result to compare. The
  comparison found that Seurat's default Leiden ignores the graph's weights, which truecell uses;
  that and the smaller differences are in `docs/fidelity.md`.

- **`scale_data` needs a third of the memory, and is faster.** (#517) It works on 200 genes at a time
  and stores the result where it was computed: 1.4 GB at the peak for 2,000 genes × 56,000 cells, where
  it was 4.5 GB, and 0.9 s where it was 2.4 s. The stored result alone is 1.3 GB. Counts on disk are read
  10,000 cells at a time when only some genes are needed. The values are identical.
- **CCA integration, `integrate_data` and label transfer need far less memory.** (#514, #515, #516)
  Three tables grew with the number of cells squared, or with anchors × cells. The anchor search
  with `reduction="cca"` no longer builds one of every cell against every other, and a cell's
  weights are kept for its own anchors (at most `k_weight`) and not for all of them. Integrated and
  predicted expression is computed 200 genes at a time. On ifnb resampled to more cells:

  | | Before | Now |
  |---|---|---|
  | `find_integration_anchors`, CCA, 28,000 cells | 10 GB, 159 s | 1.5 GB, 5 s |
  | the same, 56,000 cells | needs several times 6 GB | 3.0 GB, 8 s |
  | `integrate_data`, 56,000 cells | 6.1 GB | 2.7 GB |
  | `transfer_data`, labels for 26,000 cells | 7.7 GB | 0.15 GB |
  | `transfer_data`, all genes for 13,000 cells | 5.3 GB, 12 s | 1.7 GB, 1 s |

  The anchors and their scores are the same. Corrected values and prediction scores move by less than 1e-7,
  no more than they already did when the input changed in its last digit. One thing differs: a
  missing value in the expression to transfer now reaches only the query cells that use that
  reference cell, where it made the gene missing in every cell.
- **`truecell[integration]` needs harmonypy 2.0 or newer.** (#511) harmonypy 0.x is Harmony 1, which
  corrects every cluster with the same strength, and its result differs clearly from Seurat's. A new
  installation already got 2.x. An older one keeps working, and `run_harmony` now warns there.
- **CI no longer repeats a pull request's tests after the merge.** A merge into `main` ran
  the whole suite again on files that had just passed: 94 of the 99 runs on `main` from 15
  to 24 December. `tools/ci_scope.sh` now decides what a push to `main` still has to test.
  A merge runs nothing again if its files are the ones the pull request passed with, and a
  push of documentation alone runs the tests that read the documentation. Everything else
  runs in full, and so does any case the script cannot decide. Pull requests, the weekly
  run and manual runs are as before.
- **`constraints.txt` and `uv.lock` pin the versions that fix known security problems** in the
  packages truecell uses. Pillow goes from 12.3 to 13.0, which reads the Visium tissue image, and numcodecs 0.16.5
  to 0.18.0, which writes `.zarr` files. In `uv.lock` pyarrow goes from 25.0.1 to 27.0.0. truecell does not
  install it, so if you added it to read Xenium's `.parquet` files, update it to 26.0.1 or later. A
  plain `pip install` already gave the newer versions. Results do not change.
- **Two behaviours that no test checked have one.** (#467) Nothing failed when
  `integrate_data(add_cell_ids=)` gave the cells of one dataset the prefix of another, for a
  `reference` that is not the first object, or when `subset(features=)` kept a reduction whose
  projected loadings have none of the features. Both were right; only the tests are new.

### Fixed

- **An unknown gene in `variable_features` is no longer taken without a word.** (#530)
  `assay.variable_features = [...]` leaves out names the assay does not have, with a warning, and
  stops when it has none of them. Seurat does the same.
- **`generics.is_matrix_empty` answers as Seurat's `IsMatrixEmpty`.** (#530) A matrix with rows and no
  columns is not empty, and one missing value is. Sparse matrices are accepted.

- **`glm_pca` works with numpy 2.0 and scipy 1.17**, where it stopped with a `TypeError`. (#478)
  Results are the same to the last bit.
- **`leverage_score`, `run_spca` and `find_integration_anchors` say so when there is nothing to
  work with.** (#479, #481) With genes that have no counts, or a graph without edges, they
  stopped with an error from ARPACK, or returned scores of 0, axes without meaning or anchors
  between arbitrary cells. They now raise a `ValueError` that names the cause. Seurat stops on
  each of these too.
- **`mixscape_lda` gives Seurat's values with scikit-learn 1.10 too.** scikit-learn 1.10 divides
  the within-class variance by the number of cells, where R's `lda` and scikit-learn up to 1.9
  divide by cells minus classes. The scores came out a little larger and the `LDAP_` posteriors
  a little too sure: by up to 0.008 on a test of 180 cells, and by less on more cells.
  `mixscape_lda` now sets the scale itself. With older versions nothing changes.
- **No more deprecation warnings from pandas 3.1** in `map_query`, `run_mixscape`,
  `mixscape_lda`, `find_multi_modal_neighbors` and `find_variable_features`. They removed
  columns with an argument that pandas will drop.
- **`subset` keeps the neighbour objects when it keeps every cell.** (#466)
  `obj.subset(features=...)` and `obj[:]` removed what
  `find_neighbors(return_neighbor=True)` had stored, although its indices were still right,
  and said nothing. Seurat empties the slot only when some cells go, and so does truecell now.
- **`glm_pca` fits counts with no structure with a few components too.** (#468) When every
  residual is 0, as when every count is 1, it starts from small random factors. With few
  components it stopped before that, with `ArpackError: Starting vector is zero`. Counts from
  an experiment do not do this.

## [3.0.0] - 2026-12-24

truecell now follows Seurat 6.0.1. A review of the ported functions against Seurat
6.0.1, and two reviews of the code after it, found functions that gave other
results than Seurat, gave cells each other's values, or carried on without a word where
Seurat stops. This release fixes them: about 140 issues, #172 to #464.

**A major version, because results change and some calls that used to run now stop.** A
default run gives other neighbours, clusters, control genes and SCTransform values than
2.2.0, and a script that relied on a silent fallback now gets an error that says what to
do. Finish an analysis on the version you started it with, or run it again from the
counts.

**Upgrading from 2.2.0.** These are the changes a script is most likely to meet. Every
change that can alter a result or stop a call is marked **BREAKING** below.

| What changes | What to do |
|---|---|
| `find_neighbors` uses dimensions 1 to 10 when `dims` is left out, `run_tsne` 1 to 5, and `run_umap` needs `dims=` or `graph=`. All three used every dimension | Pass `dims=`, for example `dims=range(30)`. With the same `dims` and the same PCA the graph, t-SNE and UMAP are 2.2.0's |
| `run_pca`, `run_ica` and `run_spca` stop when there are no variable features | `find_variable_features` first, or pass `features=` |
| `orig.ident` and the first identities come from the cell names, `S1` for `S1_AAAC`, not the project | `names_delim="\t"`, or any text your names lack, gives the project name again |
| `obj.idents` holds text, so `obj.idents == 1` is false everywhere, and booleans are `"TRUE"` and `"FALSE"` | Compare with `"1"` |
| `rename_idents` keeps the order you give, and `stash_ident` saves a categorical column | Plots and tables follow the new order; `.astype(str)` turns the column into text |
| `average_expression` and `aggregate_expression` read every assay, a dict of tables when there are several, and name the clusters `g0`, `g1` | `assays="RNA"` for one table; look columns up by the new names |
| `merge` keeps every gene, assay and image, not only the shared ones | List the genes and proteins to keep in `subset(features=)` |
| `layer_data()` and `get_assay_data()` read `data`, not `counts`, when no layer is named | Name the layer: `layer_data("counts")` |
| A missing layer is an error. Another layer was used instead | Run `normalize_data` or `scale_data` first, or pass `layer="counts"` to use the counts on purpose |
| `scale_data` stores genes in the assay's order, not by rank | Read the names with `assay.features("scale.data")` |
| `find_markers` does not test a group of one or two cells, and takes fold changes from `data` whichever layer it tests | `min_cells_group=1` tests small groups; `fc_layer=` names another layer for the fold change |
| `find_conserved_markers` has no `combined_p_val`. Its default is Seurat's `minimump_p_val`, and a gene must hold in every level | `meta_method="sumlog"` gives Fisher's method again, in `sumlog_p_val` |
| `sctransform` centres its residuals, and its model and corrected counts are Seurat's | `do_center=False` leaves the residuals uncentred; the model has no way back |
| `find_transfer_anchors`, `map_query` and `project_data` scale the query with the reference's means and SDs, and `k_filter` is off by default | None. The query no longer needs `scale.data` |
| `find_integration_anchors` compares every pair of objects and combines them along a guide tree; with `"rpca"` each object needs its own `pca` | `reference=0` combines everything onto the first object; `run_pca` on each object for `"rpca"` |
| `find_spatially_variable_features` defaults to the mark variogram, scores one image, and ranks Moran's I by its size | `method="moransi"` for the same I values; call it once per image |
| `build_niche_assay` numbers its niches from 1 and makes the new assay active | Set `obj.active_assay` back afterwards |
| Mixscape signatures have the opposite sign and hold every DE gene | Run `calc_perturb_sig` again before `run_mixscape` |
| Graphs are named after the reduction's assay, and keys are unique: `ADT_snn` for a protein PCA, `pcafull_1` for `pca.full`, `sketch_` for a sketch | Use the new names |
| `viz_dim_loadings` draws 30 genes of 5 PCs, `dim_heatmap` 30 genes with the most negative on top | `dims=(1, 2), balanced=True` draws 2.2.0's genes; `nfeatures=20` for `dim_heatmap`, in the new order |
| `fetch_data` leaves out a name it cannot find, with a warning. An identity no cell has is an error in `subset` and `find_markers` | Correct the name |

**New alongside:** SCTransform reference mapping, Seurat's other count readers in
`truecell.io` (`read_10x_h5`, `read_mtx`, `read_starsolo`, `read_parse_bio`), object helpers such as
`split_object` and `top_features`, `obj[...]` with booleans and slices, Benjamini-Hochberg
p-values for the donor-level DESeq2 test, objects that keep their PCA and names through
`.h5ad`, and [a table of every Seurat export](https://genomicai.github.io/truecell/parity/)
with what truecell does about it.

**Checked before release:** 17 tutorials were run in truecell and in Seurat 6.0.1 on the
same machine, for 2.2.0 and for this release. All 217 numbers that have a declared range
are inside it. Cluster ARI, label agreement and correlation with Seurat are higher than
2.2.0's or within 0.01 of them, but for the CCA clusters on ifnb (ARI 0.91, from 0.98).
Seurat's default neighbour search is approximate there: with exact neighbours the PCA,
CCA and RPCA clusters are Seurat's cell for cell. The upgrade notes above were run on
both versions.

### Added

- **`obj[...]` takes booleans and slices (#454).** `obj[obj.meta_data["nCount_RNA"] > 500]`,
  `obj[:100]` and `obj[:, :50]` work, for cells and for features. So do an assay's
  `[features, cells]` and the `[cells]` of a reduction or of one boundary of an image. A boolean Series is
  matched to the cells by its index: its order does not matter, and one made from the whole
  object works on a part of it. A list of booleans of another length, or with
  missing values, is an error. In `obj[cells, features]` the cells come first, the reverse of Seurat.
- **`n_start` works for Leiden (#438).** `find_clusters(algorithm=4, n_start=10)` runs Leiden from
  ten seeds and keeps the partition with the highest modularity; it was ignored without a
  word. The clusters then depend less on the seed. On PBMC 8k, panc8 and ifnb (50 seeds),
  two single runs agree at a mean ARI of 0.95 to 0.96 at resolution 0.8, and two bests of
  ten at 0.98 to 1.00; at resolution 2, 0.86 to 0.97 against 0.89 to 0.98. They are no closer
  to the published cell types of panc8 and ifnb, and ten runs take ten times as long.
  The default is still one run, as Seurat does, so `n_start` is now `None`: 10 for
  algorithms 1 to 3, one for Leiden.
- **The donor-level DESeq2 test reports Benjamini-Hochberg p-values (#426).**
  `find_markers` and `find_all_markers` with `test_use="deseq2"` and `sample_col=` have a
  new last column of statistics, `p_val_adj_bh`: DESeq2's own `padj` with
  `independentFiltering = FALSE`, over the genes tested (per cluster in
  `find_all_markers`), on truecell's p-values. `p_val_adj` is still Seurat's Bonferroni correction over the whole
  assay, which misses many real changes when a few donors are compared. In a simulation
  with four donors per group, a cut at 0.05 finds 36 % of the changed genes on `p_val_adj`
  and 65 % on `p_val_adj_bh`, with 7 % of those calls false
  (`tests/test_deseq2_pseudobulk.py`). No other table changes.
- **`run_pca` keeps the total variance** of its features in the reduction's
  `misc["total.variance"]`, as Seurat 6.0.1's `RunPCA` does
  (`tests/data/make_pca_total_variance_reference.R`), so
  `stdev ** 2 / misc["total.variance"]` is each PC's share. (#195)
- **`find_transfer_anchors(reference_reduction=)` and `normalization_method="SCT"`,
  Seurat's `reference.reduction` and `normalization.method`** (#225).
  - `reference_reduction="pca"` keeps the PCA the reference has and projects the query
    through its loadings, in place of a PCA computed for the anchors. `map_query` then
    corrects in the space the anchors were found in, as `MapQuery` requires, also for a
    query that lacks some of the PCA's genes. Those are left out with a warning, where
    Seurat says nothing.
  - `normalization_method="SCT"` maps onto a `sctransform` reference: the query's
    residuals are computed from its raw counts under the reference's model.
    A query without an `nCount` column has each cell's counts summed over all genes;
    Seurat sums only the anchor features, so its anchors differ slightly there.
    `recompute_residuals=False` keeps an SCTransform query's own. Two SCTransform assays
    switch the default to `"SCT"` with a warning, as in Seurat; they were refused.
    An SCTransform assay that lost its models when it was read from a file is refused.
  - `map_query(reference_reduction=)` now defaults to the reduction the anchors were found
    in, or `"pca"`. SCTransform anchors found without one are refused, as in Seurat.
  - The model `sctransform` stores gains `residual_mean`, its clip range and its variance
    floor. A reference normalised by an older truecell needs `sctransform` again to be
    mapped onto with `"SCT"`; storing them changes no other result.
  - Anchors are the same as Seurat 6.0.1's, and scores, projections, transferred labels
    and `ref.pca` agree to 1e-7, in eight runs on the transfer bundle, the SCT ones given
    R's model parameters (`tests/test_transfer_reduction_vs_seurat.py`).
  - Refused with a message: `reduction="lsiproject"` or `"rpca"`, `reduction="cca"` with
    `"SCT"` or `reference_reduction`. `reference.assay` and `query.assay` are the objects'
    `active_assay`.
- **Seurat's object helpers** (M1): `split_object` (`SplitObject`),
  `cells_by_identities` (`CellsByIdentities`), `regroup_idents` (`RegroupIdents`),
  `top_features`, `top_cells` and `top_neighbors` (`TopFeatures`, `TopCells`,
  `TopNeighbors`) and `hvf_info` (`HVFInfo`), all at the top level. Each follows
  Seurat 6.0.1's ordering rules, which is where helpers like these go wrong
  unnoticed: `split_object` returns groups in order of first appearance, not level
  order; `regroup_idents` runs Seurat's sequential loop, in which a class relabelled
  as a later class is counted again at that class's turn, breaks ties in
  `table()`'s order and leaves the levels in the order the loop set them; `Top`
  breaks ties among equal magnitudes the way `rev(order(abs(x)))` does. All seven
  are checked on a planted dataset against Seurat
  (`tests/test_object_helpers_vs_seurat.py`, regenerated by
  `tests/data/make_object_helper_bundle.py` and
  `make_object_helper_r_reference.R`), and each of the 21 rules was broken on
  purpose to confirm a test fails. `hvf_info` matches Seurat to 1e-14 for mvp and
  disp, selection and rank included, and to 1e-12 for vst (see the loess entry
  under Fixed). truecell keeps
  only the latest selection method's statistics, so `hvf_info` raises for a method
  that has since been replaced, where Seurat would answer.
- **`sctransform` stores sctransform's `variance` feature attribute**, the row
  variance of the counts, the middle column of Seurat's `HVFInfo` on an SCT assay.

- **The rest of Seurat's count-matrix readers** (M1). `truecell.io` gains
  `read_10x_h5` (`Read10X_h5`, Cell Ranger 2 and 3+ HDF5, several genomes, feature
  types split in order of appearance, protein counts divided by the file's
  `protein_scaling_factor`), `read_mtx` (`ReadMtx`), `read_starsolo`
  (`ReadSTARsolo`), `read_parse_bio` (`ReadParseBio`) and
  `read_10x_probe_metadata` (`Read10X_probe_metadata`). `read_10x` now takes
  `Read10X`'s arguments, `gene_column`, `cell_column`, `unique_features` and
  `strip_suffix`, reads several directories at once with Seurat's barcode prefixes
  (`"<name>_"` from a dict, `"1_"`, `"2_"` from a list), and returns a dict per
  feature type, `"Gene Expression"` first, when the features file has more than one.
  The older `var_names` and `make_unique` still work. Every reader is checked
  against Seurat 6.0.1 on 20 planted cases (`tests/test_readers_vs_seurat.py`,
  regenerated by `tests/data/make_reader_bundles.py` and
  `make_reader_r_reference.R`): names, order and counts match exactly, and each of
  the 16 rules the readers follow was broken on purpose to confirm a test fails.
  Seurat 5.5.1 agrees on 19 of the 20; on the last, its `Read10X_h5` returned a
  feature type with a single feature as a bare vector without names, which 6.0.0
  fixed (`drop = FALSE`) and truecell follows.
  Two places truecell stops where Seurat goes on: several directories whose features
  differ (Seurat binds them by position and keeps the first directory's names) and a
  URL passed to `read_mtx` (Seurat downloads it).

- **`load_visium` reads `filtered_feature_bc_matrix.h5`** (#215), the file
  Seurat's `Load10X_Spatial` reads by default, so a Visium download with only the
  `.h5` file loads. A bundle with both reads the `.h5` file, and one with only the
  `filtered_feature_bc_matrix/` folder, or a machine without `h5py` (the
  `anndata` extra installs it), reads the folder as before; the two hold the same
  matrix. `filename=` names another file in the bundle, as `Load10X_Spatial`'s
  `filename` does, and that file must exist. Checked against Seurat 6.0.1 on a planted bundle that has the
  matrix both ways (`tests/test_load_visium_h5.py`, regenerated by
  `tests/data/make_visium_h5_bundle.py` and `make_visium_h5_reference.R`):
  features, spots, counts and coordinates match exactly, `filter.matrix = FALSE`
  on a raw file with spots outside the tissue included. Cell Ranger 2's layout
  with one genome reads too; several genomes are an error, where Seurat keeps a
  layer per genome. Protein counts are divided by the file's
  `protein_scaling_factor` when the file holds more than one feature type, as
  Seurat and `read_10x_h5` divide them. Where the
  file holds several feature types, Seurat keeps one layer per type and
  truecell one counts layer in file order, as from the folder. With
  `filter_by_tissue` truecell drops the spots outside the tissue from the
  counts as well, so from `raw_feature_bc_matrix.h5` it keeps the tissue's
  spots, where Seurat keeps them all in the counts. Two unusual bundles now
  follow Seurat: one with an unreadable `.h5` beside the folder raises
  instead of reading the folder, and one with a filtered `.h5` beside only
  `raw_feature_bc_matrix/` reads the `.h5`.

- **`docs/parity.md`, a table of every Seurat export.** All 327 exports of
  Seurat 6.0.1, functions, S4 classes and operators, are classified as ported (148),
  partly covered (31), planned with a milestone (88) or not applicable with a
  reason (60). `tools/seurat_parity.py`
  generates the page from `tests/data/seurat_parity.json`, and
  `tests/test_seurat_parity.py` fails when Seurat exports a function nobody has
  classified or a classification names something truecell lacks, so a new Seurat
  release shows up as a red test.

- **An end-to-end example script.** `tutorials/run_scrna_pipeline.py` runs QC,
  normalisation, PCA, clustering, UMAP and marker genes on a 10x folder, an
  `.h5ad` file or the built-in PBMC 3k, and writes cell metadata, marker tables,
  plots and a `summary.json`. Unlike the tutorials it makes no comparison with R.
  Contributed by Jing Lin (#159).

### Changed

- **BREAKING: an assay gets its own key when it is stored (#409).** One made without a
  key was `rna_`, so after `obj.assays["ADT"] = assay` its features could not be read as
  `adt_CD3`. It now has no key until it is stored, and then the one from its name,
  `adt_`, as in Seurat. An assay whose key is taken is copied and gets one from its name,
  with Seurat's warning, "Key 'rna_' taken, using 'hto_' instead". `create_assay_object`
  and `create_assay5_object` have `key=""` where they had `key="rna_"`; a key you pass is
  kept. `create_truecell_object(assay="my.RNA")` gives `myrna_`, where a v3 assay
  stopped and a v5 one had a key that is not valid. A name with no ASCII letter or digit
  gives `x_`, where Seurat's key depends on the locale or is random, or it stops.
- **The tutorials publish exact-search comparisons beside the default ones (#408).**
  Seurat's default neighbour search is approximate and truecell's is exact. With both
  exact, truecell's CCA and RPCA clusters on ifnb are Seurat 6.0.1's, cell for cell, and
  so are the CITE-seq RNA clusters and labels once both start from the same variable genes.
  `cbmc_citeseq_verify.R` takes `CBMC_EXACT_NN=1`, `pbmc3k_tutorial.py` and
  `cbmc_citeseq_tutorial.py` take `--seurat-genes`, and `anchors_verify.R` makes the
  search inside `IntegrateData` exact too. The cell-cycle, JackStraw and sketch pages
  are measured again after #407, and `--report` holds them to it.
- **BREAKING: each reduction has its own key, and so has a sketched assay (#406).**
  `fetch_data("PC_1")` finds a column by its key and read the first match, so of two
  reductions with one key only the first could be read. As in Seurat, a reduction whose key is taken gets
  one made from its name, with a warning: a second Harmony run stored as `h2` has the
  columns `h2_1`, `h2_2`. `project_data` gives `pca.full` the key `pcafull_` and
  `ref.umap` the key `refumap_`, which were `PC_` and `refUMAP_`, and `sketch_data`
  gives the sketched assay `sketch_`, which was `rna_`.
- **BREAKING: truecell draws the cells and genes Seurat draws (#407).** Where Seurat
  calls R's `sample()` after a `set.seed`, truecell used NumPy's generator, and its
  results differed by the luck of the draw. It now uses R's generator with Seurat's
  seeds, as `sctransform` already did.
  - `add_module_score` and `cell_cycle_scoring`: the same control genes, from the same
    expression bins, and in every part of a split layer. On the THP-1 tutorial all
    20,729 cells have Seurat's phase; it was 96.0 %.
  - `jack_straw`: the same permutations. `seed` is now an offset, 0 by default, because
    Seurat seeds replicate `i` with `i`. On PBMC 3k both tools keep 14 PCs; truecell
    kept 13.
  - `leverage_score` on many cells and `sketch_data`: the same projection and the same
    cells as Seurat 6.0.1, all 2,000 of the ifnb tutorial's sketch. 5.5.1 drew in
    another order, so it gives other scores and cells.
  - `find_markers` and `find_all_markers` with `max_cells_per_ident`: the same cells.
  - `leverage_score` scores the genes in the assay's order, as Seurat does, whatever
    the order of `features`. With a gene that does not vary it leaves such genes out
    and warns; it stopped with `LinAlgError: singular matrix`.
- **BREAKING: `run_umap(graph=)` lays out the graph as Seurat's `RunUMAP.Graph`
  does (#274).** The graph is laid out as given, where truecell laid out
  `max(G, Gᵀ)`, so an asymmetric graph such as `RNA_nn` gives another layout; a
  symmetric one such as `wsnn` or `RNA_snn` keeps it. The embedding is centred,
  each coordinate's mean taken off, as `RunUMAP.Graph` centres it, so every graph
  layout moves. A graph with no edges raises a clear error, where umap-learn
  failed on a zero-size array. New `n_epochs`, Seurat's `n.epochs`:
  `n_epochs=0` gives Seurat's layout: in the installed umap-learn 0.5.12, 0
  epochs means no optimisation, so it is the spectral start alone. It was checked by calling
  umap-learn's `simplicial_set_embedding` with Seurat's arguments from Python,
  since Seurat 6.0.1's own call does not run on umap-learn 0.5.12. The default stays an optimised layout of
  200 epochs, a deliberate difference written up in the fidelity page. In
  reduction mode `n_epochs=None` leaves it to umap-learn, as before. The
  docstring notes the memory a graph of many components takes, and that with SciPy
  1.13 the layout of an asymmetric graph mostly does not repeat, whatever `seed` is (#274).

- **BREAKING: `run_ica` runs its ICA as Seurat's `RunICA` does (#270).** It
  ran scikit-learn's `FastICA` from a random start, with 200 iterations and a
  tolerance of 1e-4, so its embeddings agreed with Seurat's at |r| 0.998 to
  1.000. It still runs `FastICA`, now set up as Seurat's default `icafast` runs:
  parallel updates from the identity, unit-variance sources, `max_iter=100` and
  `tol=1e-6`, the components ordered by the variance they account for. Against
  Seurat 6.0.1, where both converge, the embeddings agree to 9e-14 (5 components)
  and, with `rev_ica`, 6e-15 (4 components), each up to its sign. On PBMC 3k (20
  components) neither tool converges in 100 iterations, and they agree to 3e-10
  against both 5.5.1 and 6.0.1 because they take the same steps; an unconverged
  run can part from R's, so `run_ica` now warns when it uses every iteration.
  `seed` changes nothing, as `set.seed` changes nothing in R. `icaimax` and `icajade` are not offered. **`run_pca` and `run_spca`
  now stop without variable features, as `run_ica` does** ("No variable
  features"), where they ran on every feature, as Seurat's `PrepDR5` stops: run
  `find_variable_features` first, or pass `features=` (for a protein PCA, every
  protein). All three also follow `PrepDR5` in dropping a requested feature with
  no variance, with a warning, where it stayed in the reduction with a loadings
  row of zeros, so the feature list can be shorter. Also as in Seurat 6.0.1:
  - no feature with any variance stops;
  - in `run_ica`, more components than features stops, as in R,
    where truecell gave fewer components silently; `nics` is capped at the
    cells only;
  - `rev_ica`, Seurat's `rev.ica`, is new, and the call is logged as
    `RunICA.<assay>`, as `run_spca` now logs `RunSPCA.<assay>` (#270).

- **BREAKING: `find_neighbors` names its graphs after the reduction's assay
  (#299).** It named them after the active assay, or `assay=`. Seurat's
  `FindNeighbors` with `dims` takes the assay the reduction was made from and does
  not use `assay`: neighbours on a protein PCA (`apca`, run on `ADT`) with RNA
  active give `ADT_nn` and `ADT_snn`, and a `Neighbor` named `ADT.nn`, each with
  `ADT` as its assay, where truecell wrote `RNA_nn` and `RNA_snn`. So code ported
  from R that names the protein graph (`FindClusters(graph.name = "ADT_snn")`)
  failed; neighbours on `apca` and then `pca` kept only the RNA graphs; and
  `find_clusters()` clustered the protein graph under the RNA name, where Seurat's
  `FindClusters()` stops because `RNA_snn` is not there (truecell now stops the
  same way: pass `graph_name="ADT_snn"`). All checked in Seurat 6.0.1. An `assay=`
  that differs from the reduction's warns that it is not used; it still names the
  graphs of a reduction with no assay recorded. `run_harmony`, `run_umap(dims=)`
  and `run_tsne` now record the assay of the reduction they ran on, as Seurat's
  do, where they recorded the active assay: so neighbours on a Harmony run on
  `apca` are `ADT_nn` and `ADT_snn` and leave `RNA_snn` alone, where they replaced
  it and `find_clusters()` clustered the protein graph. `find_multi_modal_neighbors`
  gives `wknn` and `wsnn` the first reduction's assay, as Seurat does. When its
  graph is missing, `find_clusters` names the graphs the object has. Graphs built
  on a reduction of the active assay, as in the usual RNA, SCT, sketch and
  integration workflows, keep their names.

- **BREAKING: the `dims` defaults are Seurat's (#198).** `find_neighbors` used
  every computed dimension where Seurat's `FindNeighbors` uses `dims = 1:10`, and
  `run_tsne` every one where `RunTSNE` uses `1:5`: with the usual 50 PCs, a
  call that left `dims` out built a different graph, and so other clusters,
  from the same object as Seurat. Both now default to Seurat's
  (`range(10)`, `range(5)`). `find_neighbors`, `run_tsne` and `run_umap` stop
  when `dims` goes past the dimensions computed, as `FindNeighbors` does ("More
  dimensions specified in dims than have been computed"); `RunTSNE` instead
  warns and embeds the dimensions that exist. `dims` must be whole-number
  positions: a boolean mask, a float, a negative position or a bare number
  raises, where a mask used to index by mask and a float or a negative position
  picked columns silently. `run_umap` needs `dims=` or `graph=`, exactly one, as
  `RunUMAP` does: it fell back to every dimension of the reduction. It also
  stops when `dims` is shorter than `n_components`, as `RunUMAP` does. `find_clusters` reads
  `"<assay>_snn"` and no longer falls back to the unweighted `"<assay>_nn"`
  graph, which gave other clusters than any SNN graph; pass `graph_name=` to
  cluster another graph. `score_jackstraw` scores PCs 1 to 5 (`dims=5`; it
  scored every PC `jack_straw` computed, still available with `dims=None`) and
  `viz_dim_loadings` draws PCs 1 to 5 (it drew 1 and 2), as `ScoreJackStraw`
  and `VizDimLoadings`. `score_jackstraw` stops when asked for more PCs than
  `jack_straw` computed, as `ScoreJackStraw` does; it scored fewer without a
  word. `viz_dim_loadings` and `dim_heatmap`, which take PC numbers from 1 as
  Seurat's do, refuse a 0 or a number past the last PC: a 0 drew the last PC
  titled "PC 0", and two skill examples passed `range(9)`. `tools/compare_defaults.py`
  now reads R's `1:10`, which it skipped before; it compares 372 defaults, 6
  more, and found the last two. Calls that pass valid `dims` are unchanged.

- **`tools/compare_defaults.py` no longer skips what it cannot read (#217).** It
  skipped R's `NA`, so `find_transfer_anchors(k_filter)` and `feature_plot`'s
  cutoffs were never compared. It compared nothing for a Seurat argument that
  truecell names another way (`filter.matrix` is `filter_by_tissue`,
  `nfeatures` is `n_features`, `cols` is `palette`); 56 such names are now
  mapped. It compared nothing for `add_module_score` either, as its entry named
  the `AddModuleScore` generic, which declares only `object` and `...`; it now
  names the method. It compares 430 defaults, 51 more, and that found five
  differences no one had written down:
  - `viz_dim_loadings` draws the 15 most positive and 15 most negative genes,
    where `VizDimLoadings` draws the 30 largest by magnitude (#281);
  - `find_spatially_variable_features` defaults to Moran's I, where
    `match.arg` makes Seurat's default the mark variogram (#282);
  - `calc_perturb_sig` reads the `gene` column, which the Mixscape vignette
    passes, where `CalcPerturbSig` reads `guide_ID`;
  - `project_data` projects the sketch's UMAP, where `ProjectData`'s
    `umap.model = NULL` skips it, as `map_query` already did;
  - `spatial_dim_plot` and `spatial_feature_plot` scale the spots to the image
    `load_visium` read, where `image.scale = "lowres"` names the low-resolution
    one; it is the same image unless `image_resolution="hires"` was passed or
    the bundle has no low-resolution image.

  The first two have since been fixed, and the last three are listed as kept. The
  written reason for `variable_feature_plot(log)` was false and now says what
  truecell does (#211). The seven defaults it still cannot read are named, each
  with what it resolves to; two of them, the colour scales of `feature_plot`
  and `image_feature_plot`, differ from Seurat's as a plotting choice. The 375
  Seurat arguments truecell has no parameter for, under any name, are listed by
  function in `tests/data/seurat_arguments_not_ported.json`, 32 with a reason.
  `tests/test_default_parity.py` fails on a new one of either, so a Seurat
  release that adds an argument shows up. It fails as well on a listed
  argument truecell has since ported, until `--write-not-ported` removes its
  line, so a later rename of that parameter shows up too, and on two Seurat
  arguments mapped to one truecell parameter.

- **The R references now run against Seurat 6.0.1.** They were taken on 5.5.1, and
  Seurat has since released 5.6.0 (threaded numerical backends), 6.0.0 (scSLIDE,
  10x Atera) and 6.0.1. All 18 tutorials were re-run and every R output compared
  with the 5.5.1 output, then repeated with 5.5.1 rebuilt side by side to be sure the
  differences come from the version. Normalisation, variable features, PCA values,
  the SCT model and eight of nine `FindMarkers` tests agree to 1.6e-10; the `LR`
  test's p-values differ by up to 6.4e-5 without crossing any threshold. What moved
  (CCA anchors, R's cluster labels, sketched leverage, `Radius()` on a `VisiumV2`) is
  listed in `docs/fidelity.md`, as is the Moran's I p-value spread, which is run-to-run
  noise in R and not a version effect. `tests/data/seurat_formals.json` was
  refreshed (seven formals changed) and `tests/test_default_parity.py` pins 6.0.1.
  The Visium parity test asserted that `Radius()` returns `NULL`, which Seurat fixed
  in 5.6.0; it asserts the 6.0.1 behaviour now.

- **BREAKING: `merge` keeps what Seurat's `merge` keeps (#189).** It kept only
  the genes and assays every object shared, and dropped the images: 400 and 300
  genes in gave 300 out, a protein assay one object had disappeared, and
  nothing said so. Repeated cell names raised "Cell names must be unique".
  Checked against Seurat 6.0.1 on three objects, for v5 and v3 assays. Every
  gene is kept, in order of first appearance, and is 0 in the cells of an
  object that lacks it, as in Seurat's layers after `JoinLayers` (truecell
  still joins them: one `counts`, not `counts.1` and `counts.2`). Every assay
  is kept, over the cells of the objects that have it; an assay only one object
  has is kept whole. A layer that not every object has is dropped, with a
  warning: Seurat keeps it per object (`data.1`), but `normalize_data` or
  `scale_data` on the merge makes it again over every cell. On v5 assays the
  variable features, and each feature-metadata column, are the last object's
  that has them, as Seurat's are; a v3 merge has none, as Seurat's
  `merge.Assay`. Two or more SCTransform assays follow `merge.SCTAssay`:
  `scale.data` keeps the genes any object scaled and every model fitted (#248,
  below), the merge has no variable features, and a repeated model name becomes
  `model1.1` (it was `model2`). Images are
  kept; a name already taken gets the object's project added (`"fov.B"`), as
  Seurat names it. Cell names that repeat are renamed `"<cell>_<i>"` in every
  object, with Seurat's warning, after any `add_cell_ids` prefix. The
  identities keep each object's levels in order (they were sorted, so `"10"`
  came before `"2"`). Reductions and graphs are still dropped, as by Seurat's
  default `merge.dr = FALSE`. `integrate_data`'s weight step now prefixes the
  reference and query cells, so a barcode both use no longer breaks it.

- **BREAKING: `aggregate_expression` and `average_expression` group, name and
  read assays as Seurat does.** They read only the active assay; Seurat reads
  every assay, so on an object with RNA and ADT they now return a dict of two
  frames unless `assays=` says otherwise. One missing `group_by` value raised
  `TypeError`; the cell is now left out. As in Seurat 6.0.1's
  `PseudobulkExpression`, each with Seurat's message as a warning:
  - a `group_by` column with one value is ignored, and with none left every
    cell is in one group, `"all"`;
  - the groups follow the columns' levels (a categorical's categories, numbers
    as numbers), where they were sorted as text;
  - an `_` in a value becomes `-`;
  - a name that does not start with a letter gets a `g`, so clusters `0`, `1`,
    … come back as `g0`, `g1`, …;
  - numbers are named as R writes them (`1`, not `1.0`);
  - an assay is warned about the `features` it lacks, and one with none of
    them is skipped;
  - a v5 assay's layer is found as `Layers(search =)` finds it, so split
    layers (`counts.x`, `counts.y`) are summed together over their own cells;
    split `data` layers stop `average_expression` with an error saying to
    join them, as Seurat averages them without undoing the `log1p`, and so
    does a search that finds another layer (`scale.data` for `data`);
  - a v5 assay without the layer gives zeros and a v3 assay with it empty is
    skipped; the layer was read from another one, so `average_expression` on
    an ADT assay never normalised applied `expm1` to its counts;
  - `features` come back in a v5 assay's own order and, from a v3 assay, in
    the order asked;
  - with `return_object=True`, the identities keep the groups' order and each
    `group_by` column holds the name's field (`g0`, `d-3`), not the original
    value; the identities get no metadata column of their own.
  Checked against Seurat 6.0.1 on an object with two assays
  (`tests/data/make_aggregate_groups_reference.R`). The guided tour's `FCER1A`
  cell looks its clusters up by the new names (#212).

- **The macOS canary retries legs that never got a runner.** Every red canary run
  so far was GitHub capacity: a leg left without a macOS arm64 runner is cancelled
  after about 15 minutes with no step run. A new workflow re-runs only those legs,
  30 minutes later, up to three times. A leg that ran and failed is left red.
- **The sdist size check allows 16 MB, up from 8 MB.** The test data under
  `tests/data`, mostly references taken in R, is 4.6 of the sdist's 7.4 MB, and
  #232 and #234 would each have taken it past 8 MB. The check still fails on the
  tutorial figures, by name, and on the build it was written after, which
  unpacked to 201 MB.
- **`find_all_markers` no longer prints and hides errors (#182).** It caught
  every exception, printed one line per cluster and returned an empty table, so
  a mistyped `test_use` looked like "no markers". An unknown `test_use` now
  raises before any cluster is tested. `find_markers` checks it first too (it
  used to check only after the pre-filters, so a typo with every gene filtered
  out returned an empty table), and so does `find_conserved_markers` (which
  warned per level and then said no level yielded markers). A cluster whose
  test fails with a `ValueError`
  is left out with a `RuntimeWarning` naming it and the reason, as Seurat's
  FindAllMarkers warns "When testing A versus all"; any other error is raised.
  An empty table warns "No DE genes identified", as Seurat's does.

- **BREAKING: `add_module_score` names the genes it cannot find, and stops when
  a programme has none (#201).** Genes not in the assay were left out silently,
  and a programme with none of its genes in the assay scored 0 in every cell,
  which looked like a real result. Each programme now warns with the names of
  its missing genes, as Seurat's `AddModuleScore` does. If a programme is left
  with none, every programme is matched again ignoring case, and one still
  empty raises `ValueError`; Seurat stops there too. A gene listed twice now
  counts once, as R's `intersect` makes it (so the control draws of the
  programmes after it in the same call shift too). `cell_cycle_scoring` warns
  the same way: PBMC 3k, filtered at three cells, lacks 7 of the 43 default S
  genes and 10 of the 54 G2/M genes, which were already left out, so its
  scores are unchanged. Data whose gene names differ only in case from the
  lists, such as mouse symbols scored with the default human lists, now get
  real scores and phases instead of 0 and "Undecided" for every cell. The
  case match compares names as text, where R reads each one as a regular
  expression.

- **BREAKING: `CC_GENES` is Seurat's `cc.genes.updated.2019` (#202).** It said
  it was, but mixed Seurat's two lists: its S list was `cc.genes` with MCM7 in
  place of MCM2, so it lacked POLR1B and MRPL36 and had RPA2 and BRIP1 in
  their place, and three of its symbols (MLF1IP, FAM64A, HN1) were names HGNC
  has since changed, which data with current symbols does not have. Both of
  Seurat's lists now ship, equal to the Seurat package's (checked in the tests):
  `truecell.module_score.CC_GENES_UPDATED_2019`, the default and still
  `CC_GENES`, and `CC_GENES_2016`, Seurat's `cc.genes`, for data annotated with
  the older symbols. `cell_cycle_scoring`'s default calls change. On PBMC 3k
  (whose annotation has CENPU but still FAM64A and HN1), after the usual QC, 1,186 / 985 / 467 cells in G1 / S / G2M became
  1,106 / 1,025 / 507 (1,168 / 1,046 / 424 with this release's other changes), and the default lists now lack 5 S and 11 G2/M genes
  there (7 and 10 before). The cell-cycle tutorial's R side now scores Seurat's
  own list and stops unless it is the one truecell scored; on THP-1 per-cell
  phase agreement with R was then 95.98 % (95.86 % before); since #407, above, it is every
  cell.

- **BREAKING: `viz_dim_loadings` draws the genes `VizDimLoadings` draws (#281).**
  It drew the `n_features=15` most positive and 15 most negative genes of each
  PC. Seurat's default draws the 30 largest by magnitude, whatever their sign,
  so a PC whose large loadings are mostly of one sign showed other genes: on
  PBMC 3k, PC 1's 30 are MALAT1 and 29 positive, myeloid genes, where truecell showed 15
  T-cell genes at the negative end. `n_features` now counts every gene drawn
  and defaults to Seurat's 30, and the genes are `top_features`' (Seurat's
  `TopFeatures`), bottom of the y axis first, as ggplot lays out
  `VizDimLoadings`. They equal Seurat 6.0.1's on synthetic loadings and on
  PBMC 3k, balanced or not. The bars stay coloured by sign, where Seurat draws
  a blue point per gene. A call that passed `n_features=15` now draws 15 genes
  in all. The PBMC 3k tutorial's loadings figure is redrawn with the default.
  New arguments:
  - `balanced=False`, Seurat's `balanced`: `True` takes `round(n_features / 2)`
    from each end, the most positive at the bottom, so `n_features=30,
    balanced=True` draws the genes the old default drew, now in Seurat's order;
  - `projected=False`, Seurat's `projected`, to draw the projected loadings
    (#281).

- **BREAKING: `dim_heatmap` draws the genes `DimHeatmap` draws (#301).** It drew
  the 10 highest- and 10 lowest-loading genes of every PC, whatever `balanced`
  said, most positive at the top, and had no `nfeatures`. It now takes Seurat's
  `nfeatures=30` and draws `top_features`' genes (Seurat's `TopFeatures`): 15 from
  each end by default, the most negative at the top and the most positive at
  the bottom, as `DimHeatmap` lays them out, so the default heatmap gains 10 rows
  and is turned upside down. `balanced=False` now picks the genes too, the
  `nfeatures` largest by magnitude. Seurat 6.0.1 draws only two genes there: it
  reads `TopFeatures`' unbalanced vector as the balanced pair, `[[2]]` and
  `[[1]]`. truecell draws them all, in the balanced order, and does not copy
  that. Genes, their order and the cells equal Seurat 6.0.1's on synthetic data;
  on PBMC 3k (`cells=500`) PCs 1 and 2 draw R's genes in R's order. New
  arguments:
  - `cells` also takes a list of cell names, drawn in that order in every
    panel, or one such list per PC, as Seurat's `cells` does;
  - `projected=False`, Seurat's `projected`, to rank the genes by the projected
    loadings (#301).

### Fixed

- **BREAKING: `glm_pca` recovers from a gene seen in one or two cells (#464).** Such a gene put the starting
  factors so far off that the fit never came back. On PBMC 3k (1,000 variable genes, 10
  components) the Poisson deviance was 2.7e14 after the default 100 rounds, against 2.1e6 for a
  model without factors, and the negative-binomial fit expected more than 1e60 counts of a gene
  in one cell. The start is now halved until it is no worse than that model. The Poisson fit ends
  at 1.28e6, and both expect at most about 320 counts, where the largest is 419. The Poisson fits
  of ifnb and panc8 failed and recover in the same way. With `family="nb"` a gene that makes up
  most of a cell, or one in a very deep cell, can still be given a mean far above the counts, as
  in panc8; a `RuntimeWarning` now names it. A step is also judged by what the fit lowers, the
  deviance plus the ridge, not by the deviance alone, which ended a fit with a large `penalty`
  before its optimum. A fit still improving after `max_iter` rounds gives a `RuntimeWarning`. Very
  shallow counts no longer stop it with `ArpackNoConvergence`.
- **BREAKING: `glm_pca(family="nb")` finds the most likely `theta` (#464).** Newton's method started from the
  method of moments and gave that guess back where the likelihood was not concave around it. In
  panc8 it kept 1, where 0.19 is the most likely. It is searched for now.
- **BREAKING: `run_mixscape` writes your control label in `mixscape_class.global` (#464).** It wrote
  `"NT"` whatever `nt_class` was; Seurat writes `nt.class.name`. Nothing changes where the
  controls are called `"NT"`.
- **`get_tissue_coordinates` of an image stops for a name it does not have (#464).** An unknown `boundary=`
  gave an empty table, where Seurat stops, and unknown `cells=` of a segmentation were left out
  without a word. A cell of the image that has no polygon is still left out. `boundary=` may now name a
  set of molecules, as in Seurat, and their table has the gene, in `molecule`. With `cells=`,
  molecules that record no cell were all returned; that is an error now.
- **`from_anndata` warns when `obsm` lacks the `spatial_key` you name (#464).** The object had no image and
  nothing said why.
- **`as_graph(assay_used=)` works on a `Graph` (#464).** It returned the graph as it was, with its old assay.
  `generics.as_graph` takes `assay_used` too.
- **BREAKING: `local_neighborhood` never counts a cell as its own neighbour (#456).** Where cells share
  coordinates, after rounding or binning, the first of the nearest was left out, which could be
  another cell: the only cell of its type had one of that type around it. The cell itself is
  left out now. Results change only for cells that share their place with another; the Xenium brain and
  breast sections have none. A `k` below 1, or not a whole number, is an error.
- **A dataset download that stops early is an error, and is not kept (#455).** The file was written
  under its own name and its length was not checked, so a connection that dropped left part of
  a file, which every later call read as the dataset. Now a file gets its name only when every
  byte the server announced has arrived, and an archive is extracted elsewhere first and then moved into place.
  An interrupted download, extraction or parse leaves nothing that a loader would read, and
  two calls for one dataset at once no longer get in each other's way. If a dataset you
  downloaded with an earlier version fails to load, call its loader once with `force_download=True`.
- **BREAKING: `find_markers(features=)` stops when it has none of the genes (#453).** A misspelt gene
  gave an empty table, which reads as no difference. Seurat stops as well. So does
  `find_conserved_markers`. Genes it lacks among others are left out, as before.
- **BREAKING: one name can be given as text wherever a list of names is taken (#453).** Text is a sequence of
  letters, so `fetch_data("CD3E")` looked for `C`, `D`, `3` and `E`,
  `run_pca(features="CD3E")` said that no feature was found and advised to run
  `scale_data`, `join_layers("counts")` joined nothing, and `variable_features = "CD3E"` stored four
  letters. All now read it as one name: `obj[...]`, `fetch_data`, `set_ident`, `diet_truecell`,
  every `features=`, `cells=` and `anchor_features=`, and the names given to a new
  object, assay, reduction or graph. Where one entry per object or cell is needed, text is one entry:
  `merge(b, add_cell_ids="AB")` gave the prefixes `A` and `B`, and is now an error.
  When none of the features is there, `run_pca`, `run_ica`, `run_spca`, `leverage_score` and
  `sketch_data` name them.
- **BREAKING: `subset(features=)` removes an assay that has none of the features (#452).** Such an
  assay stayed in the object with no features. Merging then took the union of features and
  gave this object's cells zeros for the other's: cells with 100 counts each of three proteins
  had 0 of all three. As in Seurat, the assay goes, and after the merge those cells are not
  in it. The active assay having none of the features is an error, as before. Reductions follow
  Seurat too: loadings keep the features asked for, and a reduction with loadings for none
  of them goes. UMAP and others without loadings stay. A warning names what is removed, which
  Seurat does without one. In a v3 assay a feature named twice is taken once; it was an error.
- **A change to a merged or subsetted object no longer reaches the ones it came from (#457).** After
  `m = a.merge(b)`, a value changed in `m.images["i"].centroids` or in
  `m.images["i"].image` changed in `a` too. The same went for a reduction's
  projected loadings and `misc`, an assay's `misc` and the recorded commands, after `subset` as
  well. All are copied now. `subset` does not copy a Visium image's pixels, so that splitting an
  object takes no more memory: it gives a view of them that cannot be written to. Matrices on disk
  and a fitted UMAP model stay shared, and `diet_truecell` shares as its documentation says.
- **BREAKING: anchors are refused once an object's cells are in another order (#450).** Anchors name cells by
  position. After `obj.meta_data.sort_values(..., inplace=True)`, `transfer_data`, `map_query` and
  `integrate_data` gave about two cells in three another cell's label or correction, without a
  message. They now raise `ValueError`; find the anchors again, or undo the sort with
  `obj.meta_data = obj.meta_data.loc[obj.assays["RNA"].cells()]`. Any other table you assign
  is put in the object's order.
- **BREAKING: Mixscape gives the guide labels to their own cells (#450).** `run_mixscape` and `mixscape_lda`
  handed the labels of the signature's cells to the object's cells in turn. After sorting the
  metadata in place, every guide lost its genes and every cell was called NP. An object merged
  with cells that have no signature works too.
- **BREAKING: one anchor is not enough for `transfer_data` and `integrate_data` (#450).** `k_weight` was lowered to
  1, so every weight was 0 and every label missing. They now raise `ValueError`.
- **`jack_straw` looks at a PCA that Scanpy ran (#450).** `from_anndata` read the variance Scanpy records as
  `run_pca`'s, so a PCA of data that were not scaled passed for one of the scaled layer, and
  pure noise had p = 1e-8. It now raises, as without that record.
- **`find_multi_modal_neighbors` removes the weights of an earlier call (#450).** `RNA.weight` and `ADT.weight`
  stayed beside the `pca.weight` and `pcb.weight` of the last one. A warning names those removed.
- **`run_pca` and `run_spca` leave NumPy's random numbers alone (#450).** They set its global seed,
  so numbers you drew afterwards were the same each time. Their own results are unchanged.
- **Identities given for cells the object lacks are announced (#450).** `obj.idents = {cell: name}` left
  such cells out without a message. Seurat warns too.
- **`run_mixscape` removes an earlier run's posterior (#450).** After a run with `prtb_type="KD"`, the
  `mixscape_class_p_ko` of the run before stayed beside the new classes.
- **Missing counts are announced, and tables with pandas' own number types are read (#450).** Counts
  holding missing or infinite values were taken without a message, and every step after gave
  results that meant nothing. The likely way to get them is
  `pandas.DataFrame.sparse.from_spmatrix`, whose zeros pandas 3 reads as missing. Creating the
  object now warns, as do `from_anndata` and storing a `counts` layer. A table of `Int64` or
  `Float64` columns is read as numbers; it stopped with a message about SciPy's types.
- **`join_layers` names a layer by whole words (#450).** Given parts it had not split itself,
  `counts_ctrl` and `counts_cd3`, it did nothing. They make `counts`, and `H3K27_ctrl` and
  `H3K27_cd3` make `H3K27`.
- **`reorder_ident` keeps the order of identities that tie (#450).** With the median of a gene most cells
  lack, all are 0. Seurat leaves them as they were; here they came out in any order.
- **`subset(cells="AAAC-1")` and `which_cells(cells="AAAC-1")` take one cell (#450).** The string was read
  letter by letter, as was one given to an assay's `subset`. `which_cells` also returned names
  the object lacks.
- **BREAKING: donor-level `deseq2` with 2 against 2 or 2 against 3 donors uses DESeq2's prior (#448).**
  With so few samples DESeq2 estimates in another way how much the genes' dispersions differ,
  and pydeseq2 does not. truecell took its value, usually the lowest allowed, 0.25, where DESeq2
  has 0.4 to 1.3. Genes with a high dispersion then got p-values that were too small, and genes with a
  low one p-values that were too large. The estimate is now made as DESeq2's paper describes. For 2
  against 2 donors of panc8, 1,650 of DESeq2's 1,685 genes at a 5 % false discovery rate are
  found, against 1,511 before. With more donors nothing changes.
- **BREAKING: `calc_perturb_sig` stops when a replicate has no control cells (#432).** With
  `split_by=`, the cells of a replicate without non-targeting cells were compared with the
  controls of all the others, with no message, so the difference between replicates was
  read as a perturbation: in a test, a guide without any effect was called KO in every such
  cell. It now raises `ValueError` and names the replicate, as Seurat stops. A replicate with
  fewer controls than `num_neighbors` still uses all it has, and now warns with the count.
- **BREAKING: `calc_perturb_sig` refuses more `ndims` than the reduction has (#432).** It used
  those there were and recorded the number asked for. Seurat stops. The default is 15, so
  a PCA with fewer components now needs `ndims=`.
- **BREAKING: `run_mixscape` and `mixscape_lda` stop when a cell has no guide label (#432).** Such
  cells became a class called `nan`: non-perturbed in one, a guide of its own with a
  posterior column in the other. The error gives their number and how to drop them. Seurat
  stops too.
- **BREAKING: `transfer_data` and `map_query` match a named `Series` of labels by name (#432).** A
  `refdata` `Series` was read in the order of its rows, so one that had been sorted or
  shuffled gave the wrong cell types with no message. An index that is not the reference's
  cells now raises `ValueError`; an array, a list or the default index is still read by
  position.
- **BREAKING: no `predicted.id` where nothing supports one (#432).** A query cell whose every score
  is 0, as when its anchors are all reference cells without a label, was given the
  reference's first cell type, as in Seurat. It is now missing (NaN), with a warning that
  gives the number of cells.
- **BREAKING: `k_weight` below 2 is refused (#432)** by `transfer_data`, `map_query`,
  `integrate_data` and `integrate_embeddings`. One anchor always has weight 0, so labels
  were the first cell type and integration changed nothing.
- **`multiseq_demux` says when a hashtag gets no threshold (#432).** Every cell carrying such a
  hashtag is called `Negative`, and nothing said so. A warning now names the hashtags and
  suggests `hto_demux`. With `autothresh=True` it covers every round: a threshold found later
  does not bring back the cells already dropped.
- **`map_query` and `mixscape_lda` remove an earlier call's columns (#432).** A second call with
  other labels left the first call's `prediction.score.*` or `LDAP_*` columns beside its own.
- **`run_harmony` works below 45 cells, and leaves NumPy's random numbers alone (#432).** It stopped
  with "object of type 'float' has no len()" on few cells. It also reset NumPy's global
  random state, so random numbers drawn after it were the same in every run. Results for 45
  cells or more are the same as before.
- **BREAKING: `find_multi_modal_neighbors` keeps the weights of two reductions of one assay
  apart (#432).** Both were written to `<assay>.weight`, the second over the first. They are now
  named by reduction, as `pca.weight` and `ica.weight`. Other calls are unchanged.
- **A cell is no longer its own neighbour in `find_multi_modal_neighbors` (#432).** Where cells have
  the same protein profile, the search can list another one first, and that one was dropped
  in place of the cell itself. On the THP-1 ECCITE-seq screen (four proteins, 20,729 cells)
  the fix adds one edge to `wknn` and moves 60 of `wsnn`'s entries; where every profile is
  different nothing changes. `dims_list` is now checked, where a negative index took the last dimensions, and a `knn_range` too
  small for `k_nn` says so in place of a NumPy broadcast error.
- **BREAKING: donor-level DESeq2 rounds after summing, not before (#434).** With `test_use="deseq2"`
  and `sample_col=`, each cell's count was rounded and then summed. Ambient-corrected counts
  are fractions, so a count of 0.45 became 0 and one of 0.6 became 1. On made-up data without
  any real change, 115 to 158 of 800 genes were called. The counts are now
  summed per group and sample, and the sums rounded, as `aggregate_expression` and DESeq2 do.
- **BREAKING: per-cell `deseq2` stops on counts that are not whole (#434).** It rounded them without a
  word. DESeq2 stops with "some values in assay are not integers"; truecell now raises
  `ValueError`, names a gene, and says to round them or to pass `sample_col`.
- **BREAKING: cells without a donor are left out of the donor-level test (#434).** A missing value in
  `sample_col` was read as a donor called `nan`, which counted as a replicate: two donors and
  some unassigned cells passed for three. These cells are now left out of the whole table, with
  the warning `aggregate_expression` gives, and the donors are counted afterwards.
- **BREAKING: `features=` no longer weakens the donor-level test (#434).** DESeq2 was given only those
  genes, so it scaled the samples and fitted its dispersion trend on a handful of them, and took
  most of a shared rise for sequencing depth: it found 3 to 7 of 30 rising genes, against 27 to
  29. Every gene is now tested and those you asked for are returned. `p_val_adj_bh` is the
  correction over them.
- **BREAKING: an identity in both `ident_1` and `ident_2` is an error (#434).** `find_markers` and
  `find_conserved_markers` compared its cells with themselves, which hides real differences.
  Seurat stops too. The message names the shared identities.
- **BREAKING: `seurat_annotations` is a metadata column like any other (#434).** `aggregate_expression`
  and `average_expression` took `group_by="seurat_annotations"` for the active identities, so
  after clustering they grouped by cluster under that name. They now use the column, and raise
  `KeyError` if there is none.
- **BREAKING: the `t` test on a gene with one value per group (#434).** If every cell of group 1 has
  one value and every cell of group 2 another, `find_markers(test_use="t")` gave p = 1, or
  nearly 0 where rounding left a trace of spread. It is now always 0, with a warning that
  names the genes. Seurat stops there.
- **Wilcoxon p-values keep every digit in large data (#434).** From version 1.18 SciPy returns ranks in
  the precision of the values, and truecell ranks single-precision values as Seurat does, so
  the rank sum lost its last digits above 16.8 million. With 13,999 cells p-values were up to
  0.1 % off. The ranks are now added in double precision. So are the sums behind `avg_log2FC` and
  `average_expression` when a layer is stored in single precision.
- **One gene as a string works in `features=` (#434).** `find_markers`, `aggregate_expression` and
  `average_expression` read `features="CD3E"` letter by letter and found no gene.
- **`latent_vars` with no value in any cell says so (#434).** `find_markers` stopped with "zero-size
  array to reduction operation". It now names the covariates.
- **`mast` on `scale.data` warns (#434).** The hurdle model needs zeros that mean "not detected", and
  scaled values have none. The p-values mean little, and are not Seurat's.
- **BREAKING: `sctransform(vst_flavor="v1")` gives Seurat's model (#436).** Four things differed. The
  search for theta took one step more than R's `theta.ml`, so theta came out too large for
  genes near Poisson. The lowest theta was 1e-10 where sctransform's is 1e-7. Regularized
  thetas under 0.01 were raised to 0.01. And genes with equal residual variance were ranked in
  reverse, in v2 too. On PBMC 8k v1 shared 2,947 of Seurat's 3,000 variable features, and
  residuals were up to 0.46 off. On PBMC 8k and K562 theta is now within 1e-11 of Seurat's,
  and the variable features are the same, in the same order. On ifnb, where rounding makes
  18 of the 2,000 genes drawn for the fit differ, 2,983 are shared, against 2,928 before. The
  default, v2, changes only in the order of tied genes.
- **`sctransform(vst_flavor="v1")` works on cells of one depth (#436).** After downsampling every cell
  to the same total, the fit had no answer and wandered off, so fitted means were far from the
  genes' averages, without a word. The slope on depth is now 0 there, and a gene's mean is its
  average. A gene whose fit does not settle is now reported in a warning.
- **Stored zeros no longer change `sctransform` (#436).** If a counts matrix stored more zeros than
  counts, the median UMI came out 0, and with it the lowest variance that v2 divides a residual
  by. Seurat has the same problem. Counts in single precision now give the same residuals as in
  double.
- **BREAKING: `add_module_score(layer="counts")` draws Seurat's control genes (#436).** Genes with
  equal totals, which counts often have, got averages that differed in the last bit when the
  layer was sparse or on disk. They went to other bins, other controls were drawn, and the scores
  had little to do with Seurat's. Scores from the default `data` layer do not change.
- **`add_module_score` takes gene sets, arrays and single names (#436).** A Python `set` has an order
  that changes from run to run, and the scores changed with it; it is now sorted. A list of
  NumPy arrays or pandas Indexes stopped with "unhashable type", a flat `set` with "not
  subscriptable", and a single name was read letter by letter.
- **BREAKING: a cell without counts has a percentage of NaN (#436).** `percentage_feature_set` gave it 0,
  so an empty cell passed `percent.mt < 5`. NaN is Seurat's answer, and fails the filter.
- **BREAKING: `scale_data(features=)` stops when the assay has none of the genes (#436).** It wrote an
  empty `scale.data`, also when one gene was given as a string, which was read letter by letter.
  A string now works, no match raises `ValueError` as Seurat stops, and genes left out are
  named in a warning.
- **BREAKING: `normalize_data(normalization_method="CLR")` checks `margin` (#436).** Any value but 2 was
  taken for 1. Values other than 1 and 2 now raise `ValueError`; Seurat stops too.
- **BREAKING: Leiden clusters the graph Seurat gives it (#438).** With `algorithm=4`,
  `find_clusters` left out each cell's edge to itself, which Seurat keeps. Leiden then saw a
  lower resolution and could merge clusters: on one made-up population it found 7 or 8
  where Seurat's graph gives 9 or 10. It now takes every entry of the graph, in both
  directions. Leiden labels change; algorithms 1 to 3 do not.
- **BREAKING: `jack_straw` tests a PCA only (#438).** It compares loadings with those of PCAs of
  permuted data, so on an ICA of pure noise it called every component significant
  (p = 1e-131). It now raises on ICA, sPCA and corrected reductions, and on an SCT assay,
  where Seurat stops. A PCA under any name still runs, also one read from AnnData if it is
  a PCA of the scaled layer.
- **BREAKING: a uniform sketch of split layers takes `ncells` from each layer (#438).**
  `sketch_data(method="Uniform")` drew `ncells` cells in all. Seurat draws that many from each
  `data` layer, starting its seed again each time, and truecell now draws the same cells.
  `"LeverageScore"` still asks for `join_layers()`.
- **BREAKING: `run_pca` raises when there is no component to compute (#438).** `n_pcs=0` or a
  single feature stored an empty reduction, and `n_pcs=-3` stored a few components.
- **BREAKING: a cluster column has the resolution as R writes it (#438).** `np.arange(0.1, 1, 0.1)`
  gave a column `RNA_snn_res.0.30000000000000004`. It is now `RNA_snn_res.0.3`, R's 15
  digits. The resolution used is the one given.
- **`sketch_data` draws the same cells for the same seed (#438).** The leverage scores of a small
  dataset started from numpy's global random stream and moved in their last digit. Where
  cells tie, only 86 to 92 of 100 cells were the same in two calls. The scores now start from
  a fixed vector. They also leave out directions the data does not have, so with fewer than
  50 independent ones they sum to that number, not to 50.
- **`leverage_score` reads only its genes from a layer on disk (#438).** It built the whole dense
  matrix of a `LazyMatrix` first: 1,284 MB against 86 MB for 20,000 cells and 4,000 genes.
- **`find_neighbors` runs on fewer cells than `k_param` (#438).** It stopped with scikit-learn's
  error. As in Seurat, it now warns and uses the number of cells less one.
- **A cell is at distance 0 from itself (#438).** With more than 15 dimensions, the distances of
  `find_neighbors(return_neighbor=True)` were off by up to 3e-6. The neighbours and graphs
  are the same.
- **BREAKING: values that come with names go to the cells and genes they name (#440).** A pandas
  Series given to `obj.idents`, `split_layers` or `rename_cells`, and a DataFrame given to
  `set_layer_data` or `set_assay_data`, were read by position. A label table in another order
  than the object gave cells each other's labels, and `find_markers` other genes, without a
  message. They are now matched by their index, as in Seurat. A Series that names some cells
  sets only those identities, and a DataFrame may cover some genes or cells. A name the
  object lacks raises `ValueError`. Lists, arrays and a Series pandas numbered itself still
  go by position.
- **BREAKING: identities stay with their cells (#440).** `obj.meta_data = obj.meta_data.sort_values(...)`,
  or sorting it in place, left the identities in the old order, so `which_cells("A")` gave
  other cells. An assigned table is now put in the object's order by cell name. After sorting
  in place the identities follow the cells, with a warning, as the assays' matrices do not.
  A table over other cells raises `ValueError`: use `subset()` to remove cells, and `join()`
  where pandas' `merge()` drops the index. `obj.idents` also refuses a list or array with
  fewer or more values than cells, which `find_markers` used to accept.
- **BREAKING: a v5 assay refuses a repeated gene or cell name (#440).** The second of two genes with
  one name could not be read, was missing from the averages, and was added to the first by
  `merge`. `create_truecell_object`, `create_assay5_object` and `set_layer_data` now raise
  `ValueError` and name it, as a v3 assay did and as Seurat stops. This includes names that
  become one, such as `HLA_A` and `HLA-A`. The readers in `truecell.io` still make repeated
  gene names unique.
- **BREAKING: an assay with cells the object lacks cannot be stored (#440).** After
  `obj.assays["ADT"] = adt` with every barcode in a filtered object, `scale_data` used the
  removed cells and `merge` brought them back. It now raises `ValueError`, as Seurat stops
  with "Cannot add new cells". Store `adt.subset(cells=obj.cell_names())`.
- **BREAKING: `subset(features=)` stops when the default assay would have no feature left (#440)**, as
  Seurat does, and for an empty list. It returned an object whose default assay was empty. For
  v3 assays it also counts `nCount_RNA` and `nFeature_RNA` again, as Seurat does for them alone.
- **BREAKING: named parts are joined into their own layers (#440).** `join_layers(["counts.x", "counts.y",
  "data.x", "data.y"])` made one layer called `counts.x` and lost `data`. It now gives
  `counts` and `data`. Naming only some parts of a layer raises `ValueError`: the cells of
  the others were lost at the next `merge`. So does naming parts that cannot be joined.
- **BREAKING: missing values stay missing (#440).** `add_meta_data(["a", np.nan, ...], "x")` made a group called
  `nan`. In `split_layers(f)` they made two, `counts.nan` and `counts.None`; they now make
  Seurat's `counts.na`.
- **BREAKING: a v3 assay refuses a matrix of the wrong size (#440).** `set_assay_data("data", m)` took
  any shape. It now needs the assay's genes and cells, and `scale.data` its cells.
- **BREAKING: entries stored in parts are added up first (#440).** SciPy lets a sparse matrix hold several
  entries for one gene and cell. Variable genes were then chosen from wrong variances. The
  assay now keeps their sum; your matrix is not changed.
- **BREAKING: selections are no longer ignored (#440).** `assay["CD3E"]` and `assay[pd.Index([...])]` returned the
  whole assay, and `fetch_data(cells=[])` every cell. The first two now select, and the last
  raises `ValueError`, as Seurat stops. `assay[0]` raises `TypeError`; `assay[0:5]` takes
  the first five features (#454, under Added).
- **A v3 object can be renamed after `diet_truecell` drops `scale.data` (#440).** `rename_cells` raised
  "scaled_features has .. names for 0 rows".
- **BREAKING: three smaller ones (#440).** `LazyMatrix[:, [-2]]` gave the last column, not the last but one, and
  a position past the end now raises `IndexError`. `rename_cells(neighbor, {old: new})` gave
  the old names. `write_lazy_matrix` sorted the entries of the matrix it was given.
- **AnnData and the object no longer share memory (#442).** `as_anndata` and `from_anndata` passed
  matrices on without copying, so a step that writes into `adata.X`, such as `np.log1p(...,
  out=...)`, changed the object's raw counts too, and the reverse. Before normalising, `X`
  and `layers["counts"]` of a v3 assay were one matrix. Everything is now copied: the layers,
  embeddings, loadings, graphs, `uns` and Visium images. For 30,000 genes and 20,000 cells
  with 40 million entries this takes about 0.01 s and 480 MB, the size of the counts.
- **BREAKING: `Graph.as_neighbor` puts the nearest neighbour first (#442)**, as Seurat's `as.Neighbor`
  does. It kept the cells' order, so `top_neighbors` gave the wrong cells. A graph whose cells
  have different numbers of neighbours, such as an SNN graph, now raises `ValueError`, as
  Seurat stops. The short rows were filled up with the first cell at distance 0.
- **`as_anndata` keeps a metadata column of yours called `ident` (#442).** The identities overwrote it.
  It now goes to `obs["ident_meta_data"]`, with a warning.
- **`from_anndata` says that it does not read `adata.raw` (#442).** A file with scaled values in `X` and
  the counts in `raw` gave a `counts` layer of scaled values, without a message. It now warns;
  `from_anndata(adata.raw.to_adata())` makes the object from `raw`.
- **BREAKING: cells with no label are drawn in every grouped plot (#446).** On pandas 3 `dim_plot`,
  `vln_plot`, `ridge_plot`, `dot_plot`, `feature_scatter`, `image_dim_plot` and
  `spatial_dim_plot` left them out without a word, and the legend or the axis still had a
  "nan". They are now a group "nan", grey and last, as in Seurat, and take none of the other
  groups' colours. `do_heatmap` drew them already, but in a palette colour and sorted among
  the names. `dim_plot` puts no label on them. In a `split_by` column they are left out,
  now with Seurat's warning and their number; `feature_plot`'s colour scale then spans only the
  cells drawn, and `plot_perturb_score` no longer stops with a `TypeError`.
- **BREAKING: a `palette` with too few colours raises `ValueError` (#446).** `feature_scatter` and
  `ridge_plot` left the last groups out of the plot, `dim_plot` raised a `KeyError` and
  `vln_plot` an `IndexError`. The message says how many are needed, as Seurat's does. With
  more colours than groups `ridge_plot` used the last ones; every plot now gives the first
  colour to the first group. `do_heatmap` still fills up a short palette, as `DoHeatmap` does.
- **BREAKING: `spatial_dim_plot` and `spatial_feature_plot` refuse a `resolution` the image
  does not hold (#446).** An image has one photo. With the other `resolution` the spots were scaled
  for a photo that was not there and drawn in the wrong place on this one. It now raises
  `ValueError`; `load_visium(image_resolution=)` picks the photo.
- **A metadata column that has a gene's name is read with a warning, and plots take an assay's
  key (#446).** `fetch_data` and the plots of a feature read the column, as Seurat does, but without a
  word. They now give Seurat's warning, once a call. `rna_MKI67` names the gene, in the plots as
  well, where it raised `KeyError`.
- **A Visium photo that the spots cannot be placed on is not drawn (#446).** With no
  `scalefactors_json.json`, or one without the photo's scale, the spots were drawn at
  full-resolution coordinates, outside the photo. The plot is now the one an image without a
  photo gets.
- **`spatial_dim_plot` and `spatial_feature_plot` draw one spot per cell when a segmentation
  is the image's default boundary (#446).** They drew one at every corner of every cell.
- **`do_heatmap` lines the group bar up with the cells (#446).** The bar was about a fifth wider than
  the heatmap under it, so its colours and names stood over other groups' cells, and each name was
  half a cell to the right and on the bar's lower edge. `mixscape_heatmap` too. `palette` may
  be an array.
- **`vln_plot(split_by=)` lists every level in its legend (#446).** A level that no cell of the
  first group has was missing. A level no cell has at all no longer leaves a gap in `vln_plot`
  or an empty panel in `dim_plot` and `feature_plot`.
- **`dim_heatmap` names the genes it leaves out (#446).** Genes missing from `scale.data` were dropped
  without a word, and a PC with none left was an empty space. It now warns, and raises
  `ValueError` for a PC with none left. Seurat stops in both cases.
- **`elbow_plot` raises `ValueError` for a reduction with no standard deviations (#446)**, such as a
  UMAP. It drew an empty plot. Seurat stops too.
- **`dot_plot` scales a feature when one group's average is missing (#446).** One NaN, from a metadata
  column, made every group's dot grey. The other groups are now scaled among themselves, as R's
  `scale` does.
- **`ridge_plot` draws a group whose cells all have one value (#446).** A group that does not express
  the gene was left blank. It is now a narrow peak, as in Seurat.
- **A group whose name starts with `_` is in the legend of `dim_plot` and `feature_scatter` (#446).**
  matplotlib leaves such names out unless told.
- **`vln_plot` and `ridge_plot` leave out cells with a missing or infinite value (#446)**, with a
  warning that says how many, as in Seurat. They stopped with "array must not contain infs
  or NaNs". One cell without counts is enough: its `percent.mt` is missing.
- **A plot that stops leaves no figure open (#446).** Several opened the figure before they read the
  data, the cutoffs or the colours.
- **BREAKING: `only_pos=True` no longer weakens the donor-level DESeq2 test (#430).** With
  `test_use="deseq2"` and `sample_col=`, `find_markers` and `find_all_markers` dropped the
  falling genes before the test. DESeq2 then scaled the samples on the rising genes alone and
  took part of the rise for sequencing depth. They are now dropped after it, so the rows are
  those of `only_pos=False` without the falling genes. In a simulation with four donors per
  group, a cut at 0.05 on `p_val_adj_bh` finds 73 % of the rising genes, against 37 % before
  (`tests/test_deseq2_pseudobulk.py`). About 5 % of those calls are false, where almost none
  were, and more when most real changes are falling. `deseq2` without `sample_col`, and every
  other test, drop them first, as Seurat does.
- **BREAKING: `composition_test` calls a group that only one level has enriched there (#444).** With no
  such cell in the reference its `log2_ratio` was NaN, and `enriched_in` then named the reference,
  the level without any. The ratio is now `inf`, so the group is first in the table, not last. A
  cell with no `group_by` or `split_by` value is left out with a warning; on pandas 2 it was
  counted as a group "nan", and on pandas 3 it was left out without a word.
- **BREAKING: spatial functions count a cell once when a segmentation is the image's default
  boundary (#444).** `get_tissue_coordinates`, `nearest_neighbor_distance` and `local_neighborhood`
  took every corner of every polygon for a cell, so a cell's nearest neighbours were its own
  corners, and `find_spatially_variable_features` placed a cell at its first corner. They now use
  the centroids, or the polygons' own centroids when the image has no others.
- **BREAKING: `nearest_neighbor_distance` and `local_neighborhood` say what they leave out (#444).** A
  `reference` or `target` that no cell has raises `ValueError`; it gave an empty table. A
  warning names the images left out because they have too few cells or no `target` cell.
- **BREAKING: `Segmentation.simplify` simplifies the outline (#444).** It dropped each vertex closer than
  `tol` to the one before, however far that moved the outline: of a circle of radius 10 drawn
  with 100 vertices it kept all at `tol=0.5` and one point at `tol=0.7`. It is now the
  Douglas–Peucker algorithm, which leaves no vertex further than `tol` from the new outline,
  and a cell keeps at least a triangle.
- **BREAKING: `FOV.crop` and `FOV.overlay` select by position (#444).** `crop` kept the molecules of the
  cells it kept, wherever they were, and every molecule when the table has no `cell` column. It
  now keeps those in the box, as Seurat's `Crop` does. `overlay` with a segmentation took the
  box around the polygons and now takes the polygons, as Seurat does. With a FOV it still takes
  the box, as Seurat does.
- **BREAKING: a `fov_column` that the file lacks raises `KeyError` (#444).** `load_xenium`, `load_cosmx`
  and `load_merscope` put the whole run in one image and said nothing.
- **BREAKING: `create_fovs` refuses two labels that give one image name (#444).** For "s 1" and "s_1" the
  second image replaced the first. It now raises `ValueError`. It also warns about cells with no
  label, which are in no image; on pandas 3 they left an empty image named "nan".
- **`load_visium` warns about a photo that the spots cannot be placed on (#444)**, one with no
  `scalefactors_json.json` or whose own scale factor is missing.
- **A test that ignores `sample_col` says so (#430).** Only `deseq2` uses it. With another
  test, `find_markers` and `find_all_markers` returned per-cell p-values and no message. They
  now warn that every cell counts as a replicate.
- **A test that ignores `latent_vars` says so (#426).** `find_markers` uses it for `LR`,
  `negbinom`, `poisson` and `mast`. With another test it returned unadjusted p-values
  and no message, also for `deseq2` with `sample_col`. It now warns, as Seurat does.
- **A reference cell without a label is of no class (#405).** `transfer_data` and
  `map_query` made a cell type called `nan` of such cells, with its own score column,
  and predicted query cells to be it. Their anchors now add no score to any class, as
  in Seurat, so a query cell's scores sum to less than 1 where some of its anchors
  have no label. `project_data` leaves such sketch cells out of its vote too; Seurat
  stops there. A reference with no labels at all raises `ValueError`.
- **CCA, RPCA and sketching work when only some cells have the assay (#404).** After a
  `merge` with an object that lacks it, `integrate_layers` stopped for `cca` and
  `rpca`, and `leverage_score` and `sketch_data` stopped too. The assay's cells are now
  integrated and sketched, as in Seurat: the new reduction holds them alone, and the
  others have no leverage score.
  - `sketch_data(assay=)` renames the assay it sketched. It renamed the active one.
  - A cell without a `group_by` value stops all three methods with a message that says
    so, in place of a `TypeError` or "No cells found".
- **`meta_data` indexed by integer cell labels is attached (#402).**
  `create_truecell_object` turns a counts frame's integer column names into text, but
  matched `meta_data`'s integer index as it was, found no cell and left every column
  out with a warning. The index is now read as text too.
- **`run_mixscape` works on a subset (#400).** After a subset that drops some of a
  guide's cells it stopped with a bare `KeyError` when a DE gene was missing from the
  signature, because the neighbours it is computed from named cells no longer there.
  The cells left keep their neighbours, and get the values they have in the whole
  object, as in Seurat. If a control cell they need is gone, or the cells were
  renamed, the error says to run `calc_perturb_sig` again.
- **A subset's records are its own (#399).** `subset` copied `misc` and `tools` one
  level deep, so `calc_perturb_sig` or `hto_demux` on a subset changed what the object
  it came from had stored, and a later `run_mixscape` there used the subset's
  neighbours without a word. They are now copied whole, the assays' `misc` included,
  as `rename_cells` and `diet_truecell` copy them.
- **`fetch_data` reads v3 assays with an empty slot (#397).** After
  `diet_truecell(layers="counts")` it stopped with "Layer 'data' is empty in this
  assay"; the counts now stand for the empty `data`, as in truecell's other readers
  and in Seurat, where a v3 `data` starts as the counts. And a gene only another v3
  assay has, one without the layer asked for, is reported as not found, as Seurat
  reports it. It stopped the whole call.
- **BREAKING: `subset` drops an assay that has none of the cells kept (#396).** It
  stayed, with no cells, and the steps after stopped or warned from inside NumPy.
  It now goes, with Seurat's warning, "ADT assay doesn't leave any cells, so it is
  removed". When it is the active assay `subset` stops and asks for another, as
  Seurat does. `split_object` follows.
- **A split layer with one part left is read as the layer (#398).** Splitting by sample
  and subsetting to one leaves `counts.a` and `data.a`. `find_markers`,
  `find_conserved_markers`, `sctransform`, `do_heatmap`, `leverage_score` and
  `layer_data("data")` stopped and asked for `join_layers()`, `find_all_markers`
  returned an empty table, and `generics.get_assay_data` stopped once there was a
  `scale.data` layer. All now read the one part, as in Seurat, if it has every cell of
  the assay. With two parts or more they stop as before.
  - `prep_sct_find_markers` reads split raw counts together, as Seurat joins them.
  - `do_heatmap`'s advice on split layers names the assay.
- **BREAKING: a layer set whole again after a split is the one `join_layers`, `merge`,
  `as_anndata` and `calc_n` read (#394).** The parts it was split into stand beside it,
  and those four read the parts: corrected counts stored with `set_layer_data` were
  replaced by the old ones. `fetch_data` and `normalize_data` already read the new layer,
  and Seurat's `JoinLayers` keeps it.
- **`as_anndata` never writes an X of zeros (#394).** It now joins the parts an assay was
  built with (`counts.a`, `counts.b`), as `join_layers` does, and stops when no layer
  covers every feature and cell. Both gave an empty X, with a warning about other things.
- **`aggregate_expression(return_object=True, normalization_method=None)` returns a `data`
  layer (#401).** It holds the raw sums, as documented. The object had none, so
  `find_markers` on it stopped.
- **BREAKING: `aggregate_expression` and `average_expression` keep two groups apart when
  their names come out the same (#395).** A level's `_` is written `-`, so `a_b` and `a-b`
  are both named `a-b`. All their cells went into the last column of that name and the
  first was 0, or NaN for the average. Each group now has its own column, as in Seurat.
  With `return_object=True` such names stop with a message, as Seurat stops.
- **BREAKING: p-values below 2.2e-308 are given, as in Seurat, instead of 0 (#403).**
  SciPy's normal, chi-squared and t tails stop at the smallest normal double; R's go on
  to about 5e-324. The `wilcox`, `t`, `LR`, `bimod` and `mast` tests, JackStraw's test
  and Moran's I now follow R there. PBMC 3k's FCN1 in cluster 1 has p = 7.766e-319 in
  both tools; it was 0. A p-value above 1e-300 is unchanged to the last digit.
- **BREAKING: `fetch_data` leaves out a variable it cannot find, with a warning**, as
  SeuratObject 5.4.0's `FetchData` does (#255). An unknown name among known ones
  raised `KeyError`, and so did a gene the layer lacks (one of the unscaled genes
  with `layer="scale.data"`; for a v5 assay, `ValueError`). It raises `KeyError` when
  nothing asked for is found, and, like Seurat, when genes were asked for and the
  layer holds none of them.
- **`fetch_data` finds the other names Seurat's does** (#255): `"ident"` for the active
  identities, a gene with an assay's key in front (`"adt_CD3"`), and a gene that only one
  other assay has, which comes under its keyed name with a warning. All three raised
  `KeyError`.
- **`features` and `generics.layers` answer for the layers an assay has** (#255).
  - **BREAKING:** `features(layer)` raises `KeyError` for a layer the assay lacks, as
    `layer_data` does; it returned every gene. An empty `counts` or `data` slot of a v3
    assay still gives every gene, where Seurat's `Features` gives none. The scaled
    layer of an `Assay5` is `"scale.data"`, not `"scale_data"`.
  - `generics.layers` lists a v3 assay's layers (`counts`, `data`, `scale.data`, those
    that are not empty), as `Layers` does. It gave `[]` for a v3 object and raised
    `NotImplementedError` for a v3 `Assay`.
- **BREAKING: both assay classes look cells and features up in linear time, and
  raise the same error for a missing one** (#255, #213).
  - `Assay5.layer_data` scanned the names once per cell asked for, and so did the v3
    `Assay.subset`. At 40,000 cells, reading one gene in every cell took 4.2 s and
    now takes 6 ms.
  - `Assay5.layer_data` raises `KeyError` with the names it could not find, as the v3
    class does. It raised `ValueError: 'g0' is not in list`, so code that catches
    `ValueError` for this must catch `KeyError`. Seurat's v5 `LayerData` leaves such
    names out; truecell's result carries no names, so a row fewer would go unnoticed.
  - The v3 `Assay.subset` leaves out a name the assay lacks, as SeuratObject 5.4.0
    and `Assay5.subset` do; it raised `ValueError`. Both classes now raise `KeyError`
    when every name asked for is missing, where `Assay5.subset` gave an empty assay.
    `Truecell.subset(features=...)` follows; an unknown name in `cells` still raises.
- **BREAKING: a group of one or two cells is not tested for markers, as in Seurat
  (#178).** `find_markers`, `find_all_markers` and `find_conserved_markers` have
  Seurat's `min.cells.group` as `min_cells_group`, 3 by default. A two-cell cluster of
  PBMC 3k used to come back with 537 markers.
  - `find_markers` raises `ValueError`: "Cell group 1 has fewer than 3 cells".
  - `find_all_markers` leaves such a cluster out, and `find_conserved_markers` such a
    level, with a warning that says so. Seurat's `FindConservedMarkers` stops when it is
    the second group that is too small.
  - `run_mixscape` and `mixscape_lda` find no DE genes for a guide with fewer than three
    cells, as Seurat's do, so its cells are called non-perturbed.
- **BREAKING: `max_cells_per_ident` changes the test only, as in Seurat (#177).**
  `find_markers` and `find_all_markers` drew the cells before anything else, so
  `avg_log2FC`, `pct.1`, `pct.2` and the genes that pass `min_pct` and
  `logfc_threshold` came from the sample: on PBMC 3k with 50 cells per group, `pct.1`
  moved by up to 0.21. They now come from every cell, and are the same with and without
  the option. The cells drawn for the test are Seurat's since #407, under Changed.
- **BREAKING: `transfer_data` and `map_query` check that a `refdata` matrix is about the
  reference's cells (#224).** One with too many or too few columns was used all the same,
  and the result looked normal.
  - A matrix without one column per reference cell raises `ValueError`, as labels of
    the wrong length do. Seurat 6.0.1 skips it with a warning.
  - A `DataFrame` whose columns are the reference's cells in another order is put in
    order by name, as Seurat does; one with other column names raises. Its row names
    name the result unless `refdata_features` is given; they were `feature_0`, ...
  - A sparse matrix works. The imputation example in `tutorials/README.md` passes one, and
    it stopped with "setting an array element with a sequence".
- **BREAKING: `integrate_layers(method="harmony")` raises `ValueError` when every cell is
  in one batch**, as `"cca"` and `"rpca"` do and Seurat 6.0.1's `IntegrateLayers` does for
  every method (#175). It ran, and stored a "corrected" reduction that corrected
  nothing. With several `group_by` columns one of them must vary. `run_harmony` called
  directly is unchanged.
- **BREAKING: `find_markers(latent_vars=)` fits text and categorical covariates as factors,
  as Seurat does (#382).** Categories that are numbers, and text of digits only, were fitted
  as one number without a warning, so batches 1, 2 and 3 got a straight line instead of an
  effect each. Other text raised "could not convert string to float". This is for `LR`,
  `negbinom`, `poisson` and `mast`. Each level in use but the first now has its own 0/1 column,
  as in `scale_data(vars_to_regress=)`, which shares the code. Results with numbers,
  logicals and dates change only where noted below. The p-values are those of Seurat 6.0.1, `mast`'s to about 1e-4
  (`tests/data/make_latent_vars_r_reference.R`). Also:
  - `mast` alone depends on the coding. It takes the first category, or the first text value
    in the C locale, as the level the others are compared with, counts categories no tested
    cell has, and uses R's polynomial contrasts for an ordered categorical.
    Another first level moves most p-values by 1 % or less, a few by several times
    (`docs/fidelity.md`).
  - `LR` was wrong, without a warning, when one covariate gives another (`tech` and `dataset`,
    or a batch under two names) or hardly varies for its size: date-times minutes apart gave
    p-values up to 18 % off on made-up data. They are now Seurat's.
  - `mast` leaves such date-times out, with a warning, as MAST does.
  - A cell with a missing value is left out of the `LR` fits, with a warning, as in Seurat.
    For `negbinom` and `poisson` it is an error, as it was for `mast`; Seurat's stop with one
    covariate, and with two or more leave the cell out. `LR`, `negbinom`
    and `poisson` gave every gene p = 1.
  - A text or categorical covariate with one value in the cells tested, and an infinite value,
    are errors, as in Seurat.
  - Covariates that tell the two groups apart, as when each batch is in one group only, are an
    error. Seurat's p-values mean nothing there. One that splits the cells exactly as the
    groups do is left out with a warning, except for `LR`, where it is an error.
  - Genes and components (`"PC_1"`) can be covariates, and one name can be given as a string.
  - `scale_data` and `sctransform` read a column of `datetime.date` objects as numbers, as R
    does. They took each day for a level.

- **BREAKING: genes with one value in every cell of an image no longer rank first as
  spatially variable (#381).** `find_spatially_variable_features` gave some of them
  the best possible score, because rounding left them a tiny variance. A gene
  undetected in one of two slices that were scaled together is such a gene. They get
  `NaN` and rank last, for `markvariogram` and for `moransi` with either `weights`.
  Seurat's `markvariogram` drops the genes whose variance comes out as exactly 0 and
  stops with an error on the others, and its `moransi` can rank them first.

- **BREAKING: `test_use="mast"` runs MAST with its default priors, as Seurat does (#374).**
  Both parts of the hurdle model were fitted by plain maximum likelihood, so on PBMC 3k,
  cluster 0 against 1, 11,886 of 13,714 p-values were more than 1 % off, 33 genes were
  significant (adjusted p < 0.05) in truecell only, and very rare genes could get tiny
  p-values: 3e-7 for a gene in three cells where Seurat gives 0.55. Now:
  - Each gene's variance is shrunk towards one estimated from all genes tested. The
    filters and `features` therefore move every p-value a little, in Seurat too.
  - The logistic coefficients have a weak prior around 0.
  - The detected values are tested only with two or more residual degrees of freedom, so
    not for a gene in three cells.
  - Every p-value there is within 5.2e-5 of Seurat's, relative, on 5.5.1 and 6.0.1, and
    the same genes are significant. With two covariates, on another comparison, they are
    within 7.8e-5. A random split of one cluster gives no p below 1e-4; 0.2 % of the
    genes had one before.
  - It takes 0.3 s for 13,714 genes instead of 24 s, in about the memory the old code needed,
    and no longer needs statsmodels.
  - A missing value in a covariate is an error for this test. It used to give every gene
    p = 1.
  - `docs/fidelity.md` lists what can still differ, with sizes. On an SCT assay, where many
    genes hold one repeated value, p-values are not comparable gene by gene with Seurat's.
    The code is written from the published
    methods and MAST's output, not from its source, which is GPL.

- **BREAKING: `test_use="bimod"` no longer depends on the value when a group's detected
  values are all equal (#375).** Such values have a standard deviation of 0 and truecell
  uses 1 instead, but it compared NumPy's result with exactly 0. For three or more equal
  values that is sometimes about 1e-16, so the likelihood became enormous: with the gene
  in 20 and 2 of 50 cells, p was 9.2e-5 when every value was 1.5 and 1.0 when it was 1.7.
  In other cases p came out near 0. The values themselves are now compared. P-values
  change only for genes whose detected values, three or more, are all equal in one group
  or over both.

- **Every tutorial's `--report` can fail (part of #219).** Three of the scripts that compare
  truecell with Seurat stopped when a number left its range. The others printed whatever
  they measured and exited 0, also when R's output was not there.
  - All 18 now declare a range for each number they publish (`BANDS`, 224 numbers), with
    the reason for it, and exit with an error when one is outside its range or missing. A
    number printed without a range is listed with the reason (`NOT_BANDED`).
  - How many cells, genes, proteins or anchors were compared has a range too. The tables are
    joined by name and values that are not finite are left out, so a tool that lost 1,000
    genes, or gave no p-value for them, had the same correlations as before.
  - A range on a number that moves with a seed comes from a sweep: 20 to 50 runs, against
    Seurat 5.5.1 and 6.0.1. truecell's results did not change.
  - A difference is judged beside each rank correlation of the DE tests and of the PBMC 3k
    markers, which stay at 1 when every p-value is ten times too large.
  - SCTransform's fitted model is judged by its differences from R's since #263 and #363:
    theta within 1e-9, the 3,000 variable features in R's order, and the corrected counts
    equal. On a computer whose FFT rounds otherwise than R's the report can stop there; the
    range's reason says so.
  - The eight tutorials that run and compare in one go take `--report` too, which makes the
    comparison with R required. Without it they still run before R has, but a number outside
    its range is an error either way.
  - The integration tutorial clusters at seeds 0-4 of `find_clusters` and compares the one
    that agrees best with Seurat. RPCA's embedding has two near-equal clusterings, and the
    seed picks: over seeds 0-29 the ARI with Seurat is 0.93-0.96 in 23 runs and 0.79 in
    seven. The best of five is 0.942-0.964, and the page gives it beside seed 0's.
  - The spatially variable genes tutorial compares Moran's I of all 248 genes, not only the
    top ten: 1.6e-14 apart at most.
  - The out-of-core tutorial judges the out-of-core run. truecell's in-memory numbers stood
    in for it.
  - The Xenium comparison judges log10 of the p-values, which were held to an absolute 1e-4,
    and fails when one tool's niche table lacks a cell type.
- **BREAKING: `rename_idents` orders the identities as Seurat 6.0.1's `RenameIdents`
  does (#364).** The new names come first, in the order given, then the identities not
  renamed, in the order they had. truecell sorted them as text, so clusters 0, 1, 2 and
  10 renamed to T, B, NK and Mono were drawn and tabulated B, Mono, NK, T. No number
  changes; the order and colours of groups in plots and tables do.
  - Colours and legends, the rows and panels of `dot_plot`, `vln_plot`, `ridge_plot` and
    `do_heatmap`, `cells_by_identities`, and the columns of `average_expression` and
    `aggregate_expression` follow the new order, and so does an object read back from
    AnnData.
  - `find_all_markers` lists the clusters in the identities' order. It sorted them.
  - A new name given twice, or that another identity has, joins the two at its first
    place. `"NA"` names the cells without an identity, and renames them when another
    identity is renamed too.
  - `stash_ident` saves a categorical column that keeps the order. It saved plain text.
    pandas raises a `TypeError` when such a column is compared with identities that have
    other levels, when text is added to it (`meta["old"] + "_x"`), and when a cell is
    given a value that is not a level. Turn it into text first:
    `meta["old"] = meta["old"].astype(str)`.
  - `image_dim_plot` and `spatial_dim_plot` order their groups as the other group plots
    do: a categorical's own order, and numbers as numbers. They put `"10"` before `"2"`.
  - `run_mixscape`, `mixscape_lda` and `mixscape_heatmap` give the identities back in
    the order they had.
  - The PBMC 3k figures, the Xenium cluster map and the guided tour are drawn again.
  - Two departures stay. When a new name is also a metadata column's name, Seurat gives
    the cells that column's values, and truecell gives them the name. When what is left
    is in text order with its numbers out of order, as `"10"`, `"2"` alone, Seurat keeps
    that order and truecell takes 2, 10: `pd.Categorical` leaves the same order unasked.
- **BREAKING: a number names an identity, as in Seurat 6.0.1 (#359).**
  `find_markers(obj, ident_1=1)` stopped with "'int' object is not iterable". Python
  and NumPy numbers, alone or in lists, now stand for the name R gives them: `1` and
  `1.0` are `"1"`, and `True` is `"TRUE"`. No Seurat function that takes identities
  reads a number as a position.
  - This holds for `find_markers`, `find_conserved_markers`, `subset`, `which_cells`,
    `cells_by_identities`, `rename_idents`, `set_ident` and `mixscape_heatmap`.
    `rename_idents({1: "B"})` renamed nothing, and `set_ident(cells, 1)` made a second
    identity beside `"1"`. A single name in `cells_by_identities` was read letter by
    letter.
  - `obj.idents` holds text, as Seurat's factor does. Assigning a column of numbers or
    booleans kept them as they were. `obj.idents == 1` is now `False` for every cell,
    without an error, and so is a comparison with a metadata column that `stash_ident`
    or `obj.meta_data[...] = obj.idents` saved: compare with `"1"`.
  - Booleans are `"TRUE"` and `"FALSE"`, as in R, where they were `"True"` and
    `"False"`: in identities, `regroup_idents`, `transfer_data`, `project_data`, the
    groups and panels of plots, the layers `split_layers` makes, the columns of
    `find_conserved_markers`, and the spatial neighbour functions. `split_object` and
    `average_expression` said `"TRUE"` already. In the same places `1.0` is `"1"`.
  - `set_ident`, and `obj.idents = {cell: identity}`, put the new identity first among
    the levels and leave the others in their order, as `Idents<-` does. They sorted the
    levels as text, so `"10"` came before `"2"`, and plots and `average_expression`
    followed.
  - `regroup_idents` by numbers stored as objects, as a column with a `None` is, breaks
    ties in number order and names them `"10"`, not `"10.0"`.
  - `calc_perturb_sig`, `run_mixscape` and `mixscape_lda` take labels that are numbers,
    with `nt_class` a number or its text.
  - `find_markers` stops on an identity no cell has, and names it. In a list it was left
    out without a word. `find_conserved_markers` does too, and skips a level that lacks
    any of the identities, where it tested the level with the rest.
  - `rename_idents` warns about an identity the object does not have, and raises
    `KeyError` when it has none of them.
  - `find_all_markers` has no cluster `"nan"` for cells without an identity, and
    `rename_idents` and `reorder_ident` leave them without one.
- **BREAKING: SCTransform v2's corrected counts are Seurat's** (#363). The SCT assay's
  `counts`, and the `data` computed from them, were too high for genes with a small
  mean: 9,050 of PBMC 3k's 12,572 genes, 57,843 entries (41,929 of them 0 in R), up to
  76 where R has 30. The residual that is turned back into a count now has v2's minimum
  variance, as the residuals in `scale.data` have. With it every entry equals Seurat
  6.0.1's on PBMC 3k, PBMC 8k and ifnb. Markers, violins and feature plots on the SCT
  assay change (for PBMC 3k's 34 dendritic cells some log2 fold changes were off by up to
  4.2, and are now Seurat's); variable features, PCA, clusters and UMAP do not.
  `prep_sct_find_markers` still corrects without the minimum, as Seurat's
  `PrepSCTFindMarkers` does, and `vst_flavor="v1"` has none, so neither changes.
- **BREAKING: SCTransform v2's model agrees with sctransform's** (#263). On structured
  counts some genes' regularized theta was up to 2.7 times R's (83 of the issue's 300
  genes more than 30 % off; PC 1's standard deviation 11 % high). What changed:
  - the step-1 fit is the negative binomial model `find_markers` uses since #235, with
    each cell's depth as an offset, run on many genes at once; it has the starting
    values, limits and stopping rule that reproduce `glm.nb`, and no cap on theta.
    Theta is infinite where the moment estimate is under 1e-3 of the fitted one, and
    at least 1e-7 elsewhere;
  - genes with an infinite step-1 theta count when outliers are judged and are then left
    out of the smoothing; the smoothed theta is no longer clipped to [1e-2, 1e6];
  - the Sheather-Jones bandwidth is the point where R's root search stops, not the exact
    root (up to 0.3 % away), and samples above 500 genes are binned first, as in R;
  - a cell's depth counts every gene, including those `min_cells` drops;
  - a gene whose variance equals its mean is or isn't modelled as Poisson by the last bit
    of the two, which are now rounded as R rounds them on an ARM Mac: 2,000 planted genes
    of this kind all fall on R's side. R on an x86 processor may decide some differently;
  - the step-1 cells and genes are drawn as R's `sample()` draws them; `seed` is Seurat's
    `seed.use` and defaults to 1448145 (it was NumPy's, 42).

  Against Seurat 6.0.1, on the issue's counts theta now agrees to 3e-9 and the PCA to
  1e-10. On PBMC 3k, against 5.5.1 too, theta agrees to 5e-11 (it was up to 1.87 times
  R's) and the 3,000 variable features are R's, in R's order (2,913 before). Other
  data can draw different step-1 genes from R's, because R's FFT rounds the genes' weights
  differently from NumPy's: on the first 2,500 cells of PBMC 8k 95 of the 2,000 genes
  differ, theta is up to 5.9 % off, and 2,999 of the 3,000 variable features are shared,
  in another order; most planted sets differ too, by up to 123 genes. The computer
  matters as well (90 genes on PBMC 3k, and theta by up to 1.2 %). SCTransform on PBMC 8k
  takes 19 to 22 s, down from 68 to 75 s.

  Where a small panel leaves a wide gap between the expression levels that the model can
  be estimated on, Seurat has no model for the genes in the gap and returns no counts or
  variable features. truecell interpolates their model and warns.

  `vst_flavor="v1"` changes too: its draw, its cell depths and its bandwidth are the new
  ones. On PBMC 3k its theta moves by up to 62 %. It shares about 2,990 variable features
  with R (2,961 before), but its median theta error is 12 % (9 % before). #436, above, has
  since given v1 Seurat's model.
- **Every R reference says which Seurat it came from, and `--report` checks it (#218).** 17
  of the 18 `tutorials/*_verify.R` scripts recorded no version, and no `--report` stopped
  for one. Each now ends by writing `r_versions.json`: the versions of R, Seurat,
  SeuratObject, sctransform and the packages the tutorial depends on, and the md5 of every
  file the run wrote. The tutorials' comparisons print the Seurat they compare with,
  and stop when the record is missing or unreadable, lacks a version, names a Seurat other
  than 5.5.1 or 6.0.1, or does not match the file. So do the figure scripts that draw R's
  numbers. An R output made before this has no record, so run its `*_verify.R` once more.
  - The references under `tests/data` each carry a `versions` block. A new test finds every
    JSON there and fails on one without the block, or with versions that are not those in
    `renv.lock`.
  - The references still from 5.5.1 (DESeq2, the modularity optimiser, the spatial loaders,
    `SelectIntegrationFeatures`, `PrepSCTFindMarkers`, `FindNeighbors`) were made again on
    6.0.1. DESeq2's `avg_log2FC` moved, by at most 9e-14 of its value, and `FindNeighbors`'
    distances, by at most 1e-14 of theirs; the rest are the same. `FindNeighbors`' and `PrepSCTFindMarkers`' have generator scripts now; they had none.
  - `renv.lock` lists the 175 R packages behind the references, written from the installed
    library by `tools/make_renv_lock.R`. `renv::restore()` has not been tried on it.
- **BREAKING: `layer_data()` and `get_assay_data()` read `data` when no layer is named
  (#259).** On a v5 assay they read the default layer, which is `counts` on every object
  truecell makes, so `layer_data(assay)` gave counts after `normalize_data`. Seurat's
  `LayerData` and `GetAssayData` read `data`, whichever layer is the default. An assay
  without `data` gives its counts with a warning. Of a split layer `layer_data` gives
  the first part with a warning and `get_assay_data` raises `ValueError`, as in Seurat.
- **BREAKING: `set_loadings()` sets the projected loadings unless told otherwise (#259)**,
  as Seurat's `Loadings<-`, whose `projected` is `TRUE`. It set the ones `loadings()`
  reads: pass `projected=False` for those. It also takes the feature names from a data
  frame's index, stops when the columns are not the reduction's dimensions, as Seurat
  does, and no longer keeps feature names that do not fit the new rows.
- **The generics of the API page run as printed (#259).** `docs/api/generics.md` shows
  `g.layer_data(pbmc, "counts")`, which raised `NotImplementedError`.
  - `layer_data` and `get_assay_data` take the object. They read its default assay, or
    the one named by `assay`.
  - `loadings(projected=None)` returns the projected loadings when the reduction has
    them, as Seurat's `Loadings(projected = NULL)`. It read `None` as `False`.
  - `features` of a reduction has that as its default, as in Seurat. This changes the
    result only for a reduction given projected loadings.
  - A reduction without loadings returns a 0×0 matrix, not one of 0 rows and a column
    per dimension. `dim_heatmap` on it raises `ValueError`; it drew an empty figure.
  - `DimReduc.subset(dims=)` takes those dimensions of the projected loadings too.
  - The page no longer says every generic is also a method of the object, and a test
    runs every example on the API pages.
- **BREAKING: an object keeps its PCA, variable features, layers and names through
  AnnData** (#195), in memory and through an `.h5ad`. Scanpy's names are used where it
  has one, so a file laid out by Scanpy loads the same way. Files from truecell 2.2
  still load.
  - Loadings are written whichever genes the PCA used, with zeros for the rest, to
    `varm["PCs"]`, not `varm["PCAs"]`. They were written only for a PCA on every gene.
    SDs go to `uns["pca"]["variance"]`, squared. Both come back, for the genes used.
    `uns["pca"]["variance_ratio"]`, which Scanpy's elbow plot reads, is written too.
  - An SCT assay keeps its models, so after a reload `prep_sct_find_markers` re-corrects
    a merge, `merge` keeps both models and `find_transfer_anchors` refuses the assay, as
    before saving. They were lost without a word. A model that comes back damaged is
    dropped with a warning that says why, and `prep_sct_find_markers` stops on what is
    left. Whatever else in an assay's `misc` is
    arrays, tables, numbers or text is kept, and the rest named in a warning.
  - Variable features keep their order (`var["highly_variable_rank"]`), and a v3
    assay's are written at all.
  - `X` comes back as the layer it was. It was always `counts`, which lost the `data` of
    a v3 assay, and the normalised `X` of a Scanpy file with `layers["counts"]`. An `X`
    changed since is the layer it now equals, or one called `X`, with a warning.
  - Reduction keys, assay names, the graphs' assay, string columns and the command log
    come back. A reduction in a file with no key gets the one truecell's function would
    give it, `PC_` or `umap_`, not `PCA_` or `UMAP_`.
  - `from_anndata(assay=None)`, the new default, names the assay as it was, or `RNA`.
  - A reduction over some of the cells comes back over those, not with rows of NaN.
  - `as_anndata` joins split layers, with a warning, and reads a `LazyMatrix` layer into
    memory, once; both raised. An assay only some cells have raises an error that says
    how to convert it. Loadings on another assay's features are left out with a warning.
  - New page, Saving and loading an object: pickle for the whole object, `.h5ad` for
    other tools, and what each keeps. The AnnData page lists what stays behind.
- **BREAKING: `add_meta_data` keeps the values of cells it is not given, and the assay
  constructors no longer drop `data`** (#195), checked against Seurat 6.0.1
  (`tests/data/make_partial_metadata_and_two_layers_reference.R`).
  - A Series, dict or DataFrame that names some of the cells leaves the others as they
    were in a column the object already has; it blanked them. Seurat does the same,
    except that a factor blanks them. truecell keeps them then too, and so does
    `create_truecell_object(meta_data=)`, which now also keeps the levels.
  - The values keep their type: 7 given to one cell of an integer column is 7, not 7.0,
    and `"7"` in a text column.
  - `create_assay5_object(counts=, data=)` holds both layers, each filtered by its own
    values; it dropped `data` without a word. The cells have to be the same.
  - `create_assay_object(counts=, data=)` raises, as `CreateAssayObject` does; it
    dropped `data` too.
- **What reads a reduction or a graph takes each cell's own row, by name
  (#291).** Seurat puts a reduction in the object's order when it is assigned,
  so every cell keeps its own coordinates whatever order the reduction was built
  in, as `integrate_embeddings` returns its cells (reference first) or a
  `DimReduc` brought in from elsewhere holds them. `find_neighbors`, `run_umap`,
  `run_tsne`, `run_harmony`, `find_multi_modal_neighbors`, `dim_plot` and
  `feature_plot` stopped on such a reduction since #295 (before it they gave
  each cell another cell's neighbours, coordinates or colour); they now read its
  rows by cell name and give what the reduction in the object's order gives.
  `find_clusters` reads its graph by name too: a graph in another order gave
  each cell another cell's cluster. `run_umap(graph=)` names the coordinates
  with the graph's cells. On a reduction over some of the cells, as `run_pca`
  makes on an assay only some cells have, `find_neighbors`, `run_umap` and
  `run_harmony` now run on those cells alone, as Seurat 6.0.1's `FindNeighbors`
  and `RunUMAP` and Harmony's `RunHarmony` do, where they stopped; `find_clusters`
  on that graph leaves the other cells without a cluster, as Seurat leaves them
  NA. `run_tsne`, WNN and the plots still stop there, as `RunTSNE` does.
  `integrate_data`'s weight PCA of each merged pair is read by its own cells,
  not the merge's order, which it matched only while the layer's order did.
  `as_anndata` places each graph in `obsp` by cell name, with empty rows for
  cells it lacks, as it places reductions in `obsm`: a graph over some of the
  cells raised, and one in another order was written misaligned. Reductions and
  graphs over every cell, in the object's order, give the same results as before.

- **BREAKING: `scale_data` stores the rows of `scale.data` in the assay's gene order**
  (#244), whatever order `features` are in, and a repeated gene once, as Seurat does on
  v3 and v5 assays. They were in the order of `features`, by default the variable
  features by rank. The values are the same. Code that paired the rows of the matrix
  with `variable_features` should read `assay.features("scale.data")`, or
  `layer_data("scale.data", features=...)`. A PCA's loadings keep the order of the
  variable features, also as in Seurat, and its numbers do not change. A v3 assay's
  `subset(features=)` keeps `scale_data` in the order of the new assay. `merge` and
  `join_layers` put every layer's rows in the assay's order as well.
- **A v3 assay made from `data` alone has no `counts`** (#265), as Seurat's
  `CreateAssayObject(data = )`; it had zeros the size of `data`, which every function
  took for counts.
  - `find_variable_features` now uses `data` there, with Seurat's warning. The vst fit
    on zeros stopped with "span is too small".
  - Asking for the missing counts is an error that names the layer, in `find_markers`,
    `add_module_score`, `leverage_score` and `hto_demux` too. `normalize_data` replaced
    `data` with zeros; Seurat empties it without a word.
  - `merge` still gives such an assay zeros in `counts` next to one that has counts, as
    Seurat does. One without `data` gets zeros too; the merge dropped the others' `data`.
  - `diet_truecell(layers=...)` raises when a v3 assay has none of the layers asked for.
- **`variable_feature_plot` and `hvf_info` work on a v3 assay** (#265). The first raised
  `AttributeError`, the second `TypeError`: `find_variable_features` now stores its
  statistics in a v3 assay's `meta_features`, as Seurat does, under the v5 names.
- **BREAKING: merging SCTransform assays keeps the genes only some objects scaled
  (#248).** `merge` dropped them from `scale.data`. As Seurat 6.0.1's, it now gives an
  object the residuals of a gene it did not scale, from its own model, clip and raw
  counts, and keeps every gene that all the models fitted. `scale.data` follows
  the merged assay's gene order, as there.
  - After `sctransform(vars_to_regress=...)` the added residuals are not regressed,
    while the stored ones are. Seurat's merge does the same.
  - A model records its clip and variance floor for this. An object fitted before this
    version, or without its raw counts, has only the genes it scaled; a warning says so.
    Running `sctransform` again records what is needed.
  - The raw counts are read from the assay the model names. Seurat looks only in one
    called `RNA`, so there a merge of objects fitted on `Spatial` loses these genes.
  - A merge of a merge works with `RNA` joined, where Seurat stops.
- **BREAKING: split layers (`counts.x`, `counts.y`) are read as Seurat 6.0.1 reads
  them (#191).** After `split_layers`, `normalize_data` and
  `fetch_data(layer="counts")` raised a `KeyError`, or asked for a join.
  - `normalize_data` normalises each part (`counts.x` into `data.x`), so `CLR` with
    `margin=1` takes a feature's mean within its part. `data` made before the split is
    replaced; Seurat keeps it, and goes on reading the old values.
  - `find_variable_features` picks the features of each part and combines the lists as
    `VariableFeatures` does: genes variable in the most parts first, then by median
    rank. The statistics stored are the first part's, as `HVFInfo()` gives them.
  - `add_module_score` and `cell_cycle_scoring` score each part with its own bins and
    controls.
  - `scale_data`, `percentage_feature_set`, `fetch_data`, `vln_plot`, `feature_plot`,
    `ridge_plot`, `dot_plot`, `feature_scatter` and the spatial feature plots read all
    the parts together, and so give what the joined layer gives. `fetch_data` returned
    counts, with a warning, when only `data` was split.
  - `diet_truecell(layers="counts")` keeps every part, `as_anndata` joins them, and
    `nCount`/`nFeature` count over all of them.
  - `split_layers(f)` splits `counts` and `data`, as `split()` does; it split only the
    default layer, which `layer=` still does. `f` follows the assay's cells.
  - A subset with no cell or gene of a part drops that part. Subsetting to one sample
    kept the others' empty parts, which then stopped `find_variable_features`.
  - `join_layers` finds the parts of an assay that was built with them, and fills a
    gene that a part lacks with zeros. It left the first alone and refused the second,
    and `merge` lost those layers.
  - Splitting, joining and re-normalising keep a layer's place and the default layer.
    The default is stored as a position, so after a split of `counts` it was `data`, and
    normalising again moved `data` to the end.
  - `merge` still pools the samples into one `counts`, where Seurat leaves `counts.1`
    and `counts.2`. For Seurat's per-sample variable features, split the merged object
    again with `split_layers(obj.meta_data["sample"], layer="counts")`. Assays with split
    layers are joined before the merge, which dropped the parts.

  `do_heatmap`, `hto_demux` and `find_markers` stop and say to join, as Seurat does.
  `sctransform`, `leverage_score` and `run_pca` on a split `scale.data` stop too, where
  Seurat runs: the first two per layer, `RunPCA` on the first part alone.
- **BREAKING: `from_anndata`, a DataFrame as counts and the spatial loaders give Seurat's
  `orig.ident` and identities** (#268), checked against Seurat 6.0.1
  (`tests/data/make_orig_ident_sources_reference.R`).
  - `from_anndata` takes the identities from `obs["ident"]`, which `as_anndata` writes, in
    level order; every cell became its own identity. The column is no longer left in
    `meta_data`, where `group_by="ident"` read it in place of identities set later.
    Without it, the identities come from the cell names, and `obs` with no `orig.ident`
    gets one, as in `create_truecell_object` (new arguments `names_field` and
    `names_delim`).
  - `create_truecell_object`, `create_assay5_object` and `create_assay_object` name genes
    and cells after a DataFrame's index and columns when no names are passed; they were
    `feature_0` and `cell_0`. An axis pandas numbered itself still gets those.
  - `load_xenium`, `load_visium`, `load_cosmx` and `load_merscope` default to
    `project="SeuratProject"`, as Seurat's loaders do, not the platform's name. With plain
    barcodes this is each cell's `orig.ident` and identity. Pass `project="Xenium"` for
    the old value.
  - `average_expression(return_object=True)` is unchanged. #268 said Seurat names its
    cells `Cell_1`, `Cell_2`; it does so only when the object has no `data` layer, where
    it averages nothing and loses the names. Otherwise they are the groups in both tools.
- **BREAKING: `create_truecell_object` stops when nothing is left, and never adds a
  column of missing values for metadata that names no cell** (#252), checked against
  Seurat 6.0.1 (`tests/data/make_create_object_rules_reference.R`).
  - Thresholds that leave no gene or no cell raise a `ValueError` that names the
    threshold; the object came back with 0 genes. An empty matrix raises too, and so
    does `create_assay5_object`. `create_assay_object` still returns an empty v3
    assay, as `CreateAssayObject` does. One gene or one cell left is kept, where
    Seurat fails on it.
  - `meta_data` whose index matches no cell is left out with a warning. Seurat does the
    same for one column, but adds two or more by position, without a word, when there
    are as many rows as cells. truecell does not, as cells could get each other's values.
  - `meta_data` for some of the cells keeps the other cells' values in a column the
    object already has (`orig.ident`, `nCount_RNA`), as Seurat does; it blanked them.
  - `create_assay_object(data=...)` keeps every cell and gene, with Seurat's warning
    "No filtering performed if passing to data rather than counts"; it applied
    `min_cells` and `min_features`. `create_assay5_object(data=...)` still filters, as
    `CreateAssay5Object` does.
- **Nothing run on `diet_truecell`'s copy changes its input** (#257), as with Seurat's
  `DietSeurat`. The two held the same reductions, graphs, neighbors, images, command
  log, identities, SCT model tables and nested `misc` and `tools` values. So
  `jack_straw` and `score_jackstraw` on the copy wrote their p-values into the input,
  the `set_misc`, `set_key`, `set_default_assay` and `set_loadings` generics changed the
  input's reductions and graphs, and `hto_demux`, `multiseq_demux`, `calc_perturb_sig`
  and `run_mixscape` rewrote the records in the input's `misc`. Only the matrices are
  shared now, to save memory: layers, embeddings, loadings, graphs, images and arrays
  kept in `misc` or `tools`.
- **`rename_cells` renames in Seurat's other ways, and its copy is independent**
  (#240), checked against SeuratObject 5.4.0's `RenameCells`.
  - `rename_cells(add_cell_id="P")` prefixes every name (`P_c1`), and a mapping
    `{old: new}` renames only the cells it names. A list as long as the active assay,
    when that assay holds only some of the cells, renames those.
  - `generics.rename_cells` works on an `Assay5` and on images (`FOV`, `VisiumV2`,
    `Centroids`, `Segmentation`), where it raised `NotImplementedError`. There and on
    a v3 assay or a reduction it takes a mapping too.
  - An image makes repeated new names unique as R's `make.unique` does (`a`, `a.1`); it
    kept them repeated. A `Truecell` object still refuses them.
  - The renamed object shares nothing with its input that can be changed in place.
    Graph matrices, a v3 assay's `counts` and `data`, SCT model tables, JackStraw
    results, the tissue image and nested `misc` and `tools` values were the same
    objects in both. Only a layer on disk, a neighbour
    search index and a fitted UMAP model stay shared.
- **Functions that read a layer find its cells and genes by name** (#250). With `counts`
  or `data` stored in another order than the assay's, these gave cells or genes each
  other's values: `percentage_feature_set`, `calc_n`, `find_variable_features`,
  `hto_demux`, `multiseq_demux`, `leverage_score`, `sketch_data`, `project_data`,
  `find_transfer_anchors`, `split_layers`, `as_anndata` and `variable_feature_plot` with
  no statistics stored. `add_module_score` and `jack_straw` drew other random genes or
  shuffles for the same seed.
  - **`as_anndata` could mislabel genes in an ordinary object too.** `scale_data` stored the
    variable features by rank (until #244, above), so with every gene variable (or all of
    them scaled in
    another order) the `scale.data` layer and the PCA loadings went under the wrong
    genes of `var`. A graph over the cells in another order is reordered as well.
  - `calc_n` and `percentage_feature_set` accept a layer over some of the cells, as
    Seurat does; `find_variable_features` one over some of the genes.
  - `add_module_score(layer="scale.data")` draws its controls from the genes in the
    assay's order, as Seurat does, so its scores move slightly.
  - `find_transfer_anchors` refuses a reference or query whose active assay holds only
    some of the object's cells. It gave cells other cells' labels unless the missing
    ones came last. Seurat runs; subset the object to the assay's cells first.
- **A layer computed from another keeps the right cell names** (#250). When a v5
  assay's layers held the cells in different orders, `normalize_data` (all three
  methods) stored the new values under the old `data` layer's order, so cells got each
  other's values. `scale_data`, `sctransform`, `prep_sct_find_markers` and
  `integrate_data` had the same fault, and genes in another order were mixed up too.
  - The new layer now takes the cells and features of the layer it was computed from,
    as Seurat 6.0.1's `NormalizeData` and `ScaleData` do, also when that layer holds
    only some of them.
  - An assay whose layers all follow the assay's order gives the same results as before.
- **`Assay5.set_layer_data` can replace a layer over some cells by one over every
  cell** (#250), checked against SeuratObject 5.4.0's `LayerData<-`.
  - Given no cell names it kept the old layer's cells, so for a layer from
    `split_layers` a value over every cell was refused ("Layer 'counts.x' has 6
    columns but 3 cell names were supplied"). It now takes every cell. The same goes
    for a layer over some features, such as `scale.data`. A value that fits the old
    layer still keeps its cells, where Seurat would label it with the assay's first
    ones.
  - A refused value removed the layer but left its cells listed. It now changes
    nothing.
  - A replaced layer keeps its place, as in Seurat. It moved to the end, so replacing
    `counts` in an assay with `data` made `data` the default layer.
  - `join_layers` takes the first layer's values for a cell that is in several of the
    layers joined, as `JoinLayers` does; it took the last one's.
- **Mixscape reads the right genes from a v3 assay's `scale.data` (#296).**
  `scale.data` holds only the genes that were scaled, in their own order, but
  `calc_perturb_sig(layer="scale.data")` took its rows by position in the assay's
  gene list. It gave other genes' values without an error, or an `IndexError`.
  `run_mixscape` and `mixscape_lda` did the same for DE genes the signature lacks.
  The signature now equals Seurat's on v3 and v5 assays alike. A layer name the assay
  does not have gave the `data` signature on v3 and a `KeyError` on v5; it is now the
  `ValueError` of #289.
- **BREAKING: module scores, HTO demultiplexing, GLM-PCA and plots no longer read
  another layer when the one they need is missing (#289).** Except for the plots,
  they did so without a word. Each now raises a `ValueError` that names what stopped,
  the layer, what the assay has and what makes the layer, except where Seurat 6.0.1
  warns and goes on.
  - `add_module_score` and `cell_cycle_scoring` scored `counts` on an object never
    normalised, and `data` when `layer=` named a layer that was not there. On a v3
    assay `layer="scale.data"` gave the `data` scores even when it was there.
  - `hto_demux` with no `counts` fitted the background to `data` and called no
    doublets. With `normalize=False` and no `data`, it and `multiseq_demux`
    normalised the counts anyway. `multiseq_demux(normalize=False)` needs only `data`,
    as Seurat's does.
  - `glm_pca` with no `counts` was fitted to `data`.
  - Plots with no `layer=` drew `counts` when there was no `data`, with a warning.
    `feature_plot`, `ridge_plot`, `feature_scatter` and `spatial_feature_plot` now
    stop, as Seurat's do when there is no `scale.data` either; with one, Seurat's draw
    it without a word, and truecell stops on purpose. `variable_feature_plot` with no
    stored statistics stops too. `vln_plot`, `dot_plot` and `image_feature_plot` still
    warn, once and in Seurat's words, and read `scale.data` if there is one, else
    `counts`.
  - `counts` was scored or drawn in place of split `data` layers (`data.x`, `data.y`),
    which are now read (#191).
  - On a v3 assay, `find_variable_features`, `scale_data` and
    `find_spatially_variable_features` read `data` for any layer name they did not
    know, and `normalize_data` with no `counts` replaced `data` by an empty matrix.
    On a v5 assay the preprocessing functions raised a bare `KeyError`; it is now
    this `ValueError`.

  The message gives the call that makes the layer, with the assay's name in it
  (`normalize_data(obj, assay="HTO")`): without it the call works on the active assay.
  Pass `layer="counts"` to score or draw raw counts on purpose. A v3 assay made from
  counts still runs as before, since Seurat's `CreateAssayObject` copies counts to
  `data`. `find_markers` (#181) and `average_expression` / `aggregate_expression`
  (#212) were fixed before this.
- **`project_data` takes split `data` layers, and says what is wrong with its input**
  (#231). Results for calls that worked before are unchanged.
  - The full object's `data`, the sketch's, or both may be split into layers
    (`data.<batch>`), which it refused. Each layer of the full object is projected with
    the means and SDs over all of the sketch's cells, as `ProjectCellEmbeddings` does.
    On the transfer bundle the projection and labels are Seurat 6.0.1's, which are the
    same split or not. Layers that together lack some cells (Seurat stops there too), or
    hold some twice, are refused, and so is a single `data` layer that lacks some cells,
    which ended in an `IndexError`; one with its cells in another order than the
    object's gave each projection to the wrong cell. A gene missing from one layer is left out with the
    warning a gene missing from the full object gives, where Seurat stops.
  - `refdata` takes a list of sketch columns, each written under its own name. It raised
    `unhashable type: 'list'`. Seurat's help describes such a list, but 6.0.1 stops on
    one without names. Labels given in place of a column name are refused with a message
    that says what to pass.
  - `dims=30` is refused with a message that suggests `range(30)`, in `project_umap` too;
    it raised `'int' object is not iterable`. `sd_weight` must be a positive number: 0
    divided by zero.
  - Errors and warnings name the full object and the sketch, the arguments the caller
    passed, where they said query, reference and reference mapping.
- **BREAKING: `find_integration_anchors(reduction="rpca")` projects with each object's
  own `pca`, as Seurat 6.0.1 does** (#230). It ran a PCA of its own on the anchor
  features, whatever `pca` the objects had. On the planted batches in
  `tests/data/integration`, each with a 20-component PCA on its own variable features,
  Seurat finds 405 anchors with exact neighbours, and truecell found 13 of them. It now
  finds all 405, with the same scores.
  - Each object is multiplied into the other's PCA on the anchor features in both sets
    of loadings, and each cell's length is taken over every component before the first
    `dims` are used, as `ReciprocalProject` does.
  - An object without a `pca` is now an error that names it, as are a `pca` with fewer
    components than `dims` and an object with no more cells than `dims`. Seurat stops on
    each too. Run `scale_data` and `run_pca` on every object first; with
    `features=` the anchor features and `n_pcs=dims`, the anchors are the ones truecell
    gave before.
  - `integrate_layers(method="rpca")` runs that PCA on each batch itself, as
    `RPCAIntegration` does, so this does not change its results. It now stops where a
    batch has too few cells, or there are too few anchor features, for `dims`, and says
    to pass a smaller `dims`; it used fewer dimensions without saying so.
  - `tests/test_rpca_anchors_vs_seurat.py` compares anchors and scores with Seurat 6.0.1
    for five kinds of `pca`, with `scale` on and off, and the `IntegrateLayers`
    embedding. The anchors tutorial runs the PCA its R side already ran; its numbers
    are the same against Seurat 5.5.1 and 6.0.1.
- **BREAKING: integration treats a reference that is not the first object as Seurat
  6.0.1 does** (#230). `integrate_layers` corrects the smaller batch onto the larger
  (for three or more, see #350), and `find_integration_anchors` takes a `reference`; when an object came before the
  reference in the list, its anchors were listed from the reference's side. Seurat lists
  each pair from the first object's side, and a cell with more than `k_weight` anchors
  keeps the first ones listed.
  - With the smaller of two planted batches first, 35 cells of the rpca embedding were
    up to 0.09 from Seurat's, with the same anchors; now none is. The same holds with
    `method="cca"`, with three batches and Seurat's `reference`, and in `integrate_data`.
  - The anchor filter (`reduction="cca"`, `k_filter`) also has a direction, and ran from
    the reference's side; it now runs from the first object's, so some anchors change.
  - On ifnb, whose smaller batch is first, 2,737 of the 13,999 cells of the CCA embedding
    and 920 of the RPCA one move, by up to 0.12. The integration tutorial's CCA and RPCA
    rows are measured again against Seurat 5.5.1 and 6.0.1. With exact neighbours in
    Seurat 6.0.1 (`IFNB_EXACT_NN=1` for the verify script) both rows are ARI 1.0000.
  - `method="cca"` keeps a gene that one batch does not express, as Seurat nearly
    always does. In the joint `scale.data` such a gene is constant in that batch, and
    Seurat drops it only if its computed variance is exactly 0; rounding mostly leaves
    about 1e-33 (all 215 such genes on ifnb are kept). Which ones truecell kept depended
    on numpy's rounding. ifnb is unchanged. In a small batch Seurat may still drop one
    that truecell keeps, as the last digits of its value decide.
  - A gene with one value above 0 in every cell now scales to 0 in
    `find_transfer_anchors`, `map_query` and Mixscape. Rounding could scale it to ±1.
- **BREAKING: three or more batches are combined along Seurat's guide tree** (#350).
  `integrate_layers` (`cca`, `rpca`) corrected every batch onto the largest one, and
  `integrate_data` onto the first object. Seurat 6.0.1's default finds anchors between
  every pair, combines the closest two, the smaller onto the larger, and goes on with
  the result. Close means many anchors for the cells of the smaller batch.
  - truecell now does this when no `reference` is given. On three planted batches 240 of
    720 cells of the `integrate_layers` embedding move, by up to about 2.
    `tests/test_guide_tree_vs_seurat.py` compares three and four batches with Seurat, for
    `integrate_layers` and `integrate_data`: at most 1e-7 apart.
  - `find_integration_anchors(reference=)` defaults to `None`, Seurat's `NULL`, in place
    of 0. For two objects `integrate_data` therefore corrects the smaller onto the larger,
    where it corrected the second onto the first. Pass `reference=0` for the earlier
    result. Calls that pass `reference=` give the same values as before, and so does
    `integrate_layers` on two batches.
  - Without a reference, `anchors.anchors` lists each pair of objects once, from the
    earlier one's side, and the keys of `anchors.weight_embeddings` are pairs.
  - `integrate_data`, `integrate_embeddings` and `integrate_layers` take `sample_tree` and
    `preserve_order`, Seurat's `sample.tree` and `preserve.order`. The tree is written as
    in R: `[[-2, -3], [1, -1]]` combines objects 2 and 3, then the first with those.
  - Every pair takes time: 3 pairs for three batches, 45 for ten. `reference=` anchors each
    batch to one.
  - With `integrate_layers(method="cca")`, a gene that one batch does not express can
    still make a small batch, and those combined with it, differ from Seurat, by up to 0.4
    on a planted case: whether Seurat keeps the gene hangs on the last digits of its value
    (#361).
- **BREAKING: Wilcoxon p-values are presto's, as Seurat 6.0.1's are** (#236).
  Seurat runs its default test through `presto::wilcoxauc` when presto is
  installed, as it is for every reference here. truecell computed base R's
  `wilcox.test`, which presto differs from in two ways, measured by feeding both
  the same values:
  - presto ranks each gene's values as single-precision floats, so doubles that
    round to the same float tie (G044 on the transfer bundle: 0x1.36b9522d1bae1p+2
    and 0x1.36b9522d1bae2p+2 share rank 334.5);
  - its tie correction leaves out the group of tied values at the top of the
    ranking (on counts, 29 of 90 genes).
  `find_markers`, `find_all_markers` and `find_conserved_markers` now compute the
  test as presto does. Every Wilcoxon run against Seurat 6.0.1 on the transfer
  bundle (log-normalised, counts, scale.data, CLR and RC data, FindAllMarkers)
  agrees to 5e-12, the reference's own rounding; it was up to 0.36 % apart (5e-5
  on counts). On PBMC 3k's `find_all_markers` 1,243 of 3,440 p-values move, 54 by
  more than 0.1 % and none by more than 0.29 %; the genes, their order, the fold
  changes and the percentages are unchanged, as are the variable features, PCA and
  clusters. A marker table is also faster (PBMC 3k, cluster 1 against 0: 1.4 s to
  0.4 s), with the same peak memory. The cause was not LogNormalize: truecell's
  sparse path is already Seurat's C++ `LogNorm` bit for bit on whole-number counts.
  Two input forms were not, and now are:
  - dense counts divided by the total before scaling; `LogNorm` scales by
    `scale_factor / total` (2,083 of 36,823 values on the transfer bundle, one
    unit in the last place);
  - fractional counts were totalled pairwise, where `LogNorm` adds in stored
    order (CSC and dense; CSR and on-disk counts already did).
- **BREAKING: `do_heatmap(cells=)` sorts the cells by group, as `DoHeatmap`
  does (#292).** It drew them in the order given, so cells alternating between
  two groups drew as one-cell runs, and `mixscape_heatmap`, which passes the
  cells by knockout probability, could interleave its classes. Seurat orders them
  by `names(sort(group.use))`, a stable sort: each group is one block, the cells
  inside it in the order given, the same order every call (checked in Seurat
  6.0.1). `do_heatmap` now does the same, and labels every block; it labelled only
  runs wider than a fiftieth of the cells. `mixscape_heatmap` shows each class as
  one block ordered by probability, as `MixscapeHeatmap` does. Calls without
  `cells` are unchanged, and so is the Mixscape tutorial's heatmap, pixel for
  pixel.
- **BREAKING: `find_markers` stops on data it should not test, as Seurat does (#181).**
  Both cases gave a full marker table without a word. Checked against Seurat 6.0.1.
  - A layer that is missing was replaced by another: on an object never normalised,
    raw counts were tested as if they were log values. It now raises "Layer 'data' is
    empty". The same goes for a missing `counts` or `scale.data`, and layers that are
    still split raise "data layers are not joined". `layer="counts"` needs `data` too,
    for the fold change, unless `fc_layer="counts"`. An object read by `from_anndata`
    from a file whose log-normalised values are in `X` only is stopped too: store them
    as `data` first (`docs/interop.md`). An `Assay` made from counts is
    still tested on them, since Seurat's `CreateAssayObject` copies counts to data.
  - On an SCT assay with several models of unequal median depth, as after a merge, it
    raises Seurat's "Object contains multiple models with unequal library sizes" until
    `prep_sct_find_markers` has run. The new `recorrect_umi=False`, Seurat's argument,
    skips the check; Seurat advises it for a subset of a prepared object, which
    stops as well.
  - `find_all_markers` returns an empty table and warns with the reason for each
    cluster; `find_conserved_markers` raises. Both take `recorrect_umi`.
  - `run_mixscape` and `mixscape_lda` raise too when their DE assay was never
    normalised or is split. Seurat's `RunMixscape` hides the error, finds no genes and
    calls every cell non-perturbed.
- **BREAKING: the ROC test's `avg_diff` is Seurat's (#180).** With `test_use="roc"`
  it was the difference of the groups' mean log values. Seurat 6.0.1's `MarkerTest`
  takes the difference of `ExpMean`, `log(mean(expm1(x)) + 1)`, whichever layer is
  tested. On PBMC 3k the old value was up to 0.98 away and had the opposite sign for
  675 of 13,714 genes. It now agrees with Seurat to 1e-9 on log-normalised, CLR and
  `scale.data` layers. `myAUC`, `power`, `avg_log2FC` and the row order do not change.
- **BREAKING: `find_conserved_markers` keeps only genes that hold in every level, and
  combines p-values as Seurat does (#179).** Both now follow Seurat 6.0.1's
  `FindConservedMarkers`.
  - When no gene passed the filters in one level, that level was dropped without a
    word and the other levels' genes came back as conserved. Now the table has no
    rows and a warning names the level. When that was every level, it raised a
    `ValueError`; it now returns the empty table too.
  - The new `meta_method` chooses how the per-level p-values are combined. Its
    default is Seurat's, `"minimump"` (Tippett's `1 - (1 - min(p))^k`); it was
    Fisher's method. The column is named after the method, `minimump_p_val`, so
    **`combined_p_val` is gone**, and the rows are sorted by the new column. For the
    old values pass `meta_method="sumlog"` and read `sumlog_p_val`.
  - With a single level tested there is nothing to combine: it warns and returns that
    level's `find_markers` table, without `max_pval`, a combined p-value or, for
    `test_use="roc"`, `min_power`.
  - Cells with no value in `grouping_var` made a level called `nan` or `None`. They
    are now left out, with a warning. Seurat drops them too, but then pairs the
    values left with the wrong cells, so truecell matches Seurat run without them.
  - Checked against Seurat 6.0.1 on synthetic data with two and three levels. metap
    is not installed and was not run: its two formulas were passed to Seurat's own
    function in its place. metap's `sumlog` leaves out p-values of exactly 0, by its
    source; truecell gives such a gene 0, not a missing value.
- **BREAKING: `negbinom` and `poisson` p-values are Seurat's, rare genes
  included** (#235). Seurat's `GLMDETest` keeps whatever `MASS::glm.nb` (or
  `glm(family = poisson)`) returns. On genes with few non-zero cells `glm.nb` lets
  theta run out to 1e4 or more and stops at its iteration limit, and Seurat's
  p-value is the one from there. truecell fitted the likelihood to its maximum,
  theta below 1 on such genes, and was up to 1e8-fold away on the transfer bundle
  (G082: 0.186 against 1.11e-9). Its Poisson fit, statsmodels' GLM, started and
  stopped by other rules than R's `glm`.
  - `truecell/_glm_nb.py` is rewritten from the likelihood and the published
    method: iteratively reweighted least squares from the means `y + 0.1` with R's
    documented tolerance and 25-round limit, standard errors from the last round's
    weights, Newton steps for theta from a moment estimate up to the same limit,
    and `glm.nb`'s alternation between the two.
  - Genes `GLMDETest` skips, fewer than 3 expressing cells in both groups or no
    variance, now get `p_val = 1` as the docstring said; only unexpressed genes
    did (446 of PBMC 3k's 2,357 such genes in the DE tutorial). So do genes whose
    fit diverges, where R stops with an error and Seurat drops the gene. With
    `latent_vars=["nCount_RNA", "percent.mt"]` on PBMC 3k those are nine genes,
    the same nine in both tools.
  - A covariate that depends on earlier columns, such as one that is constant
    across the tested cells or a 0/1 batch equal to the group, is left out of the
    model as R leaves it out. The p-value used to be whatever rounding made of the
    singular system. On genes with no counts in one group R can miss such a column
    and report 0, or 1 to 12 digits, or no row; truecell gives the p-value without it.
  - p-values underflow to R's subnormals rather than to 0 (HLA-DRA, 4.25e-322).
  - Against Seurat 5.5.1 and 6.0.1 on PBMC 3k (clusters 0 and 1, 11,357 genes)
    every `negbinom` p-value agrees to 1.2e-9 relative and every `poisson` one to
    3.3e-11; they were up to 1.3 % and 15 % apart. With `nCount_RNA` and
    `percent.mt` as covariates (6.0.1), every `poisson` one agrees to 2.0e-11, and
    99.95 % of the `negbinom` ones to 5e-8, the furthest 4.8e-6 away (CAMK4). On
    the transfer bundle, 68 of 68 genes agree to 1.4e-8. What is left is rounding.
  - Faster: `negbinom` on the DE tutorial's 13,714 genes 43–54 s to 17 s,
    `poisson` 12 s to 4.5 s, with the same peak memory. `poisson` no longer needs
    statsmodels.
- **RC normalisation is Seurat's `RelativeCounts` bit for bit** (#237). Seurat
  6.0.1 adds each cell's counts in stored order (`Matrix::colSums`), divides each
  value by that total, then multiplies by `scale.factor`. truecell differed in two
  ways, each in the last bit:
  - On sparse counts it multiplied by `scale_factor / total`. On the transfer
    bundle about a third of the stored values differed, by at most 3.4e-16
    relative, which made or broke ties: G044 had 314 distinct values over the Tc
    and Mono cells where Seurat has 312, and its Wilcoxon p-value was 0.72 % off.
  - The totals were summed pairwise (scipy's and numpy's `sum`), which rounds
    differently from R once counts are not whole numbers, as after ambient-RNA
    correction. This touched sparse, column-major dense and on-disk counts.
  Now every input form adds in order and divides first. RC `data` is identical to
  Seurat's (R 4.6.1 on aarch64) on the transfer bundle and on synthetic integer
  and fractional counts, at scale factors 1e4, 1e6 and 3.7, from CSC, CSR, dense
  and on-disk counts. An on-disk layer is now normalised a
  block of cells at a time into a sparse matrix rather than read whole into a
  dense one (Seurat refuses RC on a BPCells matrix). RC Wilcoxon p-values on the
  transfer bundle agree with Seurat's to 1e-11. LogNormalize and CLR are unchanged.
- **BREAKING: `find_conserved_markers` orders its rows and columns as Seurat does**
  (#243). The genes conserved in every level were gathered in a set, and the sort
  after it was not stable, so genes with tied p-values came back in a different
  order in each Python process (8 orders in 8 hash seeds for twenty identical genes).
  Seurat 6.0.1's `FindConservedMarkers` tests the levels smallest first
  (`names(sort(table(var)))`), keeps the first level's marker order through
  `Reduce(intersect, ...)` and sorts with the stable `order()`. Now:
  - the levels are tested, and their columns listed, fewest cells first, ties in
    sorted order (category order for a categorical column); before, always in
    sorted order, so the columns move when the levels differ in size;
  - tied genes keep their order in the first level's markers, the same in every
    process; checked against Seurat 6.0.1 on two synthetic sets (equal and unequal
    levels), with Fisher's method passed as `meta.method`, row for row;
  - `LogMap.__or__` takes its keys in order of first appearance, not a set's order.
- **A FOV keeps its default boundary when its cells are renamed or subset.**
  `FOV.rename_cells`, `FOV.subset` and `FOV.crop` built the new FOV with the first
  boundary as its default, so a FOV set to `segmentation` came back as `centroids`.
  Since #189 `merge` renames image cells when names repeat or `add_cell_ids` is
  given, so a merge did the same. SeuratObject 5.4.0's `RenameCells`, `subset` and
  `merge` leave `DefaultBoundary` as it was; the new FOV now keeps it too, and so
  does a `VisiumV2`, which also takes it from the FOV it is built from (#249).
- **BREAKING: an empty `subset` raises, and a missing identity stays missing
  after one (#261).** Both now follow Seurat 6.0.1, checked in R on ten cells.
  - `subset(idents=[])`, `subset(cells=[])`, `obj[[]]` and
    `subset(cells=["c5"], idents="A")` when c5 is not an A returned an object
    with no cells, which then failed later, in normalisation, PCA or a plot.
    They now raise `ValueError("No cells found")`, as Seurat's `subset` stops.
    `integrate_layers` with a missing value in `group_by` says so itself (#404, above).
  - A cell with no identity came out of a subset with a real `"nan"` level, so
    `which_cells("nan")` raised on the object but selected cells after any
    subset of it. The identity now stays missing, as `NA` stays `NA` in R,
    where `WhichCells(idents = NA)` stops.
- **BREAKING: `hto_demux` uses `init` as given and stops where Seurat's
  `HTODemux` stops** (#247). It capped `init` at the number of cells and ran:
  six cells with `init=6` or `init=10` gave six singlets. Seurat 6.0.1 clusters
  with exactly `init` centres. Now, as in R:
  - `kmeans` stops when `init` is above the number of distinct cells ("more
    cluster centers than distinct data points") or, for `init > 1`, not below
    the number of cells ("number of cluster centres must lie between 1 and
    nrow(x)").
  - `clara` stops when `init` is above the number of cells less one, as before,
    now with R's message.
  - Either stops when a hashtag's background cluster holds one cell ("data must
    be a numeric vector of length greater than 1", from fitdistrplus); truecell
    fitted it. Six cells with `init=4` or `5` now stop with either `kfunc`.
  - `init=1` runs, every cell then being the background, where truecell refused
    it ("Too few cells to cluster"). Six cells give six negatives, as in R.
- **BREAKING: `multiseq_demux` follows Seurat's `MULTIseqDemux` rule for rule**
  (#204). On the 39,842 barcodes of the hashing tutorial 2,125
  calls differed (94.67 % agreement); now none does, against Seurat 5.5.1 and
  6.0.1, nor with `autothresh=True` against 6.0.1. The docs blamed scipy's density
  against R's `density()`, which Seurat does not call. Now, as in Seurat:
  - The positive mode is the rightmost peak of a barcode's density, and the
    background the tallest peak in the lower half of the span between the leftmost
    and the rightmost. truecell took the two tallest peaks; with only the other
    rules followed, 2,077 of the calls still differ.
  - The density is `KernSmooth::bkde`'s, ported, not scipy's `gaussian_kde`.
  - It is read between a barcode's 0.1 % and 99.9 % quantiles, not its minimum and
    maximum, where a few outlying cells would be the rightmost peak.
  - A cell exactly on a threshold is positive.
  - One case has no stable answer in either tool: a cell far above all the others
    leaves a stretch of zero density, where rounding noise can pass for the rightmost
    peak. Calls can then differ from Seurat's, and Seurat's own change when its
    cells are reordered.
  - `MULTI_classification` names a doublet by its two highest barcodes
    (`"BatchA_BatchD"`). It was a copy of `MULTI_ID`. Seurat gives some doublets
    a wrong name: after a cell whose second-highest value is shared by several
    barcodes, the second barcode is another cell's, and with `autoThresh` the names
    are read from a matrix that has lost its negatives, so they are another cell's
    or missing. That is 48 of the tutorial's 2,223 doublets, in the tutorial's cell
    order, and 4,628 of 4,789 with `autoThresh`. truecell names each doublet by its
    own.
- **BREAKING: `variable_feature_plot` honours `log` and draws the most variable
  genes at their own value, as Seurat's `VariableFeaturePlot`** (#211). It set a
  linear x axis for vst and mvp statistics whatever `log` said, and cut the
  standardized variance at its 99.5 % quantile: on PBMC 3k 69 genes, the ten it
  labels among them, were drawn at 2.9 though they reach 11.3. Seurat 6.0.1 draws
  every value and resolves `log = NULL` to a log10 x axis for vst and SCT
  statistics, a linear one for mvp and disp.
  `tutorials/figures/03_variable_features.png` is redrawn and now has the log axis
  of the vignette's figure; `tools/compare_defaults.py` no longer lists `log`. Now:
  - `log` defaults to `None`, Seurat's choice; `True` or `False` is used as given.
  - `log` scales the x axis only, as `scale_x_log10()` does, and the x label stays
    "Average Expression" either way.
  - An SCT assay draws `residual_variance` against `gmean` ("Residual Variance",
    "Geometric Mean of Expression"), as Seurat does; it used to fall through to the
    variance of the data layer.
  - With no statistics stored, where Seurat stops, truecell still draws the
    variance of the data layer, on a log x axis by default as before, but now on
    a linear y axis labelled "Dispersion".

- **BREAKING: `do_heatmap`'s group bar and width follow the cells drawn, as in
  `DoHeatmap` (#293).** Its colours ran over the values of all the object's
  cells. Seurat makes the groups a factor of the drawn cells' values: a
  categorical column keeps every category, so its colours run over all of them,
  a category with no cell in the object included; any other column is coloured
  over the values drawn. Drawing only the cells of `v` and `w` from a character
  column of `u`, `v` and `w` now colours them `#F8766D` and `#00BFC4`, as Seurat
  6.0.1 does, not `#00BA38` and `#619CFF`. A group with no cell drawn is not
  labelled. Seurat labels one only when more than 400 cells are drawn, over the
  blank gap its group separator leaves, and not with fewer, where the label's
  position is not a number; truecell does not copy that. The default width is
  `max(10, cells drawn / 200)` inches; it counted the object's cells, so 50
  cells of a 100,000-cell object made a 500-inch figure. `palette=` gives each group
  one colour: a longer one is cut to the groups and a shorter one filled up with the
  default colours, as Seurat does with `group.colors`.

- **BREAKING: an SCTransform query is refused in reference mapping, as in Seurat**
  (#302). `find_transfer_anchors` refused an SCTransform reference but took an
  SCTransform query without a word: the query's SCT `data` (log1p of the corrected
  counts) was scaled with the reference's log-normalised means and SDs, and anchors
  and labels came back. Seurat 6.0.1 stops on the same cells with "An SCT assay
  (SCT) was provided for query.assay but normalization.method was set as LogNormalize". When
  both are SCTransform assays they are now mapped with `normalization_method="SCT"` (#225,
  under Added). When only the query is:
  - `find_transfer_anchors` raises a `ValueError` when the query's active assay is
    an SCTransform assay, as it does for the reference.
  - `project_umap`, when it projects the query (no `query_reduction`), and
    `map_query`, when it projects the anchors' query into `ref.pca`, refuse it too,
    so a query whose SCT assay was made active after the anchors were found is not
    projected. A `query_reduction` is still placed whatever the normalisation.
  - A query SCTransformed after `normalize_data` maps from its log-normalised assay
    once that is its active assay (`query.active_assay = "RNA"`), as Seurat maps it
    with `query.assay = "RNA"`.
- **`load_visium` no longer scales a `.h5` file whose features are all
  "Protein Expression"** (#308). It divided those counts by the file's
  `protein_scaling_factor`. Seurat 6.0.1's `Read10X_h5` divides only inside its
  split by feature type, which it makes only when the file holds more than one
  type, so `Load10X_Spatial` keeps such a file's counts as they are (checked on a
  planted protein-only bundle with a factor of 2: sum 500 in R, 250 in truecell
  before the fix). `read_10x_h5` already followed Seurat. Files with genes and
  protein together are divided as before.

- **Callers and a message left behind by #298 and #242 (#309).** No result changes.
  - `tutorials/generate_multimodal_plots.py` called `truecell.plotting._get_embedding`
    with two arguments; #298 made its third, `function`, required, so the script raised
    `TypeError` at figure 04 and figures 04 to 10 could not be redrawn. Figures 04 and
    09 are now drawn by `protein_vs_rna` and `wnn_vs_rna_umap`, which pass it, and the
    test suite draws both on a small object. A test also checks that every
    `_get_embedding` call in `tutorials/` passes each required argument.
  - `_embedding_rows` (behind `fetch_data` and `as_anndata`) indexed the embedding with
    a `list[int | None]`, two mypy errors. It now uses an integer array with -1 for a
    missing cell; `mypy truecell` is back to 4 errors in 2 files.
  - `project_data`'s refusal of a UMAP run on other cells than the sketch's advised
    `run_umap(sketch)`, which raises since #242, as Seurat's `RunUMAP` does without
    `dims`, `graph`, `features` or `nn.name`. It now advises
    `run_umap(sketch, dims=...)`.
- **`integrate_layers(method="cca" | "rpca", assay=...)` integrates the assay named**
  (#303). The anchors were found in the active assay whatever `assay` said: the
  anchor features and the anchor search read the active assay, while RPCA's
  per-batch rescaling (#234) wrote the assay named, which was then never read. With
  `RNA` active, `assay="RNA2"` integrated `RNA`, and RPCA warned that most anchor
  features were not in `scale.data`. Seurat's `IntegrateLayers` hands
  `object[[assay]]` to `CCAIntegration` and `RPCAIntegration`. Now each batch reads
  the assay named, and the result is the one given by making that assay active
  first, as it is in Seurat 6.0.1. An assay the object does not have now raises a
  `KeyError` that names the assays it has, for both methods; before, CCA silently
  integrated the active assay and RPCA raised a bare `KeyError`. Calls without
  `assay`, and Harmony, are unchanged.
- **SCTransform counts detections by value, not by stored entry (#310).** A sparse
  counts layer may hold explicitly stored zeros. `sctransform` counted them as
  detections in three places where sctransform 0.4.3's `vst` counts values:
  - `min_cells` kept genes by stored entries; it now counts values of at least 0.01,
    `vst`'s `rowSums(umi >= 0.01)`.
  - With `n_cells` below the number of cells, the step-1 genes were chosen by stored
    entries among the sampled cells; they are now chosen by values above 0, `vst`'s
    `rowSums(umi[, cells_step1] > 0)`.
  - `detection_rate` was stored entries over cells; it is now the `min_cells` count
    over cells, `vst`'s `genes_cell_count[genes] / ncol(umi)`.
  Results change only when the counts layer holds explicitly stored zeros (a sparse
  layer) or nonzero values below 0.01 (small fractions, negatives). Counts whose
  nonzero values are all at least 0.01 and that store no zeros, as 10x Cell Ranger
  output, give the same results as before. R keeps such zeros stored through
  `Matrix::sparseMatrix(x = c(0, ...))` and `CreateSeuratObject` and still counts by
  value: on a 30 x 120 matrix with 48 stored zeros, Seurat 6.0.1 `SCTransform` keeps
  29 genes, and truecell now keeps the same 29 (30 before) with `detection_rate`,
  `gmean` and `variance` within 1.5e-14 of R's (`detection_rate` was off by up to
  0.17).

- **BREAKING: `run_spca` follows Seurat's `RunSPCA` and uses the graph as given
  (#311).** It symmetrised the graph, `(G + Gᵀ) / 2`, and took eigenvectors of
  `XᵀGX`. Seurat 6.0.1's `RunSPCA.default` forms `HSIC = XᵀGX` from the graph as
  it is and runs `irlba(A = HSIC, nv = npcs)`. On a directed graph such as a KNN
  `<assay>_nn` the two gave different components. Now:
  - The loadings are the leading left singular vectors of `HSIC`, as irlba's `u`;
    the embeddings are the scaled data times them, as before.
  - `stdev` is Seurat's `d / sqrt(max(1, n_features - 1))` from the singular
    values `d`. It was the standard deviation of each embedding, up to a few
    hundred times smaller on the test data.
  - `misc["eigenvalues"]` is now `misc["singular_values"]`, the `d` above.
  - On a symmetric graph such as `wsnn` the loadings and embeddings are
    unchanged beyond sign and precision. Components are ranked by singular value
    (`|λ|`), as irlba ranks them; with non-negative weights the leading ones are
    the same.
  - Tested against Seurat 6.0.1 on a directed `RNA_nn`, a weighted directed graph
    and a symmetric `RNA_snn` (`tests/test_spca_vs_seurat.py`): loadings,
    embeddings and `stdev` agree to irlba's tolerance.
  - `tutorials/integration_vignette.md` and the `find_neighbors` KNN-graph
    docstring said truecell's graph consumers symmetrise as Seurat's do;
    Seurat's `RunSPCA` does not, and both now say so.
- **BREAKING: `find_transfer_anchors` follows Seurat's `FindTransferAnchors` step
  for step** (#172). The query was scaled with its own means and SDs, both
  datasets were L2-normalised per cell before the PCA, and the anchor filter ran
  at `k_filter=200`. Seurat scales the query's `data` with the *reference's*
  means and SDs (clipped at 10), normalises the embeddings only after the
  projection, and leaves the filter off (`k.filter = NA`). A query's make-up
  therefore moved every cell in it: on a planted dataset a query of one cell
  type came out 41 % right where Seurat gets 100 %, while a query with every
  type agreed. Now:
  - The anchor features default to the reference's variable features that the
    query has; as in Seurat, the ones it lacks are left out without a warning.
    Features of a list given as `anchor_features` that either object lacks, and
    features a v5 `data` layer does not hold, are left out with a warning.
    Features constant in the reference stay in `anchor_features`, as in
    Seurat's `anchor.features`; the new `projection_features` lists the ones
    the PCA used.
  - The query needs only normalised data. `layer=` is ignored with a
    `FutureWarning`.
  - `k_filter` defaults to `None`; when set, the filter runs on `data` over the
    top-loading genes, as Seurat's does. A `k_filter` larger than the query
    turns it off with a warning; one larger than the reference keeps every
    anchor, also with a warning.
  - `reduction="cca"` kept the first dimensions' L2-normalised canonical vectors
    and then took `dims` from them; Seurat takes `dims` first and normalises
    after, which differs as soon as `dims` skips one. It now does the same, and
    `l2_norm=False` is honoured. `transfer_data` weights a `cca` result on the
    raw canonical vectors (Seurat's `weight.reduction = "cca"`), or on the
    normalised ones with `l2_norm=True` (`"cca.l2"`).
  - `dims` below 1 raises; a count above what the data allow is capped with a
    warning.
  - `transfer_data` weights on the projection before L2 normalisation (Seurat's
    `weight.reduction = "pcaproject"`, `l2.norm = FALSE`). Its new `l2_norm`
    argument and `find_transfer_anchors`' new `scale`, `l2_norm` and
    `max_features` are Seurat's arguments of the same names. `dims` also takes
    0-based indices.
  - The `prediction.score.*` columns come in the order the labels first appear
    in the reference, as Seurat's `unique(refdata)` does, not alphabetically;
    that order also breaks ties.
  - `TransferAnchors.query_embedding` is now the raw projection (or canonical
    vectors), not the L2-normalised one. `TransferAnchors` also keeps the
    reference embedding, the loadings and the reference means and SDs the query
    was scaled with.
  - Split `data` layers (`data.<group>`) get an error that says to join them,
    instead of "run normalize_data() first".

  `tests/test_transfer_vs_seurat.py` checks nine runs against stored Seurat
  6.0.1 results: balanced, skewed and one-type queries; the filter on, over
  every anchor feature and over a strict subset of them; `cca` with `dims`
  that skip some, with and without scaling and L2 normalisation, and with the
  filter on and weights on the normalised vectors; and `pcaproject` with
  `scale=False, l2_norm=False`. Rare genes take the scaled data past the clip
  at 10 in both objects. The anchors must be the same pairs with scores to
  1e-9, and the prediction scores agree to 1e-7
  (`tests/data/make_transfer_bundle.py`, `make_transfer_r_reference.R`). Both
  sides use exact methods: `nn.method = "rann"`, and in R also `FindWeights`
  switched to "rann" and, for the `cca` run, an exact SVD in `RunCCA`. On the
  panc8 tutorial, run with Seurat's defaults but exact neighbours, both tools
  find the same 2,654 anchors and give 2,393 of 2,394 cells the same label;
  the one difference is the approximate neighbour search inside
  `TransferData`. The tutorial's earlier 98.87 % was against `k.filter = 200`.
- **BREAKING: `map_query` follows Seurat's `MapQuery`, and `project_umap` its
  `ProjectUMAP` (#173).** Both projected the query's own `scale.data` through
  the reference loadings, so where a cell landed depended on the rest of the
  query, and a reference PCA gene the query had not scaled was left out with
  no warning. `map_query` also skipped `MapQuery`'s correction across the
  anchors (`IntegrateEmbeddings`), so a batch shift between query and
  reference stayed in the placement.
  - The query's `data` is scaled with the reference's means and SDs (from the
    reference's `data`, clipped at 10) and projected through the reference's
    loadings, as `ProjectCellEmbeddings` does. The query needs no
    `scale.data`, and a cell's place in the reference PCA no longer depends on
    the rest of the query. Reference PCA genes the query lacks are left out
    with a warning that names them.
  - `map_query` corrects that projection across the anchors with the weights
    `transfer_data` uses and stores it as `query.reductions["ref.pca"]`, over
    the anchors' dimensions (`new_reduction_name=` to rename), recording them
    in `misc["ref.dims"]` as Seurat does. With `cca` anchors it skips the
    correction, as Seurat does, and stores the query's canonical vectors as
    `cca`, whatever `new_reduction_name` says (a warning says it is not used),
    without `ref.dims`, as in Seurat: `project_umap` refuses a
    `query_reduction` from another space than the one it searches.
    It weighs the anchors once, for the transfer and the correction, as
    `MapQuery` reuses `TransferData`'s weights, so a warning about them comes
    once.
  - The UMAP model places each query cell from its nearest reference cells,
    searched as `ProjectUMAP` searches them, by cosine distance whatever
    metric the model was trained with. `map_query` searches in the
    reference's PCA over the anchors' dimensions (with `cca` anchors, in the
    reference's canonical vectors), as many neighbours as the
    model was trained with, as `MapQuery` does (`projectumap_args` takes
    `annoy_metric`; a `k_param` there is an error, as Seurat's `k.param` is).
    `project_umap` searches over `dims` (by default the ones the model was
    trained on), 30 neighbours, `ProjectUMAP`'s defaults (`k_param`,
    `annoy_metric`); a `k_param` other than the model's `n_neighbors` places
    from `k_param` with a warning, as in Seurat. `query_reduction=` may hold
    just the dimensions `dims` names, such as a `ref.pca` over fewer
    dimensions than the reference's PCA; a `ref.pca` gives its `ref.dims` as
    the default `dims`, and other `dims` are an error. Before, umap-learn
    searched with the model's own metric and number of neighbours,
    approximately from 4,096 reference cells on; the search is now exact. The
    neighbours are kept in `misc["neighbors"]`.
  - `map_query` warns when the anchors' reference PCA is not the reference's
    own `reference_reduction` (up to sign): Seurat's `MapQuery` finds its
    anchors in the reference's PCA, so `ref.pca` is then not Seurat's. This
    happens with `scale=False` anchors, with a query that lacks some of the
    PCA's genes, and with a PCA run on other genes. Anchors with more
    dimensions than the reference's PCA are an error, as in Seurat.
  - `find_transfer_anchors` refuses an SCTransform reference, as Seurat's
    `FindTransferAnchors` does without `normalization.method = "SCT"` (offered since #225,
    under Added), and so does `project_umap` when it projects the
    query. A `query_reduction` is placed whatever the normalisation, as
    `ProjectUMAP` places one.
  - For a query that lacks some of the reference PCA's genes, `find_transfer_anchors`
    computes a PCA on the genes the two share, and the warning above says so. Seurat finds
    the anchors in the reference's own PCA; `reference_reduction="pca"` does the same (#225,
    under Added).
  - `map_query` writes to the query only once every step has run, so a call
    that fails leaves the query as it was. A reference subset after `run_umap`
    is refused with that reason.
  - `project_umap(query_reduction=)` places a reduction the query already
    carries. `layer=` on both functions is deprecated and ignored
    (`FutureWarning`).
  - `TransferAnchors` records the dimensions it used (`dim_indices`) and
    whether it scaled (`scale`).
  - `project_data` changes too; see #205 below.

  `tests/test_transfer_vs_seurat.py` runs `MapQuery` four times on the
  bundle above: on all 30 PCs, on 13 that skip some with `k.weight = 30`,
  with a UMAP model trained on 15 neighbours, and on cca anchors over
  dimensions 3 to 12. `ref.pca` matches Seurat's to 1e-7 (the correction
  moves cells by far more), and `cca` its canonical vectors; every query cell
  is placed from the same reference cells as in Seurat (30, or 15), and on
  the three PCA runs the same reference type surrounds it in each tool's
  UMAP. (On the cca run every cell's neighbours span several types, and each
  tool's layout puts such a cell somewhere else between the islands.) On
  panc8, with exact neighbours throughout, `ref.pca` matches to 7e-8
  (values reach 84), the 30 neighbours match for all 2,394 query cells, and
  the same reference type surrounds 99.7 % of them;
  `panc8_reference_mapping_verify.R` and the tutorial's `--umap` run
  reproduce these.
- **BREAKING: `project_data` follows Seurat's `ProjectData` (#205).** It
  projected the full object's `scale.data` through the sketch's loadings: the
  full data was scaled with its own means and SDs where Seurat uses the
  sketch's, the full object needed a dense `scale.data` for every cell, and the
  sketch's own cells did not land on their sketch-PCA coordinates.
  - The full data's `data` is scaled with the sketch's means and SDs (from the
    sketch's `data`, clipped at 10) and projected through the sketch's loadings
    over `dims`, as `ProjectCellEmbeddings` does. The full object needs no
    `scale.data`; `layer=` is deprecated and ignored (`FutureWarning`). The
    projection holds the `dims` columns only, as Seurat's `pca.full` does.
    Genes of the sketch's PCA that the full object lacks are left out with a
    warning.
  - The UMAP model places each cell from `TransferSketchLabels`' neighbours:
    its `k_weight` nearest sketch cells in the projection (Euclidean, exact,
    at exact distances: scikit-learn's search was off by up to 2e-7, put each
    sketch cell 2e-7 from itself, and far from the sketch's mean could return
    the wrong cells; it now only proposes candidates, which are measured
    exactly, and a row it cannot be trusted on is searched in full), cut to
    as many as the model was trained with. With fewer, it places from
    `k_weight`, with a warning, as Seurat does. Before, the placement searched
    again, by cosine distance. The neighbours are kept in `misc["neighbors"]`,
    as positions in `sketch.cell_names()`. umap-learn's placement is chaotic:
    in our checks, moving the cells by 1e-7 moved a tenth to a quarter of them
    by more than 1 % of the UMAP's width, so the coordinates are compared
    through the neighbours they are placed from.
  - An SCTransform sketch or full object is refused: Seurat projects SCT
    data with `normalization.method = "SCT"`, which truecell does not offer.
    So is a sketch PCA run on another assay than the sketch's active one, and
    a `k_weight` below 2 (Seurat's scores are then NaN) or above the sketch's
    cell count. Everything is checked before `full` is changed: a sketch with
    cells the full object lacks, a sketch subset after its UMAP was run,
    `dims`, `k_weight` and `refdata`.
  - A categorical label with integer or boolean categories came back all NaN;
    each label now comes back as its own category. Labels are kept as they
    are, where Seurat's `TransferLablesNN` turns `_` into `-`. The docstring
    lists this and Seurat's other differences: Seurat reuses an earlier
    projection, and earlier neighbours for another `k.weight`, where
    `project_data` computes them again each time.

  `tests/test_project_data_vs_seurat.py` runs `ProjectData` on the transfer
  bundle's 510 cells with every third cell as the sketch: on 20 PCs with
  `k.weight = 50`, and on 10 with `k.weight = 20`, fewer than the model's 30
  neighbours; and on 20 PCs with another sketch, in which three rare genes
  are each on in one sketch cell, so 50 of the full data's values scale past
  10 and are clipped. `pca.full` matches Seurat's to 1e-9, every label and
  score matches (scores to 1e-8), and every cell is placed from the same
  sketch cells, at the same distances (to 1e-9). On ifnb's 13,999 cells, projected from Seurat's own sketch with exact
  neighbours on both sides, every cell gets Seurat's label (accuracy 0.9067 in
  each); `ifnb_sketch_verify.R` and the tutorial reproduce this.
- **pbmc3k's clustering floors at 0.5 and 1.2 sat inside the seed spread.**
  Over 30 clustering seeds the lowest ARI against Seurat is 0.9175 at 0.5 and
  0.9017 at 1.2, under their floors of 0.93 and 0.91, so a change that only
  reshuffled the random stream could fail them. They are now 0.90 and 0.88. The
  spread is recorded as `CLUSTER_SEED_SPREAD`, and a new test fails any floor
  set less than 0.01 under it.
- **BREAKING: `create_truecell_object` filters cells before genes, as Seurat does
  (#186).** `min_cells` was applied first, over every barcode, and
  `min_features` after it. Seurat's `CreateSeuratObject` drops the cells first
  and then counts each gene's cells among those left. The old order kept genes
  seen in fewer than `min_cells` of the remaining cells, some in none, and
  could drop cells Seurat keeps. On PBMC 3k's filtered matrix with
  `min_cells=3`, it kept 85 extra genes at `min_features=500`, and 2,195 extra
  genes (509 in no kept cell) and 3 fewer cells at 1,000. The tutorial's 200
  was unaffected. The kept genes and cells now equal Seurat
  6.0.1's on two test bundles, for v5 and v3 assays and for counts on disk.
  The same order applies to `create_assay5_object` and `create_assay_object`.
- **BREAKING: `create_truecell_object` counts entries above zero for
  `min_cells`, `min_features` and `nFeature` when the counts are in memory, as
  Seurat does for a `dgCMatrix` (#305).** For a sparse matrix it counted stored
  entries, so zeros stored in the matrix (from triplets that include zeros, or
  left by sparse arithmetic) counted as detected; for a dense matrix it counted
  `!= 0`, so negative entries did. Seurat counts `> 0` in memory:
  `csum(counts > 0)` and `fsum(counts > 0)` in `SeuratObject`'s v5
  constructor, `colSums(counts > 0)` and `rowSums(counts > 0)` in
  `CreateAssayObject`, and `colSums(object > 0)` for `nFeature` in `.CalcN`.
  On a 3 × 4 matrix with three stored zeros and one `-1`, truecell kept every
  gene and cell at `min_cells=2, min_features=2`, where Seurat 6.0.1 keeps
  genes `a, b` and cells `x, z`; unfiltered (`min_cells=0, min_features=0`),
  it reported `nFeature_RNA` 3, 3, 2, 3, where Seurat reports 1, 2, 1, 3. The
  kept genes and cells and `nCount_RNA` / `nFeature_RNA` now equal Seurat's
  on that matrix for sparse and dense counts and for v5 and v3 assays.
  Matrices that store no zeros and hold no negative entries, such as
  `read_10x` output, give the same results as before. The stored zeros stay in
  the `counts` layer, as they do in a `dgCMatrix`.
  - Counts on disk (a `LazyMatrix`) keep counting stored entries, a stored
    zero or a negative entry included, as before. This is Seurat's on-disk
    rule: for a BPCells matrix the same constructor and `.CalcN.IterableMatrix`
    take `BPCells::matrix_stats(..., "nonzero")`, which counts stored entries.
    The rule holds after a filter has read the kept cells into memory, as
    Seurat's subset of a BPCells matrix is still one. On the same matrix as a
    store, the kept genes and cells and `nCount_RNA` / `nFeature_RNA` equal
    Seurat 6.0.1's with a BPCells store at eight threshold pairs; the count is
    still taken from the store's `indptr` / `indices` (`nnz_per_col`,
    `nnz_per_row`), with no test of the values.
  - Counts on disk with `use_v5=False` now make a v5 assay (`Assay5`), with a
    `UserWarning`, so they too count stored entries. Seurat 6.0.1's
    `CreateSeuratObject` builds a v5 assay for a BPCells matrix when the assay
    version is "v3", with the message "Counts matrix provided is not sparse;
    vreating v5 assay in Seurat object". truecell read the store into a v3
    `Assay` instead, held in memory. On the same store with assay version
    "v3", the kept genes and cells and `nCount_RNA` / `nFeature_RNA` equal
    Seurat's at the eight threshold pairs.
  - The count is the new `truecell._utils.count_detected`, which `calc_n` and
    both assay constructors use; `calc_n` and `Assay5.calc_n` take
    `stored_entries=True` to count an in-memory block cut from a store by the
    on-disk rule. `tests/data/make_create_stored_zeros_reference.R` prints
    Seurat's values for both paths.

- **`run_mixscape`'s mixture is now `normalmixEM` as `RunMixscape` calls it;
  the THP-1 calls match Seurat for every cell.** truecell fit a free
  two-component sklearn `GaussianMixture` to each round's perturbation scores
  and called a cell KO on its weighted posterior. `RunMixscape` fits
  `mixtools::normalmixEM` with the first component's mean and SD fixed at the
  NT cells' (`mean.constr`, `sd.constr`) and the second started at the current
  KO cells'. With a constraint set, mixtools runs ECM: posteriors and weights
  are recomputed between the mean and SD steps. R then calls a cell KO on the
  likelihood ratio alone, leaving the mixing weights out. truecell now does each
  of these, plus R's two loop rules: a posterior of exactly 0.5 (or one that
  cannot be computed) keeps the cell's previous call, and when fewer than
  `min_cells` cells are left KO, the cells that were KO going into the round
  are labelled plain `"NP"` and the loop stops. `normalmixEM` draws its starting
  weights with `runif`, and `RunMixscape` runs `set.seed(1)` (through
  `WhichCells(seed = 1)`) before every fit. A trace of R showed every fit
  entering in that state. truecell draws from a copy of R's Mersenne Twister
  (`runif`, `rnorm` and `rexp` within 9e-16 of R's), so each fit starts where
  R's does, restarts after a collapsing SD included. `seed` now defaults to 1
  (it seeded the sklearn mixture before; it now seeds that generator). On the
  THP-1 tutorial, run from the counts in both languages, all 20,729 calls agree
  (up from 98.53 %, 304 differed), and KO posteriors agree to 1e-13. Across 8
  R seeds R's own calls and posteriors did not move, since each fit reseeds.
  Guards (21 mutants, all killed): R references for the generator, the weight
  redraw, `normalmixEM` (with and without restarts), and four runs of
  `RunMixscape`'s loop on a fixed matrix, including the `min_cells` labelling
  and the case where the KO count equals `min_cells`. One mutant (an exact tie
  called NP) is equivalent: it needs the two densities to be equal to the bit.
- **A v3 assay's `scale_data` read by gene name gave another gene's row (#192).**
  `layer_data("scale_data", features=...)` on an object made with
  `use_v5=False` looked rows up in the assay's full gene list. `scale_data`
  holds only the scaled genes, so most names gave another gene's row or an
  `IndexError`: 301 of 2,000 genes on PBMC 3k came back silently wrong. This
  reached `fetch_data(layer="scale_data")` and `project_data` on a v3 object,
  which also refused its default `layer="scale.data"`. Rows are now looked up
  in the layer's own genes, and the v3 layer also answers to `"scale.data"`,
  the v5 and Seurat name. A gene or cell the layer does not hold raises a
  `KeyError` naming it (a missing name in `counts` or `data` raised
  `ValueError` before). PCA, markers and plots read the whole layer and were
  not affected.
- **BREAKING: `run_mixscape` and `mixscape_lda` now use every DE gene, and
  `calc_perturb_sig` is Seurat's `PerturbDiff`.** `RunMixscape` and `PrepLDA`
  call `GetMissingPerturb` to compute the signature of any DE gene the `PRTB`
  assay does not hold, on the NT neighbours `CalcPerturbSig` found. truecell kept
  only the DE genes already in the signature, about 30 % of Seurat's: on the
  THP-1 screen IFNGR1 had 423 of R's 1,421 and MYC 7 of 36, which put MYC below
  `npcs + 1 = 11` and left the LDA with nine guides where R has ten. Three more
  differences sat under that one:
  - The signature had the wrong sign and was averaged in the wrong space.
    `PerturbDiff` subtracts the cell from the mean of its NT neighbours, and
    takes that mean as `log1p(mean(expm1(x)))`. truecell subtracted a log-space
    mean from the cell. Values differed by up to 2.47 after the sign is
    corrected. The KO/NP calls and the LDA do not depend on the sign, but code
    that reads `PRTB` directly sees every value flip sign.
  - `run_mixscape`'s `min_pct` default was 0.05. `RunMixscape` takes its DE genes
    from `TopDEGenesMixscape`, which fixes `min.pct = 0.1`.
  - `calc_perturb_sig(features=None)` used every feature. It now uses the
    assay's variable features, as its docstring said and as `CalcPerturbSig`
    does, and all features only when none are set.

  `calc_perturb_sig` now records each cell's NT neighbours in
  `misc["calc_perturb_sig"]`. `run_mixscape` adds the missing rows to the
  signature assay, after the old ones, in Seurat's order; other layers such as
  `scale.data` keep their span. `mixscape_lda` computes the missing rows without
  storing them, because `PrepLDA` extends only its own copy of the object. An
  object whose signature came from an older truecell has no neighbour record:
  it raises and asks for `calc_perturb_sig` to be re-run, but only when a DE gene
  is actually missing. On the THP-1 tutorial, run from the counts in both
  languages, `PRTB` now has R's 4,193 rows in R's order and the same values
  (largest difference 0.0). Every guide's DE-gene count is R's. The LDA agrees
  on all 20,729 assignments, up from 73.7 % (5,446 cells differed), and
  posteriors agree to 9.3e-11. The tutorial now reports it (`R_lda` in
  `r_calls.csv`). Mixscape calls agree for 98.53 % of cells (304 differ), up from 97.68 %
  (481). What was left was in the mixture step, fixed above. Guards (13 mutants,
  all killed): an oracle for `PerturbDiff` written cell by cell from Seurat's
  source, with and without `split_by`. Runs whose signature lacks the DE genes
  must match runs whose signature has them all along, for both functions. The
  new rows must follow guide order and other layers must keep their span. A
  missing record must raise, and both defaults are checked.
- **After `merge`, the default layer changed from one run to the next (#190).**
  The layers every assay shared, and the assays every object shared, were
  gathered in a set, so their order after `merge` followed Python's hash seed:
  the same script ended with `counts`, `data` or `scale.data` as the merged
  assay's default layer, and anything reading the default layer differed
  between runs. Both now keep the first object's order, and the merged assay
  keeps the first assay's default layer, as Seurat's `merge` keeps the first
  object's layer order and default layer (checked in R).
- **`scale_data(do_center=False)` divided by the wrong number.** It divided
  each gene by its standard deviation, which measures spread around a mean the
  data was never centred on. Every ScaleData path in Seurat 6.0.1 (sparse,
  dense, block, `vars.to.regress`) divides uncentred data by the root mean
  square `sqrt(sum(x^2) / (n - 1))`, R's `scale()` rule. On the values 1..5 R
  gives 0.2697, 0.5394, ... and truecell gave 0.6325, 1.2649, ...; a constant
  gene scaled to its raw value instead of to a constant near 1.
  `test_scale_data_clips_the_upper_tail_only` gains four `no_center` paths
  against R output; dividing by the SD fails two of them and dividing by `n`
  instead of `n - 1` fails three. No tutorial or internal caller scales
  uncentred, and the centred branch is unchanged, so no tutorial number or
  figure moves.
- **`diet_truecell`'s copy no longer shares the input's feature table (#193).**
  Running a function on the copy changed the input. On v5, `find_variable_features`
  on the copy rewrote the input's variable-feature flags: 200 flagged genes
  became 10, while the input's own list still held 200. On v5 and v3,
  `find_spatially_variable_features` on the copy wrote its columns into the
  input's table. `diet_truecell` itself removed the dropped layers from the
  input's per-layer cell and feature maps. And `prep_sct_find_markers` on the
  copy rewrote the input's SCT models, so correcting the input afterwards was
  skipped. The copy now has its own feature table, variable-feature list, name
  lists and layer maps, and `prep_sct_find_markers` copies a model before it
  updates it. The matrices are still shared, as documented. The reductions,
  graphs, images and nested `misc` followed in #257.
- **`scale_data` clipped the negative tail.** It ended with
  `np.clip(x, -scale_max, scale_max)`; every ScaleData path in Seurat 6.0.1
  (dense, sparse, the `min.cells.to.block` block path, `do.scale = FALSE`,
  `vars.to.regress`) clips only `x > scale.max`. A gene detected in nearly every
  cell scores far below −10 in the cells that miss it (−31.6 on a 2,000-cell row
  in R); truecell flattened those to −10. Checked against Seurat on five paths in
  `tests/test_analysis_defaults.py`; both the symmetric clip and no clip fail it.
  The clip is latent on most data: across all 18 tutorials only pbmc3k (6 values),
  lazy_bpcells (12) and pbmc8k subclustering (82, min −16.0) have a value below −10.
  lazy_bpcells' report does not change. With vst's loess now R's, pbmc8k
  subclustering matches Seurat cell for cell at both stages: ARI 1.0000 for the
  12 global clusters and the 11 T/NK subclusters, the same SNN graph (523,663
  entries, weights to 2.7e-12) and the same 3,468 T/NK markers. With the
  symmetric clip it was 0.9975 and 0.9518, with 12 subclusters against 11.
  pbmc3k's seed-0 ARIs move to 0.945 / 0.957 / 0.966 / 0.942 at 0.4 / 0.5 /
  0.8 / 1.2 (from 0.963 / 0.979 / 0.898 / 0.962). Over 20 clustering seeds the
  two clips are indistinguishable at 0.4, 0.5 and 0.8 (paired Wilcoxon p =
  0.075 / 0.88 / 0.48) and 0.005 lower at 1.2 (median 0.942 vs 0.947, p = 0.040).
  Seed 0 clears every floor, so no band moved; the sweep does show the 0.5 and
  1.2 floors sitting inside the seed spread (the 0.5 one with either clip).
  The quoted numbers and the affected figures were updated.
- **`rename_cells` renamed only the assay-wide cell list (#188).** Each layer
  keeps its own cell list, and those kept the old names, so a later `subset`
  found none of its cells and returned every layer with zero columns and the
  meta data full. Worse, new names that reuse old ones (a shift or a
  permutation) kept the shapes right and gave each name another cell's values;
  and an assay holding only some of the cells (a sketch) made the rename raise.
  Images and the SCT models' cell tables kept the old names too, the identity
  levels were re-sorted, and repeated or missing names were accepted. Now every
  layer, SCT model, graph, neighbour index, reduction and image is renamed over
  the cells it holds, by name; an FOV over the cells of all its boundaries, as
  Seurat's `Cells(fov, boundary = NA)`. The identity levels keep their order,
  repeated and missing names raise, and numbers become text, as Seurat 6.0.1's
  `RenameCells` does (checked in R: levels kept, layers and SCT cell tables
  renamed, every boundary renamed, "duplicate 'row.names' are not allowed").
  `merge(add_cell_ids=...)` was not affected.
- **One missing value in `vars_to_regress` turned the regression off for every
  gene (#183).** Each gene's fit failed on the NaN and a blanket `except` kept
  the gene unregressed, with only LAPACK messages on the console; `sctransform`
  shares the helper. A text column, such as a batch label, raised a conversion
  error. Now, in both, the covariates are fitted as Seurat's `lm(GENE ~ vars)`
  fits them: numbers as numbers, logicals as 0/1, dates as seconds (as a
  POSIXct), and text and categorical columns as one indicator per level in use.
  They are matched to the cells by name, as `ScaleData` reads
  `latent.data[colnames(object), ]`; they were taken by row position, so meta
  data in another order fitted other cells' covariates. Where Seurat stops,
  truecell raises, naming the column: a missing value ("'qr' and 'y' must have
  the same number of rows"), an infinite one ("NA/NaN/Inf in 'x'"; it too
  turned the regression off silently), and a text column with one value
  ("contrasts can be applied only to factors with 2 or more levels").
  `scale_data` skips a name the meta data lacks with a warning, and raises if
  none is there, as `ScaleData`; it also takes one of the genes being scaled as
  a covariate, as `ScaleData` does. `sctransform` raises on an absent name
  before fitting, as `SCTransform` stops. One name may be passed as a string
  again. Which covariates count follows R's QR (`tol = 1e-7` on each column's
  part outside the earlier ones), not a tolerance on the singular values: a
  near copy of a column is dropped and a column of seconds since 1970 or of
  size 1e-18 is kept, as in R; the old rule did the reverse. On the transfer
  bundle eleven sets of covariates give Seurat 6.0.1's `scale.data` to 1e-9
  (`tests/test_regress_out_vs_seurat.py`). Ordinary numeric covariates give
  what they gave before, to 5e-14, four times faster (200 genes by 200,000
  cells), and the regression works in blocks of genes. A batch coded 1, 2, 3 is still fitted as
  a number, as R fits a numeric column; make it categorical to fit one level
  per batch.
- **`mixscape_lda`'s per-guide PCA was not Seurat's `PrepLDA`.** Each guide block
  went through sklearn `PCA`, which centres a second time and switches to a
  randomized solver once a guide has more than 500 DE genes, and the scaled
  signature was clipped at ±10 where `ScaleData` and `ProjectCellEmbeddings` clip
  at +10 only. Replayed on R's own signature and gene sets from the THP-1 screen,
  that changed 342 of 20,729 LDA assignments, moved posteriors by up to 0.29 and
  rotated the trailing PCs of the large guide blocks by up to 13.6°. The block is
  now an uncentred `_truncated_svd` with the upper-only clip, and the same replay
  gives R's blocks to 1.5e-10 and every assignment the same. The guard
  (`test_lda_guide_block_is_seurats_prep_lda`) checks against an oracle written
  from Seurat's source and fails under each wrong step: a two-sided clip, no clip,
  a centred PCA, sklearn's PCA and a randomized SVD.
- **BREAKING: `subset`, `which_cells` and `add_meta_data` name what they cannot
  find (#194).** `subset(idents=["typo"])` returned no cells,
  `subset(idents=["A", "typo"])` dropped the typo without a word, and
  `add_meta_data` with names that match no cell added a column of missing
  values. Each now raises, as Seurat 6.0.1 stops: "Cannot find the following
  identities in the object: typo" (a `KeyError`, from `which_cells` too) and
  "No cell overlap between new meta data and the object" (a `ValueError`).
  - An identity level no cell carries counts as missing too, such as a
    cluster a subset removed when the identities are set again from a
    metadata column; Seurat's `Idents<-` drops unused levels.
  - Identities are compared as R's `as.character` writes them, so
    `subset(idents=[0])` and `0.0` now find cluster `"0"`; they found nothing.
  - `subset(cells=..., idents=...)` now checks `cells` for unknown names
    first, as `subset(cells=...)` already did; with `idents` they were
    dropped. `which_cells(cells=[])` selects no cells rather than all.
  - A `pandas.Series` with the default 0..n index names no cell; pass a list
    to add by position. Metadata that names only some cells leaves the others missing in a
    new column, as Seurat does; in a column the object has they keep their values (#195,
    above).
- **`jack_straw` refits its null with `run_pca`'s estimator, as R does.** R's
  `JackRandom` calls `RunPCA`, the same uncentred `irlba` fit that made the
  observed loadings. truecell refit each replicate with
  `sklearn.decomposition.PCA`, which differs twice. It centres every feature,
  and clipped `scale.data` rows are not zero-mean (pbmc3k row means reach
  −0.025). On a 2,700 × 2,000 input it also takes the randomized solver, which
  `run_pca` had already left for drifting on trailing components. Replayed on R's
  own permuted pbmc3k matrices, the null loadings were up to 0.1 off R's on PCs
  8–20 and inflated the null maximum (PC 14: 0.079 against 0.068). Now they
  match R to 1e-13 through PC 16, and what is left on PCs 17–20 is R's own
  `irlba` tolerance. Found by sweeping R itself: its per-replicate seeds were
  offset 60 ways. R keeps 10–16 PCs with mode 15, not the deterministic 14 of
  its reference run. truecell kept mode 13 before the fix (Mann-Whitney
  p = 1e-8) and mode 15 after (p = 0.46, 10/13/14/15/16 for 2/9/16/29/4 seeds).
  `BANDS["jackstraw_keep_gap"]` is re-derived from both sweeps as ≤ 5 (both
  reach 4, plus one PC). The Jaccard floor is now 0.70 (both measure 0.765).
  A one-run gap band could not have caught this: before the fix the gap also
  peaked at 4. The guard is `test_jackstraw_refit_is_run_pcas_estimator`.
  Reverting to sklearn's default, sklearn's exact solver (centring only), a
  randomized uncentred SVD, or a centred `_truncated_svd` all fail it.
- **BREAKING: a second `sctransform` call modelled the corrected counts (#185).**
  The first call makes SCT the active assay, and `assay` defaults to the active
  assay, so a second call, for example with another `vars_to_regress`, fitted
  its model on the SCT assay's corrected counts, with no warning. Seurat's
  default is `assay = "RNA"`, and two calls there give identical counts and
  `scale.data`. Now an active SCT assay, whatever its name, is followed back to
  the assay its model was fitted on, so two calls give what one gives. Naming an
  SCT assay as `assay=` does the same, with Seurat's warning ("Running
  SCTransform on the RNA assay while default assay is SCT."); Seurat switches
  only an assay named "SCT". Objects saved after such a second call, whose
  model names the SCT assay as its own source, are followed back to RNA too,
  as is a chain of SCT assays. An SCT assay whose source assay is gone stops
  with an error, and so do merged models fitted on different assays (with
  `prep_sct_find_markers`' "Multiple UMI assays" message). The SCT assay also
  records its source as `assay_orig`, as Seurat's `SCTAssay` does, so
  `default_assay(obj.assays["SCT"])` gives `"RNA"` rather than `""`.
- **vst's `variance.expected` is now R's loess, not a different smoother.**
  Seurat fits `loess(log10(variance) ~ log10(mean), span = 0.3)`, whose default
  `surface = "interpolate"` builds a kd-tree over x, fits the local quadratic only
  at the tree's vertices (value and slope), and evaluates every point by cubic
  Hermite interpolation between the two vertices around it. truecell fitted the
  quadratic directly at every point, which agrees only at the vertices: up to
  2.5e-2 apart on pbmc3k's `variance.expected`, 4.7e-2 on the 123-feature
  fixture. The new `_loess_interpolate` ports R's `loessf.f` (`ehg126`/`ehg124`
  tree, `ehg127` vertex fits, `ehg128` interpolation), including the tie search
  that moves a median cut to the nearest gap between distinct values, the
  `max(200, n)` memory cap, R's pseudoinverse tolerance, and NaN with a warning
  where more than `nf` points share one x. Against Seurat 6.0.1:
  `variance.expected` 9.4e-14 on pbmc3k (13,714 genes) and 7e-15 on the fixture,
  where R itself is 5.1e-14 from a 50-digit evaluation; the fixture's 25 features
  now come out in R's order. `tests/test_loess_vs_r.py` checks the fit against
  `stats::loess` on eleven inputs built to stress the tree
  (`tests/data/make_loess_reference.R`). On pbmc3k end to end, variable features
  shared went 1,998 → 1,999 and cluster ARI at resolution 0.5 went 0.928 → 0.979;
  the Visium tutorial now shares all 2,000 features and its PCA agrees to
  7.8e-15, so both former residuals there are matched anchors. The remaining
  gene on pbmc3k is an exact tie at rank 2,000 (HEMGN and GINS2 have identical
  counts), which R breaks by one ulp of its own rounding. R's order among exactly
  tied genes sits below the last bit: moving its own `variance.expected` by ±1 ulp
  reorders 135 of its top 2,000, so no implementation short of a bit-identical
  one, BLAS included, can reproduce it. `_loess2` (the direct fitter) and the
  unused statsmodels `_loess_fit` are removed.

  Knock-on bands, re-measured. The pbmc3k cluster bands are now floors (ARI
  0.963 / 0.979 / 0.898 / 0.962 at 0.4 / 0.5 / 0.8 / 1.2): the old ±0.05
  windows put three values within 0.01 of a ceiling, and a ceiling below 1 fails
  the port for agreeing more with Seurat. 0.8 fell (0.943 → 0.898) because of the
  graph: Seurat's `FindClusters` on truecell's SNN graph returns truecell's
  labels exactly at all four resolutions, and the gap is one boundary in the
  CD4 T continuum. The JackStraw cutoff band widened to |Δ| ≤ 4 provisionally,
  because truecell's PCs 13–14 now scored ~10× weaker than R's. A sweep of R's own
  null then showed this was a defect, not scatter (the `jack_straw` refit entry
  above). The
  `test_jackstraw_null_is_calibrated_on_noise_pcs` floor moves 0.40 → 0.30, set
  from 40-seed sweeps (correct null ≥ 0.348; the fixed-basis defect it guards
  ≤ 0.263).
- **BREAKING: `hto_demux` stops where Seurat's `HTODemux` stops, instead of
  cutting at 0 (#203).** When a cluster averaged 0 for some hashtag, the
  background fit had nothing to fit, the cutoff became 0, and one background
  read made a tag positive: with 100 barcodes that carry no hashtag counts
  among 400 planted clean singlets, 345 singlets were called doublets. A
  cluster averages 0 for barcodes with no hashtag counts (unless real negatives
  share their cluster), for a hashtag no cell carries, and for a hashtag with no
  reads across a whole cluster of real cells. `hto_demux` now stops in each, as
  `HTODemux` does ("Cells with zero counts exist as a cluster"), so data it ran
  on before can raise. It also stops when a hashtag's background cluster has no
  counts, which `normalize=False` with a `data` layer that is not 0 where the
  counts are can give; Seurat stops there in fitdistrplus. Without the empty
  barcodes the calls were already Seurat's, cell for cell (7 doublets with
  `clara`, 4 with `kmeans`). For a hashtag with no reads across a cluster of
  real cells, `multiseq_demux` gives the same calls as Seurat's `MULTIseqDemux`.

- **vst's `variance` is two-pass, as Seurat's is.** `SparseRowMeanVarLegacy` sums
  squared deviations of the non-zeros and adds `(ncells - nnz) * mean^2`; truecell
  used `E[x^2] - E[x]^2`, which cancelled to 1.6e-11 on pbmc3k and loses about
  twelve digits on a gene near 1e6 counts. It now agrees with R to 2.9e-16, and
  the dense and sparse paths both use the two-pass form.
- **BREAKING: `dot_plot` colours each dot with Seurat's average (#208).** The
  colour was the mean of the log-normalised values; Seurat's `DotPlot` averages
  `expm1` of them and takes `log1p` of that mean, before z-scoring across the
  groups. With `scale=False` truecell took a second logarithm (1.53 where
  Seurat gives 3.99 in the issue's example). With `scale=True` the colour bar
  was fixed at `col_min` / `col_max`, which only clip; it now spans every
  finite value computed, the dots `dot_min` hides included, as ggplot's does.
  A value that is not finite (R's too: `expm1` of a count total overflows) or a
  feature equal in every group, whose z-score R gives as NaN, is drawn grey, as
  ggplot draws it. With one group the values are left unscaled with Seurat's
  warning, where they were NaN. Seurat's `DotPlot` reads only `data`; with
  another `layer` the values are averaged as they are. Checked against Seurat
  6.0.1's `DotPlot()$data` and colour limits
  (`tests/data/make_dot_plot_reference.R`). The PBMC 3k marker dot plot is
  redrawn.
- **BREAKING: `feature_plot`'s colour scale starts at the feature's minimum
  (#209).** It started at 0 whatever the values, so a module score, a residual
  or a PC drew every cell at or below 0 in the same grey (53 % of the cells for
  the issue's score), and `nFeature_RNA`'s scale spent its lower part on values
  no cell had. Left out, `min_cutoff` is now the feature's minimum, as in
  Seurat's `FeaturePlot`, and a cutoff beyond the data no longer stretches the
  scale: Seurat clips to the cutoffs and spans what is left. Genes in `data`
  that some cells do not express have a minimum of 0 and draw as before; a
  gene every cell expresses (TMSB4X on PBMC 3k) now starts at its lowest
  value, and so does a gene in `scale.data`. When the cutoffs leave the scale
  no range, the fallback is the feature's own range, not 0 to its maximum.
  Also as in Seurat: a NaN or infinite value is drawn dark grey and left out
  of the scale, where one such cell would have blanked the panel; a feature
  with one value in every cell gets Seurat's warning and is drawn in the
  middle of the scale (#306 extends this to 0, below); and a quantile cutoff
  of a feature with no value above 0, which R gives as `NA`, clips nothing,
  where 0 stood in for it. Checked against the limits of Seurat 6.0.1's colour
  scale (`tests/data/make_feature_plot_reference.R`).
- **BREAKING: `feature_plot` draws a feature that is 0 in every cell in the
  middle colour of its scale, as Seurat does (#306).** It drew every cell light
  grey, the bottom of the scale. Seurat's `FeaturePlot` first gives a constant
  0 a one-colour grey scale, but its default `keep.scale = "feature"` replaces
  that with the whole gradient over limits (0, 0), and ggplot draws a value on
  a scale with no range in its middle, as it does for any other constant. A
  gene no cell expresses is such a feature. With `split_by`, a panel whose
  cells are all 0 is still grey when other panels have higher values, as in
  Seurat. Checked against the colours of Seurat 6.0.1's plots
  (`tests/data/make_feature_plot_reference.R`, which now records them).
- **BREAKING: `image_feature_plot` and `spatial_feature_plot` start the colour
  scale at the feature's minimum, and take `min_cutoff` / `max_cutoff` (#278).**
  Both started it at 0, so a module score, a residual or a PC drew every cell or
  spot at or below 0 in one colour, and `nFeature_Spatial`'s scale spent its lower
  part on values no spot has. The values are now clipped to the cutoffs, a number
  or a quantile such as `"q05"`, and the limits are those of Seurat's own spatial
  functions, which differ from `FeaturePlot`'s. A gene in `data` that some cells
  do not express, drawn on a single image, looks as before. Checked against the
  limits and colours of Seurat 6.0.1's plots
  (`tests/data/make_spatial_feature_plot_reference.R`).
  - `image_feature_plot`: each image has the range of its own cells, as in
    `ImageFeaturePlot`. The images shared one scale.
  - `spatial_feature_plot`: each panel runs from its own spots' minimum to the
    maximum of all the spots drawn, as in `SpatialFeaturePlot`.
  - Each panel has its own colour bar, since the limits can differ.
  - An image whose cells have one value gets Seurat's warning from
    `image_feature_plot`, and is drawn in the bottom colour for a 0 and in the
    middle one otherwise (Seurat misses this when another cell of the image has no
    value; truecell does not). `spatial_feature_plot` draws a feature with one value in
    the middle colour, 0 included, and warns only when the cutoffs are the cause,
    where Seurat says nothing.
  - A NaN is left out by `image_feature_plot`, now with Seurat's warning, and drawn
    dark grey by `spatial_feature_plot`, which left it out. With a NaN on one of
    several images Seurat's `SpatialFeaturePlot` loses the shared maximum;
    truecell keeps it.
- **BREAKING: `find_spatially_variable_features` scores one image and ranks by the
  size of Moran's I (#206).** Without `image` it put the coordinates of every image
  in one frame, so cells of different sections became neighbours and the scores
  changed with where the second section lay. It now takes the assay's first image,
  as Seurat does; call it once per image for the others. A list of images is still
  pooled, for fields of view that share one coordinate frame. Genes were ranked by
  signed I, which put a gene alternating between neighbouring cells, a strongly
  negative I, last. They are now in order of `|I|`, which is Seurat's order for
  every gene at the smallest p-value its permutations can give (227 of 248 on
  2,000 Xenium cells). `moransi_rank` and `markvariogram_rank` run from 1 to the
  number of genes, as Seurat's do; ties shared a rank. The I values are unchanged.
  Checked against Seurat 6.0.1 on two sections with a checkerboard gene
  (`tests/data/make_svf_ranking_reference.R`).
- **BREAKING: `find_spatially_variable_features` defaults to the mark variogram, and
  the mark variogram is now Seurat's (#282).** Seurat's `selection.method` resolves
  to `"markvariogram"`; truecell's `method` defaulted to `"moransi"`. Pass
  `method="moransi"` for the previous default. truecell's variogram was another
  estimator, read at another distance: on 2,000 Xenium cells it shared 4 of Seurat's
  top 10 genes (Spearman 0.77). It is now the translation-corrected curve of
  `spatstat`'s `markvario` that Seurat reads, within 1.1e-11 there and 2e-9 on the
  Visium mouse brain, with every gene at Seurat's rank. The full 36,602-cell slide
  takes 3 s. Checked against Seurat 6.0.1
  (`tests/data/make_markvariogram_reference.R`).
  - `r_metric` is in the units of the coordinates, as `r.metric` is, not in
    nearest-neighbour spacings. For cells five spacings apart, pass five times the
    spacing. Beyond the largest distance the curve covers it warns and reads the
    curve's end, where Seurat does so without a word.
  - `bandwidth` is the standard deviation of the kernel, in the same units, and
    defaults to R's rule. It was the half-width of a band, in spacings.
  - `weights="knn"` without `method="moransi"` raises, so that a call written for
    Moran's I does not get another statistic.
- **BREAKING: `build_niche_assay` builds and clusters Seurat's niche assay (#207).** It
  left the cell itself out of its neighbourhood and clustered unscaled proportions
  from 10 starts. On the Xenium tutorial's 36,419 cells its niches had an adjusted Rand
  index of 0.45 with Seurat's; now it is 0.9991, about as close as two R runs
  with different seeds. Checked against Seurat 6.0.1
  (`tests/data/make_niche_reference.R`), and the tutorial's R script now calls
  `BuildNicheAssay` itself. As in Seurat:
  - `k` counts the cell itself. The counts are scaled per group, and k-means runs on
    the scaled values from 30 starts. The assay holds `counts`, `data` and `scale.data`.
  - The niches are whole numbers from 1, not `"niche_1"`. `cluster_name` names their
    column. `nCount_<assay>` and `nFeature_<assay>` are added too.
  - The new assay becomes the active one. Set `obj.active_assay` back before reading a
    gene without `assay=`.
  - A cell without a label is counted in no group; it was a group named `"nan"`. The
    groups follow a categorical's order, and numbers their value.
  - An image with fewer than `k` cells uses all but one, with a warning; it was skipped.
    More niches than distinct neighbourhoods raises.
- **`subset` drops an image that none of the kept cells is on (#206)**, as Seurat's
  does. It stayed in the object with no cells.
- **BREAKING: `do_heatmap` leaves out genes the layer does not hold, and clips
  by layer (#210).** A gene not in `scale.data`, such as one outside the
  variable features (CD3E on PBMC 3k when only those are scaled), was drawn as
  a row of zeros, which reads as "not expressed". It is now left out with
  Seurat's warning naming it, and if no gene is left `do_heatmap` raises
  `ValueError`, as `DoHeatmap` stops. Every
  layer was clipped at 2.5; now `scale.data` is clipped at 2.5 and any other
  layer at 6, Seurat's defaults, with the new `disp_min` and `disp_max` to set
  them. The colour scale spans the clipped values, as Seurat's does, where it
  was fixed at -2.5 to 2.5: on the PBMC 3k marker heatmap it now runs from
  about -0.7 to 2.5, so most cells are blue where they were near white, as
  they are purple in Seurat's. With `disp_min` above `disp_max` every value
  becomes `disp_min`, as Seurat's `MinMax` leaves it. The colour bar reads
  "Expression" on every layer, as Seurat's does; it read "Scaled expression" on
  `scale.data`. A gene listed twice is drawn once, and within a
  group the cells keep their order in the object, as in Seurat. Checked against
  Seurat 6.0.1's `DoHeatmap` (`tests/data/make_do_heatmap_reference.R`). The
  three marker heatmaps of the PBMC 3k and 8k tutorials are redrawn.
- **`generics.loadings` and `generics.stdev` work on the object (#196).** They
  raised `NotImplementedError` on a `Truecell`, although `generics.embeddings`
  took the object and a reduction name. All three now take the object as
  Seurat's `Embeddings`, `Loadings` and `Stdev` do, with the reduction
  defaulting to `"pca"`; `loadings` passes `projected=` through. A reduction the
  object lacks raises a `KeyError` naming the ones it has, from all three.
- **`dim_heatmap(cells=1, balanced=True)` showed no cells.** It switched balancing
  off only when the reduction had one cell, where Seurat's `Top` checks that one
  item was asked for, so `round(1 / 2) = 0` cells were taken from each end. It now
  shares `top_cells`'s selection.
- **BREAKING: `find_integration_anchors` scales every object on the anchor
  features, as Seurat's `FindIntegrationAnchors` does** (#174). It kept only the
  anchor features every object already had in `scale.data`, and said nothing.
  After the usual per-object steps each object has scaled only its own
  variable features, so most were lost. On PBMC 3k's 2,638 cells in three
  thirds (cells 1-880, 881-1,760 and 1,761-2,638), each scaled on its own
  2,000 variable features, 293 of the 2,000 anchor features were used, and
  404 of Seurat's 4,846 anchors (8.3 %) were found, with Seurat on exact
  neighbours (`nn.method = "rann"`) and an exact SVD. Now all 4,846 are, with
  scores within 1e-15. Now:
  - `scale=True`, the new default, scales each object's `data` on the anchor
    features as `scale_data` would (centred, divided by the SD, clipped above
    at 10), whatever its `scale.data` holds. The objects are not changed.
    This holds for v3 assays too, which kept their `scale.data` features
    even when asked for `data`.
  - `scale=False` builds the anchors from `layer` as it is, on v3 and v5
    assays alike (#233, fixed with #197), for objects already
    scaled on the anchor features. Each pair now runs on the anchor features
    both of its objects hold there, as Seurat's `RunCCA` does, where it ran
    on those every object holds; a warning names the features some pair
    leaves out (Seurat warns only when fewer than 10 % of them, or fewer than
    50, are left, without naming them). The anchor set keeps every anchor
    feature, as Seurat's `anchor.features` does, so `integrate_data`
    integrates all of them.
  - An anchor feature that some object does not have at all is left out of
    the anchors and of `anchor_features`, with a warning. Seurat leaves it
    out of the anchors without one and keeps the name in `anchor.features`.
    A name given twice counts once, as in Seurat's `CheckFeatures`.
  - An SCTransform assay is refused with `scale=True`. Seurat integrates SCT
    objects with `normalization.method = "SCT"` (`PrepSCTIntegration`, then
    the anchors and their filter on the Pearson residuals), which truecell
    does not offer. `scale=False` runs on one, but is not that route: its
    anchor filter reads `data`.
  - `integrate_layers` passes `scale=False`, as Seurat's `CCAIntegration` and
    `RPCAIntegration` do. With `method="rpca"` it now scales each batch on the
    anchor features, as `RPCAIntegration` does, where it scaled each on the
    object's variable features and lost the other anchor features. Results
    change only where the anchor features are not all variable features, or
    batches hold different features in `scale.data`: on PBMC 3k in three
    thirds the corrected embeddings are bit-identical to before, for cca and
    rpca. The warning about features some batch has not scaled (cca only now)
    says to scale the object on them, and every warning from inside points at
    the caller's line (passing `scale=True` there is an error, as in R).

  `tests/test_integration_anchors_vs_seurat.py` compares the anchors on three
  planted batches that each scaled only their own 100 variable features (58 of
  the 150 integration features are in every batch's `scale.data`), with batch
  a as the reference, against Seurat 6.0.1 with exact neighbours and an exact
  SVD in `RunCCA`, and with rare genes that reach the clip at 10. Four runs,
  each on v5 and on v3 assays: `scale = TRUE` with 20 dimensions and the
  anchor filter (1,919 anchors) and with 10 dimensions and no filter (1,865),
  and `scale = FALSE` likewise (1,863 and 1,807). Every run gives Seurat's
  anchor features and anchors, with scores within 1e-7. Before, the scaled
  runs used 58 features and found about 6 % of Seurat's anchors.
- **BREAKING: a missing layer stops instead of another one being used (#197, #233).**
  Each case below is now a `ValueError` that names the function, the layer,
  what the assay has, and what makes the layer (a split layer such as
  `counts.x` is named too, with how to join it):
  - `find_variable_features(selection_method="vst")` with no `counts` on a v5
    assay ran on `data`. On PBMC 3k only 700 of 2,000 genes matched the counts
    run. Seurat warns and selects nothing there. Split counts are read part by part
    (#191). On a v3 assay Seurat's vst warns ("count slot is empty; will
    use data slot instead") and uses `data`, and truecell now does the same.
    `dispersion` and `mean.var.plot` with no `data` ran on `counts`.
  - `run_pca`, `run_ica`, `run_spca` and `jack_straw` with no `scale.data`
    centred `data` and reduced that. Seurat's `RunPCA`, `RunICA` and `RunSPCA`
    stop ("Please run ScaleData and retry"). On a v3 assay they also ignored
    `layer=` and read `scale_data` whenever it existed, so
    `run_pca(layer="data", features=...)` kept only the scaled ones and
    `find_integration_anchors(scale=False, layer="data")` read `scale.data`
    (#233). They now read the layer named, as on v5. Seurat's v3 `RunPCA` has no
    `layer` argument and always reads `scale.data`, so on v3 this is truecell's
    choice, the same as its v5 behaviour.
  - `do_heatmap` and `dim_heatmap` with no `scale.data`, and any plot given a
    `layer=` the assay lacks, drew another layer. That included
    `vln_plot(layer="counts")` on split counts, which drew `data` (now the counts, #191).
  - `leverage_score` and `sketch_data` with no `data`, or given a `layer=` the
    assay lacks, scored the cells on another layer.

  A plot with no `layer=` reads `data`; what each does when there is none is under
  #289, above. `dot_plot`'s `layer` now
  defaults to `None` for this reason: Seurat's `DotPlot` has no `layer`
  argument. `layer="scale_data"`, the v3 slot's spelling, now also works on v5
  assays. Scripts that relied on a fallback must call `scale_data`,
  `normalize_data` or `join_layers` first, or pass `layer=` to name the layer
  they mean.
- **Duplicate feature names are now made unique the way R's `make.unique` does.**
  `read_10x` gave the second `DUP` in `["DUP", "DUP", "DUP.1"]` the name `DUP.1`, so
  two features shared a name; R gives `DUP.2`, skipping a name already taken. The
  bundled datasets and the Xenium and Visium loaders use the same helper; none of
  the seven cached datasets has such a collision, and each reads byte-identical
  counts, names and barcodes before and after, so no tutorial number moves.
- **BREAKING: `run_ica`'s loadings are Seurat's (#199).** They were
  scikit-learn's `components_`, the unmixing matrix, where Seurat's `RunICA`
  stores the scaled data times the cell embeddings. On PBMC 3k (10 components,
  paired with Seurat's) the old loadings correlated with Seurat's at 0.53 to
  0.996 and were tens of thousands of times smaller; they now correlate at
  0.997 or better, at the same scale. The embeddings were already Seurat's and
  do not change. What reads ICA loadings changes with them:
  - genes ranked by a loading (`viz_dim_loadings`, `dim_heatmap(reduction="ica")`,
    `top_features`, `generics.loadings`) are now Seurat's;
  - projecting through an ICA reduction (`project_data(reduction="ica")`,
    `project_umap` or `map_query` with an ICA reference) gives Seurat's
    `ProjectCellEmbeddings` result, which no longer reproduces the ICA scores
    of the reference's own cells;
  - `jack_straw(reduction="ica")` is refused since #438, above: its scores mean nothing for
    an ICA, in either tool.
- **`tools/compare_defaults.py` decodes R's string escapes.** It compared `ReadMtx`'s
  deparsed `"\t"` (a backslash and a `t`) with a tab, and called them different.

- **BREAKING: `orig.ident` and the starting identities come from the cell
  names, as `CreateSeuratObject` sets them (#187, #253).** Every cell got the
  project name. Now `create_truecell_object` takes field `names_field` (default
  1) of each cell name split on `names_delim` (default `"_"`, a regular
  expression), so cells `S1_AAAC` and `S2_AAAC` are `S1` and `S2`. As
  SeuratObject 5.4.0's `CreateSeuratObject` does, it falls back to the project
  name when a name lacks the field (with Seurat's warning), or when the fields
  give more than 100 values, none, or one per cell. Plain 10x barcodes such as
  PBMC 3k's give one per cell, so they keep the project name. Names like
  `cell_0` give `cell`, as in Seurat. Generated names (no `cell_names`) keep the
  project. A `meta_data` column called `orig.ident` replaces the column but not
  the identities, as `AddMetaData` does after `Idents<-`. Checked against Seurat
  on 18 sets of names (`tests/data/make_orig_ident_reference.R`) and on 600
  random ones. Levels sort by code point, as R's C locale does. Objects read
  from several 10x directories (`read_10x({"A": ..., "B": ...})`) now start
  with identities `A` and `B`, as with Seurat's `Read10X`; no tutorial number
  moves.
  `aggregate_expression` and `average_expression` with `return_object=True`
  now set their object as Seurat's `PseudobulkExpression` does: the identities
  and `orig.ident` are the group labels (`orig.ident` is the identity field
  when `group_by` includes the identities), and the project is `"Aggregate"` or
  `"Average"`. Every pseudo-cell had the source object's project before.
- **`project_data` returned plain strings for a categorical label.** Seurat 6.0.0
  keeps the source's factor, with its levels in their order, unused levels included,
  and `ordered`. A categorical column now comes back categorical; a string column
  stays a string. The vote itself is unchanged.
- **BREAKING: `sctransform` centres its residuals, as Seurat's `SCTransform`
  does (#184).** `scale.data` held each gene's clipped residuals uncentred unless
  `vars_to_regress` was given, and `run_pca` does not centre, so the gene means
  became an extra principal component. On PBMC 3k with no covariates the largest
  gene mean was 1.52 (Seurat's is 9e-15). PC 4's loadings correlated 0.92 with
  Seurat's, and PCs 5 to 11's loadings only 0.08 to 0.39. Now the residuals are
  clipped and then centred, as `do.center = TRUE` does, so a stored value can
  pass the clip by its gene's mean, as in Seurat (on PBMC 3k, 5,025 values in
  truecell and 5,315 in Seurat). PCs 1 to 10 now match Seurat's at 0.994 or
  better, loadings and embeddings alike, for v2 and v1. The new
  `do_center=False` (Seurat's `do.center`) gives the old values back. With
  `vars_to_regress` the regression already centred, so those results, the
  SCTransform tutorial's included, do not move. The benchmark's `pca_on_sct`
  anchor, which runs with no covariates, moves from 14.34 to 14.20 (Seurat
  14.22).
- **`find_markers` tests the cells it was asked for on an assay only some cells
  have (#189).** It took column positions from the object's cell list, so on an
  assay that covers only part of the object it compared other cells, or stopped
  with an `IndexError`. `merge` now keeps such assays, a protein assay only one
  object has for example, so a p-value could depend on the merge order, and a
  group with no cells in the assay could get a full table. Cells are now found by
  name in the layer read, whichever test is used; `wilcox` and `t` on such a merge
  are checked against Seurat 6.0.1. A group with no cells in the assay raises
  `ValueError`, where Seurat stops too, and `find_all_markers` leaves that cluster
  out with a warning. A layer that lacks some of the cells compared raises, and so
  does an assay whose cell names are not the object's, such as one made without
  `cell_names`, which used to be read by position. On such a merge with v3
  assays, `subset` keeps the cells and features each assay has, as it does for
  v5, and an object split or subset until an assay has no cells merges again.
- **`do_heatmap` and `calc_perturb_sig` read the cells they name on such an assay
  (#189).** `do_heatmap` took positions from the object's cell list, so it drew
  other cells' values, or stopped with an `IndexError`. It now draws the assay's
  cells by default, as Seurat's `DoHeatmap` does, finds `cells` by name, and
  raises for a cell the layer lacks, where Seurat stops too. `calc_perturb_sig`
  read the reduction at the positions of the assay's cells, so it found
  neighbours at other cells' places. It now finds each cell by name in the layer
  and the reduction, and, as `CalcPerturbSig` does, stops when either lacks one
  of the object's cells; on the object cut down to the assay's cells it gives
  Seurat's signature. It also stops when the `split_by` column has no value for
  some cells, as Seurat does, where those cells got a signature of 0. Ordinary
  objects draw and compute as before.
- **`run_pca`, `run_ica`, `run_spca` and `glm_pca` run on an assay only some cells
  have (#295).** They named the reduction's rows with the object's cells, so on
  such an assay, which `merge` keeps, they stopped with "cell_names length 105 !=
  cell_embeddings rows 80". The rows are now the cells of the layer they ran on,
  as Seurat's `RunPCA` names them. On a merge of 25 cells without a protein assay
  and 80 with one, the PCA of the protein assay is Seurat 6.0.1's, over the same
  80 cells, for v5 and v3 assays. `run_spca` reads the graph by cell name, where
  Seurat multiplies by position and so pairs a graph stored in another order with
  the wrong cells; a graph over other cells stops, as Seurat stops when the sizes
  differ. Reductions over every cell, in the object's order, give the same results
  as before. One over some of the cells is now read by cell name where it was read
  by position:
  - `subset` keeps a reduction over the requested cells it has, and drops one left
    with none, as Seurat does (a request for no cells raises since #261, above). It raised.
  - `fetch_data` gives NaN to a cell the reduction lacks, as Seurat's `FetchData`
    gives NA. Seurat then drops the rows that are NA throughout; `fetch_data` keeps
    them. A reduction in another order gave other cells' coordinates.
  - `as_anndata` gives each cell its own row of `obsm`, NaN where the reduction
    lacks it. A reduction in another order gave other cells' rows, and one over
    some of the cells stopped with anndata's shape error.
  - `dim_heatmap` finds the cells it ranks in the layer by name, and stops for a
    cell the layer lacks.
  - `find_neighbors`, `run_umap`, `run_tsne`, `run_harmony`,
    `find_multi_modal_neighbors`, `dim_plot` and `feature_plot` pair a reduction's
    rows with the object's cells by position. They now stop when it holds only
    some of the object's cells, or the object's in another order, and say to cut
    the object down to the reduction's cells first; a reduction with cells the
    object does not have stops them too. On a reduction in another order all seven
    ran and gave cells other cells' neighbours, coordinates or colours, and
    `find_neighbors` and `feature_plot` ran on one over some of the cells too.
    Seurat's `FindNeighbors` and `RunUMAP` run on the reduction's cells (its `RunTSNE`
    stops). Since #291, above, all seven read the reduction by cell name, and
    `find_neighbors`, `run_umap` and `run_harmony` run on its cells.
- **`aggregate_expression`, `average_expression`, the expression plots,
  `add_module_score` and `fetch_data` read an assay only some cells have (#304).**
  They read the assay's columns as the object's cells, so on such an assay, which
  `merge` keeps, they stopped: `aggregate_expression` and `average_expression`
  with a matmul dimension mismatch, `vln_plot`, `ridge_plot`, `dot_plot` and
  `feature_scatter` with an `IndexError`, `feature_plot` with a broadcast error,
  `add_module_score` with a length mismatch, and `fetch_data` with a cell "not in
  list" (v5) or "not in layer" (v3). Each now finds the cells in the layer
  by name, as `find_markers` does. An assay whose layers hold every cell, named
  and ordered as the object's, gives the same results as before, and stops where
  it stopped before: a NaN in a metadata column is read as it was, so
  `dot_plot` still gives its group a NaN average (Seurat's `DotPlot` stops
  there), `feature_scatter` still keeps its group in the legend (Seurat's
  `FeatureScatter` does when the other feature has a value, and leaves out a
  cell that is NA in both), and `vln_plot` and `ridge_plot` leave the cell out, with a
  warning (#446, above). One whose cells are not named as
  the object's, such as one made without `cell_names`, now stops in each of
  these functions ("No cell of assay ... is in the object"), as it does in
  `find_markers`; one that held every cell was read by position before. On a
  merge of 25 cells without a protein assay and 80 with one, the sums, the
  averages, the dot-plot numbers, the groups drawn, the cells given NaN and the
  values fetched are Seurat 6.0.1's, for v5 and v3 assays and both merge orders:
  - `aggregate_expression` and `average_expression` sum or average the assay's
    cells, and a group with none of them has no column, as in Seurat's
    `AggregateExpression` and `AverageExpression`. With several assays each frame
    has its own groups. With `return_object=True` an assay with fewer groups is
    kept over its groups, the object is built from an assay with every group, and
    the active assay stays active, as Seurat keeps it. A v5 layer that holds
    only some of the assay's cells is summed over its cells, and
    `average_expression` divides by the group's cells in the assay, as Seurat's
    `AverageExpression` does.
  - `vln_plot`, `ridge_plot` and `dot_plot` draw the assay's cells and leave out a
    group with none of them, as Seurat's plots do; `dot_plot`'s averages, percents
    and scaled colours are Seurat's. `feature_plot` draws the other cells in its NaN
    grey, as Seurat draws NA. `feature_scatter` leaves out a cell with no value of
    either feature when it colours by identity, as Seurat's `FetchData` does, and
    keeps it (undrawn) in the legend when it colours by a metadata column or one
    feature is one.
  - On a v5 layer that holds only some of the assay's cells, `vln_plot` and
    `ridge_plot` draw the layer's cells, and `dot_plot` stops when the other cells
    have no value of any feature asked for, as Seurat's `DotPlot` stops
    ("replacement has 10 rows, data has 6"); with a metadata column among the
    features it draws, and a group with a cell the layer lacks gets a NaN
    average, that cell counting as not expressing, as in Seurat.
  - `add_module_score` scores the assay's cells and gives the others NaN, as
    Seurat gives NA. `cell_cycle_scoring` stops before scoring, with the object
    unchanged, where Seurat's `CellCycleScoring` stops on the NA scores ("missing
    value where TRUE/FALSE needed").
  - `fetch_data` gives a feature NaN in a cell the active assay lacks. Seurat then
    drops the rows that are NA throughout; `fetch_data` keeps them, as it does for
    a reduction. When none of the cells asked for has the active assay, it stops
    with Seurat's "None of the cells requested found in this assay" rather than
    give every cell NaN; metadata alone is still fetched for those cells.
- **`prep_sct_find_markers` skipped when it should not, and `subset` left the SCT
  models stale.** The skip rule was Seurat 5.5.1's: it skipped whenever every stored
  depth was above the observed minimum, which is the state after a subset removes the
  shallowest cells, so the counts stayed corrected to a depth no cell had any more.
  Seurat 6.0 skips only when every stored depth equals the minimum. Separately,
  `Assay5.subset` copied each model's cell table whole, so a subset could never
  lower the observed minimum; it now trims the table to the cells that remain and
  drops a model left with none, as `subset.SCTAssay` does. This and the categorical labels
  of `project_data`, above, were found by measuring Seurat's own 5.6 and 6.0 fixes one at a
  time in R, then against truecell (the full list is in `docs/fidelity.md`).
- **The sdist carried files its include list did not mean to.** The patterns
  matched at any depth, so `README.md` also took `docs/tutorials/README.md`, the
  tutorial benchmark README and the logo README, `truecell/` took the
  `.claude/skills/truecell/` files, and `CHANGELOG.md` and `ROADMAP.md` took their
  `docs/` symlinks: 9 entries, 166 KB. Each pattern is now anchored to the
  project root. The wheel is unchanged.
  - The sdist check now allows only the files the include list names, symlinks
    included, and fails on anything else by name. Its old check, for
    `tutorials/...` and figure folders, missed tutorial files outside the figure
    folders: they reach the sdist through the `docs/tutorials` symlink, as
    `docs/tutorials/...`, never as `tutorials/...`.
- **BREAKING: `find_markers` takes its fold change and percentages as Seurat's
  `FindMarkers` does (#176).** `avg_log2FC`, `pct.1` and `pct.2` came from the
  layer tested, always un-logged with `expm1`, and the `logfc_threshold`
  pre-filter ran on that value. Seurat takes all three from `fc.slot`, `data` by
  default, whichever layer it tests, and averages each group as the recorded
  `NormalizeData` method says. On CLR protein data the fold change was off by up
  to 1.28 and the gene set differed (63 genes where Seurat returns 58);
  `layer="counts"` gave fold changes up to 92 off; `layer="scale.data"` tested
  27 of Seurat's 68 genes. Now, against Seurat 6.0.1 on the transfer bundle,
  nine `FindMarkers` runs and two `FindAllMarkers` runs give Seurat's genes,
  fold changes (to 1e-9) and percentages exactly
  (`tests/test_markers_fold_change_vs_seurat.py`):
  - The new `fc_layer` (Seurat's `fc.slot`, default `"data"`) names the layer
    the fold change and percentages come from, in `find_markers`,
    `find_all_markers` and `find_conserved_markers`. From `scale.data` the
    column is `avg_diff`: the difference of the two means for log-normalised
    data; for CLR or RC data Seurat averages `scale.data` by the CLR/RC rule
    below, and so does truecell.
  - The mean follows `FoldChange`'s rule: log-normalised data is un-logged
    before summing; CLR and RC data, and `counts`, are summed as they are. The
    method is read from the latest `normalize_data` on the assay.
  - `negbinom`, `poisson` and `deseq2` test `counts` whatever `layer` says. They
    read counts already, but in the asked layer's row order, so with
    `layer="scale.data"` they tested other genes than they reported.
  - `p_val_adj` multiplies by the number of genes in the layer tested. For the
    count-based tests asked on `layer="scale.data"` that is the 90 genes of
    `counts`, which they test, where it was the 70 of `scale.data`.
  - `deseq2` with `only_pos=True` fits only the genes whose fold change is at
    least 0, the genes Seurat's filter leaves it (the filter runs at threshold 0
    for DESeq2). It fitted every gene, which changed DESeq2's size factors and
    dispersions: its p-values were a median 47 orders of magnitude from
    Seurat's, and are now a median 0.1 % (pydeseq2 is not R's DESeq2). This
    changes results on log-normalised data at the default layer too.
  - A NaN fold change never passes `logfc_threshold`, even at 0; Seurat's
    `abs(fc) >= threshold` drops it too.
  - Genes that pass the filters but are not in the layer tested are left out with
    a warning; Seurat stops with "subscript out of bounds". `test_use="roc"` with
    `fc_layer="scale.data"` is refused, since both would be named `avg_diff`.
    `find_all_markers` and `find_conserved_markers` check these arguments
    once, up front, so a bad one raises rather than every cluster or level
    being left out with a warning.
  - `find_all_markers(layer="scale.data")` tests the genes that layer holds and,
    for `wilcox`, runs no fold-change filter, as Seurat 6.0.1's
    `FindAllMarkers` does through presto. With `logfc_threshold=1` that is
    Seurat's 162 rows, where truecell returned 28.
  - Every other call on log-normalised data at the default layer is unchanged.
  The same runs found three differences: the negative-binomial p-values differed
  from Seurat's `glm.nb` on rare genes (#235, since fixed: see above); Wilcoxon p-values followed base
  R's `wilcox.test` where Seurat uses presto, up to 0.36 % apart where values
  tie (#236, since fixed: see above); and RC normalisation rounded differently
  from Seurat's, which moved tied Wilcoxon p-values by up to 0.72 % (#237, since
  fixed: see above).
  `max_cells_per_ident` still subsampled before the fold change and the
  percentages, where Seurat subsamples only for the test (#177, since fixed: see above).

- **BREAKING: `run_umap(graph=...)` is fixed by `seed` (#200).** On a graph with
  more components than twice `n_components` (five or more for a 2-D layout),
  umap-learn places the components from their centroids in the data it is
  given; truecell gave it none, so it guessed them with numpy's global random
  state, and two runs with the same `seed` differed. The graph is now passed as
  the data, with `run_umap`'s `metric`, as Seurat's `RunUMAP.Graph` does, and
  numpy's global state is left alone. Seurat 6.0.1's `RunUMAP.Graph` does not
  run on umap-learn 0.5.12 as shipped; with its two stale arguments fixed and
  Seurat's epochs, it lays out a nine-component graph exactly as these inputs
  do (with no data the components landed 5 to 11 away). A 2-D layout of a
  graph with four components or fewer, as umap-learn counts them (isolated
  cells included), is unchanged; the CBMC tutorial's `wsnn` has two. `metric`
  now matters in graph mode, as in Seurat: one umap-learn cannot compute on
  the component centroids, such as `"correlation"` with isolated cells or
  `"mahalanobis"`, raises where it used to be ignored.
- **`run_umap(graph=...)` passes the graph as given as UMAP's data (#307).** The
  data was the symmetrized graph, `max(G, Gᵀ)`. Seurat 6.0.1's `RunUMAP.Graph`
  zeroes the diagonal and passes the graph with no symmetrization
  (`diag(object) <- 0; data <- object`), and so does `run_umap` now. The data is
  used only to place the components of a graph with more than twice
  `n_components` of them, from their centroids. With the default `cosine` metric
  nothing changes, because those centroids are all at distance 1 from each
  other; on a symmetric graph, such as an SNN graph or `wsnn`, nothing changes
  either. On an asymmetric graph, such as a kNN graph, with another metric the
  layout moves: on nine asymmetric 40-cell blocks with `metric="euclidean"`,
  Seurat's `RunUMAP.Graph` code through reticulate (with the two argument fixes
  umap-learn 0.5.12 needs, 200 epochs, and the graph laid out symmetrized as `run_umap` did
  until #274, under Changed) was up to 23.9 away from `run_umap` before and is
  now within 4e-15 after centring.

### Documentation

- **`docs/fidelity.md` has a table of the ported functions on three datasets (#450).** They were compared
  with Seurat 6.0.1 on three or more datasets, and the table gives the result and what differs.
  The guided tour's cell-cycle numbers and marker heatmap are those of this release.
- **Advice on five analysis choices, one of them corrected (#427).** The integration skill
  said query cells whose type the reference lacks get a low prediction score. They often
  score high, so the skill, the tutorials and `transfer_data` now say to check marker
  genes. New advice, also in the quickstart: try 30 PCs before deciding a cell type is
  absent; compare conditions between donors, one cell type at a time; which tests to use for
  groups of unequal depth or size; and filter barcodes before `multiseq_demux`.
- **`ROADMAP.md` holds the plan from 2.2.0.** `docs/parity.md` and
  `tools/seurat_parity.py` name milestones M1 to M6 after `ROADMAP.md`, which did not
  define them. Its first section now does: the fixes found in a review against
  Seurat 6.0.1 (issues #172 to #219), an audit of every ported function against R,
  what is left of M0, milestones M1 to M6 with the exports the parity table plans for
  each, Part B beyond Seurat (B0 to B4), project engineering, and which work can run
  at the same time. A table of lanes says which issues touch the same files. The
  count of planned exports reads 88, as in the parity table, not 99.
- **The guided tour's closing examples run (#294; part of #216).** The tour ends with a
  short example per topic, in Markdown cells that building the tour does not run.
  Four of the eight raised as written. Each now runs on a small synthetic object,
  given the steps its `# ...` line leaves to the reader.
  - Mixscape: `calc_perturb_sig(obj, assay="RNA", nt_cell_class="NT")`. The argument
    is `nt_class`, Seurat's `nt.cell.class`; the example now passes
    `labels="gene", nt_class="NT"`. Its comment adds the `"<gene> NP"` label
    `run_mixscape` writes.
  - Integration: `run_harmony(obj, group_by_vars="batch")` is now `group_by="batch"`,
    and both `integrate_layers` calls pass the `group_by` that CCA and RPCA need.
  - Spatial: `build_niche_assay(obj, fov="fov", ...)` is now `image="fov"`. The
    example normalises before `find_spatially_variable_features(layer="data")`, and
    says the cells are labelled before `build_niche_assay` groups by them.
  - Sketching: `sketch_data` returns the sketch, which the example dropped, and
    `project_data(obj)` lacked it. Now `sketch = sketch_data(...)`, then
    `project_data(obj, sketch, refdata="celltype")`.
- **Agreement figures from before later fixes (part of #216).** The tour, the README
  and the multimodal skill quoted 97.68 % agreement on Mixscape calls, a figure from
  before `GetMissingPerturb` was ported. All 20,729 THP-1 cells now get Seurat's call,
  as the Mixscape tutorial says. The tour also said Harmony, CCA and RPCA all reach
  batch mixing 0.991, above Seurat's 0.917. RPCA's is 0.915, and all three are within
  0.003 of Seurat's, as the README says.
- **Every Python example in the README, the docs, the skills and the tutorials is
  tested (#216).** `tests/test_doc_examples.py` runs each page's blocks in order on
  small synthetic data. Calls in the Scanpy, SpatialData, geopandas and shapely
  recipes, which need packages truecell does not install, have their arguments
  checked against the signatures instead, and so do the vignettes' blocks. The tour's
  code cells run on PBMC 3k in `tests/test_tutorial_smoke.py`, which CI's tutorial job
  selects. The examples that failed are corrected:
  - README: the object is created with its gene and cell names, and the DESeq2 example
    sets the identities it compares.
  - The workflow skill computed `percent.mt` with the human pattern and then
    overwrote it with the mouse one, which is 0 in every cell of human data.
  - The differential-expression and integration skills used `...` for values that
    have to be given, and the integration skill's RPCA example reused the name `obj`.
  - `docs/saving.md` used `truecell` without importing it.
- **Advice in the docs and skills that no longer held (#216).**
  - The skills said to rebind only for `subset`, `merge`, `sketch_data` and
    `integrate_data`. `rename_cells`, `diet_truecell`, `split_object` and an assay's
    `split_layers` and `join_layers` return new objects too; `rename_idents` and
    `stash_ident` work in place.
  - `docs/api/io.md` said the dataset loaders return a `Truecell` object. They return
    matrices and names, or a folder; a table says which.
  - The object-model reference said the integration functions need split layers.
    `integrate_layers` gives the same result on joined ones.
  - The differential-expression skill said that `max_cells_per_ident` changes the
    p-values only, which was not so until #177.
  - Counts of public names, generics, modules and tests are gone from the texts, and
    counts of lint and type errors from the comments in `pyproject.toml`.
  - The reference-mapping vignette gave two figures for `ref.pca` against Seurat 6.0.1.
    Both now read 1.1e-7, which its script prints. The share of query cells with the
    same reference type around them is 99.71 % (99.75 % against 5.5.1), and the three
    UMAP figures are rendered again: #236's rounding gives the UMAP another layout.
- **`docs/fidelity.md` lists the known differences from Seurat that are still open
  (#216)**, each with its issue. Its note on what the tutorials do not show named
  `ProjectData`'s factor levels, SCT re-correction, the PCA feature cap and the image
  orientation as unchecked; the table above it records all four as checked.
- **`seed` is documented as having no effect where it has none.**
  `find_neighbors`, `find_integration_anchors` and `find_multi_modal_neighbors`
  described `seed` as seeding their PCA or neighbour steps, but only handed it to
  helpers that ignore it: the PCA is an exact SVD and the neighbour searches are
  exact, so every seed gives the same result. Seurat 6.0.1's `FindNeighbors`,
  `FindIntegrationAnchors`, `FindTransferAnchors` and `FindMultiModalNeighbors` take
  no seed. The docstrings of these three and of `find_transfer_anchors` now say so,
  and that the argument is kept so calls passing it still run. Results do not change.
  `tools/find_dead_args.py` now follows a parameter into the helpers it is handed to,
  and reports one that only reaches helpers that never read it, naming them. (#214)

## [2.2.0] - 2026-12-06

Python 3.14 support, a corrected licence line, and two small fixes. Nothing here
changes a result on 3.12 or 3.13: the lock forks `harmonypy` by Python version, so
those two install exactly what they did in 2.1.0.

### Added

- **Python 3.14 is supported, and CI tests it.** The one thing in the way was
  `harmonypy`: 2.0.0 and earlier ship wheels through cp313 only, so a 3.14 install
  built it from source (BLAS and a CMake-fetched armadillo) or backtracked to 0.2.0
  and its torch/CUDA stack. 2.1.0 is the first release with cp314 wheels, and
  `truecell[integration]` now asks for it on 3.14 and later, keeping `>=0.0.9` below.
  `uv.lock` and `constraints.txt` carry both, so **3.12 and 3.13 install exactly what
  they did before.** Measured against 3.12 on the released lock: the suite gives the
  same counts (1850 passed, 30 skipped on 3.12, 3.13 and 3.14), all 16 tutorials run
  to the end and print the same numbers, and the 17 handoff files they rewrite are
  byte-identical. What does change is harmonypy itself: its correction is the same to
  float32 on one covariate (the ifnb scoreboard and its agreement with R are identical
  to four decimals), its UMAP-coloured figures in the integration tutorial lay out
  differently (about 10% of pixels), and it is about ten times faster per iteration.
  3.14 also gets harmonypy 2.0.2's fix for correcting more than one covariate; on a
  simulation with known batch shifts, 2.0.0 and 2.1.0 left the same residual error.

### Fixed

- **The README logo showed the wrong theme on GitHub.** The lockup was a
  `<picture>` switching on `prefers-color-scheme`, which is the *browser's*
  setting, not GitHub's theme, so a light GitHub page in a dark-preference
  browser got the cream-ink lockup on white. The README now uses one lockup on a
  cream card of its own (`truecell-lockup-card.svg`, generated by
  `tools/make_logo.py`), which reads the same on GitHub in either theme and on
  PyPI.
- **`show_versions()` kept the wrong end of a crash report.** When a probe died on a
  signal it kept the last 20 lines of the child's stderr, and from Python 3.14
  `faulthandler` appends a C stack of dozens of frames after the Python traceback. On
  3.15 the 20 lines were all C stack: the `Fatal Python error` header and the Python
  line that crashed were dropped. It now starts at the header.

### Changed

- **The licence names its copyright holders properly.** `LICENSE` read
  "Copyright (c) 2026 Shanika Amarasoma" only; it now reads "Shanika Amarasoma,
  Nuzla Ismail and the truecell contributors (Genomic AI)". The licence terms
  (MIT) are unchanged.
- **The `dev` extra needs twine 7 or later.** hatchling 1.33 writes core metadata 2.5,
  and the twine 6.2.0 the lock held rejected the 2.1.0 files at upload with
  "'2.5' is not a valid metadata version". Twine 7.0.0 accepts them. Only the
  lock's twine entry moved.

## [2.1.0] - 2026-12-05

Six defects found by running the package on a real 46,700-cell colon dataset
(#140–#145), and an install that holds still. Nothing here changes a result that
was correct before: each fix touches only the call it names. The one removal is of
sixteen `truecell.generics` names that raised for every object.

### Added

- **R's labelled PBMC 3k UMAP, `r_11_umap_labeled.png`.** `pbmc3k_verify.R` drew no
  UMAP, so there was no R panel from the same run to set beside Truecell's
  `11_umap_labeled.png`. It now draws one, for the Frontiers paper's Figure 3A/B.
  It uses the same title and size, and the cell types in Truecell's order,
  radix-sorted so the locale cannot reorder them: under `en_US.UTF-8`, R's default
  sort puts "Naive CD4 T" before "NK", which would have swapped two colours. The
  tutorial page keeps the published vignette's image on R's side, and the PBMC 3k
  comparison's numbers do not change.

- **`composition_test(sample_col=)` tests per-sample proportions (#144).** The Fisher
  test counts every cell as a replicate, so with thousands of cells nearly every
  difference is significant, including one that is only donor-to-donor variation. In a
  simulation with no condition effect (12 donors, 6 against 6, each with its own
  cell-type proportions) at least one cell type came out BH-significant in 35 of 40
  runs. The unit that replicates is the donor.
  - `sample_col` names the sample each cell came from. Each group's proportion in each
    sample is compared between the two levels with a two-sided Mann-Whitney test, BH
    adjusted across groups, as before. In the same simulation it reports a significant
    type in 1 of 40 runs, and it still finds a type that is three times as common in
    one condition in 10 of 10.
  - `prop_<level>` is then the mean of the per-sample proportions. `odds_ratio` and
    `chisq_p` are cell-level quantities and are not reported, and `df.attrs` carries
    `method`, `sample_col` and `n_samples`.
  - A sample in both levels is an error, and so is a level none of whose cells has a
    sample. A cell with no sample is left out. A design too small to reach significance,
    such as three samples against three, whose smallest possible p is 0.1, warns.
  - Without `sample_col` nothing changes except the docstring, which now says what the
    p-values assume, and `df.attrs['method']`.

- **`constraints.txt`: the exact versions a release was tested with, for pip.** The
  package keeps `>=` minimums, as the scientific Python libraries do, so a fresh
  install takes the newest numpy or pandas the day it ships. For an install that does
  not change, pass a release's file:
  `pip install "truecell[analysis]==X.Y.Z" -c https://raw.githubusercontent.com/GenomicAI/truecell/vX.Y.Z/constraints.txt`.
  It is `uv.lock` exported for the runtime extras. `tests/test_constraints.py` keeps it
  in step with the lock, and CI's wheel job installs with it, so the file users get
  is the file CI tests. Plain pip in a clean venv installs exactly the locked versions.
  Releases from 2.1.0 on carry one; 2.0.0 has none.

- **A CI job on the oldest versions the minimums allow.** "Lowest supported versions
  (3.12)" installs the oldest wheel of each runtime dependency that `pyproject.toml`
  permits and runs the suite, so the minimums are tested rather than assumed.

### Changed

- **The minimum versions are now ones that install and work.** Several were older
  than any release with Python 3.12 wheels, so no one could get them, and one that
  could be installed, statsmodels 0.14.0, crashes on numpy 2. They are now the oldest
  versions that install from wheels on 3.12 and pass the suite: numpy 2.0, scipy 1.13,
  pandas 2.2.2, statsmodels 0.14.2, scikit-learn 1.4.2, numba 0.60, umap-learn 0.5.6,
  python-igraph 0.11.2, leidenalg 0.10.2, matplotlib 3.9, scikit-misc 0.3.1 and anndata
  0.11. No locked version changed.

### Removed

- **Sixteen names from `truecell.generics`, none of which ever did anything (#142).**
  Each was declared with only the `NotImplementedError` fallback, so each raised for
  every type of object and no working code changes.
  - R's constructors `create_truecell_object`, `create_assay_object`, `create_fov`,
    `create_centroids` and `create_segmentation`. The top-level functions of the same
    names are the constructors. They take their input by keyword, which a dispatcher
    on the first positional argument cannot.
  - Nothing in the port is behind `as_segmentation`, `as_seurat`, `assay_class`,
    `default_dim_reduc`, `default_fov`, `hvf_info`, `keys`, `list_to_s4` and
    `s4_to_list`. The last two are R's S4 plumbing, and `HVFInfo()`'s table is the
    per-feature columns of `assay.meta_data`.
  - `check_matrix` and `match_cells` had only internal helpers behind the same names,
    and those do something other than R's `CheckMatrix` and `MatchCells`.
  - `docs/api/index.md` and `tests/test_docs.py` count the generics that are
    module-only: 65 became 54.

### Fixed

- **DESeq2's MAP dispersions no longer depend on the machine.** When L-BFGS-B fails on
  a gene, pydeseq2 falls back to a grid search but leaves the prior out, so the gene
  keeps its unshrunk gene-wise dispersion. DESeq2's fallback keeps the prior. Whether
  L-BFGS-B fails depends on floating point: on some x86 CI runners it failed for one
  gene of the DESeq2 reference fixture, whose MAP dispersion stayed at 0.0882 where
  DESeq2 gives 0.0818. That was the 0.0752 log difference the scheduled job reported,
  identical to 16 digits on every failing Monday. Genes whose MAP fit did not converge
  are now refitted with pydeseq2's own grid and the prior. Where every fit converges
  nothing changes: on this Mac, none of the 13,277 genes in the DE tutorial's DESeq2
  call needed it.

- **`show_versions(as_dict=True)` is plain JSON on scipy 1.13.** Once anything had read
  a Matrix Market file, scipy 1.13 reported its reader's version to threadpoolctl as a
  function, which the report copied.

- **The tests the scheduled fresh-dependency job failed are fixed.** Besides the DESeq2
  fit above, four anndata tests turned every warning into an error, and from pandas 3.1
  anndata 0.13.4 raised a deprecation warning inside itself. They now fail on any
  warning truecell raises and let through what anndata raises internally. Two ridge-plot
  layout tests relied on 8 x 5 inches being only just too small, which on matplotlib
  before 3.11.1 it was not; they use 6 x 3 and read truecell's own warning. On failure
  the DESeq2 test now reports each fitting step against R and the machine, and the
  scheduled job prints the CPU.

- **`as_anndata` no longer fails on an object from the standard workflow (#141).**
  `scale_data()` scales only the variable features unless it is given others, so
  `scale.data` has one row per variable feature, and AnnData rejects a layer that is
  not as wide as `var`. `as_anndata` raised a `ValueError` from inside AnnData on any
  object that had been through `normalize_data`, `find_variable_features` and
  `scale_data`, in either assay class.
  - A layer with fewer features than the assay is now left out, with a warning that
    names it and says how to keep it: `scale_data(obj, features=obj.feature_names())`
    before converting, which scales every feature and exports the layer as before.
  - It is left out rather than padded because `from_anndata` turns every layer back
    into an assay layer, and padded rows would read back as scaled values that never
    were.
  - No test had converted an object that had been scaled. `tests/test_anndata_compat.py`
    now does, for both assay classes, and `docs/interop.md` says what is left out.

- **The CITE-seq tutorial's ADT-weight violins read as one comparison.** Reviewer 2
  of the Frontiers paper found R's and Truecell's panels of figure 10 in different
  orders and colours, which defeats a side-by-side. Both scripts now draw the cell
  types in one order, `vln_plot`'s, and colour each from Seurat's `hue_pal` over
  all twelve labels `annotate_cells` can return. The DC / Mono cluster that only R's
  clustering finds therefore moves no other colour. Neither draws points, the R
  script adds the median bar `vln_plot` draws, and the titles and y-axis labels
  match. The CITE-seq comparison's numbers do not change.
  - R also writes `r_10_adt_weight_by_celltype_manuscript.png`, laid out 3.30 in
    wide as the paper prints it, with its type at the sizes Truecell's panel prints
    at. With Seurat's defaults at that width the y-axis labels overprinted.
  - `tests/test_multimodal_tutorial.py` keeps the two scripts' label lists equal,
    and the smoke suite checks the figure's layout at the width the paper uses.

- **Plots follow a categorical column's order, so a lineage-ordered `dot_plot` is
  possible, and `reorder_ident` has an effect (#143).** In Seurat the order of a
  factor's levels decides the order of the groups in `DotPlot` and `VlnPlot`.
  `dot_plot`, `vln_plot`, `dim_plot`, `feature_scatter`, `do_heatmap` and
  `ridge_plot` sorted the groups themselves, whatever the categories said, so after
  `obj.reorder_ident("score")` they still drew Alpha, Mu, Zeta.
  - A categorical column, or the active identity, is drawn in its category order. The
    colours follow, as `hue_pal` is assigned in that order in R.
  - Categories nobody chose are not an order, so they are not followed.
    `pd.Categorical(values)` and `rename_idents` leave the string-sorted categories
    "1", "10", "2", and those still sort numbers first, then names, as before.
  - Categories with no cells are not drawn, and a missing value is still last.
  - Nothing changes for an existing workflow: `find_clusters` already orders its
    categories numbers then names, and no tutorial sets a category order.
  - `image_dim_plot` and `spatial_dim_plot` still sort alphabetically, which
    `ROADMAP.md` now lists.

- **`dim_heatmap`, the plots that take `layer=`, and `add_module_score` read the wrong
  rows of `scale.data` (#140).** `scale_data()` scales only the variable features
  unless it is given others, so row *i* of `scale.data` is not feature *i* of the
  assay. `dim_heatmap` and the helper behind `dot_plot`, `feature_plot`,
  `feature_scatter`, `ridge_plot`, `vln_plot`, `image_feature_plot` and
  `spatial_feature_plot` still found a gene by its place in the assay's full list.
  That raised `IndexError` when the place fell past the last scaled row, and drew
  another gene's row under the right label when it did not.
  - `dim_heatmap` on the standard workflow raised, or drew rows that were none of the
    genes it labelled. `feature_scatter(layer="scale.data")` plotted two other genes.
  - `add_module_score(layer="scale.data")` had the same lookup, found while checking
    the other users of `layer=`. It raised `IndexError` on the standard workflow.
  - A gene that is in the assay but not in the layer now raises a `KeyError` that
    names the layer and how many of the assay's features it holds, instead of
    "not found in assay".
  - Nothing changes for a full-width layer such as `data`. The plotting tests all
    scaled every feature, which is why none of them saw this;
    `tests/test_layer_feature_alignment.py` uses the standard workflow and checks
    that its own fixture can tell the two lookups apart.

- **`feature_plot`'s quantile cutoffs are Seurat's, so `min_cutoff="q05", max_cutoff="q95"`
  works for a sparse gene (#145).** That call, the one the skills recommend for a
  washed-out scale, collapsed the colour bar of a gene detected in under 5% of cells to
  (0, 1e-9): every expressing cell the same colour, and no sign anything was wrong. The
  committed SCTransform tutorial figure showed it, on `XCL1`.
  - Seurat's `SetQuantile` takes the percentile over the cells that express the feature,
    the values above zero. `feature_plot` took it over every cell, so a sparse gene's 5th
    and 95th percentiles were both 0. The values are pinned to `Seurat:::SetQuantile` on
    Seurat 5.5.1 in `tests/test_feature_plot_cutoffs.py`, negatives and all-zero
    features included.
  - Only the strings `"q05"` and `"q95"` were recognised, and `"q99"` raised a
    `TypeError` from comparing a string with a float. Any `q` and one or two digits
    works now, as in Seurat, and anything else is a `ValueError` that says what is
    allowed.
  - Cutoffs that still leave the scale no range, whether equal, inverted, or because
    every expresser has the same value, now warn and draw the feature over its own
    range, instead of one colour.
  - `tutorials/figures_sctransform/03_sct_featureplots_1.png` and
    `04_sct_featureplots_2.png` are redrawn. The other four figures from the same
    script are identical to the pixel. The CITE-seq ADT panel does not change: every
    cell has a positive CLR value there, so the cells that express a protein are all
    of them, and R's panel already used these quantiles.

- **The generics the docs list now work (#142).** `truecell.generics` declared 72
  functions and 39 had only the fallback, so they raised `NotImplementedError` for every
  object. `skills/truecell/reference/api-map.md` listed many as the way to do things,
  and `docs/api/generics.md` says each is the same code path as the object's own
  method.
  - Twenty-three now delegate to what already existed: `assay_names`, `calc_n`,
    `cast_assay`, `reorder_ident`, `set_ident`, `tool`, `set_tool`, `version`,
    `set_layer_data`, `set_assay_data`, `set_loadings`, `set_default_assay`,
    `set_default_layer`, `set_variable_features`, `set_key`, `misc`, `set_misc`, and
    the spatial `as_centroids`, `crop`, `overlay`, `default_boundary`, `get_molecules`,
    plus `command`. Arguments are handed through untouched, so a method's signature
    has no second copy to drift.
  - `command` reads the command log as R's `Command()` does: no argument gives the
    names of the commands that have run, a name gives that entry, and a second
    argument gives one of its parameters. An unknown command or parameter is an error,
    as in R, and a command run twice appears once, holding its latest run, as in
    R's named list.
  - `tests/test_generics.py` fails on a generic with no implementation, and on a
    mismatch in either direction between the module and the api-map's list.

### Documentation

- **The guided-tour notebook is refreshed against the published 2.0.0.**
  `tutorials/truecell_guided_tour.ipynb` is the notebook Colab opens, and Colab installs
  the latest release, so its committed outputs now come from the package a reader
  actually gets. The notebook is not part of the wheel. The ARI quoted in a comment in
  `pbmc3k_tutorial.py` is corrected to the measured 0.928.

- **The README's roadmap and `ROADMAP.md` describe 2.0.0.** Both still read as of
  0.9.0.
  - The README adds a row for each release since.
  - `ROADMAP.md` marks the lockfile decision made in 1.1.0 and gives the current
    `mypy` count.
  - It records that Seurat has since fixed the Visium `Radius()` `NULL` upstream,
    and that Seurat keeps the spot diameter in its radius slot on purpose.
  - It ends with the items still open after 2.0.0.

- **The README links the project video.** A clickable thumbnail under the introduction
  opens "Can an AI agent run your single-cell analysis? Truecell, Seurat in Python" on the
  Genomic AI YouTube channel. The README is the PyPI description, so the PyPI page shows it
  from the next release.

## [2.0.0] - 2026-09-18

The release the Frontiers revision asked for. Re-running the paper against 1.2.0
found defects, and defaults that departed from Seurat 5's; this release fixes the
defects, brings the defaults to Seurat's, and adds a test that fails on any
default that differs from Seurat's without a written reason.

**A major version, because default results change.**
- Marker calls default to Seurat 5's thresholds, so they return more genes, and
  sort them in Seurat 5's order.
- `find_clusters` runs Seurat's own modularity optimiser, at its default
  resolution of 0.8, so every default partition moves.
- `find_markers(test_use="deseq2")` is Seurat's per-cell test.
- `run_umap` embeds on cosine distance, under Seurat 5's key.
- Feature names have `_` and `|` rewritten to `-`.
- The imaging loaders build the cells and images that Seurat's readers build.
- Cell-cycle control genes, the Mixscape and Moran's I layers, and the
  integration anchor features are Seurat's.

Each is marked **BREAKING** below.

**New alongside:** spatial coordinates through `as_anndata`, `show_versions()` for
crash reports, `select_integration_features`, repelled plot labels, and a figure
layout check.

**Checked before release:** every tutorial was compared against 1.2.0 on the same
machine and run again on Linux x86-64, and the performance report was re-measured.

### Added

- **`tools/compare_defaults.py`: every default checked against Seurat's.** It
  reads the formals of the 83 Seurat and SeuratObject functions behind 67 ported
  ones, dumped from Seurat 5.5.1 into `tests/data/seurat_formals.json`, and
  `tests/test_default_parity.py` fails on any shared argument whose default
  differs without a written reason, and on a reason that no longer describes a
  live difference. Beyond the marker thresholds below it found 52 differences:
  11 the same value spelled differently, 14 plotting choices, 6 arguments Seurat
  gives a default and truecell requires, 12 kept on purpose, and 9 real
  mismatches that the next changes in this series fix (`run_umap`'s metric and
  key, `run_ica`'s key, `cell_cycle_scoring`'s control-gene count,
  `dim_heatmap`'s cell count, the mixscape and Moran's I layers, integration
  anchor features, and `find_clusters`' resolution).
- **`select_integration_features`**, Seurat's `SelectIntegrationFeatures`: genes
  ranked by how many datasets call them variable, ties by their median rank and
  then by name. Checked against R on lists built so the cut falls inside each
  kind of tie.
- **`as_anndata` carries space, and `from_anndata` reads it back, in the layout
  Scanpy and Squidpy use.** Each cell's (x, y) goes to `obsm["spatial"]`, from the
  first image that places it, and that image's name to `obs["fov"]`. A `VisiumV2`'s
  tissue image and scale factors go to `uns["spatial"][image]`. 1.2.0 wrote none of
  it. The Frontiers revision found `obsm` empty for a 36,602-cell Xenium slide, which
  left no way from a truecell object into Squidpy or SpatialData.
  - On 10x's V1 mouse-brain slide, `as_anndata(load_visium(...))` matches
    `scanpy.read_visium` for all 2,695 spots: the same int64 positions, scale factors
    and lowres image.
  - `from_anndata` turns `read_visium`'s own output into a `VisiumV2` that matches
    `load_visium`. `image_resolution=` picks which image to keep.
  - Objects from all four loaders (Xenium, Visium, CosMx, MERSCOPE) come back from
    an h5ad round trip with every image unchanged.
  - A new docs page, *AnnData, Scanpy and SpatialData*, gives recipes for cells, cell
    polygons and a Visium image. Each was checked through zarr with spatialdata 0.8.0.
  - Both functions stay on `truecell.compat.anndata`, and the README now shows that
    import rather than listing them as if they were top-level.
  - `as_anndata` takes `spatial_key=` and `fov_key=`, the names `from_anndata` already
    read, and `ScaleFactors.to_dict()` and `ScaleFactors.from_dict()` convert to and from
    `scalefactors_json.json`'s keys.
- **`Segmentation.as_centroids()`**, SeuratObject's `as(segmentation, "Centroids")`:
  each ring's area centroid, or its first vertex when the ring has no area. It is
  within 5.1e-16 of SeuratObject 5.4.0 on 40 random polygons and exact on the rings
  with no area. `as_anndata` uses it for an image that has only a segmentation.
- **`truecell.show_versions()`, for crash reports.** A reviewer's segmentation fault
  in `run_umap` arrived with nothing to narrow it down, and did not reproduce.
  - It prints where the running truecell lives and how it was installed, and the
    platform, including Rosetta 2 and free-threaded builds.
  - It lists the stack's versions and the installer behind each, numba's threading
    layer, the OpenMP and BLAS runtimes `threadpoolctl` finds loaded, and the
    environment variables that change them.
  - It warns when LLVM's OpenMP runtime is loaded twice, and on Rosetta 2 and
    free-threaded builds.
  - numba is examined in child processes, so the call cannot pick a threading layer
    in the session it reports on, or crash it.
- **A Troubleshooting page.** It covers `-X faulthandler`,
  `NUMBA_THREADING_LAYER=workqueue`, and keeping conda's and pip's OpenMP runtimes
  apart. It also covers why an x86_64 Python on Apple Silicon cannot install
  `[analysis]` (numba has published no Intel macOS wheels since 0.63), and
  free-threaded 3.14t.
- **A macOS arm64 canary.** `.github/workflows/macos-canary.yml` runs the home-page
  block weekly on macOS 15 under `-X faulthandler`, in four environments: pip,
  `uv sync --locked`, conda-forge, and conda-forge's numba beside pip.
  `tools/run_docs_snippet.py` reads the block out of `docs/index.md`, so the canary
  runs what the site shows, and a crash's traceback names the line on the page. On
  its first run all four environments ran the block to the end. In the mixed one,
  numba ran on the OpenMP layer beside a second copy of the runtime.
- **`repel` for `dim_plot` and `variable_feature_plot`**, Seurat's `DimPlot(repel =
  TRUE)` and `LabelPoints(repel = TRUE)`. Labels move apart, stay inside the panel,
  cover no other group's median and at most half of any group's cells, each as close
  to where it belongs as that allows. A line joins a label that has moved away to its
  group, and goes round the other labels wherever the panel leaves room. ggrepel is
  GPL-3, so this is not a port of it: the placement (`truecell/_repel.py`) is greedy
  and deterministic, where ggrepel starts from random jitter. It is worked out
  whenever the figure is drawn, so it still holds after the figure is resized or
  printed smaller. Off by default, as in Seurat.
- **A layout check for figures, `tests/_layout.py`.** Reviewer 3 asked for a
  systematic answer to overlapping annotations rather than figures nudged by hand;
  this is the Frontiers revision's figure check, upstreamed. It fails a figure on
  text over text, text off the canvas, a legend over markers or bars, and an
  annotation over a legend, a bar or markers. A label drawn on the data may cover
  cells, but not more than half of a group. Run over the 94 figures the tutorial
  generators draw, it failed 18 at the size the tutorials show them, with 97
  problems; all are fixed (see Fixed). CI's tutorials job checks the pbmc3k
  annotated UMAP on the real data, at its own size and at the 0.55 the manuscript
  prints it at. The opt-in smoke suite does the same for the integration scoreboard.
- **The tutorials on a second machine.** Before this release all eighteen were run
  again, unchanged, on Linux x86-64 (Ubuntu 24.04, R 4.6.1 on OpenBLAS, the same
  `uv.lock`), and the tutorial index gains a section with both machines side by side.
  truecell's deterministic steps gave the same cells, variable genes, clusters,
  labels and marker rows on both. Seurat's answers moved, mostly towards truecell's:
  CITE-seq's RNA clusters went from 16 on the Mac to 15 on Linux, PBMC 3k's cluster
  agreement from ARI 0.928 to 0.969, cell hashing from 99.81 % to 100 %. truecell's
  random steps moved too (the sketch, JackStraw's permutations), and both tools'
  anchor sets. The pages keep the Mac's numbers.
- **Every public name is in a skill, and a test keeps it so.** Three of 1.2.0's four
  new functions reached the API map but no skill a reader loads. The README and the
  skills caught up after that release, and `tests/test_docs.py` now fails when an
  export of `truecell` appears in no skill.

### Changed

- **BREAKING: `find_markers`, `find_all_markers` and `find_conserved_markers`
  default to Seurat 5's `min_pct=0.01` and `logfc_threshold=0.1`.** They carried
  Seurat 4's 0.1 and 0.25, so a default call returned fewer genes than
  `FindMarkers` or `FindAllMarkers` did. Calls that pass both thresholds are
  unaffected.
- **BREAKING: marker tables come back in Seurat 5.5.1's row order.** Rows sort by
  `p_val` and then by the larger `|pct.1 - pct.2|`, as both `FindMarkers` and
  `FindAllMarkers` do. `find_all_markers` broke ties on descending `avg_log2FC`,
  older Seurat's rule, and `find_markers` did not break them at all. The strongest
  markers are the ones that tie, so this decides "the top N". `roc` tables sort
  by `power` and then `myAUC`.
- **`pct.1` and `pct.2` are rounded to three decimals, as Seurat's `FoldChange`
  rounds them, before `min_pct` filters on them.** R's rounding is neither
  numpy's nor Python's — over all 11,624 fractions k/n tried, numpy's `round`
  differed on 260 and Python's on 234 — so it is reproduced exactly. A gene in 19
  of 2,000 cells now passes `min_pct=0.01`, as in Seurat.
- **`find_all_markers(test_use="roc")` filters on `myAUC` at Seurat's 0.7.**
  Seurat swaps its default `return.thresh` of 0.01 for 0.7 when the test is ROC;
  truecell kept every gene with an AUC above 0.01 or below 0.99, which is nearly
  all of them.
- **BREAKING: feature names are rewritten the way Seurat rewrites them.**
  `create_truecell_object`, `create_assay_object` and `create_assay5_object` now
  replace `_` and `|` in the feature names they are given with `-`, and warn,
  as SeuratObject's `CreateAssayObject` and `CreateAssay5Object` do (both
  through `CheckFeaturesNames`). The same gene used to carry two names across
  the tools — pbmc3k's `Y-RNA` in Seurat against `Y_RNA` here — so a ported
  script selecting it by name raised `KeyError`, and every cross-tool gene-set
  comparison counted it as a disagreement. On pbmc3k two such genes survive
  filtering, so the DE tutorial now compares 13,714 genes with Seurat rather
  than 13,712. Names generated for an unnamed matrix (`feature_0`, ...) are left
  alone, since Seurat always has rownames, and `from_anndata` keeps names exactly
  as the AnnData holds them, so a round trip renames nothing. The underscore
  half had sat on an unmerged branch since August; the Frontiers revision found
  it had never shipped.
- **BREAKING: `run_umap` defaults to Seurat's cosine metric and Seurat 5's
  key.** `RunUMAP` embeds on cosine distance. truecell had kept umap-learn's
  euclidean, so a default call built its neighbour graph on a different distance
  from Seurat's. The key now comes from the reduction name by SeuratObject's
  `Key()` rule, as in `RunUMAP`: `"umap"` gives `umap_1` and `umap_2` where
  truecell wrote `UMAP_1`, and `"wnn_umap"` gives `wnnumap_1`. Pass
  `reduction_key="UMAP_"` to keep the old column names, or `metric="euclidean"`
  for the old layout.
- **BREAKING: `run_ica` names its components `IC_1`, `IC_2`, …**, the key
  `RunICA` uses, rather than `ICA_`.
- **`dim_plot` and `feature_plot` title their axes by the reduction's key**, as
  `DimPlot` and `FeaturePlot` do: `PC_1`, `umap_1`, `tSNE_1`. truecell upper-cased
  the reduction's name instead, so a PCA plot read `PCA_1`, a column neither tool
  has.
- **BREAKING: `cell_cycle_scoring` draws as many control genes as the smaller
  gene set has, and calls phases by Seurat's rule.** `CellCycleScoring` passes
  `ctrl = min(length(s.features), length(g2m.features))` to `AddModuleScore`;
  truecell passed `AddModuleScore`'s own 100, and its docstring called that
  Seurat's default. A cell is `G1` only when both scores are below zero, and two
  scores tied for the highest are `"Undecided"`, a call truecell never made: a
  cell whose scores were both exactly 0 was `G1` here. On THP-1 the phase split
  moves onto Seurat's (G1 70.3 / S 16.9 / G2M 12.7 % against 70.8 / 16.5 /
  12.8 %), and per-cell agreement falls from 96.62 % to 95.86 %. That is the
  noise floor at 40 control genes: truecell agrees with itself across NumPy seeds
  95.8 % of the time.
- **`dim_heatmap` shows every cell by default, highest score on the left**, as
  `DimHeatmap` does when `cells` is left `NULL`. truecell showed 500, lowest score
  first. The cells, and their order, now follow SeuratObject's `Top`, checked
  against R on ten cases including odd counts and ties.
- **BREAKING: `run_mixscape` scales each target gene's DE genes before its
  mixture**, as `RunMixscape`'s default `slot = "scale.data"` does. truecell
  projected the unscaled signature. Either value of `layer` reads the signature's
  data layer, as Seurat does, and any other value now raises. On the THP-1
  screen, per-cell agreement with Seurat moves from 97.46 % to 97.68 % (527 to
  481 of 20,729 cells differ).
- **BREAKING: `find_spatially_variable_features` reads `scale.data` by
  default**, as `FindSpatiallyVariableFeatures` does on an object, so it ranks the
  scaled features and raises, pointing at `scale_data()` or `layer="data"`, when
  the assay has no scale.data layer. Moran's I is unchanged when a gene is shifted
  and rescaled, so the statistic on `data` differs only where `ScaleData` clipped
  a value at 10. The tutorials and tests pass `layer="data"`, which is what their
  R references compute on.
- **BREAKING: `find_integration_anchors` picks 2000 anchor features with
  `select_integration_features` by default**, as `FindIntegrationAnchors`'
  `anchor.features = 2000` does. truecell intersected the objects' variable
  features instead, which leaves out every gene variable in some datasets but not
  all. A list still means those features; `integrate_layers`, whose batches share
  one list, gets that list back unchanged.
- **BREAKING: `find_markers(test_use="deseq2")` is Seurat's DESeq2 test.**
  `FindMarkers(test.use = "DESeq2")` gives DESeq2 one column per cell. truecell
  required `sample_col`, summed counts per sample and ran pydeseq2's defaults, so
  it answered a different question and returned different genes. Now the default
  `sample_col=None` tests every cell as a replicate, and `sample_col` sums each
  sample's cells first, then runs the same test. Four of pydeseq2's choices give
  way to DESeq2's: the local dispersion trend, written from the published method
  because locfit, which DESeq2 fits it with, is GPL; gene-wise dispersions set to
  the minimum where the likelihood is flat, which keeps them out of the trend fit
  as DESeq2 does; no Cook's refit; and fitted means floored at 0.5 in the Wald
  standard error. As in Seurat, `logfc_threshold` no longer pre-filters DESeq2's
  genes, `p_val_adj` is Bonferroni over every feature where it was pydeseq2's
  Benjamini-Hochberg `padj`, and `avg_log2FC` is Seurat's fold change on the data
  layer rather than DESeq2's `log2FoldChange`. A matrix in which every gene has a
  zero raises, as `estimateSizeFactors` stops. On Seurat's ifnb pseudobulk
  vignette the genes tested are now Seurat's in all 11 cell types, and the genes
  called at `p_val_adj < 0.05` agree at Jaccard 0.947–1.000 (median 0.993), where
  1.2.0 reached 0.41–0.66. Per cell on the DE tutorial's PBMC 3k clusters, truecell
  and Seurat call the same 712 genes at `p_val_adj < 0.05`, with the same top 50 and
  p-value Spearman 0.9999991 on genes detected above 5 %. The `deseq2` extra needs
  pydeseq2 0.5.4 or a later 0.5 release, the version this was checked against.
- **BREAKING: `find_clusters` runs Seurat's own modularity optimiser, so a graph
  gives Seurat's partition.** Algorithms 1, 2 and 3 now run a translation of the
  C++ behind `FindClusters` (`RunModularityClusteringCpp`, Waltman and van Eck's
  ModularityOptimizer): `n_start=10` random starts drawn from one
  `java.util.Random` stream, up to `n_iter=10` iterations each, and the partition
  with the highest modularity kept, its clusters numbered by size. truecell ran
  one pass of igraph's multilevel Louvain, which settles in a shallower optimum
  and a different partition; `optimizer="igraph"` keeps that pass. On the same
  graph the labels are now Seurat 5.5.1's, cell for cell: in all 12 runs on PBMC
  3k's shared-nearest-neighbour graph (algorithms 1–3 at resolutions 0.4, 0.5, 0.8
  and 1.2, singletons included) and on every graph in the tests' reference. It holds
  at scale, at about 1.2 times Seurat's time: on SNN graphs exported from Seurat,
  every one of 100,000 cells in 10.3 s against 8.9 s, and of 941,000 in 280 s
  against 234 s. The default `resolution` is Seurat's 0.8 rather than 0.5, `modularity_fxn`,
  `n_start` and `n_iter` are Seurat's arguments, and `algorithm=3`, smart local
  moving, now works. Leiden takes `n_iter` too, 10 by default where leidenalg ran
  until stable, and turns a seed of 0 into 1 with a warning, as `RunLeiden` does;
  `n_iterations` is accepted for one more release, with a `FutureWarning`. Every
  default partition changes, and every tutorial's clusters with it. Where edge
  weights tie exactly, Seurat's own partition depends on the processor: built for
  arm64, its C++ fuses a multiply-add that flips near-tied moves. truecell follows
  the x86_64 build, as it does for `clara`; PBMC 3k's graph is not such a case.
  The DE tutorial now tests clusters of 703 and 480 cells rather than 692 and
  515, so its numbers were re-measured.
- **`create_fovs` puts the images in category order when the FOV labels are
  categorical.** Other labels still give the order of first appearance. `from_anndata`
  relies on this to rebuild `obj.images` in the order `as_anndata` recorded, even when
  a later image's cells come first.
- **BREAKING: the imaging loaders build what Seurat's readers build from the same
  files.** `load_cosmx`, `load_merscope` and `load_xenium` were read against the
  source of Seurat 5.5.1's `LoadNanostring`, `LoadVizgen` and `LoadXenium`, then
  checked on synthetic bundles in each platform's layout, with the cases those
  readers treat specially planted in them (`tests/test_loaders_vs_seurat.py`).
  - `load_cosmx` names cells `<cell_ID>_<fov>`, where it wrote `<fov>_<cell_ID>`, so
    one name picked out different cells in the two tools. It drops the `cell_ID` 0
    row each FOV carries for transcripts outside any cell, and cells with no counts.
    On the test bundle 1.2.0 made 12 cells where Seurat makes 8.
  - All three build one image holding every cell, named by a new `fov` argument that
    defaults to `"fov"`. `load_cosmx` and `load_merscope` built one image per FOV, and
    `load_xenium` one named `"xenium"`, so a ported script's `obj.images["fov"]` raised
    `KeyError`. `fov_column="fov"` still builds one image per FOV.
  - `load_merscope` drops the features matching `LoadVizgen`'s case-sensitive
    `^Blank-`, where it dropped every name starting with "blank" in any case, and
    takes cell ids from the leading column of each file, as `ReadVizgen` does.
  - `load_cosmx` and `load_merscope` find their files by `ReadNanostring`'s and
    `ReadVizgen`'s patterns, so a run's `Lung5_Rep1_exprMat_file.csv` needs no name.
  - The centroid radius spans every row of the coordinate table, as
    `CreateCentroids` computes it before Seurat keeps the object's cells.
  - `load_xenium` fills `segmentation_method` with `"cell"` when the cells table has
    none, as `LoadXenium` does, and decodes a `cell_id` stored as bytes itself, as
    `ReadXenium` does, rather than leaving it to pandas.

  The loaders still read centroids only; Seurat's also load cell polygons and
  transcripts. `load_cosmx`, `load_merscope` and Xenium's 2.0+ layout have not been
  compared with R on a real run, and the API page now says which loader was checked
  on what. `pyarrow` joins the `dev` extra, so the tests read `cells.parquet`.

- **`dim_plot` puts each group's label at the median of its cells**, as Seurat's
  `LabelClusters` does, in each panel when the plot is split. It took the mean, which a
  few outlying cells pull off the group. Every labelled embedding in the tutorials
  moves slightly.
- **`viz_dim_loadings`, `image_dim_plot` and `spatial_dim_plot` return figures laid out
  by constrained layout**, which keeps room for the legend beside or under the panels at
  any size. Calling `fig.tight_layout()` on one replaces that layout, with matplotlib's
  warning, and leaves no room for the legend.
- **The performance report is re-measured for this release**, on an Apple M5 Pro;
  it had stood at truecell 1.0.0 on an M4 Pro. truecell is faster in 45 of 68
  like-for-like steps and still loses the standard workflow by 1.2–2.5x, to seeded
  UMAP and presto's Wilcoxon. With Seurat's optimiser on both sides, clustering finds
  the same number of clusters on all four datasets, at 1.1–1.2x Seurat's time from
  8,000 cells up. DESeq2 has a row for the first time, 2.5x faster than Seurat's on
  half its memory. The M4 Pro sweep is kept in `results_m4pro/`, and the report's two
  findings from it are labelled as such.

### Fixed

- **`subset(cells=...)` left the object misaligned whenever the cells were not
  given in the object's own order.** The metadata, the assay's cell axis, the
  reductions and the graphs took the order of the request, while every layer, the
  identities and the image coordinates kept the object's. Each slot stayed right
  under its own labels, so nothing looked wrong, but anything that pairs two slots
  by position paired one cell with another: `nCount` sat beside a different cell's
  counts, and Moran's I on a 2,000-cell subset of the Xenium breast section,
  requested in R's sorted barcode order, was off by up to **0.193** against
  Seurat. The object now keeps its own cell order whatever order `cells` arrives
  in, as Seurat's `intersect(colnames(x), cells)` does, and that same subset agrees
  with Seurat to **2.2e-14** over all 313 genes. `Assay5.subset` keeps the assay's
  order on both axes (`subset.StdAssay`'s `MatchCells(ordered = TRUE)`), and
  `find_spatially_variable_features` finds expression columns by the layer's own
  cell names rather than by position in `cell_names()`. A subset requested in
  object order was never affected. Found by the Frontiers revision re-running the
  paper against the 1.2.0 wheel.
- **Identity levels keep their order through `subset`.** They were rebuilt from
  the values, which sorted them: levels `10, 2, 1` came back `1, 10, 2`, changing
  plot order and the order `find_all_markers` visits clusters in. Levels no
  retained cell carries are now dropped, as `Idents(x, drop = TRUE)` drops them.
- **`Assay5.subset` and `DimReduc.subset` no longer slow quadratically with the
  number of cells.** Both located every cell with a `list.index` call.
- **`find_markers(test_use="negbinom")` no longer depends on the statsmodels
  version, and it is now `glm.nb`'s answer.** Seurat's `GLMDETest` fits
  `MASS::glm.nb`, which estimates theta and the coefficients by maximum
  likelihood. truecell called statsmodels' `NegativeBinomial`. Its BFGS fit
  collapsed theta or stopped unconverged on some genes, and which genes changed
  with the numpy, scipy and statsmodels versions. Between statsmodels 0.14.6 and
  0.15.0, the p-values of 39 of PBMC 3k's genes moved by more than 2 %, 8 of them
  by more than a decade, and the DE tutorial's top 50 fell to 49 of Seurat's under
  0.15.0. The fit is now truecell's own (`truecell/_glm_nb.py`): IRLS for the
  coefficients, alternating with maximum likelihood for theta, stopped as
  `glm.control` stops. Its output is identical to the bit under both versions.
  Against Seurat on the DE tutorial's clusters:
  - p-value Spearman on genes detected above 5 % went from 0.9217 to 0.9999991, and
    is 0.9999995 on the clusters `find_clusters` gives now;
  - the genes on the other side of `p_val_adj < 0.05` went from 48 to none, and
    none on today's clusters either;
  - on the genes the two statsmodels versions disagreed on, it matches R's
    `glm.nb` within 2e-5.

  It is slower: 49 s against 36 s on the DE tutorial's 13,714 genes.
- **`find_clusters` absorbs singletons as Seurat's `GroupSingletons` does, in two
  more details.** A singleton that joins a cluster now counts towards that
  cluster for the singletons after it, because Seurat looks each cluster's cells
  up again, and a tie goes where Seurat's `set.seed(1); sample()` sends it rather
  than to the lowest label. A cell with no edges ties across every cluster, so it
  used to land in cluster 0 and now lands where Seurat puts it.
- **A `find_clusters` call that fails part way writes nothing**, as
  `FindClusters` does: every resolution's column is built before any is stored.
  A failure at a later resolution used to leave the earlier columns on the object.
- **Plots draw identities in which some groups are named and others still numbered.**
  `dim_plot`, `vln_plot`, `feature_scatter`, `do_heatmap`, `ridge_plot` and `dot_plot`
  sorted their groups with a key that gave a number for a numbered group and text for a
  named one, and Python cannot order the two. Renaming some clusters and not others
  raised `TypeError` in all six, as it did in 1.2.0, and so did `split_by` on such a
  column. Numbered groups now come first, in numeric order, then named ones in
  alphabetical order, the order each kind already had on its own. Running the guided
  tour's notebook against this release found it: an annotation map written for eight
  clusters, applied to the nine that `find_clusters` now finds, left one numbered.
- **The guided-tour notebook follows the clusters this release finds.** Its annotation
  named 1.2.0's eight clusters, so against the nine `find_clusters` now finds it left one
  numbered, and its prose explained how the dendritic cells go missing at resolution 0.5,
  which they no longer do. It now names all nine and asserts that its map covers exactly
  the clusters produced. It follows `FCER1A` across five resolutions to show the 32
  dendritic cells holding together from 0.3 to 1.5. It says that `rename_idents` maps by
  name, where it claimed position. Its test-menu, cell-cycle and catalogue passages were
  checked against a run on this release, and its labelled plots repel. The notebook is
  committed without outputs until it is run in Colab against the release.
- **The DE tutorial's `roc` band no longer fails a run that meets Seurat's
  rounding exactly.** Seurat rounds `myAUC` to three decimals, so the two AUCs can
  differ by at most 5e-4, but `0.488 - 0.4875` is 0.0005000000000000004, and six of
  PBMC 3k's genes sat a few ULPs past the bound. The difference is now rounded at
  1e-12 before it is compared.
- **`from_anndata` no longer adds a layer named `None`.** anndata 0.13 lists `X` among
  the layers under that key, so the conversion copied the counts a second time, and
  `as_anndata` then refused the object `from_anndata` had just built.
- **The `ImportError` from `as_anndata` and `from_anndata` names the right extra**,
  `truecell[anndata]`, where it said `seurat-object[anndata]`.
- **The DE tutorial runs against an installed truecell.** `pbmc3k_de_tutorial.py`
  imported `tutorials.bands` without first putting the checkout root on `sys.path`,
  so it worked only from an editable install. Against the 1.2.0 wheel, which is a
  reviewer's setup, it raised `ModuleNotFoundError`. It now sets up the path as the
  other tutorials do, and `tests/test_tutorial_bootstrap.py` reads every tutorial for
  the same mistake. A new CI job, `wheel-tutorials`, runs `pbmc3k_tutorial.py` and
  `pbmc3k_de_tutorial.py` against the built wheel in a fresh environment, with
  `tutorials/` copied out of the checkout so that only the wheel can answer
  `import truecell`.
- **Per-FOV images from `load_cosmx` and `load_merscope` were named `1.0`, `2.0`, …**
  whenever the coordinate table had no row for one of the object's cells, as for the
  `cell_ID` 0 rows every CosMx run carries. Looking the cells up filled the gap with
  NaN, which turned the integer FOV column into floats. `fov_column=` names them `1`,
  `2`, … now.
- **The DE tutorial compares against R's exact values.** `compare()` read `avg_log2FC`
  and `p_val` from `write.csv`'s 15 significant digits and used the hex-float table
  only for `p_val_adj`, so the fold-change bound it printed, 6.2e-15, measured R's
  formatter. Read from the hex tables it is 1.8e-15, one unit in the last place of a
  double. Of the other numbers only the all-genes p-value Spearman moves, in the fifth
  or sixth decimal place (`deseq2` 0.999251 to 0.999237), and every band holds.
- **The benchmark harness runs on Linux.** `machine()` reads `/proc/cpuinfo` and
  `sysconf` where there is no `sysctl`. The Seurat arm runs the `Rscript` on `PATH`
  rather than `/usr/local/bin/Rscript`, and the truecell arm the Python running the
  harness rather than the checkout's `.venv`; `TRUECELL_BENCH_RSCRIPT` and
  `TRUECELL_BENCH_PYTHON` point either elsewhere. `bench_seurat.R` reads the THP-1
  counts through `gzip -dc`, not macOS's `gzcat`. Every result file now records the
  BLAS and LAPACK each arm linked. `run_benchmarks.py report` no longer stops at
  `tutorial_scripts.json`, and the Xenium bench takes its 2,000-cell subset in object
  order: through 1.2.0's `subset`, its `sorted()` cell names gave Moran's I values for
  the wrong cells, though not wrong timings.
- **Stale documentation.** The README, the docs home and installation pages, the main
  skill and the API map named 0.9.0 as the current release, and five vignettes named the
  version they were first written against; they now point to PyPI and the changelog.
  Numbers that had moved are re-measured in the `uv sync --locked` environment: PBMC 3k's
  PCA matched |r| is 0.9986 (min 0.9905; the docs said 0.9988 and 0.9946), its clusters
  9 against 9 at ARI 0.928 with identical marker sets on three clusters, and the
  spatial-statistics tutorial matches 39 of 39 anchors, not 38.
- **The API map's signatures are checked against the code.** Five entries in
  `skills/truecell/reference/api-map.md` had fallen behind it (`run_tsne`, `glm_pca`,
  `find_clusters`, `aggregate_expression` and the loaders).
  `tests/test_api_map_signatures.py` now compares every signature there with the
  function's, parameter for parameter and default for default.
- **The dimensional-reduction tutorial's correlations stay within [-1, 1].** Its
  `_corr_matrix` took dot products of standardised columns, which rounding can put one
  ULP past 1. On an Apple M5 Pro under macOS 27 a run compared with itself read
  1.0000000000000002, failing a band bounded at 1 in `tests/test_dimreduc_tutorial.py`,
  on `main` too. It now clips as `np.corrcoef` does.
- **Legends no longer cover the data.** `viz_dim_loadings` drew its legend over the
  positive loadings' bars; it is now one legend under the panels. `image_dim_plot` and
  `spatial_dim_plot` kept a fixed 12% strip for theirs, and a legend of cell-type names
  is wider, so it lay over the tissue: over 4,151 cells in the Xenium tutorial's
  cell-type map.
- **Tutorial figures that failed the layout check.** At the size the tutorials show
  them, in 12 labelled UMAPs the labels collided or a label's box covered most of a
  small cluster; they now repel, and the pbmc3k annotated UMAP's "Platelet" label no
  longer covers all 14 platelets. The pbmc3k variable-feature plot's gene names
  overlapped, as did the sketching tutorial's leverage-rarity names, and the kNN-degree
  histogram's legend covered its bar. Six more failed only at the 0.55 the manuscript
  prints them at: the integration scoreboard, whose legend sat on its bars; the anchor
  agreement's titles and counts; the leverage titles; the DE log2FC and concordance
  legends; and the Moran's I legend and title. At that size every figure the manuscript
  takes from the tutorials now passes, except the pbmc3k marker heatmap, whose 45 gene
  names can not fit its height.
- **Documentation that had fallen behind its own comparisons.** Before this release all
  eighteen tutorials were run on both sides, Python first, then R, then the report, and
  every page that quotes a result was read against it.
  - The tutorial index's rows for PBMC 8k, CITE-seq, integration, reference mapping,
    dimensional reduction and sketching still quoted the numbers from before this
    release's changes; the README, the docs home page and the skills carried the same.
  - The sketching vignette's numbers were still those of its first run, in July:
    leverage tracks rarity at −0.918 in both tools, not −0.929, and projected labels
    agree per cell 94.6 %, not 94.9 %.
  - The CITE-seq, reference-mapping, dimensional-reduction and DE pages are re-measured
    from the same run. The DE tables gain `poisson`'s rows, which they had left out.
  - The integration skill still said truecell's clusters differ from Seurat's by design,
    which stopped being true when `find_clusters` became Seurat's optimiser, and the
    quickstart's marker excerpt listed the platelet genes under cluster 7, which is now
    the dendritic cells.
  - The R figures that changed on the re-run are committed. R reproduced every one of
    them byte for byte on a second run.
- **The PBMC 3k tutorial names its CD8 T and NK clusters again.** Its
  `_assign_cell_types` handed cell types out cluster by cluster, each cluster taking
  the best-scoring type still free. With Seurat's optimiser, both NK genes reach the
  CD8 T cluster's top 50 markers, so that cluster took NK, two panel genes to CD8 T's
  one, and the NK cluster was left "Unknown". The script printed both wrongly, and the
  report's label agreement with Seurat fell to 82.0 % while the clusters agreed on
  97.1 % of cells. Each cell type now names at most one cluster, in the assignment
  that matches the most panel genes overall; ties go to the earlier cluster, then the
  earlier panel. `pbmc3k_verify.R` labels Seurat's clusters the same way. Label
  agreement is 97.1 %, all nine matched clusters named alike (1.2.0: 95.5 %, with no
  dendritic-cell cluster). The published tutorial names the clusters from a fixed
  map, as Seurat's does, so it was never affected. Found by running every tutorial
  against 1.2.0 on the same machine. With this fix, 11 reports are identical to
  1.2.0's, and PBMC 3k, DE and Mixscape agree with Seurat better. PBMC 8k and
  integration agree better overall with some numbers lower, and the cell-cycle
  phases move onto Seurat's split while per-cell agreement falls. CITE-seq loses a
  cluster against Seurat on the Mac (15 against 16, labels 98.94 % to 98.72 %) and
  matches it on Linux x86-64 (15 against 15, 99.91 %). Each of those is explained
  in its vignette.
- **The Mixscape and cell-cycle R scripts ran only on macOS.** Both read THP-1's
  counts through `gzcat`, which a Linux shell does not have. They now use
  `gzip -dc`, as the benchmark's R arm already did, and
  `tests/test_tutorial_r_portability.py` checks every R script under `tutorials/`
  for a decompressor only one platform has. Nothing they compute changes.
- **Docs and skills read against this release.**
  - The DE skill said `p_val_adj` corrects over the genes tested in a call.
    truecell, like Seurat, multiplies by every feature in the assay, so neither
    `logfc_threshold` nor `features=` changes it. The same skill gave `roc`'s old
    filter and not the new row order.
  - The markers API page said `pct.1` and `pct.2` could differ from Seurat's by up
    to 5e-4. Rounded as Seurat rounds them, they now match exactly.
  - The integration skill still gave RPCA's batch mixing from before `find_clusters`
    ran Seurat's optimiser (0.991); it is 0.917, as in Seurat.
  - The installation page listed `negbinom` under the `analysis` extra. Its GLM is
    truecell's own now, so it runs on the core install.
  - The README, the fidelity page and the tutorial index installed from source with
    `uv pip install -e`, which resolves fresh; they now use `uv sync --locked`, as
    the installation page does. The README's test count (955) and the dev skill's
    (972, with ruff and mypy "clean") were months old; neither linter is clean.
  - The object-model reference now describes `subset`'s cell order and identity
    levels, the plotting skill the constrained-layout legends, and the installation
    page the two R packages whose presence changes Seurat's output (`presto` and
    `glmGamPoi`).
  - The DE tutorial's fold-change figure was titled "13,712 genes, 1,172 shared
    cells", typed in before the feature renaming and the new clusters. The title is
    now counted from the data: 13,714 genes and 1,183 cells.
- **`find_markers(test_use="deseq2")` runs in one process.** pydeseq2 starts a joblib
  worker per CPU core, once for its data set and again for its test, and the workers
  outlive the call. Re-measuring the performance report found them taking the process
  tree from under 1 GB to 5.2 GB on PBMC 3k's DE bench to save 1.5 s, and doubling
  the out-of-core tutorial's peak to 11.5 GB. DESeq2 runs in one R process and the
  answer does not depend on the worker count, so truecell now gives pydeseq2 one. The
  bench's call takes 4.0 s where it took 2.5 s, still 2.5x faster than Seurat's, and
  peaks at 1.2 GB. `tests/test_deseq2_seurat_parity.py` fails if any of pydeseq2's
  parallel sections asks for more than one job.

## [1.2.0] - 2026-08-10

Four of Seurat's functions that truecell did not have, and a sweep for arguments
that only looked like they worked.

The features close the last gaps in the ported API that were not blocked on
something external: `find_markers` now offers **all nine** of Seurat's tests,
`prep_sct_find_markers` makes differential expression valid across a merge of
separately-SCTransformed objects, `diet_truecell` slims an object for saving,
and `find_neighbors(return_neighbor=True)` finally produces the `Neighbor`
objects the class was written for.

The fixes come from one finding. `find_neighbors` had an `nn_name` argument that
was accepted and never read — and Seurat has no such argument, so it was a name
invented for a feature nobody had implemented. Rather than leave that to luck, an
AST sweep of every module (`tools/find_dead_args.py`, committed) looked for the
rest of the class: parameters never loaded anywhere in their own function body.
34 hits, 22 legitimate, 3 deliberate and documented as such, **9 real**. Public
dead arguments are now zero.

**Two breaking changes**, both removals of things that never worked, so no
call that currently *does* anything changes behaviour — see Removed and Changed.

### Added

- **`find_markers(test_use="poisson")`** — the ninth and last of Seurat's DE
  tests, and the other half of its `GLMDETest`: a Poisson GLM Wald test on the
  **counts** layer, honouring `latent_vars` (Seurat's `DEmethods_latent()` is
  exactly `negbinom`, `poisson`, `MAST`, `LR`). Reaches `find_all_markers` and
  `find_conserved_markers` unchanged, since both pass `test_use` through.

  Verified against Seurat 5.5.1 on PBMC 3k clusters 0 vs 1: **50/50 on the top
  50 genes**, `avg_log2FC` to **6.2e-15**, p-value Spearman **0.9999984** on
  genes detected above 5 %, and **zero** disagreements on which genes clear
  `p_val_adj < 0.05`.

  Two things worth knowing before using it. **It is anti-conservative on
  scRNA-seq by construction** — fixing the dispersion at 1 asserts
  `Var = mean`, which UMI counts violate, so standard errors come out too small
  and p-values too extreme; `negbinom` estimates the dispersion and is the
  better-calibrated of the two. And **truecell returns genes Seurat drops**:
  `GLMDETest` deletes any gene detected in fewer than `min.cells` (3) cells in
  *both* groups, 2,248 of them on this contrast, where truecell returns
  `p_val = 1` so the gene set stays the same across every `test_use`.

- **`prep_sct_find_markers`** — Seurat's `PrepSCTFindMarkers`. `sctransform`
  corrects each object's counts to *that object's* median sequencing depth, so
  merging two SCTransformed objects leaves the two halves of the SCT `counts`
  layer on different scales and a fold change across the merge partly measures
  how deeply each batch happened to be sequenced. This re-corrects every cell to
  the minimum median UMI across the models. Run it once after the merge and
  before any `find_markers` call on the SCT assay.

  Verified against Seurat 5.5.1: given R's own fitted models, truecell
  reproduces `PrepSCTFindMarkers` **exactly — 0 of 13,953,800 entries differ**
  on a 9,967 x 1,400 matrix. R's parameters are injected rather than refitted
  because truecell's SCTransform is deliberately not bit-identical to R's, so an
  end-to-end run would measure the model fit instead of the re-correction.

  Supporting change: `sctransform` now records the fitted model on the SCT assay
  (`misc["SCTModel.list"]` — per-gene `theta`/`(Intercept)`/`log_umi`, per-cell
  `umi`, the median UMI, and the source counts assay), mirroring Seurat's
  `SCTModel.list`.

- **`diet_truecell`** — Seurat's `DietSeurat`. Strips an object down to chosen
  assays, layers, features, reductions and graphs, for saving, sharing, or
  holding several at once. Returns a **new** object and leaves the input alone;
  the layers that survive are *shared* rather than copied, so it frees memory
  rather than briefly doubling it.

  **`diet_truecell(obj)` with no arguments deletes every reduction and every
  graph.** `dimreducs` and `graphs` are keep-lists, and an unset keep-list keeps
  nothing. This is Seurat's behaviour, confirmed against 5.5.1 rather than
  assumed — a pbmc3k object with `pca`, `umap` and two graphs comes back with
  zero of each and all three layers untouched. Name what you want kept:
  `diet_truecell(obj, layers="counts", dimreducs="pca")`.

  Verified against Seurat 5.5.1 across eight configurations (default, per-layer,
  per-reduction, per-graph, feature subset, and combinations) — layers,
  reductions, graphs, feature count, cell count, assay list and the counts sum
  match on every one. Both of R's aborts are ported: an unknown assay, and
  removing the assay that is currently the default.

- **`find_neighbors(return_neighbor=True)`** — Seurat's `return.neighbor`.
  Stores the raw KNN result, indices *and* distances, as a `Neighbor` in
  `seurat.neighbors` instead of building graphs. The distances were already
  being computed on every call and discarded. `compute_snn` is exposed
  alongside it, defaulting to `not return_neighbor` as in R, which warns and
  builds no SNN if you ask for both.

  Verified against Seurat 5.5.1 (`nn.method = "rann"`, the exact search, since
  the default `annoy` is approximate): on pbmc3k, fed R's own PCA embedding so
  the comparison isolates the neighbour search, **all 54,000 neighbour indices
  match** and the distances agree to **1.1e-13**.

  Two details worth knowing. The `Neighbor` is stored under `"<assay>.nn"` — a
  **dot**, where the graphs use an underscore (`RNA.nn` against `RNA_nn` /
  `RNA_snn`); that is Seurat's naming. And the stored indices are **0-based**,
  where R's `Indices()` are 1-based.

- **A guided-tour notebook for Colab** — `tutorials/truecell_guided_tour.ipynb`,
  generated by `tutorials/build_guided_tour.py` and executed end to end before
  committing, so every output in it is real. The tutorials index points at it as
  the entry point for someone meeting the package for the first time.

- **`tools/find_dead_args.py`** — the AST sweep described above, kept so the
  check is repeatable rather than a one-off. It reports parameters never loaded
  in their own function body, nested scopes included; every hit still needs
  triage, since dispatch adapters and protocol methods are legitimately unused.

### Changed

- **BREAKING: `Truecell.reorder_ident` now takes Seurat's arguments.** It was
  `reorder_ident(ident, order)` with `ident` never read; it is now
  `reorder_ident(var, reverse=False, afxn=np.mean)`, R's `ReorderIdent` —
  summarise `var` within each identity and sort the levels by it. Verified
  against Seurat 5.5.1 on a fixture whose per-ident means are A=3, B=2, C=4,
  D=1: both give `D, B, A, C`.

  One deliberate divergence: **R's `reverse` does nothing.** It transforms the
  *values* of an already-sorted named vector and reads `names()` off the result,
  which leaves the order untouched — 5.5.1 returns `D, B, A, C` either way.
  Here it genuinely reverses, because shipping a third argument that silently
  does nothing is the defect this release is about. R's `reorder.numeric` is
  not ported: on 5.5.1 it warns `Cannot find cells provided` and leaves the
  levels unchanged, so there is no working behaviour to match.

### Removed

- **BREAKING: `find_neighbors(nn_name=)` is gone.** It was accepted and never
  read — no code path in truecell had ever populated `seurat.neighbors`, and
  Seurat has no `nn.name` argument to be faithful to. It was not given
  retroactive meaning because every plausible reading is a trap: making it
  imply `return_neighbor=True` would have *silently stopped storing the graphs*
  for anyone already passing it. A `TypeError` is the honest outcome.
  Migration: `nn_name="X"` → `return_neighbor=True, graph_name="X"`.

- **`stitch_matrix` is deleted.** It had no callers, no tests, and ignored both
  of its `row_names`/`col_names` arguments — the body just `hstack`ed the
  blocks, where a real `StitchMatrix` aligns *by* those names. It was registered
  as a generic, so the module-only generic count in `docs/api/index.md` drops
  from 66 to 65.

### Fixed

- **`Assay5.merge` dropped every SCT model but the first.** `misc` was carried
  over from the first assay alone, so merging two SCTransformed objects produced
  an assay that looked complete, held two batches corrected to two different
  depths, and kept no record that there had ever been more than one model —
  leaving nothing for `prep_sct_find_markers` to act on. Model lists are now
  unioned and renumbered `model1..modelN` in merge order, with cell names
  carrying the same `add_cell_ids` prefix the layers get. Other `misc` keys keep
  the existing first-wins behaviour.

- **`plot_perturb_score(target_gene_class=)` was ignored.** It is documented as
  the metadata column holding each cell's guide class, but the code took
  `scores.columns[1]` positionally. R indexes that frame **by name**
  (`prtb_score[, target.gene.class]`). The two agree at the defaults, which is
  why it went unnoticed; they diverge as soon as `run_mixscape(labels=...)`
  names the column something else. Now name-based, falling back to position
  (where R simply fails) since the stored frame is always `["pvec", <labels>]`.

- **`calc_n(margin=)` was ignored** — it always summed down columns, so
  `margin=1` silently returned per-cell numbers where per-feature were asked
  for. Both margins now work, on dense, sparse and on-disk matrices; the lazy
  path walks the store in cell blocks rather than densifying it.

- **`DimReduc.features(projected=)` was ignored**, and reachable that way
  through the public `generics.features` too. It returned the unprojected names
  whichever slot you asked for — so on a reduction with no projected loadings it
  announced N features for a zero-row matrix. It now follows the matrix, as R's
  `Features.DimReduc` does (`rownames(Loadings(projected = projected))`, empty
  when there is none). `DimReduc` gained a `feature_names_projected` axis, since
  `ProjectDim` scores every gene in the assay while the reduction itself covers
  only the features it was computed on — the two lists genuinely differ.

- **`do_heatmap` emitted a `tight_layout` warning on every call.** The colour-bar
  row uses `gridspec_kw={"hspace": ...}`, which matplotlib treats as
  incompatible with `tight_layout()` — it warns and skips the adjustment
  entirely. The call was a no-op (verified: identical axes geometry and a
  byte-identical PNG with or without it), so it was removed rather than worked
  around.

- **Documentation: `negbinom` was still described as a likelihood-ratio test**
  in the DE skill's test table, which it has not been since the T-de tutorial
  moved it onto Seurat's ML-dispersion Wald statistic. Corrected.

## [1.1.0] - 2026-08-08

Ten weeks of plotting work, a domain-expert review, and the release-readiness
run that found the defect below. The API additions are backwards compatible;
the fixes change output, which is the point of them.

**If you are on 1.0.0, the reasons to move are the corrections**, not the
features: the categorical palette could give two clusters the same colour,
`vln_plot` drew the wrong violin three ways, `aggregate_expression` left raw
sums where Seurat log-normalizes, and `_get_expression_matrix` returned the
wrong layer with mislabelled features.

### Added

- **CI runs the PBMC 3k tutorials against real data.** A new `tutorials` job
  caches the 28 MB dataset and runs nine smoke tests against it — four tutorial
  scripts end to end (guided, SCTransform, dim-reduc, objects), plus the marker
  table, the object-model round trip, the dim-reduc extras and both
  cell-type-map guards. Until now `test_tutorial_smoke.py` ran nowhere but a
  developer's machine, and the entry above is what that cost.

  `lazy_bpcells` and `pbmc3k_de` are deliberately **not** in it. Both pass and
  both have their data cached; they were 65% of the runtime (136s and 102s of
  364s locally, and the first CI run measured **16m33s** for all eleven), and
  neither draws a labelled figure. That is a cost trim rather than a coverage
  judgement, and it is the weaker half of this change: the full opt-in suite is
  the only thing that runs them, which is why the pre-release run stays a
  requirement.

  Two details are the point rather than decoration. **A skip fails the job:**
  every selected test needs only the cached dataset, so a skip can only mean a
  broken cache, a misspelt `TRUECELL_TUTORIAL_SMOKE`, or a new test wanting a
  dataset this job does not fetch — all of which would otherwise produce a green
  tick for a job that verified nothing. And the selection **deselects the eight
  uncached datasets** instead of selecting pbmc3k by name: an allow-list reads
  better but would let a pbmc3k test added later under another name silently
  never run, which is precisely the failure being fixed.

  The other datasets total ~200 MB and stay developer-run, so
  `TRUECELL_TUTORIAL_SMOKE=1 pytest tests/test_tutorial_smoke.py` before a
  release is still the rule, not a formality.

### Fixed

- **The annotated PBMC 3k UMAP captioned the platelet cluster "DC".** Shipped in
  1.0.0. `tutorials/generate_plots.py` carried Seurat's nine `new.cluster.ids`
  while this pipeline resolves eight — DC merges into CD14+ Mono at resolution
  0.5 — and `rename_idents` is positional, so every label from position 7 on
  slid by one. The 14-cell platelet cluster (PPBP 5.85, FCER1A 0.00) was
  labelled DC, and "Platelet" was never applied to anything.

  What makes this one worth reading twice: **the rest of the repository already
  had it right.** `pbmc3k_tutorial.md` prints the corrected eight-entry map
  directly beside the figure drawn from the stale one, and `tutorials/README.md`
  states that all 32 DC cells land in CD14+ Mono. One file lagged, and it was
  the file that draws the pictures. Seven figures are regenerated here — the
  label set also changes the alphabetical palette assignment, so the two
  cluster-coloured panels move too. `10_marker_heatmap.png` correctly does not:
  it restores cluster numbers before drawing.

  Two prose claims counted the same nine and are corrected here: the caption
  directly beneath the figure said *"the biological result — 9 identical cell
  types — is the same"*, and `tutorials/README.md` said the tutorial annotates
  nine. Both contradicted Step 11 and the fidelity table on the same page. The
  caption also attributed the differing cluster numbering to Louvain being
  "non-deterministic by cluster ID"; both tools in fact number clusters by
  descending size (R: 711, 478, 471, 344, 270, 164, 154, 32, 14 — truecell:
  692, 515, 458, 344, 301, 159, 155, 14), so the keys differ because the sizes
  do. R's cluster 7 is the 32-cell DC and its 8 the 14-cell platelets; truecell's
  7 is those same platelets, which is the whole defect in one line.

  The guard test existed and was correct. It never ran: `test_tutorial_smoke.py`
  is opt-in and excluded from CI by design, so nothing failed. It now also
  asserts that the map's keys are exactly the cluster ids produced, which
  catches a length mismatch directly instead of inferring it from a marker
  landing in the wrong place — the old assertion reported this defect as
  "FCER1A is highest in CD14+ Mono", which describes the clustering rather than
  the labelling and reads like a false alarm.

- **The PBMC 3k guided tutorial documented a clustering ARI of 0.938 while
  measuring 0.899**, across six files (`tutorials/README.md` ×2,
  `pbmc3k_tutorial.md` ×2, `docs/fidelity.md`, `docs/quickstart.md`). The
  associated concordance figures were stale too — 2,554/2,638 cells and 0.968,
  against a measured 2,519 and 0.955.

  The likely cause is the graph fixes in #67–#71, which moved cells between
  clusters — the same drift the DE tutorial's `deseq2 top50` band caught at the
  time (25 → 22). This tutorial had **no band on its headline number**, so it
  went stale in six documents instead of failing once. Every swept resolution
  now carries a declared band, checked by `--report`.

  Verified this predates the change: R's vector-form `FindClusters` produces a
  partition identical to the single 0.5 call, and the tutorial's four handoff
  outputs are byte-identical to what `main` produces.

### Changed

- **The guided clustering tutorial scans four resolutions instead of one.**
  Choosing a resolution means running a few and comparing them, so a fidelity
  claim pinned to a single setting says less than it appears to. Both sides now
  use the vector idiom — `find_clusters(pbmc, resolution=[0.4, 0.8, 1.2, 0.5])`
  and `FindClusters(pbmc, resolution = c(...))` — and every resolution is scored
  against R:

  | resolution | truecell | Seurat | ARI |
  |---:|---:|---:|---:|
  | 0.4 | 9 | 9 | 0.8958 |
  | 0.5 | 8 | 9 | 0.8987 |
  | 0.8 | 11 | 11 | 0.8264 |
  | 1.2 | 12 | 12 | 0.7995 |

  Two readings. The **cluster count matches exactly at 0.4, 0.8 and 1.2**, so
  the 8-vs-9 split this tutorial describes is specific to resolution 0.5 rather
  than a standing property of the port. And agreement falls as resolution rises,
  which is expected: finer partitions put more boundaries in play.

  0.5 is given **last** deliberately, since Seurat leaves the object on the last
  resolution in the sequence and every step below the clustering call is written
  against it. The four handoff outputs are byte-identical to before, and a test
  pins the ordering, because reordering the list would silently re-point UMAP,
  the markers, the annotation and the handoff without raising.

- **`add_module_score` is now verified against Seurat as an equality, not a
  correlation.** Every prior comparison was correlation-based and structurally
  had to be: `AddModuleScore` picks control genes with `sample()`, R's RNG is
  not NumPy's, so the two cannot produce the same number. Pearson 0.9995 is a
  real result, but it is the RNG-limited one — it cannot separate a faithful
  port from one whose binning is subtly wrong, because binning error and
  sampling noise land in the same residual.

  `nbin=1` puts every gene in one bin and `ctrl` = pool size draws all of it;
  `sample(n, n)` is a permutation, so the control **set** is forced and only its
  summation order is free. In that regime the two tools agree to
  **6.66e-15 across 20,729 cells** — floating-point associativity over 18,649
  genes, against 1.8e-01 between two R seeds at `ctrl = 8`. The binning, control
  selection and mean subtraction are exact.

  Also adds the first coverage of the multi-program path and of any settings
  other than the defaults: three programs in one call at `nbin=12, ctrl=40`
  (Pearson 0.9972 / 0.9988 / 0.9986), with a guard against column
  transposition — programs are identified by position alone, so a swap would
  leave every correlation high and every label wrong.

  Six mutants, all caught. Two survived the first pass, both because the new
  tests fabricated the R side from Python's own column and so could not detect a
  change in how Python computed it — the same defect shape this repo has hit
  before. Closed by asserting the pipeline's settings produce a column that
  differs from a default-settings recomputation.

### Fixed

- **The R verify scripts now serialize anchors at full float64 precision.**
  Four scripts wrote their JSON references at `digits = NA`, `12` or `15`, each
  of which truncates. Measured against R Seurat 5.5.1 on a 2,000-value spread of
  realistic magnitudes: `NA` and `12` lose about half the values, `15` loses
  ~12%, and **`17` and `22` are exact**. All four now use `22`, matching
  `visium_verify.R`, which had already worked this out.

  Two things about jsonlite's `digits` are worth stating because both are
  counter-intuitive and both were assumed wrong somewhere in this repo:
  it counts **decimal places, not significant digits** — so whether a setting is
  lossy depends on the *magnitude* of the value — and **`NA` is not "max
  precision"**; it round-trips fewer doubles than an explicit `17`.

  What actually moved: the out-of-core reference gained precision on **203 of
  309** values (`1.63587331771851` → `1.6358733177185059`), Xenium spatial on
  **37 of 60** (`24.073884121202` → `24.073884121202223`), and Xenium SVF on 4
  of 81 Moran's I values. The object-model reference moved on **0 of 160**,
  because it already rounds every float to 6 dp on both sides — `NA` was losing
  nothing there, and is changed only so the next unrounded anchor does not
  inherit a trap.

  **No comparison outcome changed**: 91/91 object-model anchors, all Xenium
  deterministic anchors, and every out-of-core and SVF anchor still match, now
  against R's true values rather than truncated ones.

- **The out-of-core report no longer cuts numbers mid-digit.** Once the R
  reference carried full precision, a hard 22-character slice rendered
  `1.0153110547861388e-06` as `1.0153110547861388e-0`, dropping the exponent's
  last digit — a reader would take 1e-06 for 1e-0. Values are now shown whole or
  elided with an ellipsis, and a 1-element list from the R side is unwrapped so
  the number gets the column instead of the brackets.

- **Every tutorial CSV read now round-trips float64.** pandas' default CSV
  *reader* is not correctly rounded — it misparses about a third of random
  doubles by an ULP. `to_csv` was never at fault; it already writes the shortest
  round-trippable form. So a tutorial that wrote a value, handed it to R, read
  both back and reported "these agree exactly" was partly measuring the parser.

  37 call sites across 16 tutorials now pass `float_precision="round_trip"`.
  Three reads are exempt with stated reasons (cell labels, a row count, and the
  DE hex reader, which parses via `float.fromhex`).

  Six reported figures moved, all at the ULP level and most of them downward —
  PBMC 8k's `percent.mt` 5.773e-15 → 5.329e-15, PBMC 3k's VST mean relative
  difference 1.548e-14 → 4.973e-15, SCTransform's `detection_rate` 5.6e-16 →
  5.0e-16. **No declared band moved and all nine `--report` runs still exit
  zero.** The affected vignettes carry the measured values.

  `tests/test_tutorial_csv_precision.py` pins the convention so the next
  `pd.read_csv` cannot quietly reintroduce it, and checks that the three
  exemptions still match something rather than silently widening the lint.

  Not fixed here, because it is not lintable from Python: R's `write.csv`
  renders 15 significant digits and raising it does not help — R's own
  `sprintf("%.17g")` is not correctly rounded either. Where bit-identity is the
  actual question the R script writes a C99 hex-float side table, as
  `pbmc3k_de_verify.R` does.

- **Corrected a marker-agreement bound in the PBMC 3k docs.** They stated
  `avg_log2FC` agreement "to 4.9e-15" for both clusters whose cells match
  exactly. That covers the 151-gene cluster (4.88e-15); the 242-gene one is
  **4.62e-14**, an order of magnitude larger. Both figures are now given. This
  predates the reader fix — the bound was simply the smaller of the two.

- **`aggregate_expression(return_object=True)` left raw sums in the `data`
  layer.** Seurat's `AggregateExpression(return.seurat = TRUE)` runs
  `NormalizeData` over the pseudobulk, so its `data` holds
  `log1p(sums / colSums × 10000)`. Truecell copied the sums across unchanged,
  which every downstream function reading that layer would have taken for
  normalized expression — library-size confounded and off by orders of
  magnitude (14 where Seurat has 6.98).

  `normalization_method` and `scale_factor` now match Seurat's arguments, with
  `normalization_method=None` to opt out.

  This is the one place the two group-summary functions genuinely diverge:
  `average_expression` writes a plain `log1p` of the means with no library-size
  step, and that was already right. Both verified against Seurat 5.5.1.

  Found by pinning `aggregate_expression` against R for the first time. Its nine
  existing tests all compared Python to a Python re-derivation of the same
  formula — the shape of coverage that cannot catch a convention mismatch, and
  the reason the CLR defect once survived its own unit test.

- **`_get_expression_matrix` returned the wrong layer, and mislabelled the right
  one.** Two defects in one function, both reachable from
  `find_markers(layer=...)`, `aggregate_expression` and `average_expression`.

  The Assay5 layer dict is keyed `scale.data`; the Python argument is
  `scale_data`. Only the dotted spelling was matched, so the underscore form
  missed the dict and **fell through to the `data` fallback** — a matrix of the
  right shape, no warning, and normalized values where scaled ones were asked
  for.

  The dotted spelling then hit the second defect: the matrix came back paired
  with the assay's *full* feature list. `scale.data` holds only the scaled
  subset (`scale_data()` defaults to the variable features, as R's `ScaleData`
  does), so a 10-row matrix was labelled with 30 names and every row read as a
  different gene. This is the defect fixed in `reduction.py` under #66; the same
  one survived here. Each layer is now labelled with its own features.

  `reduction.py`, and therefore PCA, was never affected — it has its own
  accessor.

### Added

- **`average_expression`, mirroring Seurat's `AverageExpression`.** Seurat ships
  two group-summary functions and Truecell had only `aggregate_expression`.
  They are not two scalings of one thing: `AggregateExpression` sums raw counts,
  while `AverageExpression` averages the **back-transformed** `data` layer —
  `mean(expm1(x))`, not `mean(x)` and not `expm1(mean(x))`. On a small Poisson
  object the first gene reads 332.84 under one and 3.17 under the other.

  The back-transform applies to the `data` layer alone; `counts` and
  `scale.data` are not log-normalized and are averaged as they stand. All three
  layers, `features=`, multi-column `group_by` and `return_object` were pinned
  against Seurat 5.5.1 — worst absolute difference 6.8e-13 on values of order
  300. `return_object` leaves the averages in `counts` and writes `log1p` of
  them to `data`, as Seurat's `return.seurat = TRUE` does, rather than
  re-normalizing a matrix that is already an average.

  The `expm1` transform is shared with `find_markers`' fold-change path rather
  than copied, since Seurat's fold change is the same back-transform and a
  divergence between the two would be undetectable downstream.

- **`find_clusters` accepts several resolutions, and writes the per-resolution
  column Seurat writes.** `FindClusters(obj, resolution = c(0.4, 0.8, 1.2))` is
  the standard idiom for choosing a resolution — run a few, compare, then pick —
  and it had no Truecell equivalent. `find_clusters(obj, resolution=[0.4, 0.8,
  1.2])` now runs each in turn.

  The larger fix is underneath it and applies at the default settings: Truecell
  wrote **only** `seurat_clusters`, never the `{graph}_res.{resolution}` column,
  so a ported script reading `obj[["RNA_snn_res.0.5"]]` raised `KeyError`. That
  column is now written for a single resolution too.

  Three conventions were pinned against Seurat 5.5.1 rather than assumed, and
  one of them is a trap. The column label is R's number formatting, not
  Python's: `str(1.0)` is `"1.0"` where R's `as.character(1.0)` is `"1"`, so a
  naive implementation names the column `RNA_snn_res.1.0` and the ported script
  still fails. `_res_label` reproduces R's rule — render fixed and scientific,
  keep the shorter, ties to fixed — and is checked against R on 21 values from
  1e-7 to 1234567. The object is left on the **last** resolution given, not the
  largest (`resolution=[1.2, 0.8, 0.4]` ends on 0.4). And each resolution is
  clustered from the same seed rather than a running stream, so a partition does
  not depend on what preceded it or on the order asked for.

  `cluster_name` is supported, matching Seurat's `cluster.name`.

### Performance

- **`find_markers` filters before it densifies.** It built a dense
  (all genes × cells) float64 array per group and only then computed the
  `min_pct` and `logfc_threshold` masks that reduce it to the genes actually
  tested. Both masks are computable on the sparse matrix — `expm1(0) == 0`, so
  the fold-change transform preserves the sparsity pattern and applies to the
  stored values alone — so they now run first and only the survivors are
  densified. On PBMC 3k that is ~1.6k rows of 13.7k.

  `find_all_markers` calls this once per cluster, so the saving grows with
  cluster count as well as with *n*:

  | dataset (clusters) | time | peak memory |
  |---|---|---|
  | ifnb (15) | 25.37s → **8.03s** | 9420 MB → **3580 MB** |
  | pbmc8k (9) | 12.71s → **6.32s** | 9253 MB → **2406 MB** |
  | thp1 (7) | 45.52s → **23.87s** | 10620 MB → 9428 MB |
  | pbmc3k (8) | 2.36s → **1.54s** | |

  The marker tables are **byte-identical** before and after across all eight
  tests on PBMC 3k, and all 76 step anchors match across the benchmark suite.

- **A cross-language benchmark suite** — `tutorials/benchmark/`, reported in
  [`PERFORMANCE.md`](tutorials/benchmark/PERFORMANCE.md). The tutorials
  established that Truecell and Seurat agree; nothing measured what each answer
  costs. Eight benches — the standard workflow on four datasets from 2.7k to
  20.7k cells, SCTransform, integration, the DE suite, Moran's I and a pure-BLAS
  control — mirrored step for step in both languages.

  Time is measured inside each process and memory from outside: R's `gc()` and
  Python's `tracemalloc` measure different things and neither sees the other's
  allocator, so the parent samples the child's process-tree RSS every 50 ms.
  **Every step reports an anchor**, so the report can show both arms did the same
  work before comparing how long they took — which is why the Truecell arm runs
  first and the R arm adopts its cluster assignment. Without that the two sides
  cluster differently and `find_all_markers` would be timing 9 one-vs-rest tests
  against 12.

  Truecell is faster in **50 of 68** step comparisons and slower in 17. Read the
  report rather than that ratio: it loses the standard end-to-end workflow by
  1.4×, and the machine, the BLAS both stacks link, and the presence of `presto`
  are all load-bearing — R linked against Accelerate/vecLib is a different
  measurement from the reference BLAS it ships with.

### Added

- **`split_by` on `dim_plot`, `feature_plot` and `vln_plot`.** Seurat uses three
  *different* mechanisms for this, which is the part worth getting right; each
  was probed against Seurat 5.5.1 rather than assumed.

  `DimPlot` uses `facet_wrap`: one panel per level holding only that level's
  cells, with `scales = "fixed"`. Both the axis limits and the group colours are
  therefore computed across all cells and shared, because panels are only
  comparable if a position and a colour mean the same thing in each.

  `FeaturePlot` builds a features x levels grid. The colour scale is computed per
  feature over all cells and shared along the row — per-panel scales would make
  two very different levels look alike, each filling its own range.

  `VlnPlot` does not facet at all. `split.plot = FALSE` is its default, and it
  says so itself: "Separate violin plots are now plotted side-by-side". So the
  levels are **dodged** within each group's x position and coloured by level,
  with the group carried by position. The offsets match ggplot's dodge geometry.

  Every existing figure is byte-identical; the feature is purely additive.

### Fixed

- **`vln_plot` drew the wrong violin, three ways.** All three were checked
  against R 4.6.1 / Seurat 5.5.1 running locally, not against recollection of
  what Seurat does.

  **The bandwidth was 2.3x too wide.** The density used scipy's `"scott"` rule,
  which scales the sample standard deviation. R's `stats::density` — and so
  `geom_violin`, and so Seurat — uses `bw.nrd0`, which takes
  `min(sd, IQR/1.34)`. Expression is zero-inflated, so the IQR term is much the
  smaller, and measured against R on zero-inflated draws scipy's bandwidth came
  out 2.0-2.5x wider. The effect is over-smoothing that flattens the spike at
  zero, which is the shape of the distribution. `_bw_nrd0` now reproduces R to
  5e-13 across seven cases including both zero-spread fallback branches.

  (`bw.nrd0` divides the IQR by **1.34**. The neighbouring rule `bw.nrd`, which
  R also ships, uses 1.349 — taking that one is a silent 0.67% error wherever
  the IQR term wins. The first version of this fix had exactly that bug, caught
  by diffing against R.)

  **The violin was not trimmed.** `geom_violin(trim = TRUE)` limits the density
  to the observed range; an untrimmed gaussian KDE tails off past it, so every
  violin extended below zero where expression cannot go.

  **Points were off by default.** `pt_size` defaulted to `0`. Seurat's `VlnPlot`
  passes `pt.size = NULL`, which `ExIPlot` resolves through `AutoPointSize` —
  `min(1583/n, 1)` — so points are shown and shrink as the cell count grows.
  `pt_size=None` is now the default and follows that rule; `pt_size=0` still
  omits them.

  The violin outline now matches `geom_violin(scale = "width", trim = TRUE)`'s
  own computed polygon to 0.2% of full width, with the support equal to the data
  range exactly. Nine tutorial figures are regenerated; they are the nine drawn
  by the six generators that call `vln_plot`, and no others moved.

  Two additions fall out of the rewrite: `violin_width` sets the width of a full
  violin, and `jitter_seed` (default `0`) makes the point jitter reproducible so
  a committed figure redraws identically.

  Still deliberately different from Seurat: the median bar. `geom_violin` draws
  none, and this keeps drawing one.

### Added

- **`ridge_plot` warns when an explicit `figsize` is too small for the group
  labels**, instead of silently returning a figure with one panel's labels
  printed across its neighbour. Ridgeline labels sit outside the axes, so a
  panel is wider than its axes by the length of the longest label; when the
  canvas cannot fit that, matplotlib overlaps the panels rather than erroring.

  The warning names the computed default, which a 162-configuration sweep — up
  to 12 groups, labels as long as `"Haematopoietic stem cell"`, every `ncol` —
  found collision-free, and a test asserts the suggested size actually resolves
  the collision. Recommending it beats scaling the caller's size by some
  function of the overlap, which can still collide.

  No layout engine fixes the underlying case: `constrained_layout` overlaps by
  slightly *more* here and reports "axes sizes collapsed to zero", because the
  space genuinely does not exist. The default path is unaffected and pays no
  cost — the check only runs when `figsize` was passed.

### Fixed

- **The categorical palette repeated colours, so two clusters could render
  identically.** `_PALETTE_36` was named for 36 entries but held only 30
  distinct ones — `#A3A500` sat at both index 14 and index 29, and five more
  colours were doubled in the last five slots. `_palette` sliced that list for
  any `n <= 36` and only fell through to a `tab20` ramp above it, so an object
  with 30 to 36 groups drew two of them in exactly the same colour, silently.
  That is a wrong plot, not an aesthetic one: nothing on the figure said which
  cluster was which.

  The list is gone. `hue_pal(n)` now computes the ramp the way ggplot does —
  `n` evenly spaced HCL hues at c=100, l=65, the polarLUV-to-sRGB conversion
  written out so R's per-channel `fixup = TRUE` clamp is reproduced rather than
  approximated. It cannot run out and it cannot repeat.

  It is also *more* faithful, not just safer. ggplot spreads the hue circle
  across however many groups there are, so the colours for 9 groups are not the
  colours for 8 plus one more. The old list had been built by concatenating
  several such runs, which is where the duplicates came from — and it therefore
  matched Seurat only at n=8. `hue_pal` matches at every n, verified exact
  against R for n = 1-6, 8 and 9.

  **This changes existing figures.** Any plot coloured by group where the group
  count is not 8 gets different (correct) colours. Numbers, ordering and layout
  are untouched.

- **Only `feature_plot` rasterised its points, and it did so unconditionally.**
  Every other scatter drew one vector path per cell, so a PDF or SVG of a
  100k-cell `dim_plot` embedded 100k circles. `dim_plot`, `feature_scatter`,
  `variable_feature_plot`, `image_dim_plot`, `image_feature_plot`,
  `spatial_dim_plot` and `spatial_feature_plot` now take `raster=` alongside
  `feature_plot`, defaulting to `None` — which resolves to Seurat's own rule,
  rasterise above 100,000 points. PNG output is unaffected either way.

### Added

- **A theme layer: `set_theme`, `theme_context`, `get_theme`, `reset_theme`.**
  The module named absolute point sizes at 40 call sites (`fontsize=8` twelve
  times, `fontsize=9` ten times, and so on), so changing the house style meant
  editing the source. Text now scales from one base size through named roles,
  and `set_theme(base_size=13, style="seurat")` moves all of it at once.

  `base_size` also writes `rcParams["font.size"]`, because the roles only cover
  text this module sizes explicitly — axis and tick labels are matplotlib's, and
  without that a larger base grew the titles and left the axis furniture at
  10pt.

  Two style presets ship: `"seurat"` (cowplot's look, which is what Seurat
  draws) and `"minimal"`. Neither is applied unless asked for; the default
  touches no rcParams at all.

  The default `base_size=10` reproduces the previous absolute sizes exactly —
  0.8 x 10 == 8, and so on. Verified by rendering twelve plots on both sides of
  the change with the old palette pinned: all twelve came out byte-identical,
  which is also what isolates the palette above as the only behavioural change.

- `hue_pal(n)` is public — the ggplot/Seurat discrete colour scale, useful for
  matching group colours in a figure drawn outside truecell.

### Changed

- **CI installs from `uv.lock`, and so should you.** The test matrix ran
  `uv pip install -e ".[all]"`, which ignores the lock and resolves fresh
  against the `>=` floors in `pyproject.toml` — so CI, and every contributor,
  could be on a different scientific stack from the one the committed tutorial
  figures were drawn with.

  That is not hypothetical. Rebuilding a development environment moved
  umap-learn, scikit-learn and NumPy forward, and ten CITE-seq figures shifted
  by up to 11% of their pixels while **every** number the vignette asserts
  stayed identical — Pearson 0.9847, 99.29% label concordance, 16 and 21
  clusters, the whole per-cell-type weight table. Clustering runs off the SNN
  graph; the UMAP embedding is only ever displayed. So the figures drift and no
  anchor reports it.

  **`uv.lock` was itself gitignored**, which is the same bug one level down: a
  lock only its author has is not a lock. It is committed now. The usual advice
  to leave a library's lock out of the repository is about the *published*
  package and still holds — what a user installs is set by the `>=` floors in
  `pyproject.toml`, which this does not touch. It constrains the development and
  CI environment, and that environment has an output: the committed figures.

  `uv sync --all-extras --locked` now installs both matrix legs, and `--locked`
  fails rather than re-resolving if `uv.lock` has fallen behind
  `pyproject.toml`. `docs/installation.md` and the `truecell-dev` skill point at
  the same command, so figures are regenerated from the versions CI tested.

- **A weekly job resolves dependencies fresh, and fails when they break us.**
  Pinning CI to the lock gives up what the unpinned install did for free:
  noticing that a new numpy or pandas has broken the package a user installing
  today would get. `freshdeps` is that check, moved rather than dropped — it
  ignores the lock, runs the suite, and **fails loudly** instead of reporting
  advisorily, because a `|| true` here would be a green tick on a check that had
  stopped checking. It runs on a schedule and on demand, not per pull request,
  so upstream breaking is never mistaken for the pull request breaking.

  It resolves under both 3.12 and 3.13, matching the `test` matrix — an upstream
  release can break one interpreter and not the other, and a canary that only
  resolved under 3.12 would stay green through it. The legs do not fail fast,
  because which legs went red is the diagnosis: one is an interpreter problem,
  both is the package.

  The distribution job deliberately still installs the wheel *unlocked*: it
  exists to prove a plain `pip install truecell` works for a real user, and
  pinning it would defeat the point.


## [1.0.0] - 2026-07-29

The rename release. `shanuz` became `truecell`, and the version moves to 1.0.0
rather than continuing the 0.x line: `shanuz` 0.9.0 is the last release under
the old name and `truecell` 0.9.0 was published from the same code before the
rename settled, so neither number was available to carry this. It is the same
codebase, renamed and re-verified, not a maturity claim -- the API is the one
0.9.0 shipped.

### Changed

- **The package is renamed from `shanuz` to `truecell`.** This is a breaking
  change and there is no compatibility shim: `import shanuz` will not work, and
  the top-level class is `Truecell`, not `Shanuz`. Every import, every skill
  directory, the documentation site and the logo assets move with it.

  `shanuz` remains on PyPI at 0.9.0 and is not being withdrawn, but it will not
  receive further releases; new versions are published as `truecell`. The
  GitHub repository was renamed in place rather than forked, so stars, forks,
  issues and pull requests carry over and the old URL redirects — including for
  `git clone` and `pip install git+…`. Clones with an existing `origin` keep
  working through that redirect, though `git remote set-url` is worth running.

  The logo changed with the name. The mark was a lowercase `s`; it is now a
  lowercase `c`, and the wordmark was reset in the new name — which meant
  drawing five letterforms (`t`, `r`, `e`, `c`, `l`) that the six letters of
  `shanuz` had never needed. The two-lobe colour split moved to the `c`, the
  only letter in `truecell` that is a single unbroken arc and so the only one
  whose midpoint is a non-arbitrary place for the colour to change.

### Fixed

- **The sdist shipped the tutorial data, and shipped a different amount of it
  every time.** `docs/tutorials` is a symlink to `tutorials/`, hatchling
  follows it, and the tutorials write their intermediates into the directory
  they live in — the BPCells stores, the `.lazy` matrices, the R handoff CSVs.
  `.gitignore` covers all of those, but an sdist is not built from git, so they
  were being packaged. The published `shanuz` 0.9.0 sdist is 23.5 MB against a
  0.24 MB wheel for that reason, and a build on a machine that had just run the
  tutorials produced 63 MB: the same version number, a different tarball,
  depending on the disk it was built from.

  `[tool.hatch.build.targets.sdist]` now lists its contents explicitly — the
  package, the tests, and the top-level metadata. The sdist is 532 KB. The
  wheel is unaffected; it was always scoped by `packages = ["truecell"]`.

  `tests/test_packaging.py` builds an sdist and looks inside it rather than
  asserting on the configuration, which would pass just as happily against a
  broken artifact.

### Added

- **A logo** (`docs/assets/logo/`), generated by `tools/make_logo.py` rather
  than drawn — the mark is a point cloud whose density traces a lowercase `c`,
  for `cell`. Building a picture out of dots is the nod to Georges Seurat, the
  pointillist the R package is named for. The `c` is two arcs meeting at the
  waist in two colours: the two implementations, one shape. It is also the
  letter the wordmark's own `c` draws, so the mark is a letter of the name
  enlarged rather than an ornament beside it. Ships as a mark, a horizontal lockup, a wordmark,
  a hex sticker, a simplified single-stroke glyph for sizes below about 48px
  where the dots silt up, and favicons; each in a variant for a light ground and
  one for a dark. Colours are the documentation site's, unchanged, so the two
  are one system. The site now carries it as its header logo and favicon, and
  the README as a `<picture>` that follows GitHub's light and dark modes.

- **Agent skills for LLM-assisted work with the package** (`skills/`). Ten
  skills in the [Claude Agent Skills](https://docs.claude.com/en/docs/agents-and-tools/agent-skills/overview)
  format — plain Markdown with YAML frontmatter, so they are equally usable as
  context for any other model. A router (`truecell`) carrying the API contracts
  that break code silently, bundled with a full signature-and-Seurat-equivalent
  API map and an object-model reference; then one skill per area: `workflow`,
  `differential-expression`, `integration`, `multimodal`, `spatial`, `at-scale`,
  `plotting`, `from-seurat`, and `dev` for working on the package itself.

  The content is aimed at the mistakes a model actually makes against this API
  rather than at re-describing the docs: that analysis functions mutate in place
  and return `None` (so `obj = normalize_data(obj)` leaves you holding `None`),
  that `dims` is 0-based, that matrices are features × cells, that the generics
  are not top-level, and — in each domain skill — which differences from Seurat
  are deliberate and must not be "fixed". Every signature, default and measured
  number in them was derived from the installed package or from a recorded R
  comparison; a validation pass resolves each `truecell.*` and `generics.*` name
  in all thirteen files against the live package.

  `.claude/skills` is a symlink to `skills/`, so Claude Code discovers them when
  run in this repo — the same idiom `docs/tutorials` already uses, and for the
  same reason: one copy, not a second one that drifts.

### Fixed

- **The API reference claimed the whole API is exported from the top level.**
  `docs/api/index.md` opened with "Everything on these pages is exported from
  the top level", which is true for eleven of the thirteen pages and false for
  two. 66 of the 73 public generics live only on `truecell.generics`, so
  `truecell.features(obj)` — the call the sentence invites — raises
  `AttributeError`; the loaders on the Loading data page are likewise
  `truecell.io.read_10x`, `truecell.datasets.pbmc3k`,
  `truecell.compat.anndata.as_anndata`. Rewritten to say *most*, name both
  exceptions, and list the seven generics that genuinely are re-exported.
  `tests/test_docs.py` now pins the counts, since prose is the one thing
  `mkdocs build --strict` cannot check.

- **`tutorials/README.md` documented only 10 of the 18 tutorials.** The
  overview table at the top listed all 18, but the detailed walkthrough
  sections stopped after Tutorial 10 and jumped straight to the API quick
  reference — so the eight tutorials added in Waves 2 and 3 (the object
  model, dimensional-reduction extras, sketching, the spatial container and
  Moran's I, the DE test suite, out-of-core `LazyMatrix`, Visium, and anchor
  internals) had no written section, on GitHub or on the
  [docs site](https://genomicai.github.io/truecell/tutorials/). Added all
  eight, in the same format as the rest.

- **Most figures on the docs site 404'd.** MkDocs re-anchors relative paths
  written in Markdown syntax onto the built page, which under
  `use_directory_urls` sits a directory deeper than its source — but it passes
  raw HTML through untouched, and the vignettes write most of their figures as
  `<img>` inside HTML tables so the R and the Python plot sit side by side.
  Those resolved one directory too deep: 110 of the site's 133 figures were
  broken, and the ten vignettes built entirely out of those tables showed no
  images at all. Added a build hook (`tools/mkdocs_html_relpaths.py`) that
  applies the same rewrite to raw `<img src>`, so the one path in the source
  stays correct both on the site and on GitHub, where the vignettes are also
  read. A reference with no file behind it is now a warning, which
  `mkdocs build --strict` turns into a failed CI build.

  The existing figure-existence test only understood Markdown image syntax, so
  it was blind to 126 of the 149 references it was meant to be guarding; it now
  reads both syntaxes.

## [0.9.0] - 2026-07-27

Work from six milestones — reference mapping, extra reductions, pseudobulk DE,
spatial, scale, and the specialized assays — plus one breaking fix, plus the
tutorial fidelity infrastructure that followed (measured bands, staleness
guards on the R-comparison reports). All of it was on `main`; as of this
release, all of it is on PyPI.

### Added

- **A documentation site.** MkDocs + Material + mkdocstrings, built from `main`
  and published to GitHub Pages, at
  [genomicai.github.io/truecell](https://genomicai.github.io/truecell/). The API
  reference is generated from the docstrings — which is the point: eighteen
  tutorials' worth of hard-won fidelity notes lived in them and rendered
  nowhere. Alongside it, four hand-written pages (overview, installation, a
  quickstart whose every line was executed to produce the output it shows, and
  **Fidelity**, which collects how the port is checked against R, what the
  checking has caught, and the differences that are real), plus all eighteen
  vignettes and their figures. `docs/tutorials` is a symlink to `tutorials/`, so
  there is one copy of each vignette rather than a docs copy that drifts.

  **The blocker recorded for this item was not real.** `ROADMAP.md` said
  mkdocstrings resolves annotations and that `typing.get_type_hints()` raising
  `NameError` on the plotting and `graph`/`neighbor` signatures would stop the
  site on day one. It still raises, on 19 callables — but mkdocstrings reads
  annotations statically through griffe, without importing the module, so those
  signatures render and cross-link *because* the `if TYPE_CHECKING:` imports are
  there. Measured rather than assumed, and written up on the Fidelity page.

  Building it surfaced defects the site was the first consumer to notice:

  - **Three `Returns` sections were being parsed as parameters.** `sctransform`,
    `add_module_score` and `composition_test` each ended their parameter list
    with a bare `Returns ...` sentence at the same indentation, so a NumPy
    parser read it as another parameter and the functions documented no return
    value at all. `composition_test` also had its eleven output column names
    parsed as eleven parameters.
  - **Every one of the 370 documented parameters put its description in the
    type slot.** The convention across the package is `name : what it does` —
    prose, never a type, because the types are in the signatures. NumPy format
    reads that slot as the type, so the site printed "min features a cell must
    have to be kept" as `min_features`'s type and left its description empty.
    Fixed in `tools/griffe_sphinx_roles.py`, a build-time translation, rather
    than by rewriting 370 lines of source that are not wrong.
  - **129 Sphinx cross-reference roles rendered as literal `:func:` text.** The
    same extension turns them into real links, but **only** when the target is
    one the site actually publishes; anything else degrades to a code span,
    because `--strict` treats an unresolvable link as a failure.
  - **Fifteen `Slots` blocks collapsed into one run-on line.** Markdown joins
    consecutive lines, so an aligned column block became a paragraph. Rewritten
    as bullet lists in the source, which reads better under `help()` too.
  - **Two heading anchors in `xenium_spatial_tutorial.md` were dead** under
    python-markdown's slugger while being correct on GitHub. Fixed by adopting
    GitHub's slugger site-wide, so one set of links works in both places.

  `tests/test_docs.py` asserts the parts that rot silently: every public export
  appears on an API page, every `:::` directive names something that still
  exists, no symbol is rendered twice, every nav entry and every vignette figure
  resolves, and the whole site builds under `--strict`. All nine mutations of
  those guards were killed.

- **The two R-comparison numbers that were allowed to move are now asserted
  bands, and the reports refuse a stale R reference.** `deseq2`'s overlap with
  Seurat's top 50 and JackStraw's PC cutoff both differ from R for understood
  reasons — pseudobulk against per-cell in one case, a seeded permutation
  against R's loop-indexed one in the other — and both were recorded as prose.
  Prose does not fail, so a genuine regression landing inside the expected
  spread read as ordinary variation. `tutorials/bands.py` gives each number a
  `Band` with a stated reason; `--report` prints the verdicts and **exits
  non-zero** outside them. The bands are measured, not guessed: a 60-seed sweep
  of `jack_straw` (keeps of 12/13/14/15 for 2/28/11/19 seeds against R's
  deterministic 13) and 20 resampled pseudo-replicate splits for `deseq2`
  (20–26, median 22). The seven cell-level DE tests get exact bands, so one
  dropped gene out of the top 50 is now a failure.

  Three defects surfaced while wiring it up, all the same shape — an R
  reference silently older than the handoff it answers:

  - **`pbmc3k_de_tutorial.py --report` compared across runs without noticing.**
    On the working copy the Python tables were from 25 July and the R tables
    from 19 July, taken on a *different* cluster assignment, and the report
    printed a full parity table with `wilcox` at 48/50 and a p-value Spearman of
    0.907 — indistinguishable from a regression in the port. Re-run against a
    matching reference, `wilcox` is 50/50 at Spearman 1.000000. `pct.1`/`pct.2`
    are counts over the shared cells with no statistics in the way, so they now
    gate the comparison: they had differed for 12,491 of 13,712 genes.
  - **`pbmc3k_dimreduc_tutorial.py` NaN-filled instead of failing.** `_read`
    reindexes R's embedding onto the Python cell order, which fills an absent
    barcode with `NaN` rather than raising; every correlation downstream would
    have printed as `nan`. The feature check is now set equality rather than
    one-sided containment — an R run holding *extra* features passed before.
  - **Running `pytest` corrupted the R handoff.** `prep` wrote
    `figures_dimreduc/hvg_features.txt` and `cells.txt` unconditionally, so the
    test suite's synthetic fixtures replaced the 2,000 real HVGs with 100 genes
    named `GENE171` and the 2,700 barcodes with `CELL0..CELL119` — which
    `pbmc3k_dimreduc_verify.R` reads. `prep` now takes `out_dir`.

  Both vignettes are refreshed against re-run R references. The dim-reduction
  basis check improves from `median |r| 0.9759, matched through PC 15` to
  `1.0000, matched through all 20`: the old figure was not PCA disagreement at
  all, but 6 of the 2,000 HVGs having drifted across the selection boundary
  since the reference was built. All eight mutation trials against the new
  guards were killed.

- **The PBMC 3k and PBMC 8k tutorials now have numeric handoffs against R
  Seurat, closing the last two compared entirely by eye.** Every R panel in the
  PBMC 3k walkthrough links a canonical satijalab.org image, so nothing failed
  if the numbers behind those pictures drifted. `pbmc3k_verify.R` now writes
  per-cell QC and PCA keyed by barcode, per-gene VST statistics, the marker
  table and a set of scalar anchors; `pbmc8k_subclustering_verify.R` writes the
  global cell table and the T/NK compartment's membership. Both tutorials gained
  a `--report` that compares them. Neither side is pinned to the other — both
  run their own pipeline from the same 10x bytes, which is what makes the
  comparison mean anything.

  PBMC 3k against Seurat 5.5.1: **the same 2,638 barcodes** survive QC (nCount
  and nFeature exact, percent.mt to 5.3e-15), the VST means agree to 4.8e-14,
  **1,998 of 2,000** variable features are shared, PCA over the 10 dims the
  clustering uses matches at **|r| 0.9988** with no reordering, the kNN graph is
  52,760 edges on both sides, and the clusters agree at **ARI 0.938**
  (8 vs 9 — the one Seurat has and truecell does not is a 32-cell dendritic-cell
  population whose cells land, all 32, in truecell's CD14+ Mono cluster).

  PBMC 8k: **the same 7,475 barcodes**, global clusters at **ARI 0.977**, and
  the T/NK compartment handed to the subclustering stage matches at **Jaccard
  0.9991** — 4,631 of 4,635 cells are the same barcodes. Subclusters then agree
  at ARI 0.916 and the subset labels at 98.2%. The compartment is compared by
  barcode on purpose: everything in stage two is conditioned on which cells
  stage one selected, so a compartment of the right size drawn from the wrong
  clusters would pass a count check and make every later number incomparable.

  Two stale claims fell out. `tutorials/README.md` recorded "Clusters at
  resolution 0.5: 9 ✅" and "All 6 canonical cell types recovered … DC ✅" for
  PBMC 3k; truecell finds 8 and does not separate DC on that dataset. Both, and
  the vignette's "**9 clusters** in both R and Python", are now the measured
  numbers with the provenance traced from the LOESS fit down to the 286 SNN
  edges that move the boundary. PBMC 8k runs the *opposite* way — there truecell
  splits Seurat's merged Platelet/DC cluster in two — so neither run is
  uniformly finer, which the docs now say.

- **The CITE-seq tutorial now compares the CLR transform and the WNN weights,
  per protein and per cell.** `cbmc_citeseq_verify.R` dumps the per-protein CLR
  summary and the per-cell modality weights **keyed by barcode**; `--report`
  compares them. Keying by barcode is the point: a mean-per-cell-type table asks
  two different cluster partitions the same question and cannot separate "the
  weights differ" from "the labels differ".

  Measured against Seurat 5.5.1: ADT CLR agrees to **4.2e-15** on every
  statistic, per-cell ADT weight correlates at Pearson **0.9847** (Spearman
  0.9816, median abs diff 0.0152) over 8,617 shared barcodes, cell-type labels
  are **99.29%** concordant, and cells, genes, proteins, RNA clusters and WNN
  clusters all match exactly.

  **This settles the progenitor question the vignette had left open.** It
  recorded progenitor 0.06 away from Seurat where every other cell type agreed
  to 0.02, and said explicitly that the small-population-noise explanation was
  "a reading, not something this tutorial establishes". Re-grouping truecell's own
  weights by R's labels puts progenitor at **0.283** against R's 0.285 — the
  weights agree; 61 of 8,617 cells sit on the progenitor/erythroid boundary and
  land differently. Not a WNN difference.
- **The SCTransform tutorial now compares the fitted model, not just the
  figures.** `pbmc3k_sctransform_verify.R` dumps Seurat's own
  `SCTModel.list[[1]]@feature.attributes` plus the ranked variable features and
  the clips; the Python side writes the same table and
  `--report` puts them side by side, per gene. This was the highest-risk gap in
  the suite: tutorials 1-4 were compared by eye, and SCTransform is where a
  four-part defect once hid behind a perfectly plausible UMAP.
- `sctransform` now stores the **whole fitted model** on the SCT assay's
  `meta_data`, under Seurat's column names: `residual_mean`, `detection_rate`,
  `(Intercept)` and `log_umi` join the existing `residual_variance`, `theta` and
  `gmean`. The regularized intercept and slope — the model itself — previously
  could not be inspected at all.

  Measured over all 12,572 modelled genes against Seurat 5.5.1: `detection_rate`
  and `gmean` agree to 5.6e-16 and 1.2e-12, `(Intercept)` and `theta` both rank
  identically (Spearman 1.0000), the 3,848 genes v2 declares non-overdispersed
  are exactly the same set (Jaccard 1.0000), and residual variance ranks at
  0.9986. `residual_mean` is the one column that does not track by rank
  (Spearman 0.71, Pearson 0.99) and the one nothing downstream reads.

### Changed

- **BREAKING: `find_variable_features` now writes the column names
  `HVFInfo()` returns.** On an Assay5 the per-feature statistics land in
  `assay.meta_data`, which — unlike SeuratObject, where they sit behind a
  `vf_vst_counts_` prefix that `HVFInfo()` strips — *is* the user-facing table.
  It spelled them `means` / `variances` / `variances.standardized` against
  Seurat's `mean` / `variance` / `variance.standardized`, so the same quantity
  read differently in the two languages and the PBMC 3k handoff had to rename
  all three on the way out for the join to work. Now:

  | method | columns |
  |---|---|
  | `"vst"` | `mean`, `variance`, `variance.expected`, `variance.standardized` |
  | `"mvp"` / `"dispersion"` / `"mean.var.plot"` | `mvp.mean`, `mvp.dispersion`, `mvp.dispersion.scaled` |

  Code reading `meta_data["means"]` and friends must be updated; the old names
  are gone rather than aliased, since keeping both is what let the divergence
  live in the object unnoticed. `highly_variable` is unchanged — it is truecell's
  own flag, and `HVFInfo(status = TRUE)`'s `variable` has no other counterpart.

  Two things fall out of the rename. **`variance.expected` is new**: the vst
  LOESS fit was computed, used to standardize, and then discarded, so nothing
  downstream could tell a genuinely variable gene from one sitting where the fit
  was poor. On PBMC 3k it agrees with Seurat to **2.50e-2 relative** against
  `variance.standardized`'s **2.56e-2** — the two carry the same disagreement,
  as they must, since the standardization is proportional to its reciprocal.
  That is the whole of the VST gap, now attributable: the mean and the observed
  variance match to 1.5e-14 and 5.1e-14, so what the two tools disagree about is
  the LOESS fit and nothing else. And **the mvp path no
  longer writes vst's names**: it had been storing scaled dispersions in a
  column called `variances.standardized` and the raw variance in one called
  `variances`, neither of which is a quantity `HVFInfo(method = "mvp")` reports.
  Those values differ from Seurat's in definition as well as in name — truecell
  computes them on log-normalized data where Seurat round-trips through
  `expm1` — so this fixes the labels, not the numbers.

  `variable_feature_plot` reads the stored statistics and silently falls back to
  recomputing a raw dispersion when it cannot find them, so a consumer left on
  the old spelling would have kept drawing a plot — a different one, on a
  different axis, with no error. `tests/test_hvf_column_names.py` pins the
  column names against a recorded Seurat 5.5.1 probe, pins `variance.expected`'s
  *contents* through the identity `variance.standardized = variance /
  variance.expected` (exact wherever the clip does not bite), and asserts the
  plot takes the stored-statistics branch. The PBMC 3k handoff now carries
  `var.expected` on both sides, which is what separates "the standardization
  drifted" from "the LOESS fit did".
- **The SCTransform vignette's ±1 cluster gap is closed and its docstring
  corrected.** The vignette described truecell resolving 13 clusters against
  Seurat's 12, blamed on the RNG and the differing clustering libraries. Both
  arms now agree exactly — 12 under SCTransform, 11 under LogNormalize — which
  PR #55's graph work closed rather than anything in SCTransform. Separately,
  `truecell/sctransform.py`'s module docstring claimed 99.7% variable-feature
  agreement and theta at 0.96; the reproducible comparison measures 97.1% and
  Spearman 1.0000. The docstring now carries the numbers the tutorial prints.
- **The object-model tutorial's R reference now uses exact neighbours.**
  `pbmc3k_objects_verify.R` called `FindNeighbors` with Seurat's default
  `nn.method = "annoy"`, which is approximate, while truecell's neighbour search
  is exact — so the graph anchors compared two different neighbour tables and
  reported a difference belonging to annoy rather than to either object model.
  It cost 182 SNN edges (199,434 against 199,616). Pinning `nn.method = "rann"`
  makes both sides exact, and the tutorial now matches **91 of 91** anchors,
  up from 90. Confirmed two ways: Seurat under `rann` returns 199,616 directly,
  and feeding Seurat's own `rann` indices into `_build_snn` reproduces both the
  count and the weight sum.
- `objects_vignette.md`, `tutorials/README.md`, `ROADMAP.md` and the tutorial's
  own docstring described the symmetrised kNN graph and the dropped SNN
  self-edge as open. Both were fixed below; the text and the kNN-degree figure
  now record them as closed.

### Fixed

- **One test had been shadowed by a same-named copy and never ran.**
  `test_anchors_seurat_parity.py` defined
  `test_pca_loadings_are_exact_not_randomized` twice; Python keeps the second,
  so the earlier one — which additionally proves sklearn's *randomized* solver
  disagrees on the trailing PCs, i.e. that the exact SVD matters at all — was
  collected by nothing. Renamed and now runs (and passes).
- **`sctransform(vars_to_regress=...)` was tested against no baseline.** The
  guard asserted only that the residuals come back uncorrelated with the
  covariate, which is equally true when there was never any covariate signal to
  remove; it computed a `before` from a *different* object built from
  un-injected counts and then never asserted on it. It now runs SCTransform
  twice over the same injected counts and requires the unregressed residuals to
  carry the signal (0.25) before requiring the regressed ones not to (0.00).
- **`find_markers` named the missing ident in one error and not the other.** An
  empty `ident_2` raised a constant `"No cells found for comparison group."`
  while the `ident_1` branch named what it looked for. Both now name it, and
  the `ident_2=None` case says there is nothing left outside `ident_1` rather
  than reporting a parameter the caller never passed.
- **`ruff check` is clean, at both scopes** — 51 → 0 in `truecell`, 201 → 0 for
  the repo. Mostly unused imports left behind by the Assay5 refactor, plus dead
  locals and semicolon-joined statements. Two of the dead locals were computed
  colour maps in `vln_plot` and `dim_plot` that nothing read, and one was a
  `v3` layout flag in `read_10x` that no branch consumed. The 121 `E402`s in
  `tests/` and `tutorials/` are the deliberate `sys.path` bootstrap those files
  need to run from a clone, and are now ignored by scope in `pyproject.toml`
  rather than by 121 scattered `# noqa`. Note CI resolves **ruff unpinned**,
  which currently means 0.16.0 and a much larger default rule set (PEP 604
  annotations, import sorting); this entry is measured against 0.15.20.

- **Any plot with more than 36 groups raised `AttributeError` on matplotlib
  3.9 or newer.** `_palette` fills the first 36 colours from a fixed list and
  falls back to a colormap past that, and the fallback called
  `plt.cm.get_cmap(name, lut)` — deprecated in 3.7 and **removed in 3.9**. The
  project has supported `matplotlib>=3.7` throughout, so on any current install
  the branch was dead code that crashed the moment it was reached. Nine plotting
  functions route through it; no test had ever asked for that many groups. It
  now uses `.resampled`, the documented replacement, which reaches back to 3.6
  and so works across the whole supported range.
- **A layerless v5 assay came back as `KeyError: None`.** `Assay5.default_layer`
  is `None` when the assay holds no layers, and the two layer getters — in
  `preprocessing` and in `plotting` — indexed the layer dict with it directly.
  Both now raise `ValueError("No layers available.")`, matching what
  `Assay5.layer_data` has always said for the same condition.
- **`multiseq_demux` and `_integrate_anchor_reduction` rebound their own
  parameters**, the same idiom as the dataset loaders below; both use a local
  now. No behaviour change, but neither `multiseq_demux`'s `qrange` nor
  `integrate_layers`' single-element `group_by` list had any test coverage, so
  both are now pinned. This clears the last of the package's type-checker
  errors: **`mypy truecell` reports none**, down from 44.

- **`cbmc_citeseq` reported an unrelated error when the species filter matched
  nothing.** A `species_prefix` that no gene starts with — the wrong one, or a
  file whose row labels are not prefixed — left every chunk empty and surfaced
  as scipy's `blocks must be 2-D, and some must be sparse` from `sp.vstack`,
  which names neither the file nor the prefix that caused it. It now raises a
  `ValueError` naming both.
- **The four oldest dataset loaders rebound their `data_dir` parameter to a
  `Path`.** `pbmc3k`, `pbmc8k`, `cbmc_citeseq` and `xenium_mouse_brain` assigned
  a `Path` back over a parameter declared `Optional[str]`, which was most of the
  package's remaining type-checker noise (33 of 44 errors, now 11). They use a
  local `Path` like the newer loaders alongside them. No behaviour change — but
  nothing had ever checked that an explicit `data_dir` was honoured at all, so
  that is now covered, along with the RNA chunk stitching every real
  `cbmc_citeseq` load depends on and none of the tests reached.

- **The `mvp` statistics were three different quantities under Seurat's
  names.** PR #64 renamed the dispersion path's columns to `mvp.mean`,
  `mvp.dispersion` and `mvp.dispersion.scaled`; the numbers underneath were not
  what `HVFInfo(method = "mvp")` returns. `CalcDispersion` calls `FastExpMean`
  and `FastLogVMR`, and both **undo the log first**:

      mvp.mean       = log1p(mean(expm1(x)))
      mvp.dispersion = log(var(expm1(x)) / mean(expm1(x)))     # sample variance

  truecell took the mean and variance of the log-normalized values directly, with
  an epsilon inside each logarithm. On PBMC 3k its `mvp.mean` column ran 0–2
  where Seurat's runs 1–7. Three further divergences fell out of the same
  function: the bins were **equal-frequency percentiles of `log(mean)`** rather
  than R's 20 **equal-width** bins across the mean's range, which changes every
  z-score because the scaling is per bin; a bin holding a single gene was
  scored **0** where R's `sd` of one value is `NA`; and the within-bin standard
  deviation used `ddof=0` against R's `sd`. Now verified against Seurat 5.5.1
  on all 13,714 PBMC 3k genes — `mvp.mean` 8.9e-16, `mvp.dispersion` 2.2e-15,
  `mvp.dispersion.scaled` 5.3e-15, and the one `NaN` lands on the same gene.
- **`mean.cutoff` and `dispersion.cutoff` were accepted and discarded.** Seurat
  has *two* selectors here, not one: `MVP` (`"mvp"` / `"mean.var.plot"`) keeps
  every gene inside both cutoffs and ignores `nfeatures`, while `DISP`
  (`"dispersion"` / `"disp"`) takes the top `nfeatures` and ignores the cutoffs.
  truecell ran the second for every spelling, so `mean.var.plot` returned exactly
  `nfeatures` genes under a name that promises a cutoff — 2,000 on PBMC 3k
  against Seurat's **1,006**. Both selectors also rank by the **raw**
  dispersion; truecell ranked by the scaled one, which reorders the list. All
  four spellings now return Seurat's features in Seurat's order. `"disp"` is
  newly accepted, and `num_bin` / `binning_method` are exposed.
- **`variable_feature_plot` ignored the mvp columns.** It looked for the vst
  statistics and, not finding them, fell through to recomputing
  `E[x²] − E[x]²` off the data matrix — a third quantity, on a third scale,
  drawn without complaint under a y axis reading "Dispersion". It now plots
  `mvp.mean` against `mvp.dispersion` as `VariableFeaturePlot` does.
- **Re-running `find_variable_features` with another method left the previous
  method's columns behind.** SeuratObject can hold both because it namespaces
  them by method and layer (`vf_vst_counts_mean`) and makes you name one to read
  them back; truecell's `meta_data` has a single flat name per statistic. A vst
  run followed by an mvp run left `variance.standardized` sitting beside an mvp
  `variable_features` list it did not describe — and that is what made
  `variable_feature_plot` draw the vst figure over the mvp genes. Whichever
  method runs now owns the table.
- **`add_module_score` read the expression matrix once per gene, and was 100×
  slower than it needed to be.** Each gene's row was pulled out on its own
  (`mat[i, :]` inside a list comprehension) and the stack handed to `np.mean`.
  Every assay layer here is **CSC**, so slicing a single row walks the whole
  column-major matrix: on the THP-1 ECCITE data (18,381 × 20,729, 69.5M
  nonzeros) that is ~22 ms per gene, and the default `ctrl=100` draws a couple
  of thousand control genes. **50 of 51 profiled seconds** were inside one scipy
  call, `get_csr_submatrix`, invoked once per gene. Now one row selection per
  gene set, transposed to CSR so the rows are summed in the order they were
  asked for:

  | | before | after |
  |---|---|---|
  | `cell_cycle_scoring` (THP-1, 2 programs) | 168.4 s | **0.90 s** |
  | `add_module_score` (30-gene program) | 51.3 s | **0.51 s** |

  R's `CellCycleScoring` takes ~12 s on the same data, so truecell now runs it an
  order of magnitude faster rather than 14× slower. The spelling is load-bearing
  and **bit-identical** to the old arithmetic: an indicator-vector matvec
  (`ind @ mat`) is faster still but lands 7.5e-16 away, and summing the CSC
  selection directly 2.5e-15 away, because each accumulates the columns in a
  different order.
- **The same seed gave a different module score in a different process.** The
  control genes were collected in a `set`, and a mean depends on the order its
  terms are added. Python randomises `str` hashing per process, so iterating
  that set summed the control expression in a different order every run — the
  same object at `seed=1` scored 9.7e-16 apart in two processes. A `dict` now,
  which is also R's semantics (`AddModuleScore` applies `unique()` to the
  sampled names and indexes the matrix with the result). THP-1 `S.Score`,
  `G2M.Score` and the interferon program move by at most 2.1e-15 against the old
  code — which had no fixed value to move from — and all 20,729 `Phase` calls
  are unchanged.
- **A reduction that could not use every feature you asked for labelled its
  loadings with the features you asked for anyway.** `_get_scaled_data` filtered
  the request down to what the layer carried and returned only the matrix, so
  `run_pca` stored *n* names against fewer than *n* rows and every row below the
  first dropped feature answered to the wrong gene. `viz_dim_loadings` and
  `dim_heatmap` read those names straight onto the axis, and `jack_straw` handed
  each per-feature p-value to its neighbour. Nothing raised; every number was
  individually correct. Seurat's `PrepDR5` drops the same features but **warns
  naming them**, and takes its rownames from the subset matrix so the labels
  cannot drift from the rows. Both halves are ported: the drop now warns with the
  gene names (`RuntimeWarning`, first 20 named then a count), requesting nothing
  the layer holds is an error rather than an empty matrix, and `run_pca`,
  `run_spca`, `run_ica` and `jack_straw` all take back the list that labels the
  rows they got. On the ordinary path — PBMC 3k, 2,000 variable features, nothing
  dropped — embeddings and loadings are **bit-identical** to before.
- **`run_pca` on a v3 `Assay` that had been through `scale_data()` read the
  wrong genes, or crashed.** `Assay.scale_data` is a bare ndarray holding only
  the scaled subset — the variable features, by default — with no record of
  *which* subset; R's slot is a matrix and carries its own rownames. Four places
  invented the missing labels, differently: `_get_scaled_data` indexed the layer
  by each gene's position in the *assay*, `features("scale_data")` returned the
  assay's leading *n* features, `subset()` discarded the layer whenever it was
  not full height (i.e. always), and `mapping._scaled_feature_names` returned the
  full feature list. The first either raised `IndexError` or returned another
  gene's row, deterministically, on the standard workflow. `Assay` now carries
  `_scaled_features` alongside `scale_data`, mirroring `Assay5`; the constructor
  refuses to guess labels for a subset rather than inventing them, `subset()`
  subsets the layer by name, and the v3 and v5 paths now return **identical**
  scaled matrices.
- **Integration anchors intersected the feature set against the wrong list.**
  `_integration_features` filtered against the assay's full feature list — while
  its own comment claimed it checked "scale/data" — and `_anchor_feature_matrix`
  filtered against the scaled layer, so a feature one object had never scaled
  survived the first filter and was dropped by the second, **in that object
  alone**. The reference and query matrices are multiplied row-for-row, so that
  is either a shape crash or two matrices describing different genes. The
  intersection is now taken against the layer the anchors are built from, and
  `_anchor_feature_matrix` raises rather than warns if anything is still missing.
- **`run_pca` on an Assay5 that had not been scaled raised "the truth value of
  an array … is ambiguous".** `_get_scaled_data` chose its fallback layer with
  `layers.get("data") or layers.get("counts")`. `or` evaluates `bool()` on its
  left operand, and scipy refuses to answer for any matrix with more than one
  entry — so the fallback raised on **every call that reached it**, which is
  every `run_pca` or `run_ica` on a v5 object that had not been through
  `scale_data()`. The v3 path never had it: it reads `assay_obj.data`
  directly, so the two architectures silently disagreed about whether an
  unscaled object could be reduced at all. Selected with an explicit `is None`
  now, and if neither layer exists the error says which ones it looked for.
  The v5 fallback returns **bit-identical** embeddings to the v3 one it mirrors.
- **Merging a v3-backed and a v5-backed object died with an
  `AttributeError` about a private slot.** `Assay` keeps its cells in
  `_cell_names` and `Assay5` in `_all_cell_names`, so `Truecell.merge` reached
  for whichever the other did not have and failed partway through — after the
  cell names and metadata had already been concatenated, from inside a method
  the caller never named. It now raises a `TypeError` naming the assay and both
  classes, and pointing at `create_truecell_object(..., use_v5=)` as the way to
  make the two sides match. Merging assays of the same class is unaffected.
- **`StdAssay`'s methods returned the abstract base rather than the caller's
  own class.** `join_layers`, `split_layers`, `cast_assay`, `subset`,
  `rename_cells`, `merge` and `_copy` were annotated `-> "StdAssay"` while every
  one of them builds its result from `self.__class__`, so an `Assay5` went in
  and something typed as an ABC came out. Every caller downstream then had to
  widen, which is what put `dict[str, Assay | StdAssay]` where `Truecell` wanted
  `dict[str, Assay | Assay5]`. Annotated `Self`, which is both accurate and what
  the code already did. `tests/test_object_model_typing.py` pins the runtime
  property that makes it true — a subclass gets its own class back from all
  seven — since hardcoding `Assay5(...)` in any of them would leave the
  annotation a promise the code does not keep and no other test would notice.
- **An unreachable second implementation of the object's count columns is
  gone.** `create_truecell_object` dispatched on `hasattr(assay_obj, "calc_n")`,
  which both assay classes satisfy, so the `_calc_n_for_assay5` fallback could
  never run. It derived the `nCount_<ASSAY>` suffix from the assay's *key*
  rather than from the `assay` argument and hardcoded `nCount_RNA` for an assay
  with no default layer — agreeing with the live path for an ordinary RNA
  object, which is why nothing had reason to look at it.

  Together these clear **all 14 mypy errors** in the object-model modules
  (`truecell.py`, `assay5.py`, `reduction.py`, `spatial/fov.py`), taking the
  advisory total from **60 to 46**. The remaining 46 are elsewhere: 40 in
  `datasets.py` (one repeated idiom — a `cache_dir: Optional[str]` parameter
  reassigned to a `Path`), and six spread over plotting, mixscape, multiseq,
  sctransform, preprocessing, module_score and integration.
- **`truecell/command.py` began with a UTF-8 BOM.** CPython decodes source as
  `utf-8-sig`, so the file imported, introspected, linted and type-checked
  without complaint — which is how three bytes survived unnoticed. What they
  broke is reading the source back as text: `Path.read_text()` defaults to plain
  utf-8, keeps the U+FEFF, and `ast.parse` then rejects the file outright with
  `invalid non-printable character`. The AST walk added alongside this had to
  decode around it, and any codemod, doc generator or source-level lint would
  hit the same wall on a file that looks fine. The BOM is gone, and
  `test_no_source_file_starts_with_a_byte_order_mark` scans the whole repo — not
  just the package — so another cannot arrive quietly.

- **Twenty-one annotations named symbols that existed nowhere at module scope.**
  Seventeen plotting functions were declared `-> "plt.Figure"` while `plt` was
  only ever a local inside each body (`plt = _mpl()`); `Graph.as_neighbor`,
  `Neighbor.as_graph` and `from_anndata` named classes imported at call time to
  dodge a circular import. `from __future__ import annotations` makes every
  signature an unevaluated string, so this cost nothing at runtime and no test
  noticed — but it is exactly what a type checker, an IDE, or a documentation
  generator reads. Both mypy (`name-defined`) and ruff (`F821`) had been
  reporting all 21 for as long as the annotations existed.

  Each is now a `if TYPE_CHECKING:` import, which those tools read and the
  interpreter never runs. The plotting signatures say `-> "Figure"` from
  `matplotlib.figure`, which is the class the functions actually return.
  matplotlib stays an optional dependency: `import truecell` eagerly imports
  `truecell.plotting` and still does not pull it in.

  mypy drops **81 → 60** errors and ruff **72 → 51** on `truecell` (222 → 201
  repo-wide) — the same 21 in both counts, so any baseline recorded before this
  is 21 high on both tools. `tests/test_annotations_resolve.py` walks the AST of
  every module in the package and fails on any annotation whose root name is not
  bound at module scope, and separately asserts each deferred import stays
  *inside* its `TYPE_CHECKING` block — hoisting it would satisfy both checkers
  while making matplotlib mandatory.

- **`find_all_markers` was missing Seurat's `return.thresh`, and did not break
  p-value ties.** `FindAllMarkers` defaults to `return.thresh = 1e-2` and
  returns only genes below it; truecell returned everything that survived the
  `min_pct` and `logfc_threshold` pre-filters, including plainly
  non-significant rows. The PBMC 3k handoff found it the decisive way: two
  clusters came out with *identical* cell membership on both sides, and on
  those two truecell returned 190 and 383 genes against Seurat's 151 and 242 —
  every extra row a gene the two agreed about numerically (max `avg_log2FC`
  difference 4.9e-15) and that Seurat simply does not return. Applying the same
  filter reproduces Seurat's gene sets **exactly**, 151/151 and 242/242.

  Rows are now also ordered by `p_val` ascending then `avg_log2FC` descending
  within each cluster, matching `order(gde$p_val, -gde[, 2])`. This is not
  cosmetic: Wilcoxon p-values tie at exactly 0 for the strongest markers — 40
  to 302 genes per cluster on PBMC 3k — so without the tie-break "the top N
  markers", which is what every tutorial prints, was decided by incoming row
  order. Pass `return_thresh=None` for the old unfiltered table.

  Cluster labels are also now iterated numerically rather than
  lexicographically, so a dataset with eleven or more clusters comes back in
  Seurat's factor order instead of 0, 1, 10, 11, 2, …

*The neighbour graphs, against `FindNeighbors` / `FindClusters` (Seurat 5.5.1).
Four defects, found while establishing that the clustering divergence left open
above is **not** a defect — given the same embedding the two tools' KNN indices
are identical and their SNN graphs agree to 2.8e-08, and the partitions differ
only because Seurat's `n.start = 10` restarts find 0.17 % more modularity by
splitting CD14 Mono along the batch axis (73.8 % CTRL / 83.3 % STIM). truecell
scores ARI 0.9195 to `seurat_annotations` against Seurat's 0.7368, so the
Louvain search was deliberately left alone.*

- **`find_neighbors` symmetrised the KNN graph.** Seurat's `nn` is the raw
  ranked neighbour table — `sparseMatrix(i, j, x = 1)`, no symmetrisation — so
  `nnz` is exactly `n * k`, every row sums to `k`, and the column sums vary
  with in-degree (21 to 68 on ifnb). `mat + mat.T` inflated `nnz` and flattened
  that spread, discarding which cells are hubs. Both in-tree consumers
  (`run_umap`, the graph branch of `run_spca`) already symmetrise at the point
  of use, as Seurat's own do.
- **`find_neighbors` deleted the SNN diagonal.** `ComputeSNN` stores
  `SNN[i,i] = k / (2k − k) = 1` for every cell; all 13,999 were present in
  Seurat's graph and none in truecell's. It was invisible to `find_clusters`,
  whose igraph conversion takes the strict upper triangle and so discarded
  precisely the entries that were missing.
- **`run_umap` did not strip that diagonal.** `RunUMAP.Graph` opens with
  `diag(x = object) <- 0`. With the diagonal restored above, omitting this
  would feed the layout `n` zero-length self-edges.
- **`find_neighbors` computed Jaccard weights in float32.** ~3e-08 off Seurat
  on every weight, now 4.4e-16. This never changed which edges were pruned — a
  weak Python `prune_snn` is cast down to float32 for the comparison, so both
  sides round identically — only the stored values.

### Added

- **`find_clusters(group_singletons=True)`**, porting Seurat's
  `GroupSingletons`. Size-1 clusters are absorbed into whichever non-singleton
  cluster they are most connected to, scored by *mean* SNN weight (a sum would
  hand them to the largest cluster instead), with the candidate list fixed
  before the loop so one singleton cannot absorb another. `False` pools them
  into a single `"singleton"` cluster, again matching Seurat.

### Fixed

*The v4 anchor path, against `FindIntegrationAnchors` / `IntegrateData`
(Seurat 5.5.1). Twelve defects; anchor agreement went from 70.0 % to 99.9 %
for CCA and to 100 % for RPCA.*

- **`find_integration_anchors(reduction="cca")` built the wrong shared space.**
  `RunCCA` **standardizes** each cell (z-score) before the cross-covariance SVD;
  truecell L2-normalized it. That is a correlation matrix between cells versus a
  cosine-similarity one — different singular vectors, so every anchor moved.
- **Anchor features constant in either object are now dropped**, as
  `RunCCA`'s `CheckFeatures` does (83 of 2,000 on ifnb). Standardizing works
  down each *cell*, so a constant gene still shifted that cell's mean and SD.
- **The anchor filter now runs on `TopDimFeatures` of the `data` layer.**
  `FilterAnchors` uses at most 200 genes chosen from the CCA loadings and the
  log-normalized values; truecell used all 2,000 anchor features of `scale.data`.
- **The anchor score now uses four neighbour tables.** `ScoreAnchors` gives each
  member `k.score` neighbours within its own dataset **plus** `k.score` in the
  other. A single pooled kNN is nearly all same-batch when a batch effect is
  present, collapsing every score toward the floor.
- **Filtering now happens before scoring.** The score is rescaled against the
  1st/90th percentiles of the set it is handed, so scoring first took those
  percentiles from anchors that were then discarded — shifting every surviving
  value (mean 0.5477 vs Seurat's 0.4971, only 10.5 % identical).
- **`k_filter` now retains every anchor** when either dataset is smaller than
  it, as Seurat does, instead of clamping `k` to the query size.
- **`_pca_loadings` now uses an exact SVD.** sklearn's `PCA` switches to a
  *randomized* solver above `max(shape) > 500`, which drifts in the trailing
  components — only 12–14 of 30 PCs matched irlba above 0.99. Reciprocal PCA
  standardizes each projected dimension by its own SD, which is not
  rotation-invariant, so a drifted axis became a different reciprocal space:
  RPCA anchor recall **44.9 % → 100 %**.
- **`integrate_data` now weights in a PCA of the merged pair.**
  `RunIntegration` re-scales the reference and query together on the anchor
  features and runs a fresh PCA; truecell reused the CCA embedding, a space built
  to make the batches overlap.
- **The weight kernel now matches `FindWeightsC`** —
  `1 − exp(−d̃ · score / (2/sd)²)` over `d̃ = 1 − d/dₖ`, with the score inside
  the exponent — instead of a Gaussian in the raw distance times the score.
  `sd_weight` now widens the kernel as it grows, which is the opposite of what
  the old bandwidth did.
- **`k_weight` counts anchors, not anchor cells.** The neighbour search runs
  over the **unique** query anchor cells and expands each into all of its anchor
  rows, stopping at `k_weight` entries.
- **`integrate_data` raises when there are fewer distinct query anchor cells
  than `k_weight`**, as `FindWeights` does, instead of silently shrinking `k`
  and averaging over far fewer anchors than asked for.
- **`integrate_layers` now corrects onto the larger batch.**
  `PairwiseIntegrateReference` reverses the merge pair when the second object is
  bigger; truecell always took the first. Invisible on an even split, and ifnb is
  CTRL 6,548 vs STIM 7,451.

These also reach `find_transfer_anchors` / `transfer_data`, which share the
scoring, filtering and weighting helpers: `panc8` label-transfer accuracy went
0.9845 → 0.9862 and per-cell concordance with R 0.9871 → 0.9883.

*The v5 `IntegrateLayers` path, against `CCAIntegration` / `RPCAIntegration`
(Seurat 5.5.1). Two more defects, found by treating what had looked like an
"expected implementation gap" on the v4 path (above) as a claim to check.
Embedding agreement on a 2,400-cell probe went from 1/30 PCs above \|r\| = 0.99
to 30/30 for both reductions; on the full 13,999-cell, unequal-batch ifnb,
RPCA batch mixing rose from 0.867 to 0.991 (Seurat: 0.917).*

- **`integrate_layers(method="cca"|"rpca")` was running the wrong algorithm.**
  Seurat's `IntegrateLayers(method = CCAIntegration/RPCAIntegration)` does not
  call `IntegrateData` — it calls **`IntegrateEmbeddings`**, which corrects the
  input PCA embedding directly (transposed into a fake per-dimension assay and
  pushed through the same anchor-weighting machinery) and returns it in the
  same basis, loadings included. truecell was running the v4 workflow behind
  that name — correct expression, re-scale, re-run PCA — landing in a
  different basis with the same shape. Added `integrate_embeddings`
  (`truecell.anchors`), which `integrate_layers` now calls; `k_filter=None` for
  both methods (Seurat forces `k.filter <- NA` on this path) and only
  `rpca` re-scales each batch (`CCAIntegration` slices the object's existing,
  pooled `scale.data`; `RPCAIntegration` runs `ScaleData` per batch).
- **`run_pca` used sklearn's randomized SVD.** It switches solvers once
  `max(shape) > 500`, matching only 15 of 30 PCs above \|r\| = 0.99 against
  Seurat's irlba (one PC at 0.006) — the same drift `_pca_loadings` (above) had
  already needed an exact SVD to avoid. Invisible while only leading PCs were
  read downstream; not invisible once `integrate_embeddings` corrects the
  embedding itself. Replaced with ARPACK (`scipy.sparse.linalg.svds`, seeded
  for determinism), which matches irlba to six decimals and runs 6× faster on
  data this shape; small inputs still take an exact dense SVD, since ARPACK
  misbehaves as `k` approaches the matrix rank. Also fixed to match
  `RunPCA.default`: `sdev = d / sqrt(ncol(object) - 1)` rather than the
  embedding's own SD, and no re-centring of `scale.data`.

### Changed — BREAKING

*The Visium loader, aligned to `Read10X_Image` / `Load10X_Spatial`*

- **`load_visium` now filters to in-tissue spots by default.**
  `filter_by_tissue` defaults to `True`, matching Seurat's
  `filter.matrix = TRUE`. On a `filtered_feature_bc_matrix` bundle nothing
  changes — those barcodes are already tissue-filtered — but on a
  `raw_feature_bc_matrix` the spot count drops from every spot on the capture
  area to the ones under tissue (4,992 → 2,695 on the reference slide).
- **`load_visium` now reads the lowres image by default.** `image_resolution`
  defaults to `"lowres"`, matching `Read10X_Image`'s
  `image.name = "tissue_lowres_image.png"`. The stored array is ~11× smaller;
  `scale_coordinates()` and `spot_radius()` follow the stored resolution, so
  anything reading them in image pixels changes scale accordingly.
- **The image key is now `"slice1"`, not `"spatial"`.** `obj.images["slice1"]`
  is what `Load10X_Spatial` produces and what every ported Seurat script
  indexes; it used to raise `KeyError`. Override with `slice_name=`.
- **`get_tissue_coordinates()` on a `Centroids`, `Segmentation` or FOV now
  returns a `cell` column** alongside `x`/`y`, with the cells still on the
  index — the frame R returns. Callers taking `.values`/`.to_numpy()` over the
  whole frame now get an object array and should select `[["x", "y"]]`.

  The previous behaviour is still available:
  `load_visium(path, image_resolution="hires", filter_by_tissue=False, slice_name="spatial")`.

### Fixed

*The Visium container, audited against Seurat 5.5.1*

- **The tissue image depended on which optional package was installed.**
  `_imread` tried `matplotlib.image` and fell back to `PIL`, which return
  float32 in [0, 1] and uint8 in [0, 255] respectively — **arrays 255× apart,
  with different dtypes, from the same PNG**. Neither library is a declared
  dependency, so `VisiumV2.get_image()` was a function of the environment as
  much as of the file. Plotting never revealed it because `imshow` accepts
  both. Both backends now return the same float array, matching
  `png::readPNG` to float32 epsilon.

  Two Seurat behaviours are **reported and deliberately not matched**: it
  stores `spot_diameter_fullres` in the FOV's `radius` (truecell keeps
  `diameter / 2`; the slide's fixed 100 µm spot pitch shows the field is a
  diameter, since read as a radius the capture areas would overlap by 31 µm),
  and `Radius()` on a `VisiumV2` returns `NULL` because no `Radius.VisiumV2`
  method exists. See [`tutorials/visium_vignette.md`](tutorials/visium_vignette.md).

*The out-of-core path, audited against Seurat 5.5.1 + BPCells 0.3.1*

*The out-of-core path, audited against Seurat 5.5.1 + BPCells 0.3.1*

- **Five functions read an on-disk layer by densifying all of it.**
  `_log_normalize`, `_vst_hvg`, `scale_data`, `find_markers` and
  `add_module_score` each took a dense fallback that ran
  `np.asarray(whole)[idx]` where subsetting first would have been cheap —
  `LazyMatrix.__getitem__` already returns a scipy block. The effect was that
  backing a matrix on disk made things **worse**: `normalize_data` on pbmc3k
  used **4.6× the peak memory** of the sparse path (1169 MB against 253 MB) and
  left a dense `ndarray` **16× larger** than the sparse layer it replaced (296
  MB against 18.3 MB). `col_blocks`, documented as "the primitive for an
  out-of-core reduction", had no callers. Now zero whole-store materialisations
  across the whole pipeline.
- **`percentage_feature_set` raised on an on-disk layer.**
  `sp.issparse(LazyMatrix)` is `False`, so it took the dense branch — but
  indexing a `LazyMatrix` returns scipy, whose `.sum(axis=0)` is a `(1, n)`
  matrix rather than a vector, and the result reached `pd.Series` with the wrong
  shape.
- **Object construction ended laziness before any analysis ran.**
  `create_assay5_object` ran `sp.csc_matrix(np.asarray(matrix))` on anything not
  already scipy, and `calc_n` densified again for `nCount`/`nFeature`. So
  opening a store and building an object on it — the obvious way to use the
  feature — was the one path that could not work. Seurat has a
  `.CalcN.IterableMatrix` for the same reason. `LazyMatrix.nnz_per_row` added to
  support `min_cells` filtering without materialising.
- **`_loess2` was chaotically dependent on sort order.** On pbmc3k **85.5 % of
  genes share their `log10(mean)`** (13,714 genes over 2,837 distinct values,
  largest tied run 627). `np.argsort` defaults to unstable quicksort and the
  LOESS window was chosen by position, so members of a tied run got different
  neighbourhoods and different fitted values — a spread of **1.3e-3** within a
  single tied `x`, where R's `loess` gives 1.8e-15 because a fitted value is a
  function of `x` alone. Perturbing the input by **1e-15** moved fitted values by
  up to **28.8 %**. The fit is now evaluated once per distinct `x`, with
  distance-based neighbourhoods and a lexicographic sort. Checked against R
  before adoption: median \|diff\| vs `loess` 0.000333 → **0.000103**, and HVG
  overlap with Seurat 99.65 % → **99.90 %** (all 6 genes it added are ones
  Seurat picks).
- **Both HVG selectors broke ties the wrong way.** `argsort(v)[::-1]` orders
  ties by descending index; R's `head(order(x, decreasing = TRUE), n)` orders
  them ascending, and unstably at that. Now `argsort(-v, kind="stable")`.
- **The sparse and on-disk paths were two implementations agreeing to 1e-14.**
  That is not enough when a *tie-break* consumes the statistic:
  `variance.standardized` carries exact ties, and genes tied under one summation
  order are not tied under the other. It reordered **147 of 2000** features and
  produced 9 clusters against 8. Both layer types now share one block reduction,
  so the two paths are bit-identical by construction.

*The differential-expression test suite, audited against Seurat 5.5.1*

- **`avg_log2FC` put Seurat's pseudocount on the group mean instead of the group
  sum.** Seurat 5's `log1pdata.mean.fxn` is `log2((sum(expm1(x)) + 1) / n)`, so
  the pseudocount is worth `1/n` on the mean scale; truecell added a whole count to
  the mean, which is Seurat 4's formula. Every fold change was floored toward
  zero — a gene detected in 0 % of one cluster and 24 % of the other read −1.26
  against Seurat's −9.92. **`logfc_threshold` filters on this value**, so the
  error changed which genes were returned, not only what they were labelled:
  2,298 genes against Seurat's 11,931 at a 0.25 threshold (Jaccard 0.193). Now
  matches R to **7.11e-15** across all 13,712 genes.
- **`negbinom` ran a likelihood-ratio test on a moment-estimated dispersion**
  where Seurat's `GLMDETest` fits `MASS::glm.nb` (dispersion by maximum
  likelihood) and takes the Wald p-value. HLA-DRA read 5.5e-128 against R's
  1.1e-321. After the fix, p-values agree exactly for every gene detected above
  5 %; below that the GLM is fitting near-empty rows, and Seurat's
  `min.cells.feature` drops those genes anyway.
- **`test_avg_log2fc_matches_seurat_formula` encoded the same wrong formula** and
  checked truecell agreed with itself, so it was green the whole time under a name
  that claimed Seurat parity. Corrected.
- **The `latent_vars` docstring had MAST backwards** — it advised passing the
  cellular detection rate "to match Seurat's default CDR covariate", but
  `MASTDETest` fits `~ condition` alone and adds no CDR term. Passing CDR is a
  deliberate departure from Seurat, not a way to match it.

*Spatial statistics and the spatial container, audited against Seurat 5.5.1*

- **`find_spatially_variable_features(method="moransi")` used the wrong spatial
  weights.** Seurat builds `1/d²` between every pair of cells and
  `Rfast2::moranI` row-standardises it; truecell used a k-nearest-neighbour graph.
  It was a *good* approximation — Pearson 0.986 against R, 46 of R's top 50
  genes — which is exactly why nothing caught it, but it ran a median 1.23× high
  and recovered only **7 of R's top 10**, the part of the ranking anyone reads.
  R's weighting is now the default and matches to **1.6e-14 with 10/10**,
  evaluated in row blocks so the n × n matrix is never materialised: the full
  36,602-cell slide runs in 5.3 s at 0.95 GB where `RunMoransI` needs a 10.7 GB
  allocation. `weights="knn"` keeps the old path, documented as an approximation.
  The p-value deliberately stays a normal approximation — R's 999-permutation
  test returns 14 distinct values and ties 233 of 248 genes at its floor.
- **`Centroids` never carried a radius.** `SeuratObject` always computes one
  (`.AutoRadius`, 1% of the mean bounding-box dimension — 42.83 on the Xenium
  mouse brain). truecell left it `None`, and because `_spot_collection` returns
  `None` for a `None` radius, every true-to-scale spot renderer silently fell
  back to a fixed-size scatter on every FOV not built from a Visium
  `scalefactors_json.json`. `_spatial_panel` also read the radius off the FOV,
  where R keeps `NULL`; it now reads the default boundary, as R does.
- **`Segmentation` stored polygons open.** R closes each ring by repeating the
  first vertex — a square is five rows, not four. Now closed, idempotently, with
  concave shapes preserved.
- **The pbmc3k figure generator mislabelled every cell type.** Its hardcoded
  cluster→cell-type map had `1↔2` and `3↔4` transposed, putting monocyte names
  on the T-cell compartment in every labelled figure, including the annotated
  UMAP that heads the tutorial. The R code printed beside it in
  `pbmc3k_tutorial.md` had the correct order throughout. Corrected in both,
  figures regenerated, and now guarded by a test that checks each label against
  its own discriminative marker instead of trusting the map.

*The object model, audited against Seurat 5.5.1 (#48)*

Eleven fidelity defects, found by the first tutorial to compare the **container**
rather than an algorithm. `join_layers` / `split_layers` had zero call sites and
zero tests before this — the defining feature of the v5 object model, never once
run.

- **`split` / `JoinLayers` was not a round trip.** The join returned a layer
  named `joined` (Seurat restores the original name) whose columns were in the
  *split's* order rather than the assay's. The assay's own cell vector never
  moves during a split, so the matrix came back **silently misaligned against
  the metadata that indexes it** — ask for cell `c1`'s column, get `c2`'s. Every
  shape, sum and checksum was intact, because every value was still present.
  `join_layers()` with no arguments — the only call a real script makes — also
  raised `ValueError` on any prepared assay, hstacking `counts`, `data` and a
  variable-features-only `scale.data` together regardless of feature count. The
  fix groups layers by the stem they were split from and records that provenance
  at split time, because the name cannot be parsed back: Seurat's own
  `scale.data` contains the separator. Split parts are now named `counts.batch1`,
  Seurat's spelling, not `counts_batch1`.
- **`truecell.generics.split_layers` was declared but never registered** for any
  type, so the documented generic raised `NotImplementedError` while the method
  it should have dispatched to worked fine.
- **`fetch_data` returned objects instead of numbers.** `np.asarray` on a sparse
  matrix yields a 0-d *object* array wrapping it, not its contents, so
  `.flatten()` broadcast one `csc_matrix` down every row — 2,700 copies of the
  whole matrix in place of 2,700 expression values, on the most-called accessor
  in Seurat and on the default assay class. Its test asserted the column name
  and the row count, both of which that satisfies.
- **`fetch_data` could not address an embedding column by its key.** `PC_1`
  raised `KeyError`; only the reduction name worked, and it emitted `pca_1`
  rather than the `Key()`-derived `PC_1` R uses. Both now work.
- **`fetch_data` read `counts` where R reads `data`**, returning raw integers
  where every vignette shows normalized expression. It now defaults to `data`
  and, when there is no `data` layer, falls back to `counts` *with a warning*,
  as Seurat does.
- **The command log was inert.** `log_truecell_command` was a public export with
  no call sites, so `obj.commands` was always empty where Seurat logs one entry
  per pipeline step. `normalize_data`, `find_variable_features`, `scale_data`,
  `run_pca` and `find_neighbors` now log, keyed as Seurat keys them
  (`NormalizeData.RNA` … `FindNeighbors.RNA.pca`).
- **`orig.ident` was never created.** It is the first column of every Seurat
  object's metadata and the default identity class.
- **`add_meta_data` rejected a plain vector**, which is the form R's
  `AddMetaData` documents and the vignettes pass it.

*Leverage-score sketching: flattened sampling weights and the wrong label transfer (#46)*

- **`leverage_score` whitened against the full rank.** Seurat computes leverage
  from a **rank-50 truncated SVD** — `rowSums(V²)` over the leading 50 right
  singular vectors, so the scores sum to 50. Truecell used every direction above a
  tolerance, which is the classical hat-matrix definition and equally defensible
  in the abstract, but useless on data of this shape: the scores sum to the rank
  and are capped at 1, so 2000 variable features over a few thousand cells crush
  every score towards `d/n`. On PBMC 3k that meant a max/median of **1.34**
  against Seurat's **6.48**, where uniform sampling scores 1.00 — leverage
  sampling had become an expensive way to sample uniformly, silently. Both
  regimes are now ported: the truncated SVD below `nsketch * 1.5` cells, and
  `CountSketch` → `QR` → `JLEmbed` above it, along with Seurat's `nsketch` bump
  and its "too slow" / "too square" guards. The exact regime now matches R
  per-cell (Spearman **1.000000**, max abs diff 3.4e-6).
- **`leverage_score` read the wrong layer.** The default was `"scale.data"`;
  Seurat scores the log-normalized `"data"`. Changed to match. `sketch_data`
  follows.
- **`project_data` transferred labels through integration anchors.** Seurat's
  `ProjectData` calls `TransferSketchLabels` — a weighted k-nearest-neighbour
  vote *inside the projected reduction*, with the sketch's own rows as the
  reference. The anchor route scored **better** on ifnb (0.936 against Seurat's
  0.905), which is why it survived review; it is still wrong, and it costs
  precisely what sketching exists to remove, so at the scale this API targets it
  is unusable rather than merely different. Now matches Seurat's mechanism and
  its accuracy exactly (**0.9050** each), at 98.1 % per-cell agreement on a
  shared sketch. Seurat's weight kernel is reproduced term-for-term from
  `FindWeightsC`.
- **`sketch_data` gained `method="Uniform"`**, as in Seurat — the control that
  makes "the sketch keeps rare cells" a meaningful claim.

  **Breaking:** `project_data` no longer accepts `seed` (the k-NN vote is
  deterministic), and no longer accepts a raw label array for `refdata` — like
  Seurat it takes a column name on the sketch, or `{new_col: sketch_col}`.
  `leverage_score`'s `eps` changed meaning from an SVD rank tolerance (1e-8) to
  Seurat's Johnson–Lindenstrauss distortion (0.5), and it gained `ndims`.

*JackStraw: a mis-specified permutation null and the wrong significance test (#45)*

- **`jack_straw` built its null against a fixed basis.** R's `JackRandom` permutes
  the selected features and **re-runs the whole PCA**, taking the null loadings
  from that refit basis; truecell projected the permuted rows onto the *existing*
  embedding. A fixed basis cannot rotate to absorb the scrambled signal, so the
  permuted loadings came out too small and the null was far too tight. On pbmc3k's
  pure-noise PCs 14-20 that put **109-203** of 2000 features below p ≤ 1e-5, where
  R finds **0-5**. Now refits the PCA per replicate, as R does.
- **`score_jackstraw` used a KS test instead of `prop.test`.** R's `ScoreJackStraw`
  tests the count of features below `score.thresh` against the count expected under
  a uniform null; truecell ran a one-sided Kolmogorov-Smirnov test against
  Uniform(0, 1), which on thousands of features is enormously more sensitive — its
  **largest** score across all 20 pbmc3k PCs was `8.1e-112`, so no PC ever failed
  the threshold. R's `prop.test` is now ported exactly (Yates-corrected two-sample
  chi-square), reproducing R to nine significant figures from 1e-143 to 1.0.
- **Net effect:** truecell recommended keeping **all 20** PCs where Seurat keeps 13 —
  the function could not do the one thing it exists for. Both now keep **13**. The
  remaining spread is permutation scatter (13-15 across seeds; R fixes each
  replicate's seed to its loop index and is therefore deterministic).
- `JackStrawData.fake_reduction_scores` is now populated, as in R; `jack_straw`
  takes the reduction's stored feature loadings as the observed statistic (matching
  `Loadings(object[[reduction]], projected = FALSE)`) and raises if they are absent,
  rather than silently re-deriving them.
- Both defects were caught by the new R side-by-side, **not** by the test suite,
  which was green throughout: its only JackStraw assertion was that signal features
  score lower than noise features, which stayed true the whole time. Regression
  tests now pin the null's calibration on noise PCs and the aggregation's ability
  to reject, and both were mutation-tested against the old code.

### Added

*Differential-expression tutorial — Wave 3's first*

- `tutorials/pbmc3k_de_tutorial.py` + `pbmc3k_de_verify.R` + `de_vignette.md` +
  `figures_de/`. All eight `find_markers` tests against `FindMarkers` on pbmc3k
  clusters 0 vs 1, on a cell assignment exported from the Python side so that no
  clustering difference can be mistaken for a DE difference. **Eight tests, none
  of which had ever been compared to R.**
- After the two fixes, **all seven per-cell tests reproduce Seurat's top 50 genes
  exactly**, with `wilcox` / `t` / `bimod` / `LR` at p-value Spearman ≥ 0.99997
  and `mast` at 0.9993 on genes detected above 5 %.
- Reported rather than changed: `deseq2` is pseudobulk where Seurat tests cells
  as replicates (and requires `sample_col`, so it raises rather than silently
  substituting); Seurat rounds `myAUC` to 3 dp inside `DifferentialAUC`; R's
  `wilcox` returns `NaN` for genes expressed in neither group where truecell
  returns `p = 1`.

*Spatial-statistics tutorial — Wave 2's last, and the wave's close*

- `tutorials/xenium_svf_tutorial.py` + `xenium_svf_verify.R` +
  `svf_vignette.md` + `figures_svf/`. Compares the spatial **container**
  (`load_xenium` / `create_fov` / `create_centroids` / `create_segmentation`
  against `LoadXenium` / `CreateFOV` / `CreateCentroids` / `CreateSegmentation`)
  and the one spatial **statistic** never checked against R,
  `find_spatially_variable_features`. The existing Xenium tutorial built its R
  side from `Read10X` plus a coordinate frame, so R never constructed an FOV and
  the whole boundary layer had gone uncompared.
- **38 of 39 anchors match Seurat exactly**, 32 of them with no tolerance at all.
  The one that differs is `GetTissueCoordinates`' shape — R returns `x, y, cell`
  as three columns, truecell carries the cell as the DataFrame index.
- `weights=` on `find_spatially_variable_features`: `"inverse_square"` (R's, the
  new default) or `"knn"` (the previous behaviour, kept for very large slides).
- `dot_plot` folded into the pbmc3k gallery as `08b_marker_dotplot.png` — the
  last plotting export with no tutorial coverage. Drawing it is what exposed the
  cluster-label transposition fixed above.
- **Wave 2 is complete**: five tutorials, sixteen defects, against Wave 1's four
  and two.

*Object-internals tutorial — the container, side by side with Seurat (#48)*

- `tutorials/pbmc3k_objects_tutorial.py` + `pbmc3k_objects_verify.R` +
  `objects_vignette.md` + `figures_objects/`. The first tutorial to compare the
  **object model** rather than an algorithm: `Cells`/`Features`, the layered
  assay, `Key`, `Embeddings`/`Loadings`/`Stdev`, `Graphs`, `FetchData`,
  `Idents`/`WhichCells`/`RenameIdents`/`subset`, and the command log.
- Nothing in it is stochastic, so **89 of 91 anchors are compared with no
  tolerance at all** — orders, names, dimensions, keys and non-zero counts
  either match Seurat or they do not. The two exceptions are the fields that
  read a PCA, named explicitly rather than covered by a blanket rule.
- 43 tests: 25 on the tutorial's own helpers (including the comparison
  instrument itself — one that always agrees would make every number it prints
  worthless) and 18 regressions on the defects above. All mutation-tested.
- Tutorial coverage of public exports: **36/103 → 81/104**.

*Guards against supported-Python drift (#47)*

- Three tests in `tests/test_packaging.py` cross-checking the four places the
  supported-version decision is written down — `requires-python`, the trove
  classifiers, `[tool.ruff] target-version`, and the CI matrix. Nothing read
  those together before, and each is quiet when wrong in a different way: a
  stale classifier misinforms PyPI without breaking a build; a matrix that has
  moved above the declared floor stops testing the floor, which is the version
  most likely to break; a ruff target below the floor silently disables the lint
  the floor just earned.
- Mutation-tested in all four directions — drop a classifier, raise the floor,
  revert the ruff target, drop the lowest matrix leg — each caught by the
  specific guard(s) it should be, none firing indiscriminately.
- The matrix is parsed from the workflow YAML with a regex rather than PyYAML:
  PyYAML is not a declared dependency, so importing it would pass today and
  begin silently skipping the day that transitive edge disappears — the exact
  drift these tests exist to catch.

*Leverage-score sketching tutorial — side by side with R Seurat (#46)*

- `tutorials/sketch_vignette.md` with `ifnb_sketch_tutorial.py`,
  `ifnb_sketch_verify.R`, and `generate_sketch_plots.py` — `leverage_score`
  (`LeverageScore`), `sketch_data` (`SketchData`) and `project_data`
  (`ProjectData`) on ifnb, on a cell and feature basis shared with the R run.
- **First real-data fidelity result for all three** (synthetic fixtures only
  before), and it found the two defects above. Exercises **both** of Seurat's
  regimes on one dataset by moving `nsketch` rather than the data. Headline:
  exact-regime Spearman **1.000000** against R, leverage tracks cell-type rarity
  at Spearman **−0.929** in both tools (CD4 Naive T 0.76× → Eryth 2.89×), and
  `project_data` matches Seurat's label accuracy exactly.
- ifnb's 13 annotated types — 4,362 cells down to 55 — make the payoff directly
  measurable, against a same-size **uniform** sketch as the control. No synthetic
  fixture reproduces it: several were tried, and R agrees with truecell on those to
  1e-5 while showing no enrichment either, because real rare types are
  transcriptionally extreme rather than merely scarce.
- The lazy on-disk `LazyMatrix` round-trip is checked too, but reported
  separately and **not** as a side-by-side — R's equivalent is BPCells, which is
  not installed here.

*Dimensional-reduction extras tutorial — side by side with R Seurat (#45)*

- `tutorials/dimreduc_vignette.md` with `pbmc3k_dimreduc_tutorial.py`,
  `pbmc3k_dimreduc_verify.R`, and `generate_dimreduc_plots.py` — `jack_straw` /
  `score_jackstraw` (`JackStraw`/`ScoreJackStraw`), `run_ica` (`RunICA`) and
  `run_tsne` (`RunTSNE`) on PBMC 3k, on a cell and feature basis shared byte-for-byte
  with the R run.
- **First real-data fidelity result for all four** (synthetic fixtures only before).
  After the JackStraw fixes above, both tools keep **13 PCs**. ICA recovers the same
  subspace — components are matched one-to-one by |Pearson r| with the Hungarian
  algorithm, since they are defined only up to sign and order, giving **0.982** mean
  matched |r|. t-SNE is compared on structure rather than coordinates (`Rtsne` is
  Barnes-Hut, truecell calls scikit-learn): each embedding retains **0.470** / **0.477**
  of its PCA neighbourhoods.
- The comparison reports where the two PCA bases stop matching *in order* (PC 15 on
  pbmc3k) rather than a bare minimum correlation, so a permuted noise tail is not
  mistaken for a disagreeing basis — and so a per-PC finding is only claimed over
  the range where it is like-for-like.

*Cell-cycle & module-score tutorial — side by side with R Seurat (#44)*

- `tutorials/cellcycle_vignette.md` with `thp1_cellcycle_tutorial.py`,
  `thp1_cellcycle_verify.R`, and `generate_cellcycle_plots.py` — `add_module_score`
  (`AddModuleScore`) and `cell_cycle_scoring` (`CellCycleScoring`) on the
  proliferating THP-1 line (GSE153056), compared against Seurat on identical GEO
  counts and the same resolved S / G2M / module gene lists. **Opens Wave 2** of the
  tutorial initiative.
- **First real-data fidelity result for the scoring features** (synthetic fixtures
  only before): per-cell `Phase` concordance with Seurat is **96.62 %** (20,028 of
  20,729 cells), and the `S.Score` / `G2M.Score` / module scores correlate at
  Pearson ≥ 0.998. Both functions sample control genes at random and NumPy's RNG is
  not R's, so the scores are not bit-identical *by construction* — the residual is
  that control-gene RNG (the discrete `Phase` is robust to it), the same documented
  behaviour as `clara` (hashing) and the MULTI-seq KDE. **No defect found.**
- 11 network-free unit tests (`tests/test_cellcycle_tutorial.py`) covering the
  metric helpers and a synthetic run with planted S/G2M populations, plus a gated
  real-data regression in `tests/test_tutorial_smoke.py`.

*Reference mapping tutorial — label transfer, side by side with R Seurat (#43)*

- `tutorials/refmap_vignette.md` with `panc8_reference_mapping_tutorial.py`,
  `panc8_reference_mapping_verify.R`, and `generate_refmap_plots.py` — the
  reference-mapping workflow (`find_transfer_anchors` / `transfer_data` /
  `map_query` / `project_umap`) on the panc8 pancreatic-islet atlas (Baron et al.
  2016), annotating a SMART-seq2 query from a CEL-seq2 reference. Both tools read
  identical exported counts and a shared variable-feature basis; the query's true
  `celltype` is held back as ground truth so the transfer is scored for accuracy,
  not just agreement with R. A single-technology reference is used deliberately, to
  isolate the transfer machinery from the integration path.
- **First real-data fidelity result for the reference-mapping features** (only
  synthetic two-type fixtures before): per-cell label concordance with Seurat is
  **98.71 %** (2,363 of 2,394 query cells get the same `predicted.id`), and each
  tool is ~98.5 % accurate against the held-out cell types (truecell 0.9845, Seurat
  0.9879). Every abundant cell type is recovered at ≥98 %; the rare types (<10
  reference cells) are noisy in both tools alike — a small single-tech reference's
  honest limit, not a divergence. **No defect found** — the transfer stack ports
  faithfully. Completes Wave 1 of the tutorial initiative.
- 12 network-free unit tests (`tests/test_refmap_tutorial.py`) covering the metric
  helpers and a synthetic two-technology end-to-end run, plus a gated real-data
  accuracy regression in `tests/test_tutorial_smoke.py`.

*Integration tutorial — Harmony / CCA / RPCA, side by side with R Seurat (#41)*

- `tutorials/integration_vignette.md` with `ifnb_integration_tutorial.py`,
  `ifnb_integration_verify.R`, and `generate_integration_plots.py` — the three
  batch-integration paths (`run_harmony` / `integrate_layers(method="cca"|"rpca")`)
  on the ifnb IFN-β benchmark (Kang et al. 2018), compared against Seurat on
  identical exported counts and a shared variable-feature basis. The concordance is
  partition-based (cluster ARI, cell-type-recovery ARI, batch-mixing entropy) since
  integration embeddings are not coordinate-comparable across tools.
- **First real-data fidelity result for the integration features** (v0.2.0; only
  synthetic-fixture tests before): Harmony and CCA reproduce Seurat's batch mixing
  and cell-type recovery to three decimals (batch-mixing entropy py/R 0.991 and
  0.990/0.991). **The first tutorial in the initiative to find real defects** —
  two RPCA bugs (see *Fixed*): a crash on unequal batch sizes, and a ~4×
  under-integration; both are now fixed (the under-integration in follow-up #42).
- Added to the opt-in tutorial smoke suite (`TRUECELL_TUTORIAL_SMOKE=1`) and covered
  by `tests/test_integration_tutorial.py` (network-free: the silhouette/ARI/entropy
  helpers and the load→prep→integrate→score→concordance path on a synthetic
  two-condition dataset with *unequal* batch sizes). Suite 507 → 522. No new `pip`
  dependencies (the R reference uses the already-listed `harmony` package).

*Mixscape tutorial — `CalcPerturbSig` + `RunMixscape` + `MixscapeLDA`, side by side with R Seurat (#40)*

- `tutorials/mixscape_vignette.md` with `thp1_mixscape_tutorial.py`,
  `thp1_mixscape_verify.R`, and `generate_mixscape_plots.py` — the pooled-CRISPR
  Mixscape workflow (`calc_perturb_sig` / `run_mixscape` / `mixscape_lda`) on the
  THP-1 ECCITE-seq screen (GSE153056), compared call-for-call against Seurat on the
  same GEO bytes and a shared variable-feature basis.
- **First real-data fidelity result for the Mixscape features** (all of which
  landed after PR #10 with only synthetic-fixture tests): per-cell class
  concordance is **97.45 %** for both the global class (KO/NP/NT) and the full
  `<gene> KO`/`NP` class. All NT cells agree, the same 14 guides read zero-effect on
  both sides, and the strong interferon-γ hits agree ≥97 %; the residual is
  isolated to the weak boundary guides (MYC/SPI1/BRD4/CUL3) where the EM mixture is
  init-sensitive — a genuine method-level difference (scipy `GaussianMixture` vs R
  `mixtools`, plus per-gene DE tie-breaking), documented in the walkthrough. No
  defect found on a far more stochastic pipeline than the hashing demuxers.
- Added to the opt-in tutorial smoke suite (`TRUECELL_TUTORIAL_SMOKE=1`) and covered
  by `tests/test_mixscape_tutorial.py` (network-free: the perturbation-table /
  concordance helpers and the load→signature→classify→LDA path on a synthetic screen
  with known KO truth). Suite 496 → 507. No new `pip` dependencies (the R reference
  adds the `mixtools` CRAN package for `RunMixscape`).

*Cell-hashing tutorial — `HTODemux` + `MULTIseqDemux`, side by side with R Seurat (#39)*

- `tutorials/hashing_vignette.md` with `pbmc_hashing_tutorial.py`,
  `pbmc_hashing_verify.R`, and `generate_hashing_plots.py` — demultiplexing the
  8-hashtag Cell-Hashing dataset (GSE108313) with `hto_demux` / `multiseq_demux`,
  compared call-for-call against Seurat on byte-identical GEO input.
- **First real-data fidelity result for the hashing features** (all of which
  landed after PR #10 with only synthetic-fixture tests): `HTODemux` is **99.81 %**
  call-concordant with Seurat for both the global class and the sample
  assignment — confirming the CLR-margin fix (#32) and the `clara` default (#34).
  `MULTIseqDemux` agrees on 94.67 %; the residual is a genuine KDE-implementation
  difference (scipy `gaussian_kde` vs R `density()` — bandwidth *and* grid, which
  a single `nrd0` swap makes worse, not better), documented in the walkthrough.
- Added to the opt-in tutorial smoke suite (`TRUECELL_TUTORIAL_SMOKE=1`) and covered
  by `tests/test_hashing_tutorial.py` (network-free: species/concordance helpers
  and the load→demux→figure path on a synthetic barnyard). Suite 489 → 496. No new
  `pip` dependencies.

*Tutorial data infrastructure — the R-side scaffolding for expanding tutorial coverage (#38)*

- `truecell.datasets.pbmc_hashing` (GSE108313) and `thp1_eccite` (GSE153056) —
  loaders for the Cell-Hashing and ECCITE-seq/Mixscape datasets, parsed straight
  from their original GEO plain-text files so R and Python read identical counts.
  The ECCITE loader also returns the per-cell guide/replicate metadata, so a
  Mixscape tutorial can start from the same annotated state as R's `thp1.eccite`.
- `truecell.datasets.ifnb` and `panc8`, with `tutorials/export_seuratdata.R` — a
  one-time R bridge that exports the curated SeuratData objects (which have no
  clean cross-language raw source) to a gzipped 10x folder that `read_10x` reads.
  Verified end to end: R exported panc8 and Python read back **51,767,089**
  nonzeros — matching R to the entry — with barcodes and metadata aligned.
- No new `pip` dependencies (the loaders are pure pandas/scipy). R side adds
  `SeuratData` + `harmony`. Very wide count tables are parsed once and memoised to
  a `.npz` sidecar, so a repeat load is ~0.2s rather than minutes.

*Reference mapping and label transfer (milestone v0.3.0)*

- `find_transfer_anchors` and `transfer_data` — atlas-based annotation with
  `pcaproject`/`cca` reduction and both classification and imputation. (#22)
- `map_query` and `project_umap` — place a query dataset in the reference's
  existing UMAP. (#23)

*Integration (milestone v0.2.0, completing it)*

- `integrate_data` and `integrate_layers` — CCA/RPCA anchor-based integration,
  alongside the Harmony path released in 0.2.0. (#21)

*Dimensionality reduction (milestone v0.5.0)*

- `run_spca` — supervised PCA. (#19)
- `glm_pca` — GLM-PCA with Poisson (#19) and negative-binomial (#20) families.
  Pure NumPy/SciPy; the `glmpca-py` dependency proved unnecessary.

*Pseudobulk and differential expression (milestone v0.6.0)*

- `aggregate_expression` and `find_conserved_markers`. (#10)
- `find_markers(test_use="deseq2")` — pseudobulk DESeq2 via optional
  `pydeseq2`. (#11)
- `find_markers(test_use="mast")` — MAST two-part hurdle test. (#12)
- `find_markers(test_use="bimod")` — the McDavid 2013 likelihood-ratio
  test. (#13)

*Spatial transcriptomics (milestone v0.7.0)*

- `load_merscope` — Vizgen MERSCOPE loader. (#14)
- `find_spatially_variable_features` — Moran's I (#15) and markvariogram (#18).
- `VisiumV2` and `load_visium(image=)` — the tissue-image data layer. (#16)
- `spatial_dim_plot` and `spatial_feature_plot` — H&E overlays. (#17)

*Scale and performance (milestone v0.8.0)*

- `sketch_data`, `project_data`, and `leverage_score` — leverage-weighted
  subsampling for million-cell datasets. (#24)
- `LazyMatrix` — BPCells-style on-disk matrices built on NumPy memory-mapping,
  no new dependency. (#25)

*Specialized assays (milestone v0.9.0)*

- `hto_demux` — `HTODemux` cell-hashing demultiplexing. (#26)
- `multiseq_demux` — MULTI-seq demultiplexing. (#27)
- `calc_perturb_sig` and `run_mixscape` — pooled-CRISPR analysis. (#28)
- `mixscape_lda` — supervised map separating guide populations. (#29)
- `plot_perturb_score` and `mixscape_heatmap`. (#30)
- `truecell._clara` and `hto_demux(kfunc="clara")` — an in-tree port of R's
  `cluster::clara` k-medoids, which is what `HTODemux` actually uses. Needs no
  sklearn. (#33)

  **Known caveat:** R's `clara` is *not* reproducible across CPU architectures —
  it accepts swaps on any improvement below zero, so one ulp in one distance
  flips the whole clustering, and `clara.c` fuses a multiply-add on arm64 that
  it rounds twice on x86-64. "Match R" is therefore not well-defined. This port
  deliberately follows plain IEEE double arithmetic (= `clara.c` on x86-64,
  and what NumPy gives everywhere), and is exact against that reference. It can
  disagree with an arm64 R build, by design.

### Changed

- **Supported Python is now 3.12–3.13; 3.10 and 3.11 are dropped.** The CI matrix
  moves with it, and `requires-python` becomes `>=3.12`.

  The floor tracks [SPEC 0](https://scientific-python.org/specs/spec-0000/) — the
  three-years-past-release window numpy, scipy, pandas and scikit-learn keep for
  themselves — rather than CPython's five-year EOL. By that rule 3.10 lapsed in
  Oct 2024 and 3.11 in Oct 2025, both already past; going by EOL alone would have
  held 3.11 until Oct 2027. Those four packages are what actually constrain this
  library, so theirs is the calendar worth following.

  The full suite passes identically on both legs — 616 passed / 17 skipped — as
  do all 17 tutorial smoke tests, which CI skips on every leg, run here against
  the real datasets.

  **Python 3.14 is not included, though it very nearly works.** Every package in
  the set has a cp314 manylinux wheel except `harmonypy`, which publishes
  cp39–cp313 only. Without a wheel, uv builds it from source, and that needs BLAS
  plus a CMake-fetched armadillo `ubuntu-latest` does not have. Forcing a
  wheels-only resolve is worse: it backtracks to `harmonypy` 0.2.0, which depends
  on torch and pulls in triton and 24 `nvidia-*` packages. Dropping the
  `integration` extra on a 3.14 leg does resolve clean (95 packages, wheels only)
  but would leave 18 harmony tests unrun there. Deferred until `harmonypy` ships
  a cp314 wheel; see `ROADMAP.md`.

  **Nothing breaks retroactively.** `pip` on 3.10 or 3.11 resolves to 0.2.0, the
  last release declaring `>=3.10`.

  *Also removed:* the `tomli` dev dependency (`tomllib` is stdlib from 3.11) and
  its import fallback in `tests/test_packaging.py` — the only version-gated code
  in the repo. `[tool.ruff] target-version` moves to `py312`.

- **`hto_demux` now defaults to `kfunc="clara"`**, matching Seurat; it first
  shipped defaulting to `"kmeans"`. Callers who never passed `kfunc` get
  different output: ~1% of cells change class on synthetic panels, rising with
  tag count to ~3.5% at 12 tags — where `clara` is also the *more* accurate of
  the two. Accuracy is otherwise a wash, so this is a fidelity change, not a
  quality one. `"kmeans"` remains available. Both scale linearly in cells;
  `clara` costs a roughly constant 4× (~1.3 s vs ~0.3 s at 100k cells), so
  choose on fidelity rather than speed. (#34)
- `find_multi_modal_neighbors` is now a full two-stage port of Seurat's WNN
  (`FindModalityWeights` + `MultiModalNN`), replacing an approximation that used
  a linear distance ratio and blended per-modality SNN graphs instead of doing a
  joint neighbour search. The old formula was monotone in the right quantity but
  had no dynamic range, pinning every weight near 0.5 — a weight stuck at 0.5
  cannot say "this cell is decided by protein", which is the one thing WNN
  exists to say. On synthetic data where one group separates only in RNA and
  another only in ADT, the port now gives them ADT weights of 0.073 and 0.993
  (previously 0.482 and 0.575). (#31)
- `hto_demux` and `multiseq_demux` default to `margin=1` instead of `margin=2`.
  **Their behaviour is unchanged** — this compensates for the `_clr_normalize`
  fix below, which would otherwise have silently broken both. Note that
  `margin=1` for hashing is deliberate and correct despite Seurat's *ADT* advice
  being `margin=2`: hashing wants per-hashtag-across-cells, which is what
  Seurat's hashing vignette does at its own default. (#32)

### Fixed

- `integrate_layers(method="rpca")` **under-integrated ~4×** versus Seurat's RPCA
  on real data — on the ifnb benchmark it reached batch-mixing entropy 0.222
  against Seurat's 0.914, with cell-type recovery (0.444) *below* the uncorrected
  baseline, while `reduction="cca"` and `run_harmony` matched Seurat to three
  decimals. Reading the real Seurat source (`ReciprocalProject`, `FindNN`) against
  an anchor-count probe showed the reciprocal-PCA path diverging three ways: it
  scaled the batches **globally** instead of per-object (Seurat's `SplitObject →
  ScaleData` per object), leaving each batch's mean shift in PC1 so reciprocal PCA
  under-found mutual pairs; it searched the **raw** projection instead of Seurat's
  `l2.norm` (standardise each dimension by its SD, then L2-normalise each cell), so
  PC1's variance swamped the neighbour search; and it applied the expression-space
  anchor **filter** Seurat disables for reciprocal PCA. Fixing all three lifts RPCA
  batch-mixing to **0.867** and cell-type recovery to **0.677** (now above
  baseline), with CCA and Harmony unchanged. The residual to 0.914 is the expected
  exact-vs-annoy-neighbour / scikit-learn-vs-irlba-PCA gap. Regression tests: a unit
  test of the embedding normalisation, a check that the RPCA weight embedding is
  L2-normalised (the fix's observable signature — pre-fix rows were 0.79–0.92), and
  a gated ifnb batch-mixing floor, since the *emergent* under-integration reproduces
  on no synthetic fixture (both a 3-type and a hard 6-type unequal-batch fixture
  integrate fine on the pre-fix code). Completes the RPCA pair found in #41. (#42)

- `find_integration_anchors(reduction="rpca")` crashed with `IndexError` on any
  pair of datasets with **unequal cell counts** — i.e. every real dataset (the
  ifnb benchmark is CTRL 6,548 vs STIM 7,451). The reciprocal-PCA branch passed its
  mutual-nearest-neighbour helper the reference/query projections in the wrong
  order, so the query-neighbour list was sized to the reference and indexed past
  its end whenever the query was larger. Balanced synthetic fixtures (equal batch
  sizes) never tripped it. Fixed by restoring the argument order, with two
  regression tests over unequal-size batches (both orderings). Found while building
  the ifnb integration tutorial (#41). *A separate, deeper RPCA under-integration
  (~4× vs Seurat's RPCA) was found at the same time and is **fixed in #42** — see
  the entry above; `reduction="cca"` and `run_harmony` were unaffected throughout.*

- **BREAKING** — `normalize_data`'s CLR `margin` argument was inverted relative
  to Seurat. `margin=1` is now per-feature across cells (Seurat's default) and
  `margin=2` is per-cell across features (what ADT panels want), matching the
  axis R's `CustomNormalize` passes to `apply(data, MARGIN = margin, ...)`.
  Verified against R: truecell `margin=2` reproduced Seurat `margin=1` and vice
  versa, agreeing to 5e-6. Only the axis was wrong — the per-vector kernel was
  always exact.

  *Who is affected:* callers passing `margin` explicitly to `normalize_data`,
  `hto_demux`, or `multiseq_demux`. Callers using the defaults are unaffected.

  This was the sole cause of the CBMC tutorial's `ADT.weight` gap against
  Seurat; eight of nine cell types now match to 0.02 or better. (#32)

- `sctransform`'s regularized NB model was wrong in four places, and the errors
  compounded into a normalization that erased the fine cell subsets SCTransform
  exists to resolve. A method-of-moments estimator stood in for `theta.ml`; the
  regularization was smoothed against the **arithmetic** gene mean where R uses
  the **geometric** mean, and targeted `log(theta)` rather than the
  overdispersion factor; and residual variance — which ranks the variable
  features — was computed from residuals clipped at `sqrt(N/30)` where Seurat
  clips at `sqrt(N)`, applying the tighter clip only to the stored `scale.data`.
  Verified against a live Seurat 5.5.1 / sctransform 0.4.3 run on PBMC 3k, the
  regularized intercept now matches R at Spearman 1.0000, theta at 0.96, and
  residual variance at 0.9986, with 2,913 of 3,000 variable features shared —
  previously those were 1.0000, **−0.89**, **−0.07** and **414 of 3,000**. (#37)

  *What it looked like:* the SCTransform tutorial resolved **9** clusters against
  R's 12 — and, the real tell, *fewer* than the 11 from plain log-normalization,
  inverting the vignette's whole claim that SCTransform resolves finer subsets.
  It now resolves 13 with 4 T-cell subsets against log-normalization's 11 and 2,
  recovering the pDC, CD8 naive/memory and interferon-response populations. The
  Poisson GLM was never at fault — its intercept and slope always matched R
  exactly; only what was built on top of it was wrong.

  *Also:* `sctransform` now takes `vst_flavor`, defaulting to `"v2"` as Seurat 5
  does (depth slope fixed at `log(10)`, non-overdispersed genes modelled as pure
  Poisson, a variance floor), with `"v1"` for the original 2019 model. Under
  `"v1"` Python and R both resolve 13 clusters; at the `"v2"` default Truecell
  resolves 13 to R's 12, a real one-cluster difference (R is stable at 12 across
  seeds) left by `vst`'s random step-1 gene sample and the different clustering
  libraries. The assay's `meta_data` now also carries `gmean`.

  *Why it went unseen:* nothing compared the model against R. The tutorial's
  cluster count was documented as an expected implementation difference and
  carried a ⚠️ in `sctransform_vignette.md`, which made a real defect look like a
  known caveat — and `tutorials/README.md` claimed an "exact match" on the 3,000
  variable features when 13.8% of them agreed. `tests/test_sctransform_r_fidelity.py`
  now pins each numerical primitive against R directly, including a port of
  `bw.SJ` (Sheather–Jones; SciPy has no equivalent) that matches R to 3e-7.

- `tutorials/pbmc3k_tutorial.py` — the tutorial the README sends new users to
  first — crashed with `KeyError: 'cluster'` on every fresh install. pandas 3
  stopped passing the grouping column into the callable of
  `groupby(...).apply(...)`, so the top-markers table came back without the
  column the next line filtered on. It now builds the table per cluster and runs
  on pandas 2.0 through 3.x. (#36)

  *Why it went unseen:* the old code works on pandas 2, `pyproject` declares
  `pandas>=2.0`, and no test executed a tutorial — so a developer venv holding
  pandas 2 passed while a fresh `pip install` resolved pandas 3 and broke. The
  full suite passed on the very install where the tutorial died. Tutorials now
  have execution coverage: `tests/test_tutorial_marker_tables.py` runs in CI, and
  `tests/test_tutorial_smoke.py` runs each tutorial end-to-end behind
  `TRUECELL_TUTORIAL_SMOKE=1`.

  Note for anyone touching the plot generators: they use the same
  `groupby(...).apply(...)` idiom and were **not** affected — they never read the
  dropped column. They were rewritten to match anyway, preserving output exactly.
  The obvious rewrite (`sort_values(...).groupby(...).head(n)`) is wrong there: it
  returns the same genes interleaved across clusters, silently scrambling
  `DoHeatmap`'s per-cluster blocks. `test_top_genes_is_cluster_major` pins it.

### Documentation

- CBMC CITE-seq tutorial: Step 8's WNN section written against real figures for
  the first time, which is what exposed both the WNN approximation and the CLR
  margin bug. (#31, #32)
- Side-by-side R Seurat plots added to the PBMC 8k and CBMC tutorials, and
  misleading R/Python figure comparisons corrected. (#8, #9)

## [0.2.0] - 2026-07-05

First release with batch correction, and the last release to date.

### Added

- `run_harmony` and `integrate_layers` — Harmony batch correction. (#6)
- `find_multi_modal_neighbors` and `run_umap(graph=)` — WNN. (#6)
  *Superseded:* see the full WNN port under [Unreleased].
- `run_ica` and `run_tsne` — additional reductions. (#6)

### Fixed

- Spatial tutorial figures are written next to the script rather than into the
  working directory, so the tutorial is safe to run standalone. (#5)
- README links use absolute GitHub URLs, so they resolve on the PyPI page. (#7)

## [0.1.1] - 2026-07-04

First release published to PyPI — `pip install truecell` works from here on.

### Added

- Spatial Seurat parity: loaders, neighborhood analysis, niches, and
  composition. (#4)
- Xenium spatial tutorial, verified against R Seurat to 8 significant
  figures. (#4)
- [`ROADMAP.md`](ROADMAP.md) — the milestone plan. (#2)
- `truecell/py.typed` — the package ships PEP 561 type information, so a
  downstream `mypy` reads truecell's annotations rather than treating it as
  untyped. (#4)

### Fixed

- Pin `numba>=0.59` so the `[analysis]` and `[all]` extras resolve on Python
  3.10+. (#2)
- The README Quick Start example now produces the 500 cells it claims. (#3)

## [0.1.0] - 2026-06-30

Initial release: a port of Seurat's core data structures and analysis pipeline.
Tagged but never published to PyPI; `0.1.1` was the first release on PyPI.

### Added

- Core objects: `Truecell`, `Assay`, `Assay5`, `StdAssay`, `DimReduc`, `Graph`,
  `Neighbor`, `LogMap`, `JackStrawData`, `TruecellCommand`.
- Pipeline: `normalize_data`, `find_variable_features`, `scale_data`,
  `percentage_feature_set`, `run_pca`, `find_neighbors`, `find_clusters`,
  `run_umap`, `find_markers`.
- `sctransform`, `module_score`, `jack_straw`.
- Spatial primitives: `FOV`, `Centroids`, `Segmentation`, `Molecules`.
- Plotting, I/O, AnnData interop, and the bundled example datasets.

[Unreleased]: https://github.com/GenomicAI/truecell/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/GenomicAI/truecell/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/GenomicAI/truecell/compare/v0.9.0...v1.0.0
[0.9.0]: https://github.com/GenomicAI/truecell/compare/v0.2.0...v0.9.0
[0.2.0]: https://github.com/GenomicAI/truecell/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/GenomicAI/truecell/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/GenomicAI/truecell/releases/tag/v0.1.0
