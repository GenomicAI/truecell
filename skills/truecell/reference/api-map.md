# truecell API map

Every public function, with its real signature and its Seurat equivalent.
The signatures are the code's: `tests/test_api_map_signatures.py` checks each one
against it, parameter for parameter and default for default.
`seurat` / `obj` as the first parameter means a `Truecell` object.

**Read the return column.** `None` means the function mutates in place — see
contract 1 in the parent skill.

---

## Objects

| Seurat | truecell |
|---|---|
| `CreateSeuratObject` | `create_truecell_object` |
| `DietSeurat` | `diet_truecell` |
| `CreateAssayObject` | `create_assay_object` / `create_assay5_object` |
| `Seurat`, `Assay`, `Assay5`, `DimReduc`, `Graph`, `Neighbor` | same class names |
| `SplitObject`, `CellsByIdentities`, `RegroupIdents` | `split_object`, `cells_by_identities`, `regroup_idents` |
| `TopFeatures`, `TopCells`, `TopNeighbors`, `HVFInfo` | `top_features`, `top_cells`, `top_neighbors`, `hvf_info` |

```python
create_truecell_object(counts, assay="RNA", min_cells=0, min_features=0,
                     project="SeuratProject", feature_names=None, cell_names=None,
                     meta_data=None, use_v5=True, names_field=1,
                     names_delim="_") -> Truecell
create_assay_object(counts=None, data=None, min_cells=0, min_features=0,
                    feature_names=None, cell_names=None, key="") -> Assay
create_assay5_object(counts=None, data=None, min_cells=0, min_features=0,
                     feature_names=None, cell_names=None, key="") -> Assay5
log_truecell_command(object_, func_name, params=None, assay=None, reduction=None) -> TruecellCommand
as_graph(x, cell_names=None, assay_used=None, weighted=True) -> Graph

# Object helpers (top level). Orders follow Seurat: split_object by first
# appearance, cells_by_identities by level (or the idents/cells you pass).
split_object(obj, split_by="ident") -> dict[str, Truecell]     # missing values dropped
cells_by_identities(obj, idents=None, cells=None, return_null=False) -> dict[str, list[str]]
regroup_idents(obj, metadata) -> Truecell                          # in place
top_features(reduction, dim=1, nfeatures=20, projected=False, balanced=False)
top_cells(reduction, dim=1, ncells=20, balanced=False)
#   reduction = obj.reductions["pca"]; dim is 1-based; balanced -> {"positive": [...], "negative": [...]}
top_neighbors(neighbor, cell, n=5) -> list[str]                    # cell is a name
hvf_info(obj, method=None, status=False, assay=None) -> DataFrame  # status adds variable, rank
```

Classes exported: `Truecell`, `Assay`, `Assay5`, `StdAssay`, `DimReduc`, `Graph`,
`Neighbor`, `JackStrawData`, `LogMap`, `KeyMixin`, `TruecellCommand`.

## Loading data

Not top-level — import from the submodule.

```python
from truecell.io import read_10x, read_10x_h5, read_mtx, read_starsolo, read_parse_bio, \
                        read_10x_probe_metadata
# Each returns (csc_matrix, features, cells), features as rows, or a dict of those
# where Seurat returns a list: one per feature type (read_10x: "Gene Expression"
# first, the rest sorted; read_10x_h5: order of appearance) or per HDF5 genome.
read_10x(data_dir, gene_column=2, cell_column=1, unique_features=True, strip_suffix=False, *, var_names=None, make_unique=None)
#   data_dir: a directory, a list (barcodes prefixed "1_", "2_") or a dict {name: dir} ("name_")
read_10x_h5(filename, use_names=True, unique_features=True)          # needs h5py
read_mtx(mtx, cells, features, cell_column=1, feature_column=2, cell_sep="\t", feature_sep="\t", skip_cell=0, skip_feature=0, mtx_transpose=False, unique_features=True, strip_suffix=False)
read_starsolo(data_dir, **kwargs)        # kwargs go to read_mtx
read_parse_bio(data_dir)
read_10x_probe_metadata(data_dir, filename="raw_probe_bc_matrix.h5")   # DataFrame or None

from truecell.datasets import pbmc3k, pbmc8k, cbmc_citeseq, pbmc_hashing, thp1_eccite, \
                            ifnb, panc8, xenium_mouse_brain, visium_mouse_brain
pbmc3k(data_dir=None, force_download=False) -> (counts, genes, cells)
cbmc_citeseq(data_dir=None, force_download=False, species_prefix="HUMAN_")
xenium_mouse_brain(data_dir=None, force_download=False) -> Path   # a directory, for the loaders
visium_mouse_brain(data_dir=None, force_download=False) -> Path
ifnb(data_dir=None)     # ifnb and panc8 need `Rscript tutorials/export_seuratdata.R <name>` once
panc8(data_dir=None)
```

Everything caches to `~/.truecell_data/` (~770 MB for the full set). A download shorter
than the server announced raises and leaves no file. Where a loader takes `force_download=True`, that
replaces what is cached.

```python
from truecell.compat.anndata import as_anndata, from_anndata
as_anndata(seurat, assay=None, spatial_key="spatial", fov_key="fov")
from_anndata(adata, assay=None, spatial_key="spatial", fov_key="fov",
             image_resolution="lowres", names_field=1, names_delim="_") -> Truecell
#   identities from obs["ident"] (as_anndata writes it), else from the cell names
#   assay=None: the name as_anndata wrote, else "RNA"
```

Space goes both ways in Scanpy's layout: `obsm["spatial"]` (x, y per cell),
`obs["fov"]` (the image), `uns["spatial"][library]` (a `VisiumV2`'s image and scale
factors). `Segmentation.as_centroids()` is SeuratObject's `as(seg, "Centroids")`.

## Preprocessing

| Seurat | truecell | Returns |
|---|---|---|
| `PercentageFeatureSet` | `percentage_feature_set` | `None` |
| `NormalizeData` | `normalize_data` | `None` |
| `FindVariableFeatures` | `find_variable_features` | `None` |
| `ScaleData` | `scale_data` | `None` |
| `SCTransform` | `sctransform` | the object |
| `SelectSCTIntegrationFeatures` | `select_sct_integration_features` | a list of genes |
| `FetchResiduals` | `fetch_residuals` | a `DataFrame`, genes × cells |
| `GetResidual` | `get_residual` | the object, more genes in `scale.data` |

```python
percentage_feature_set(seurat, pattern=None, col_name=None, assay=None, layer="counts",
                       features=None) -> None      # a pattern or a list of genes
normalize_data(seurat, normalization_method="LogNormalize", scale_factor=10000.0,
               assay=None, margin=1) -> None
find_variable_features(seurat, selection_method="vst", nfeatures=2000, assay=None,
                       layer=None, mean_cutoff=(0.1, 8), dispersion_cutoff=(1, inf),
                       num_bin=20, binning_method="equal_width", loess_span=0.3,
                       clip_max=None) -> None
scale_data(seurat, features=None, vars_to_regress=None, assay=None, do_scale=True,
           do_center=True, scale_max=10.0, layer="data", split_by=None,
           model_use="linear") -> None
sctransform(seurat, assay=None, new_assay_name="SCT", n_cells=5000, n_genes=2000,
            n_features=3000, min_cells=5, vars_to_regress=None, clip_range=None,
            gene_chunk=500, seed=1448145, set_default=True, vst_flavor="v2",
            bw_adjust=3.0, verbose=False, do_center=True, keep_zeros=False,
            sample_col=None, variance_cutoff=1.3, fill_missing=False,
            return_only_var_genes=True, residual_features=None, do_scale=False)
```

- `normalization_method`: `"LogNormalize"`, `"CLR"`, `"RC"`. `margin=1` = per
  feature, `2` = per cell (matters for CLR on protein/HTO assays).
- `sctransform(keep_zeros=True)` leaves a raw 0 at 0 in the corrected counts, where
  Seurat's correction can give a shallow cell a count of a gene it had no read of.
  `sample_col` is for the warning about that only. Neither is in Seurat.
- `sctransform` on split counts (`split_layers`) fits one model per layer.
  `n_features=None` keeps the genes whose residual variance reaches `variance_cutoff`.
- `sctransform` keeps the residuals of the variable genes. `return_only_var_genes=False`
  keeps every gene's, and `residual_features=[...]` those of the genes named.
- `selection_method`: `"vst"` (default; honours `nfeatures`), `"mvp"` /
  `"dispersion"` (honours `mean_cutoff` / `dispersion_cutoff` instead).
- `scale_data(features=None)` scales the **variable features**, as Seurat does.
  Pass `features=truecell.generics.features(obj)` for `ScaleData(features = rownames(obj))`.
- `vst_flavor="v2"` is Seurat 5's model; `"v1"` is the 2019 one.

## Dimensional reduction

| Seurat | truecell |
|---|---|
| `RunPCA` | `run_pca` |
| `RunICA` | `run_ica` |
| `RunSPCA` | `run_spca` |
| `RunTSNE` | `run_tsne` |
| `RunUMAP` | `run_umap` |
| `JackStraw` / `ScoreJackStraw` | `jack_straw` / `score_jackstraw` |

```python
run_pca(seurat, n_pcs=50, features=None, assay=None, reduction_name="pca",
        reduction_key="PC_", seed=42, layer="scale.data",
        weight_by_var=True) -> None
run_ica(seurat, nics=50, features=None, assay=None, reduction_name="ica",
        reduction_key="IC_", seed=42, layer="scale.data", max_iter=100,
        tol=1e-6, rev_ica=False) -> None   # FastICA run as RunICA's; nics > features raises
run_spca(seurat, graph, npcs=50, features=None, assay=None, reduction_name="spca",
         reduction_key="SPC_", seed=42, layer="scale.data") -> None     # graph is required
run_tsne(seurat, dims=range(5), reduction="pca", n_components=2, perplexity=30.0,
         reduction_name="tsne", reduction_key="tSNE_", seed=42, assay=None,
         features=None, cells=None, distance_matrix=None) -> None
run_umap(seurat, dims=None, reduction="pca", graph=None, n_components=2,
         n_neighbors=30, min_dist=0.3, metric="cosine", reduction_name="umap",
         reduction_key=None, seed=42, assay=None, n_epochs=None, features=None,
         layer="data", spread=1.0, a=None, b=None, learning_rate=1.0,
         repulsion_strength=1.0, negative_sample_rate=5, set_op_mix_ratio=1.0,
         local_connectivity=1.0, metric_kwds=None, angular_rp_forest=False,
         init="spectral", densmap=False, dens_lambda=2.0, dens_frac=0.3,
         dens_var_shift=0.1) -> None
                                     # key None: "umap" -> "umap_"; graph mode: 200 epochs
glm_pca(seurat, n_components=10, features=None, assay=None, reduction_name="glmpca",
        reduction_key="GLMPC_", family="poisson", layer="counts", max_iter=100,
        tol=1e-4, penalty=1.0, learning_rate=0.1, theta=100.0, optimize_theta=True,
        seed=42) -> None
jack_straw(seurat, reduction="pca", dims=20, num_replicate=100, prop_freq=0.01,
           layer="scale.data", seed=0) -> JackStrawData
score_jackstraw(seurat, reduction="pca", dims=5, score_thresh=1e-5) -> np.ndarray
```

`jack_straw` raises on a reduction that is not a PCA, and on an SCT assay, as Seurat stops.

`run_umap` takes **one** of `dims=` on a reduction, `graph=` (a graph name) and
`features=` (genes), and raises with none or several: like `RunUMAP` it
has no default `dims`. `find_neighbors` uses the first 10 dimensions and
`run_tsne` the first 5 unless told otherwise, Seurat's `1:10` and `1:5`. `glm_pca` runs on `counts`, not scaled data.

## Graphs and clustering

```python
find_neighbors(seurat, dims=range(10), k_param=20, assay=None, reduction="pca",
               graph_name=None, return_neighbor=False, compute_snn=None,
               prune_snn=1/15, seed=42, l2_norm=False) -> None
```

`return_neighbor=True` stores the raw KNN (indices + distances) as a `Neighbor`
in `seurat.neighbors["<assay>.nn"]` (the reduction's assay) and builds **no** graphs — Seurat's
`return.neighbor`. Note the dot: `RNA.nn` for the Neighbor, `RNA_nn`/`RNA_snn`
for the graphs. Indices are 0-based where R's `Indices()` are 1-based.

```python
find_clusters(seurat, resolution=0.8, algorithm=1, graph_name=None, random_seed=0,
              n_iter=10, group_singletons=True, cluster_name=None, modularity_fxn=1,
              n_start=None, optimizer="seurat", n_iterations=None) -> None
find_multi_modal_neighbors(seurat, reduction_list=("pca", "apca"), dims_list=None,
                           k_nn=20, l2_norm=True, knn_graph_name="wknn",
                           snn_graph_name="wsnn", knn_range=200, prune_snn=1/15,
                           sd_scale=1.0, cross_constant=None, smooth=False, seed=42) -> None
```

- `find_neighbors` writes `graphs["{assay}_nn"]` and `graphs["{assay}_snn"]`,
  `{assay}` being the assay the reduction was made from, as in Seurat: a protein
  PCA (`apca`, run on `ADT`) gives `ADT_nn` / `ADT_snn` whatever assay is active.
  `assay=` is not used then (it warns if it differs).
- `find_clusters` reads `{active assay}_snn` unless `graph_name=` is given (so
  `graph_name="ADT_snn"` after neighbours on `apca`, as in Seurat), and writes
  `meta_data["seurat_clusters"]` plus the active identity.
- `algorithm`: **1** = Louvain (default), **2** = Louvain with multilevel
  refinement, **3** = smart local moving, **4** = Leiden. For 1–3,
  `optimizer="seurat"` runs Seurat's own optimiser, so the same graph gives
  Seurat's labels, and `optimizer="igraph"` runs the single igraph pass of
  truecell 1.2. `n_iterations` is a deprecated alias of `n_iter`.
- `n_start=None` is 10 random starts for 1–3 and one for Leiden, as in Seurat. A number
  makes Leiden keep the best of that many runs.
- `group_singletons=True` absorbs size-1 clusters into their best-connected
  neighbour, as Seurat's `GroupSingletons` does.
- `seed` has no effect in `find_neighbors` or `find_multi_modal_neighbors`: the
  neighbour searches are exact, and Seurat's functions take no seed.

## Differential expression → `truecell-differential-expression`

```python
find_markers(seurat, ident_1, ident_2=None, assay=None, layer=None, test_use="wilcox",
             only_pos=False, min_pct=0.01, logfc_threshold=0.1, features=None,
             latent_vars=None, sample_col=None, max_cells_per_ident=None,
             random_seed=1, fc_layer="data", recorrect_umi=True,
             min_cells_group=3, group_by=None, subset_ident=None,
             min_diff_pct=-inf, min_cells_feature=3) -> pd.DataFrame
find_all_markers(seurat, assay=None, layer=None, test_use="wilcox", only_pos=False,
                 min_pct=0.01, logfc_threshold=0.1, sample_col=None,
                 max_cells_per_ident=None, random_seed=1, return_thresh=0.01,
                 fc_layer="data", recorrect_umi=True, min_cells_group=3, group_by=None,
                 features=None, latent_vars=None, min_diff_pct=-inf,
                 min_cells_feature=3) -> pd.DataFrame
find_conserved_markers(seurat, ident_1, grouping_var, ident_2=None, assay=None,
                       layer=None, test_use="wilcox", only_pos=False, min_pct=0.01,
                       logfc_threshold=0.1, features=None, fc_layer="data",
                       meta_method="minimump", recorrect_umi=True,
                       min_cells_group=3, latent_vars=None, max_cells_per_ident=None,
                       random_seed=1, min_diff_pct=-inf, min_cells_feature=3) -> pd.DataFrame
aggregate_expression(seurat, group_by="ident", assays=None, features=None,
                     layer="counts", return_object=False,
                     normalization_method="LogNormalize", scale_factor=10000.0,
                     totals_from_all_features=False)
```

`test_use`: `wilcox` · `t` · `bimod` · `LR` · `negbinom` · `poisson` · `mast` · `deseq2` · `roc`.

`layer` is the layer tested (Seurat's `slot`; `negbinom`, `poisson` and `deseq2`
always test `counts`). `fc_layer` is Seurat's `fc.slot`: the fold change and
`pct.1`/`pct.2` come from it, `data` by default, whatever `layer` says.

`PrepSCTFindMarkers` → `prep_sct_find_markers(obj, assay="SCT")`. Required before
`find_markers` on an SCT assay carrying **more than one** model (several objects
SCTransformed separately, then merged): `find_markers` raises without it.

## Integration and mapping → `truecell-integration`

```python
run_harmony(seurat, group_by, reduction="pca", dims=None, reduction_name="harmony",
            reduction_key="harmony_", theta=None, lambda_=None, sigma=0.1,
            nclust=None, max_iter_harmony=10, assay=None, seed=0, tau=0,
            block_size=0.05, max_iter_cluster=None, epsilon_cluster=None,
            epsilon_harmony=None) -> None      # Seurat's: max_iter_cluster=20, epsilon_cluster=1e-5
integrate_layers(seurat, method="harmony", orig_reduction="pca", new_reduction=None,
                 group_by=None, assay=None, normalization_method="LogNormalize",
                 **kwargs) -> None
find_integration_anchors(objects, anchor_features=2000, reduction="cca", dims=30,
                         k_anchor=5, k_filter=200, k_score=30, reference=None,
                         layer="scale.data", seed=42, scale=True,
                         normalization_method="LogNormalize", l2_norm=True,
                         max_features=200, assay=None) -> IntegrationAnchors
                                     # dims: a number or 0-based list; reference: an index or a list
prep_sct_integration(objects, assay=None, anchor_features=2000,
                     clip_range=None) -> list         # NEW objects; before the "SCT" anchors
select_integration_features(objects, nfeatures=2000, assay=None,
                            fvf_nfeatures=2000) -> list[str]
integrate_data(anchors, new_assay="integrated", k_weight=100, sd_weight=1.0,
               add_cell_ids=None, seed=42, sample_tree=None,
               preserve_order=False, normalization_method=None,
               features_to_integrate=None, dims=None,
               weight_reduction=None)                             # returns a NEW object
integrate_embeddings(anchors, reduction, new_reduction="integrated_dr",
                     dims_to_integrate=None, k_weight=100, sd_weight=1.0,
                     sample_tree=None, preserve_order=False,
                     weight_reduction=None) -> DimReduc
find_transfer_anchors(reference, query, anchor_features=None, reduction="pcaproject",
                      dims=30, k_anchor=5, k_filter=None, k_score=30, layer=None,
                      seed=42, scale=True, l2_norm=True,
                      max_features=200, normalization_method="LogNormalize",
                      reference_reduction=None,
                      recompute_residuals=True, npcs=None, project_query=False,
                      reference_assay=None, query_assay=None) -> TransferAnchors
transfer_data(anchors, refdata, k_weight=50, sd_weight=1.0,
              refdata_features=None, l2_norm=False, weight_reduction=None,
              dims=None) -> pd.DataFrame     # refdata={"l1": ..., "l2": ...} -> a dict of them
map_query(anchors, refdata=None, reference_reduction=None, reduction_model="umap",
          reduction_name="ref.umap", reduction_key="refUMAP_", k_weight=50,
          sd_weight=1.0, refdata_features=None, layer=None, new_reduction_name=None,
          projectumap_args=None, reference_dims=None, query_dims=None)
                                     # a dict of refdata also writes predicted.<name> on the query
project_umap(query, reference, reduction="pca", umap_reduction="umap", dims=None,
             reduction_name="ref.umap", reduction_key="refUMAP_", layer=None,
             query_reduction=None, k_param=30, annoy_metric="cosine") -> DimReduc
```

`integrate_layers(method=)`: `"harmony"` · `"cca"` · `"rpca"`. `group_by=` is
required for every method.

`seed` has no effect in `find_integration_anchors` or `find_transfer_anchors`:
their PCA and neighbour searches are exact, and Seurat's functions take no
seed. In `integrate_data` it seeds the per-pair weight PCA.

## Signature scoring

```python
add_module_score(seurat, features, pool=None, nbin=24, ctrl=100, name="Cluster",
                 assay=None, layer="data", seed=1, search=False)
cell_cycle_scoring(seurat, s_features=None, g2m_features=None, assay=None,
                   layer="data", set_ident=False, nbin=24, ctrl=None, seed=1)
CC_GENES     # Seurat's cc.genes.updated.2019 S / G2M sets, used when the args are None
# truecell.module_score.CC_GENES_2016 is Seurat's cc.genes (the older symbols)
```

`features` for `add_module_score` is a gene list, a list of gene lists, or a
`{name: genes}` dict. Columns land as `{name}1`, `{name}2`, … or the dict keys.
`cell_cycle_scoring` writes `S.Score`, `G2M.Score`, `Phase`. Genes not in the
assay are left out with a `RuntimeWarning` naming them; a programme left with
none, even ignoring case, raises `ValueError`, as Seurat stops.

## Demultiplexing and screens → `truecell-multimodal`

```python
hto_demux(seurat, assay="HTO", positive_quantile=0.99, init=None, nstarts=10,
          kfunc="clara", nsamples=100, normalize=True, margin=1, seed=42, verbose=False)
multiseq_demux(seurat, assay="HTO", quantile=0.7, autothresh=False, maxiter=5,
               qrange=None, normalize=True, margin=1, verbose=False)
calc_perturb_sig(seurat, assay="RNA", features=None, layer="data", labels="gene",
                 nt_class="NT", split_by=None, num_neighbors=20, reduction="pca",
                 ndims=15, new_assay="PRTB")
run_mixscape(seurat, assay="PRTB", labels="gene", nt_class="NT", de_assay="RNA",
             layer="scale.data", min_de_genes=5, min_cells=5, logfc_threshold=0.25,
             min_pct=0.1, pval_cutoff=0.05, iter_num=10, prtb_type="KO",
             new_class="mixscape_class", de_test="wilcox", seed=1, verbose=False,
             split_by=None, fine_mode=False, fine_mode_labels="guide_ID")
mixscape_lda(seurat, labels="gene", nt_class="NT", assay="PRTB", de_assay="RNA",
             layer="data", npcs=10, logfc_threshold=0.25, min_pct=0.1,
             pval_cutoff=0.05, de_test="wilcox", reduction_name="lda",
             reduction_key="LDA_", scale_max=10.0, seed=42, verbose=False)
```

## Spatial → `truecell-spatial`

```python
load_xenium(path, assay="Xenium", fov="fov", fov_column=None,
            project="SeuratProject", keep_controls=False)
load_visium(path, assay="Spatial", project="SeuratProject", image=True,
            image_resolution="lowres", filter_by_tissue=True, slice_name="slice1",
            filename="filtered_feature_bc_matrix.h5", separate_assays=None)
load_cosmx(path, expr_file=None, meta_file=None, assay="Nanostring", fov="fov",
           fov_column=None, project="SeuratProject", keep_controls=True)
load_merscope(path, expr_file=None, meta_file=None, assay="Vizgen", fov="fov",
              fov_column=None, project="SeuratProject", keep_controls=False)

create_centroids(coords, nsides=0, radius=None, theta=None, assay="", key="centroids_")
create_segmentation(coords, assay="", key="segmentation_")
create_molecules(coords, assay="", key="molecules_")
create_fov(coords, type_="centroids", nsides=0, radius=None, theta=None, assay="", key="fov_")
create_fovs(coords, fov=None, assay="", default_name="fov") -> dict[str, FOV]

get_tissue_coordinates(seurat, image=None) -> pd.DataFrame
spatial_knn(coords, k=10, query=None) -> (distances, indices)
nearest_neighbor_distance(seurat, group_by, reference, target=None, image=None) -> pd.DataFrame
local_neighborhood(seurat, group_by, reference=None, k=10, image=None) -> pd.DataFrame
build_niche_assay(seurat, group_by, image=None, k=20, niches=4, assay_name="niche",
                  cluster=True, seed=0, cluster_name="niches")
find_spatially_variable_features(seurat, features=None, method="markvariogram", k=10,
                                 weights="inverse_square", assay=None, layer="scale.data",
                                 image=None, r_metric=5.0, bandwidth=None,
                                 x_cuts=None, y_cuts=None) -> pd.DataFrame
composition_test(seurat, group_by, split_by, reference=None, sample_col=None) -> pd.DataFrame
```

The loaders' `fov` names the one image they build, as Seurat's `fov` argument does
(`load_visium` calls it `slice_name`); `fov_column` splits the cells into one image
per value of that column instead, and raises `KeyError` when the file has no such column.
`load_xenium` and `load_cosmx` also take `keep_controls="separate"`: an assay for each
kind of control probe.

Spatial classes: `SpatialImage`, `Centroids`, `Segmentation`, `Molecules`, `FOV`,
`VisiumV2`, `ScaleFactors`.

## Scale → `truecell-at-scale`

```python
leverage_score(obj, nsketch=5000, ndims=None, features=None, assay=None, layer="data",
               var_name="leverage.score", eps=0.5, seed=123) -> np.ndarray
sketch_data(obj, ncells=5000, method="LeverageScore", features=None, assay=None,
            layer="data", nsketch=5000, sketched_assay="sketch",
            var_name="leverage.score", seed=123)        # returns a NEW object
project_data(full, sketch, reduction="pca", full_reduction="pca.full",
             umap_reduction="umap", full_umap_reduction="ref.umap", refdata=None,
             project_umap=True, dims=None, k_weight=50, sd_weight=1.0,
             layer=None)                                # layer is deprecated
write_lazy_matrix(matrix, path, *, overwrite=False) -> LazyMatrix
open_lazy_matrix(path) -> LazyMatrix
is_lazy(x) -> bool
save_truecell(obj, file, on_disk="keep") -> Path     # LazyMatrix layers stay on disk
load_truecell(file, folder=None) -> Truecell
```

## Plotting → `truecell-plotting`

All 17 return a `matplotlib.figure.Figure`.

`vln_plot` · `feature_plot` · `dim_plot` · `elbow_plot` · `feature_scatter` ·
`variable_feature_plot` · `viz_dim_loadings` · `dim_heatmap` · `do_heatmap` ·
`ridge_plot` · `dot_plot` · `image_dim_plot` · `image_feature_plot` ·
`spatial_dim_plot` · `spatial_feature_plot` · `plot_perturb_score` ·
`mixscape_heatmap`

## Diagnostics

```python
show_versions(as_dict=False) -> None   # prints; as_dict=True returns the report instead
```

R's `sessionInfo()`, for a crash report: the platform (Rosetta 2, free-threaded),
the stack's versions and installers, numba's threading layer, and the OpenMP and
BLAS runtimes loaded. Its numba checks run in child processes.

## Generics (`truecell.generics.*`, not top-level)

`cells` · `features` · `idents` · `set_ident` · `stash_ident` · `rename_idents` ·
`reorder_ident` · `which_cells` · `fetch_data` · `layer_data` · `set_layer_data` ·
`layers` · `split_layers` · `join_layers` · `get_assay_data` · `set_assay_data` ·
`embeddings` · `loadings` · `set_loadings` · `stdev` · `variable_features` ·
`set_variable_features` · `default_assay` · `set_default_assay` ·
`set_default_layer` · `key` · `set_key` · `assay_names` ·
`cast_assay` · `add_meta_data` · `rename_cells` · `calc_n` ·
`command` · `misc` / `set_misc` · `tool` / `set_tool` · `version` · `as_sparse` ·
`as_graph` · `as_neighbor` · `is_matrix_empty` ·
`simplify` · `distances` · `indices` ·
spatial: `boundaries` · `crop` · `overlay` · `radius` · `theta` · `get_image` ·
`get_molecules` · `get_tissue_coordinates` · `default_boundary` ·
`is_global` · `as_centroids`

Each one is the object's own method, property or log reached by its R name, so
`g.set_ident(obj, cells, "x")` and `obj.set_ident(cells, "x")` are the same call.
What R has and the port does not is not stubbed here. The constructors
(`CreateSeuratObject`, `CreateFOV`, …) are the top-level `create_*` functions, which
take their input by keyword; `HVFInfo()` is the per-feature columns of
`assay.meta_data`; `Keys()`, `DefaultFOV()`, `DefaultDimReduc()`, `as.Seurat()` and
the S4 conversions have no counterpart.

See [`object-model.md`](object-model.md) for what each dispatches on.
