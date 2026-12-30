---
name: truecell-multimodal
description: Use for truecell analyses with more than one measurement per cell — CITE-seq RNA + surface protein (ADT) with CLR normalization and WNN joint clustering, cell-hashing demultiplexing with hto_demux or multiseq_demux, and pooled CRISPR screens with calc_perturb_sig, run_mixscape and mixscape_lda. Includes the CLR margin rule, which is the thing most often got wrong.
---

# Multimodal, hashing and screens

Load the `truecell` skill first. Three workflows that share one idea: a second
assay on the same cells.

---

# 1 · CITE-seq — RNA + protein

## Attach the protein assay

```python
import truecell
from truecell.assay5 import create_assay5_object

obj.assays["ADT"] = create_assay5_object(
    counts=adt_counts,                       # proteins × cells, same barcodes
    feature_names=proteins,
    cell_names=obj.cell_names(),
    key="adt_",
)
truecell.normalize_data(obj, assay="ADT", normalization_method="CLR", margin=2)
```

The ADT matrix must be aligned to the RNA object's cells first — intersect the
barcodes and reindex before constructing the assay.

## The CLR `margin` rule

`margin` means exactly what it means in Seurat, axis included. Seurat's
`CustomNormalize` runs `apply(data, MARGIN = margin, clr_function)`, and counts
are stored **features × cells**, so:

- **`margin=1`** — normalise each **protein/hashtag across cells**. Seurat's
  default. Correct for **HTO**.
- **`margin=2`** — normalise each **cell across its proteins**. Correct for
  **ADT** panels, which are small (a dozen or so markers).

This was inverted in truecell once and is now pinned by a test against R ground
truth. `hto_demux` and `multiseq_demux` default to `margin=1` **deliberately** —
that is Seurat's default for hashtags. Do not "correct" them to 2.

## WNN joint clustering

The protein modality gets its own reduction first, then the two are fused.

```python
adt_features = obj.feature_names(assay="ADT")
truecell.scale_data(obj, assay="ADT", features=adt_features)
truecell.run_pca(obj, assay="ADT", reduction_name="apca", reduction_key="apca_",
               n_pcs=12, features=adt_features)

truecell.find_multi_modal_neighbors(
    obj, reduction_list=["pca", "apca"],
    dims_list=[range(15), range(12)], k_nn=20,
)
truecell.find_clusters(obj, graph_name="wsnn", resolution=0.6, random_seed=0)
truecell.run_umap(obj, graph="wsnn", reduction_name="wnn_umap", seed=42)
```

- `n_pcs` must stay **below the protein count** — a 13-protein panel supports at
  most 12 components.
- `find_multi_modal_neighbors` writes graphs `wknn` and `wsnn`, plus per-cell
  weights `meta_data["RNA.weight"]` and `["ADT.weight"]`. Two reductions of one assay
  are named by reduction instead: `["pca.weight"]` and `["ica.weight"]`.
- Cluster and embed on `wsnn` / `graph="wsnn"`, not on `"pca"`. That is the whole
  point of WNN, and skipping it is the usual mistake.
- `find_neighbors(obj, reduction="apca", ...)` writes `ADT_nn` / `ADT_snn`, named
  after the assay `apca` came from, as Seurat does; cluster on it with
  `find_clusters(obj, graph_name="ADT_snn")`, since the default reads the active
  assay's `RNA_snn`.
- After a merge where only some cells have the protein assay, `apca` covers only
  those cells, as in Seurat. `find_neighbors` and `run_umap` run on those cells
  alone, as Seurat's do; WNN and `dim_plot` stop on it, so run them on
  `obj.subset(cells=obj.reductions["apca"].cells())`.
- On that merged object, `aggregate_expression`, `average_expression`,
  `vln_plot`, `ridge_plot`, `dot_plot`, `feature_plot`, `feature_scatter`,
  `add_module_score` and `fetch_data` read the protein assay's own cells by name.
  A group with none of them is left out; a cell without the assay gets NaN
  (`feature_scatter` by identity leaves it out). `cell_cycle_scoring` on it
  stops, as Seurat's does, and so does `fetch_data` when none of the cells asked
  for has the active assay.

The weights are interpretable — group them to see which lineages the protein
panel is actually deciding:

```python
obj.meta_data.groupby("cell_type")["ADT.weight"].mean().sort_values(ascending=False)
```

Plot protein on the RNA embedding with `assay="ADT"`:

```python
fig = truecell.feature_plot(obj, ["CD3", "CD4", "CD8", "CD19"], assay="ADT",
                          reduction="umap", min_cutoff="q05", max_cutoff="q95", ncol=4)
```

Verified against Seurat (5.5.1 and 6.0.1): CLR to 4.9e-15, WNN modality weights at
Pearson 0.9902, cell-type labels 99.58 % concordant.

---

# 2 · Cell hashing — demultiplexing pooled samples

Two independent methods. Run both when the call matters; where they disagree is
where the sample is ambiguous.

```python
obj.assays["HTO"] = create_assay5_object(
    counts=hto_counts, feature_names=hashtags, cell_names=obj.cell_names(), key="hto_",
)

truecell.hto_demux(obj, assay="HTO", positive_quantile=0.99, kfunc="clara")
truecell.multiseq_demux(obj, assay="HTO", quantile=0.7)
```

**`hto_demux`** (Seurat's `HTODemux`): CLR normalize → cluster into
`k = n_hashtags + 1` groups → fit a negative binomial to each tag's background
cluster → threshold at `positive_quantile`. Cells positive for zero / one / many
tags become `Negative` / `Singlet` / `Doublet`.

Writes: `HTO_maxID`, `HTO_secondID`, `HTO_margin`, `HTO_classification`,
`HTO_classification.global`, and `hash.ID` (also set as the active identity).
Cutoffs are stashed in `obj.misc["hto_demux"]`. It stops, as `HTODemux` does,
when a cluster averages 0 for some tag ("Cells with zero counts exist as a
cluster"): drop the barcodes with no hashtag counts, and any hashtag no cell
carries, first. When a tag has no reads across a whole cluster of real cells,
use `multiseq_demux`. `init` (the cluster count) is used as given, never capped:
like `HTODemux` it stops when the cells cannot supply that many clusters, or when
a tag's background cluster is a single cell, too few to fit.

**`multiseq_demux`** (Seurat's `MULTIseqDemux`): a Gaussian-KDE threshold placed
`quantile` of the way between each barcode's background mode (the tallest low
peak) and positive mode (the rightmost peak). Writes `MULTI_ID` (tag, `Doublet` or
`Negative`), which it sets as the identity, and `MULTI_classification`, where a
doublet is named by its two highest tags (`TagA_TagB`); thresholds in
`obj.misc["multiseq_demux"]`. Seurat's own `MULTI_classification` can give a doublet
another cell's tags, above all with `autoThresh = TRUE`. `MULTI_ID` follows Seurat's
rules (every one of the hashing tutorial's 39,842 cells agrees). With one cell far
above all the others it can differ, and Seurat's own calls then change with the
order of the cells.

```python
truecell.multiseq_demux(obj, autothresh=True, maxiter=5)   # sweep for the best singlet rate
```

**Filter the barcodes before `multiseq_demux`.** It learns its thresholds from all
barcodes, and empty or broken droplets shift them:
`obj = obj.subset(cells=list(obj.meta_data.index[obj.meta_data["nFeature_RNA"] >= 200]))`.
On GSE108313 it then finds more of the droplets that carry two samples. For `hto_demux`
it changed little.

**`autothresh=True` finds more doublets** than the default `quantile=0.7`, but it picks the
threshold with the most singlets, so more cells that carry no tag get a sample. Use it on
filtered barcodes when every cell was tagged; keep 0.7 when some were not.

**Do not ignore "no threshold for ... hashtags".** A hashtag with a high background can lack
a separate positive peak, and then every cell it labels is called `Negative`. Use
`hto_demux` for that data. `autothresh=True` does not help: those cells are dropped as
negative in its first round.

Parameters worth knowing:

- `kfunc="clara"` (default) is Seurat's k-medoids; `"kmeans"` is the alternative.
  They rarely disagree on which cluster is a tag's background.
  **R's `clara` is architecture-dependent** — different answers on arm64 and
  x86_64. truecell targets IEEE/x86_64 semantics on purpose.
- `normalize=False` uses the assay's existing `data` layer instead of
  CLR-normalizing internally — for when you have already normalized. It stops when
  there is no `data`. `hto_demux` needs `counts` either way, for the background fit.
- `positive_quantile` up → stricter → more `Negative`, fewer doublets called.

Then filter:

```python
singlets = obj.subset(cells=list(obj.meta_data.index[
    obj.meta_data["HTO_classification.global"] == "Singlet"]))
```

On GSE108313's 39,842 barcodes `hto_demux` is 99.81 % call-concordant with R
Seurat's `HTODemux` (77 differ) and `multiseq_demux` gives `MULTIseqDemux`'s call
for every one, on Seurat 5.5.1 and 6.0.1. That is agreement with Seurat's calls,
not accuracy: the cross-species check is only a weak sanity check, since HTODemux
calls 45 of the 997 species-mixed droplets Doublet.

---

# 3 · Pooled CRISPR screens — Mixscape

Three stages: isolate the perturbation signature, split real knockouts from
escapers, then map the guides.

```python
# 1. Subtract each cell's nearest non-targeting controls
truecell.calc_perturb_sig(obj, assay="RNA", labels="gene", nt_class="NT",
                        split_by="replicate", num_neighbors=20,
                        reduction="pca", ndims=15, new_assay="PRTB")

# 2. Knockout vs non-perturbed, per guide
truecell.run_mixscape(obj, assay="PRTB", labels="gene", nt_class="NT",
                    de_assay="RNA", min_de_genes=5, iter_num=10, prtb_type="KO")

# 3. The supervised map on which each guide population separates
truecell.mixscape_lda(obj, labels="gene", nt_class="NT", assay="PRTB", npcs=10)
```

`labels` is the metadata column holding each cell's target gene / guide;
`nt_class` is the value marking the non-targeting controls. Every cell must be in
the source assay and the reduction, as in Seurat; after a merge where only one
object had the assay, subset to its cells first:
`obj = obj.subset(cells=obj.assays["RNA"].cells())`.

- Every `split_by` group needs its own NT cells, or `calc_perturb_sig` stops, as Seurat does.
  With fewer than `num_neighbors` it warns, where Seurat stops: read that replicate's KO
  calls with caution, since a handful of controls makes unaffected cells look perturbed.
- `run_mixscape(split_by="cell_type")` classifies each group against its own NT cells, with its
  own DE genes: use it when a perturbation works in some cell types only. Give both calls the
  same `split_by`. A group without NT cells is called NP throughout, with a warning.
- `run_mixscape(fine_mode=True, fine_mode_labels="guide_ID")` looks for DE genes guide by
  guide and pools them, for genes some of whose guides do not work.
- `ndims` cannot be more than the reduction has.
- `run_mixscape` and `mixscape_lda` stop when a cell has no value in `labels`. Drop those
  cells: `obj.subset(cells=list(obj.meta_data.index[obj.meta_data["gene"].notna()]))`.

`run_mixscape` writes `mixscape_class` (`"<gene> KO"` / `"<gene> NP"` / `"NP"` / your
`nt_class` label, also the active identity), `mixscape_class.global` (`"KO"` / `"NP"` /
that label), and `mixscape_class_p_ko`; per-gene
bookkeeping goes to `obj.misc["mixscape"]`. It also **adds rows to `PRTB`**: a DE
gene outside the signature's features gets its signature computed on the NT
neighbours `calc_perturb_sig` stored in `obj.misc["calc_perturb_sig"]`, as
Seurat's `GetMissingPerturb` does (THP-1: 2,000 → 4,191 genes in truecell on 21
Dec; R's count was not printed that day). `mixscape_lda`
computes such rows without storing them. Keep that `misc` record: without it a
missing DE gene raises and `calc_perturb_sig` must be re-run.

The KO/NP mixture is `normalmixEM` as `RunMixscape` fits it, R's random
starting weights included, so the calls match Seurat cell for cell. Two R
labels to expect: when a round leaves a guide with fewer than `min_cells` KO
cells, the cells that were KO going into it are labelled plain `"NP"` (not
`"<gene> NP"`), and the posterior column is NaN,
not R's 0, for cells no mixture was fit to (NT cells, guides with too few DE
genes).

`mixscape_lda` writes an `lda` reduction plus `lda_assignments` and
`LDAP_<class>` columns.

### Diagnostics — run these, they are the point

```python
fig = truecell.plot_perturb_score(obj, target_gene_ident="IFNGR2", assay="PRTB")
fig = truecell.mixscape_heatmap(obj, ident_1="IFNGR2 KO", ident_2="NT", max_genes=100)
```

`plot_perturb_score` overlays the NT control density against one guide's own
along the perturbation score — **the axis mixscape actually splits on**. A guide
with a real effect is bimodal there. If it is unimodal, mixscape's KO/NP split
for that guide is not measuring anything, whatever the class column says.

A gene with fewer than `min_de_genes` DE genes against NT is untestable, and all
its cells are called NP. That is a stated outcome, not a failure — check how many
guides fall into it before reading the KO rates.

On the THP-1 ECCITE-seq screen, all 20,729 cells get the same Mixscape call as in
R Seurat.

---

## Reference

- [CITE-seq multimodal](https://genomicai.github.io/truecell/tutorials/multimodal_citeseq/)
- [Cell hashing](https://genomicai.github.io/truecell/tutorials/hashing_vignette/)
- [Mixscape](https://genomicai.github.io/truecell/tutorials/mixscape_vignette/)
