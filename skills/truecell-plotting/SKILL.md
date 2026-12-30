---
name: truecell-plotting
description: Use when producing figures from a truecell object — dim_plot, feature_plot, vln_plot, dot_plot, ridge_plot, elbow_plot, do_heatmap, dim_heatmap, feature_scatter, variable_feature_plot, viz_dim_loadings, the spatial image_* / spatial_* plots, and the Mixscape diagnostics. Covers what each maps to in Seurat, the shared arguments, and saving figures headlessly.
---

# Plotting in truecell

Load the `truecell` skill first.

**Every plotting function returns a `matplotlib.figure.Figure`** and draws
nothing on its own. You save or display it.

```python
import truecell

fig = truecell.dim_plot(obj, reduction="umap", label=True)
fig.savefig("umap.png", dpi=150, bbox_inches="tight")
```

Requires `pip install "truecell[analysis]"` (matplotlib + seaborn). matplotlib is
an optional dependency, imported lazily — which is why the return annotation is
`Figure` under `if TYPE_CHECKING` and not a hard import.

In a script or CI, pick a non-interactive backend **before** importing pyplot:

```python
import matplotlib
matplotlib.use("Agg")
```

## The map from Seurat

| Seurat | truecell | Shows |
|---|---|---|
| `DimPlot` | `dim_plot` | Cells on an embedding, coloured by identity |
| `FeaturePlot` | `feature_plot` | Expression of one or more features on an embedding |
| `VlnPlot` | `vln_plot` | Violin per group |
| `DotPlot` | `dot_plot` | Average expression (Seurat's `log1p(mean(expm1(x)))`, z-scored across groups) + fraction detecting, per group × feature |
| `RidgePlot` | `ridge_plot` | Ridgeline per group |
| `ElbowPlot` | `elbow_plot` | Standard deviation per PC |
| `FeatureScatter` | `feature_scatter` | Two features against each other |
| `VariableFeaturePlot` | `variable_feature_plot` | Mean–variance, HVGs highlighted |
| `VizDimLoadings` | `viz_dim_loadings` | Top loading genes per component |
| `DimHeatmap` | `dim_heatmap` | Cells × top loading genes, per component |
| `DoHeatmap` | `do_heatmap` | Expression heatmap, cells ordered by group |
| `ImageDimPlot` | `image_dim_plot` | Spatial cells coloured by identity |
| `ImageFeaturePlot` | `image_feature_plot` | Spatial cells coloured by expression |
| `SpatialDimPlot` | `spatial_dim_plot` | Visium spots over the H&E, by identity |
| `SpatialFeaturePlot` | `spatial_feature_plot` | Visium spots over the H&E, by expression |
| `PlotPerturbScore` | `plot_perturb_score` | Mixscape perturbation-score densities |
| `MixscapeHeatmap` | `mixscape_heatmap` | Mixscape DE genes, each class one block ordered by KO probability |

## Shared arguments

- `group_by=` — a metadata column. `None` uses the active identity.
- `assay=` / `layer=` — which assay and layer to read features from. This is how
  you plot protein instead of RNA: `feature_plot(obj, ["CD3"], assay="ADT")`.
  There is no `DefaultAssay(obj) <- "ADT"` step. An assay's key in front works too,
  `"adt_CD3"` or `"rna_MKI67"`. A name that is both a metadata column and a gene draws
  the column, with a warning, as in Seurat; the key gets you the gene.
- `reduction=` — `"umap"`, `"pca"`, `"harmony"`, `"wnn_umap"`, …
- `ncol=` — panels per row when several features are given.
- `figsize=` — matplotlib inches.
- `palette=` / `cols=` — colours. `palette` is a list, first colour to the first group; too
  few raises `ValueError` (`do_heatmap` fills it up, as `DoHeatmap` does).
- `pt_size=`, `alpha=` — point size and opacity.
- Cells with no label (`NaN`) are drawn grey, as the last group, `"nan"`. In a `split_by`
  column they are left out with a warning.

## The common calls

```python
# Embeddings
fig = truecell.dim_plot(obj, reduction="umap", label=True, label_size=9, pt_size=4.0)
fig = truecell.dim_plot(obj, reduction="umap", label=True, repel=True)  # labels kept apart
fig = truecell.dim_plot(obj, reduction="umap", group_by="batch", label=False)

# Expression
fig = truecell.feature_plot(obj, ["LYZ", "MS4A1", "NKG7"], reduction="umap", ncol=3,
                          min_cutoff="q05", max_cutoff="q95", colormap="YlOrRd")
fig = truecell.vln_plot(obj, ["nFeature_RNA", "nCount_RNA", "percent.mt"], ncol=3)
fig = truecell.ridge_plot(obj, ["CD3D", "LYZ"])
fig = truecell.dot_plot(obj, canonical_markers, group_by="cell_type",
                      col_min=-2.5, col_max=2.5, dot_scale=6.0, scale=True)

# Options as in Seurat, `_` for `.`
some = obj.cell_names()[:50]
fig = truecell.dim_plot(obj, reduction="pca", dims=(1, 3), cells=some, shape_by="batch", shuffle=True)
fig = truecell.dim_plot(obj, cells_highlight={"mine": some}, sizes_highlight=10)
fig = truecell.feature_plot(obj, ["CD3D", "MS4A1"], blend=True)     # two genes in one panel
genes = ["LYZ", "MS4A1", "CD3D"]
fig = truecell.vln_plot(obj, genes, stack=True, flip=True, sort=True)
fig = truecell.vln_plot(obj, "CD3D", idents=["0", "1"], split_by="condition", split_plot=True)
fig = truecell.dot_plot(obj, genes, split_by="condition", cols=["blue", "red"], cluster_idents=True)

# QC and dimensionality
fig = truecell.feature_scatter(obj, "nCount_RNA", "percent.mt")     # the title is the correlation
fig = truecell.variable_feature_plot(obj, n_label=10, repel=True)
fig = truecell.elbow_plot(obj, ndims=50)
fig = truecell.viz_dim_loadings(obj, dims=[1, 2])   # 30 genes by |loading|; balanced=True: 15 per end
fig = truecell.dim_heatmap(obj, dims=list(range(1, 10)), cells=500, balanced=True)   # PCs 1-9
# dim_heatmap: nfeatures=30 genes per PC, most negative loading at the top, as DimHeatmap

# Markers
top = markers.groupby("cluster").head(10)
fig = truecell.do_heatmap(obj, list(top["gene"]), layer="scale.data")
```

`sort=True` puts the highest mean first, and `"increasing"` the lowest. A dot of `dot_plot` runs from 0 to
100 % of cells; `scale_min=None, scale_max=None` stretches it over the plot's own range, Seurat's default.
A `cols` with `blend=True` takes three colours; otherwise `feature_plot` takes a `colormap`.

`do_heatmap` and `dim_heatmap` need `scale.data` and stop with a `ValueError`
when it is missing (run `scale_data` with those features first), as Seurat's
`DoHeatmap` does. Any plot given a `layer=` the assay lacks stops the same way;
with no `layer=`, plots read `data` and stop without it, except `vln_plot`,
`dot_plot` and `image_feature_plot`, which warn and read `scale.data` or `counts`,
as Seurat's do.

`min_cutoff` / `max_cutoff` on `feature_plot` accept a number **or** a quantile
string, `"q"` and one or two digits (`"q05"`, `"q95"`, `"q99"`) — the usual fix when one
outlier cell flattens the whole colour scale. As in Seurat, a quantile is taken over
the cells that express the feature, the values above zero, so it suits a gene detected
in a few percent of cells too. If two cutoffs leave no range, for instance when every
expressing cell has the same value, `feature_plot` warns and draws the feature over
its own range. Left out, the cutoffs are the feature's minimum and maximum, as in
Seurat, so a module score, a residual or a PC is coloured over its whole range, not
from 0, and the cells drawn grey are those at its minimum. Cells whose value is NaN
are drawn dark grey and left out of the scale; a feature with one value in every cell
gets Seurat's "All cells have the same value" warning and is drawn in the middle colour
of the scale, a gene no cell expresses (all 0) too.

`do_heatmap` reads `scale.data` by default, so the genes you pass must have been
scaled. `scale_data` defaults to the variable features, and a marker list may
reach outside them: those genes are left out with a warning naming them, as in
Seurat, and if none is left it raises `ValueError`. It draws the assay's cells, as
`DoHeatmap` does: after a merge, a protein assay only one object had covers only
that object's cells, and `cells` must be among them. Scale the genes too:

```python
truecell.scale_data(obj, features=list(set(truecell.generics.variable_features(obj)) | set(genes)))
```

## Spatial and Mixscape

See `truecell-spatial` and `truecell-multimodal` for these in context.

```python
fig = truecell.image_dim_plot(obj, group_by="cell_type", size=1.0, flip_y=True)
fig = truecell.image_feature_plot(obj, feature="Slc17a7", cmap="viridis")
fig = truecell.spatial_dim_plot(obj, group_by="seurat_clusters", pt_size_factor=1.6,
                              image_alpha=1.0, crop=True)
fig = truecell.spatial_feature_plot(obj, feature="Hpca", min_cutoff="q05", max_cutoff="q95")

fig = truecell.plot_perturb_score(obj, target_gene_ident="IFNGR2", assay="PRTB")
fig = truecell.mixscape_heatmap(obj, ident_1="IFNGR2 KO", ident_2="NT", max_genes=100)
```

`image_feature_plot` and `spatial_feature_plot` take `min_cutoff` / `max_cutoff` as
`feature_plot` does, and their scale starts at the feature's minimum too. With several
images each panel has its own colour bar, as in Seurat: `image_feature_plot` scales each
image to its own cells, and `spatial_feature_plot` runs from each panel's minimum to a
maximum shared by all, so read the bars before comparing colours between panels.

## Customising

### Theme — set it once, not per call

`set_theme` changes the defaults every plot draws with, so you do not repeat
them on each call. It takes `base_size`, `palette`, `font`, `dpi` and `style` —
those five keys and no others. `get_theme` returns them as a dict,
`reset_theme` restores the shipped defaults, and `theme_context` scopes a
change to a block.

```python
truecell.set_theme(base_size=14, dpi=150)
truecell.get_theme()["base_size"]           # -> 14
with truecell.theme_context(base_size=9):   # scoped; restored on exit
    fig = truecell.dim_plot(obj, reduction="umap")
truecell.reset_theme()
```

`hue_pal(n)` is Seurat's categorical palette (ggplot2's `scales::hue_pal`) —
the same evenly-spaced hues `dim_plot` assigns to clusters, exposed so a
hand-drawn figure can match one truecell produced.

### Reaching into the figure

The returned `Figure` is an ordinary matplotlib figure — reach into it.

```python
fig = truecell.dim_plot(obj, reduction="umap")
ax = fig.axes[0]
ax.set_title("PBMC 3k — Louvain, res 0.5")
ax.set_xlabel("UMAP 1")
fig.savefig("umap.pdf", bbox_inches="tight")     # vector output for figures
```

Close figures in a loop or the process will hold every one of them:

```python
import matplotlib.pyplot as plt
for gene in genes:
    fig = truecell.feature_plot(obj, gene)
    fig.savefig(f"{gene}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
```

## Traps

| Symptom | Cause |
|---|---|
| Nothing displays | The function returns a figure; it does not call `plt.show()`. |
| `ModuleNotFoundError: matplotlib` | Install `truecell[analysis]`. |
| Hangs or errors in CI / headless | Set `matplotlib.use("Agg")` before importing pyplot. |
| `do_heatmap` warns that features were omitted, or raises | Genes not in `scale.data` — see above. |
| Colour scale washed out | One outlier cell; use `min_cutoff="q05"`, `max_cutoff="q95"`. They are taken over the cells expressing the gene, as in Seurat, so a sparse gene is fine. |
| Plotting protein shows RNA | Pass `assay="ADT"`; there is no default-assay switch. |
| `dim_plot` / `feature_plot` stop: the reduction "holds 80 of the object's 105 cells" | The reduction was run on an assay only some cells have, after a merge. Plot `obj.subset(cells=obj.reductions["apca"].cells())`. |
| A group is missing from `vln_plot` / `ridge_plot` / `dot_plot` of protein after a merge | No cell of that group has the protein assay; these plots draw the assay's cells, as Seurat's do. `feature_plot` draws the cells without it grey. |
| Spatial plot mirrored | Toggle `flip_y`. |
| `spatial_dim_plot` stops: the image "holds the 'lowres' photo, not 'hires'" | An image holds the one photo it was loaded with. Leave `resolution=` out, or `load_visium(path, image_resolution="hires")`. |
| Visium spots with no tissue under them | The image has no photo, or its `scalefactors_json.json` is missing, so the spots cannot be placed on it. |
| `dim_heatmap` stops: "none of the genes of dimension 1" is in `scale.data` | The reduction belongs to another assay than the active one, or the genes were not scaled. |
| Memory grows across a loop | Figures never closed. |
| Legend squeezed off, or a layout-engine warning | `fig.tight_layout()` on `viz_dim_loadings`, `image_dim_plot` or `spatial_dim_plot`. They come laid out by constrained layout, which keeps room for the legend at any size; `tight_layout` replaces it. Save with `bbox_inches="tight"` instead. |
