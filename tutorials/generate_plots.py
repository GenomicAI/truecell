"""Generate all comparison plots for the PBMC 3k tutorial using truecell.plotting.

Saves PNG figures to tutorials/figures/ for use in the tutorial README.

Usage
-----
    python tutorials/generate_plots.py [--data-dir PATH]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from truecell.datasets import pbmc3k
from truecell.truecell import create_truecell_object
from truecell.preprocessing import (
    normalize_data, find_variable_features, scale_data, percentage_feature_set,
)
from truecell.reduction import run_pca
from truecell.neighbors import find_neighbors
from truecell.clustering import find_clusters
from truecell.umap import run_umap
from truecell.markers import find_all_markers
from truecell.plotting import (
    vln_plot, feature_plot, dim_plot, dot_plot, elbow_plot,
    variable_feature_plot, viz_dim_loadings, do_heatmap, ridge_plot,
)

FIGURES = Path(__file__).parent / "figures"
FIGURES.mkdir(exist_ok=True)

# Cluster number -> cell type, for the clusters *this* pipeline produces at
# resolution 0.5: Seurat's nine. This must stay in step with the `cell_type_map`
# in Step 17 of `pbmc3k_tutorial.md`, which the figures below illustrate — the
# two are the same map written twice.
#
# `rename_idents` is positional, so a wrong *length* here is worse than a wrong
# name. While igraph's single Louvain pass merged DC into CD14+ Mono and the
# pipeline resolved eight clusters, carrying Seurat's ninth entry shifted every
# label from position 7 on: the platelet cluster (14 cells, PPBP 5.85) was
# captioned "DC" in the annotated UMAP and no cluster carried "Platelet" at all.
# Before that, 1<->2 and 3<->4 were transposed and the monocyte compartment wore
# T-cell names. Both shipped. Clusters 1 and 2 are a 480/473-cell pair, so the
# size order between them is fragile: it flipped twice, most recently when
# `scale_data` stopped clipping the negative tail and CD14+ Mono became 1, as in
# Seurat (478/471). The map follows this pipeline, not Seurat's numbering, and
# now matches both. `test_cell_type_map_matches_the_markers` now pins
# the labels *and* the cluster ids against the data, and CI's tutorials job runs
# it. Run it before changing anything here:
#
#   TRUECELL_TUTORIAL_SMOKE=1 pytest tests/test_tutorial_smoke.py -k cell_type
CELL_TYPE_MAP = {
    "0": "Naive CD4 T",
    "1": "CD14+ Mono",
    "2": "Memory CD4 T",
    "3": "B",
    "4": "CD8 T",
    "5": "FCGR3A+ Mono",
    "6": "NK",
    "7": "DC",
    "8": "Platelet",
}

# The marker each label must lead on, for the guard test. Chosen for being
# *discriminative*, not merely canonical: IL7R is the textbook CD4 marker but is
# expressed by both T subsets, and S100A4 peaks in monocytes, so neither
# separates naive from memory. CCR7 and IL7R do.
CELL_TYPE_MARKER = {
    "Naive CD4 T": "CCR7",
    "CD14+ Mono": "CD14",
    "Memory CD4 T": "IL7R",
    "B": "MS4A1",
    "CD8 T": "CD8A",
    "FCGR3A+ Mono": "FCGR3A",
    "NK": "GNLY",
    "DC": "FCER1A",
    "Platelet": "PPBP",
}


def _save(fig, name):
    path = FIGURES / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  Saved {path.name}")


def run_pipeline_unlabelled(data_dir=None):
    """The pipeline up to clustering, idents still numeric.

    Split out so the guard test can ask which clusters the pipeline actually
    resolved. Once ``rename_idents`` has run that question cannot be asked —
    the numbering is gone, and a map of the wrong length looks exactly like a
    map of the right one.
    """
    print("Running pipeline...")
    counts, genes, cells = pbmc3k(data_dir=data_dir)
    pbmc = create_truecell_object(
        counts=counts, assay="RNA", min_cells=3, min_features=200,
        project="pbmc3k", feature_names=genes, cell_names=cells,
    )
    percentage_feature_set(pbmc, pattern=r"^MT-", col_name="percent.mt")
    md = pbmc.meta_data
    keep = (md["nFeature_RNA"] > 200) & (md["nFeature_RNA"] < 2500) & (md["percent.mt"] < 5)
    pbmc = pbmc.subset(cells=list(md.index[keep]))

    normalize_data(pbmc, normalization_method="LogNormalize", scale_factor=10000)
    find_variable_features(pbmc, selection_method="vst", nfeatures=2000)
    hvg = pbmc.assays["RNA"].variable_features
    scale_data(pbmc, features=pbmc.assays["RNA"]._all_feature_names)
    run_pca(pbmc, n_pcs=50, features=hvg, reduction_name="pca")
    find_neighbors(pbmc, dims=range(10), k_param=20)
    find_clusters(pbmc, resolution=0.5, algorithm=1, random_seed=0)
    run_umap(pbmc, dims=range(10), reduction_name="umap", seed=42)
    return pbmc, hvg


def run_pipeline(data_dir=None):
    pbmc, hvg = run_pipeline_unlabelled(data_dir)
    all_markers = find_all_markers(pbmc, only_pos=True, min_pct=0.25, logfc_threshold=0.25)
    pbmc.rename_idents(CELL_TYPE_MAP)
    print("Pipeline complete.")
    return pbmc, hvg, all_markers


def variable_features(pbmc):
    """The variable-feature plot (figure 3), its ten names repelled as the vignette's
    ``LabelPoints(repel = TRUE)`` does. Its own function for the smoke suite."""
    return variable_feature_plot(pbmc, label=True, n_label=10, figsize=(9, 5), repel=True)


def labelled_umap(pbmc):
    """The annotated UMAP (figure 11), with the labels repelled.

    Its own function so that the smoke suite checks the layout of the figure
    this script saves, not a copy of the call. Reviewer 3 found the labels
    colliding where the manuscript printed it; `repel` keeps them apart at any
    size, and `test_pbmc3k_labelled_umap_is_laid_out_cleanly` holds it to that.
    """
    return dim_plot(pbmc, reduction="umap", label=True, repel=True,
                    title="UMAP — Cell Type Annotations", figsize=(9, 7))


def main(data_dir=None):
    pbmc, hvg, all_markers = run_pipeline(data_dir)
    print("\nGenerating plots...")

    # 1. QC violin (before filtering — re-create pre-filter object just for QC)
    counts, genes, cells = pbmc3k(data_dir=data_dir)
    pbmc_raw = create_truecell_object(
        counts=counts, assay="RNA", min_cells=3, min_features=200,
        project="pbmc3k_qc", feature_names=genes, cell_names=cells,
    )
    percentage_feature_set(pbmc_raw, pattern=r"^MT-", col_name="percent.mt")
    # pt_size=1.0 matches R's default of showing individual data points on violins
    _save(vln_plot(pbmc_raw, ["nFeature_RNA", "nCount_RNA", "percent.mt"], ncol=3,
                   figsize=(12, 4), pt_size=1.0), "01_qc_violin.png")

    # 2. QC scatter — combined, side by side (matches the vignette's qc2-2 panel)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    # Draw both scatters directly into subplots
    from truecell.plotting import _get_expression
    for ax_idx, (f1, f2) in enumerate([("nCount_RNA", "percent.mt"),
                                        ("nCount_RNA", "nFeature_RNA")]):
        ax = axes[ax_idx]
        x = _get_expression(pbmc_raw, f1)
        y = _get_expression(pbmc_raw, f2)
        ax.scatter(x, y, s=4, alpha=0.5, color="#F8766D" if ax_idx == 0 else "#00BFC4",
                   linewidths=0)
        ax.set_xlabel(f1)
        ax.set_ylabel(f2)
        ax.set_title(f"{f1} vs {f2}")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    _save(fig, "02_qc_scatter.png")

    # 3. Variable features
    _save(variable_features(pbmc), "03_variable_features.png")

    # 4. PCA loadings — viz_dim_loadings matches R's VizDimLoadings (bar charts)
    _save(viz_dim_loadings(pbmc, reduction="pca", dims=[1, 2], n_features=15,
                           figsize=(10, 6)), "04_pca_loadings.png")

    # 5. PCA dimplot — no labels to match R's DimPlot(pbmc, reduction="pca")
    _save(dim_plot(pbmc, reduction="pca", label=False,
                   title="PCA — coloured by cluster", figsize=(7, 6)),
          "05_pca_dimplot.png")

    # 6. Elbow plot
    _save(elbow_plot(pbmc, ndims=20, figsize=(7, 4)), "06_elbow_plot.png")

    # 7. UMAP clusters — no labels to match R's DimPlot(pbmc, reduction="umap")
    _save(dim_plot(pbmc, reduction="umap", label=False,
                   title="UMAP — coloured by cluster", figsize=(7, 6)),
          "07_umap_clusters.png")

    # 8. Feature plots (canonical markers)
    canon = ["MS4A1", "CD79A", "NKG7", "GNLY", "FCGR3A", "LYZ", "PPBP", "CD8A", "IL7R"]
    _save(feature_plot(pbmc, canon, reduction="umap", ncol=3, pt_size=1.5,
                       figsize=(12, 10)), "08_feature_plots.png")

    # 8b. DotPlot — the same canonical markers, one row per annotated type.
    # Says in one panel what the nine feature plots say in nine: which types
    # express a marker (colour) and in what fraction of their cells (size).
    _save(dot_plot(pbmc, canon, figsize=(10, 5)), "08b_marker_dotplot.png")

    # 9. Violin plots — MS4A1 + CD79A only, to match R's markerplots-1.png reference
    _save(vln_plot(pbmc, ["MS4A1", "CD79A"], figsize=(12, 4), ncol=2),
          "09_marker_violins.png")
    # Also save NKG7 + PF4 separately (matches R's markerplots-2.png)
    _save(vln_plot(pbmc, ["NKG7", "PF4"], layer="counts", figsize=(12, 4), ncol=2),
          "09b_marker_violins_counts.png")

    # 10. DoHeatmap — top 5 markers per cluster
    # Iterate the groups rather than `.apply(...)`: pandas 3 stops passing the
    # grouping column into the callable, and the heatmap needs the genes in
    # cluster-major order, which a flat sort/head would scramble.
    top_genes = [
        gene
        for _, group in all_markers.groupby("cluster", sort=True)
        for gene in group.nlargest(5, "avg_log2FC")["gene"]
    ]
    top_genes = list(dict.fromkeys(top_genes))
    pbmc.rename_idents({v: k for k, v in CELL_TYPE_MAP.items()})  # restore cluster numbers
    _save(do_heatmap(pbmc, top_genes, figsize=(14, min(10, max(5, len(top_genes) * 0.2)))),
          "10_marker_heatmap.png")
    pbmc.rename_idents(CELL_TYPE_MAP)  # restore cell type names

    # 11. Annotated UMAP (cell types)
    _save(labelled_umap(pbmc), "11_umap_labeled.png")

    # 12. Ridge plot (bonus)
    _save(ridge_plot(pbmc, ["LYZ", "NKG7", "MS4A1", "CD8A"],
                     figsize=(12, 8), ncol=2), "12_ridge_plot.png")

    print(f"\nAll plots saved to {FIGURES}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate PBMC3k comparison plots")
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args()
    main(data_dir=args.data_dir)
