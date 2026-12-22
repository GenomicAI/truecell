"""PBMC 3k Tutorial — Truecell Python implementation.

Mirrors the official Seurat PBMC 3k guided clustering tutorial step-by-step:
  https://satijalab.org/seurat/articles/pbmc3k_tutorial

Each step prints summary statistics comparable to the R tutorial so you can
validate the Python results directly.

Usage
-----
    python tutorials/pbmc3k_tutorial.py [--data-dir PATH]

If --data-dir is not supplied the PBMC 3k dataset is downloaded automatically
to ~/.truecell_data/pbmc3k (~24 MB, 10X Genomics).

References
----------
Hao et al. (2024) Nature Biotechnology — https://doi.org/10.1038/s41587-023-01767-y
Stuart et al. (2019) Cell — https://doi.org/10.1016/j.cell.2019.05.031
"""
from __future__ import annotations

import argparse
import functools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Ensure the package root is on the path when running the script directly
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from truecell.datasets import pbmc3k
from truecell.truecell import create_truecell_object
from truecell.preprocessing import (
    normalize_data,
    find_variable_features,
    scale_data,
    percentage_feature_set,
)
from truecell.reduction import run_pca
from truecell.neighbors import find_neighbors
from truecell.clustering import _res_label, find_clusters
from truecell.umap import run_umap
from truecell.markers import find_markers, find_all_markers
from tutorials.bands import Band, compared, enforce_bands, in_both, require_files, rounding
from tutorials.r_versions import check_r_versions


# ---------------------------------------------------------------------------
# Known expected results from the R tutorial (used for validation)
# ---------------------------------------------------------------------------
EXPECTED = {
    # After CreateSeuratObject(min.cells=3, min.features=200)
    "n_features_raw": 13714,
    "n_cells_raw": 2700,
    # After QC filter (nFeature_RNA 200-2500, percent.mt < 5)
    "n_cells_filtered": 2638,
    # Top 10 HVGs from the R tutorial
    "top10_hvg": {
        "PPBP", "LYZ", "S100A9", "IGLL5", "GNLY",
        "FTL", "PF4", "FTH1", "GNG11", "S100A8",
    },
    # Canonical marker genes expected per cell type
    "canonical_markers": {
        "CD14+ Mono":    ["LYZ", "CD14", "S100A9"],
        "NK":            ["NKG7", "GNLY"],
        "B":             ["MS4A1", "CD79A"],
        "CD8 T":         ["CD8A"],
        "DC":            ["FCER1A"],
        "Platelet":      ["PPBP"],
    },
    # Number of clusters expected (resolution=0.5 → ~9)
    "n_clusters_expected": 9,
}

#: The resolutions this tutorial scans, in the order they are handed to
#: `find_clusters`. Choosing a resolution means running a few and comparing
#: them, so a fidelity claim pinned to one point says less than it appears to.
#:
#: **0.5 must stay last.** Seurat leaves the object on the last resolution in
#: the sequence, and every step after the clustering call — UMAP, markers,
#: annotation, the handoff CSV — is written against 0.5. Reordering this list
#: silently re-points all of them.
RESOLUTION_SWEEP = [0.4, 0.8, 1.2, 0.5]

#: Clustering agreement, per resolution, as declared ranges rather than prose.
#:
#: These exist because the number they guard **drifted unnoticed**. This file
#: documented ARI 0.938 at resolution 0.5; the measured value is 0.899, and the
#: graph fixes in #67-#71 are the likely cause — they moved cells between
#: clusters, which is exactly what the DE tutorial's `deseq2 top50` band caught
#: at the time (25 -> 22). The guided tutorial had no band, so its headline
#: number went stale in six documents instead.
#:
#: Re-measured when `find_clusters` became Seurat's own modularity optimiser,
#: which raised agreement at every resolution: 0.896 -> 0.919 at 0.4,
#: 0.899 -> 0.928 at 0.5, 0.826 -> 0.943 at 0.8 and 0.800 -> 0.925 at 1.2. What
#: remains is the graph, not the optimiser: 328 of the ~194,000 SNN edges differ,
#: downstream of the two variable features that differ.
#:
#: Re-measured again when vst's loess became R's (one variable feature now
#: differs, an exact tie): 0.963 at 0.4, 0.979 at 0.5, 0.898 at 0.8 and 0.962 at
#: 1.2, cluster counts equal at every resolution. The bands are **floors only**:
#: the old ±0.05 windows put three of the four new values within 0.01 of a
#: ceiling, and a ceiling below 1 fails the port for agreeing *more* with
#: Seurat. Each floor sits about 0.05 under the measured value, so a regression
#: still fails.
#:
#: 0.8 is the one value that fell (0.943 -> 0.898) and it is the graph, not the
#: optimiser: Seurat's FindClusters run on truecell's own SNN graph returns
#: truecell's labels exactly, cell for cell, at all four resolutions. The whole
#: gap is one boundary inside the CD4 T continuum: R's cluster 6 (211 cells,
#: mostly naive CD4 T) is truecell's cluster 8 (113) plus 71 cells from its
#: memory-CD4 cluster and 26 from its naive-CD4 cluster. The other ten clusters
#: match within a few cells. Its floor is set from that value, not the old one.
#:
#: `scale_data` clipping only the upper tail, as ScaleData does, moved seed 0 to
#: 0.945 / 0.957 / 0.966 / 0.942 (from 0.963 / 0.979 / 0.898 / 0.962), and 1.2
#: to 11 clusters against R's 12. Over 20 clustering seeds the two clips are
#: indistinguishable at 0.4, 0.5 and 0.8 (paired Wilcoxon p = 0.075 / 0.88 /
#: 0.48; medians 0.968 / 0.957 / 0.909), and 0.005 lower at 1.2 (median 0.942
#: vs 0.947, p = 0.040). Seed 0 clears every floor, so none moved. Note that
#: the 0.5 and 1.2 floors sit inside the 20-seed spread (min 0.920 with either
#: clip, and 0.902): a change that only reshuffles the clustering's random
#: stream could fail them.
#:
#: Fixed by measuring that spread and setting every floor under it. A 30-seed
#: sweep of `find_clusters(random_seed=0..29)` on the tutorial's own SNN graph
#: (`CLUSTER_SEED_SPREAD`, seed 0 reproducing the report's values exactly) put
#: the minimum at 0.9175 at 0.5 and 0.9017 at 1.2, so those floors moved from
#: 0.93 to 0.90 and from 0.91 to 0.88, about 0.02 under the lowest seed. 0.4
#: (min 0.9454) and 0.8 (min 0.8973) were already clear and did not move.
#: `test_the_floors_sit_below_the_seed_spread` keeps it that way: a floor
#: raised into the spread fails before a reshuffled random stream can.
CLUSTER_BANDS = {
    "ARI at 0.4": (0.91, 1.0),
    "ARI at 0.5": (0.90, 1.0),
    "ARI at 0.8": (0.85, 1.0),
    "ARI at 1.2": (0.88, 1.0),
}

#: (min, max) ARI against Seurat over clustering seeds 0-29, measured at
#: c0fea0e on the tutorial's own SNN graph. Medians 0.968 / 0.957 / 0.909 /
#: 0.943 at 0.4 / 0.5 / 0.8 / 1.2. Re-measure when the graph changes.
CLUSTER_SEED_SPREAD = {
    "ARI at 0.4": (0.9454, 0.9747),
    "ARI at 0.5": (0.9175, 0.9812),
    "ARI at 0.8": (0.8973, 0.9679),
    "ARI at 1.2": (0.9017, 0.9676),
}


_TIE = ("One variable feature differs, an exact tie that the BLAS decides, and it is in "
        "the PCA and all that follows. ")
_SWEEP = ("Follows the clustering at resolution 0.5, which moves with its seed: over seeds "
          "0-29 of find_clusters on this graph ")

#: The published numbers, as ranges ``--report`` fails outside of. The sweeps give the
#: same values against Seurat 5.5.1 and 6.0.1, whose clusters here are the same. They are
#: Seurat's own spread too: find_clusters runs its optimiser and its random stream, and
#: FindClusters on truecell's graph gives truecell's labels, cell for cell.
BANDS: dict[str, Band] = {
    "cells kept by one tool only": Band(0, 0, "QC is three thresholds on counts."),
    "cells compared": compared(2638, "Every cell left after QC, with a cluster and a cell type"),
    "genes compared": compared(13714, "Every gene in three cells or more"),
    "cells compared at each resolution, fewest": compared(2638, "Every cell left after QC"),
    "per-cell QC metrics, largest difference": rounding(
        "nCount, nFeature and percent.mt", "5.3e-15"),
    "VST statistics, largest relative difference": rounding(
        "mean, variance, loess fit and standardized variance", "2.6e-13"),
    "variable features shared, of 2,000": Band(
        1999, 2000, "Two genes tie exactly for the last place, and which one is taken "
        "depends on the BLAS: 1,999 here."),
    "variable features, rank correlation": Band(
        0.9999, 1, "Only genes tied to about 1e-12 swap ranks: 0.99999 here.", ".6f"),
    "PCA, mean matched |r|": Band(
        0.999, 1, _TIE + "0.99943 on both Seurats, and no seed in it.", ".6f"),
    "PCA, lowest matched |r|": Band(
        0.99, 1, _TIE + "0.99498 on both Seurats, and no seed in it.", ".6f"),
    **{name: Band(low, high, "The lowest over seeds 0-29 of find_clusters is "
                  f"{CLUSTER_SEED_SPREAD[name][0]}; the floor is below it. See CLUSTER_BANDS.")
       for name, (low, high) in CLUSTER_BANDS.items()},
    "clusters, truecell - R": Band(0, 0, _SWEEP + "there are always 9, as in Seurat."),
    "best-match concordance": Band(0.95, 1, _SWEEP + "it is 0.969-0.993, median 0.985."),
    "cells labelled the same": Band(0.95, 1, _SWEEP + "it is 0.969-0.993, median 0.985."),
    "matched clusters labelled the same": Band(
        9, 9, _SWEEP + "every one of the 9 gets Seurat's label."),
    "marker rows, truecell - R": Band(
        -75, 25, _SWEEP + "it is -51 to +2, median -18. The margin is half that width."),
    "clusters with the same cells": Band(
        3, 9, _SWEEP + "B, DC and Platelet hold the same cells in both tools every time."),
    "marker genes that differ, same cells": Band(
        0, 0, "Where a cluster holds the same cells, find_all_markers returns the same genes."),
    "marker log2FC difference, same cells": rounding(
        "fold changes over the same cells", "4.6e-14"),
    "marker p-values, largest |log10 ratio|, same cells": Band(
        0, 1e-11, "The same Wilcoxon test over the same cells, for p_val and p_val_adj: "
        "8.5e-14 on both Seurats, on values down to 1e-300. A p-value ten times too large is 1.",
        ".1e"),
    "marker pct.1 and pct.2, largest difference, same cells": Band(
        0, 0, "Counts of the same cells, rounded to three decimals by both tools."),
    "counts that differ": Band(0, 0, "Genes, cells and variable features, and the k "
                               "neighbours of each cell: fixed by QC and the settings."),
    "SNN edges, relative difference": Band(
        0, 2e-3, _TIE + "1.0e-3 on both Seurats, and no seed in it.", ".1e"),
    "SNN weights summed, relative difference": Band(
        0, 5e-3, _TIE + "2.5e-3 on both Seurats, and no seed in it.", ".1e"),
    "normalised data summed, relative difference": rounding("LogNormalize", "7.0e-13"),
    "PC standard deviations, largest difference": Band(
        0, 6e-3, _TIE + "3.1e-3 on both Seurats, and no seed in it.", ".1e"),
}
#: Printed by ``--report`` and not judged.
NOT_BANDED = {
    "top-10 marker overlaps": "read off marker lists whose length and log2FC have bands; "
                              "for clusters that hold other cells they are other lists.",
}


def validate(label: str, value, expected=None, atol: float = 0.05) -> None:
    """Print a validation line. Green check if matches, red ✗ otherwise."""
    if expected is None:
        print(f"  [INFO] {label}: {value}")
        return
    if isinstance(expected, set) and isinstance(value, (set, list)):
        overlap = set(value) & expected
        pct = len(overlap) / len(expected) * 100
        ok = pct >= 50
        mark = "OK" if ok else "FAIL"
        print(f"  [{mark}] {label}: overlap {len(overlap)}/{len(expected)} "
              f"({pct:.0f}%)  got={sorted(set(value))[:10]}")
    elif isinstance(expected, int):
        ok = abs(value - expected) <= max(1, int(expected * atol))
        mark = "OK" if ok else "FAIL"
        print(f"  [{mark}] {label}: {value}  (expected ~{expected})")
    else:
        print(f"  [INFO] {label}: {value}  (expected {expected})")


def section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def top_markers_per_cluster(all_markers, n: int = 3) -> dict:
    """Map each cluster to its `n` most significant marker genes.

    Filters per cluster rather than grouping: `groupby(...).apply(...)` stopped
    passing the grouping column into the callable in pandas 3, which silently
    drops `cluster` from the result instead of raising. Mirrors
    `pbmc8k_subclustering_tutorial.top_markers_table`.
    """
    return {
        cluster: all_markers[all_markers["cluster"] == cluster]
        .nsmallest(n, "p_val")["gene"]
        .tolist()
        for cluster in sorted(all_markers["cluster"].unique(), key=int)
    }


# ---------------------------------------------------------------------------
# Main tutorial
# ---------------------------------------------------------------------------

def seurat_genes() -> list[str]:
    """The variable genes ``pbmc3k_verify.R`` recorded, most variable first."""
    check_r_versions(FIGURES, ["r_hvg.csv"], verbose=False)
    table = pd.read_csv(FIGURES / "r_hvg.csv", float_precision="round_trip")
    table = table.dropna(subset="hvg_rank")
    return table.sort_values("hvg_rank")["gene"].tolist()


def run_tutorial(data_dir: str | None = None, variable_genes: list[str] | None = None) -> None:
    t0_total = time.time()

    # -----------------------------------------------------------------------
    section("1. Load Data")
    # -----------------------------------------------------------------------
    t0 = time.time()
    counts, genes, cells = pbmc3k(data_dir=data_dir)
    print(f"  Raw matrix: {counts.shape[0]} genes × {counts.shape[1]} cells  "
          f"({time.time() - t0:.1f}s)")

    # -----------------------------------------------------------------------
    section("2. Create Truecell Object (min.cells=3, min.features=200)")
    # -----------------------------------------------------------------------
    t0 = time.time()
    pbmc = create_truecell_object(
        counts=counts,
        assay="RNA",
        min_cells=3,
        min_features=200,
        project="pbmc3k",
        feature_names=genes,
        cell_names=cells,
    )
    n_feat = len(pbmc.assays["RNA"]._all_feature_names)
    n_cells = len(pbmc.cell_names())
    print(f"  {n_feat} features × {n_cells} cells  ({time.time() - t0:.1f}s)")
    # Stash the pre-QC dimensions in `misc` (Seurat's own slot for this, and it
    # survives subset()); both are handoff anchors, and once the QC filter runs
    # they cannot be recovered from the object.
    pbmc.misc["n_genes_raw"] = n_feat
    pbmc.misc["n_cells_raw"] = n_cells
    validate("n_features after min.cells=3", n_feat, EXPECTED["n_features_raw"])
    validate("n_cells after min.features=200", n_cells, EXPECTED["n_cells_raw"])

    # -----------------------------------------------------------------------
    section("3. QC Metrics")
    # -----------------------------------------------------------------------
    t0 = time.time()
    percentage_feature_set(pbmc, pattern=r"^MT-", col_name="percent.mt")
    md = pbmc.meta_data
    print(f"  nFeature_RNA: mean={md['nFeature_RNA'].mean():.0f}  "
          f"min={md['nFeature_RNA'].min():.0f}  "
          f"max={md['nFeature_RNA'].max():.0f}")
    print(f"  percent.mt:   mean={md['percent.mt'].mean():.2f}%  "
          f"max={md['percent.mt'].max():.2f}%  ({time.time() - t0:.1f}s)")

    # -----------------------------------------------------------------------
    section("4. Filter Cells (nFeature 200-2500, percent.mt < 5)")
    # -----------------------------------------------------------------------
    t0 = time.time()
    keep = (
        (md["nFeature_RNA"] > 200) &
        (md["nFeature_RNA"] < 2500) &
        (md["percent.mt"] < 5)
    )
    keep_cells = list(md.index[keep])
    pbmc = pbmc.subset(cells=keep_cells)
    n_cells_filt = len(pbmc.cell_names())
    print(f"  {n_cells_filt} cells retained  ({time.time() - t0:.1f}s)")
    validate("n_cells after QC filter", n_cells_filt, EXPECTED["n_cells_filtered"])

    # -----------------------------------------------------------------------
    section("5. Normalize Data (LogNormalize, scale.factor=10000)")
    # -----------------------------------------------------------------------
    t0 = time.time()
    normalize_data(pbmc, normalization_method="LogNormalize", scale_factor=10000)
    print(f"  Log-normalization complete  ({time.time() - t0:.1f}s)")

    # Quick sanity check: mean of normalized data should be ~1-3 log units
    rna = pbmc.assays["RNA"]
    norm = rna.layers["data"]
    mean_expr = float(np.array(norm.mean()))
    print(f"  Mean log-normalized expression: {mean_expr:.4f}")

    # -----------------------------------------------------------------------
    section("6. Find Variable Features (VST, nfeatures=2000)")
    # -----------------------------------------------------------------------
    t0 = time.time()
    find_variable_features(pbmc, selection_method="vst", nfeatures=2000)
    if variable_genes is not None:
        print("  replaced by Seurat's variable genes")
        pbmc.assays["RNA"].variable_features = variable_genes
    hvg = pbmc.assays["RNA"].variable_features
    top10 = hvg[:10]
    print(f"  {len(hvg)} variable features selected  ({time.time() - t0:.1f}s)")
    print(f"  Top 10 HVGs: {top10}")
    validate("Top 10 HVG overlap with R tutorial", set(top10), EXPECTED["top10_hvg"])

    # -----------------------------------------------------------------------
    section("7. Scale Data")
    # -----------------------------------------------------------------------
    t0 = time.time()
    all_genes = pbmc.assays["RNA"]._all_feature_names
    scale_data(pbmc, features=all_genes)
    print(f"  Scaled {len(all_genes)} genes  ({time.time() - t0:.1f}s)")

    # -----------------------------------------------------------------------
    section("8. Run PCA (npc=50)")
    # -----------------------------------------------------------------------
    t0 = time.time()
    run_pca(pbmc, n_pcs=50, features=hvg, reduction_name="pca")
    pca_emb = pbmc.reductions["pca"].cell_embeddings
    print(f"  PCA: {pca_emb.shape[0]} cells × {pca_emb.shape[1]} PCs  "
          f"({time.time() - t0:.1f}s)")
    stdev = pbmc.reductions["pca"].stdev
    print(f"  PC1 stdev={stdev[0]:.3f}  PC2 stdev={stdev[1]:.3f}  "
          f"PC10 stdev={stdev[9]:.3f}")
    # Top loadings of PC1 (should be ribosomal/mitochondrial or strong cell-type genes)
    loadings = pbmc.reductions["pca"].feature_loadings
    feat_names = pbmc.reductions["pca"]._feature_names
    top_pc1 = [feat_names[i] for i in np.argsort(np.abs(loadings[:, 0]))[::-1][:5]]
    print(f"  Top PC1 loading genes: {top_pc1}")

    # -----------------------------------------------------------------------
    section("9. Find Neighbors (dims=1:10, k=20)")
    # -----------------------------------------------------------------------
    t0 = time.time()
    find_neighbors(pbmc, dims=range(10), k_param=20)
    print(f"  KNN+SNN graphs built  ({time.time() - t0:.1f}s)")
    print(f"  Graphs: {list(pbmc.graphs)}")

    # -----------------------------------------------------------------------
    section("10. Find Clusters (resolutions 0.4 / 0.8 / 1.2 / 0.5)")
    # -----------------------------------------------------------------------
    # Seurat's `FindClusters(obj, resolution = c(...))` idiom: run several, look
    # at them, then pick. Each lands in its own `RNA_snn_res.<r>` column.
    #
    # 0.5 is given **last** on purpose. Seurat leaves the object on the last
    # resolution in the sequence — last as given, not largest — so every step
    # below this one sees exactly the partition it saw before this sweep
    # existed, and the tutorial's published numbers (9 clusters, ARI 0.957,
    # the marker tables) are unaffected. A resolution's partition does not
    # depend on the ones before it, so 0.5 here is the same 0.5 as a lone call.
    t0 = time.time()
    find_clusters(pbmc, resolution=RESOLUTION_SWEEP, algorithm=1, random_seed=0)
    for res in RESOLUTION_SWEEP:
        col = f"RNA_snn_res.{_res_label(res)}"
        print(f"    resolution {res:<4} -> {pbmc.meta_data[col].nunique()} clusters")
    cluster_counts = pbmc.meta_data["seurat_clusters"].value_counts().sort_index()
    n_clusters = len(cluster_counts)
    print(f"  {n_clusters} clusters found  ({time.time() - t0:.1f}s)")
    print("  Cells per cluster:")
    for c, n in cluster_counts.items():
        print(f"    Cluster {c}: {n} cells")
    validate("Number of clusters", n_clusters, EXPECTED["n_clusters_expected"])

    # -----------------------------------------------------------------------
    section("11. Run UMAP (dims=1:10)")
    # -----------------------------------------------------------------------
    t0 = time.time()
    run_umap(pbmc, dims=range(10), reduction_name="umap", seed=42)
    umap_emb = pbmc.reductions["umap"].cell_embeddings
    print(f"  UMAP: {umap_emb.shape}  ({time.time() - t0:.1f}s)")
    print(f"  UMAP range: x=[{umap_emb[:,0].min():.2f},{umap_emb[:,0].max():.2f}]  "
          f"y=[{umap_emb[:,1].min():.2f},{umap_emb[:,1].max():.2f}]")

    # -----------------------------------------------------------------------
    section("12. Find Cluster 2 Markers")
    # -----------------------------------------------------------------------
    t0 = time.time()
    c2_markers = find_markers(pbmc, ident_1="2", only_pos=True)
    print(f"  Cluster 2 markers: {len(c2_markers)} genes  ({time.time() - t0:.1f}s)")
    if len(c2_markers) > 0:
        top5 = c2_markers.head(5)
        print("  Top 5 cluster 2 markers:")
        print(top5[["avg_log2FC", "pct.1", "pct.2", "p_val_adj"]].to_string())

    # -----------------------------------------------------------------------
    section("13. Find All Markers (only.pos=True, logfc.threshold=0.25)")
    # -----------------------------------------------------------------------
    t0 = time.time()
    all_markers = find_all_markers(
        pbmc, only_pos=True, min_pct=0.25, logfc_threshold=0.25
    )
    print(f"  Total marker genes: {len(all_markers)}  ({time.time() - t0:.1f}s)")
    print("\n  Top 3 markers per cluster:")
    for cluster, genes in top_markers_per_cluster(all_markers, n=3).items():
        print(f"    Cluster {cluster}: {', '.join(genes)}")

    # -----------------------------------------------------------------------
    section("14. Validate Canonical Marker Expression")
    # -----------------------------------------------------------------------
    found_in_markers = set(all_markers["gene"].tolist())
    for cell_type, canon_genes in EXPECTED["canonical_markers"].items():
        hits = [g for g in canon_genes if g in found_in_markers]
        pct = len(hits) / len(canon_genes) * 100
        mark = "OK" if pct >= 50 else "WARN"
        print(f"  [{mark}] {cell_type}: {hits} ({pct:.0f}% canonical markers found)")

    # -----------------------------------------------------------------------
    section("15. Cell Type Annotation (R tutorial mapping)")
    # -----------------------------------------------------------------------
    # Map cluster labels to cell types using known marker patterns
    # This is R's RenameIdents() step
    cluster_to_celltype = _assign_cell_types(all_markers, pbmc)
    names = {str(k): v for k, v in cluster_to_celltype.items()}
    pbmc.rename_idents(names)
    pbmc.meta_data["celltype"] = [str(i) for i in pbmc.idents]

    celltype_counts = pd.Series(list(pbmc.idents)).value_counts()
    print("\n  Cell type distribution:")
    for ct, n in celltype_counts.sort_values(ascending=False).items():
        print(f"    {ct}: {n} cells")

    # -----------------------------------------------------------------------
    section("Summary")
    # -----------------------------------------------------------------------
    total = time.time() - t0_total
    print(f"\n  Total runtime: {total:.1f}s")
    print(f"\n{pbmc}")

    return pbmc, all_markers


# Canonical markers for each cell type. The order breaks ties (see
# `_assign_cell_types`), so `pbmc3k_verify.R` lists the same panels in the same
# order, and a test holds the two files to it.
CELL_TYPE_PANELS = {
    "Naive CD4 T":   ["IL7R", "CCR7"],
    "CD14+ Mono":    ["CD14", "LYZ"],
    "Memory CD4 T":  ["IL7R", "S100A4"],
    "B":             ["MS4A1"],
    "CD8 T":         ["CD8A"],
    "FCGR3A+ Mono":  ["FCGR3A", "MS4A7"],
    "NK":            ["GNLY", "NKG7"],
    "DC":            ["FCER1A", "CST3"],
    "Platelet":      ["PPBP"],
}


def _assign_cell_types(
    all_markers: pd.DataFrame,
    pbmc,
) -> dict[str, str]:
    """Name each cluster after the canonical panel its top 50 markers match.

    Mirrors the manual annotation step in the R tutorial. A cluster scores a
    point for each panel gene among its top 50 markers, each cell type names at
    most one cluster, and the assignment with the highest total score wins. A
    cluster that no free panel matches is "Unknown".

    Handing the types out cluster by cluster instead, each cluster taking the
    best type still free, lets an early cluster spend a type a later one needs
    more. On PBMC 3k both NK genes reach the CD8 T cluster's top 50, so that
    cluster took NK, 2 hits to CD8 T's 1, and the NK cluster came out "Unknown".
    """
    # Sort numerically, not lexicographically. Among assignments with the same
    # total, the earliest cluster takes the earliest panel that still allows it,
    # so the order is part of the definition, and string order would put
    # cluster 10 before cluster 2. `pbmc3k_verify.R` iterates the same way.
    clusters = sorted(set(str(i) for i in pbmc.idents), key=int)
    types = list(CELL_TYPE_PANELS)
    score = []
    for cluster in clusters:
        sub = all_markers[all_markers["cluster"] == cluster].head(50)
        top_genes = set(sub["gene"].tolist())
        score.append([sum(g in top_genes for g in CELL_TYPE_PANELS[t]) for t in types])

    # The best total that clusters i onwards can still reach when the types in
    # the bitmask `used` are taken. Nine panels make 512 masks, so this is exact.
    @functools.cache
    def best(i: int, used: int) -> int:
        if i == len(clusters):
            return 0
        total = best(i + 1, used)  # cluster i left "Unknown"
        for j in range(len(types)):
            if score[i][j] and not used >> j & 1:
                total = max(total, score[i][j] + best(i + 1, used | 1 << j))
        return total

    assignment: dict[str, str] = {}
    used = 0
    for i, cluster in enumerate(clusters):
        assignment[cluster] = "Unknown"
        for j, cell_type in enumerate(types):
            if (score[i][j] and not used >> j & 1
                    and score[i][j] + best(i + 1, used | 1 << j) == best(i, used)):
                assignment[cluster] = cell_type
                used |= 1 << j
                break

    return assignment


# ---------------------------------------------------------------------------
# Numeric handoff against R
# ---------------------------------------------------------------------------
#
# Every figure in this tutorial links the canonical satijalab.org image, which
# means the whole guided workflow was compared by eye. These files are not.
#
# Nothing is pinned across the two sides: R runs its own pipeline from the same
# 10x bytes. That is deliberate. `pbmc3k_dimreduc_verify.R` pins Python's cells
# and features to isolate the post-PCA machinery; here the question is the one
# the tutorial itself makes — do two independent runs keep the same cells,
# choose the same variable genes, and land on the same clusters and markers?
#
# Per-cell rows are keyed by barcode and per-gene rows by symbol so the report
# can compare on a shared key. Cluster *numbering* is arbitrary in both tools,
# so cluster comparisons match the two partitions one-to-one on overlap before
# scoring; without that step a pure relabelling reads as total disagreement.

FIGURES = Path(__file__).parent / "figures"

# Seurat's assay constructors rewrite underscores in feature names to dashes
# ("RP11-34P13_3" -> "RP11-34P13-3"), and truecell's factories now do the same.
# Mapping through the rule here keeps the join right for names that never passed
# through a constructor (read straight from the files, or written by an earlier
# release), where ~30 genes would otherwise silently drop out of every per-gene
# comparison.
def _r_symbols(genes) -> list:
    return [str(g).replace("_", "-") for g in genes]


def match_partitions(a, b) -> dict:
    """Match two cluster labellings of the same cells one-to-one on overlap.

    Cluster ids are arbitrary in both tools — truecell's cluster 3 may be
    Seurat's cluster 5 — so a coordinate-wise comparison of the labels answers
    the wrong question. The Hungarian algorithm on the contingency table finds
    the pairing that maximises the number of cells the two agree on, and
    ``concordance`` is the fraction of cells that fall inside a matched pair.
    ``ari`` is label-invariant already and needs no matching; it is reported
    alongside because it also penalises splits and merges, which a
    best-matching concordance quietly forgives.
    """
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import adjusted_rand_score

    a = np.asarray([str(x) for x in a])
    b = np.asarray([str(x) for x in b])
    if a.shape != b.shape or a.size == 0:
        raise ValueError("both labellings must cover the same non-empty cells")
    la, lb = sorted(set(a)), sorted(set(b))
    table = np.zeros((len(la), len(lb)), dtype=int)
    for i, x in enumerate(la):
        mask = a == x
        for j, y in enumerate(lb):
            table[i, j] = int(np.count_nonzero(mask & (b == y)))
    rows, cols = linear_sum_assignment(-table)
    return {
        "ari": float(adjusted_rand_score(a, b)),
        "concordance": float(table[rows, cols].sum() / a.size),
        "mapping": {la[i]: lb[j] for i, j in zip(rows, cols)},
        "table": pd.DataFrame(table, index=la, columns=lb),
        "n_a": len(la),
        "n_b": len(lb),
    }


def write_anchors(pbmc, all_markers) -> None:
    """Dump the per-cell, per-gene and per-marker tables plus the scalars."""
    import json

    FIGURES.mkdir(exist_ok=True)
    md = pbmc.meta_data
    emb = pbmc.reductions["pca"].cell_embeddings[:, :10]
    cells = pd.DataFrame({
        "cell": list(pbmc.cell_names()),
        "nCount_RNA": md["nCount_RNA"].to_numpy(),
        "nFeature_RNA": md["nFeature_RNA"].to_numpy(),
        "percent.mt": md["percent.mt"].to_numpy(),
        "cluster": md["seurat_clusters"].astype(str).to_numpy(),
        "celltype": md["celltype"].astype(str).to_numpy(),
    })
    for k in range(10):
        cells[f"PC_{k + 1}"] = emb[:, k]
    cells.to_csv(FIGURES / "py_cell_meta.csv", index=False)

    # Every resolution from the sweep, so the R side can be scored at each rather
    # than only at the one the rest of this file happens to use.
    res_cols = [f"RNA_snn_res.{_res_label(r)}" for r in RESOLUTION_SWEEP]
    pd.DataFrame(
        {"cell": list(pbmc.cell_names()),
         **{c: md[c].astype(str).to_numpy() for c in res_cols}}
    ).to_csv(FIGURES / "py_resolutions.csv", index=False)

    rna = pbmc.assays["RNA"]
    # truecell stores the VST statistics on the assay's meta_data under the names
    # HVFInfo() uses, so these columns carry straight through to the R side of
    # the handoff without being renamed on the way out.
    hvf = rna.meta_data
    selected = list(rna.variable_features)
    rank = {g: i + 1 for i, g in enumerate(selected)}
    pd.DataFrame({
        "gene": _r_symbols(hvf.index),
        "mean": hvf["mean"].to_numpy(),
        "variance": hvf["variance"].to_numpy(),
        "var.expected": hvf["variance.expected"].to_numpy(),
        "var.std": hvf["variance.standardized"].to_numpy(),
        "hvg_rank": [rank.get(g, np.nan) for g in hvf.index],
    }).to_csv(FIGURES / "py_hvg.csv", index=False)

    markers = all_markers.copy()
    markers["gene"] = _r_symbols(markers["gene"])
    markers[["cluster", "gene", "avg_log2FC", "pct.1", "pct.2",
             "p_val", "p_val_adj"]].to_csv(FIGURES / "py_markers.csv", index=False)

    knn = pbmc.graphs["RNA_nn"]
    snn = pbmc.graphs["RNA_snn"]
    sizes = md["seurat_clusters"].astype(str).value_counts()
    anchors = {
        "n_genes_raw": int(pbmc.misc["n_genes_raw"]),
        "n_cells_raw": int(pbmc.misc["n_cells_raw"]),
        "n_cells_qc": len(pbmc.cell_names()),
        "n_hvg": len(selected),
        "n_clusters": int(md["seurat_clusters"].nunique()),
        "n_markers": int(len(all_markers)),
        "knn_nnz": int(knn.nnz),
        "snn_nnz": int(snn.nnz),
        "snn_weight_sum": float(snn.sum()),
        "data_sum": float(rna.layers["data"].sum()),
        "pc_stdev": [float(s) for s in pbmc.reductions["pca"].stdev[:10]],
        "cluster_sizes": {c: int(sizes[c]) for c in sorted(sizes.index, key=int)},
    }
    (FIGURES / "py_anchors.json").write_text(json.dumps(anchors, indent=2))
    print(f"\n  Wrote py_cell_meta.csv, py_hvg.csv, py_markers.csv and "
          f"py_anchors.json to {FIGURES}")
    print("  Next: Rscript tutorials/pbmc3k_verify.R"
          "  then  python tutorials/pbmc3k_tutorial.py --report")


#: The anchors that are compared as a relative difference, and the band of each.
RELATIVE = {"snn_nnz": "SNN edges, relative difference",
            "snn_weight_sum": "SNN weights summed, relative difference",
            "data_sum": "normalised data summed, relative difference"}


def report() -> dict[str, float]:
    """Compare the whole guided workflow against the R reference.

    Returns the numbers :data:`BANDS` judges.
    """
    import json

    from scipy.stats import pearsonr, spearmanr

    need = ["py_cell_meta.csv", "r_cell_meta.csv", "py_hvg.csv", "r_hvg.csv",
            "py_markers.csv", "r_markers.csv", "py_anchors.json", "r_anchors.json",
            "py_resolutions.csv", "r_resolutions.csv"]
    require_files(FIGURES, need, "Run the tutorial and then "
                  "`Rscript tutorials/pbmc3k_verify.R`.")
    check_r_versions(FIGURES, [f for f in need if f.startswith("r_")])

    print("=" * 78)
    print("truecell vs Seurat — PBMC 3k guided clustering, end to end")
    print("=" * 78)

    pc = pd.read_csv(FIGURES / "py_cell_meta.csv", float_precision="round_trip").set_index("cell")
    rc = pd.read_csv(FIGURES / "r_cell_meta.csv", float_precision="round_trip").set_index("cell")

    # ---- 1. did QC keep the same cells, with the same metrics? -------------
    only_py = pc.index.difference(rc.index)
    only_r = rc.index.difference(pc.index)
    cells = pc.index.intersection(rc.index)
    print(f"\n  QC — cells retained: truecell {len(pc)}, R {len(rc)}, "
          f"shared {len(cells)}")
    print(f"       only truecell {len(only_py)}   only R {len(only_r)}   "
          f"{'IDENTICAL CELL SET' if not len(only_py) and not len(only_r) else 'SETS DIFFER'}")
    p, r = pc.loc[cells], rc.loc[cells]
    print(f"\n  {'per-cell metric':<18}{'max|diff|':>14}")
    print(f"  {'-' * 32}")
    worst = []
    for col in ("nCount_RNA", "nFeature_RNA", "percent.mt"):
        d = np.abs(p[col].to_numpy() - r[col].to_numpy()).max()
        worst.append(d)
        print(f"  {col:<18}{d:>14.3e}")
    seen = {"cells kept by one tool only": len(only_py) + len(only_r),
            "cells compared": in_both(*(side[col] for side in (p, r)
                                        for col in ("cluster", "celltype"))),
            "per-cell QC metrics, largest difference": np.max(worst)}

    # ---- 2. the VST statistics and the 2,000 it selected -------------------
    ph = pd.read_csv(FIGURES / "py_hvg.csv", float_precision="round_trip").set_index("gene")
    rh = pd.read_csv(FIGURES / "r_hvg.csv", float_precision="round_trip").set_index("gene")
    genes = ph.index.intersection(rh.index)
    seen["genes compared"] = len(genes)
    print(f"\n  Variable features (VST) — {len(genes)} shared genes "
          f"of {len(ph)} / {len(rh)}")
    print(f"  {'per-gene statistic':<20}{'max|diff|':>14}{'max rel':>14}")
    print(f"  {'-' * 48}")
    # `var.expected` is the LOESS fit, and `var.std` is proportional to its
    # reciprocal — so the two columns carry the same disagreement, and having
    # both is what separates "the standardization drifted" from "the fit did".
    #
    # Relative as well as absolute, because these four live on wildly different
    # scales: an expected variance runs into the hundreds for an abundant gene,
    # so its absolute gap reads as enormous next to a mean's and says nothing.
    worst = []
    for col in ("mean", "variance", "var.expected", "var.std"):
        a = ph.loc[genes, col].to_numpy()
        b = rh.loc[genes, col].to_numpy()
        d = np.abs(a - b)
        rel = d / np.maximum(np.abs(b), np.finfo(float).tiny)
        worst.append(rel.max())
        print(f"  {col:<20}{d.max():>14.3e}{rel.max():>14.3e}")
    py_sel = set(ph.index[ph["hvg_rank"].notna()])
    r_sel = set(rh.index[rh["hvg_rank"].notna()])
    both = py_sel & r_sel
    seen["VST statistics, largest relative difference"] = np.max(worst)
    seen["variable features shared, of 2,000"] = len(both)
    print(f"    selected set  truecell {len(py_sel)}  R {len(r_sel)}  "
          f"shared {len(both)} ({len(both) / max(len(r_sel), 1):.4f})")
    if both:
        rr = spearmanr(ph.loc[sorted(both), "hvg_rank"],
                       rh.loc[sorted(both), "hvg_rank"]).statistic
        seen["variable features, rank correlation"] = rr
        print(f"    rank agreement on the shared selection: spearman {rr:.4f}")

    # ---- 3. PCA, matched one-to-one because sign and order are arbitrary ---
    pe = p[[f"PC_{k}" for k in range(1, 11)]].to_numpy()
    re_ = r[[f"PC_{k}" for k in range(1, 11)]].to_numpy()
    from scipy.optimize import linear_sum_assignment
    corr = np.abs(np.corrcoef(pe.T, re_.T)[:10, 10:])
    rows, cols = linear_sum_assignment(-corr)
    matched = corr[rows, cols]
    seen["PCA, mean matched |r|"] = matched.mean()
    seen["PCA, lowest matched |r|"] = matched.min()
    print("\n  PCA — the 10 dims the clustering runs on, matched on |r|")
    print(f"    mean |r| {matched.mean():.6f}   min |r| {matched.min():.6f}   "
          f"in order: {'yes' if list(rows) == list(cols) else 'NO — reordered'}")

    # ---- 3b. the same comparison across the resolution sweep ---------------
    # A single resolution is one point on a curve users routinely scan. Scoring
    # only 0.5 leaves open whether agreement is a property of the port or of
    # that setting — so every resolution in RESOLUTION_SWEEP is scored here.
    pr = pd.read_csv(FIGURES / "py_resolutions.csv", dtype=str).set_index("cell")
    rr = pd.read_csv(FIGURES / "r_resolutions.csv", dtype=str).set_index("cell")
    shared_cells = pr.index.intersection(rr.index)
    print("\n  Resolution stability — the whole sweep, not just the one "
          "the rest of this file uses")
    print(f"    {'resolution':>11}{'truecell':>10}{'R':>5}{'ARI':>9}{'concordance':>13}")
    print(f"    {'-' * 48}")
    n_cells = []
    for res in sorted(RESOLUTION_SWEEP):
        col = f"RNA_snn_res.{_res_label(res)}"
        if col not in pr.columns or col not in rr.columns:
            continue
        mr = match_partitions(pr.loc[shared_cells, col], rr.loc[shared_cells, col])
        seen[f"ARI at {res}"] = mr["ari"]
        n_cells.append(in_both(pr.loc[shared_cells, col], rr.loc[shared_cells, col]))
        flag = "  <- the one used below" if res == RESOLUTION_SWEEP[-1] else ""
        print(f"    {res:>11}{mr['n_a']:>10}{mr['n_b']:>5}"
              f"{mr['ari']:>9.4f}{mr['concordance']:>13.4f}{flag}")

    seen["cells compared at each resolution, fewest"] = min(n_cells, default=0)

    # ---- 4. clusters: match the partitions, then score ---------------------
    m = match_partitions(p["cluster"], r["cluster"])
    seen["clusters, truecell - R"] = m["n_a"] - m["n_b"]
    seen["best-match concordance"] = m["concordance"]
    print(f"\n  Clusters — truecell {m['n_a']}, R {m['n_b']}")
    print(f"    adjusted Rand index {m['ari']:.4f}   "
          f"best-match concordance {m['concordance']:.4f} "
          f"({int(round(m['concordance'] * len(cells)))}/{len(cells)} cells)")
    print(f"\n    {'truecell':>8}{'R':>6}{'n py':>8}{'n R':>8}{'shared':>9}"
          f"   cell type py / R")
    print(f"    {'-' * 62}")
    for a, b in m["mapping"].items():
        shared = int(m["table"].loc[a, b])
        ma, mb = p["cluster"].astype(str) == a, r["cluster"].astype(str) == b
        la, lb = p.loc[ma, "celltype"].mode().iat[0], r.loc[mb, "celltype"].mode().iat[0]
        flag = "" if la == lb else "   <-- differs"
        print(f"    {a:>8}{b:>6}{int(ma.sum()):>8}{int(mb.sum()):>8}{shared:>9}"
              f"   {la} / {lb}{flag}")
    # The counts above differ, so one side has clusters with no partner. Those
    # are the whole difference between the two runs and must not be left out of
    # the table just because the matching had nowhere to put them — so name
    # them, and say where the other side put their cells instead.
    for label, side, other in (("truecell", p, r), ("R", r, p)):
        paired = set(m["mapping"]) if label == "truecell" else set(m["mapping"].values())
        for c in sorted(set(side["cluster"].astype(str)) - paired, key=int):
            mask = side["cluster"].astype(str) == c
            lands = other.loc[mask, "cluster"].astype(str).value_counts()
            where = ", ".join(f"{k} ({v})" for k, v in lands.head(3).items())
            print(f"    unmatched {label} cluster {c}: {int(mask.sum())} cells, "
                  f"labelled {side.loc[mask, 'celltype'].mode().iat[0]}")
            print(f"      -> they sit in the other run's cluster {where}")

    # ---- 5. the cell-type labels, which share a vocabulary -----------------
    # Read this against the table above, not on its own. `_assign_cell_types`
    # scores clusters on whether canonical genes reach their top 50 markers and
    # gives each cell type to one cluster — so a cluster the two tools agree
    # about, cell for cell, can still come out with different labels if one
    # marker slipped in or out of a top-50 list. Where that happens the
    # "<-- differs" flag above is the honest reading, not this number.
    same = (p["celltype"].astype(str).to_numpy() == r["celltype"].astype(str).to_numpy())
    agree = sum(1 for a, b in m["mapping"].items()
                if p.loc[p["cluster"].astype(str) == a, "celltype"].mode().iat[0]
                == r.loc[r["cluster"].astype(str) == b, "celltype"].mode().iat[0])
    seen["cells labelled the same"] = same.mean()
    seen["matched clusters labelled the same"] = agree
    print(f"\n  Cell types — per-cell label concordance {same.mean():.4f} "
          f"({same.sum()}/{len(cells)}); "
          f"{agree}/{len(m['mapping'])} matched clusters carry the same label")
    py_ct = p["celltype"].value_counts()
    r_ct = r["celltype"].value_counts()
    print(f"\n    {'label':<16}{'truecell':>9}{'R':>9}")
    print(f"    {'-' * 34}")
    for ct in sorted(set(py_ct.index) | set(r_ct.index)):
        print(f"    {ct:<16}{py_ct.get(ct, 0):>9}{r_ct.get(ct, 0):>9}")

    # ---- 6. markers, on the matched clusters -------------------------------
    pm = pd.read_csv(FIGURES / "py_markers.csv", float_precision="round_trip")
    rm = pd.read_csv(FIGURES / "r_markers.csv", float_precision="round_trip")
    pm["cluster"] = pm["cluster"].astype(str)
    rm["cluster"] = rm["cluster"].astype(str)
    seen["marker rows, truecell - R"] = len(pm) - len(rm)
    print(f"\n  Markers — {len(pm)} rows truecell, {len(rm)} R "
          f"(only.pos, min.pct 0.25, logfc 0.25, return.thresh 0.01)")
    print("  Rows are per matched cluster pair. `top10 by p` is scored twice"
          " because R's\n  Wilcoxon p-values underflow to exactly 0 for the"
          " strongest markers, so its\n  own ordering among them is decided by"
          " the log2FC tie-break, not by p.")
    print(f"\n    {'py→R':>8}{'R ties@p=0':>12}{'top10 by p':>12}"
          f"{'top10 by FC':>13}{'genes shared':>14}{'log2FC r':>10}{'max|Δ|':>10}")
    print(f"    {'-' * 79}")
    same_cells, genes_differ, fc_worst, p_worst, pct_worst = 0, 0, [], [], []
    for a, b in m["mapping"].items():
        pa = pm[pm["cluster"] == a].set_index("gene")
        rb = rm[rm["cluster"] == b].set_index("gene")
        ties = int((rb["p_val"] == 0).sum())
        top_p = set(pa.nsmallest(10, "p_val").index) & set(rb.nsmallest(10, "p_val").index)
        top_f = set(pa.nlargest(10, "avg_log2FC").index) & set(rb.nlargest(10, "avg_log2FC").index)
        shared = pa.index.intersection(rb.index)
        if len(shared) >= 2:
            x = pa.loc[shared, "avg_log2FC"].to_numpy()
            y = rb.loc[shared, "avg_log2FC"].to_numpy()
            rr = f"{pearsonr(x, y).statistic:.4f}"
            mx = f"{np.abs(x - y).max():.2e}"
        else:
            rr, mx = "—", "—"
        denom = max(len(pa.index.union(rb.index)), 1)
        if ((p["cluster"].astype(str) == a) == (r["cluster"].astype(str) == b)).all():
            same_cells += 1
            genes_differ += len(pa.index.symmetric_difference(rb.index))
            # numpy's max, which keeps a NaN, on every gene of either table
            pa, rb = pa.reindex(shared), rb.reindex(shared)
            fc_worst.append(np.max(np.abs(pa["avg_log2FC"] - rb["avg_log2FC"]).to_numpy()))
            for col in ("p_val", "p_val_adj"):
                # p = 0 in both tools is the same p, and in one tool is an infinite ratio
                u, v = pa[col].to_numpy(), rb[col].to_numpy()
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.abs(np.log10(u) - np.log10(v))
                p_worst.append(np.max(np.where((u == 0) & (v == 0), 0.0, ratio)))
            pct_worst += [np.max(np.abs(pa[col] - rb[col]).to_numpy())
                          for col in ("pct.1", "pct.2")]
        print(f"    {a + '→' + b:>8}{ties:>12}{len(top_p):>9}/10{len(top_f):>10}/10"
              f"{len(shared):>9}/{denom:<4}{rr:>10}{mx:>10}")

    seen["clusters with the same cells"] = same_cells
    if same_cells:
        seen["marker genes that differ, same cells"] = genes_differ
        seen["marker log2FC difference, same cells"] = np.max(fc_worst)
        seen["marker p-values, largest |log10 ratio|, same cells"] = np.max(p_worst)
        seen["marker pct.1 and pct.2, largest difference, same cells"] = np.max(pct_worst)

    # ---- 7. scalars ---------------------------------------------------------
    pa_ = json.loads((FIGURES / "py_anchors.json").read_text())
    ra_ = json.loads((FIGURES / "r_anchors.json").read_text())
    print(f"\n  {'anchor':<16}{'truecell':>22}{'R Seurat':>22}   verdict")
    print(f"  {'-' * 66}")
    differ = 0
    for k in ("n_genes_raw", "n_cells_raw", "n_cells_qc", "n_hvg", "n_clusters",
              "n_markers", "knn_nnz", "snn_nnz", "snn_weight_sum", "data_sum"):
        x, y = pa_.get(k, np.nan), ra_.get(k, np.nan)
        if k in RELATIVE:
            seen[RELATIVE[k]] = abs(x - y) / max(abs(y), 1e-12)
        elif k not in ("n_clusters", "n_markers"):      # judged above
            differ += x != y                            # a missing one differs
        if isinstance(x, int) and isinstance(y, int):
            verdict = "MATCH" if x == y else f"differ by {x - y:+d}"
            xs, ys = str(x), str(y)
        else:
            verdict = f"rel {abs(x - y) / max(abs(y), 1e-12):.2e}"
            xs, ys = f"{x:.6f}", f"{y:.6f}"
        print(f"  {k:<16}{xs:>22}{ys:>22}   {verdict}")
    sd = np.abs(np.array(pa_["pc_stdev"]) - np.array(ra_["pc_stdev"]))
    print(f"  {'pc_stdev[1:10]':<16}{'':>44}   max|Δ| {sd.max():.3e}")
    seen["counts that differ"] = differ
    seen["PC standard deviations, largest difference"] = sd.max()
    return seen


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="PBMC 3k tutorial")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Directory for PBMC3k data (default: ~/.truecell_data/pbmc3k)",
    )
    parser.add_argument("--report", action="store_true",
                        help="compare against the R reference and exit, with an error "
                             "when a number is outside its band")
    parser.add_argument("--seurat-genes", action="store_true",
                        help="cluster on the variable genes Seurat chose (r_hvg.csv), "
                             "which separates what follows from a tie broken the other way")
    args = parser.parse_args(argv)
    if args.report:
        enforce_bands(BANDS, report(), "PBMC 3k against its declared bands",
                      not_banded=NOT_BANDED)
    else:
        pbmc, all_markers = run_tutorial(
            data_dir=args.data_dir, variable_genes=seurat_genes() if args.seurat_genes else None)
        write_anchors(pbmc, all_markers)


if __name__ == "__main__":
    main()
