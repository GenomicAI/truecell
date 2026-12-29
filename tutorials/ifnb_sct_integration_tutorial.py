"""Several samples through SCTransform and integration, from raw counts to marker genes.

The dataset is ``ifnb`` (Kang et al. 2018): 13,999 human blood cells in two samples, one
left at rest (``CTRL``) and one treated with interferon-beta for six hours (``STIM``). The
treatment changes every cell type, so without a correction the cells group by sample first.

The route, one call for each step:

1. raw counts, one layer for each sample (``split_layers``),
2. :func:`truecell.sctransform`: one model for each sample, and variable genes shared by them,
3. :func:`truecell.run_pca` on the residuals,
4. :func:`truecell.integrate_layers` with ``normalization_method="SCT"``,
5. :func:`truecell.find_neighbors`, :func:`truecell.find_clusters`, :func:`truecell.run_umap`,
6. :func:`truecell.prep_sct_find_markers`, which brings both samples to one sequencing depth,
7. :func:`truecell.find_all_markers`, and :func:`truecell.find_markers` for the response to
   interferon inside one cluster.

``ifnb_integration_tutorial.py`` integrates the same cells after log-normalisation. The
walkthrough, ``sct_integration_vignette.md``, says when to choose which.

Comparison with Seurat
----------------------
``ifnb_sct_integration_verify.R`` runs the same route. Nothing is handed over up to the
clusters. The markers are computed on truecell's clusters in both tools
(``figures_sct_integration/clusters.csv``), so that a cell clustered differently is not
counted as a difference in the test.

Usage
-----
    Rscript tutorials/export_seuratdata.R ifnb               # first run only
    python  tutorials/ifnb_sct_integration_tutorial.py
    Rscript tutorials/ifnb_sct_integration_verify.R
    python  tutorials/ifnb_sct_integration_tutorial.py --report
    python  tutorials/generate_sct_integration_plots.py

References
----------
Kang HM, Subramaniam M, Targ S, et al. (2018) **Multiplexed droplet single-cell RNA-sequencing
using natural genetic variation.** Nature Biotechnology 36, 89-94.
https://doi.org/10.1038/nbt.4042

Hafemeister C, Satija R (2019) **Normalization and variance stabilization of single-cell
RNA-seq data using regularized negative binomial regression.** Genome Biology 20, 296.
https://doi.org/10.1186/s13059-019-1874-1
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import truecell
from tutorials.bands import REPORT_HELP, Band, StaleReferenceError, enforce_bands, in_both
from tutorials.ifnb_integration_tutorial import (BATCH, CELLTYPE, batch_entropy, cluster_ari,
                                                 load_ifnb_object)
from tutorials.r_versions import check_r_versions

FIGURES = Path(__file__).parent / "figures_sct_integration"
N_PCS = 30
RESOLUTION = 0.5
R_FILES = ("r_variable_genes.txt", "r_pca.csv", "r_cca.csv", "r_residuals.csv", "r_calls.csv",
           "r_markers.csv", "r_response.csv")

#: The Seurat this tutorial was checked against.
SEURATS = ("6.0.1",)
_SAME = ("Seurat 6.0.1 gives the same. A computer whose Fourier transform rounds in another way "
         "than R's can fit the models on other genes, and the report can stop here.")
#: The published numbers, as ranges ``--report`` fails outside of.
BANDS = {
    "cells compared": Band(13999, 13999, "Every cell has a cluster in both tools.", ".0f"),
    "variable genes in both, of 3,000": Band(3000, 3000, _SAME, ".0f"),
    "residuals, largest difference": Band(
        0, 1e-6, "3.1e-13 over 50 genes in 500 cells. " + _SAME, ".1e"),
    "PCA, smallest correlation": Band(0.99999, 1, _SAME, ".7f"),
    "integrated, smallest correlation": Band(0.99999, 1, _SAME, ".7f"),
    "clusters before integration, ARI": Band(
        1, 1, "The same graph and the same random numbers give the same clusters.", ".4f"),
    "clusters after integration, ARI": Band(
        1, 1, "The same graph and the same random numbers give the same clusters.", ".4f"),
    "corrected counts of a cell, largest difference": Band(
        0, 0, "Whole numbers, after prep_sct_find_markers.", ".0f"),
    "marker rows compared": Band(
        30081, 30081, "Every cluster and gene pair that passes Seurat's filters.", ".0f"),
    "marker rows in one tool only": Band(0, 0, "The filters are the same.", ".0f"),
    "markers: fold change, largest difference": Band(
        0, 1e-9, "8.9e-16, the last digit of a double.", ".1e"),
    "markers: percent, largest difference": Band(
        0, 0, "Counts of cells, rounded to three digits in both tools.", ".1e"),
    "markers: log10 p, largest relative difference": Band(
        0, 1e-3, "3.2e-5, between two implementations of the normal tail.", ".1e"),
    "response rows compared": Band(
        6809, 6809, "Every gene that passes Seurat's filters.", ".0f"),
    "response rows in one tool only": Band(0, 0, "The filters are the same.", ".0f"),
    "response: fold change, largest difference": Band(
        0, 1e-9, "The two tools' values are equal.", ".1e"),
    "response: log10 p, largest relative difference": Band(
        0, 1e-3, "5.5e-16, the last digit of a double.", ".1e"),
}
#: Printed and not judged.
NOT_BANDED = {
    "clusters against the cell types, and how well the samples mix": "they follow from the "
    "clusters, which are judged directly.",
}


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# ---------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------

def load(data_dir=None):
    """The raw counts, with one ``counts`` layer for each sample."""
    obj = load_ifnb_object(data_dir=data_dir)
    obj.assays["RNA"] = obj.assays["RNA"].split_layers(obj.meta_data[BATCH], layer="counts")
    return obj


def normalize_and_integrate(obj) -> None:
    """SCTransform by sample, PCA, integration, and clusters before and after it."""
    truecell.sctransform(obj)
    truecell.run_pca(obj, n_pcs=N_PCS)
    truecell.integrate_layers(obj, method="cca", group_by=BATCH, dims=N_PCS,
                              normalization_method="SCT")
    for reduction in ("pca", "cca"):
        truecell.find_neighbors(obj, reduction=reduction, dims=range(N_PCS))
        truecell.find_clusters(obj, resolution=RESOLUTION)
        obj.meta_data[f"clusters_{reduction}"] = obj.meta_data["seurat_clusters"].astype(int)


def add_umaps(obj) -> None:
    for reduction in ("pca", "cca"):
        truecell.run_umap(obj, reduction=reduction, dims=range(N_PCS),
                          reduction_name=f"umap.{reduction}")


def name_clusters(clusters, celltypes) -> dict[int, str]:
    """The commonest published cell type of each cluster."""
    table = pd.crosstab(np.asarray(clusters), np.asarray(celltypes))
    return {int(c): str(name) for c, name in table.idxmax(axis=1).items()}


def monocyte_cluster(obj) -> int:
    """The cluster that holds the most CD14 monocytes."""
    monocytes = obj.meta_data.loc[obj.meta_data[CELLTYPE] == "CD14 Mono", "clusters_cca"]
    return int(monocytes.value_counts().index[0])


def markers(obj) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The clusters' markers, and the response to interferon in the monocyte cluster."""
    truecell.prep_sct_find_markers(obj, verbose=False)
    clusters = obj.meta_data["clusters_cca"]
    obj.idents = clusters.astype(str)
    of_clusters = truecell.find_all_markers(obj, assay="SCT", only_pos=True)
    inside = clusters == monocyte_cluster(obj)
    obj.idents = obj.meta_data[BATCH].astype(str).where(inside, "other")
    response = truecell.find_markers(obj, "STIM", "CTRL", assay="SCT")
    obj.idents = clusters.astype(str)
    return of_clusters, response


# ---------------------------------------------------------------------------
# The comparison with Seurat
# ---------------------------------------------------------------------------

def _read(folder, name, **options):
    return pd.read_csv(Path(folder) / name, float_precision="round_trip", **options)


def _layer(obj, layer: str, genes, cells) -> np.ndarray:
    """A dense block of the SCT assay, by name."""
    assay = obj.assays["SCT"]
    names, columns = assay.features(layer), assay.cells()
    block = assay.layer_data(layer)[[names.index(g) for g in genes]]
    at = {c: j for j, c in enumerate(columns)}
    block = block[:, [at[c] for c in cells]]
    return np.asarray(block.toarray() if hasattr(block, "toarray") else block, float)


def smallest_correlation(ours: np.ndarray, theirs: np.ndarray) -> float:
    """The worst column's correlation. A component's sign is arbitrary."""
    return float(min(1, np.min([abs(np.corrcoef(a, b)[0, 1])
                                for a, b in zip(ours.T, theirs.T)])))


def compare_tests(ours: pd.DataFrame, theirs: pd.DataFrame, keys: list[str]) -> dict:
    """Two marker tables, row by row."""
    a = ours.assign(cluster=ours["cluster"].astype(str)) if "cluster" in keys else ours
    b = theirs.assign(cluster=theirs["cluster"].astype(str)) if "cluster" in keys else theirs
    both = a.merge(b, on=keys, how="outer", suffixes=("", "_r"), indicator=True)
    shared = both[both["_merge"] == "both"]
    shown = (shared["p_val"] > 1e-300) & (shared["p_val_r"] > 1e-300)       # not underflowed
    p = -np.log10(shared.loc[shown, ["p_val", "p_val_r"]].to_numpy(float))
    return {
        "rows": len(shared),
        "only_one_tool": int(len(both) - len(shared)),
        "fold_change": float(np.max(np.abs(shared["avg_log2FC"] - shared["avg_log2FC_r"]))),
        "pct": float(np.max(np.abs(shared[["pct.1", "pct.2"]].to_numpy(float)
                                   - shared[["pct.1_r", "pct.2_r"]].to_numpy(float)))),
        "log10_p": float(np.max(np.abs(p[:, 0] - p[:, 1]) / np.maximum(p[:, 1], 1))),
    }


def report_concordance(obj, of_clusters, response, figures=None, verbose=True) -> dict | None:
    """Compare the run with Seurat's, or say how to make Seurat's."""
    folder = Path(figures) if figures else FIGURES
    if not all((folder / name).exists() for name in R_FILES):
        if verbose:
            print("\n  [comparison] run `Rscript tutorials/ifnb_sct_integration_verify.R`, then "
                  "this script with --report, to compare with Seurat.")
        return None
    versions = check_r_versions(folder, R_FILES, verbose=verbose, seurats=SEURATS)
    cells, meta = obj.cell_names(), obj.meta_data
    calls = _read(folder, "r_calls.csv", index_col="cell").reindex(cells)
    if not np.array_equal(calls["cluster_used"], meta["clusters_cca"]):
        raise StaleReferenceError(
            "r_calls.csv was made on other clusters than this run's, so the markers cannot be "
            "compared. Run `Rscript tutorials/ifnb_sct_integration_verify.R` again.")

    assay = obj.assays["SCT"]
    theirs = (folder / "r_variable_genes.txt").read_text().split()
    residuals = _read(folder, "r_residuals.csv", index_col="gene")
    ours = _layer(obj, "scale.data", list(residuals.index), list(residuals.columns))
    corrected = np.asarray(assay.layer_data("counts").sum(axis=0)).ravel()
    corrected = pd.Series(corrected, index=assay.cells()).reindex(cells)

    def embeddings(name, file):
        reduction = obj.reductions[name]
        table = pd.DataFrame(reduction.cell_embeddings, index=reduction.cells())
        return (table.loc[cells].to_numpy(),
                _read(folder, file, index_col="cell").loc[cells].to_numpy())

    types, batch = np.asarray(meta[CELLTYPE]), np.asarray(meta[BATCH])
    r_response = _read(folder, "r_response.csv")
    out = {
        "seurat": versions["Seurat"],
        "cells": in_both(calls["R_cca"], meta["clusters_cca"]),
        "variable_genes": len(set(theirs) & set(assay.variable_features)),
        "residuals": float(np.max(np.abs(ours - residuals.to_numpy()))),
        "pca": smallest_correlation(*embeddings("pca", "r_pca.csv")),
        "cca": smallest_correlation(*embeddings("cca", "r_cca.csv")),
        "corrected": float(np.max(np.abs(corrected - calls["corrected_total"]))),
        "markers": compare_tests(of_clusters, _read(folder, "r_markers.csv"),
                                 ["cluster", "gene"]),
        "response": compare_tests(response.rename_axis("gene").reset_index(), r_response,
                                  ["gene"]),
    }
    for name in ("pca", "cca"):
        own, r = np.asarray(meta[f"clusters_{name}"]), np.asarray(calls[f"R_{name}"])
        out[f"clusters_{name}"] = {
            "ari": cluster_ari(own, r), "n": len(set(own)), "r_n": len(set(r)),
            "types": cluster_ari(own, types), "r_types": cluster_ari(r, types),
            "mixing": batch_entropy(own, batch), "r_mixing": batch_entropy(r, batch)}
    if verbose:
        section("truecell and Seurat, both from the raw counts")
        print(f"  variable genes in both            {out['variable_genes']} of {len(theirs)}")
        print(f"  residuals, largest difference     {out['residuals']:.1e}")
        print(f"  PCA, smallest correlation         {out['pca']:.7f}")
        print(f"  integrated, smallest correlation  {out['cca']:.7f}")
        print(f"  corrected counts of a cell, largest difference {out['corrected']:.1f}")
        for name, label in (("pca", "before"), ("cca", "after")):
            c = out[f"clusters_{name}"]
            print(f"  clusters {label} integration: {c['n']} and {c['r_n']}, ARI {c['ari']:.4f}; "
                  f"ARI with the cell types {c['types']:.4f} and {c['r_types']:.4f}; "
                  f"mixing {c['mixing']:.4f} and {c['r_mixing']:.4f}")
        for name, label in (("markers", "cluster markers"), ("response", "response")):
            c = out[name]
            print(f"  {label}: {c['rows']} rows in both, {c['only_one_tool']} in one; largest "
                  f"difference: fold change {c['fold_change']:.1e}, percent {c['pct']:.1e}, "
                  f"log10 p (relative) {c['log10_p']:.1e}")
    return out


def measure_bands(concordance) -> dict[str, float]:
    """The numbers :data:`BANDS` judges."""
    if not concordance:
        return {}
    c, markers_, response = concordance, concordance["markers"], concordance["response"]
    return {
        "cells compared": c["cells"],
        "variable genes in both, of 3,000": c["variable_genes"],
        "residuals, largest difference": c["residuals"],
        "PCA, smallest correlation": c["pca"],
        "integrated, smallest correlation": c["cca"],
        "clusters before integration, ARI": c["clusters_pca"]["ari"],
        "clusters after integration, ARI": c["clusters_cca"]["ari"],
        "corrected counts of a cell, largest difference": c["corrected"],
        "marker rows compared": markers_["rows"],
        "marker rows in one tool only": markers_["only_one_tool"],
        "markers: fold change, largest difference": markers_["fold_change"],
        "markers: percent, largest difference": markers_["pct"],
        "markers: log10 p, largest relative difference": markers_["log10_p"],
        "response rows compared": response["rows"],
        "response rows in one tool only": response["only_one_tool"],
        "response: fold change, largest difference": response["fold_change"],
        "response: log10 p, largest relative difference": response["log10_p"],
    }


# ---------------------------------------------------------------------------

def summarize(obj, of_clusters, response, verbose=True) -> dict:
    """The tables the walkthrough shows."""
    meta = obj.meta_data
    names = name_clusters(meta["clusters_cca"], meta[CELLTYPE])
    board = pd.DataFrame([{
        "step": label,
        "clusters": int(meta[f"clusters_{name}"].nunique()),
        "ARI with the cell types": round(cluster_ari(meta[f"clusters_{name}"], meta[CELLTYPE]), 4),
        "samples mixed (0-1)": round(batch_entropy(meta[f"clusters_{name}"], meta[BATCH]), 4),
    } for name, label in (("pca", "before integration"), ("cca", "after integration"))])
    top = {c: list(t.nlargest(5, "avg_log2FC")["gene"]) for c, t in
           of_clusters[(of_clusters["p_val_adj"] < 0.01) & (of_clusters["pct.1"] > 0.25)]
           .groupby("cluster", observed=True, sort=False)}
    if verbose:
        section("Clusters before and after integration")
        print("    " + board.to_string(index=False).replace("\n", "\n    "))
        section("Top markers of each cluster (by fold change)")
        for c in sorted(top, key=int):
            print(f"  {c:>2}  {names[int(c)]:<14} {', '.join(top[c])}")
        mono = monocyte_cluster(obj)
        section(f"Response to interferon in cluster {mono} ({names[mono]})")
        print("    " + response.head(10).to_string().replace("\n", "\n    "))
    return {"scoreboard": board, "names": names, "top": top}


def run_full(data_dir=None, verbose=True, do_umap=False):
    """The whole route, its tables, and the comparison with Seurat when R has run."""
    started = time.time()
    if verbose:
        section("ifnb: raw counts of two samples")
    obj = load(data_dir)
    if verbose:
        sizes = obj.meta_data[BATCH].value_counts()
        print(f"  {len(obj.assays['RNA'].features())} genes, {len(obj.cell_names())} cells "
              f"({', '.join(f'{k} {v}' for k, v in sizes.items())})")
    normalize_and_integrate(obj)
    FIGURES.mkdir(exist_ok=True)
    obj.meta_data[["clusters_cca"]].rename(columns={"clusters_cca": "cluster"}).to_csv(
        FIGURES / "clusters.csv", index_label="cell")
    if do_umap:
        add_umaps(obj)
    of_clusters, response = markers(obj)
    summary = summarize(obj, of_clusters, response, verbose=verbose)
    summary["concordance"] = report_concordance(obj, of_clusters, response, verbose=verbose)
    summary["markers"], summary["response"] = of_clusters, response
    if verbose:
        print(f"\n  Total runtime: {time.time() - started:.0f} s")
    return obj, summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="ifnb: SCTransform by sample, integration, markers")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--report", action="store_true", help=REPORT_HELP)
    args = parser.parse_args(argv)
    _, summary = run_full(data_dir=args.data_dir)
    enforce_bands(BANDS, measure_bands(summary["concordance"]),
                  "Multi-sample SCTransform against its declared bands",
                  not_banded=NOT_BANDED, required=args.report)


if __name__ == "__main__":
    main()
