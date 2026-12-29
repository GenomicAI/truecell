"""Map cells onto a reference integrated from several SCTransformed technologies.

The dataset is ``panc8``: human pancreatic islet cells measured with five technologies. Three of
them (CEL-seq, CEL-seq2 and Fluidigm C1, 3,927 cells) become one integrated reference with
their published cell types. A fourth, SMART-seq2 (2,394 cells), is held out and mapped onto it.
Its published cell types are never shown to the transfer, so they score it.

The route, one call for each step:

1. :func:`truecell.sctransform` on each technology,
2. :func:`truecell.select_integration_features` and :func:`truecell.prep_sct_integration`,
3. :func:`truecell.find_integration_anchors` with ``normalization_method="SCT"``,
4. :func:`truecell.integrate_data` and :func:`truecell.run_pca`: the reference,
5. :func:`truecell.find_transfer_anchors` with ``normalization_method="SCT"`` and
   ``reference_reduction="pca"``, then :func:`truecell.transfer_data`: the query's labels.

``panc8_reference_mapping_tutorial.py`` maps the same query onto CEL-seq2 alone, after
log-normalisation. The walkthrough is ``sct_reference_vignette.md``.

Comparison with Seurat
----------------------
``panc8_sct_reference_verify.R`` runs the same route from the same raw counts. Nothing is
handed over in either direction.

Usage
-----
    Rscript tutorials/export_seuratdata.R panc8              # first run only
    python  tutorials/panc8_sct_reference_tutorial.py
    Rscript tutorials/panc8_sct_reference_verify.R
    python  tutorials/panc8_sct_reference_tutorial.py --report
    python  tutorials/generate_sct_reference_plots.py

References
----------
Stuart T, Butler A, Hoffman P, et al. (2019) **Comprehensive integration of single-cell data.**
Cell 177, 1888-1902. https://doi.org/10.1016/j.cell.2019.05.031

Choudhary S, Satija R (2022) **Comparison and evaluation of statistical error models for
scRNA-seq.** Genome Biology 23, 27. https://doi.org/10.1186/s13059-021-02584-9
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
from truecell.datasets import panc8
from tutorials.bands import REPORT_HELP, Band, enforce_bands, in_both
from tutorials.panc8_reference_mapping_tutorial import (CELLTYPE, TECH, per_class_recall,
                                                        transfer_accuracy)
from tutorials.r_versions import check_r_versions

FIGURES = Path(__file__).parent / "figures_sct_reference"
REFERENCE_TECHS = ("celseq", "celseq2", "fluidigmc1")
QUERY_TECH = "smartseq2"
N_GENES = 3000
N_PCS = 30
R_FILES = ("r_genes.txt", "r_reference_pca.csv", "r_query_pca.csv", "r_calls.csv", "r_numbers.csv")

#: The Seurat this tutorial was checked against.
SEURATS = ("6.0.1",)
_FIVE = ("The models differ on five of the 2,000 genes that Fluidigm C1's is fitted on "
         "(docs/fidelity.md). ")
#: The published numbers, as ranges ``--report`` fails outside of.
BANDS = {
    "cells compared": Band(2394, 2394, "Every query cell, with a label and a score in both.",
                           ".0f"),
    "integration genes in both, of 3,000": Band(
        2965, 3000, _FIVE + "2,977, and all 3,000 with those five fits made equal.", ".0f"),
    "integration anchors, truecell - R": Band(
        -40, 40, _FIVE + "7,925 against 7,932, and none apart with those fits made equal.", ".0f"),
    "reference PCA, smallest correlation": Band(
        0.99, 1, _FIVE + "0.9958 on the worst of 30 components.", ".4f"),
    "transfer anchors, truecell - R": Band(-12, 12, _FIVE + "2,354 against 2,356.", ".0f"),
    "query PCA, smallest correlation": Band(
        0.99, 1, _FIVE + "0.9944 on the worst of 30 components.", ".4f"),
    "cells labelled the same": Band(
        0.997, 1, _FIVE + "2,391 of 2,394. The floor allows four more.", ".4f"),
    "accuracy, truecell - R": Band(-0.002, 0.002, _FIVE + "One cell, 4e-4.", ".1e"),
    "prediction score, mean difference": Band(0, 4e-3, _FIVE + "1.9e-3.", ".1e"),
    "least variance in the reference's model, relative difference": Band(
        0, 1e-6, "(Median non-zero count / 5) squared, of CEL-seq2: 0.1613.", ".1e"),
}
#: Printed and not judged.
NOT_BANDED = {
    "recall by cell type": "truecell's alone, and six of the thirteen types have 21 cells or "
    "fewer; the labels are compared with Seurat's cell by cell.",
}


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# ---------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------

def load(data_dir=None) -> dict:
    """One object of raw counts for each technology used."""
    counts, genes, cells, meta = panc8(data_dir=data_dir)
    full = truecell.create_truecell_object(
        counts, assay="RNA", min_cells=3, min_features=0, project="panc8",
        feature_names=list(genes), cell_names=list(cells), meta_data=meta[[TECH, CELLTYPE]])
    tech = full.meta_data[TECH].astype(str)
    return {t: full.subset(cells=list(tech.index[tech == t]))
            for t in (*REFERENCE_TECHS, QUERY_TECH)}


def build_reference(objects: list):
    """SCTransform on each object, then one integrated object with its PCA."""
    for obj in objects:
        truecell.sctransform(obj)
    genes = truecell.select_integration_features(objects, nfeatures=N_GENES)
    ready = truecell.prep_sct_integration(objects, anchor_features=genes)
    anchors = truecell.find_integration_anchors(ready, genes, dims=N_PCS,
                                                normalization_method="SCT")
    reference = truecell.integrate_data(anchors)
    truecell.run_pca(reference, n_pcs=N_PCS)
    return reference, anchors


def map_cells(reference, query):
    """The query's cell types, borrowed from the reference. The query is raw counts."""
    anchors = truecell.find_transfer_anchors(reference, query, normalization_method="SCT",
                                             reference_reduction="pca", dims=N_PCS)
    predictions = truecell.transfer_data(anchors, CELLTYPE)
    return anchors, predictions.loc[query.cell_names()]


# ---------------------------------------------------------------------------
# The comparison with Seurat
# ---------------------------------------------------------------------------

def smallest_correlation(ours: np.ndarray, theirs: np.ndarray) -> float:
    """The worst column's correlation. A component's sign is arbitrary."""
    return float(min(1, np.min([abs(np.corrcoef(a, b)[0, 1])
                                for a, b in zip(ours.T, theirs.T)])))


def report_concordance(reference, query, integration, transfer, predictions, figures=None,
                       verbose=True) -> dict | None:
    """Compare the run with Seurat's, or say how to make Seurat's."""
    folder = Path(figures) if figures else FIGURES
    if not all((folder / name).exists() for name in R_FILES):
        if verbose:
            print("\n  [comparison] run `Rscript tutorials/panc8_sct_reference_verify.R`, then "
                  "this script with --report, to compare with Seurat.")
        return None
    versions = check_r_versions(folder, R_FILES, verbose=verbose, seurats=SEURATS)

    def read(name, index):
        return pd.read_csv(folder / name, index_col=index, float_precision="round_trip")

    cells = query.cell_names()
    calls = read("r_calls.csv", "cell").reindex(cells)
    numbers = read("r_numbers.csv", "number")["value"]
    genes = (folder / "r_genes.txt").read_text().split()
    truth = query.meta_data[CELLTYPE].to_numpy().astype(str)
    ours, theirs = predictions["predicted.id"], calls["predicted"]
    pca = reference.reductions["pca"]
    r_pca = read("r_reference_pca.csv", "cell").loc[pca.cells()].to_numpy()
    model, = reference.assays["integrated"].misc["SCTModel.list"].values()
    out = {
        "seurat": versions["Seurat"],
        "cells": in_both(ours, theirs, predictions["prediction.score.max"], calls["score"]),
        "genes": len(set(genes) & set(integration.anchor_features)),
        "integration_anchors": len(integration.anchors),
        "r_integration_anchors": int(numbers["integration_anchors"]),
        "transfer_anchors": len(transfer.anchors),
        "r_transfer_anchors": int(numbers["transfer_anchors"]),
        "reference_pca": smallest_correlation(pca.cell_embeddings, r_pca),
        "query_pca": smallest_correlation(
            transfer.query_embedding, read("r_query_pca.csv", "cell").loc[cells].to_numpy()),
        "labels": float(np.mean(ours.to_numpy() == theirs.to_numpy())),
        "score": float(np.nanmean(np.abs(predictions["prediction.score.max"] - calls["score"]))),
        "accuracy": transfer_accuracy(ours.to_numpy(), truth),
        "r_accuracy": transfer_accuracy(theirs.to_numpy().astype(str), truth),
        "model_floor": abs(model["min_variance"] / numbers["model_floor"] - 1),
    }
    if verbose:
        section("truecell and Seurat, both from the raw counts")
        print(f"  integration genes in both         {out['genes']} of {len(genes)}")
        print(f"  integration anchors               {out['integration_anchors']} and "
              f"{out['r_integration_anchors']}")
        print(f"  reference PCA, smallest correlation {out['reference_pca']:.6f}")
        print(f"  transfer anchors                  {out['transfer_anchors']} and "
              f"{out['r_transfer_anchors']}")
        print(f"  query PCA, smallest correlation   {out['query_pca']:.6f}")
        print(f"  cells labelled the same           {out['labels']:.4f} "
              f"({round(out['labels'] * len(cells))} of {len(cells)})")
        print(f"  prediction score, mean difference {out['score']:.1e}")
        print(f"  accuracy                          {out['accuracy']:.4f} and "
              f"{out['r_accuracy']:.4f}")
        print(f"  least variance: {model['min_variance']:.4f} in the reference's model, "
              f"{numbers['query_floor']:.4f} for the query")
    return out


def measure_bands(concordance) -> dict[str, float]:
    """The numbers :data:`BANDS` judges."""
    if not concordance:
        return {}
    c = concordance
    return {
        "cells compared": c["cells"],
        "integration genes in both, of 3,000": c["genes"],
        "integration anchors, truecell - R": c["integration_anchors"] - c["r_integration_anchors"],
        "reference PCA, smallest correlation": c["reference_pca"],
        "transfer anchors, truecell - R": c["transfer_anchors"] - c["r_transfer_anchors"],
        "query PCA, smallest correlation": c["query_pca"],
        "cells labelled the same": c["labels"],
        "accuracy, truecell - R": c["accuracy"] - c["r_accuracy"],
        "prediction score, mean difference": c["score"],
        "least variance in the reference's model, relative difference": c["model_floor"],
    }


# ---------------------------------------------------------------------------

def run_full(data_dir=None, verbose=True, do_umap=False):
    """The whole route, its tables, and the comparison with Seurat when R has run."""
    started = time.time()
    objects = load(data_dir)
    query = objects.pop(QUERY_TECH)
    if verbose:
        section("panc8: raw counts of four technologies")
        for name, obj in (*objects.items(), (QUERY_TECH, query)):
            print(f"  {name:<11} {len(obj.cell_names()):>5} cells, "
                  f"{obj.meta_data['nCount_RNA'].median():>11,.0f} counts in the median cell"
                  f"{'  (the query)' if obj is query else ''}")
    reference, integration = build_reference(list(objects.values()))
    transfer, predictions = map_cells(reference, query)
    if do_umap:                                    # the query drawn in the reference's UMAP
        truecell.run_umap(reference, dims=range(N_PCS))
        truecell.map_query(transfer)
        query.meta_data["predicted.id"] = predictions["predicted.id"]
    truth = query.meta_data[CELLTYPE].to_numpy().astype(str)
    labels = predictions["predicted.id"].to_numpy()
    score = predictions["prediction.score.max"].to_numpy(float)
    sure = score >= 0.5
    summary = {
        "accuracy": transfer_accuracy(labels, truth),
        "per_class": per_class_recall(labels, truth),
        "mean_score_right": float(score[labels == truth].mean()),
        "mean_score_wrong": float(score[labels != truth].mean()),
        "share_sure": float(sure.mean()),
        "accuracy_sure": transfer_accuracy(labels[sure], truth[sure]),
        "predictions": predictions,
    }
    if verbose:
        section("The query's cell types, against the published ones")
        print(f"  accuracy {summary['accuracy']:.4f}; mean score {summary['mean_score_right']:.3f} "
              f"when right, {summary['mean_score_wrong']:.3f} when wrong")
        print(f"  score of 0.5 or more: {summary['share_sure']:.1%} of the cells, accuracy "
              f"{summary['accuracy_sure']:.4f}")
        print("    " + summary["per_class"].to_string(index=False).replace("\n", "\n    "))
    summary["concordance"] = report_concordance(reference, query, integration, transfer,
                                                predictions, verbose=verbose)
    summary["query"] = query
    if verbose:
        print(f"\n  Total runtime: {time.time() - started:.0f} s")
    return reference, summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="panc8: mapping onto an SCT-integrated reference")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--report", action="store_true", help=REPORT_HELP)
    args = parser.parse_args(argv)
    _, summary = run_full(data_dir=args.data_dir)
    enforce_bands(BANDS, measure_bands(summary["concordance"]),
                  "Mapping onto an SCT-integrated reference against its declared bands",
                  not_banded=NOT_BANDED, required=args.report)


if __name__ == "__main__":
    main()
