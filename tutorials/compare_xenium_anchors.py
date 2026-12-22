#!/usr/bin/env python
"""Compare truecell (Python) vs R Seurat deterministic anchors for the Xenium
spatial tutorial: print a MATCH/DIFF table and exit with an error when a number is
outside its band.

Reads both JSONs from tutorials/figures_spatial/:
  * anchors.json      — written by generate_spatial_plots.py
  * r_reference.json  — written by xenium_spatial_verify.R
and, for the niches, py_niches.csv and r_niches.csv, which the same two write.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tutorials.bands import Band, anchor_bands, enforce_bands, require_files
from tutorials.r_versions import check_r_versions

FIG = Path(__file__).parent / "figures_spatial"

#: The published numbers, as ranges this script fails outside of.
BANDS = {
    **anchor_bands(41, "Counts are compared exactly, distances to 1e-6 and p-values to 1e-4, "
                   "relative."),
    "odds ratios, largest relative difference": Band(
        0, 1e-3, "truecell gives the sample odds ratio, and R's fisher.test the conditional "
        "maximum-likelihood one, which nearly meet at these counts: 3.9e-5 on both Seurats.",
        ".1e"),
    "clusters, truecell - R": Band(
        -3, 1, "18 to 20, where Seurat finds 20, over seeds 0-19 of find_clusters. The band "
        "leaves one more on each side.", ".0f"),
    "niches, truecell - R": Band(
        0, 0, "Six are asked for, and k-means returns as many as it is asked for.", ".0f"),
}


def rel(a, b):
    return abs(a - b) / max(1.0, abs(b))


def report() -> dict[str, float]:
    """Print the comparison and return the numbers :data:`BANDS` judges."""
    require_files(FIG, ["anchors.json", "r_reference.json"],
                  "Run `python tutorials/generate_spatial_plots.py` and then "
                  "`Rscript tutorials/xenium_spatial_verify.R`.")
    check_r_versions(FIG, ["r_reference.json"])
    py = json.loads((FIG / "anchors.json").read_text())
    r = json.loads((FIG / "r_reference.json").read_text())
    rows = []

    def check(name, a, b, tol=1e-6, exact=False):
        ok = (a == b) if exact else (rel(float(a), float(b)) <= tol)
        rows.append((name, a, b, "MATCH" if ok else "DIFF"))

    check("n_cells_raw", py["n_cells_raw"], r["n_cells_raw"], exact=True)
    check("n_genes", py["n_genes"], r["n_genes"], exact=True)
    check("n_cells_qc", py["n_cells_qc"], r["n_cells_qc"], exact=True)
    for ct in sorted(set(py["celltype_counts"]) | set(r["celltype_counts"])):
        check(f"celltype[{ct}]", py["celltype_counts"].get(ct),
              r["celltype_counts"].get(ct), exact=True)
    check("n_focal", py["n_focal"], r["n_focal"], exact=True)
    check("focal_nn_median", py["focal_nn_median"], r["focal_nn_median"])
    check("focal_nn_mean", py["focal_nn_mean"], r["focal_nn_mean"])
    check("focal_local_density_mean", py["focal_local_density_mean"],
          r["focal_local_density_mean"])
    check("region_ymed", py["region_ymed"], r["region_ymed"])
    check("composition_chisq_p", py["composition_chisq_p"],
          r["composition_chisq_p"], tol=1e-4)
    for g in sorted(py["composition"]):
        check(f"comp[{g}].log2_ratio", py["composition"][g]["log2_ratio"],
              r["composition"][g]["log2_ratio"])
        check(f"comp[{g}].p", py["composition"][g]["p"],
              r["composition"][g]["p"], tol=1e-4)
        check(f"comp[{g}].padj", py["composition"][g]["padj"],
              r["composition"][g]["padj"], tol=1e-4)

    w = max(len(n) for n, *_ in rows)
    print(f"{'anchor':<{w}}  {'truecell':>16}  {'R Seurat':>16}  verdict")
    print("-" * (w + 44))
    for n, a, b, v in rows:
        fa = f"{a:.8g}" if isinstance(a, float) else str(a)
        fb = f"{b:.8g}" if isinstance(b, float) else str(b)
        print(f"{n:<{w}}  {fa:>16}  {fb:>16}  {v}")

    print("\nOdds-ratio (definitional difference: scipy sample OR vs R conditional MLE):")
    odds = {g: (py["composition"][g]["odds_ratio"], r["composition"][g]["odds_ratio"])
            for g in sorted(py["composition"])}
    for g, (a, b) in odds.items():
        print(f"  {g:<16} truecell={a:.4f}  R={b:.4f}")

    print("\nStructural (stochastic, so not matched one to one): "
          f"clusters truecell={py['n_clusters']} R={r['n_clusters']}; "
          f"niches truecell={py['n_niches']} R={r['n_niches']}")
    differ = sum(v == "DIFF" for *_, v in rows)
    print("\n" + ("SOME ANCHORS DIFFER" if differ else "ALL DETERMINISTIC ANCHORS MATCH"))
    return {
        "anchors compared": len(rows),
        "anchors that differ": differ,
        "odds ratios, largest relative difference": max(
            abs(a - b) / b for a, b in odds.values()),
        "clusters, truecell - R": py["n_clusters"] - r["n_clusters"],
        "niches, truecell - R": py["n_niches"] - r["n_niches"],
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--report", action="store_true",
                        help="what this script does without it too")
    parser.parse_args(argv)
    enforce_bands(BANDS, report(), "The Xenium anchors against their declared bands")


if __name__ == "__main__":
    main()
