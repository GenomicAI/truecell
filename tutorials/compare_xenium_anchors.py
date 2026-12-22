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
import math
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tutorials.bands import Band, anchor_bands, enforce_bands, require_files
from tutorials.r_versions import check_r_versions

FIG = Path(__file__).parent / "figures_spatial"
HOW = ("Run `python tutorials/generate_spatial_plots.py` and then "
       "`Rscript tutorials/xenium_spatial_verify.R`.")

#: The published numbers, as ranges this script fails outside of.
BANDS = {
    **anchor_bands(41, "Counts are compared exactly, distances and log2 ratios to 1e-6, "
                   "relative, and log10 of the p-values to 1e-6."),
    "odds ratios, largest relative difference": Band(
        0, 1e-3, "truecell gives the sample odds ratio, and R's fisher.test the conditional "
        "maximum-likelihood one, which nearly meet at these counts: 3.9e-5 on both Seurats.",
        ".1e"),
    "clusters, truecell - R": Band(
        -3, 1, "18 to 20, where Seurat finds 20, over seeds 0-19 of find_clusters. The band "
        "leaves one more on each side.", ".0f"),
    "cells in the niche comparison": Band(
        36419, 36419, "Every cell left after QC, on both sides.", ".0f"),
    "cells whose niche counts differ": Band(
        0, 40, "13 on both Seurats: BuildNicheAssay searches neighbours with annoy, which "
        "misses one now and then, and truecell's search is exact.", ".0f"),
    "niches, adjusted Rand index": Band(
        0.99, 1, "0.9991 on both Seurats. k-means starts at random, so the six niches are "
        "compared as a partition.", ".4f"),
}


def rel(a, b):
    """The difference as a share of R's number. It has no floor: against 1, a small number
    would have an absolute tolerance, and OPC's p of 3e-33 could be 9e-7."""
    return 0.0 if a == b else abs(a - b) / abs(b) if b else math.inf


def log10_gap(p, q):
    """How many decades apart two p-values are, however small."""
    return 0.0 if p == q else abs(math.log10(p / q)) if p > 0 and q > 0 else math.inf


def report(need_niches: bool = False) -> dict[str, float]:
    """Print the comparison and return the numbers :data:`BANDS` judges."""
    require_files(FIG, ["anchors.json", "r_reference.json",
                        *(["py_niches.csv", "r_niches.csv"] if need_niches else [])], HOW)
    niches = all((FIG / f).exists() for f in ("py_niches.csv", "r_niches.csv"))
    check_r_versions(FIG, ["r_reference.json", *(["r_niches.csv"] if niches else [])])
    py = json.loads((FIG / "anchors.json").read_text())
    r = json.loads((FIG / "r_reference.json").read_text())
    rows = []

    def check(name, a, b, exact=False, gap=rel):
        ok = (a == b) if exact else (gap(float(a), float(b)) <= 1e-6)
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
          r["composition_chisq_p"], gap=log10_gap)
    for g in sorted(py["composition"]):
        check(f"comp[{g}].log2_ratio", py["composition"][g]["log2_ratio"],
              r["composition"][g]["log2_ratio"])
        check(f"comp[{g}].p", py["composition"][g]["p"],
              r["composition"][g]["p"], gap=log10_gap)
        check(f"comp[{g}].padj", py["composition"][g]["padj"],
              r["composition"][g]["padj"], gap=log10_gap)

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

    # Niches. Seurat searches neighbours with annoy, which misses one now and then, and
    # k-means starts at random, so the niches are compared as a partition (1 = the same).
    measured = {}
    if niches:
        a, b = (pd.read_csv(FIG / f, index_col=0, float_precision="round_trip")
                for f in ("py_niches.csv", "r_niches.csv"))
        both = a.index.intersection(b.index)
        # a cell type in one table only is a column of NaN in the other, and differs everywhere
        types = a.columns.union(b.columns)
        if one := sorted(a.columns.symmetric_difference(b.columns)):
            print(f"Niches: only one tool's table has {', '.join(one)}")
        a, b = a.loc[both].reindex(columns=types), b.loc[both].reindex(columns=types)
        same = int((a.drop(columns="niches") == b.drop(columns="niches")).all(axis=1).sum())
        ari = adjusted_rand_score(a["niches"], b["niches"])
        print(f"Niches: neighbourhood counts identical in {same:,} of {len(a):,} cells; "
              f"adjusted Rand index of the niches {ari:.4f}")
        measured = {"cells in the niche comparison": len(a),
                    "cells whose niche counts differ": len(a) - same,
                    "niches, adjusted Rand index": ari}
    differ = sum(v == "DIFF" for *_, v in rows)
    print("\n" + ("SOME ANCHORS DIFFER" if differ else "ALL DETERMINISTIC ANCHORS MATCH"))
    return {
        **measured,
        "anchors compared": len(rows),
        "anchors that differ": differ,
        "odds ratios, largest relative difference": max(
            abs(a - b) / b for a, b in odds.values()),
        "clusters, truecell - R": py["n_clusters"] - r["n_clusters"],
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--report", action="store_true",
                        help="need the niches too, whose two tables are not in the repository")
    args = parser.parse_args(argv)
    enforce_bands(BANDS, report(need_niches=args.report),
                  "The Xenium anchors against their declared bands", required=args.report)


if __name__ == "__main__":
    main()
