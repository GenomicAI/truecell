"""Cell-cycle & module scoring tutorial — Truecell vs R Seurat on THP-1.

A Python port of Seurat's [cell-cycle vignette](https://satijalab.org/seurat/articles/cell_cycle_vignette)
and `AddModuleScore`, run on the THP-1 ECCITE-seq dataset (**GSE153056**,
Papalexi et al. 2021). THP-1 is a proliferating monocytic-leukemia line, so —
unlike the resting PBMCs of the earlier tutorials — it carries substantial S and
G2/M populations, which is what makes cell-cycle scoring a meaningful test rather
than "everything is G1". (We reuse the Mixscape tutorial's counts; the
perturbation labels are irrelevant here — only the raw RNA matters.)

The task these two functions solve: **score a gene program per cell against a
matched control set**, so the score reflects the program and not a cell's overall
depth or the genes' baseline abundance.

  * :func:`truecell.add_module_score` ↔ ``AddModuleScore`` — the general primitive:
    a program's score is its genes' mean expression minus the mean of control
    genes drawn from the *same average-expression bins*, so highly- and
    lowly-expressed programs are put on the same footing.
  * :func:`truecell.cell_cycle_scoring` ↔ ``CellCycleScoring`` — module scoring
    applied to the Tirosh 2016 S and G2/M gene sets (Seurat's
    ``cc.genes.updated.2019``), then a discrete ``Phase`` per cell: ``G1`` when
    both scores are below 0, else whichever of S / G2M is larger.

Why this tutorial exists
------------------------
``add_module_score`` / ``cell_cycle_scoring`` landed with only synthetic
fixtures. This is the first time they meet a real dataset with a Seurat
reference. The wrinkle worth stating up front: both functions **sample control
genes at random** (binned by expression), and NumPy's RNG is not R's — so on
identical counts and identical gene lists the per-cell *scores* will not be
byte-identical. They will, however, correlate extremely tightly (the algorithm is
the same; only the control draw differs), and the discrete ``Phase`` — a
thresholding of those scores — is robust to the small score wobble. So the
comparison targets are **per-cell Phase concordance** and **score correlation**,
not exact score equality — the same "faithful port, RNG-driven residual" story as
``clara`` (hashing) and the KDE step (MULTI-seq).

Note on the data and the R comparison
-------------------------------------
Both tools read the *same* GEO counts the Mixscape tutorial caches, and — to rule
out gene-list drift as a source of divergence — the Python run writes the exact
S / G2M / module gene symbols it resolved against the assay to
``figures_cellcycle/*.txt``. The R script builds its S and G2M lists from
Seurat's own ``cc.genes.updated.2019`` and stops unless they are those, and it
reads the module list back. So the only thing
left to differ is the control-gene RNG. The dataset also ships Papalexi's own
published ``Phase`` (from their Seurat run); we keep it as ``published_Phase`` for
a bonus external sanity check, but the controlled comparison is truecell vs a fresh
R ``CellCycleScoring`` on identical input.

Usage
-----
    python tutorials/thp1_cellcycle_tutorial.py    # downloads ~66 MB (shared with Mixscape), writes gene lists

Then, for the side-by-side numbers and figures:

    Rscript tutorials/thp1_cellcycle_verify.R
    python  tutorials/thp1_cellcycle_tutorial.py    # re-run: prints the R-vs-Python concordance
    python  tutorials/generate_cellcycle_plots.py

References
----------
Tirosh I, Izar B, Prakadan SM, et al. (2016) **Dissecting the multicellular
ecosystem of metastatic melanoma by single-cell RNA-seq.** Science 352, 189-196.
https://doi.org/10.1126/science.aad0501

Papalexi E, Mimitou EP, Butler AW, et al. (2021) **Characterizing the molecular
regulation of inhibitory immune checkpoints with multimodal single-cell
screens.** Nature Genetics 53, 322-331. https://doi.org/10.1038/s41588-021-00778-2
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

from truecell.datasets import thp1_eccite
from truecell.truecell import create_truecell_object
from truecell.preprocessing import normalize_data
from truecell.module_score import add_module_score, cell_cycle_scoring, CC_GENES
from tutorials.bands import REPORT_HELP, Band, compared, enforce_bands, in_both
from tutorials.r_versions import check_r_versions

FIGURES = Path(__file__).parent / "figures_cellcycle"

# The columns cell_cycle_scoring writes, and the discrete phases.
PHASE_COL = "Phase"
S_COL = "S.Score"
G2M_COL = "G2M.Score"
PHASES = ("G1", "S", "G2M")

# A compact interferon-stimulated-gene program to demonstrate the general
# add_module_score primitive on something other than the cell cycle. Apt for
# THP-1, whose ECCITE-seq screen targets interferon-γ regulators.
IFN_PROGRAM = [
    "STAT1", "IRF1", "GBP1", "GBP2", "GBP4", "GBP5", "ISG15", "IFI6", "IFIT1",
    "IFIT3", "MX1", "OAS1", "OASL", "IFI44", "IFI44L", "IFITM1", "IFITM3",
    "PSMB8", "PSMB9", "TAP1", "B2M", "WARS", "UBE2L6", "IRF7", "STAT2",
]
IFN_NAME = "IFN.Response"

#: The same interferon program scored in the deterministic regime (``nbin=1``,
#: ``ctrl`` = the whole pool), where the control set is forced and the two tools
#: must agree on the number rather than merely correlate.
EXACT_NAME = "IFN.Exact"

#: Prefix for the three-programs-in-one-call check. `add_module_score` appends a
#: 1-based index per program, as `AddModuleScore` does, so this yields
#: ``Multi1`` (S), ``Multi2`` (G2M), ``Multi3`` (IFN) — and the *order* is the
#: part worth pinning, since nothing but position identifies which is which.
MULTI_NAME = "Multi"

#: Summation-order slack for the deterministic regime. Two seeds of the same
#: forced control set differ by 6.2e-15 in R and 3.6e-15 in truecell — floating
#: point associativity over ~13k genes, not disagreement. Bounded well below the
#: 1.8e-1 that separates two seeds at ctrl = 8, so a genuine binning defect
#: cannot hide under it.
EXACT_TOLERANCE = 1e-11


def _moves(floor: float, measured: str, seurat: str) -> Band:
    return Band(floor, 1, "The control genes are drawn at random and each tool has its own "
                f"generator. Over seeds 0-30 of truecell, against Seurat's seed 1: {measured}. "
                f"Seurat's own seeds 2-21 against its seed 1: {seurat}.", ".4f")


#: The published numbers, as ranges ``--report`` fails outside of. Seurat 5.5.1 and 6.0.1
#: write the same scores. truecell is as far from Seurat as Seurat is from itself.
BANDS = {
    "cells compared": compared(20729, "Every cell, with a phase and every score in both"),
    "cells in the same phase": _moves(0.95, "0.9562-0.9599", "0.9558-0.9610"),
    "S score, Pearson": _moves(0.996, "0.9972-0.9975", "0.9971-0.9975"),
    "S score, Spearman": _moves(0.970, "0.9745-0.9777", "0.9736-0.9771"),
    "G2M score, Pearson": _moves(0.998, "0.9990-0.9991", "0.9989-0.9991"),
    "G2M score, Spearman": _moves(0.970, "0.9745-0.9781", "0.9753-0.9783"),
    "interferon score, Pearson": _moves(0.999, "0.9995-0.9996", "0.9995-0.9996"),
    "interferon score, Spearman": _moves(0.998, "0.9991-0.9993", "0.9992-0.9994"),
    "three programs at once, S, Pearson": _moves(0.996, "0.9969-0.9973", "0.9970-0.9972"),
    "three programs at once, G2M, Pearson": _moves(0.998, "0.9989-0.9990", "0.9988-0.9990"),
    "three programs at once, interferon, Pearson": _moves(
        0.997, "0.9981-0.9987", "0.9982-0.9987"),
    "three programs at once, columns in order": Band(
        1, 1, "Each column is its own program's: a swap leaves the correlations high."),
    "score with every gene a control, largest difference": Band(
        0, EXACT_TOLERANCE, "No draw is left, only the order of summation: 6.7e-15 against "
        "both Seurats. See EXACT_TOLERANCE.", ".1e"),
}


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested without network in tests/test_cellcycle_tutorial.py)
# ---------------------------------------------------------------------------

def phase_concordance(a, b) -> float:
    """Fraction of cells assigned the same discrete phase by two tools.

    The headline cell-cycle metric — like Mixscape's class concordance, it is a
    per-cell agreement over a discretised call, robust to the small score wobble
    the control-gene RNG introduces. Order-sensitive.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("both phase vectors must be the same non-zero length")
    return float(np.mean(a == b))


def score_correlation(a, b) -> dict:
    """Pearson and Spearman correlation between two per-cell score vectors.

    Because both tools compute the *same* module-score algorithm and differ only
    in the random control set, the continuous scores should correlate almost
    perfectly even though they are not identical — this is the number that shows
    the port is faithful. Returns ``{"pearson": .., "spearman": ..}``.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("both score vectors must be the same non-zero length")
    from scipy.stats import pearsonr, spearmanr

    return {
        "pearson": float(pearsonr(a, b)[0]),
        "spearman": float(spearmanr(a, b)[0]),
    }


def phase_distribution(phases) -> pd.DataFrame:
    """Per-phase cell count and fraction, ordered G1 → S → G2M.

    A partition-only summary (needs just the phase labels), so R and Python are
    compared on identical terms. Phases absent from the data still appear, at 0.
    """
    phases = np.asarray(phases).astype(str)
    n = len(phases)
    rows = []
    for p in PHASES:
        c = int((phases == p).sum())
        rows.append({"phase": p, "n": c, "fraction": (c / n) if n else float("nan")})
    return pd.DataFrame(rows, columns=["phase", "n", "fraction"])


def build_scoreboard(rows: list[dict]) -> pd.DataFrame:
    """Assemble per-comparison score metrics into a tidy, ordered table."""
    cols = ["metric", "pearson", "spearman", "concordance"]
    df = pd.DataFrame(rows)
    return df[[c for c in cols if c in df.columns]]


def resolved_genes(obj, genes, assay: str = "RNA") -> list[str]:
    """The subset of ``genes`` actually present in the assay (order preserved).

    Both cell_cycle_scoring and add_module_score drop program genes the assay
    lacks, with a warning naming them; writing out exactly what survived lets
    the R run score the identical gene set, so the comparison isolates the
    control-gene RNG.
    """
    present = set(obj.assays[assay].features())
    return [g for g in genes if g in present]


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def load_thp1_object(data_dir=None, min_cells=3):
    """Load the THP-1 RNA counts and build the object, preserving the published phase.

    Reads the same GEO cache the Mixscape tutorial downloads. The dataset ships
    Papalexi's own ``Phase`` / ``S.Score`` / ``G2M.Score``; those column names
    would collide with what :func:`cell_cycle_scoring` writes, so they are kept
    under a ``published_`` prefix for the bonus external comparison.
    """
    rna_mat, rna_genes, _adt, _adt_names, meta, cells = thp1_eccite(data_dir=data_dir)
    keep = pd.DataFrame(index=list(cells))
    for col, out in ((PHASE_COL, "published_Phase"),
                     (S_COL, "published_S.Score"),
                     (G2M_COL, "published_G2M.Score")):
        if col in meta.columns:
            keep[out] = meta.loc[cells, col].to_numpy()
    obj = create_truecell_object(
        counts=rna_mat, assay="RNA", min_cells=min_cells, min_features=0,
        project="thp1_cellcycle", feature_names=list(rna_genes),
        cell_names=list(cells), meta_data=keep,
    )
    return obj


def run_scoring(obj, seed=1):
    """Normalize, then score the cell cycle and the interferon program.

    ``NormalizeData`` → :func:`cell_cycle_scoring` (S.Score / G2M.Score / Phase) →
    :func:`add_module_score` for the IFN program. Writes the exact resolved gene
    lists to ``figures_cellcycle/`` for the R reference. Returns the resolved
    ``(s_genes, g2m_genes, ifn_genes)``.
    """
    normalize_data(obj, assay="RNA")

    s_genes = resolved_genes(obj, CC_GENES["s_genes"])
    g2m_genes = resolved_genes(obj, CC_GENES["g2m_genes"])
    ifn_genes = resolved_genes(obj, IFN_PROGRAM)

    cell_cycle_scoring(obj, s_features=s_genes, g2m_features=g2m_genes, seed=seed)
    add_module_score(obj, features={IFN_NAME: ifn_genes}, seed=seed)

    # The same program with the RNG taken out — see the note in the R script.
    # `nbin=1` puts every gene in one bin and `ctrl=pool` draws all of it, so the
    # control set is forced and only its summation order is random. That turns a
    # correlation into an equality: this is the one comparison here that tests
    # the *algorithm* rather than the algorithm plus two different RNGs.
    n_features = len(obj.assays["RNA"].features())
    add_module_score(obj, features={EXACT_NAME: ifn_genes},
                     nbin=1, ctrl=n_features, seed=seed)

    # Three programs in one call, at non-default nbin/ctrl. Both the multi-program
    # path and any setting other than (24, 100) were previously unexercised.
    add_module_score(obj, features=[s_genes, g2m_genes, ifn_genes],
                     name=MULTI_NAME, nbin=12, ctrl=40, seed=seed)

    FIGURES.mkdir(exist_ok=True)
    (FIGURES / "s_genes.txt").write_text("\n".join(s_genes) + "\n")
    (FIGURES / "g2m_genes.txt").write_text("\n".join(g2m_genes) + "\n")
    (FIGURES / "ifn_genes.txt").write_text("\n".join(ifn_genes) + "\n")
    return s_genes, g2m_genes, ifn_genes


def summarize(obj, verbose=True) -> dict:
    """Summarise the Python-side scoring: phase distribution + published agreement."""
    phase = np.asarray(obj.meta_data[PHASE_COL]).astype(str)
    dist = phase_distribution(phase)

    out = {
        "n_cells": int(len(obj.cell_names())),
        "phase_distribution": dist,
        "mean_S": float(np.mean(obj.meta_data[S_COL])),
        "mean_G2M": float(np.mean(obj.meta_data[G2M_COL])),
    }
    # Bonus: agreement with Papalexi's published phase, if it came through.
    if "published_Phase" in obj.meta_data.columns:
        pub = np.asarray(obj.meta_data["published_Phase"]).astype(str)
        out["published_concordance"] = phase_concordance(phase, pub)

    if not verbose:
        return out

    section("Cell-cycle phase distribution (THP-1, a proliferating line)")
    print("    " + dist.to_string(index=False).replace("\n", "\n    "))
    if "published_concordance" in out:
        print(f"\n  Phase vs Papalexi's published call: "
              f"{out['published_concordance']:.4f} "
              f"(context — their pipeline, not a controlled comparison).")
    return out


def report_concordance(obj, r_calls_path=None, verbose=True) -> dict | None:
    """Compare Python vs R scoring, if ``thp1_cellcycle_verify.R`` has run.

    Reads ``figures_cellcycle/r_calls.csv`` (R's Phase + S.Score + G2M.Score +
    IFN score per cell) and reports per-cell Phase concordance and the score
    correlations. Returns ``None`` (with a hint) when the R calls are absent.
    """
    path = Path(r_calls_path) if r_calls_path else FIGURES / "r_calls.csv"
    if not path.exists():
        if verbose:
            print(f"\n  [concordance] {path.name} not found — run "
                  "`Rscript tutorials/thp1_cellcycle_verify.R` first.")
        return None

    check_r_versions(path.parent, [path.name], verbose=verbose)
    r = pd.read_csv(path, float_precision="round_trip").set_index("cell")
    cells = obj.cell_names()
    r = r.reindex(cells)
    meta = obj.meta_data

    out = {
        "phase_concordance": phase_concordance(
            np.asarray(meta[PHASE_COL]).astype(str),
            r["R_Phase"].astype(str).to_numpy()),
        "s_score": score_correlation(meta[S_COL].to_numpy(), r["R_S_Score"].to_numpy()),
        "g2m_score": score_correlation(meta[G2M_COL].to_numpy(), r["R_G2M_Score"].to_numpy()),
        "ifn_score": score_correlation(meta[IFN_NAME].to_numpy(), r["R_IFN"].to_numpy()),
    }

    pairs = {"R_Phase": PHASE_COL, "R_S_Score": S_COL, "R_G2M_Score": G2M_COL,
             "R_IFN": IFN_NAME, "R_IFN_exact": EXACT_NAME,
             **{f"R_Multi{i}": f"{MULTI_NAME}{i}" for i in (1, 2, 3)}}
    out["n_compared"] = in_both(
        *(side[c] for ours, theirs in ((c, k) for k, c in pairs.items())
          if ours in meta.columns and theirs in r.columns
          for side, c in ((meta, ours), (r, theirs))))

    # The deterministic regime, compared as an equality rather than a correlation.
    if "R_IFN_exact" in r.columns and EXACT_NAME in meta.columns:
        diff = np.abs(meta[EXACT_NAME].to_numpy() - r["R_IFN_exact"].to_numpy())
        out["exact"] = {
            "max_abs_diff": float(np.max(diff)),
            "within_tolerance": bool(np.max(diff) <= EXACT_TOLERANCE),
            "n_cells": int(np.isfinite(diff).sum()),
        }

    # Three programs from one call. Compared per position, because position is
    # the only thing identifying which program a column holds — a transposition
    # here would leave every correlation high and every label wrong.
    multi = [f"{MULTI_NAME}{i}" for i in (1, 2, 3)]
    if all(c in meta.columns for c in multi) and "R_Multi1" in r.columns:
        out["multi"] = {
            col: score_correlation(meta[col].to_numpy(),
                                   r[f"R_Multi{i}"].to_numpy())
            for i, col in enumerate(multi, start=1)
        }
        # Guard against the transposition the per-position check would otherwise
        # miss if two programs happened to score alike: each Python column must
        # correlate with its own R column better than with either other one.
        out["multi_not_transposed"] = all(
            out["multi"][multi[i]]["pearson"] >= max(
                score_correlation(meta[multi[i]].to_numpy(),
                                  r[f"R_Multi{j + 1}"].to_numpy())["pearson"]
                for j in range(3) if j != i)
            for i in range(3))

    if verbose:
        section("R-vs-Python concordance (shared counts & gene lists)")
        board = build_scoreboard([
            {"metric": "S.Score", "pearson": round(out["s_score"]["pearson"], 4),
             "spearman": round(out["s_score"]["spearman"], 4)},
            {"metric": "G2M.Score", "pearson": round(out["g2m_score"]["pearson"], 4),
             "spearman": round(out["g2m_score"]["spearman"], 4)},
            {"metric": IFN_NAME, "pearson": round(out["ifn_score"]["pearson"], 4),
             "spearman": round(out["ifn_score"]["spearman"], 4)},
        ])
        print("    " + board.to_string(index=False).replace("\n", "\n    "))
        print(f"\n  Per-cell Phase concordance: {out['phase_concordance']:.4f} "
              f"({int(out['phase_concordance'] * len(cells))}/{len(cells)} cells).")
        print("  pearson/spearman: score agreement — high despite the control-gene")
        print("                    RNG differing between NumPy and R (scores are not")
        print("                    expected to be identical, only to track).")

        if "multi" in out:
            print(f"\n  Three programs from one call (nbin=12, ctrl=40) — "
                  f"non-default settings and the multi-program path:")
            for i, col in enumerate([f"{MULTI_NAME}{k}" for k in (1, 2, 3)], 1):
                print(f"    {col} (program {i}): pearson "
                      f"{out['multi'][col]['pearson']:.4f}")
            print(f"    column order preserved: {out['multi_not_transposed']}")

        if "exact" in out:
            print(f"\n  With the RNG removed (nbin=1, ctrl=pool — the control set "
                  f"is forced,\n  so only summation order varies): max |Δ| = "
                  f"{out['exact']['max_abs_diff']:.3e} over "
                  f"{out['exact']['n_cells']} cells")
            print(f"  within {EXACT_TOLERANCE:.0e}: {out['exact']['within_tolerance']}")
            print("  This is the one line here that tests the algorithm rather than")
            print("  the algorithm plus two different random number generators.")
    return out


def measure_bands(concordance) -> dict[str, float]:
    """The numbers :data:`BANDS` judges, from :func:`report_concordance`."""
    c = concordance or {}
    out = {}
    if "n_compared" in c:
        out["cells compared"] = c["n_compared"]
    if "phase_concordance" in c:
        out["cells in the same phase"] = c["phase_concordance"]
    for key, name in (("s_score", "S"), ("g2m_score", "G2M"), ("ifn_score", "interferon")):
        if key in c:
            out[f"{name} score, Pearson"] = c[key]["pearson"]
            out[f"{name} score, Spearman"] = c[key]["spearman"]
    for i, name in enumerate(("S", "G2M", "interferon"), start=1):
        if "multi" in c:
            out[f"three programs at once, {name}, Pearson"] = (
                c["multi"][f"{MULTI_NAME}{i}"]["pearson"])
    if "multi_not_transposed" in c:
        out["three programs at once, columns in order"] = c["multi_not_transposed"]
    if "exact" in c:
        out["score with every gene a control, largest difference"] = c["exact"]["max_abs_diff"]
    return out


def run_full(data_dir=None, verbose=True, seed=1):
    """Load, normalize, score cell cycle + IFN module, summarize, compare to R."""
    t0 = time.time()
    if verbose:
        section("Loading THP-1 ECCITE-seq RNA (cell-cycle & module scoring)")
    obj = load_thp1_object(data_dir=data_dir)
    if verbose:
        print(f"  {len(obj.assays['RNA'].features())} genes x "
              f"{len(obj.cell_names())} cells")

    t1 = time.time()
    s_genes, g2m_genes, ifn_genes = run_scoring(obj, seed=seed)
    if verbose:
        print(f"  scored: {len(s_genes)} S + {len(g2m_genes)} G2M cell-cycle genes, "
              f"{len(ifn_genes)}-gene IFN program ({time.time() - t1:.1f}s)")
        print("  gene lists written to figures_cellcycle/ for the R reference")

    summary = summarize(obj, verbose=verbose)
    summary["concordance"] = report_concordance(obj, verbose=verbose)

    if verbose:
        section("Summary")
        print(f"  Total runtime: {time.time() - t0:.1f}s")
    return obj, summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="THP-1 cell-cycle & module-score tutorial")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--report", action="store_true", help=REPORT_HELP)
    args = parser.parse_args(argv)
    _, summary = run_full(data_dir=args.data_dir)
    enforce_bands(BANDS, measure_bands(summary["concordance"]),
                  "Module scores against their declared bands", required=args.report)


if __name__ == "__main__":
    main()
