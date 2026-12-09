# `run_scrna_pipeline.py`

## What this is

A self-contained, end-to-end truecell job: a counts matrix goes in (a 10x
directory, an `.h5ad` file, or the built-in PBMC 3k), and QC → LogNormalize →
variable features → PCA → neighbour graph → Louvain clustering → UMAP →
Wilcoxon marker genes come out, written as cell metadata, marker tables,
UMAP / feature / dot plots, `summary.json` and optionally `analysis.h5ad` into
`--output-dir`. Unlike the eighteen R-versus-Python tutorials in `tutorials/`,
it runs no fidelity check; it shows the shape of a real analysis job.

## Running it

```bash
python tutorials/run_scrna_pipeline.py                                  # built-in PBMC 3k
python tutorials/run_scrna_pipeline.py --input path/to/10x_matrix_dir  # your own 10x data
python tutorials/run_scrna_pipeline.py --input data.h5ad --h5ad       # AnnData in, AnnData out
python tutorials/run_scrna_pipeline.py --help                          # every flag
```

Dependencies: `pip install "truecell[analysis]"`. Reading and writing `.h5ad`
additionally needs `pip install "truecell[anndata]"`. If `umap-learn` is
missing, UMAP is skipped with a message and the remaining CSVs / plots are
still produced.

## Inputs and outputs

| | Content |
|---|---|
| Input | A 10x matrix directory (`matrix.mtx[.gz]` + barcodes + features), an `.h5ad` file (`X` or a `counts` layer must hold raw counts), or the built-in PBMC 3k when `--input` is omitted (~24 MB on first use) |
| Output | `cell_metadata.csv`, `markers_all.csv`, `markers_top.csv`, `umap_clusters.png`, `marker_features.png`, `marker_dotplot.png`, `summary.json`, plus `analysis.h5ad` with `--h5ad` |

## Script structure

| Function | Line | What it does |
|---|---|---|
| `parse_args()` | 66 | Parse every CLI flag: QC thresholds, reduction, markers and output switches. |
| `load_object()` | 109 | Build a Truecell object from one of the three supported input kinds. |
| `_from_h5ad()` | 140 | Read `.h5ad`, prefer the `counts` layer, and recompute `nFeature_RNA` / `nCount_RNA`. |
| `filter_cells()` | 166 | QC on nFeature_RNA and mitochondrial percentage; return the new object. |
| `analyse()` | 184 | The standard Seurat pipeline, in truecell's spelling. |
| `write_results()` | 207 | Run marker detection and write every deliverable into `--output-dir`. |
| `main()` | 303 | Wire load → QC → analysis → outputs together and print a summary per step. |

## Four easy traps

- **`dims` is 0-based**: `range(10)` is Seurat's `1:10`.
- **Almost every function mutates in place and returns `None`**: writing
  `obj = truecell.normalize_data(obj)` leaves you with `None`; `subset()` is the
  exception and returns a new object.
- **`scale_data` scales every feature**, not just the HVGs, so `scale.data` is
  as wide as `var` and survives `as_anndata()`.
- **`diet_truecell`'s `dimreducs` / `graphs` are keep-lists**: `graphs=[]` keeps
  no graph at all; passing nothing removes every reduction and graph, which is
  Seurat's behaviour too.

## Complete source

```python
#!/usr/bin/env python
"""A runnable application example: an scRNA-seq analysis from counts to results.

Unlike the eighteen tutorials in ``tutorials/``, this is not an R-versus-Python
fidelity check. It is the shape of a real job: read a matrix, filter cells,
cluster them, find marker genes, and write files someone else can use.

Inputs
------
* ``--input DIR``       : a 10x matrix directory (matrix.mtx[.gz], barcodes,
                          features/genes TSV).
* ``--input FILE.h5ad`` : an AnnData file. ``X`` should hold raw counts; a
                          ``counts`` layer, if present, is used instead.
                          Needs ``truecell[anndata]``.
* no ``--input``        : the built-in PBMC 3k dataset, downloaded on first
                          use into ``~/.truecell_data/`` (~24 MB).

Outputs (into ``--output-dir``, default ``tutorials/output/``)
------------------------------------------------------------
* ``cell_metadata.csv``   — barcode, QC metrics and cluster assignment
* ``markers_all.csv``     — every marker passing Seurat's return threshold
* ``markers_top.csv``     — the top N markers per cluster, in Seurat's order
* ``umap_clusters.png``   — labelled UMAP (when umap-learn is available)
* ``marker_features.png`` — leading markers painted on the UMAP
* ``marker_dotplot.png``  — leading markers by cluster
* ``analysis.h5ad``       — optional (``--h5ad``): the object for Scanpy
* ``summary.json``        — parameters, cell counts, cluster sizes, file list

Usage
-----
    python tutorials/run_scrna_pipeline.py
    python tutorials/run_scrna_pipeline.py --input /data/filtered_feature_bc_matrix
    python tutorials/run_scrna_pipeline.py --input data.h5ad --h5ad
    python tutorials/run_scrna_pipeline.py --no-umap --output-dir /tmp/my_run

See ``tutorials/README.md`` for the full flag list and the reasoning behind each
step. Most truecell functions mutate the object in place and return ``None``;
``subset`` is the exception and returns a new object.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")  # a headless server has no display; every plot goes to a file
import matplotlib.pyplot as plt

# Runnable straight from a clone, like the tutorials: from a checkout, Python
# puts tutorials/ (not the repo root) on sys.path. tutorials/* is exempt from
# E402 in pyproject.toml for this one deliberate line of setup.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import truecell
from truecell.datasets import pbmc3k
from truecell.io import read_10x


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--input", help="10x matrix directory or .h5ad file "
                                   "(default: built-in PBMC 3k)")
    p.add_argument("--data-dir", help="cache directory for the built-in dataset")
    p.add_argument("--assay", default="RNA", help="assay name when reading .h5ad")
    p.add_argument("--project", default="example", help="project label for a new object")
    p.add_argument("--output-dir", default="tutorials/output",
                   help="where the deliverables are written")
    # Object creation and QC
    p.add_argument("--min-cells", type=int, default=3,
                   help="drop genes detected in fewer than N cells")
    p.add_argument("--min-features", type=int, default=200,
                   help="drop cells with fewer than N genes (at creation)")
    p.add_argument("--min-genes", type=int, default=200,
                   help="lower nFeature_RNA bound in the QC filter")
    p.add_argument("--max-genes", type=int, default=2500,
                   help="upper nFeature_RNA bound in the QC filter")
    p.add_argument("--mt-pattern", default=r"^MT-",
                   help="regex for mitochondrial genes (use '^mt-' for mouse)")
    p.add_argument("--max-mt", type=float, default=5.0,
                   help="maximum percent.mt; pass a negative value to disable")
    # Analysis
    p.add_argument("--n-hvg", type=int, default=2000, help="number of variable features")
    p.add_argument("--n-pcs", type=int, default=50, help="PCs to compute")
    p.add_argument("--dims", type=int, default=10,
                   help="leading PCs for the graph and UMAP (0-based, like Python)")
    p.add_argument("--resolution", type=float, default=0.5, help="clustering resolution")
    p.add_argument("--seed", type=int, default=42, help="PCA / UMAP / clustering seed")
    # Markers and outputs
    p.add_argument("--min-pct", type=float, default=0.25)
    p.add_argument("--logfc-threshold", type=float, default=0.25)
    p.add_argument("--top-n", type=int, default=5, help="markers per cluster to keep")
    p.add_argument("--no-umap", action="store_true",
                   help="skip UMAP (useful without umap-learn; dot plot still works)")
    p.add_argument("--h5ad", action="store_true",
                   help="also export the analysed object as AnnData")
    return p.parse_args()


def load_object(args: argparse.Namespace) -> tuple[truecell.Truecell, str]:
    """Build a Truecell object from one of the three supported input kinds."""
    if args.input is None:
        source = "built-in PBMC 3k (cached under ~/.truecell_data)"
        counts, genes, cells = pbmc3k(data_dir=args.data_dir)
    else:
        path = Path(args.input).expanduser()
        if path.is_dir():
            source = f"10x matrix directory {path}"
            counts, genes, cells = read_10x(path)
        elif path.suffix == ".h5ad":
            source = f"AnnData file {path}"
            print(f"Reading {source} ...")
            return _from_h5ad(path, args.assay), source
        else:
            raise SystemExit(
                f"--input must be a 10x directory or an .h5ad file, got: {path}"
            )

    print(f"Reading {source} ...")
    obj = truecell.create_truecell_object(
        counts=counts,
        feature_names=genes,
        cell_names=cells,
        project=args.project,
        min_cells=args.min_cells,
        min_features=args.min_features,
    )
    return obj, source


def _from_h5ad(path: Path, assay: str) -> truecell.Truecell:
    try:
        import anndata

        from truecell.compat.anndata import from_anndata
    except ImportError as exc:
        raise SystemExit(
            'Reading .h5ad needs the anndata extra: pip install "truecell[anndata]"'
        ) from exc

    adata = anndata.read_h5ad(path)
    # from_anndata maps X to the 'counts' layer. If the file carries an explicit
    # raw-counts layer, use it — X is often already log-normalised in Scanpy.
    if "counts" in adata.layers:
        adata.X = adata.layers["counts"].copy()
    # create_truecell_object() computes nCount_RNA / nFeature_RNA, but
    # from_anndata() keeps adata.obs as it is (Scanpy names its QC columns
    # differently). Recompute them from the counts so the QC filter works.
    counts = adata.X
    if "nFeature_RNA" not in adata.obs:
        adata.obs["nFeature_RNA"] = np.asarray((counts > 0).sum(axis=1)).ravel()
    if "nCount_RNA" not in adata.obs:
        adata.obs["nCount_RNA"] = np.asarray(counts.sum(axis=1)).ravel()
    return from_anndata(adata, assay=assay)


def filter_cells(obj: truecell.Truecell, args: argparse.Namespace) -> tuple[truecell.Truecell, int]:
    """QC on nFeature_RNA and mitochondrial percentage; return the new object."""
    truecell.percentage_feature_set(obj, pattern=args.mt_pattern, col_name="percent.mt")
    md = obj.meta_data
    keep = (md["nFeature_RNA"] >= args.min_genes) & (md["nFeature_RNA"] <= args.max_genes)
    if args.max_mt >= 0 and "percent.mt" in md:
        keep &= md["percent.mt"] < args.max_mt

    n_raw = len(obj.cell_names())
    if not keep.any():
        raise SystemExit(
            "No cells survived QC — loosen --min-genes / --max-genes / --max-mt."
        )
    # subset() returns a NEW object, as it must; every other call in this script
    # writes into the object it is given and returns None.
    return obj.subset(cells=list(md.index[keep])), n_raw


def analyse(obj: truecell.Truecell, args: argparse.Namespace) -> tuple[list[str], bool]:
    """The standard Seurat pipeline, in truecell's spelling."""
    truecell.normalize_data(obj, normalization_method="LogNormalize", scale_factor=10000)
    truecell.find_variable_features(obj, selection_method="vst", nfeatures=args.n_hvg)
    hvg = list(truecell.generics.variable_features(obj))
    # Scale every feature, not only the HVGs: an AnnData layer must be as wide as
    # `var`, so an HVG-only scale.data would be dropped by as_anndata().
    truecell.scale_data(obj, features=truecell.generics.features(obj))
    truecell.run_pca(obj, n_pcs=args.n_pcs, seed=args.seed)
    truecell.find_neighbors(obj, dims=range(args.dims), k_param=20)
    truecell.find_clusters(obj, resolution=args.resolution, algorithm=1,
                           random_seed=args.seed)

    umap_ok = False
    if not args.no_umap:
        try:
            truecell.run_umap(obj, dims=range(args.dims), seed=args.seed)
            umap_ok = True
        except ImportError as exc:
            print(f"  UMAP skipped ({exc}); install \"truecell[analysis]\" to enable it")
    return hvg, umap_ok


def write_results(
    obj: truecell.Truecell,
    args: argparse.Namespace,
    *,
    hvg: list[str],
    umap_ok: bool,
    source: str,
    n_raw: int,
) -> dict:
    """Run marker detection and write every deliverable into --output-dir."""
    out = Path(args.output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    markers = truecell.find_all_markers(
        obj, only_pos=True, min_pct=args.min_pct,
        logfc_threshold=args.logfc_threshold,
    )
    top = markers.groupby("cluster", sort=False).head(args.top_n) if len(markers) else markers
    markers.to_csv(out / "markers_all.csv", index=False)
    top.to_csv(out / "markers_top.csv", index=False)

    meta = obj.meta_data.copy()
    meta["cluster"] = list(obj.idents)
    meta.to_csv(out / "cell_metadata.csv", index_label="cell")

    if len(top):
        plot_genes = list(dict.fromkeys(top["gene"].tolist()))[:6]
    else:
        # A one-cluster or very small dataset yields no markers at all. Keep the
        # plotting path useful by falling back to the leading variable features.
        print("  No markers passed the thresholds; plotting variable features instead")
        plot_genes = hvg[:6]
    if not plot_genes:
        plot_genes = list(truecell.generics.features(obj))[:6]

    files = ["cell_metadata.csv", "markers_all.csv", "markers_top.csv"]
    if umap_ok:
        fig = truecell.dim_plot(obj, reduction="umap", label=True)
        fig.savefig(out / "umap_clusters.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        fig = truecell.feature_plot(obj, features=plot_genes[:3], reduction="umap")
        fig.savefig(out / "marker_features.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        files += ["umap_clusters.png", "marker_features.png"]

    fig = truecell.dot_plot(obj, features=plot_genes[:6])
    fig.savefig(out / "marker_dotplot.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    files.append("marker_dotplot.png")

    if args.h5ad:
        try:
            from truecell.compat.anndata import as_anndata
            as_anndata(obj).write_h5ad(out / "analysis.h5ad")
            files.append("analysis.h5ad")
        except ImportError as exc:
            print(f"  --h5ad skipped ({exc}); install \"truecell[anndata]\"")

    # A full object is mostly reproducible bulk (counts, scale.data, graphs).
    # diet_truecell keeps only what a collaborator needs; dimreducs and graphs
    # are keep-lists, so an empty graphs list means "keep no graphs".
    slim = truecell.diet_truecell(
        obj,
        layers=["counts", "data"],
        dimreducs=[name for name in ("pca", "umap") if name in obj.reductions],
        graphs=[],
    )
    slim_info = {
        "cells": len(slim.cell_names()),
        "layers": list(truecell.generics.layers(slim)),
        "reductions": list(slim.reductions),
    }

    clusters = Counter(str(i) for i in obj.idents)
    summary = {
        "input": source,
        "truecell_version": truecell.__version__,
        "parameters": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "cells_raw": n_raw,
        "cells_after_qc": len(obj.cell_names()),
        "features": len(truecell.generics.features(obj)),
        "variable_features": len(hvg),
        "n_clusters": len(clusters),
        "cluster_sizes": dict(sorted(clusters.items())),
        "markers": len(markers),
        "umap": umap_ok,
        "slim_object": slim_info,
        "output_dir": str(out.resolve()),
        "outputs": files,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    args = parse_args()
    print(f"truecell {truecell.__version__} — end-to-end application example")

    obj, source = load_object(args)
    print(f"  created: {len(obj.cell_names())} cells x "
          f"{len(truecell.generics.features(obj))} features")

    obj, n_raw = filter_cells(obj, args)
    print(f"  QC: {n_raw} -> {len(obj.cell_names())} cells")

    hvg, umap_ok = analyse(obj, args)
    print(f"  {len(hvg)} variable features, "
          f"{len({str(i) for i in obj.idents})} clusters, "
          f"UMAP={'yes' if umap_ok else 'no'}")

    summary = write_results(obj, args, hvg=hvg, umap_ok=umap_ok,
                            source=source, n_raw=n_raw)
    print(f"  wrote {len(summary['outputs'])} files to {summary['output_dir']}")
    print("  next: label clusters from markers_top.csv, or transfer labels with "
          "find_transfer_anchors / transfer_data")


if __name__ == "__main__":
    main()
```

---

Source: `tutorials/run_scrna_pipeline.py` · Documentation: `tutorials/README.md` ·
This example is the final row of the [Tutorials table in the root README](../README.md#tutorials).
