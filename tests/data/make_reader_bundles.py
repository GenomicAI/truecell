"""Write the synthetic count-matrix bundles that `tests/test_readers_vs_seurat.py` reads.

Each bundle is laid out the way the tool that writes it lays it out (Cell Ranger's
MEX and HDF5 outputs, STARsolo, Parse Biosciences' split-pipe) and has the cases
Seurat's readers treat specially planted in it. `make_reader_r_reference.R` reads
the same files with `Read10X`, `Read10X_h5`, `ReadMtx`, `ReadSTARsolo`,
`ReadParseBio` and `Read10X_probe_metadata` and records what R returned, so the
test compares truecell's readers with Seurat's without needing R in CI.

    python tests/data/make_reader_bundles.py        # needs h5py
    Rscript tests/data/make_reader_r_reference.R    # needs Seurat, hdf5r, jsonlite

The bundles are small enough to check by eye. What they plant:

* duplicate feature names, including one that collides with a name already in the
  file (`DUP`, `DUP`, `DUP.1`), which is where a naive `.1, .2` suffix goes wrong;
* a feature literally named `NA`, which R's reader takes as missing and replaces
  with the feature's ID, and an empty name, which it keeps;
* barcodes that all end in `-1`, for `strip_suffix`;
* three feature types, given out of alphabetical order, so the order R returns
  them in is tested rather than assumed;
* two runs of the same library for the several-directory form of `Read10X`;
* a barcodes file with two columns, for `cell_column`, and a one-column one
  whose last barcode has a trailing space, which Seurat's `readLines` keeps;
* a Cell Ranger 2 HDF5 file with two genomes, a Cell Ranger 3 one with a protein
  scaling factor, and one whose feature types are interleaved, so the order
  `Read10X_h5` returns them in (first appearance, not sorted) is tested.
"""
from __future__ import annotations

import gzip
import shutil
from pathlib import Path

import h5py
import numpy as np

OUT = Path(__file__).resolve().parent / "readers"

# Features of the multi-modal library: (id, name, type). Types are deliberately
# not grouped and not in alphabetical order.
FEATURES = [
    ("ENSG01", "CD3E", "Gene Expression"),
    ("ENSG02", "DUP", "Gene Expression"),
    ("ADT01", "CD3-TotalSeqB", "Antibody Capture"),
    ("ENSG03", "DUP", "Gene Expression"),
    ("ENSG04", "DUP.1", "Gene Expression"),
    ("GUIDE1", "sgCD3E-1", "CRISPR Guide Capture"),
    ("ENSG05", "NA", "Gene Expression"),
    ("ADT02", "CD4-TotalSeqB", "Antibody Capture"),
    ("ENSG06", "", "Gene Expression"),
    ("ENSG07", "MS4A1", "Gene Expression"),
]
BARCODES = [f"{s}-1" for s in ("AAACCTGA", "AAACGGGC", "AAAGATGC", "AACACGTA", "AACCATGG")]


def write_gzip(path: Path, text: str) -> None:
    """Gzip with no timestamp in the header, so a rerun writes the same bytes."""
    with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw,
                                               mtime=0) as fh:
        fh.write(text.encode())


def counts(n_rows: int, n_cols: int, seed: int) -> np.ndarray:
    """Small integer counts with zeros, so the sparse structure is exercised."""
    rng = np.random.default_rng(seed)
    m = rng.poisson(1.5, (n_rows, n_cols))
    m[rng.random((n_rows, n_cols)) < 0.35] = 0
    m[0, :] = np.arange(1, n_cols + 1)  # a row whose values identify each column
    return m


def mtx_text(m: np.ndarray, field: str = "integer") -> str:
    """Matrix Market coordinate text, entries in column-major order like Cell Ranger."""
    rows, cols = np.nonzero(m.T)  # transposed so the loop runs column by column
    lines = ["%%MatrixMarket matrix coordinate " + field + " general",
             "%metadata_json: {}",
             f"{m.shape[0]} {m.shape[1]} {len(rows)}"]
    lines += [f"{r + 1} {c + 1} {m[r, c]}" for c, r in zip(rows, cols)]
    return "\n".join(lines) + "\n"


def tsv(rows: list) -> str:
    return "".join("\t".join(r) + "\n" for r in rows)


def mex_v3(root: Path, m: np.ndarray, barcodes: list[str]) -> None:
    """Cell Ranger 3+ filtered_feature_bc_matrix: everything gzipped, 3-column features."""
    root.mkdir(parents=True, exist_ok=True)
    write_gzip(root / "matrix.mtx.gz", mtx_text(m))
    write_gzip(root / "barcodes.tsv.gz", "\n".join(barcodes) + "\n")
    write_gzip(root / "features.tsv.gz", tsv(FEATURES))


def mex_v2(root: Path) -> None:
    """Cell Ranger 2 filtered_gene_bc_matrices/<genome>: plain files, 2-column genes."""
    root.mkdir(parents=True, exist_ok=True)
    genes = [(i, n) for i, n, t in FEATURES if t == "Gene Expression"]
    m = counts(len(genes), len(BARCODES), seed=2)
    (root / "matrix.mtx").write_text(mtx_text(m))
    # The trailing space on the last barcode is deliberate: Seurat reads a
    # one-column barcodes file with readLines, which keeps it.
    (root / "barcodes.tsv").write_text("\n".join(BARCODES[:-1] + [BARCODES[-1] + " "]) + "\n")
    (root / "genes.tsv").write_text(tsv(genes))


def mex_v2_cell_column(root: Path) -> None:
    """Cell Ranger 2 layout whose barcodes file has a sample column before the barcode."""
    root.mkdir(parents=True, exist_ok=True)
    genes = [(i, n) for i, n, t in FEATURES if t == "Gene Expression"]
    m = counts(len(genes), 3, seed=9)
    (root / "matrix.mtx").write_text(mtx_text(m))
    (root / "barcodes.tsv").write_text("".join(f"s{k}\t{b}\n" for k, b in enumerate(BARCODES[:3])))
    (root / "genes.tsv").write_text(tsv(genes))


def starsolo(root: Path) -> None:
    """STARsolo Solo.out/Gene/filtered: plain files, features with a type column."""
    root.mkdir(parents=True, exist_ok=True)
    genes = [(i, n, "Gene Expression") for i, n, t in FEATURES if t == "Gene Expression"]
    m = counts(len(genes), len(BARCODES), seed=3)
    (root / "matrix.mtx").write_text(mtx_text(m))
    (root / "barcodes.tsv").write_text("\n".join(b[:-2] for b in BARCODES) + "\n")
    (root / "features.tsv").write_text(tsv(genes))


def parse_bio(root: Path) -> None:
    """Parse split-pipe DGE_filtered: a cells x genes matrix and two CSVs with headers."""
    root.mkdir(parents=True, exist_ok=True)
    genes = [(i, n, "hg38") for i, n, t in FEATURES if t == "Gene Expression"]
    cells = [f"{i:02d}_{j:02d}_{k:02d}__s1" for i, j, k in ((1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12))]
    m = counts(len(cells), len(genes), seed=4)  # rows are cells: Parse writes it transposed
    (root / "DGE.mtx").write_text(mtx_text(m))
    (root / "cell_metadata.csv").write_text(
        "bc_wells,sample,species,gene_count\n"
        + "".join(f"{c},s1,hg38,{int((m[k] > 0).sum())}\n" for k, c in enumerate(cells)))
    (root / "all_genes.csv").write_text(
        "gene_id,gene_name,genome\n" + "".join(",".join(g) + "\n" for g in genes))


def mtx_csv(root: Path) -> None:
    """A loose matrix with CSV side files, a header row each and the cell name in column 2."""
    root.mkdir(parents=True, exist_ok=True)
    genes = [(i, n) for i, n, t in FEATURES if t == "Gene Expression"]
    m = counts(len(genes), 3, seed=5)
    write_gzip(root / "counts.mtx.gz", mtx_text(m))
    (root / "cells.csv").write_text("index,cell,batch\n0,c-A,b1\n1,c-B,b1\n2,c-C,b2\n")
    (root / "genes.csv").write_text("id,name\n" + "".join(f"{i},{n}\n" for i, n in genes))


def _string_dataset(group, name: str, values: list[str]) -> None:
    width = max(1, max(len(v.encode()) for v in values))
    group.create_dataset(name, data=np.array([v.encode() for v in values], dtype=f"S{width}"))


def _csc(group, m: np.ndarray) -> None:
    """The CSC triplet Cell Ranger writes: features are rows, barcodes columns."""
    from scipy import sparse

    c = sparse.csc_matrix(m)
    group.create_dataset("data", data=c.data.astype(np.int32))
    group.create_dataset("indices", data=c.indices.astype(np.int64))
    group.create_dataset("indptr", data=c.indptr.astype(np.int64))
    group.create_dataset("shape", data=np.array(m.shape, dtype=np.int32))


def h5_v3(path: Path, features: list, scaling: float | None, probe_region: bool = False) -> None:
    """Cell Ranger 3+ HDF5: one `matrix` group with a `features` subgroup."""
    m = counts(len(features), len(BARCODES), seed=6)
    with h5py.File(path, "w", track_order=False) as f:
        if scaling is not None:
            f.attrs["protein_scaling_factor"] = scaling
        g = f.create_group("matrix")
        _csc(g, m)
        _string_dataset(g, "barcodes", BARCODES)
        feats = g.create_group("features")
        _string_dataset(feats, "id", [i for i, _, _ in features])
        _string_dataset(feats, "name", [n if n else "unnamed" for _, n, _ in features])
        _string_dataset(feats, "feature_type", [t for _, _, t in features])
        _string_dataset(feats, "genome", ["GRCh38"] * len(features))
        if probe_region:
            _string_dataset(feats, "probe_region",
                            ["spliced" if k % 2 else "unspliced" for k in range(len(features))])


def h5_v2(path: Path) -> None:
    """Cell Ranger 2 HDF5: one group per genome, genes and gene_names directly in it.

    Two genomes, written mm10 first, so the order R returns them in is tested.
    """
    with h5py.File(path, "w") as f:
        for seed, genome, prefix in ((7, "mm10", "mm_"), (8, "hg19", "hs_")):
            genes = [(prefix + i, n.lower() if genome == "mm10" else n)
                     for i, n, t in FEATURES if t == "Gene Expression" and n not in ("", "NA")]
            m = counts(len(genes), len(BARCODES), seed=seed)
            g = f.create_group(genome)
            _csc(g, m)
            _string_dataset(g, "barcodes", BARCODES)
            _string_dataset(g, "genes", [i for i, _ in genes])
            _string_dataset(g, "gene_names", [n for _, n in genes])


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    multi = counts(len(FEATURES), len(BARCODES), seed=1)
    mex_v3(OUT / "mex_v3", multi, BARCODES)
    # The same library sequenced twice: same features, other barcodes.
    mex_v3(OUT / "mex_v3_run2", counts(len(FEATURES), 3, seed=11), BARCODES[:3])
    mex_v2(OUT / "mex_v2")
    mex_v2_cell_column(OUT / "mex_v2_cell_column")
    starsolo(OUT / "starsolo")
    parse_bio(OUT / "parse")
    mtx_csv(OUT / "mtx_csv")
    gene_only = [f for f in FEATURES if f[2] == "Gene Expression" and f[1] not in ("", "NA")]
    h5_v3(OUT / "v3_gene_only.h5", gene_only, scaling=None)
    protein = [f for f in FEATURES if f[2] == "Gene Expression" and f[1] not in ("", "NA")]
    protein += [("PROT01", "CD3", "Protein Expression"), ("PROT02", "CD8", "Protein Expression")]
    h5_v3(OUT / "v3_protein.h5", protein, scaling=4.0)
    h5_v3(OUT / "v3_interleaved.h5", FEATURES, scaling=None)
    h5_v2(OUT / "v2_two_genomes.h5")
    (OUT / "probe").mkdir()
    h5_v3(OUT / "probe" / "raw_probe_bc_matrix.h5", gene_only, scaling=None, probe_region=True)
    h5_v3(OUT / "probe" / "no_region.h5", gene_only, scaling=None, probe_region=False)
    print(f"wrote {sum(1 for p in OUT.rglob('*') if p.is_file())} files under {OUT}")


if __name__ == "__main__":
    main()
