"""Write the tiny Visium bundle for #215: one matrix as both an .h5 and a folder.

    python tests/data/make_visium_h5_bundle.py

Writes ``tests/data/visium_h5/``, Space Ranger's layout for 30 spots on a 6 x 6
grid (24 of them in the tissue) and 12 features, one name used twice:

- ``filtered_feature_bc_matrix.h5``: Cell Ranger 3's HDF5 layout, which
  Seurat's ``Load10X_Spatial`` reads by default;
- ``filtered_feature_bc_matrix/``: the same matrix as an MTX triplet;
- ``raw_feature_bc_matrix.h5``: every spot, the 6 outside the tissue too;
- ``spatial/``: ``tissue_positions.csv`` (Space Ranger 2's, with a header),
  ``scalefactors_json.json`` and a 60 x 60 ``tissue_lowres_image.png``.

``make_visium_h5_reference.R`` reads it with Seurat.
"""
import gzip
import io
import json
from pathlib import Path

import h5py
import numpy as np
import scipy.io
import scipy.sparse as sp

OUT = Path(__file__).parent / "visium_h5"


def _gz(path: Path, text: bytes) -> None:
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(text)


def _write_h5(path: Path, counts, barcodes, genes, ids) -> None:
    with h5py.File(path, "w") as f:
        f.attrs["library_ids"] = np.array([b"bundle"])
        g = f.create_group("matrix")
        g.create_dataset("barcodes", data=np.array(barcodes, dtype="S"))
        g.create_dataset("data", data=counts.data)
        g.create_dataset("indices", data=counts.indices.astype(np.int64))
        g.create_dataset("indptr", data=counts.indptr.astype(np.int64))
        g.create_dataset("shape", data=np.array(counts.shape, dtype=np.int32))
        feats = g.create_group("features")
        feats.create_dataset("_all_tag_keys", data=np.array([b"genome"]))
        feats.create_dataset("feature_type", data=np.array(["Gene Expression"] * len(genes), dtype="S"))
        feats.create_dataset("genome", data=np.array(["mm10"] * len(genes), dtype="S"))
        feats.create_dataset("id", data=np.array(ids, dtype="S"))
        feats.create_dataset("name", data=np.array(genes, dtype="S"))


def main() -> None:
    rng = np.random.default_rng(215)
    grid = [(r, c) for r in range(6) for c in range(6)][:30]
    barcodes = [f"AAAC{i:04d}-1" for i in range(len(grid))]
    in_tissue = np.ones(len(grid), dtype=int)
    in_tissue[[0, 5, 11, 17, 23, 29]] = 0
    spots = [b for b, t in zip(barcodes, in_tissue) if t]          # the filtered matrix
    genes = [f"Gene{i}" for i in range(11)] + ["Gene3"]             # a name used twice
    ids = [f"ENSMUSG{i:011d}" for i in range(len(genes))]
    raw = sp.csc_matrix(rng.poisson(rng.gamma(1.0, 2.0, (len(genes), 1)), (len(genes), len(barcodes)))
                        .astype(np.int32))
    counts = sp.csc_matrix(raw[:, np.flatnonzero(in_tissue)])

    OUT.mkdir(exist_ok=True)
    _write_h5(OUT / "filtered_feature_bc_matrix.h5", counts, spots, genes, ids)
    _write_h5(OUT / "raw_feature_bc_matrix.h5", raw, barcodes, genes, ids)

    folder = OUT / "filtered_feature_bc_matrix"
    folder.mkdir(exist_ok=True)
    _gz(folder / "barcodes.tsv.gz", "".join(f"{b}\n" for b in spots).encode())
    _gz(folder / "features.tsv.gz",
        "".join(f"{i}\t{n}\tGene Expression\n" for i, n in zip(ids, genes)).encode())
    buf = io.BytesIO()
    scipy.io.mmwrite(buf, sp.coo_matrix(counts), field="integer")
    _gz(folder / "matrix.mtx.gz", buf.getvalue())

    spatial = OUT / "spatial"
    spatial.mkdir(exist_ok=True)
    rows = ["barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres"]
    for b, t, (r, c) in zip(barcodes, in_tissue, grid):
        rows.append(f"{b},{t},{r},{c},{100 + 150 * r},{120 + 150 * c}")
    (spatial / "tissue_positions.csv").write_text("\n".join(rows) + "\n")
    (spatial / "scalefactors_json.json").write_text(json.dumps({
        "spot_diameter_fullres": 89.5, "tissue_hires_scalef": 0.17,
        "fiducial_diameter_fullres": 144.6, "tissue_lowres_scalef": 0.051}))
    from PIL import Image
    pixels = (rng.random((60, 60, 3)) * 255).astype(np.uint8)
    Image.fromarray(pixels).save(spatial / "tissue_lowres_image.png", optimize=True)
    print(f"wrote {OUT}: {len(genes)} features x {len(spots)} spots")


if __name__ == "__main__":
    main()
