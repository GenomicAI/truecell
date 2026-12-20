"""Write the small dataset `tests/test_integration_anchors_vs_seurat.py` reads.

`make_integration_r_reference.R` builds three Seurat objects from the same
files, runs each through the usual per-object steps (NormalizeData,
FindVariableFeatures, ScaleData on its own variable features), then
`FindIntegrationAnchors` on the three, and records the variable features, the
anchor features and the anchors, so the test compares truecell's anchors with
Seurat's without needing R in CI.

    python tests/data/make_integration_bundle.py
    Rscript tests/data/make_integration_r_reference.R

What is planted, and why:

* three batches (`a`, `b`, `c`) of three cell types in different proportions,
  each batch with its own block of raised genes and its own sequencing depth;
* so each batch's variable features differ: its own block is variable in it
  and in no other batch. After the usual steps each batch has scaled only its
  own variable features, and most of the integration features
  (`SelectIntegrationFeatures`) are missing from at least one batch's
  scale.data. Seurat's `FindIntegrationAnchors` scales every batch on all of
  them first (`scale = TRUE`);
* more than 200 cells per batch, so the anchor filter's default
  `k.filter = 200` is in play;
* rare genes: on in two cells of batch a and in about a tenth of the cells of
  b and c, so scaled values pass 10 and the clip at 10 is reached.
"""
from __future__ import annotations

import gzip
import shutil
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "integration"
N_GENES = 360
TYPES = ["Tc", "Mono", "Bc"]
BATCHES = {                      # cells of each type, depth
    "a": ({"Tc": 110, "Mono": 80, "Bc": 60}, 700.0),
    "b": ({"Tc": 70, "Mono": 90, "Bc": 80}, 1100.0),
    "c": ({"Tc": 90, "Mono": 70, "Bc": 70}, 500.0),
}
TYPE_BLOCKS = {"Tc": range(20), "Mono": range(20, 40), "Bc": range(40, 60)}
BATCH_BLOCKS = {"a": range(60, 90), "b": range(90, 120), "c": range(120, 150)}
RARE = range(150, 156)


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    rng = np.random.default_rng(20261220)

    genes = [f"G{i:03d}" for i in range(1, N_GENES + 1)]
    base = rng.gamma(0.9, 1.0, N_GENES) + 0.05

    columns, cells, meta = [], [], ["cell,batch,type"]
    for batch, (sizes, depth) in BATCHES.items():
        kinds = [k for k in TYPES for _ in range(sizes[k])]
        rng.shuffle(kinds)
        for n, kind in enumerate(kinds, start=1):
            mu = base.copy()
            mu[list(TYPE_BLOCKS[kind])] *= 6.0
            # The batch's own genes: raised in a random half of its cells, so
            # they vary within the batch and are picked as its variable features.
            if rng.random() < 0.5:
                mu[list(BATCH_BLOCKS[batch])] *= 8.0
            mu *= rng.gamma(8.0, 1.0 / 8.0)          # per-cell size factor
            columns.append(rng.poisson(mu / mu.sum() * depth))
            name = f"{batch}{n:03d}"
            cells.append(name)
            meta.append(f"{name},{batch},{kind}")
    counts = np.column_stack(columns).astype(int)

    # Rare genes: two cells of batch a each (different cells and counts per
    # gene, so no two genes tie), and about a tenth of the cells of b and c.
    batch_of = np.array([c[0] for c in cells])
    rare = list(RARE)
    counts[rare, :] = 0
    in_a = np.flatnonzero(batch_of == "a")
    for j, gene in enumerate(rare):
        counts[gene, in_a[[10 + 2 * j, 11 + 2 * j]]] = [3 + j, 4 + j]
    others = np.flatnonzero(batch_of != "a")
    on = rng.random((len(rare), len(others))) < 0.1
    counts[np.ix_(rare, others)] = on * (6 + rng.poisson(4.0, on.shape))

    rows, cols = np.nonzero(counts)
    lines = ["%%MatrixMarket matrix coordinate integer general", "%",
             f"{counts.shape[0]} {counts.shape[1]} {len(rows)}"]
    order = np.lexsort((rows, cols))
    lines += [f"{rows[t] + 1} {cols[t] + 1} {counts[rows[t], cols[t]]}" for t in order]
    _write_gz(OUT / "matrix.mtx.gz", "\n".join(lines) + "\n")
    _write_gz(OUT / "features.tsv.gz",
              "".join(f"{g}\t{g}\tGene Expression\n" for g in genes))
    _write_gz(OUT / "barcodes.tsv.gz", "".join(f"{c}\n" for c in cells))
    (OUT / "metadata.csv").write_text("\n".join(meta) + "\n")


def _write_gz(path: Path, text: str) -> None:
    # mtime=0 so regenerating the bundle gives byte-identical files.
    with open(path, "wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=0) as gz:
        gz.write(text.encode())


if __name__ == "__main__":
    main()
