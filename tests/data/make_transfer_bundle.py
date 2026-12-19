"""Write the small dataset `tests/test_transfer_vs_seurat.py` reads.

`make_transfer_r_reference.R` builds Seurat objects from the same files, runs
`FindTransferAnchors` and `TransferData` with their defaults on three queries,
and records the anchors, the query's projection and the predictions, so the
test compares truecell's label transfer with Seurat's without needing R in CI.

    python tests/data/make_transfer_bundle.py
    Rscript tests/data/make_transfer_r_reference.R

What is planted, and why:

* a reference of three cell types whose labels first appear in the order
  `Tc`, `Mono`, `Bc`. That is neither alphabetical nor level order, so the
  order of `TransferData`'s score columns is tested;
* a query with a batch block (a set of genes raised in every query cell, some
  of them variable features) and a different sequencing depth, so the
  reference's own means and SDs, not the query's, have to do the scaling;
* three query make-ups, marked in `metadata.csv`: all three types in equal
  numbers (`in_full`), one type with a few cells of the other two
  (`in_skewed`), and one type alone (`in_single`). Seurat projects every query
  cell on its own, so a cell's projection is the same in all three; scaling
  the query by its own statistics moves it with the make-up of the query;
* rare genes: on in two reference cells and in many query cells, so the
  scaled values pass 10 on both sides and the clip at 10 is exercised in the
  reference's scaling and in the query's;
* a fixed list of variable features (`variable_features.txt`) that both
  sides use, so the test does not depend on variable-feature selection.
"""
from __future__ import annotations

import gzip
import shutil
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "transfer"
N_GENES = 90
TYPES = ["Tc", "Mono", "Bc"]
N_REF = {"Tc": 100, "Mono": 80, "Bc": 60}
N_QUERY = 90                      # per type
SKEWED_MINOR = 6                  # Mono and Bc cells in the skewed query
BLOCKS = {"Tc": range(15), "Mono": range(15, 30), "Bc": range(30, 45)}
BATCH_BLOCK = range(60, 75)
RARE = range(80, 85)
N_VARIABLE = 70


def _cells(rng, kinds, depth, base, batch):
    cols = []
    for kind in kinds:
        mu = base.copy()
        mu[list(BLOCKS[kind])] *= 5.0
        if batch:
            mu[list(BATCH_BLOCK)] *= 4.0
        mu *= rng.gamma(8.0, 1.0 / 8.0)          # per-cell size factor
        cols.append(rng.poisson(mu / mu.sum() * depth))
    return np.column_stack(cols)


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    rng = np.random.default_rng(20261219)

    genes = [f"G{i:03d}" for i in range(1, N_GENES + 1)]
    base = rng.gamma(1.2, 1.0, N_GENES) + 0.05

    ref_kinds = [k for k in TYPES for _ in range(N_REF[k])]
    rng.shuffle(ref_kinds)
    # First appearances Tc, then Mono, then Bc: move one of each to the front.
    for kind in ("Bc", "Mono", "Tc"):
        ref_kinds.remove(kind)
        ref_kinds.insert(0, kind)
    counts_ref = _cells(rng, ref_kinds, 500.0, base, batch=False)

    query_kinds = [k for k in TYPES for _ in range(N_QUERY)]
    rng.shuffle(query_kinds)
    counts_query = _cells(rng, query_kinds, 800.0, base, batch=True)

    # Rare genes: two reference cells each (different cells and counts per
    # gene, so no two genes tie in the loadings), and about 10 % of the query.
    rare = list(RARE)
    counts_ref[rare, :] = 0
    for j, gene in enumerate(rare):
        counts_ref[gene, [10 + 2 * j, 11 + 2 * j]] = [3 + j, 4 + j]
    on = rng.random((len(rare), counts_query.shape[1])) < 0.1
    counts_query[rare, :] = on * (6 + rng.poisson(4.0, on.shape))

    counts = np.hstack([counts_ref, counts_query]).astype(int)
    cells = [f"R{i:03d}" for i in range(1, len(ref_kinds) + 1)] + \
            [f"Q{i:03d}" for i in range(1, len(query_kinds) + 1)]

    rows, cols = np.nonzero(counts)
    lines = ["%%MatrixMarket matrix coordinate integer general", "%",
             f"{counts.shape[0]} {counts.shape[1]} {len(rows)}"]
    order = np.lexsort((rows, cols))
    lines += [f"{rows[t] + 1} {cols[t] + 1} {counts[rows[t], cols[t]]}" for t in order]
    _write_gz(OUT / "matrix.mtx.gz", "\n".join(lines) + "\n")
    _write_gz(OUT / "features.tsv.gz",
              "".join(f"{g}\t{g}\tGene Expression\n" for g in genes))
    _write_gz(OUT / "barcodes.tsv.gz", "".join(f"{c}\n" for c in cells))

    minor_seen = {"Mono": 0, "Bc": 0}
    meta = ["cell,object,type,in_full,in_skewed,in_single"]
    for c, k in zip(cells[: len(ref_kinds)], ref_kinds):
        meta.append(f"{c},reference,{k},FALSE,FALSE,FALSE")
    for c, k in zip(cells[len(ref_kinds):], query_kinds):
        skewed = k == "Tc"
        if k in minor_seen and minor_seen[k] < SKEWED_MINOR:
            minor_seen[k] += 1
            skewed = True
        meta.append(f"{c},query,{k},TRUE,{str(skewed).upper()},{str(k == 'Tc').upper()}")
    (OUT / "metadata.csv").write_text("\n".join(meta) + "\n")

    # Variable features: the three type blocks, part of the batch block, and
    # genes from the rest, in a fixed shuffled order.
    marked = [i for b in BLOCKS.values() for i in b] + list(BATCH_BLOCK)[:8] + list(RARE)
    rest = [i for i in range(N_GENES) if i not in set(marked)]
    pick = marked + list(rng.choice(rest, N_VARIABLE - len(marked), replace=False))
    rng.shuffle(pick)
    (OUT / "variable_features.txt").write_text("".join(f"{genes[i]}\n" for i in pick))


def _write_gz(path: Path, text: str) -> None:
    # mtime=0 so regenerating the bundle gives byte-identical files.
    with open(path, "wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=0) as gz:
        gz.write(text.encode())


if __name__ == "__main__":
    main()
