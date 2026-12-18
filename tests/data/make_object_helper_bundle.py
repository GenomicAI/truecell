"""Write the small dataset `tests/test_object_helpers_vs_seurat.py` reads.

`make_object_helper_r_reference.R` builds a Seurat object from the same files and
records what `SplitObject`, `CellsByIdentities`, `RegroupIdents`, `TopFeatures`,
`TopCells`, `TopNeighbors` and `HVFInfo` return, so the test compares truecell's
helpers with Seurat's without needing R in CI.

    python tests/data/make_object_helper_bundle.py
    Rscript tests/data/make_object_helper_r_reference.R

What is planted, and why:

* identities whose level order (`Tc`, `Bc`, `Mono`), alphabetical order and order
  of first appearance (`Bc` is the first cell) all differ, so whichever order a
  helper uses is the one tested;
* a `sample` column with missing values, first seen as `s2`, for `SplitObject`;
* `condition` columns for `RegroupIdents`: a tie (R's `table()` sorts the values
  and `which.max` takes the first), missing values, and a value equal to a later
  identity level, which Seurat's sequential loop folds into that level;
* loadings and embeddings with tied and sign-flipped values, on 123 features and
  91 cells: both are 2k + 1 with k odd, the size at which a balanced `Top` asked
  for everything takes the middle item from both ends and has to drop one;
* a neighbour index whose first column is each cell itself, as Seurat's is.

Values in the loadings and embeddings are multiples of 1/8, so both languages
parse them exactly.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "object_helpers"
N_GENES, N_CELLS, N_DIMS, K = 123, 91, 4, 6
LEVELS = ["Tc", "Bc", "Mono"]


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    rng = np.random.default_rng(20261219)

    genes = [f"G{i:03d}" for i in range(1, N_GENES + 1)]
    cells = [f"C{i:03d}" for i in range(1, N_CELLS + 1)]
    # First cell is Bc, so appearance order (Bc, Tc, Mono) is neither the level
    # order nor alphabetical.
    ident = np.array(["Bc", "Tc", "Mono"] * (N_CELLS // 3) + ["Tc"])
    assert ident[0] == "Bc" and len(ident) == N_CELLS

    # Counts with cluster structure: each identity lifts its own block of genes.
    base = rng.gamma(1.5, 1.2, N_GENES)
    lift = {"Tc": slice(0, 20), "Bc": slice(20, 40), "Mono": slice(40, 60)}
    mu = np.tile(base[:, None], (1, N_CELLS))
    for name, block in lift.items():
        mu[block, ident == name] *= 6
    counts = rng.poisson(mu)

    lines = ["%%MatrixMarket matrix coordinate integer general",
             f"{N_GENES} {N_CELLS} {int((counts > 0).sum())}"]
    for c in range(N_CELLS):
        for g in np.nonzero(counts[:, c])[0]:
            lines.append(f"{g + 1} {c + 1} {counts[g, c]}")
    (OUT / "matrix.mtx").write_text("\n".join(lines) + "\n")
    (OUT / "genes.tsv").write_text("".join(f"{g}\t{g}\n" for g in genes))
    (OUT / "barcodes.tsv").write_text("".join(f"{c}\n" for c in cells))

    # Metadata. `sample` is first seen as s2 and has gaps; `condition` is built per
    # identity to plant a tie, gaps and a value that names a later level.
    sample = np.array(["s2", "s1", "s3", "s1", "NA", "s2", "s3"] * 13)[:N_CELLS]
    condition = np.empty(N_CELLS, dtype=object)
    for name, values in {
        # Tc's majority is "Bc", a later level: Seurat relabels Tc as Bc, and the Bc
        # step then sees both groups.
        "Tc": ["Bc"] * 15 + ["stim"] * 10 + ["NA"] * 6,
        # Bc on its own is a tie between ctrl and stim; table() sorts, so ctrl.
        "Bc": ["ctrl"] * 12 + ["stim"] * 12 + ["NA"] * 6,
        "Mono": ["stim"] * 20 + ["ctrl"] * 10,
    }.items():
        idx = np.nonzero(ident == name)[0]
        condition[idx] = rng.permutation(np.array(values, dtype=object))[: len(idx)]
    # A plain column with no cascade and a factor column whose level order
    # decides a tie the other way from alphabetical.
    batch = np.array(["b", "a", "a", "b", "c"] * 19)[:N_CELLS]
    tier = np.empty(N_CELLS, dtype=object)
    for name in LEVELS:
        idx = np.nonzero(ident == name)[0]
        half = len(idx) // 2
        tier[idx] = ["low"] * half + ["high"] * (len(idx) - half) if name != "Mono" else ["mid"] * len(idx)
    rows = ["cell,ident,sample,condition,batch,tier"]
    rows += [f"{c},{i},{s},{d},{b},{t}"
             for c, i, s, d, b, t in zip(cells, ident, sample, condition, batch, tier)]
    (OUT / "metadata.csv").write_text("\n".join(rows) + "\n")

    def eighths(shape):
        return np.round(rng.normal(0, 1, shape) * 8) / 8

    loadings = eighths((N_GENES, N_DIMS))
    # Ties on dimension 1: equal magnitudes with both signs, and an exact repeat.
    loadings[[5, 17, 40], 0] = [2.5, -2.5, 2.5]
    loadings[[60, 61], 0] = [-3.0, -3.0]
    projected = eighths((N_GENES, N_DIMS))
    embeddings = eighths((N_CELLS, N_DIMS))
    embeddings[[3, 9, 30], 0] = [1.75, -1.75, 1.75]

    def write_matrix(path: Path, names: list[str], m: np.ndarray) -> None:
        header = "name," + ",".join(f"PC_{d + 1}" for d in range(m.shape[1]))
        body = "\n".join(f"{n}," + ",".join(repr(float(v)) for v in row) for n, row in zip(names, m))
        path.write_text(header + "\n" + body + "\n")

    write_matrix(OUT / "loadings.csv", genes, loadings)
    write_matrix(OUT / "loadings_projected.csv", genes, projected)
    write_matrix(OUT / "embeddings.csv", cells, embeddings)

    # A neighbour index, 1-based as R stores it, each row starting with the cell.
    nn = np.empty((N_CELLS, K), dtype=int)
    for i in range(N_CELLS):
        others = rng.choice(np.delete(np.arange(N_CELLS), i), K - 1, replace=False)
        nn[i] = np.concatenate([[i], others]) + 1
    (OUT / "nn_idx.csv").write_text("\n".join(",".join(map(str, r)) for r in nn) + "\n")
    print(f"wrote {len(list(OUT.iterdir()))} files under {OUT}")


if __name__ == "__main__":
    main()
