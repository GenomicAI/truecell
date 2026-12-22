"""RC normalisation is Seurat's RelativeCounts bit for bit (#237).

Seurat 6.0.1's ``RelativeCounts`` computes
``x@x / rep.int(colSums(x), diff(x@p)) * scale.factor``: each stored value is
divided by its cell's total, then multiplied by the scale factor. truecell's
sparse path multiplied by ``scale_factor / total`` instead, which rounds
differently in the last bit; on the transfer bundle that split G044 into two
more distinct values than Seurat has, and Wilcoxon p-values move with ties.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.io import read_10x

# 5 genes x 5 cells; the last cell has no counts.
COUNTS = np.array([[1, 3, 0, 7, 0],
                   [2, 0, 5, 1, 0],
                   [0, 4, 11, 0, 0],
                   [6, 9, 2, 3, 0],
                   [4, 0, 0, 0, 0]])

# The non-zero values of LayerData(..., "data"), column by column, from Seurat
# 6.0.1 (R 4.6.1, Matrix 1.7.5), printed with sprintf("%a"):
#   m <- matrix(c(1,3,0,7,0, 2,0,5,1,0, 0,4,11,0,0, 6,9,2,3,0, 4,0,0,0,0),
#               nrow = 5, byrow = TRUE,
#               dimnames = list(paste0("g", 1:5), paste0("c", 1:5)))
#   o <- CreateSeuratObject(as(m, "dgCMatrix"))
#   d <- LayerData(NormalizeData(o, normalization.method = "RC",
#                                scale.factor = sf), "data")
#   sprintf("%a", d@x)
SEURAT_RC = {
    1e4: ["0x1.809d89d89d89ep+9", "0x1.809d89d89d89ep+10", "0x1.2076276276276p+12",
          "0x1.809d89d89d89ep+11", "0x1.d4cp+10", "0x1.388p+11", "0x1.5f9p+12",
          "0x1.5b38e38e38e39p+11", "0x1.7df1c71c71c72p+12", "0x1.15c71c71c71c7p+10",
          "0x1.8dba2e8ba2e8cp+12", "0x1.c68ba2e8ba2e9p+9", "0x1.54e8ba2e8ba2ep+11"],
    3.7: ["0x1.2372372372373p-2", "0x1.2372372372373p-1", "0x1.b52b52b52b52cp+0",
          "0x1.2372372372373p+0", "0x1.6333333333334p-1", "0x1.d99999999999ap-1",
          "0x1.0a66666666667p+1", "0x1.071c71c71c71dp+0", "0x1.216c16c16c16dp+1",
          "0x1.a4fa4fa4fa4fap-2", "0x1.2d61bed61bed6p+1", "0x1.586fb586fb587p-2",
          "0x1.0253c8253c825p+0"],
}


def _seurat_dense(scale_factor):
    """Seurat's values laid out as a dense genes x cells array."""
    values = [float.fromhex(h) for h in SEURAT_RC[scale_factor]]
    cells, genes = np.nonzero(COUNTS.T)        # column-major, as dgCMatrix stores
    out = np.zeros(COUNTS.shape)
    out[genes, cells] = values
    return out


def _data(obj):
    assay = obj.assays["RNA"]
    data = assay.layers["data"] if hasattr(assay, "layers") else assay.data
    return data.toarray() if sp.issparse(data) else np.asarray(data)


@pytest.mark.parametrize("scale_factor", [1e4, 3.7])
@pytest.mark.parametrize("form", ["csc", "csr", "dense"])
def test_rc_is_seurats_relative_counts_bit_for_bit(scale_factor, form):
    counts = {"csc": sp.csc_matrix, "csr": sp.csr_matrix, "dense": np.asarray}[form](COUNTS)
    obj = tc.create_truecell_object(counts=counts,
                                    feature_names=[f"g{i}" for i in range(1, 6)],
                                    cell_names=[f"c{i}" for i in range(1, 6)])
    tc.normalize_data(obj, normalization_method="RC", scale_factor=scale_factor)
    ours = _data(obj)
    theirs = _seurat_dense(scale_factor)
    # Compare the bit patterns, not the values within a tolerance.
    np.testing.assert_array_equal(ours.view(np.int64), theirs.view(np.int64))


def test_rc_ties_g044_as_seurat_does_on_the_transfer_bundle():
    """Seurat 6.0.1 on the same bundle (NormalizeData(normalization.method =
    "RC")) gives G044 312 distinct values over the Tc and Mono cells and 457
    over all 510; the multiply-first rounding gave 314 and 459."""
    d = Path(__file__).parent / "data" / "transfer"
    counts, genes, cells = read_10x(d)
    meta = pd.read_csv(d / "metadata.csv", index_col=0).loc[cells]
    obj = tc.create_truecell_object(counts=counts, feature_names=genes, cell_names=cells)
    tc.normalize_data(obj, normalization_method="RC")
    g044 = _data(obj)[list(genes).index("G044")]
    in_pair = meta["type"].isin(["Tc", "Mono"]).to_numpy()
    assert len(np.unique(g044[in_pair])) == 312
    assert len(np.unique(g044)) == 457


# Fractional counts (ambient-corrected counts are not whole numbers). The first
# cell's 11 values add to 0x1.799999999999ap+2 in R's colSums, which adds in
# stored order; a pairwise sum (scipy's and numpy's) gives 0x1.7999999999999p+2.
FRACTIONAL = np.array([[.1, .2, .3, .7, 1.1, .6, .4, .9, 1.3, .2, .1],
                       [2.5, 0, .3, 1.7, .9, .1, 0, 3.3, .7, .6, 1.9],
                       [0] * 11,
                       [0, .4, 0, 0, 1.6, 0, 0, 0, .2, 0, 0]]).T

# Seurat 6.0.1 (R 4.6.1 on aarch64, Matrix 1.7.5), scale.factor 1e4:
#   m <- cbind(c(.1,.2,.3,.7,1.1,.6,.4,.9,1.3,.2,.1),
#              c(2.5,0,.3,1.7,.9,.1,0,3.3,.7,.6,1.9), rep(0, 11),
#              c(0,.4,0,0,1.6,0,0,0,.2,0,0))
#   dimnames(m) <- list(paste0("g", 1:11), paste0("c", 1:4))
#   o <- CreateSeuratObject(as(m, "dgCMatrix"))
#   sprintf("%a", LayerData(NormalizeData(o, normalization.method = "RC"), "data")@x)
SEURAT_RC_FRACTIONAL = [
    "0x1.52fba9386822bp+7", "0x1.52fba9386822bp+8", "0x1.fc797dd49c34p+8",
    "0x1.289c34115b1e5p+10", "0x1.d21a08ad8f2fcp+10", "0x1.fc797dd49c34p+9",
    "0x1.52fba9386822bp+9", "0x1.7d5b1e5f7527p+10", "0x1.136c797dd49c3p+11",
    "0x1.52fba9386822bp+8", "0x1.52fba9386822bp+7", "0x1.046aaaaaaaaabp+11",
    "0x1.f3fffffffffffp+7", "0x1.622aaaaaaaaabp+10", "0x1.77p+9", "0x1.4d55555555555p+6",
    "0x1.57bffffffffffp+11", "0x1.23aaaaaaaaaaap+9", "0x1.f3fffffffffffp+8",
    "0x1.8bd5555555555p+10", "0x1.c68ba2e8ba2e9p+10", "0x1.c68ba2e8ba2e9p+12",
    "0x1.c68ba2e8ba2e9p+9"]


@pytest.mark.parametrize("form", ["csc", "csr", "dense", "dense_fortran", "lazy"])
def test_rc_adds_fractional_totals_in_order_as_seurat_does(form, tmp_path):
    from truecell.lazy import write_lazy_matrix
    from truecell.preprocessing import _rc_normalize

    counts = {
        "csc": lambda: sp.csc_matrix(FRACTIONAL),
        "csr": lambda: sp.csr_matrix(FRACTIONAL),
        "dense": lambda: np.ascontiguousarray(FRACTIONAL),
        "dense_fortran": lambda: np.asfortranarray(FRACTIONAL),
        "lazy": lambda: write_lazy_matrix(sp.csc_matrix(FRACTIONAL), tmp_path / "store"),
    }[form]()
    ours = _rc_normalize(counts, 1e4)
    ours = ours.toarray() if sp.issparse(ours) else np.asarray(ours)
    genes, cells = np.nonzero(FRACTIONAL)
    order = np.lexsort((genes, cells))                # column-major, as dgCMatrix stores
    theirs = np.zeros(FRACTIONAL.shape)
    theirs[genes[order], cells[order]] = [float.fromhex(h) for h in SEURAT_RC_FRACTIONAL]
    np.testing.assert_array_equal(ours.view(np.int64), theirs.view(np.int64))
