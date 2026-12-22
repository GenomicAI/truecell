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
