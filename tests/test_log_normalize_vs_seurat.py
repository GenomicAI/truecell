"""LogNormalize is Seurat 6.0.1's ``LogNorm`` bit for bit, for every input form (#236).

Seurat's ``NormalizeData`` runs its C++ ``LogNorm`` on a dgCMatrix, for v3 and
v5 assays alike, and coerces dense counts to one first. It adds each cell's
counts in stored order and computes ``log1p(x * (scale_factor / total))``.
truecell's sparse path already multiplied the same way but summed the totals
pairwise, which differs once counts are fractional; its dense path divided
first, which differed on 2,083 of the transfer bundle's 36,823 values.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from truecell.io import read_10x
from truecell.lazy import write_lazy_matrix
from truecell.preprocessing import _log_normalize

FRACTIONAL = np.array([[.1, .2, .3, .7, 1.1, .6, .4, .9, 1.3, .2, .1],
                       [2.5, 0, .3, 1.7, .9, .1, 0, 3.3, .7, .6, 1.9],
                       [0] * 11,
                       [0, .4, 0, 0, 1.6, 0, 0, 0, .2, 0, 0]]).T

# Seurat 6.0.1 (R 4.6.1 on aarch64, Matrix 1.7.5):
#   m <- cbind(c(.1,.2,.3,.7,1.1,.6,.4,.9,1.3,.2,.1),
#              c(2.5,0,.3,1.7,.9,.1,0,3.3,.7,.6,1.9), rep(0, 11),
#              c(0,.4,0,0,1.6,0,0,0,.2,0,0))
#   dimnames(m) <- list(paste0("g", 1:11), paste0("c", 1:4))
#   d <- LayerData(NormalizeData(CreateSeuratObject(as(m, "dgCMatrix"))), "data")
#   sprintf("%a", d@x)     # the same from CreateSeuratObject(m), dense
SEURAT_LOGNORM_FRACTIONAL = [
    "0x1.48e03987b036cp+2", "0x1.750ca0d39a8d7p+2", "0x1.8eefb27765b07p+2",
    "0x1.c5177048c9cf7p+2", "0x1.e1ffbea7de5f7p+2", "0x1.bb3c222238433p+2",
    "0x1.a15109e06fc67p+2", "0x1.d529e8626c1f2p+2", "0x1.ecaf6856d0a9dp+2",
    "0x1.750ca0d39a8d7p+2", "0x1.48e03987b036cp+2", "0x1.e919e03a3af6dp+2",
    "0x1.61a1055d4a1e2p+2", "0x1.d06ee1663d3fdp+2", "0x1.a7c51c35f818fp+2",
    "0x1.1bd363bfd34dbp+2", "0x1.fadcb045a9fbbp+2", "0x1.97b5ce7f8043p+2",
    "0x1.8ddcdfd611821p+2", "0x1.d78bfc1533861p+2", "0x1.e064a1f44e224p+2",
    "0x1.1c8b7630f4206p+3", "0x1.b4111ced8f441p+2"]


def _dense(m):
    return m.toarray() if sp.issparse(m) else np.asarray(m)


@pytest.mark.parametrize("form", ["csc", "csr", "dense", "dense_fortran", "lazy"])
def test_log_normalize_is_seurats_on_fractional_counts(form, tmp_path):
    counts = {
        "csc": lambda: sp.csc_matrix(FRACTIONAL),
        "csr": lambda: sp.csr_matrix(FRACTIONAL),
        "dense": lambda: np.ascontiguousarray(FRACTIONAL),
        "dense_fortran": lambda: np.asfortranarray(FRACTIONAL),
        "lazy": lambda: write_lazy_matrix(sp.csc_matrix(FRACTIONAL), tmp_path / "store"),
    }[form]()
    ours = _dense(_log_normalize(counts, 1e4))
    genes, cells = np.nonzero(FRACTIONAL)
    order = np.lexsort((genes, cells))                # column-major, as dgCMatrix stores
    theirs = np.zeros(FRACTIONAL.shape)
    theirs[genes[order], cells[order]] = [float.fromhex(h) for h in SEURAT_LOGNORM_FRACTIONAL]
    np.testing.assert_array_equal(ours.view(np.int64), theirs.view(np.int64))


def test_dense_counts_normalise_as_sparse_counts_do():
    """On the transfer bundle's integer counts the sparse path is Seurat's bit for
    bit (checked against NormalizeData in R 4.6.1); the dense path now agrees."""
    counts = read_10x(Path(__file__).parent / "data" / "transfer")[0]
    sparse = _dense(_log_normalize(sp.csc_matrix(counts, dtype=float)))
    dense = _log_normalize(sp.csc_matrix(counts, dtype=float).toarray())
    np.testing.assert_array_equal(dense.view(np.int64), sparse.view(np.int64))
