"""Detection counts follow Seurat 6.0.1's two rules, in memory and on disk (#305).

``min_cells``, ``min_features`` and ``nFeature`` count detected entries, and
Seurat counts them two ways, by where the counts are held:

* **in memory** (a ``dgCMatrix``; a dense or ``scipy.sparse`` matrix here):
  entries greater than zero -- ``csum(counts > 0)`` and ``fsum(counts > 0)`` in
  ``SeuratObject:::.CreateStdAssay.list``, ``colSums(counts > 0)`` and
  ``rowSums(counts > 0)`` in ``CreateAssayObject``, ``colSums(object > 0)`` in
  ``.CalcN``. A stored zero or a negative entry is not detected. truecell
  counted a sparse matrix's stored entries (``np.diff(indptr)``) and a dense
  one's ``!= 0``, so it kept cells and genes Seurat drops and reported a larger
  ``nFeature``;
* **on disk** (a BPCells ``IterableMatrix``; a ``LazyMatrix`` here): stored
  entries -- ``BPCells::matrix_stats(..., "nonzero")`` in the same constructor
  and in ``Seurat:::.CalcN.IterableMatrix``. A stored zero and a negative entry
  both count, and they still do after a filter has cut the store down. truecell
  already counted stored entries here, from the store's ``indptr`` /
  ``indices``, and still does.

The expected values are Seurat 6.0.1's, printed by
``tests/data/make_create_stored_zeros_reference.R`` for the same matrix, as a
``dgCMatrix`` and as a BPCells store.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell._utils import calc_n, count_detected

GENES = ["a", "b", "c"]
CELLS = ["w", "x", "y", "z"]


def _counts() -> sp.csc_matrix:
    """3 genes x 4 cells; zeros stored at (b, w), (c, w), (c, x), and a -1 at (b, y).

        w  x  y  z
    a   1  1  2  3
    b  (0) 1 -1  2
    c  (0)(0) .  5
    """
    m = sp.csc_matrix(
        (np.array([1, 0, 0, 1, 1, 0, 2, -1, 3, 2, 5], dtype=float),
         np.array([0, 1, 2, 0, 1, 2, 0, 1, 0, 1, 2]),
         np.array([0, 3, 6, 8, 11])),
        shape=(3, 4),
    )
    assert m.nnz == 11  # the zeros are stored, or the test proves nothing
    return m


# (min_cells, min_features) -> (genes, cells, nFeature_RNA, nCount_RNA), from
# Seurat 6.0.1 with the counts in memory; identical for v5 and v3 assays.
SEURAT = {
    (0, 0): ("a,b,c", "w,x,y,z", [1, 2, 1, 3], [1, 2, 1, 10]),
    (0, 2): ("a,b,c", "x,z", [2, 3], [2, 10]),
    (2, 0): ("a,b", "w,x,y,z", [1, 2, 1, 2], [1, 2, 1, 5]),
    (2, 2): ("a,b", "x,z", [2, 2], [2, 5]),
    (1, 2): ("a,b,c", "x,z", [2, 3], [2, 10]),
}

# The same, with the counts in a BPCells store: stored entries count. The
# assay is v5 for assay version "v3" too, and the values are the same.
# (0, 3) and (3, 3) cut the store by cells first, so the second filter and
# nFeature are counted on the cut-down matrix, which keeps the on-disk rule.
SEURAT_ON_DISK = {
    (0, 0): ("a,b,c", "w,x,y,z", [3, 3, 2, 3], [1, 2, 1, 10]),
    (0, 2): ("a,b,c", "w,x,y,z", [3, 3, 2, 3], [1, 2, 1, 10]),
    (2, 0): ("a,b,c", "w,x,y,z", [3, 3, 2, 3], [1, 2, 1, 10]),
    (2, 2): ("a,b,c", "w,x,y,z", [3, 3, 2, 3], [1, 2, 1, 10]),
    (1, 2): ("a,b,c", "w,x,y,z", [3, 3, 2, 3], [1, 2, 1, 10]),
    (3, 0): ("a,b,c", "w,x,y,z", [3, 3, 2, 3], [1, 2, 1, 10]),
    (0, 3): ("a,b,c", "w,x,z", [3, 3, 3], [1, 2, 10]),
    (3, 3): ("a,b,c", "w,x,z", [3, 3, 3], [1, 2, 10]),
}


def _check(obj, expected):
    genes, cells, nfeature, ncount = expected
    assert ",".join(obj.get_assay().features()) == genes
    assert ",".join(obj.cell_names()) == cells
    np.testing.assert_array_equal(obj.meta_data["nFeature_RNA"].to_numpy(), nfeature)
    np.testing.assert_array_equal(obj.meta_data["nCount_RNA"].to_numpy(), ncount)


def _as(kind: str, tmp_path):
    m = _counts()
    if kind == "csr":
        return m.tocsr()
    if kind == "dense":
        return m.toarray()
    if kind == "lazy":
        return tc.write_lazy_matrix(m, tmp_path / "counts")
    return m


@pytest.mark.parametrize("kind", ["csc", "csr", "dense"])
@pytest.mark.parametrize("use_v5", [True, False], ids=["v5", "v3"])
@pytest.mark.parametrize("thresholds", list(SEURAT), ids=lambda t: f"cells{t[0]}-features{t[1]}")
def test_counts_in_memory_match_seurat_entries_above_zero(kind, use_v5, thresholds, tmp_path):
    min_cells, min_features = thresholds
    obj = tc.create_truecell_object(_as(kind, tmp_path), feature_names=GENES, cell_names=CELLS,
                                    min_cells=min_cells, min_features=min_features,
                                    use_v5=use_v5)
    _check(obj, SEURAT[thresholds])


@pytest.mark.parametrize("thresholds", list(SEURAT_ON_DISK),
                         ids=lambda t: f"cells{t[0]}-features{t[1]}")
def test_counts_on_disk_match_seurat_stored_entries(thresholds, tmp_path):
    """A ``LazyMatrix`` follows Seurat's BPCells path: stored entries count,
    before and after a filter has read the kept cells into memory."""
    min_cells, min_features = thresholds
    obj = tc.create_truecell_object(_as("lazy", tmp_path), feature_names=GENES, cell_names=CELLS,
                                    min_cells=min_cells, min_features=min_features)
    _check(obj, SEURAT_ON_DISK[thresholds])


@pytest.mark.parametrize("thresholds", list(SEURAT_ON_DISK),
                         ids=lambda t: f"cells{t[0]}-features{t[1]}")
def test_counts_on_disk_with_use_v5_false_build_a_v5_assay_as_seurat_does(thresholds, tmp_path):
    """With assay version "v3", ``CreateSeuratObject`` builds a v5 assay for a
    BPCells matrix anyway, with a message, and counts stored entries; the
    script prints the same values for v3 as for v5 on disk. A ``LazyMatrix``
    with ``use_v5=False`` does the same, with a ``UserWarning``."""
    min_cells, min_features = thresholds
    with pytest.warns(UserWarning, match="creating v5 assay"):
        obj = tc.create_truecell_object(_as("lazy", tmp_path), feature_names=GENES,
                                        cell_names=CELLS, min_cells=min_cells,
                                        min_features=min_features, use_v5=False)
    assert type(obj.get_assay()).__name__ == "Assay5"
    _check(obj, SEURAT_ON_DISK[thresholds])


def test_counts_in_memory_with_use_v5_false_stay_v3_without_a_warning(recwarn):
    obj = tc.create_truecell_object(_counts(), feature_names=GENES, cell_names=CELLS,
                                    use_v5=False)
    assert type(obj.get_assay()).__name__ == "Assay"
    assert not [w for w in recwarn if "creating v5 assay" in str(w.message)]


def test_the_issue_case_keeps_only_the_cells_seurat_keeps():
    """The stored-entry count kept cell ``w`` (three stored entries, one > 0);
    Seurat drops it, and with it gene ``c``, which is > 0 in neither ``x`` nor
    ``w``."""
    obj = tc.create_truecell_object(_counts(), feature_names=GENES, cell_names=CELLS,
                                    min_cells=2, min_features=2)
    assert "w" not in obj.cell_names()
    assert "c" not in obj.get_assay().features()


@pytest.mark.parametrize("kind", ["csc", "csr", "dense", "lazy"])
def test_count_detected_and_calc_n_use_the_rule_for_where_counts_are_held(kind, tmp_path):
    m = _as(kind, tmp_path)
    dense = _counts().toarray()
    stored = _counts().toarray() != 0
    stored[[1, 2, 2], [0, 0, 1]] = True  # the three stored zeros
    detected = stored if kind == "lazy" else dense > 0
    for margin, axis in ((2, 0), (1, 1)):
        expected = detected.sum(axis=axis)
        np.testing.assert_array_equal(count_detected(m, margin=margin), expected)
        ncount, nfeature = calc_n(m, margin=margin)
        np.testing.assert_array_equal(nfeature, expected)
        np.testing.assert_array_equal(ncount, dense.sum(axis=axis))


@pytest.mark.parametrize("kind", ["csc", "csr"])
def test_stored_entries_count_a_sparse_block_cut_from_a_store(kind):
    """``stored_entries=True`` is the on-disk rule for an in-memory block, which
    is what a filtered store becomes; it counts stored entries."""
    m = _as(kind, None)
    np.testing.assert_array_equal(count_detected(m, 2, stored_entries=True), [3, 3, 2, 3])
    np.testing.assert_array_equal(count_detected(m, 1, stored_entries=True), [4, 4, 3])
    np.testing.assert_array_equal(calc_n(m, 2, stored_entries=True)[1], [3, 3, 2, 3])


def test_a_store_is_counted_from_its_index_arrays_not_its_values(tmp_path):
    """The on-disk count is the store's own ``nnz_per_col`` / ``nnz_per_row``
    (``indptr`` / ``indices``), as before #305, with no test of the values."""
    lazy = _as("lazy", tmp_path)
    np.testing.assert_array_equal(count_detected(lazy, 2), lazy.nnz_per_col())
    np.testing.assert_array_equal(count_detected(lazy, 1), lazy.nnz_per_row())


def test_count_detected_rejects_a_margin_that_is_neither():
    with pytest.raises(ValueError, match="margin must be 1"):
        count_detected(_counts(), margin=0)


def test_stored_zeros_are_kept_in_the_counts_layer():
    """Only the counts change; the matrix itself is not rewritten (Seurat keeps
    a dgCMatrix's stored zeros too)."""
    obj = tc.create_truecell_object(_counts(), feature_names=GENES, cell_names=CELLS)
    assert obj.get_assay().layer_data("counts").nnz == 11
