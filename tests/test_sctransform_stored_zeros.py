"""SCTransform counts detections by value, not by stored sparse entry (#310).

A counts layer can carry explicitly stored zeros (a CSR/CSC matrix whose
``data`` holds 0.0). sctransform's ``vst`` never sees storage: it counts values,
with two rules (sctransform 0.4.3, ``vst``):

* ``genes_cell_count <- rowSums(umi >= 0.01)`` chooses the genes kept by
  ``min_cells`` and is the numerator of ``detection_rate``;
* ``genes_cell_count_step1 <- rowSums(umi[, cells_step1] > 0)`` chooses the
  step-1 genes when the model is fitted on a subset of cells.

R keeps the stored zeros all the way: ``Matrix::sparseMatrix(..., x = c(0, ...))``
stores them (48 here; ``drop0`` would remove them), ``CreateSeuratObject`` keeps
them in the counts layer, and SCTransform still applies the value rules. On the
fixture below R 4.6.1 / Seurat 6.0.1 / sctransform 0.4.3 (``SCTransform(obj,
vst.flavor = "v2", min_cells = 5)``) keeps 29 of 30 genes, drops ``g0`` (3
detections, 8 stored entries) and reports ``detection_rate`` 10/120 for ``g1``
(10 detections, 30 stored entries). And ``vst(..., n_cells = 60)`` fitted
exactly the overdispersed genes with at least 5 values > 0 among its sampled
cells, not those with at least 5 stored entries.
"""
import sys

import numpy as np
import pytest
import scipy.sparse as sp

from truecell.sctransform import sctransform
from truecell.truecell import create_truecell_object

G, N = 30, 120


def _counts_with_stored_zeros():
    """The matrix R was run on: Poisson counts plus 48 explicit zeros."""
    rng = np.random.default_rng(310)
    x = rng.poisson(2.0, size=(G, N)).astype(float)
    x[0, :] = 0
    x[0, :3] = 4          # g0: 3 detections
    x[1, :] = 0
    x[1, :10] = 2         # g1: 10 detections
    x[2, :] = 0
    x[2, 50:56] = 1       # g2: 6 detections
    m = sp.coo_matrix(x)
    r, c, v = list(m.row), list(m.col), list(m.data)
    extra = [(0, j) for j in range(3, 8)] + [(1, j) for j in range(10, 30)]
    zr, zc = np.where(x == 0)
    pick = rng.choice(len(zr), 40, replace=False)
    extra += [(zr[k], zc[k]) for k in pick if zr[k] > 2]
    for i, j in extra:
        r.append(i)
        c.append(j)
        v.append(0.0)
    out = sp.csr_matrix((v, (r, c)), shape=(G, N))
    assert int((out.data == 0).sum()) == 48, "fixture no longer matches R's input"
    return out


def _obj(counts):
    return create_truecell_object(
        counts=counts, assay="RNA", min_cells=0, min_features=0,
        feature_names=[f"g{i}" for i in range(G)],
        cell_names=[f"c{i}" for i in range(N)],
    )


def _dropped(counts):
    out = counts.copy()
    out.eliminate_zeros()
    return out


def _assert_same_sct(a, b):
    sa, sb = a.assays["SCT"], b.assays["SCT"]
    assert list(sa.meta_data.index) == list(sb.meta_data.index)
    for col in sa.meta_data.columns:
        np.testing.assert_allclose(sa.meta_data[col].to_numpy(),
                                   sb.meta_data[col].to_numpy(), rtol=1e-12,
                                   atol=1e-12, err_msg=col)
    assert list(sa.variable_features) == list(sb.variable_features)
    np.testing.assert_allclose(sa.layers["scale.data"].toarray(),
                               sb.layers["scale.data"].toarray(), atol=1e-12)


def test_stored_zeros_reach_sctransform():
    """Without this the tests below would pass vacuously."""
    counts = _counts_with_stored_zeros()
    layer = _obj(counts).assays["RNA"].layers["counts"]
    assert int((layer.data == 0).sum()) == 48


def test_min_cells_and_detection_rate_match_r_on_stored_zeros():
    obj = _obj(_counts_with_stored_zeros())
    sctransform(obj, min_cells=5, n_features=10, seed=0, verbose=False)
    md = obj.assays["SCT"].meta_data
    # R: 29 genes, g0 dropped although it has 8 stored entries.
    assert len(md) == 29
    assert "g0" not in md.index
    # R: g1's detection_rate is 10/120, not its 30 stored entries / 120.
    assert md.loc["g1", "detection_rate"] == pytest.approx(10 / 120, abs=1e-15)
    dense = _counts_with_stored_zeros().toarray()
    expected = (dense >= 0.01).sum(axis=1) / N
    keep = [int(g[1:]) for g in md.index]
    np.testing.assert_allclose(md["detection_rate"].to_numpy(), expected[keep],
                               atol=1e-15)


def test_stored_zeros_change_nothing():
    """The whole result equals the result on the same matrix without them."""
    counts = _counts_with_stored_zeros()
    a, b = _obj(counts), _obj(_dropped(counts))
    sctransform(a, min_cells=5, n_features=10, seed=0, verbose=False)
    sctransform(b, min_cells=5, n_features=10, seed=0, verbose=False)
    _assert_same_sct(a, b)


def test_mostly_stored_zeros_change_nothing():
    """With more zeros stored than counts, the median "UMI" was 0, and with it the lowest
    variance a residual is divided by. Seurat's comes out 0 too. The variance of g25 is its
    mean, 2/15: stored zeros moved its last bit, which made it a Poisson gene or not."""
    mean = np.where(np.arange(G) < 10, 20.0, 0.2)              # median UMI near 15
    counts = np.random.default_rng(3).poisson(mean[:, None], size=(G, N)).astype(float)
    rows, cols = np.indices(counts.shape)
    stored = sp.csr_matrix((counts.ravel(), (rows.ravel(), cols.ravel())), shape=(G, N))
    assert (stored.data == 0).mean() > 0.5
    a, b = _obj(stored), _obj(_dropped(stored))
    assert (a.assays["RNA"].layers["counts"].data == 0).any()
    for o in (a, b):
        sctransform(o, min_cells=5, n_features=10, seed=0, verbose=False)
    _assert_same_sct(a, b)


def test_step1_genes_ignore_stored_zeros():
    """With n_cells < N the step-1 genes are those with >= min_cells values > 0
    among the sampled cells. g1 is stored in every cell but has a value in only
    10, so the sample holds fewer than 5 values and 60 stored entries."""
    base = _counts_with_stored_zeros().tocoo()
    other = base.row != 1
    row = np.r_[base.row[other], np.ones(N, dtype=int)]
    col = np.r_[base.col[other], np.arange(N)]
    val = np.r_[base.data[other], np.where(np.arange(N) < 10, 2.0, 0.0)]
    counts = sp.csr_matrix((val, (row, col)), shape=(G, N))
    assert counts[1].nnz == N and (counts[1].toarray() > 0).sum() == 10

    seed = 1
    cells = np.sort(np.random.default_rng(seed).choice(N, 60, replace=False))
    assert (cells < 10).sum() < 5, "pick a seed whose sample holds < 5 of g1's values"

    a, b = _obj(counts), _obj(_dropped(counts))
    sctransform(a, min_cells=5, n_cells=60, n_features=10, seed=seed, verbose=False)
    sctransform(b, min_cells=5, n_cells=60, n_features=10, seed=seed, verbose=False)
    _assert_same_sct(a, b)


def test_cells_detected_uses_sctransforms_two_thresholds():
    """`>= 0.01` for min_cells and detection_rate, `> 0` for step 1."""
    from truecell.sctransform import _cells_detected

    m = sp.csr_matrix((np.array([0.0, 0.005, 0.01, 2.0, 0.0]),
                       np.array([0, 1, 2, 3, 0]), np.array([0, 4, 5])),
                      shape=(2, 4))
    assert m.nnz == 5
    assert list(_cells_detected(m, strict_zero=False)) == [2, 0]
    assert list(_cells_detected(m, strict_zero=True)) == [3, 0]


def _step1_genes(monkeypatch, obj, **kw):
    """Run sctransform and return the names of the genes step 1 fitted."""
    # `truecell.sctransform` the attribute is the function; this is the module.
    sct_mod = sys.modules["truecell.sctransform"]

    seen = {}
    real = sct_mod._reg_model_pars

    def spy(model_pars, log10_gmean_step1, log10_gmean, *a, **k):
        seen["step1"], seen["all"] = log10_gmean_step1.copy(), log10_gmean.copy()
        return real(model_pars, log10_gmean_step1, log10_gmean, *a, **k)

    monkeypatch.setattr(sct_mod, "_reg_model_pars", spy)
    sctransform(obj, verbose=False, **kw)
    genes = list(obj.assays["SCT"].meta_data.index)
    # Each step-1 gene is found by its gmean, so the gmeans must tell genes apart.
    assert len(np.unique(seen["all"])) == len(genes)
    return sorted(genes[i] for i in np.where(np.isin(seen["all"], seen["step1"]))[0])


def test_step1_uses_values_above_zero_and_min_cells_at_least_0_01(monkeypatch):
    """End to end, the two thresholds land where `vst` puts them.

    g3 has 3 values of 3 and 6 of 0.005 among the 60 sampled cells, and 6 more
    values of 3 outside them: kept by `rowSums(umi >= 0.01)` (9 cells), and a
    step-1 gene by `rowSums(umi[, cells_step1] > 0)` (9 >= 5) but not by
    `>= 0.01` (3 < 5). g4 has 3 values of 3 and 6 of 0.005 overall, so
    `>= 0.01` drops it (3 < 5) where `> 0` would keep it (9). Wiring either
    rule to the other step changes the gene sets checked here.
    """
    seed, n_cells, min_cells = 4, 60, 5
    cells = np.sort(np.random.default_rng(seed).choice(N, n_cells, replace=False))
    outside = np.setdiff1d(np.arange(N), cells)
    x = np.random.default_rng(3100).poisson(2.0, size=(G, N)).astype(float)
    x[3, :] = 0
    x[3, cells[:3]] = 3
    x[3, cells[3:9]] = 0.005
    x[3, outside[:6]] = 3
    x[4, :] = 0
    x[4, :3] = 3
    x[4, 3:9] = 0.005
    counts = sp.csr_matrix(x)

    # The expected sets, by sctransform 0.4.3's `vst` rules on the dense values.
    kept = np.where((x >= 0.01).sum(axis=1) >= min_cells)[0]
    xk = x[kept]
    over = xk.var(axis=1, ddof=1) - xk.mean(axis=1) > 0
    step1_gt0 = (xk[:, cells] > 0).sum(axis=1) >= min_cells
    step1_ge001 = (xk[:, cells] >= 0.01).sum(axis=1) >= min_cells
    expected = sorted(f"g{kept[i]}" for i in np.where(step1_gt0 & over)[0])
    other = sorted(f"g{kept[i]}" for i in np.where(step1_ge001 & over)[0])
    assert 3 in kept and 4 not in kept
    assert "g3" in expected and "g3" not in other, "fixture no longer separates the rules"

    obj = _obj(counts)
    got = _step1_genes(monkeypatch, obj, min_cells=min_cells, n_cells=n_cells,
                       n_features=10, seed=seed)
    md = obj.assays["SCT"].meta_data
    assert list(md.index) == [f"g{i}" for i in kept]
    assert got == expected
    np.testing.assert_allclose(md["detection_rate"].to_numpy(),
                               (xk >= 0.01).sum(axis=1) / N, atol=1e-15)


def _with_duplicates():
    """A CSR whose cells are split over duplicate entries, and its summed form.

    Row 0: 0.005 + 0.005 in one cell (a value of 0.01) and 2 + -2 in another
    (a value of 0). Row 1: 1 + 2 in one cell (a value of 3), and 0.004 alone.
    """
    data = np.array([0.005, 0.005, 2.0, -2.0, 1.0, 2.0, 0.004])
    indices = np.array([0, 0, 1, 1, 2, 2, 3])
    indptr = np.array([0, 4, 7])
    dup = sp.csr_matrix((data, indices, indptr), shape=(2, 4))
    assert not dup.has_canonical_format and dup.nnz == 7
    summed = dup.copy()
    summed.sum_duplicates()
    return dup, summed


def test_cells_detected_sums_duplicates_first():
    from truecell.sctransform import _cells_detected

    dup, summed = _with_duplicates()
    assert list(_cells_detected(dup, strict_zero=False)) == [1, 1]
    assert list(_cells_detected(dup, strict_zero=True)) == [1, 2]
    assert dup.nnz == 7, "the input must not be changed"
    for strict in (False, True):
        np.testing.assert_array_equal(_cells_detected(dup, strict_zero=strict),
                                      _cells_detected(summed, strict_zero=strict))


def test_row_gmean_sums_duplicates_first():
    from truecell.sctransform import _row_gmean

    dup, summed = _with_duplicates()
    dense = summed.toarray()
    expected = np.exp(np.log(dense + 1.0).mean(axis=1)) - 1.0
    np.testing.assert_allclose(_row_gmean(dup), expected, rtol=1e-14)
    np.testing.assert_allclose(_row_gmean(summed), expected, rtol=1e-14)
    assert dup.nnz == 7, "the input must not be changed"
