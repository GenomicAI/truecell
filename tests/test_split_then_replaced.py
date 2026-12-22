"""A layer set whole again after a split is the one read; its old parts are not (#394).

Seurat 6.0.1's ``JoinLayers`` keeps the new layer too.
"""
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.assay5 import Assay5

GENES = [f"g{i}" for i in range(12)]


def _counts(seed, n=20, mean=2.0):
    return sp.csc_matrix(np.random.default_rng(seed).poisson(mean, (12, n)).astype(float))


def _object(seed=0, prefix="c"):
    return tc.create_truecell_object(counts=_counts(seed), feature_names=GENES,
                                     cell_names=[f"{prefix}{i}" for i in range(20)])


@pytest.fixture
def replaced():
    """Split by sample, the samples interleaved, then given cleaned counts."""
    obj, clean = _object(), _counts(9, mean=0.5)
    obj.assays["RNA"] = obj.assays["RNA"].split_layers(["a", "b"] * 10)
    obj.assays["RNA"].set_layer_data("counts", clean)
    return obj, clean.toarray()


def test_join_layers(replaced):
    obj, clean = replaced
    np.testing.assert_array_equal(
        obj.assays["RNA"].join_layers().layers["counts"].toarray(), clean)


def test_merge(replaced):
    obj, clean = replaced
    other = _object(1, "d")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        merged = obj.merge(other)
    np.testing.assert_array_equal(
        merged.assays["RNA"].layers["counts"].toarray(),
        np.hstack([clean, other.assays["RNA"].layers["counts"].toarray()]))


def test_calc_n(replaced):
    obj, clean = replaced
    table = obj.assays["RNA"].calc_n()
    assert list(table.index) == obj.cell_names()
    np.testing.assert_array_equal(table["nCount"], clean.sum(axis=0))


def test_joining_the_old_parts_by_name_still_works(replaced):
    obj, _ = replaced
    joined = obj.assays["RNA"].join_layers(["counts.a", "counts.b"])
    np.testing.assert_array_equal(joined.layers["counts"].toarray(), _counts(0).toarray())


@pytest.mark.filterwarnings("ignore")
def test_as_anndata(replaced):
    pytest.importorskip("anndata")
    from truecell.compat.anndata import as_anndata

    obj, clean = replaced
    np.testing.assert_array_equal(as_anndata(obj).X.toarray().T, clean)


def _with(layer_cells):
    obj, full = _object(), _counts(0)
    cells = obj.cell_names()
    at = {c: i for i, c in enumerate(cells)}
    obj.assays["RNA"] = Assay5(
        layers={n: full[:, [at[c] for c in own]] for n, own in layer_cells.items()},
        feature_names=GENES, cell_names=cells, layer_cells=layer_cells)
    return obj, full.toarray()


def test_as_anndata_joins_the_parts_an_assay_was_built_with():
    pytest.importorskip("anndata")
    from truecell.compat.anndata import as_anndata

    cells = [f"c{i}" for i in range(20)]
    obj, full = _with({"counts.a": cells[::2], "counts.b": cells[1::2]})
    with pytest.warns(UserWarning, match="joined the split layers"):
        adata = as_anndata(obj)
    np.testing.assert_array_equal(adata.X.toarray().T, full)
    np.testing.assert_array_equal(obj.assays["RNA"].calc_n()["nCount"], full.sum(axis=0))


@pytest.mark.filterwarnings("ignore")
def test_as_anndata_does_not_write_an_x_of_zeros():
    pytest.importorskip("anndata")
    from truecell.compat.anndata import as_anndata

    obj, _ = _with({"counts.a": [f"c{i}" for i in range(8)]})
    with pytest.raises(ValueError, match="nothing to write as X"):
        as_anndata(obj)
