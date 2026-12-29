"""scale_data works on a block of genes at a time: the same values, in less memory."""
import tracemalloc

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell
from truecell import lazy, preprocessing, write_lazy_matrix
from truecell.preprocessing import _csc_in_place


def _object(genes=450, cells=300, seed=0, **kw):
    rng = np.random.default_rng(seed)
    counts = rng.poisson(rng.gamma(0.5, 2, (genes, 1)), (genes, cells)).astype(float)
    counts[7] = 0                                       # a gene without counts
    obj = truecell.create_truecell_object(
        sp.csc_matrix(counts), feature_names=[f"g{i}" for i in range(genes)],
        cell_names=[f"c{i}" for i in range(cells)], **kw)
    obj.meta_data["depth"] = rng.normal(size=cells)
    obj.meta_data["batch"] = rng.choice(list("xyz"), cells)
    truecell.normalize_data(obj)
    return obj


def _dense(obj, name="data"):
    layer = obj.assays["RNA"].layers[name]
    return layer.toarray()


def _by_hand(data, design=None, center=True, scale=True, most=10.0):
    """ScaleData's arithmetic on the whole matrix, written out."""
    if design is not None:
        data = data - (design @ np.linalg.lstsq(design, data.T, rcond=None)[0]).T
    middle = data.mean(axis=1, keepdims=True) if center else 0
    out = data - middle
    if scale:
        spread = np.sqrt((out ** 2).sum(axis=1, keepdims=True) / (data.shape[1] - 1))
        flat = spread[:, 0] < 1e-12
        out = out / np.where(spread < 1e-12, 1, spread)
        out[flat] = 0
    return np.minimum(out, most)


@pytest.mark.parametrize("options", [{}, {"do_center": False}, {"do_scale": False},
                                     {"scale_max": 1.5}])
def test_values_are_the_whole_matrix_formula(options):
    obj = _object()
    truecell.scale_data(obj, features=list(obj.assays["RNA"].features()), **options)
    want = _by_hand(_dense(obj), center=options.get("do_center", True),
                    scale=options.get("do_scale", True), most=options.get("scale_max", 10))
    np.testing.assert_allclose(_dense(obj, "scale.data"), want, atol=1e-10)


def test_regression_and_groups_are_the_whole_matrix_formula():
    obj = _object()
    genes = list(obj.assays["RNA"].features())
    depth, batch = obj.meta_data["depth"].to_numpy(), obj.meta_data["batch"].to_numpy()
    data = _dense(obj)
    levels = pd.get_dummies(batch, drop_first=True).to_numpy(float)
    truecell.scale_data(obj, features=genes, vars_to_regress=["depth", "batch", "g440"])
    design = np.column_stack([np.ones(len(depth)), depth, levels, data[440]])
    keep = np.arange(len(genes)) != 440                 # what is left of itself is rounding
    np.testing.assert_allclose(_dense(obj, "scale.data")[keep], _by_hand(data, design)[keep],
                               atol=1e-9)
    truecell.scale_data(obj, features=genes, vars_to_regress="depth", split_by="batch")
    for group in "xyz":
        at = np.flatnonzero(batch == group)
        design = np.column_stack([np.ones(len(at)), depth[at]])
        np.testing.assert_allclose(_dense(obj, "scale.data")[:, at],
                                   _by_hand(data[:, at], design), atol=1e-9)


@pytest.mark.parametrize("options", [
    {}, {"vars_to_regress": ["depth", "batch"]}, {"vars_to_regress": ["g3", "g440"]},
    {"split_by": "batch", "vars_to_regress": "depth"}, {"do_center": False},
    {"vars_to_regress": "depth", "model_use": "poisson", "features": [f"g{i}" for i in range(12)]},
])
@pytest.mark.parametrize("kind", ["csc", "csr", "lazy", "v3"])
def test_the_size_of_the_blocks_changes_nothing(monkeypatch, tmp_path, options, kind):
    options = {"features": [f"g{i}" for i in range(450)], **options}
    results = []
    for size in (1000, 5):
        obj = _object(use_v5=kind != "v3")
        assay = obj.assays["RNA"]
        if kind == "csr":
            assay.layers["data"] = assay.layers["data"].tocsr()
        if kind == "lazy":
            assay.set_layer_data("data", write_lazy_matrix(
                assay.layers["data"], tmp_path / str(size)))
        monkeypatch.setattr(preprocessing, "row_blocks",
                            lambda n, size=size: (slice(a, min(a + size, n))
                                                  for a in range(0, n, size)))
        truecell.scale_data(obj, **options)
        got = assay.scale_data if kind == "v3" else assay.layers["scale.data"]
        assert isinstance(got, np.ndarray if kind == "v3" else sp.csc_matrix)
        results.append(got if kind == "v3" else got.toarray())
    if "g440" in options.get("vars_to_regress", ()):    # nothing but rounding is left of them
        results = [np.delete(r, [3, 440], axis=0) for r in results]
    np.testing.assert_allclose(*results, atol=1e-12)


def test_the_layer_that_is_scaled_does_not_change():
    for as_dense in (False, True):
        obj = _object()
        layers = obj.assays["RNA"].layers
        if as_dense:
            layers["data"] = layers["data"].toarray()
        before = layers["data"].copy()
        truecell.scale_data(obj, vars_to_regress="depth", features=[f"g{i}" for i in range(450)])
        assert abs(layers["data"] - before).max() == 0


def test_an_error_in_one_group_names_it_and_stores_nothing():
    obj = _object()
    obj.meta_data.loc[obj.meta_data["batch"] == "y", "depth"] = np.nan
    with pytest.raises(ValueError, match="batch 'y'"):
        truecell.scale_data(obj, vars_to_regress="depth", split_by="batch")
    assert "scale.data" not in obj.assays["RNA"].layers


@pytest.mark.parametrize("shape", [(6, 9), (9, 6), (1, 5), (5, 1), (0, 4), (4, 0)])
@pytest.mark.parametrize("share", [0.0, 0.3, 0.9, 1.0])
def test_the_matrix_is_made_sparse_where_it_is(shape, share):
    rng = np.random.default_rng(1)
    for _ in range(5):
        dense = rng.normal(size=shape) * (rng.random(shape) < share)
        want = sp.csc_matrix(dense)
        values = np.zeros(dense.size)
        values.reshape(shape, order="F")[:] = dense
        got = _csc_in_place(values, shape)
        for name in ("data", "indices", "indptr"):
            np.testing.assert_array_equal(getattr(got, name), getattr(want, name))
        assert got.shape == want.shape and got.indices.dtype == want.indices.dtype
        assert got.has_canonical_format
        got.check_format(full_check=True)


@pytest.mark.parametrize("columns", [slice(None), slice(3, 28), slice(2, 29, 3), slice(9, 4),
                                     slice(None, None, -1), np.array([5, 1, 1, 29, 0, 8, 12, 20]),
                                     np.arange(30) % 2 == 0])
@pytest.mark.parametrize("rows", [np.array([4, 0, 4]), slice(1, 6), np.array([], dtype=int)])
def test_rows_are_read_from_disk_a_few_columns_at_a_time(tmp_path, monkeypatch, rows, columns):
    dense = np.random.default_rng(2).poisson(0.7, (8, 30)).astype(float)
    on_disk = write_lazy_matrix(dense, tmp_path / "m")
    read = []
    whole = lazy.LazyMatrix._read_columns
    monkeypatch.setattr(lazy, "_COLUMNS", 7)
    monkeypatch.setattr(lazy.LazyMatrix, "_read_columns",
                        lambda self, cols: read.append(whole(self, cols)) or read[-1])
    got = on_disk[rows, columns]
    assert isinstance(got, sp.csc_matrix)
    np.testing.assert_array_equal(got.toarray(), dense[rows][:, columns])
    assert max(part.shape[1] for part in read) <= 7


@pytest.mark.parametrize("kind", ["memory", "disk"])
@pytest.mark.parametrize("options", [{}, {"vars_to_regress": "depth"}, {"split_by": "batch"}])
def test_the_peak_is_little_more_than_the_result(tmp_path, kind, options):
    """The result holds a value and an index each. Before, the peak was 5 dense copies."""
    obj = _object(genes=1500, cells=2500)
    assay = obj.assays["RNA"]
    if kind == "disk":
        assay.set_layer_data("data", write_lazy_matrix(assay.layers["data"], tmp_path / "m"))
    genes = [f"g{i}" for i in range(1500)]
    one_copy = 1500 * 2500 * 8
    tracemalloc.start()
    truecell.scale_data(obj, features=genes, **options)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 2.5 * one_copy
