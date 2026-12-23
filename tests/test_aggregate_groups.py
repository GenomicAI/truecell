"""Groups that get the same name keep their own cells (#395).

``a_b`` and ``a-b`` are both named ``a-b``. Seurat 6.0.1 returns two columns of that
name, each with its own group's sums, and stops when asked for an object.
"""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc

LABELS = np.array((["a_b"] * 3 + ["a-b"] * 5 + ["z"] * 2) * 3)


def _object():
    counts = np.random.default_rng(1).poisson(2.0, (12, len(LABELS))).astype(float)
    obj = tc.create_truecell_object(
        counts=sp.csc_matrix(counts), feature_names=[f"g{i}" for i in range(12)],
        cell_names=[f"c{i}" for i in range(len(LABELS))])
    obj.meta_data["group"] = LABELS
    obj.meta_data["half"] = ["x", "y"] * 15
    tc.normalize_data(obj)
    return obj, counts


@pytest.mark.filterwarnings("ignore")
def test_each_group_has_its_own_column():
    obj, counts = _object()
    sums = tc.aggregate_expression(obj, group_by="group")
    assert list(sums.columns) == ["a-b", "a-b", "z"]
    levels = ["a-b", "a_b", "z"]
    np.testing.assert_array_equal(
        sums.to_numpy(), np.column_stack([counts[:, LABELS == g].sum(axis=1) for g in levels]))
    means = tc.average_expression(obj, group_by="group", layer="counts")
    np.testing.assert_allclose(
        means.to_numpy(), np.column_stack([counts[:, LABELS == g].mean(axis=1) for g in levels]))


@pytest.mark.filterwarnings("ignore")
def test_with_two_columns():
    obj, counts = _object()
    sums = tc.aggregate_expression(obj, group_by=["group", "half"])
    assert list(sums.columns) == ["a-b_x", "a-b_y", "a-b_x", "a-b_y", "z_x", "z_y"]
    assert sums.to_numpy().sum() == counts.sum()
    assert (sums.to_numpy().sum(axis=0) > 0).all()


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("function", [tc.aggregate_expression, tc.average_expression])
def test_an_object_needs_names_of_their_own(function):
    obj, _ = _object()
    with pytest.raises(ValueError, match="More than one group is named 'a-b'"):
        function(obj, group_by="group", return_object=True)


def test_names_that_differ_are_as_before():
    obj, counts = _object()
    obj.meta_data["group"] = pd.Categorical(np.where(LABELS == "z", "z", "b"), ["z", "b"])
    sums = tc.aggregate_expression(obj, group_by="group")
    assert list(sums.columns) == ["z", "b"]
    np.testing.assert_array_equal(sums["z"], counts[:, LABELS == "z"].sum(axis=1))


def test_no_normalization_leaves_the_sums_in_data():
    """The object had no ``data`` layer at all (#401)."""
    obj, _ = _object()
    obj.meta_data["group"] = np.where(LABELS == "z", "z", "b")
    bulk = tc.aggregate_expression(
        obj, group_by=["group", "half"], return_object=True, normalization_method=None)
    layers = bulk.assays["RNA"].layers
    np.testing.assert_array_equal(layers["data"].toarray(), layers["counts"].toarray())
    assert layers["data"] is not layers["counts"]


def test_a_column_the_object_lacks_is_an_error():
    """`seurat_annotations` gave the active identities, without a word. Seurat stops: "None of
    the requested variables were found"."""
    obj, _ = _object()
    for function in (tc.aggregate_expression, tc.average_expression):
        with pytest.raises(KeyError, match="'seurat_annotations' not found in meta_data"):
            function(obj, group_by="seurat_annotations")


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("function", [tc.aggregate_expression, tc.average_expression])
def test_one_gene_may_be_given_as_a_string(function):
    obj, _ = _object()
    pd.testing.assert_frame_equal(function(obj, group_by="half", features="g11"),
                                  function(obj, group_by="half", features=["g11"]))
