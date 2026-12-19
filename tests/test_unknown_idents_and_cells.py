"""subset, which_cells and add_meta_data name what they cannot find (#194).

subset(idents=["typo"]) returned no cells and subset(idents=["A", "typo"])
dropped the typo without a word; add_meta_data with names that match no cell
added a column of missing values. Seurat 6.0.1 stops in all three: "Cannot find
the following identities in the object: typo" and "No cell overlap between new
meta data and Seurat object" (checked in R). Metadata that names only some
cells gives the others a missing value, silently, in both.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc


@pytest.fixture
def obj():
    rng = np.random.default_rng(0)
    o = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(2.0, (20, 12)).astype(float)),
        feature_names=[f"g{i}" for i in range(20)], cell_names=[f"c{i}" for i in range(12)])
    o.idents = pd.Categorical(["A"] * 4 + ["B"] * 4 + ["0"] * 4)
    return o


def test_an_unknown_identity_stops_subset(obj):
    with pytest.raises(KeyError, match="Cannot find the following identities in the object: typo"):
        obj.subset(idents=["typo"])
    with pytest.raises(KeyError, match="typo"):
        obj.subset(idents="typo")


def test_a_known_and_an_unknown_identity_stop_subset_rather_than_drop_one(obj):
    with pytest.raises(KeyError, match=r"identities in the object: typo, other'$"):
        obj.subset(idents=["A", "typo", "other"])


def test_which_cells_stops_on_an_unknown_identity(obj):
    with pytest.raises(KeyError, match="typo"):
        tc.generics.which_cells(obj, ident=["B", "typo"])
    assert tc.generics.which_cells(obj, ident=["B"]) == [f"c{i}" for i in range(4, 8)]


def test_known_identities_still_subset_and_a_number_finds_its_text(obj):
    assert obj.subset(idents=["A", "B"]).cell_names() == [f"c{i}" for i in range(8)]
    assert obj.subset(idents=[0]).cell_names() == [f"c{i}" for i in range(8, 12)]
    assert obj.subset(idents=0).cell_names() == [f"c{i}" for i in range(8, 12)]


@pytest.mark.parametrize("make", [
    lambda: pd.Series(range(12), index=[f"other{i}" for i in range(12)], name="x"),
    lambda: {f"other{i}": i for i in range(12)},
    lambda: pd.DataFrame({"x": range(12)}, index=[f"other{i}" for i in range(12)]),
    lambda: pd.Series(range(12), name="x"),
], ids=["series", "dict", "frame", "series-by-position"])
def test_metadata_that_names_no_cell_stops(obj, make):
    with pytest.raises(ValueError, match="No cell overlap between new meta data"):
        obj.add_meta_data(make(), col_name="x")
    assert "x" not in obj.meta_data.columns


def test_metadata_that_names_some_cells_leaves_the_rest_missing_without_a_word(obj):
    values = pd.Series([1.0, 2.0, 3.0], index=["c0", "c5", "elsewhere"], name="x")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        obj.add_meta_data(values)
    column = obj.meta_data["x"]
    assert column["c0"] == 1.0 and column["c5"] == 2.0
    assert int(column.isna().sum()) == 10


def test_metadata_by_position_still_works(obj):
    obj.add_meta_data(list(range(12)), col_name="pos")
    assert obj.meta_data["pos"].tolist() == list(range(12))
