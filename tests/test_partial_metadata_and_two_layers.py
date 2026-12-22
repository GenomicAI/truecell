"""Two silent losses found with #195, each checked against Seurat 6.0.1.

`add_meta_data` blanked an existing column for every cell the new values did not
name, and the assay constructors dropped ``data`` when given ``counts`` too. The
reference is ``tests/data/make_partial_metadata_and_two_layers_reference.R``.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from truecell import create_assay5_object, create_truecell_object, write_lazy_matrix
from truecell.assay import create_assay_object
from truecell.lazy import is_lazy

REF = json.loads((Path(__file__).parent / "data" /
                  "partial_metadata_and_two_layers_r_reference.json").read_text())
CELLS = ["c1", "c2", "c3", "c4"]
SOME = ["c3", "c1"]
COUNTS = pd.DataFrame(REF["counts"], index=list("abc"), columns=CELLS, dtype=float)
LOGGED = np.log1p(COUNTS)
OTHER = pd.DataFrame(REF["other"], index=list("abc"), columns=CELLS, dtype=float)


def _object():
    obj = create_truecell_object(COUNTS)
    obj.meta_data["num"] = [10.0, 20.0, 30.0, 40.0]
    obj.meta_data["int"] = [1, 2, 3, 4]
    obj.meta_data["chr"] = ["w", "x", "y", "z"]
    obj.meta_data["fac"] = pd.Categorical(["u", "v", "u", "v"], categories=["v", "u"])
    return obj


def _as_r(column):
    """Values as R's ``as.character`` writes them."""
    return ["NA" if pd.isna(v) else f"{v:g}" if isinstance(v, float) else str(v)
            for v in column]


# ---------------------------------------------------------------------------
# add_meta_data over some of the cells
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("make", [
    lambda values: pd.Series(values, index=SOME), lambda values: dict(zip(SOME, values))])
@pytest.mark.parametrize("case,values,col", [
    ("num_into_num", [-3.0, -1.0], "num"),
    ("chr_into_chr", ["C", "A"], "chr"),
    ("chr_into_num", ["C", "A"], "num"),
    ("na_into_num", [np.nan, -1.0], "num"),
    ("chr_into_fac", ["u", "new"], "fac"),
    ("num_new", [-3.0, -1.0], "fresh"),
])
def test_cells_not_named_keep_their_values(make, case, values, col):
    obj = _object()
    obj.add_meta_data(make(values), col_name=col)
    assert _as_r(obj.meta_data[col]) == REF["meta"][case]["values"]
    if REF["meta"][case]["class"] == "numeric":
        assert obj.meta_data[col].dtype == np.float64


@pytest.mark.parametrize("case,value,col,held", [
    ("int_into_int", 7, "int", np.int64), ("int_into_num", 7, "num", np.float64),
    ("num_into_int", 7.5, "int", np.float64), ("lgl_into_int", True, "int", np.int64),
    ("int_into_chr", 7, "chr", str), ("num_into_chr", 7.0, "chr", str),
    ("lgl_into_chr", True, "chr", str)])
def test_one_named_cell_changes_no_other_and_no_type(case, value, col, held):
    """The new values were first spread over every cell, which made 7 into 7.0."""
    obj = _object()
    obj.add_meta_data({"c1": value}, col_name=col)
    assert _as_r(obj.meta_data[col]) == REF["meta"][case]["values"]
    if held is str:
        assert all(isinstance(v, str) for v in obj.meta_data[col])
    else:
        assert obj.meta_data[col].dtype == held


def test_a_data_frame_does_the_same_for_each_column():
    obj = _object()
    obj.add_meta_data(pd.DataFrame({"num": [-3.0, -1.0], "chr": ["C", "A"], "new": [7.0, 8.0]},
                                   index=SOME))
    for col in ("num", "chr", "new"):
        assert _as_r(obj.meta_data[col]) == REF["meta"][f"frame_{col}"]["values"]


def test_a_factor_does_not_blank_the_other_cells():
    """Seurat does, for a factor only: values lost without a word, so not copied."""
    assert REF["meta"]["fac_into_fac"]["values"] == ["v", "NA", "v", "NA"]
    obj = _object()
    obj.add_meta_data(pd.Series(pd.Categorical(["v", "w"], categories=["w", "v"]), index=SOME),
                      col_name="fac")
    assert list(obj.meta_data["fac"]) == ["w", "v", "v", "v"]
    assert list(obj.meta_data["fac"].cat.categories) == ["v", "u", "w"]

    assert REF["meta"]["fac_into_chr"]["values"] == ["A", "NA", "C", "NA"]
    obj.add_meta_data(pd.Series(pd.Categorical(["C", "A"]), index=SOME), col_name="chr")
    assert list(obj.meta_data["chr"]) == ["A", "x", "C", "z"]


def test_values_for_every_cell_replace_the_column():
    obj = _object()
    obj.add_meta_data(pd.Series([1, 2, 3, 4], index=CELLS[::-1]), col_name="num")
    assert list(obj.meta_data["num"]) == [4, 3, 2, 1]
    assert obj.meta_data["num"].dtype == np.int64


# ---------------------------------------------------------------------------
# counts and data together
# ---------------------------------------------------------------------------

def test_a_v3_assay_refuses_both():
    assert REF["two"]["v3_both"].startswith("Either 'counts' or 'data' must be missing")
    with pytest.raises(ValueError, match="Either 'counts' or 'data' must be missing"):
        create_assay_object(counts=COUNTS, data=LOGGED)


@pytest.mark.parametrize("case,counts,data,kw", [
    ("v5_both", COUNTS, LOGGED, {}),
    ("v5_min_cells", COUNTS, LOGGED, {"min_cells": 2}),
    ("v5_min_cells_differ", COUNTS, OTHER, {"min_cells": 2}),
    ("v5_min_features", COUNTS, LOGGED, {"min_features": 2}),
    ("v5_min_features_differ", COUNTS, OTHER, {"min_features": 2}),
    ("v5_genes_reordered", COUNTS, LOGGED.iloc[::-1], {}),
    ("v5_fewer_genes", COUNTS, LOGGED.loc[["a", "c"]], {}),
    ("v5_other_genes", COUNTS.loc[["a", "b"]], LOGGED.loc[["c", "a"]], {}),
])
def test_a_v5_assay_holds_both(case, counts, data, kw):
    want = REF["two"][case]
    assay = create_assay5_object(counts=counts, data=data, **kw)
    assert assay.features() == want["features"] and assay.cells() == want["cells"]
    assert list(assay.layers) == want["order"] and assay.default_layer == want["default"][0]
    for name, layer in want["layers"].items():
        held = pd.DataFrame(assay.layers[name].toarray(), index=assay.features(name),
                            columns=assay.cells(name))
        assert set(held.index) == set(layer["features"])
        assert set(held.columns) == set(layer["cells"])
        np.testing.assert_allclose(held.loc[layer["features"], layer["cells"]],
                                   layer["values"], rtol=1e-12)


@pytest.mark.parametrize("case,data", [
    ("v5_cells_reordered", LOGGED.iloc[:, ::-1]), ("v5_other_cells", LOGGED.iloc[:, :3])])
def test_the_two_need_the_same_cells(case, data):
    assert REF["two"][case]["error"] == "counts and data input should have the same cells"
    with pytest.raises(ValueError, match="should have the same cells"):
        create_assay5_object(counts=COUNTS, data=data)


def test_matrices_without_names_share_the_ones_given(tmp_path):
    counts, logged = sp.csc_matrix(COUNTS.to_numpy()), sp.csc_matrix(LOGGED.to_numpy())
    lazy = write_lazy_matrix(counts, tmp_path / "counts")
    assay = create_assay5_object(counts=lazy, data=logged, feature_names=list("abc"),
                                 cell_names=CELLS)
    assert is_lazy(assay.layers["counts"])
    assert assay.features("data") == list("abc") and assay.cells("data") == CELLS
    # One DataFrame names the other matrix.
    assert create_assay5_object(counts=COUNTS, data=logged).features("data") == list("abc")
    assert create_assay5_object(counts=counts, data=logged).features()[0] == "feature_0"
    with pytest.raises(ValueError, match="'data' has 2 genes for 3 names"):
        create_assay5_object(counts=counts, data=logged[:2], feature_names=list("abc"))
