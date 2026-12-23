"""create_truecell_object on data=, empty results and unmatched metadata (#252).

Every case is run against Seurat 6.0.1 by
tests/data/make_create_object_rules_reference.R. Counting entries above zero,
and the v5 assay for counts on disk, are in test_create_stored_zeros.py.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc

R = json.loads((Path(__file__).parent / "data"
                / "create_object_rules_r_reference.json").read_text())
GENES = ["g1", "g2", "g3", "g4"]
CELLS = ["c1", "c2", "c3", "c4"]
M = np.array([[1, 0, 3, 0], [0, 1, 1, 0], [0, 0, 0, 1], [2, 1, 1, 1]], dtype=float)
NO_FILTER = "No filtering performed if passing to data rather than counts"


def _run(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [str(x.message) for x in w if x.category is UserWarning]


def _filtered(run):
    kw = {"feature_names": GENES, "cell_names": CELLS,
          "min_cells": run["min_cells"], "min_features": run["min_features"]}
    if run["what"] == "object":
        return _run(tc.create_truecell_object, sp.csc_matrix(M),
                    use_v5=run["version"] == "v5", **kw)
    make = tc.create_assay5_object if run["version"] == "v5" else tc.create_assay_object
    return _run(make, **{run["what"].removeprefix("assay_"): sp.csc_matrix(M)}, **kw)


def _one_left(run):
    """Seurat's filters drop to a vector when one gene or cell is left, and stop."""
    return (run["min_cells"], run["min_features"]) in ((4, 0), (0, 3))


def _id(r):
    return f"{r['version']}-{r['what']}-cells{r['min_cells']}-features{r['min_features']}"


def test_the_reference_is_seurat_6():
    assert R["versions"]["Seurat"] == "6.0.1"


@pytest.mark.parametrize("run", [r for r in R["filters"] if r["error"] is None], ids=_id)
def test_filters_keep_what_seurat_keeps(run):
    if run["what"] == "object" and not run["genes"]:
        # CreateSeuratObject returns a 0 x 0 v3 object when both filters empty it.
        with pytest.raises(ValueError, match="No cells left"):
            _filtered(run)
        return
    out, warned = _filtered(run)
    assay = out.get_assay() if run["what"] == "object" else out
    assert assay.features() == run["genes"]
    assert list(assay.cells()) == run["cells"]
    assert warned == run["warnings"]


@pytest.mark.parametrize("run", [r for r in R["filters"] if r["error"] and not _one_left(r)],
                         ids=_id)
def test_filters_that_leave_nothing_stop_as_seurat_does(run):
    kind = "genes" if run["min_features"] == 0 else "cells"
    with pytest.raises(ValueError, match=f"No {kind} left"):
        _filtered(run)


@pytest.mark.parametrize("run", [r for r in R["filters"] if r["error"] and _one_left(r)], ids=_id)
def test_one_gene_or_cell_left_is_kept(run):
    out, _ = _filtered(run)
    assay = out.get_assay() if run["what"] == "object" else out
    assert (assay.features() == ["g4"]) if run["min_cells"] else (list(assay.cells()) == ["c3"])


def test_nothing_left_stops_for_counts_on_disk(tmp_path):
    lazy = tc.write_lazy_matrix(sp.csc_matrix(M), tmp_path / "counts")
    with pytest.raises(ValueError, match="No genes left"):
        tc.create_truecell_object(lazy, feature_names=GENES, cell_names=CELLS, min_cells=9)


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("shape, kind", [((0, 3), "genes"), ((3, 0), "cells")])
def test_an_empty_matrix_stops(shape, kind, use_v5):
    with pytest.raises(ValueError, match=f"has no {kind}"):
        tc.create_truecell_object(sp.csc_matrix(shape), use_v5=use_v5)


def _text(values):
    return [None if pd.isna(v) else f"{v:g}" if isinstance(v, (int, float)) else str(v)
            for v in values.astype(object)]


def _with_meta(case, **kw):
    given = R["meta_data"][case]["input"]
    # An empty list of columns comes back from R as a list, not a dict.
    md = pd.DataFrame(dict(given["columns"]), index=given["index"])
    for col in md.columns:
        try:
            md[col] = pd.to_numeric(md[col])
        except ValueError:
            pass
    counts, cells = M, CELLS
    if case == "only_a_filtered_cell":
        counts, cells, kw = np.column_stack([M, np.ones(4)]), [*CELLS, "c5"], {**kw, "min_features": 3}
    return _run(tc.create_truecell_object, sp.csc_matrix(counts), feature_names=GENES,
                cell_names=cells, meta_data=md, **kw)


# Seurat adds this one by position; see the next test.
BY_POSITION = "none_two_columns_same_length"


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("case", [c for c in R["meta_data"] if c != BY_POSITION])
def test_meta_data_is_matched_as_seurat_matches_it(case, use_v5):
    r = R["meta_data"][case]
    obj, warned = _with_meta(case, use_v5=use_v5)
    assert {c: _text(obj.meta_data[c]) for c in obj.meta_data} == r["meta"]
    assert len(warned) == len(r["warnings"])
    assert all("No cell overlap" in w for w in warned)


def test_meta_data_that_names_no_cell_is_never_added_by_position():
    """Seurat adds a data frame of several columns by position when it has as
    many rows as cells, without a word, though none of its names match. That can
    give each cell another's values, so truecell leaves it out with a warning."""
    assert R["meta_data"][BY_POSITION]["meta"]["a"] == ["1", "2", "3", "4"]
    assert R["meta_data"][BY_POSITION]["warnings"] == []
    obj, warned = _with_meta(BY_POSITION)
    assert list(obj.meta_data) == ["orig.ident", "nCount_RNA", "nFeature_RNA"]
    assert len(warned) == 1 and "'a', 'b' not added" in warned[0]


def test_a_categorical_over_some_cells_keeps_the_other_cells_values():
    """Seurat's factor method blanks the cells a factor does not name, though its
    character method keeps them; truecell keeps them either way."""
    md = pd.DataFrame({"orig.ident": pd.Categorical(["p", "q"])}, index=["c1", "c3"])
    obj = tc.create_truecell_object(sp.csc_matrix(M), feature_names=GENES, cell_names=CELLS,
                                    meta_data=md)
    assert list(obj.meta_data["orig.ident"]) == ["p", "SeuratProject", "q", "SeuratProject"]


@pytest.mark.parametrize("use_v5", [True, False])
def test_integer_cell_labels_name_cells(use_v5):
    """The counts' columns become the text "11", "12"; meta_data's index is read alike (#402)."""
    counts = pd.DataFrame(np.arange(1, 13).reshape(4, 3), index=list("abcd"), columns=[11, 12, 13])
    md = pd.DataFrame({"batch": ["x", "y"]}, index=[13, 11])
    obj = tc.create_truecell_object(counts, meta_data=md, use_v5=use_v5)
    assert obj.cell_names() == ["11", "12", "13"]
    got = obj.meta_data["batch"]
    assert got["11"] == "y" and got["13"] == "x" and pd.isna(got["12"])
    assert md.index.tolist() == [13, 11]


@pytest.mark.parametrize("v5", [True, False])
def test_missing_counts_are_announced(v5):
    """Seurat takes them, and FindVariableFeatures stops. Every step ran here, without a message."""
    table = pd.DataFrame.sparse.from_spmatrix(sp.csc_matrix(M), GENES, CELLS)
    gaps = pd.DataFrame(M, GENES, CELLS).mask(M == 0)          # what pandas 3 makes of `table`
    with pytest.warns(UserWarning, match="counts has 7 missing or infinite values"):
        tc.create_truecell_object(gaps, use_v5=v5)
    if table.isna().to_numpy().any():
        with pytest.warns(UserWarning, match="give the matrix itself"):
            tc.create_truecell_object(table, use_v5=v5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        obj = tc.create_truecell_object(pd.DataFrame(M, GENES, CELLS), use_v5=v5)
    store = obj.assays["RNA"].set_layer_data if v5 else obj.assays["RNA"].set_assay_data
    with pytest.warns(UserWarning, match="counts has 7 missing .* mean nothing.$") as caught:
        store("counts", sp.csc_matrix(gaps.to_numpy()))        # no table, so no advice on tables
    assert caught[0].filename == __file__


@pytest.mark.parametrize("v5", [True, False])
@pytest.mark.parametrize("dtype", ["Int64", "Float64", object])
def test_tables_with_pandas_own_numbers_are_read(v5, dtype):
    """They stopped with "scipy.sparse does not support dtype object"."""
    table = pd.DataFrame(M, GENES, CELLS).astype(dtype)
    obj = tc.create_truecell_object(table, use_v5=v5)
    assay = obj.assays["RNA"]
    np.testing.assert_array_equal(assay.layer_data("counts").toarray(), M)
    (assay.set_layer_data if v5 else assay.set_assay_data)("data", table.iloc[:, ::-1])
    stored = assay.layer_data("data")
    assert np.asarray(stored.toarray() if sp.issparse(stored) else stored).dtype == np.float64
