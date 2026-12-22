"""orig.ident and the identities come from the cell names, as Seurat's (#187, #253).

create_truecell_object set every cell's orig.ident and identity to the
project name. CreateSeuratObject takes field `names.field` of each name split
on `names.delim` (a regular expression), and falls back to the project name
when a name lacks the field (with a warning) or when the fields give more than
100 values, none, or one per cell. Every case here is Seurat 6.0.1's answer,
from tests/data/make_orig_ident_reference.R.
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

R = json.loads((Path(__file__).parent / "data" / "orig_ident_r_reference.json").read_text())
CASES = [k for k in R if k != "versions"]


def _make(args, use_v5=True):
    names = args["names"]
    kw = {"use_v5": use_v5}
    if "names.field" in args:
        kw["names_field"] = args["names.field"][0]
    if "names.delim" in args:
        kw["names_delim"] = args["names.delim"][0]
    if "project" in args:
        kw["project"] = args["project"][0]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        obj = tc.create_truecell_object(sp.csc_matrix(np.ones((3, len(names)))),
                                        feature_names=["g1", "g2", "g3"], cell_names=names, **kw)
    warned = any("NA values for initial cell identities" in str(x.message) for x in w)
    return obj, warned


def test_the_reference_is_seurat_6():
    assert R["versions"]["Seurat"] == "6.0.1"


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("use_v5", [True, False])
def test_orig_ident_and_identities_are_seurats(case, use_v5):
    r = R[case]
    obj, warned = _make(r["args"], use_v5)
    assert type(obj.get_assay()).__name__ == ("Assay5" if use_v5 else "Assay")
    orig = obj.meta_data["orig.ident"]
    assert list(orig.astype(str)) == r["orig"]
    assert list(orig.cat.categories) == r["levels"]
    idents = pd.Categorical(obj.idents)
    assert [str(i) for i in idents] == r["idents"]
    assert list(idents.categories) == r["id_levels"]
    assert warned == r["warned"][0]


def test_generated_names_keep_the_project():
    """With no cell_names the names are made up (cell_0, ...); Seurat needs
    real names, so there is nothing to read and the project is kept."""
    obj = tc.create_truecell_object(sp.csc_matrix(np.ones((3, 4))), project="p")
    assert set(obj.meta_data["orig.ident"]) == {"p"}


def test_a_meta_data_orig_ident_column_replaces_the_column_not_the_identities():
    names = ["S1_a", "S1_b", "S2_a", "S2_b"]
    md = pd.DataFrame({"orig.ident": ["x", "x", "y", "y"]}, index=names)
    obj = tc.create_truecell_object(sp.csc_matrix(np.ones((3, 4))), feature_names=["g1", "g2", "g3"],
                                    cell_names=names, meta_data=md)
    assert list(obj.meta_data["orig.ident"]) == ["x", "x", "y", "y"]
    assert [str(i) for i in obj.idents] == ["S1", "S1", "S2", "S2"]


def test_identities_are_read_after_the_cell_filter():
    """Seurat filters first: a sample whose cells are all removed leaves no level."""
    counts = np.ones((3, 6))
    counts[:, 4:] = 0
    names = ["A_1", "A_2", "B_1", "B_2", "C_1", "C_2"]
    obj = tc.create_truecell_object(sp.csc_matrix(counts), feature_names=["g1", "g2", "g3"],
                                    cell_names=names, min_features=1)
    assert list(obj.meta_data["orig.ident"].cat.categories) == ["A", "B"]


def test_names_field_counts_from_one():
    with pytest.raises(ValueError, match="counts from 1"):
        tc.create_truecell_object(sp.csc_matrix(np.ones((3, 2))), cell_names=["a_1", "b_2"],
                                  names_field=0)


# Seurat 6.0.1's AggregateExpression / AverageExpression(return.seurat = TRUE)
# on 8 cells, celltype T/B alternating, donor d1 d1 d2 d2 repeated, identities
# x x x x y y y y: Idents are the group labels, orig.ident the labels or, with
# "ident" in group.by, the identity field, and the project "Aggregate" or
# "Average". (Seurat's AverageExpression also renames the pseudo-cells
# Cell_1..; truecell keeps the labels.)
PSEUDOBULK_R = {
    ("celltype", "donor"): (["B_d1", "B_d2", "T_d1", "T_d2"], ["B_d1", "B_d2", "T_d1", "T_d2"]),
    ("donor", "ident"): (["d1_x", "d1_y", "d2_x", "d2_y"], ["x", "y", "x", "y"]),
    ("celltype",): (["B", "T"], ["B", "T"]),
}


def _pseudobulk_source():
    obj = tc.create_truecell_object(
        sp.csc_matrix(np.random.default_rng(1).poisson(5, (5, 8)).astype(float)),
        feature_names=[f"g{i}" for i in range(1, 6)], cell_names=[f"c{i}" for i in range(1, 9)],
        project="src")
    obj.meta_data["celltype"] = ["T", "B"] * 4
    obj.meta_data["donor"] = ["d1", "d1", "d2", "d2"] * 2
    obj.idents = pd.Categorical(["x"] * 4 + ["y"] * 4)
    return obj


@pytest.mark.parametrize("group_by", list(PSEUDOBULK_R))
@pytest.mark.parametrize("fn, project", [(tc.aggregate_expression, "Aggregate"),
                                          (tc.average_expression, "Average")])
def test_pseudobulk_objects_take_seurats_identities(group_by, fn, project):
    idents, orig = PSEUDOBULK_R[group_by]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = fn(_pseudobulk_source(), group_by=list(group_by), return_object=True)
    assert [str(i) for i in out.idents] == idents
    assert list(pd.Categorical(out.idents).categories) == sorted(idents)
    assert list(out.meta_data["orig.ident"]) == orig
    assert out.project_name == project
