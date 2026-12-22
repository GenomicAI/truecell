"""orig.ident and the identities, however the object is made (#268).

A DataFrame as counts, the spatial loaders and the pseudobulk functions are
compared with Seurat 6.0.1 (tests/data/make_orig_ident_sources_reference.R).
Seurat has no AnnData reader: from_anndata keeps the identities as_anndata
wrote, and otherwise follows CreateSeuratObject's rule for cell names.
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

DATA = Path(__file__).parent / "data"
R = json.loads((DATA / "orig_ident_sources_r_reference.json").read_text())
NAMES = ["S1_a", "S1_b", "S2_a", "S2_b"]
GENES = ["g1", "g2", "g3"]
COUNTS = np.array([[1, 3, 0, 1], [0, 0, 2, 1], [2, 1, 2, 0]], dtype=float)


def _describe(obj, columns=()):
    idents = pd.Categorical(obj.idents)
    return {"cells": obj.cell_names(), "genes": obj.feature_names(),
            "orig": [str(v) for v in obj.meta_data["orig.ident"]],
            "idents": [str(i) for i in idents], "levels": [str(c) for c in idents.categories],
            "project": obj.project_name,
            **{c: [str(v) for v in obj.meta_data[c]] for c in columns}}


def test_the_reference_is_seurat_6():
    assert R["versions"]["Seurat"] == "6.0.1"


# --- a DataFrame as counts --------------------------------------------------

FRAMES = {"named": ({}, NAMES), "barcodes": ({"project": "p"}, ["AAAC", "AAAG", "AAAT", "AACC"]),
          "filtered": ({"min_cells": 3, "min_features": 2}, NAMES)}


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("case", list(FRAMES))
def test_a_data_frame_names_its_genes_and_cells(case, use_v5):
    kw, columns = FRAMES[case]
    df = pd.DataFrame(COUNTS, index=GENES, columns=columns)
    assert _describe(tc.create_truecell_object(df, use_v5=use_v5, **kw)) == R["data_frames"][case]


@pytest.mark.parametrize("make", [tc.create_assay5_object, tc.create_assay_object])
@pytest.mark.parametrize("layer", ["counts", "data"])
def test_the_assay_constructors_read_a_data_frame_too(make, layer):
    assay = make(**{layer: pd.DataFrame(COUNTS, index=GENES, columns=NAMES)})
    assert (assay.features(), list(assay.cells())) == (GENES, NAMES)


def test_names_passed_win_over_a_data_frames_own():
    df = pd.DataFrame(COUNTS, index=GENES, columns=NAMES)
    obj = tc.create_truecell_object(df, cell_names=["w", "x", "y", "z"])
    assert (obj.feature_names(), obj.cell_names()) == (GENES, ["w", "x", "y", "z"])


def test_an_axis_pandas_numbered_has_no_names():
    """Generated names as for an array, and the project for every cell."""
    plain, frame = (tc.create_truecell_object(x, project="p")
                    for x in (COUNTS, pd.DataFrame(COUNTS)))
    assert _describe(frame) == _describe(plain)
    assert set(frame.meta_data["orig.ident"]) == {"p"}
    # Labels left by selecting from a numbered frame are names.
    part = tc.create_truecell_object(pd.DataFrame(COUNTS)[[1, 3]])
    assert part.cell_names() == ["1", "3"]


# --- the spatial loaders ----------------------------------------------------

LOADERS = {"cosmx": tc.load_cosmx, "merscope": tc.load_merscope, "xenium_csv": tc.load_xenium,
           "xenium_parquet": tc.load_xenium, "visium": tc.load_visium}


@pytest.mark.parametrize("name", list(LOADERS))
def test_the_loaders_give_seurats_project_and_identities(name):
    if name == "xenium_parquet":
        pytest.importorskip("pyarrow")
    path = DATA / "visium_h5" if name == "visium" else DATA / "loaders" / name
    got, r = _describe(LOADERS[name](path)), R["loaders"][name]
    for key in ("cells", "orig", "idents", "levels", "project"):
        assert got[key] == r[key], key
    if name == "merscope":  # plain ids, so the project is each cell's orig.ident
        named = LOADERS[name](path, project="slide1")
        assert set(named.meta_data["orig.ident"]) == {named.project_name} == {"slide1"}


# --- pseudobulk objects -----------------------------------------------------

def _pseudobulk_source(normalize=True):
    obj = tc.create_truecell_object(
        sp.csc_matrix(((np.arange(1, 41) * 7) % 11).reshape(8, 5).T.astype(float)),
        feature_names=[f"g{i}" for i in range(1, 6)], cell_names=[f"c{i}" for i in range(1, 9)],
        project="src")
    obj.meta_data["celltype"] = ["T", "B"] * 4
    obj.meta_data["donor"] = ["d1", "d1", "d2", "d2"] * 2
    obj.idents = pd.Categorical(["x"] * 4 + ["y"] * 4)
    if normalize:
        tc.normalize_data(obj)
    return obj


@pytest.mark.parametrize("run", R["pseudobulk"], ids=lambda r: f"{r['fn']}-{'+'.join(r['group_by'])}")
def test_pseudobulk_cells_are_the_groups_in_both_functions(run):
    fn = {"AverageExpression": tc.average_expression,
          "AggregateExpression": tc.aggregate_expression}[run["fn"]]
    out = fn(_pseudobulk_source(), group_by=run["group_by"], return_object=True)
    expected = {k: v for k, v in run.items() if k not in ("fn", "group_by")}
    assert _describe(out, [g for g in run["group_by"] if g != "ident"]) == expected


def test_averaging_without_a_data_layer_keeps_the_names():
    """Seurat loses the genes' and groups' names here (Feature1, Cell_1, and a
    celltype of "Cell"), which is where the Cell_1 names in #268 came from.
    truecell gives the same zeros, and the same warning, under the real names."""
    r = R["average_without_data"]
    assert r["cells"][0] == "Cell_1" and r["genes"][0] == "Feature1" and r["celltype"][0] == "Cell"
    with pytest.warns(UserWarning, match="No layers found"):
        out = tc.average_expression(_pseudobulk_source(normalize=False),
                                    group_by=["celltype", "donor"], return_object=True)
    assert out.cell_names() == ["B_d1", "B_d2", "T_d1", "T_d2"]
    assert out.feature_names() == ["g1", "g2", "g3", "g4", "g5"]
    assert list(out.meta_data["celltype"]) == ["B", "B", "T", "T"]
    assert out.get_assay().layer_data("counts").sum() == 0


# --- AnnData ----------------------------------------------------------------

def _anndata():
    return pytest.importorskip("anndata", reason="anndata not installed")


def _object(names=NAMES, **kw):
    return tc.create_truecell_object(sp.csc_matrix(COUNTS), feature_names=GENES,
                                     cell_names=names, **kw)


def _round_trip(obj, path=None):
    from truecell.compat.anndata import as_anndata, from_anndata

    adata = as_anndata(obj)
    if path is not None:
        adata.write_h5ad(path)
        adata = _anndata().read_h5ad(path)
    return from_anndata(adata)


@pytest.mark.parametrize("on_disk", [False, True])
def test_a_round_trip_keeps_identities_level_order_and_metadata(on_disk, tmp_path):
    _anndata()
    obj = _object(project="p")
    obj.idents = pd.Categorical(["T", "B", "B", "T"], categories=["T", "NK", "B"])
    back = _round_trip(obj, tmp_path / "a.h5ad" if on_disk else None)
    assert [str(i) for i in back.idents] == ["T", "B", "B", "T"]
    levels = list(back.idents.categories)
    assert [c for c in levels if c != "NK"] == ["T", "B"]      # not sorted
    assert list(back.meta_data) == list(obj.meta_data)         # no "ident" column left
    assert list(back.meta_data["orig.ident"]) == ["S1", "S1", "S2", "S2"]
    assert back.project_name == "p"


def test_a_round_trip_keeps_a_missing_identity():
    _anndata()
    obj = _object()
    obj.idents = pd.Categorical(["T", None, "B", "T"])
    assert list(pd.isna(_round_trip(obj).idents)) == [False, True, False, False]


def test_group_by_ident_follows_identities_set_after_a_round_trip():
    _anndata()
    back = _round_trip(_object())
    back.idents = pd.Categorical(["m", "n", "m", "n"])
    assert list(tc.aggregate_expression(back, group_by="ident").columns) == ["m", "n"]


@pytest.mark.parametrize("names, kw, expected", [
    (NAMES, {}, ["S1", "S1", "S2", "S2"]),
    (NAMES, {"names_field": 2}, ["a", "b", "a", "b"]),
    (["S1-a", "S1-b", "S2-a", "S2-b"], {"names_delim": "-"}, ["S1", "S1", "S2", "S2"]),
    (["AAAC", "AAAG", "AAAT", "AACC"], {}, ["SeuratProject"] * 4),
])
def test_a_fresh_anndata_gets_them_from_the_cell_names(names, kw, expected):
    from truecell.compat.anndata import from_anndata

    adata = _anndata().AnnData(X=sp.csr_matrix(COUNTS.T), obs=pd.DataFrame({"q": 1}, index=names),
                               var=pd.DataFrame(index=GENES))
    obj = from_anndata(adata, **kw)
    made = _object(names, **kw)
    assert list(obj.meta_data) == ["orig.ident", "q"]
    assert _describe(obj) == _describe(made)
    assert [str(i) for i in obj.idents] == expected
    assert "orig.ident" not in adata.obs  # the input is not changed


def test_an_orig_ident_in_obs_is_kept():
    from truecell.compat.anndata import from_anndata

    adata = _anndata().AnnData(X=sp.csr_matrix(COUNTS.T), var=pd.DataFrame(index=GENES),
                               obs=pd.DataFrame({"orig.ident": list("xxyy")}, index=NAMES))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        obj = from_anndata(adata)
    assert list(obj.meta_data["orig.ident"]) == list("xxyy")
    # As with meta_data in create_truecell_object, the identities are the names'.
    assert [str(i) for i in obj.idents] == ["S1", "S1", "S2", "S2"]
