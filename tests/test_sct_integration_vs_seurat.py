"""SCTransformed samples integrated as Seurat 6.0.1 does (#486, #487, #488).

``prep_sct_integration``, the SCT option of the anchor functions and of ``integrate_layers``,
and samples with different genes. truecell fits its own models from the same counts; Seurat ran
with exact neighbours and an exact SVD. Regenerate with:

    Rscript tests/data/make_sct_integration_reference.R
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
from truecell.io import read_10x
from truecell.sct_residuals import _whole_rows

DATA = Path(__file__).parent / "data"
R = json.loads((DATA / "sct_integration_r_reference.json").read_text())
LISTED, CELLS = R["listed"], [c for own in R["cells"] for c in own]
GENES = LISTED["genes"]
SCT = {"normalization_method": "SCT"}


def _make(i, without=()):
    counts, genes, cells = read_10x(DATA / "integration")
    keep = [k for k, g in enumerate(genes) if g not in set(without)]
    at = [cells.index(c) for c in R["cells"][i]]
    return tc.create_truecell_object(
        sp.csc_matrix(counts)[keep][:, at], feature_names=[genes[k] for k in keep],
        cell_names=R["cells"][i],
        meta_data=pd.DataFrame({"batch": "abc"[i]}, index=R["cells"][i]))


def _fit(obj, n=60, **options):
    return tc.sctransform(obj, n_features=n, **options)


def _split_fit(without=(), **options):
    parts = [_make(i, without if i == 1 else ()) for i in range(3)]
    obj = parts[0].merge(parts[1:])
    obj.assays["RNA"] = obj.assays["RNA"].split_layers(obj.meta_data["batch"], layer="counts")
    return _fit(obj, **options)


def _merged_fit(without=()):
    parts = [_fit(_make(i, without if i == 1 else ())) for i in range(3)]
    obj = parts[0].merge(parts[1:])
    obj.assays["SCT"].variable_features = tc.select_sct_integration_features(obj, 60)
    return obj


def _dense(assay, layer, genes, cells=None):
    block = assay.layer_data(layer).tocsr() if sp.issparse(assay.layer_data(layer)) \
        else np.asarray(assay.layer_data(layer))
    v5 = hasattr(assay, "layers")
    rows = assay.features(layer) if v5 else assay.features()
    columns = assay.cells(layer) if v5 else assay.cells()
    out = block[[rows.index(g) for g in genes]][:, [columns.index(c) for c in cells or columns]]
    return out.toarray() if sp.issparse(out) else out


@pytest.fixture(scope="module")
def objects():
    return [_fit(_make(i)) for i in range(3)]


@pytest.fixture(scope="module")
def ready(objects):
    out = tc.prep_sct_integration(objects, anchor_features=GENES)
    for obj in out:
        tc.run_pca(obj, n_pcs=10, features=GENES)
    return out


OPTIONS = {"cca": {"k_filter": 30}, "unfiltered": {"k_filter": None},
           "reference": {"k_filter": 30, "reference": 0}, "rpca": {"reduction": "rpca"}}


@pytest.fixture(scope="module")
def anchors(ready):
    return {name: tc.find_integration_anchors(ready, GENES, dims=10, **SCT, **options)
            for name, options in OPTIONS.items()}


@pytest.fixture(scope="module")
def layered():
    out = {"split": _split_fit(), "merged": _merged_fit()}
    for obj in out.values():
        tc.run_pca(obj, n_pcs=10)
    return out


# ------------------------------------------------------------------ prep_sct_integration

def test_the_anchor_genes_are_seurats(objects):
    assert R["versions"]["Seurat"] == "6.0.1"
    assert [o.assays["SCT"].variable_features for o in objects] == LISTED["variable"]
    assert tc.select_integration_features(objects, nfeatures=50) == GENES


@pytest.mark.parametrize("clip", [None, (-1, 2)])
def test_every_object_gets_every_anchor_genes_residuals(objects, clip):
    before = [o.assays["SCT"].features("scale.data") for o in objects]
    assert any(set(GENES) - set(genes) for genes in before)        # there is something to add
    out = tc.prep_sct_integration(objects, anchor_features=GENES, clip_range=clip)
    theirs_of = zip(out, LISTED["residuals"]) if clip is None else [(out[1], LISTED["clipped"][0])]
    for obj, theirs in theirs_of:
        assert obj.assays["SCT"].features("scale.data") == GENES
        np.testing.assert_allclose(_dense(obj.assays["SCT"], "scale.data", GENES), theirs, atol=1e-6)
    assert [o.assays["SCT"].features("scale.data") for o in objects] == before
    # A number chooses the same genes.
    assert tc.prep_sct_integration(objects, anchor_features=50)[0].assays["SCT"].features(
        "scale.data") == GENES


def test_the_objects_given_are_not_changed(objects):
    for obj in objects:
        obj.active_assay = "RNA"
    try:
        out = tc.prep_sct_integration(objects, assay="SCT", anchor_features=GENES)
        assert {o.active_assay for o in objects} == {"RNA"}
        assert {o.active_assay for o in out} == {"SCT"}
        tc.run_pca(out[0], n_pcs=5, features=GENES)
        out[0].meta_data["new"] = 1
        assert not objects[0].reductions and "new" not in objects[0].meta_data
    finally:
        for obj in objects:
            obj.active_assay = "SCT"


def test_prep_says_what_is_wrong(objects):
    plain = _make(0)
    with pytest.raises(ValueError, match=r"Object 1: Assay 'RNA' was not made by sctransform"):
        tc.prep_sct_integration([objects[0], plain], anchor_features=GENES)
    with pytest.raises(KeyError, match="Object 0: The object has no assay 'nope'"):
        tc.prep_sct_integration(objects, assay="nope", anchor_features=GENES)
    with pytest.raises(ValueError, match="assay has 2 names for 3 objects"):
        tc.prep_sct_integration(objects, assay=["SCT", "SCT"], anchor_features=GENES)
    with pytest.raises(ValueError, match="Object 0 cannot have residuals for 1 of the 3 .*: nope"):
        tc.prep_sct_integration(objects, anchor_features=[*GENES[:2], "nope"])


# ------------------------------------------------------------------ anchors, IntegrateData

@pytest.mark.parametrize("name", OPTIONS)
def test_the_anchors_are_seurats(anchors, name):
    ours, theirs = anchors[name].anchors, LISTED["anchors"][name]
    keys = ["dataset1", "cell1", "dataset2", "cell2"]
    scores = dict(zip(zip(*(ours[k] for k in keys)), ours["score"]))
    seurat = dict(zip(zip(*(theirs[k] for k in keys)), theirs["score"]))
    assert set(scores) == set(seurat) and len(seurat) > 50
    np.testing.assert_allclose([scores[p] for p in seurat], list(seurat.values()), atol=1e-7)


def test_the_filter_drops_anchors_and_reads_the_residuals(anchors, ready):
    assert len(anchors["cca"].anchors) < len(anchors["unfiltered"].anchors)
    on_data = tc.find_integration_anchors(ready, GENES, dims=10, scale=False, k_filter=30)
    assert len(on_data.anchors) != len(anchors["cca"].anchors)


@pytest.mark.parametrize("name", ["cca", "reference", "rpca"])
def test_the_integrated_residuals_are_seurats(anchors, name):
    theirs = LISTED["integrated"][name]
    out = tc.integrate_data(anchors[name], k_weight=20)
    assay = out.assays["integrated"]
    for layer in ("data", "scale.data"):
        np.testing.assert_allclose(_dense(assay, layer, theirs["some"], CELLS), theirs[layer],
                                   atol=1e-6)
    assert out.active_assay == "integrated" and assay.variable_features == theirs["variable"]
    # The model of the dataset the others were corrected onto.
    model, = assay.misc["SCTModel.list"].items()
    assert [model[0]] == theirs["models"]
    assert set(model[1]["cell_attributes"].index) == set(theirs["model_cells"])
    tc.run_pca(out, n_pcs=5)


def test_genes_that_are_not_anchors_get_residuals_first(anchors, ready):
    wider = LISTED["wider"]
    more = wider["more"]
    before = [o.assays["SCT"].features("scale.data") for o in ready]
    assert more and not set(more) & set(before[0])
    out = tc.integrate_data(anchors["cca"], k_weight=20, features_to_integrate=[*GENES, *more])
    assay = out.assays["integrated"]
    assert set(assay.features("data")) == set(wider["genes"])
    np.testing.assert_allclose(_dense(assay, "data", more, CELLS), wider["data"], atol=1e-6)
    # The anchor genes keep their values, and the objects given are not changed.
    plain = tc.integrate_data(anchors["cca"], k_weight=20).assays["integrated"]
    np.testing.assert_allclose(_dense(assay, "data", GENES, CELLS),
                               _dense(plain, "data", GENES, CELLS), atol=1e-12)
    assert [o.assays["SCT"].features("scale.data") for o in ready] == before
    with pytest.warns(UserWarning, match="1 of the 51 features_to_integrate .*nope"):
        tc.integrate_data(anchors["cca"], k_weight=20, features_to_integrate=[*GENES, "nope"])


def test_integrate_data_renames_the_models_cells(anchors):
    out = tc.integrate_data(anchors["reference"], k_weight=20, add_cell_ids=["x", "y", "z"])
    model = out.assays["integrated"].misc["SCTModel.list"]["refmodel"]
    assert set(model["cell_attributes"].index) == {f"x_{c}" for c in R["cells"][0]}


def test_the_anchors_method_is_used_unless_another_is_named(anchors):
    kept = tc.integrate_data(anchors["cca"], k_weight=20)
    named = tc.integrate_data(anchors["cca"], k_weight=20, **SCT)
    other = tc.integrate_data(anchors["cca"], k_weight=20, normalization_method="LogNormalize")
    values = [_dense(o.assays["integrated"], "data", GENES) for o in (kept, named, other)]
    np.testing.assert_array_equal(values[0], values[1])
    assert not np.allclose(values[0], values[2])
    with pytest.raises(ValueError, match="must be one of LogNormalize, SCT, not 'sct'"):
        tc.integrate_data(anchors["cca"], normalization_method="sct")


def test_skipping_the_preparation_is_an_error(objects, ready):
    find = tc.find_integration_anchors
    with pytest.raises(ValueError, match=r"has no residuals for \d+ of the 50.*prep_sct_int"):
        find(objects, GENES, dims=10, **SCT)
    with pytest.raises(ValueError, match="has no residuals for 1 of the 51"):
        find(ready, [*GENES, "another"], dims=10, **SCT)
    with pytest.raises(ValueError, match="needs the anchor features by name"):
        find(ready, dims=10, **SCT)
    with pytest.raises(ValueError, match=r"active assay \('RNA'\) was not made by sctransform"):
        find([_make(0), _make(1)], GENES, dims=10, **SCT)
    with pytest.raises(ValueError, match="must be one of LogNormalize, SCT, not 'sct'"):
        find(ready, GENES, normalization_method="sct")


# ------------------------------------------------------------------ integrate_layers

def _up_to_sign(ours, theirs):
    theirs = np.asarray(theirs)
    return ours * np.sign((ours * theirs).sum(axis=0))


@pytest.mark.parametrize("route", ["split", "merged"])
@pytest.mark.parametrize("method", ["cca", "rpca"])
def test_integrate_layers_is_seurats(layered, route, method):
    obj = layered[route]
    tc.integrate_layers(obj, method=method, group_by="batch", dims=10, k_weight=20, **SCT)
    for name, theirs in (("pca", R["layers"][route]["pca"]), (method, R["layers"][route][method])):
        dr = obj.reductions[name]
        ours = dr.cell_embeddings[[dr.cells().index(c) for c in CELLS]]
        np.testing.assert_allclose(_up_to_sign(ours, theirs), theirs, atol=2e-5)


def test_without_the_option_the_result_stays_and_a_warning_names_it(layered):
    obj = layered["split"]
    with pytest.warns(UserWarning, match="normalization_method='SCT' finds the anchors"):
        tc.integrate_layers(obj, method="cca", group_by="batch", dims=10, k_weight=20,
                            new_reduction="plain")
    tc.integrate_layers(obj, method="cca", group_by="batch", dims=10, k_weight=20, **SCT)
    assert not np.allclose(obj.reductions["plain"].cell_embeddings,
                           obj.reductions["cca"].cell_embeddings)


def test_integrate_layers_with_named_genes(layered):
    obj = layered["split"]
    held = obj.assays["SCT"].features("scale.data")
    with pytest.warns(UserWarning, match=r"1 of the 41 anchor features have no residuals.*nope"):
        tc.integrate_layers(obj, method="cca", group_by="batch", dims=10, k_weight=20,
                            anchor_features=[*held[:40], "nope"], new_reduction="some", **SCT)
    with pytest.raises(ValueError, match="None of the 1 anchor features has residuals"):
        tc.integrate_layers(obj, method="cca", group_by="batch", anchor_features="nope", **SCT)
    with pytest.raises(ValueError, match="must be one of LogNormalize, SCT, not 'sct'"):
        tc.integrate_layers(obj, group_by="batch", normalization_method="sct")
    with pytest.raises(ValueError, match="'RNA' was not made by sctransform"):
        tc.integrate_layers(obj, method="cca", group_by="batch", assay="RNA", **SCT)


# ------------------------------------------------------------------ samples with other genes

def _check_assay(obj, theirs):
    assay = obj.assays["SCT"]
    assert assay.features() == theirs["genes"]
    assert assay.variable_features == theirs["variable"]
    assert assay.features("scale.data") == theirs["scaled"]
    assert [list(m["feature_attributes"].index) for m in assay.misc["SCTModel.list"].values()
            ] == theirs["models"]
    np.testing.assert_allclose(_dense(assay, "scale.data", theirs["scaled_values"], CELLS),
                               theirs["residuals"], atol=1e-6)
    np.testing.assert_array_equal(
        _dense(assay, "counts", theirs["genes"], CELLS).sum(axis=0), theirs["counts"])


@pytest.mark.parametrize("route", ["split", "merged"])
def test_genes_a_sample_lacks_are_left_out_as_in_seurat_and_named(route):
    theirs = R["different"]
    make = _split_fit if route == "split" else _merged_fit
    with pytest.warns(UserWarning, match="have no residuals, because the model of another") as said:
        obj = make(theirs["without"])
    text = " ".join(str(w.message) for w in said)
    assert all(g in text for g in theirs["without"]) and "fill_missing=True" in text
    _check_assay(obj, theirs[route])
    assert not set(theirs["without"]) & set(theirs[route]["scaled"])


def test_the_same_genes_give_no_warning():
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*have no residuals, because")
        # Each batch has two genes that hardly any cell of another has.
        own = [f"G{k}" for k in range(151, 157)]
        parts = [_make(i, own) for i in range(3)]
        obj = parts[0].merge(parts[1:])
        obj.assays["RNA"] = obj.assays["RNA"].split_layers(obj.meta_data["batch"], layer="counts")
        _fit(obj)
        fitted = [_fit(p) for p in parts]
        fitted[0].merge(fitted[1:])


def test_the_two_routes_agree():
    """Same models and corrected counts. The residuals differ by the clip alone: the square
    root of a 30th of the cells, all of them or the sample's own."""
    without = R["different"]["without"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, b = _split_fit(without), _merged_fit(without)
        wide = [_fit(_make(i, without if i == 1 else ()), clip_range=(-50, 50)) for i in range(3)]
        wide = wide[0].merge(wide[1:])
        split = _split_fit(without, clip_range=(-50, 50))
    for x, y in zip(a.assays["SCT"].misc["SCTModel.list"].values(),
                    b.assays["SCT"].misc["SCTModel.list"].values()):
        pd.testing.assert_frame_equal(x["feature_attributes"], y["feature_attributes"])
        assert x["median_umi"] == y["median_umi"]
    genes = a.assays["SCT"].features()
    assert set(genes) == set(b.assays["SCT"].features())
    np.testing.assert_array_equal(_dense(a.assays["SCT"], "counts", genes, CELLS),
                                  _dense(b.assays["SCT"], "counts", genes, CELLS))
    assert (set(a.assays["SCT"].features("scale.data"))
            == set(b.assays["SCT"].features("scale.data")))
    scaled = split.assays["SCT"].features("scale.data")
    np.testing.assert_allclose(_dense(split.assays["SCT"], "scale.data", scaled, CELLS),
                               _dense(wide.assays["SCT"], "scale.data", scaled, CELLS), atol=1e-12)


@pytest.mark.parametrize("route", ["split", "merged"])
def test_fill_missing_keeps_them_with_zero_where_they_are_lacking(route):
    without = R["different"]["without"]
    lacking = R["cells"][1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = (_split_fit if route == "split" else _merged_fit)(without)
        if route == "split":
            obj = _split_fit(without, fill_missing=True)
        else:
            obj = _merged_fit(without)
            assert set(without) & set(tc.select_sct_integration_features(obj, 60, every_model=False))
            assert not set(without) & set(tc.select_sct_integration_features(obj, 60))
            tc.get_residual(obj, without, fill_missing=True)
    assay, before = obj.assays["SCT"], plain.assays["SCT"]
    values = _dense(assay, "scale.data", without)
    in_b = np.isin(assay.cells("scale.data"), lacking)
    assert not values[:, in_b].any() and (values[:, ~in_b] != 0).all()
    np.testing.assert_allclose(values[:, ~in_b].mean(axis=1), 0, atol=0.1)
    # In the assay's gene order, and nothing else changed.
    scaled = assay.features("scale.data")
    assert scaled == [g for g in assay.features() if g in set(scaled)]
    genes = before.features("scale.data")
    np.testing.assert_array_equal(_dense(assay, "scale.data", genes), _dense(before, "scale.data", genes))
    # They stay when others are added, and integrate_layers takes them.
    more = next(g for g in assay.features() if g not in set(scaled)
                and all(g in m["feature_attributes"].index for m in assay.misc["SCTModel.list"].values()))
    tc.get_residual(obj, [more, *without])
    assert {more, *without} <= set(obj.assays["SCT"].features("scale.data"))
    assert _whole_rows(obj.assays["SCT"], "SCT", without) == set(without)
    use = obj.assays["SCT"].features("scale.data")
    tc.run_pca(obj, n_pcs=10, features=use)
    for method in ("cca", "rpca"):
        tc.integrate_layers(obj, method=method, group_by="batch", dims=10, k_weight=20,
                            anchor_features=use, **SCT)
        assert np.isfinite(obj.reductions[method].cell_embeddings).all()


def test_fetch_residuals_fill_missing():
    without = R["different"]["without"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        obj = _split_fit(without)
    filled = tc.fetch_residuals(obj, without, fill_missing=True)
    holed = tc.fetch_residuals(obj, without, na_rm=False)
    assert holed.isna().to_numpy().sum() == len(without) * len(R["cells"][1])
    pd.testing.assert_frame_equal(filled, holed.fillna(0.0))
