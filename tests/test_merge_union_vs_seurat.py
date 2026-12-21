"""merge keeps what Seurat's merge keeps (#189), checked against Seurat 6.0.1.

`tests/data/make_merge_r_reference.R` cut three objects from tests/data/transfer:
A (genes 1-60, a protein assay, an image "fov"), B (genes 31-90, an image
"fov") and C (every gene, an image "slice"). Seurat's merge kept every gene,
both assays, every image (B's "fov" as "fov.B"), the last object's variable
features, and renamed repeated cell names "<cell>_<i>" with a warning. Main
kept 30 genes of 90, dropped the protein assay, the images and the variable
features, and refused repeated names.

Seurat keeps one layer per object (counts.A, counts.B, ...); truecell joins
them, so the values are compared with `JoinLayers` of Seurat's merge: a gene an
object lacks is 0 in its cells, in counts, data and scale.data alike. Each
object scales the variable features R picked, so the test checks the merge,
not variable-feature selection. Seurat stores scale.data's rows in the
object's gene order and truecell in variable-feature order, a difference that
predates this test, so scale.data is compared gene by gene.

Regenerate with:

    Rscript tests/data/make_merge_r_reference.R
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
from truecell.spatial.fov import create_fov

DATA = Path(__file__).parent / "data"
R = json.loads((DATA / "merge_r_reference.json").read_text())


def _dense(m):
    return m.toarray() if sp.issparse(m) else np.asarray(m)


def _make(key, project, image, names=None, cells=None):
    """Object ``key`` of the reference, normalised and scaled as in R.

    ``cells`` takes only some of its cells, and ``names`` renames them; built
    from the counts rather than with rename_cells, which is #188's to fix.
    """
    counts, genes, all_cells = read_10x(DATA / "transfer")
    row = {g: i for i, g in enumerate(genes)}
    col = {c: i for i, c in enumerate(all_cells)}
    spec = R["objects"][key]
    cells = list(cells or spec["cells"])
    names = list(names or cells)
    obj = tc.create_truecell_object(
        counts[[row[g] for g in spec["genes"]]][:, [col[c] for c in cells]],
        feature_names=list(spec["genes"]), cell_names=names, project=project)
    tc.normalize_data(obj)
    obj.get_assay().variable_features = list(spec["variable"])
    tc.scale_data(obj)
    n = len(names)
    obj.images[image] = create_fov(pd.DataFrame(
        {"x": np.arange(1.0, n + 1), "y": 2.0 * np.arange(1, n + 1), "cell": names}),
        assay="RNA")
    return obj


@pytest.fixture(scope="module")
def objects():
    a, b, c = _make("a", "A", "fov"), _make("b", "B", "fov"), _make("c", "C", "slice")
    protein = np.asarray(R["protein"], dtype=float)
    a.assays["ADT"] = tc.create_assay5_object(
        counts=sp.csc_matrix(protein), feature_names=["P1", "P2", "P3"],
        cell_names=a.cell_names())
    # What Seurat's `a[["ADT"]] <-` adds to the cell metadata.
    a.meta_data["nCount_ADT"] = protein.sum(axis=0)
    a.meta_data["nFeature_ADT"] = (protein > 0).sum(axis=0)
    return a, b, c


@pytest.fixture(scope="module")
def merged(objects):
    a, b, c = objects
    return a.merge([b, c])


def test_every_gene_assay_and_cell_is_kept(merged):
    assert list(merged.assays) == R["assays"]
    assert merged.active_assay == R["default_assay"]
    assert merged.get_assay().features() == R["features"]
    assert merged.cell_names() == R["cells"]


def test_the_layers_and_their_default(merged):
    rna = merged.get_assay()
    stems = list(dict.fromkeys(name.split(".")[0] if name.startswith(("counts", "data"))
                               else "scale.data" for name in R["merged_layers"]))
    assert sorted(rna.layers) == sorted(stems)
    assert rna.default_layer == R["default_layer"][0].split(".")[0]


@pytest.mark.parametrize("layer", ["counts", "data", "scale.data"])
def test_the_values_are_seurats_joined_layers(merged, layer):
    want = R["joined"][layer]
    rna = merged.get_assay()
    features = list(rna.features(layer))
    assert sorted(features) == sorted(want["features"])
    if layer != "scale.data":
        assert features == want["features"]
    assert list(rna.cells(layer)) == want["cells"]
    got = pd.DataFrame(_dense(rna.layer_data(layer)), index=features).loc[want["features"]]
    expected = np.asarray(want["values"], dtype=float)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got.to_numpy(), expected, rtol=1e-9, atol=1e-12)


def test_the_variable_features_are_the_last_objects(merged):
    assert tc.generics.variable_features(merged) == R["variable"]


def test_an_assay_one_object_has_is_kept_over_its_cells(merged):
    adt = merged.assays["ADT"]
    assert adt.cells() == R["adt"]["cells"]
    assert adt.features() == R["adt"]["features"]
    assert list(adt.layers) == R["adt"]["layers"]
    np.testing.assert_array_equal(_dense(adt.layer_data("counts")), np.asarray(R["protein"]))
    assert set(R["meta_columns"]) <= set(merged.meta_data.columns)
    missing = merged.meta_data.index[merged.meta_data["nCount_ADT"].isna()]
    assert list(missing) == R["ncount_adt_missing"]


def test_every_image_is_kept_and_a_taken_name_gets_the_project(merged):
    assert list(merged.images) == list(R["images"])
    for name, cells in R["images"].items():
        assert merged.images[name].cells() == cells


def test_repeated_cell_names_are_renamed_with_a_warning(objects):
    a, b, _ = objects
    twin = _make("b", "B", "fov", cells=b.cell_names()[:5], names=a.cell_names()[:5])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = a.merge(twin)
    assert [str(w.message) for w in caught if "duplicated" in str(w.message)] == \
        R["repeated"]["warnings"]
    assert m.cell_names() == R["repeated"]["cells"]
    assert {k: v.cells() for k, v in m.images.items()} == R["repeated"]["images"]
    # The renamed cells still address every layer and the protein assay.
    assert m.get_assay().cells("data") == R["repeated"]["cells"]
    assert m.assays["ADT"].cells() == R["repeated"]["cells"][:30]


def test_add_cell_ids_prefixes_every_cell(objects):
    a, b, _ = objects
    m = a.merge(b, add_cell_ids=["x", "y"])
    assert m.cell_names() == R["prefixed"]
    assert m.images["fov.B"].cells() == R["prefixed"][30:]


def _plain(genes, cells):
    counts, all_genes, all_cells = read_10x(DATA / "transfer")
    row = {g: i for i, g in enumerate(all_genes)}
    col = {c: i for i, c in enumerate(all_cells)}
    return tc.create_truecell_object(
        counts[[row[g] for g in genes]][:, [col[c] for c in cells]],
        feature_names=list(genes), cell_names=list(cells))


def test_a_feature_metadata_column_is_the_last_objects_that_has_it():
    want = R["feature_meta"]
    genes = want["features"]
    fa = _plain(genes[:6], R["objects"]["a"]["cells"][:4])
    fb = _plain(genes[3:], R["objects"]["a"]["cells"][4:8])
    fa.get_assay().meta_data["foo"] = [1.0, 2, 3, 4, 5, 6]
    fb.get_assay().meta_data["foo"] = [14.0, 15, 16, 17, 18, 19]
    fa.get_assay().meta_data["onlya"] = [7.0, 8, 9, 10, 11, 12]
    meta = fa.merge(fb).get_assay().meta_data

    def values(column):
        return [np.nan if v == "NA" else float(v) for v in want[column]]

    assert list(meta.index) == genes
    np.testing.assert_array_equal(meta["foo"].to_numpy(dtype=float), values("foo"))
    np.testing.assert_array_equal(meta["onlya"].to_numpy(dtype=float), values("onlya"))


def test_images_of_objects_with_the_same_project_are_numbered():
    cells = R["objects"]["a"]["cells"]
    fa, fb = _plain(R["objects"]["a"]["genes"][:6], cells[:4]), _plain(R["objects"]["a"]["genes"][3:9], cells[4:8])
    assert fa.project_name == fb.project_name
    for obj in (fa, fb):
        n = len(obj.cell_names())
        obj.images["fov"] = create_fov(pd.DataFrame(
            {"x": np.arange(1.0, n + 1), "y": np.zeros(n), "cell": obj.cell_names()}), assay="RNA")
    assert list(fa.merge(fb).images) == R["same_project_images"]


def _sct_object(key, project):
    """An object whose SCT assay has the features R's SCTransform gave ``key``;
    the values are made up, as the test checks what the merge keeps."""
    spec = R["sct"][key]
    obj = _plain_counts(spec["cells"], project)
    genes = obj.get_assay().features()
    counts = obj.get_assay().layer_data("counts")
    residuals = np.random.default_rng(len(spec["cells"])).normal(
        size=(len(spec["scaled"]), len(spec["cells"])))
    sct = tc.Assay5(
        layers={"counts": counts, "data": counts.copy(), "scale.data": residuals},
        feature_names=genes, cell_names=list(spec["cells"]),
        layer_features={"scale.data": list(spec["scaled"])},
        misc={"SCTModel.list": {name: {"cell_attributes": pd.DataFrame(
            {"umi": 1.0}, index=list(spec["cells"]))} for name in spec["models"]}})
    sct.default_layer = spec["default_layer"]
    sct.variable_features = list(spec["variable"])
    obj.assays["SCT"] = sct
    return obj


def _plain_counts(cells, project):
    counts, genes, all_cells = read_10x(DATA / "transfer")
    col = {c: i for i, c in enumerate(all_cells)}
    return tc.create_truecell_object(counts[:, [col[c] for c in cells]], feature_names=genes,
                                     cell_names=list(cells), project=project)


@pytest.mark.parametrize("order", ["first", "second"])
def test_an_sct_assay_one_object_has_is_kept_as_it_is(order):
    """It lost its variable features: the rule for a merge of SCT assays, which
    leaves none, also took an SCT assay merged with nothing."""
    taken = set(R["sct"]["alone"]["cells"])
    others = [c for c in read_10x(DATA / "transfer")[2] if c not in taken][:20]
    s1, plain = _sct_object("alone", "S1"), _plain_counts(others, "P")
    before = s1.assays["SCT"]
    merged = (s1.merge(plain) if order == "first" else plain.merge(s1)).assays["SCT"]
    want = R["sct"][order]
    assert list(merged.variable_features) == want["variable"] == list(before.variable_features)
    assert merged.cells() == want["cells"]
    assert list(merged.features("scale.data")) == want["scaled"]
    assert list(merged.misc["SCTModel.list"]) == want["models"]
    assert merged.default_layer == want["default_layer"]
    for layer in before.layers:
        np.testing.assert_array_equal(_dense(merged.layer_data(layer)),
                                      _dense(before.layer_data(layer)))
    pd.testing.assert_frame_equal(merged.meta_data, before.meta_data)


def test_an_sct_assay_one_object_has_follows_add_cell_ids():
    s1 = _sct_object("alone", "S1")
    cells = s1.cell_names()
    plain = _plain_counts(R["sct"]["other"]["cells"], "P")
    merged = s1.merge(plain, add_cell_ids=["x", "y"]).assays["SCT"]
    renamed = [f"x_{c}" for c in cells]
    assert merged.cells() == renamed
    assert list(merged.misc["SCTModel.list"]["model1"]["cell_attributes"].index) == renamed
    assert list(merged.variable_features) == R["sct"]["alone"]["variable"]
    assert s1.assays["SCT"].cells() == cells   # the input keeps its own names


def test_two_sct_assays_merge_without_variable_features():
    merged = _sct_object("alone", "S1").merge(_sct_object("other", "S2")).assays["SCT"]
    want = R["sct"]["both"]
    assert list(merged.variable_features) == want["variable"] == []
    assert merged.cells() == want["cells"]
    assert list(merged.misc["SCTModel.list"]) == want["models"]
