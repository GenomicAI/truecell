"""build_niche_assay against Seurat 6.0.1's BuildNicheAssay (#207).

Reference: tests/data/make_niche_reference.R.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score

import truecell as tc
from truecell.spatial import create_fov, create_fovs

REF = json.loads((Path(__file__).parent / "data" / "r_niche_reference.json").read_text())
CASES = [pytest.param(c, id=f"{c['group']}-{c['fov']}-{c['k']}") for c in REF["cases"]]


def _object():
    n = len(REF["x"])
    cells = [f"c{i + 1}" for i in range(n)]
    obj = tc.create_truecell_object(sp.csc_matrix(np.ones((2, n))),
                                    feature_names=["g1", "g2"], cell_names=cells)
    labels = np.array(REF["type"], dtype=object)
    obj.meta_data["text"] = labels
    obj.meta_data["factor"] = pd.Categorical(labels, categories=REF["factor_levels"])
    obj.meta_data["number"] = np.array(REF["number"], dtype=float)
    gaps = labels.copy()
    gaps[np.array(REF["missing"]) - 1] = None
    obj.meta_data["gaps"] = gaps
    coords = pd.DataFrame({"x": REF["x"], "y": REF["y"], "cell": cells})
    for name, frame in {"all": coords, "part": coords.iloc[np.array(REF["part"]) - 1]}.items():
        obj.images.update(create_fovs(frame, fov=np.repeat(name, len(frame)), assay="RNA"))
    return obj


@pytest.mark.filterwarnings("ignore:Feature names cannot have", "ignore:k=301")
@pytest.mark.parametrize("case", CASES)
def test_assay_metadata_and_niches_are_seurats(case):
    obj = _object()
    before = list(obj.meta_data.columns)
    tc.build_niche_assay(obj, case["group"], image=case["fov"], k=case["k"], niches=case["niches_k"])

    assay = obj.assays["niche"]
    assert assay.features() == case["features"]
    assert assay.cells() == case["cells"]
    np.testing.assert_array_equal(assay.layer_data("counts").toarray(), case["counts"])
    np.testing.assert_array_equal(assay.layer_data("data").toarray(), case["counts"])
    if case["scale_data"]:
        np.testing.assert_allclose(assay.layer_data("scale.data").toarray(),
                                   case["scale_data"], atol=1e-12)
    assert (obj.active_assay, assay.key) == (case["default_assay"], case["key"])

    added = [c for c in obj.meta_data.columns if c not in before]
    assert added == case["added"]
    for column, ref in (("nCount_niche", "nCount"), ("nFeature_niche", "nFeature")):
        np.testing.assert_array_equal(obj.meta_data[column], np.array(case[ref], dtype=float))

    # The numbers k-means gives the niches are random: the partition is compared.
    niches, ref = obj.meta_data["niches"], pd.Series(case["niches"], dtype="Int64")
    assert case["niches_class"] == "integer" and pd.api.types.is_integer_dtype(niches.dtype)
    assert niches.isna().tolist() == ref.isna().tolist()
    assert set(niches.dropna()) == set(range(1, case["niches_k"] + 1))
    assert adjusted_rand_score(niches.dropna(), ref.dropna()) == 1.0


def test_a_neighbourhood_larger_than_the_image_warns():
    with pytest.warns(UserWarning, match="k=301 is larger than the 300 cells .* using 299"):
        tc.build_niche_assay(_object(), "number", image="part", k=301, cluster=False)


def test_cluster_name_and_stopping_before_the_clusters():
    obj = _object()
    tc.build_niche_assay(obj, "number", image="all", assay_name="hood", cluster_name="domain", niches=3)
    assert {"nCount_hood", "nFeature_hood", "domain"} <= set(obj.meta_data)
    assert "niches" not in obj.meta_data

    obj = _object()
    tc.build_niche_assay(obj, "number", image="all", cluster=False)
    assert "niches" not in obj.meta_data
    assert obj.assays["niche"].layer_data("scale.data").shape == (4, 400)


def test_neighbours_are_found_within_each_image():
    """Two sections with the same coordinates do not become neighbours."""
    xy = np.random.default_rng(0).uniform(0, 10, (30, 2))
    cells = [f"c{i}" for i in range(60)]
    obj = tc.create_truecell_object(sp.csc_matrix(np.ones((2, 60))),
                                    feature_names=["g1", "g2"], cell_names=cells)
    obj.meta_data["section"] = np.repeat(["one", "two"], 30)
    obj.images = create_fovs(pd.DataFrame({"x": np.tile(xy[:, 0], 2), "y": np.tile(xy[:, 1], 2),
                                           "cell": cells}), fov=np.repeat(["one", "two"], 30))
    tc.build_niche_assay(obj, "section", k=5, niches=2)
    counts = obj.assays["niche"].layer_data("counts").toarray()
    np.testing.assert_array_equal(counts, np.repeat([[5.0, 0.0], [0.0, 5.0]], 30, axis=1))


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize(("categories", "names"), [
    ([10.0, 2.0, 0.5, 7.0], ["10", "2", "0.5"]),
    ([10, 2, 0, 7], ["10", "2", "0"]),
    (["z", "a", "m", "unused"], ["z", "a", "m"]),
    ([True, False], ["TRUE", "FALSE"]),
])
def test_categories_of_any_type_name_the_groups_in_level_order(categories, names, ordered):
    """Seurat names the groups by as.character() of the levels, in level order. A
    categorical of floats matched no group, for an all-zero assay."""
    obj = _object()
    code = np.arange(400) % len(names)
    code[::9] = -1                                  # missing values
    obj.meta_data["z"] = pd.Categorical.from_codes(code, categories=categories, ordered=ordered)
    tc.build_niche_assay(obj, "z", image="all", k=1, niches=2)
    assay = obj.assays["niche"]
    assert assay.features() == names
    np.testing.assert_array_equal(assay.layer_data("counts").toarray(),
                                  (code == np.arange(len(names))[:, None]).astype(float))


def test_the_centroids_are_used_whatever_the_default_boundary():
    """As BuildNicheAssay's which = "centroids"; without them Seurat stops as well."""
    obj = _object()
    tc.build_niche_assay(obj, "number", image="all")
    want = obj.assays["niche"].layer_data("counts").toarray()

    xy = pd.DataFrame({"x": REF["x"], "y": REF["y"], "cell": obj.cell_names()})
    corners = pd.concat([xy.assign(x=xy.x + dx, y=xy.y + dy)
                         for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    outline = create_fov(corners, type_="segmentation").boundaries["segmentation"]
    fov = obj.images["all"]
    fov.boundaries["segmentation"] = outline
    fov.set_default_boundary("segmentation")
    tc.build_niche_assay(obj, "number", image="all")
    np.testing.assert_array_equal(obj.assays["niche"].layer_data("counts").toarray(), want)

    del fov.boundaries["centroids"]
    with pytest.raises(ValueError, match="'all' has no centroids"):
        tc.build_niche_assay(obj, "number", image="all")


@pytest.mark.parametrize(("change", "kwargs", "message"), [
    (None, {"image": None}, "in more than one image"),
    (None, {"image": "all", "k": 1, "niches": 5}, "more than the 4 distinct"),
    ("", {"image": "all"}, "empty label"),
    (np.nan, {"image": "all"}, "No cell of the image has a value"),
])
def test_what_cannot_be_built_raises_and_leaves_the_object_alone(change, kwargs, message):
    obj = _object()
    if change is not None:
        obj.meta_data["number"] = change
    columns = list(obj.meta_data.columns)
    with pytest.raises(ValueError, match=message):
        tc.build_niche_assay(obj, "number", **kwargs)
    assert "niche" not in obj.assays and obj.active_assay == "RNA"
    assert list(obj.meta_data.columns) == columns
