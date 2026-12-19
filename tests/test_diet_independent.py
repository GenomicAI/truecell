"""Changing the slim copy diet_truecell returns leaves the input alone (#193).

The copy shared the input's feature table, so find_variable_features on the
copy rewrote the input's variable-feature flags, which then disagreed with the
input's own list. Sharing the matrices is documented and intended; the feature
table, the variable-feature list and the name lists are not.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc


def _standard(use_v5):
    rng = np.random.default_rng(0)
    obj = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(1.0, (300, 90)).astype(float)),
        feature_names=[f"g{i}" for i in range(300)], cell_names=[f"c{i}" for i in range(90)],
        use_v5=use_v5)
    tc.normalize_data(obj)
    tc.find_variable_features(obj, nfeatures=200)
    tc.scale_data(obj)
    return obj


def _table(assay):
    return assay.meta_data if hasattr(assay, "meta_data") and not hasattr(assay, "meta_features") \
        else assay.meta_features


@pytest.mark.parametrize("use_v5", [True, False])
def test_the_inputs_feature_table_and_lists_are_left_as_they_were(use_v5):
    obj = _standard(use_v5)
    before_table = _table(obj.get_assay()).copy()
    before_vf = list(tc.generics.variable_features(obj))
    before_features = list(obj.get_assay().features())
    before_cells = list(obj.get_assay().cells())

    slim = tc.diet_truecell(obj, layers=["counts", "data"])
    tc.find_variable_features(slim, nfeatures=10)
    assert len(tc.generics.variable_features(slim)) == 10
    _table(slim.get_assay())["mine"] = 1.0

    after = obj.get_assay()
    assert _table(after).equals(before_table)
    assert tc.generics.variable_features(obj) == before_vf
    if use_v5:
        assert int(after.meta_data["highly_variable"].sum()) == 200
    assert after.features() == before_features
    assert after.cells() == before_cells


@pytest.mark.parametrize("use_v5", [True, False])
def test_the_matrices_are_still_shared(use_v5):
    obj = _standard(use_v5)
    slim = tc.diet_truecell(obj, layers=["counts", "data"])
    assert slim.get_assay().layer_data("counts") is obj.get_assay().layer_data("counts")


@pytest.mark.parametrize("use_v5", [True, False])
def test_spatially_variable_features_on_the_copy_leave_the_inputs_table(use_v5):
    """find_spatially_variable_features writes its columns into the feature
    table in place: on the copy it rewrote the input's, v3 included."""
    import pandas as pd

    obj = _standard(use_v5)
    rng = np.random.default_rng(1)
    cells = obj.cell_names()
    coords = pd.DataFrame({"x": rng.uniform(0, 100, len(cells)),
                           "y": rng.uniform(0, 100, len(cells)), "cell": cells})
    obj.images["fov"] = tc.create_fov(coords, assay=obj.active_assay)
    tc.find_spatially_variable_features(obj, features=[f"g{i}" for i in range(10)])
    before = _table(obj.get_assay()).copy()
    slim = tc.diet_truecell(obj)
    tc.find_spatially_variable_features(slim, features=[f"g{i}" for i in range(10, 20)])
    assert _table(obj.get_assay()).equals(before)


def test_dieting_leaves_the_inputs_layer_maps_alone():
    """The per-layer cell and feature maps were shared, so the input lost its
    scale.data entries when the copy dropped the layer."""
    obj = _standard(True)
    assay = obj.get_assay()
    cells_before = list(assay._cells.keys())
    features_before = list(assay._features.keys())
    tc.diet_truecell(obj, layers=["counts", "data"])
    assert list(assay._cells.keys()) == cells_before
    assert list(assay._features.keys()) == features_before
    assert "scale.data" in assay.layers
