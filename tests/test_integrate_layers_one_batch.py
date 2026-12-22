"""``integrate_layers`` with every cell in one batch (#175).

Seurat 6.0.1's ``IntegrateLayers`` counts the groups before it calls the method, so it
stops for Harmony as for the others: "The 'RNA' assay has 1 group of cells, but
'IntegrateLayers' requires at least two".
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import truecell as tc

METHODS = ["harmony", "HarmonyIntegration", "cca", "rpca"]


@pytest.fixture
def obj():
    rng = np.random.default_rng(0)
    mean = rng.gamma(0.6, 1.2, 60)[:, None] + 0.05
    o = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(mean, (60, 80)).astype(float)),
        feature_names=[f"g{i}" for i in range(60)], cell_names=[f"c{i}" for i in range(80)])
    tc.normalize_data(o)
    tc.find_variable_features(o, nfeatures=40)
    tc.scale_data(o)
    tc.run_pca(o, n_pcs=5)
    o.meta_data["one"] = "only"
    o.meta_data["two"] = np.repeat(["a", "b"], 40)
    return o


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("group_by", ["one", ["one"]])
def test_one_batch_stops_every_method(obj, method, group_by):
    with pytest.raises(ValueError, match="< 2 levels; nothing to integrate"):
        tc.integrate_layers(obj, method=method, group_by=group_by, new_reduction="new")
    assert "new" not in obj.reductions


@pytest.mark.parametrize("method", METHODS)
def test_a_column_that_is_not_there_is_named(obj, method):
    with pytest.raises(KeyError, match="nope.*not found in meta_data"):
        tc.integrate_layers(obj, method=method, group_by="nope")


def test_cells_without_a_batch_are_not_a_second_one(obj):
    obj.meta_data["gaps"] = np.where(np.arange(80) < 70, "only", None)
    with pytest.raises(ValueError, match="nothing to integrate"):
        tc.integrate_layers(obj, method="harmony", group_by="gaps")


def test_only_the_cells_of_the_reduction_count(obj):
    # The reduction holds batch "a" alone, though the object has both.
    obj.reductions["pca"] = obj.subset(cells=obj.cell_names()[:40]).reductions["pca"]
    with pytest.raises(ValueError, match="nothing to integrate"):
        tc.integrate_layers(obj, method="harmony", group_by="two")


def test_harmony_still_takes_a_constant_covariate_beside_the_batch(obj):
    pytest.importorskip("harmonypy")
    tc.integrate_layers(obj, method="harmony", group_by=["two", "one"], new_reduction="new")
    assert obj.reductions["new"].cell_embeddings.shape == (80, 5)
