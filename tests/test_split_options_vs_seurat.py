"""Sketching split layers, ``run_mixscape``'s ``split_by`` and ``fine_mode``, three options of
``sctransform`` and the grid of ``find_spatially_variable_features``, compared with Seurat 6.0.1.

``tests/data/make_split_options_r_reference.R`` makes the panel and Seurat's answers: SketchData,
LeverageScore, RunMixscape, SCTransform, RunMoransI and RunMarkVario. The panel is made so that
each option changes the answer.
"""
import copy
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell
from truecell.spatial import find_spatially_variable_features
from truecell.spatial.fov import create_fovs

R = json.loads((Path(__file__).parent / "data" / "split_options_r_reference.json").read_text())
X = np.array(R["counts"], dtype=float)
GENES = [f"g{i + 1:03d}" for i in range(X.shape[0])]
CELLS = [f"c{i + 1:03d}" for i in range(X.shape[1])]
SAMPLE = np.array(R["sample"])
NAMED = ["g120", "g003", "g050", "g001", "g150"]


def _object(divided=False, assay="RNA"):
    obj = truecell.create_truecell_object(sp.csc_matrix(X), feature_names=GENES, cell_names=CELLS,
                                          assay=assay)
    for column in ("sample", "target", "guide"):
        obj.meta_data[column] = R[column]
    if divided:
        obj.assays[assay] = obj.assays[assay].split_layers(obj.meta_data["sample"])
    truecell.normalize_data(obj)
    return obj


def _dense(x):
    return np.asarray(x.toarray() if sp.issparse(x) else x)


# ---- sketching split layers ------------------------------------------------------------------

@pytest.fixture(scope="module")
def divided():
    obj = _object(divided=True)
    truecell.find_variable_features(obj, nfeatures=60)
    return obj


def test_each_layer_keeps_its_own_variable_genes(divided):
    assay = divided.get_assay()
    for sample, genes in R["sketch"]["own_variable"].items():
        assert assay.variable_in_part(f"data.{sample}") == genes
        assert assay.variable_in_part(f"counts.{sample}") == genes
    assert assay.variable_features == R["sketch"]["variable"]


@pytest.mark.parametrize("name, kwargs", [
    ("svd", {}), ("sketched", {"nsketch": 70}), ("one_wide", {"nsketch": 120}),
    ("genes_given", {"nsketch": 70, "features": GENES[10:70]})])
def test_leverage_of_split_layers(divided, name, kwargs):
    scores = truecell.leverage_score(divided, var_name=None, **kwargs)
    np.testing.assert_allclose(scores, R["sketch"][name], rtol=2e-9, atol=1e-9)


@pytest.mark.parametrize("name, ncells, kwargs", [
    ("drawn_60", 60, {}), ("drawn_50_90", [50, 90], {}), ("drawn_50_90", {"s2": 90, "s1": 50}, {}),
    ("drawn_by_name", {"data.s2": 30, "data.s1": 300}, {}),
    ("drawn_sketched", (40, 25), {"nsketch": 70})])
def test_the_cells_drawn_from_split_layers(divided, name, ncells, kwargs):
    sketch = truecell.sketch_data(divided, ncells=ncells, **kwargs)
    assert sorted(sketch.cell_names()) == R["sketch"][name]


@pytest.mark.parametrize("ncells, message", [
    ([50], "ncells has 1 numbers, and there are 2 layers to draw from"),
    ([50, 90, 10], "ncells has 3 numbers, and there are 2 layers"),
    ({"s1": 50}, "ncells must have one number for each of"),
    ({"s1": 50, "s2": 90, "s3": 1}, "ncells must have one number for each of"),
    ({"s1": 50, "data.s1": 60, "s2": 90}, "ncells must have one number for each of"),
    ([50, 90.5], "ncells must be a whole number of cells, not 90.5"),
    ([50, -1], "ncells must be a whole number of cells, not -1")])
def test_ncells_that_do_not_fit_the_layers(divided, ncells, message):
    with pytest.raises(ValueError, match=message):
        truecell.sketch_data(divided, ncells=ncells, method="Uniform")


def test_a_list_of_numbers_needs_split_layers():
    with pytest.raises(ValueError, match="ncells has 2 numbers, and there are 1 layers"):
        truecell.sketch_data(_object(), ncells=[50, 90], method="Uniform")


def test_variable_genes_set_by_hand_serve_every_layer(divided):
    """Seurat goes on using the ones it had found."""
    obj = copy.deepcopy(divided)
    obj.get_assay().variable_features = GENES[10:70]
    np.testing.assert_allclose(truecell.leverage_score(obj, nsketch=70),
                               R["sketch"]["genes_given"], rtol=2e-9, atol=1e-9)


def test_each_layers_genes_survive_a_copy_a_pickle_and_a_subset(divided):
    want = R["sketch"]["own_variable"]
    for obj in (copy.deepcopy(divided), pickle.loads(pickle.dumps(divided)),
                divided.rename_cells([f"x_{c}" for c in CELLS]),
                divided.subset(cells=[c for i, c in enumerate(CELLS) if i % 3])):
        assert obj.get_assay().variable_in_part("data.s1") == want["s1"]
    fewer = divided.subset(features=GENES[:100]).get_assay()
    assert fewer.variable_in_part("data.s2") == [g for g in want["s2"] if g in GENES[:100]]


def test_one_sample_left_is_scored_as_it_was_among_the_others(divided):
    kept = SAMPLE == "s2"
    alone = divided.subset(cells=[c for c, k in zip(CELLS, kept) if k])
    np.testing.assert_allclose(truecell.leverage_score(alone),
                               np.array(R["sketch"]["svd"])[kept], rtol=2e-9)


def test_another_split_forgets_the_genes_of_the_last_one(divided):
    joined = divided.get_assay().join_layers()
    again = joined.split_layers(np.where(np.arange(len(CELLS)) % 2, "s1", "s2"))
    assert again.variable_in_part("data.s1") == again.variable_features


def test_an_assay_from_an_earlier_version_has_the_combined_genes(divided):
    assay = copy.deepcopy(divided.get_assay())
    del assay._part_variable
    assert assay.variable_in_part("data.s1") == assay.variable_features
    assert assay.subset(cells=CELLS[:300]).variable_features == assay.variable_features


# ---- Mixscape --------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def reduced():
    obj = _object()
    obj.get_assay().variable_features = GENES[:70]
    truecell.scale_data(obj, features=GENES)
    truecell.run_pca(obj, n_pcs=15, features=GENES[:70])
    return obj


def _signed(reduced, split_by=None, features=GENES):
    obj = copy.deepcopy(reduced)
    truecell.calc_perturb_sig(obj, assay="RNA", features=features, labels="target", nt_class="NT",
                              reduction="pca", ndims=10, num_neighbors=15, split_by=split_by,
                              new_assay="PRTB")
    return obj


SPLIT, FINE = {"split_by": "sample"}, {"fine_mode": True, "fine_mode_labels": "guide"}


def _check_mixscape(obj, want):
    meta = obj.meta_data
    assert list(meta["mixscape_class"]) == want["class"]
    assert list(meta["mixscape_class.global"]) == want["global"]
    np.testing.assert_allclose(np.nan_to_num(meta["mixscape_class_p_ko"].to_numpy()), want["p"],
                               atol=1e-7)
    stored = obj.misc["mixscape"]["PRTB"]["genes"]
    assert {g for g in stored if stored[g]["scores"] is not None} == set(want["scores"])
    for gene, groups in want["scores"].items():
        theirs = pd.concat([pd.Series(g["pvec"], index=g["cells"]) for g in groups.values()])
        ours = stored[gene]["scores"]["pvec"]
        assert sorted(ours.index) == sorted(theirs.index)
        np.testing.assert_allclose(ours[theirs.index], theirs, rtol=1e-8, atol=1e-9)
    return stored


@pytest.mark.parametrize("name, kwargs, sign", [
    ("default", {}, {}), ("split", SPLIT, SPLIT), ("fine", FINE, {}),
    ("both", {**SPLIT, **FINE}, SPLIT),
    ("few_genes", SPLIT, {**SPLIT, "features": GENES[:110]})])
def test_mixscape_by_sample_and_by_guide(reduced, name, kwargs, sign):
    obj = _signed(reduced, **sign)
    truecell.run_mixscape(obj, labels="target", **kwargs)
    _check_mixscape(obj, R["mixscape"][name])


def test_the_panel_tells_the_options_apart():
    classes = [tuple(R["mixscape"][k]["class"]) for k in ("default", "split", "fine", "both")]
    assert len(set(classes)) == 4


def test_a_sample_without_controls_is_called_non_perturbed(reduced):
    obj = _signed(reduced)
    obj.meta_data["target"] = R["mixscape"]["no_controls_target"]
    with pytest.warns(UserWarning, match="No 'NT' cells in sample 's2', so there is nothing"):
        truecell.run_mixscape(obj, labels="target", **SPLIT)
    _check_mixscape(obj, R["mixscape"]["no_controls"])


def test_what_is_kept_of_each_sample_and_the_plot_of_it(reduced):
    from matplotlib import pyplot as plt

    obj = _signed(reduced, **SPLIT)
    truecell.run_mixscape(obj, labels="target", **SPLIT)
    kept = obj.misc["mixscape"]["PRTB"]["genes"]["C"]
    called = obj.meta_data["mixscape_class"] == "C KO"
    assert set(kept["groups"]) == {"s1", "s2"}
    assert kept["n_cells"] == sum(g["n_cells"] for g in kept["groups"].values()) == (
        obj.meta_data["target"] == "C").sum()
    assert kept["n_ko"] == kept["groups"]["s1"]["n_ko"] == called.sum() > 0
    assert kept["n_de"] == kept["groups"]["s1"]["n_de"]
    fig = truecell.plot_perturb_score(obj, "B", target_gene_class="target", split_by="sample")
    assert [ax.get_title() for ax in fig.axes[:2]] == ["s1", "s2"]
    plt.close(fig)


# ---- SCTransform -----------------------------------------------------------------------------

SCT = {
    "all_genes": {"return_only_var_genes": False, "n_features": 25},
    "all_genes_split": {"return_only_var_genes": False, "n_features": 25},
    "named": {"residual_features": NAMED}, "named_split": {"residual_features": NAMED},
    "named_two": {"residual_features": NAMED, "n_features": 2},
    "named_cutoff": {"residual_features": NAMED, "n_features": None},
    "scaled": {"do_scale": True, "n_features": 25},
    "scaled_split": {"do_scale": True, "n_features": 25},
    "scaled_uncentred": {"do_scale": True, "do_center": False, "n_features": 25},
    "scaled_regressed": {"do_scale": True, "vars_to_regress": "nCount_RNA", "n_features": 25},
}


def _fitted(divided=False, **kwargs):
    obj = _object(divided)
    truecell.sctransform(obj, **kwargs)
    return obj.assays["SCT"]


@pytest.fixture(scope="module")
def plain():
    return _fitted(n_features=25)


@pytest.mark.filterwarnings("ignore:.*variable in one sample")
@pytest.mark.parametrize("name", SCT)
def test_sctransform_options(name):
    want = R["sctransform"][name]
    sct = _fitted(name.endswith(("split", "regressed")), **SCT[name])
    genes = sct.features("scale.data")
    assert sct.variable_features == want["variable"]
    assert genes == want["genes"]
    shown = [genes.index(g) for g in want["shown"]]
    np.testing.assert_allclose(_dense(sct.layer_data("scale.data"))[shown][:, ::7],
                               want["residuals"], rtol=1e-6, atol=1e-7)


def test_the_corrected_counts_stay_corrected_when_genes_are_named(plain):
    """Seurat stores the raw counts there."""
    assert R["sctransform"]["named"]["counts_are_raw"]
    counts = _dense(_fitted(residual_features=NAMED).layer_data("counts"))
    np.testing.assert_array_equal(counts, _dense(plain.layer_data("counts")))
    assert counts.sum() != X.sum()


def test_a_genes_residuals_do_not_depend_on_the_others_named(plain):
    """In Seurat they move by as much as 2.5 on this panel."""
    assert R["sctransform"]["company"] > 1
    order = np.argsort(-X.mean(axis=1), kind="stable")
    named = [GENES[i] for i in [*order[:12], *order[195:198]]]
    some = _fitted(residual_features=named)
    every = _fitted(return_only_var_genes=False)
    rows = [every.features("scale.data").index(g) for g in some.features("scale.data")]
    np.testing.assert_allclose(_dense(some.layer_data("scale.data")),
                               _dense(every.layer_data("scale.data"))[rows], atol=1e-12)


def test_named_genes_that_no_model_has():
    with pytest.warns(UserWarning, match="1 of residual_features are left out, because no model "
                      "has them: zzz"):
        sct = _fitted(residual_features=["g050", "zzz", "g050"])
    assert sct.variable_features == ["g050"]
    with pytest.raises(ValueError, match="None of residual_features is in assay 'RNA'"):
        _fitted(residual_features=["zzz"])


def test_one_gene_may_be_named_as_text():
    assert _fitted(residual_features="g050").variable_features == ["g050"]


def test_every_gene_with_fill_missing():
    """g001 and g002 have no counts in the second sample, so its model lacks them."""
    sct = _fitted(True, return_only_var_genes=False, n_features=25, fill_missing=True)
    assert sct.features("scale.data") == sct.features()
    values = _dense(sct.layer_data("scale.data"))[sct.features("scale.data").index("g001")]
    assert not values[SAMPLE == "s2"].any() and values[SAMPLE == "s1"].all()


# ---- the grid --------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def placed():
    obj = _object(assay="Spatial")
    truecell.scale_data(obj, features=GENES)
    where = pd.DataFrame({"x": R["spatial"]["x"], "y": R["spatial"]["y"], "cell": CELLS})
    obj.images = create_fovs(where, fov=np.repeat("im", len(CELLS)), assay="Spatial")
    return obj


@pytest.mark.parametrize("name, method, cuts, kwargs", [
    ("moransi", "moransi", (10, 10), {}), ("moransi_uneven", "moransi", (12, 5), {}),
    ("markvariogram", "markvariogram", (12, 7), {}),
    ("markvariogram_far", "markvariogram", (12, 7), {"r_metric": 20})])
def test_the_statistics_on_a_grid(placed, name, method, cuts, kwargs):
    got = find_spatially_variable_features(placed, method=method, x_cuts=cuts[0], y_cuts=cuts[1],
                                           **kwargs)
    np.testing.assert_allclose(got.reindex(GENES)[method], R["spatial"][name], rtol=1e-8,
                               atol=1e-9)


@pytest.mark.parametrize("given", ["x_cuts", "y_cuts"])
@pytest.mark.parametrize("cuts", [10, 7])
def test_one_number_serves_both_directions(placed, given, cuts):
    one = find_spatially_variable_features(placed, method="moransi", **{given: cuts})
    both = find_spatially_variable_features(placed, method="moransi", x_cuts=cuts, y_cuts=cuts)
    pd.testing.assert_frame_equal(one, both)


def test_a_sparse_layer_gives_what_a_dense_one_does(placed):
    obj = copy.deepcopy(placed)
    assay = obj.get_assay()
    sparse = find_spatially_variable_features(obj, method="moransi", layer="data", x_cuts=8)
    assay.set_layer_data("data", _dense(assay.layer_data("data")))
    dense = find_spatially_variable_features(obj, method="moransi", layer="data", x_cuts=8)
    pd.testing.assert_frame_equal(sparse, dense, atol=1e-10)


def test_cells_in_the_same_place_are_told_of_the_grid(placed):
    assert R["spatial"]["same_place"] > 0
    with pytest.raises(ValueError, match="average the cells over a grid with x_cuts= and y_cuts="):
        find_spatially_variable_features(placed, method="moransi")


@pytest.mark.parametrize("cuts", [1, 0, 2.5, True])
def test_a_grid_needs_two_squares_or_more(placed, cuts):
    with pytest.raises(ValueError, match="_cuts must be a whole number of at least 2, not"):
        find_spatially_variable_features(placed, method="moransi", x_cuts=cuts, y_cuts=5)


def test_cells_on_a_line_have_one_row_of_squares():
    obj = _object(assay="Spatial")
    where = pd.DataFrame({"x": np.arange(len(CELLS)), "y": 0.0, "cell": CELLS})
    obj.images = create_fovs(where, fov=np.repeat("im", len(CELLS)), assay="Spatial")
    got = find_spatially_variable_features(obj, method="moransi", layer="data", x_cuts=20)
    assert got["moransi"].notna().sum() > 190
    with pytest.raises(ValueError, match="Only 2 squares of the grid have cells"):
        find_spatially_variable_features(obj, method="moransi", layer="data", x_cuts=2)
