"""A missing layer stops, rather than another layer being used in its place (#197).

find_variable_features(vst) with no counts ran on `data` (700 of 2,000 genes
in common with the counts run on PBMC 3k), run_pca with no scale.data reduced
centred `data`, and do_heatmap with no scale.data drew another layer, all
without a word. Seurat 6.0.1's RunPCA and DoHeatmap stop, and on a v5 assay
FindVariableFeatures warns and selects nothing (checked in R); on a v3 assay
its vst warns and uses `data`, which truecell now does too. With no layer
named, plots read `data`; with none, vln_plot, dot_plot and image_feature_plot
warn and read `counts`, and the others stop, as Seurat's do (#289).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc


def _obj(use_v5=True, normalise=True):
    rng = np.random.default_rng(0)
    o = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(2.0, (120, 60)).astype(float)),
        feature_names=[f"g{i}" for i in range(120)], cell_names=[f"c{i}" for i in range(60)],
        use_v5=use_v5)
    o.idents = pd.Categorical(np.array(["A", "B"])[np.arange(60) % 2])
    if normalise:
        tc.normalize_data(o)
    return o


def _drop_counts(o):
    a = o.get_assay()
    del a.layers["counts"]
    return o


def test_vst_with_no_counts_stops_and_names_the_layer():
    o = _drop_counts(_obj())
    with pytest.raises(ValueError, match=r"selection_method='vst'.*'counts' layer.*selects no features"):
        tc.find_variable_features(o, nfeatures=30)


def test_vst_on_split_counts_says_they_are_split():
    o = _obj()
    o.assays["RNA"] = o.assays["RNA"].split_layers(np.array(["x", "y"])[np.arange(60) % 2], layer="counts")
    with pytest.raises(ValueError, match=r"split into \['counts\.x', 'counts\.y'\]; join them") as e:
        tc.find_variable_features(o, nfeatures=30)
    # Seurat runs per layer on split counts; it does select features there
    assert "selects no features" not in str(e.value)


def test_vst_on_a_v3_assay_with_no_counts_warns_and_uses_data_as_seurat():
    """Seurat's FindVariableFeatures.Assay: "count slot is empty; will use data
    slot instead"."""
    o = tc.diet_truecell(_obj(use_v5=False), layers=["data"])
    with pytest.warns(UserWarning, match="count slot is empty; will use data slot instead"):
        tc.find_variable_features(o, nfeatures=30)
    expected = tc.diet_truecell(_obj(use_v5=False), layers=["data"])
    tc.find_variable_features(expected, nfeatures=30, layer="data")
    assert list(o.get_assay().var_features) == list(expected.get_assay().var_features)


@pytest.mark.parametrize("method", ["dispersion", "mean.var.plot"])
def test_dispersion_methods_with_no_data_stop(method):
    o = _obj(normalise=False)
    with pytest.raises(ValueError, match=r"'data' layer.*run normalize_data\(.*\) first"):
        tc.find_variable_features(o, selection_method=method, nfeatures=30)


def test_a_layer_named_on_purpose_is_still_used():
    o = _drop_counts(_obj())
    tc.find_variable_features(o, nfeatures=30, layer="data")
    assert len(o.get_assay().variable_features) == 30


def test_run_pca_on_v3_reads_the_layer_it_is_given():
    """The v3 path ignored `layer` and read scale_data whenever it existed."""
    pcs = {}
    for use_v5 in (True, False):
        o = _obj(use_v5=use_v5)
        tc.find_variable_features(o, nfeatures=40)
        tc.scale_data(o)
        tc.run_pca(o, n_pcs=4, layer="data", reduction_name="pca_data")
        pcs[use_v5] = o.reductions["pca_data"].cell_embeddings
    np.testing.assert_allclose(np.abs(pcs[True]), np.abs(pcs[False]), atol=1e-8)


@pytest.mark.parametrize("use_v5", [True, False])
def test_do_heatmap_with_no_scale_data_stops(use_v5):
    o = _obj(use_v5=use_v5)
    with pytest.raises(ValueError, match=r"'scale\.data' layer.*run scale_data\(.*\) first"):
        tc.do_heatmap(o, features=["g1", "g2"])
    tc.do_heatmap(o, features=["g1", "g2"], layer="data")  # named on purpose: drawn


def test_vln_plot_of_split_counts_stops_rather_than_drawing_data():
    o = _obj()
    o.assays["RNA"] = o.assays["RNA"].split_layers(np.array(["x", "y"])[np.arange(60) % 2], layer="counts")
    with pytest.raises(ValueError, match=r"'counts' is split"):
        tc.vln_plot(o, ["g1"], layer="counts")


def test_a_plot_with_no_data_layer_warns_and_uses_counts():
    o = _obj(normalise=False)
    with pytest.warns(RuntimeWarning, match='Default search for "data" layer in "RNA" assay '
                                            'yielded no results; utilizing "counts" layer instead'):
        tc.vln_plot(o, ["g1"])


def test_run_pca_on_v3_keeps_every_feature_asked_for_in_data():
    """#233: on v3, run_pca(layer="data", features=...) ran on scale.data's rows
    and kept only the requested features that were scaled. (Seurat's v3
    RunPCA has no `layer` argument and reads scale.data; truecell reads the
    layer named, as Seurat's v5 RunPCA does.)"""
    for use_v5 in (True, False):
        o = _obj(use_v5=use_v5)
        tc.find_variable_features(o, nfeatures=40)
        tc.scale_data(o)
        names = [f"g{i}" for i in range(100)]
        tc.run_pca(o, n_pcs=4, layer="data", features=names)
        assert o.reductions["pca"].feature_loadings.shape[0] == 100


def _scaled_then_unscaled(o):
    """PCA run, then scale.data removed: what a reduction or heatmap meets
    after diet_truecell or a layer was replaced."""
    tc.find_variable_features(o, nfeatures=40)
    tc.scale_data(o)
    tc.run_pca(o, n_pcs=4)
    del o.get_assay().layers["scale.data"]
    return o


@pytest.mark.parametrize("name, call", [
    ("run_pca", lambda o: tc.run_pca(o, n_pcs=3)),
    ("run_ica", lambda o: tc.run_ica(o, nics=3)),
    ("run_spca", lambda o: (tc.find_neighbors(o, dims=range(3)), tc.run_spca(o, graph="RNA_snn", npcs=3))),
    ("jack_straw", lambda o: tc.jack_straw(o, num_replicate=2, dims=3)),
])
def test_each_reduction_with_no_scale_data_stops_and_says_who(name, call):
    o = _scaled_then_unscaled(_obj())
    with pytest.raises(ValueError, match=rf"^{name} needs the 'scale\.data' layer.*run scale_data\(.*\) first"):
        call(o)


def test_dim_heatmap_with_no_scale_data_stops():
    o = _scaled_then_unscaled(_obj())
    with pytest.raises(ValueError, match=r"'scale\.data' layer.*run scale_data\(.*\) first"):
        tc.dim_heatmap(o, dims=[1, 2])


def test_v3_errors_spell_the_layer_as_v5_does():
    o = _obj(use_v5=False)
    with pytest.raises(ValueError, match=r"it has \['counts', 'data'\]"):
        tc.run_pca(o, n_pcs=3, features=["g1", "g2", "g3", "g4"])


def test_the_scale_data_spelling_works_on_v5_too():
    o = _obj()
    tc.find_variable_features(o, nfeatures=40)
    tc.scale_data(o)
    tc.run_pca(o, n_pcs=3, reduction_name="dotted")
    tc.run_pca(o, n_pcs=3, layer="scale_data", reduction_name="underscored")
    np.testing.assert_array_equal(o.reductions["dotted"].cell_embeddings,
                                  o.reductions["underscored"].cell_embeddings)
    tc.do_heatmap(o, features=["g1", "g2"], layer="scale_data")


def test_dot_plot_with_no_data_warns_at_the_callers_line_and_uses_counts():
    """Seurat's DotPlot has no layer argument; its FetchData warns and uses
    counts. The warning points at the line that called the plot."""
    o = _obj(normalise=False)
    with pytest.warns(RuntimeWarning, match="data layer is not found and counts layer is used") as w:
        tc.dot_plot(o, ["g1", "g2"])
    assert w[0].filename == __file__
