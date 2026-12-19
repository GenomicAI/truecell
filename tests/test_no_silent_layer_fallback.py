"""A missing layer stops, rather than another layer being used in its place (#197).

find_variable_features(vst) with no counts ran on `data` (700 of 2,000 genes
in common with the counts run on PBMC 3k), run_pca with no scale.data reduced
centred `data`, and do_heatmap with no scale.data drew another layer, all
without a word. Seurat 6.0.1's RunPCA and DoHeatmap stop, and
FindVariableFeatures warns and selects nothing (checked in R). With no layer
named, plots read `data`, or `counts` with a warning, as Seurat's FetchData.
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
    with pytest.raises(ValueError, match=r"split into \['counts\.x', 'counts\.y'\]; run join_layers"):
        tc.find_variable_features(o, nfeatures=30)


@pytest.mark.parametrize("method", ["dispersion", "mean.var.plot"])
def test_dispersion_methods_with_no_data_stop(method):
    o = _obj(normalise=False)
    with pytest.raises(ValueError, match=r"'data' layer.*run normalize_data\(\) first"):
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
    with pytest.raises(ValueError, match=r"'scale\.data' layer.*run scale_data\(\) first"):
        tc.do_heatmap(o, features=["g1", "g2"])
    tc.do_heatmap(o, features=["g1", "g2"], layer="data")  # named on purpose: drawn


def test_vln_plot_of_split_counts_stops_rather_than_drawing_data():
    o = _obj()
    o.assays["RNA"] = o.assays["RNA"].split_layers(np.array(["x", "y"])[np.arange(60) % 2], layer="counts")
    with pytest.raises(ValueError, match=r"'counts' is split"):
        tc.vln_plot(o, ["g1"], layer="counts")


def test_a_plot_with_no_data_layer_warns_and_uses_counts():
    o = _obj(normalise=False)
    with pytest.warns(RuntimeWarning, match="no 'data' layer; plotting 'counts'"):
        tc.vln_plot(o, ["g1"])


def test_run_pca_on_v3_keeps_every_feature_asked_for_in_data():
    """#233: on v3, run_pca(layer="data", features=...) ran on scale.data's rows
    and kept only the 46 of 150 requested features that were scaled."""
    for use_v5 in (True, False):
        o = _obj(use_v5=use_v5)
        tc.find_variable_features(o, nfeatures=40)
        tc.scale_data(o)
        names = [f"g{i}" for i in range(100)]
        tc.run_pca(o, n_pcs=4, layer="data", features=names)
        assert o.reductions["pca"].feature_loadings.shape[0] == 100
