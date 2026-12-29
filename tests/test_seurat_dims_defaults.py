"""Seurat's dims defaults (#198).

FindNeighbors uses dims = 1:10 and RunTSNE dims = 1:5; RunUMAP has no default
and needs one of dims, features or graph; FindClusters reads
"<DefaultAssay>_snn" and nothing else; ScoreJackStraw scores dims = 1:5 and
VizDimLoadings draws dims = 1:5. truecell used every computed dimension for
the first two, let run_umap fall back to every dimension, clustered the
unweighted "_nn" graph when the SNN graph was missing, and scored every PC.
The defaults checker could not read R's 1:10, so it never saw this.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc

ROOT = Path(__file__).resolve().parents[1]


def _object(n_cells=180, n_genes=300, seed=0):
    rng = np.random.default_rng(seed)
    kind = np.arange(n_cells) % 3
    mean = np.random.default_rng(1).gamma(0.6, 1.2, n_genes) + 0.05
    mean = mean[:, None] * np.where(np.arange(n_genes)[:, None] // 30 == kind, 4.0, 1.0)
    obj = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(mean).astype(float)),
        feature_names=[f"g{i}" for i in range(n_genes)],
        cell_names=[f"c{i}" for i in range(n_cells)])
    tc.normalize_data(obj)
    tc.find_variable_features(obj, nfeatures=150)
    tc.scale_data(obj)
    tc.run_pca(obj, n_pcs=20)
    return obj


@pytest.fixture(scope="module")
def obj():
    return _object()


def _graph(o, name):
    return o.graphs[name]._matrix.toarray()


def test_find_neighbors_uses_the_first_10_dimensions(obj):
    tc.find_neighbors(obj)
    default = _graph(obj, "RNA_snn")
    tc.find_neighbors(obj, dims=range(10))
    np.testing.assert_array_equal(default, _graph(obj, "RNA_snn"))
    tc.find_neighbors(obj, dims=range(20))
    assert not np.array_equal(default, _graph(obj, "RNA_snn"))


def test_more_dims_than_computed_is_seurats_error(obj):
    with pytest.raises(ValueError, match="More dimensions specified in dims than have been computed"):
        tc.find_neighbors(obj, dims=range(21))          # dimension 21 of 20
    tc.find_neighbors(obj, dims=range(20))              # every one: allowed
    with pytest.raises(ValueError, match="find_neighbors needs dims"):
        tc.find_neighbors(obj, dims=None)


@pytest.mark.parametrize("call", ["find_neighbors", "run_tsne", "run_umap"])
def test_every_dims_user_stops_past_the_last_dimension(obj, call):
    with pytest.raises(ValueError, match="More dimensions specified in dims"):
        getattr(tc, call)(obj, dims=range(21))
    with pytest.raises(ValueError, match="needs dims" if call != "run_umap" else "exactly one"):
        getattr(tc, call)(obj, dims=None)


@pytest.mark.parametrize("dims, error, message", [
    (np.array([True] * 5 + [False] * 15), TypeError, "whole-number"),   # a mask
    ([0, 1.7], TypeError, "whole-number"),               # was truncated to [0, 1]
    ("012", TypeError, "list of 0-based positions"),     # was read as 0, 1, 2
    (10, TypeError, "list of 0-based positions"),        # a count, not positions
    ([-1, 0], ValueError, "cannot be negative"),         # R's -1 leaves PC 1 out
])
def test_dims_must_be_whole_number_positions(obj, dims, error, message):
    with pytest.raises(error, match=message):
        tc.find_neighbors(obj, dims=dims)
    tc.find_neighbors(obj, dims=np.arange(5))            # numpy integers are fine


def test_find_neighbors_logs_the_dimensions_it_used(obj):
    tc.find_neighbors(obj, dims=(d for d in range(4)))
    assert obj.commands[-1].params["dims"] == [0, 1, 2, 3]


def test_run_umap_needs_as_many_dims_as_components(obj):
    with pytest.raises(ValueError, match="as many or more dims than n_components"):
        tc.run_umap(obj, dims=range(1))


def test_run_tsne_uses_the_first_5_dimensions(obj):
    tc.run_tsne(obj, seed=1)
    default = obj.reductions["tsne"].cell_embeddings.copy()
    tc.run_tsne(obj, dims=range(5), seed=1)
    np.testing.assert_array_equal(default, obj.reductions["tsne"].cell_embeddings)


def test_run_umap_needs_exactly_one_input(obj):
    tc.find_neighbors(obj)
    with pytest.raises(ValueError, match="no default dims for RunUMAP"):
        tc.run_umap(obj)
    with pytest.raises(ValueError, match="not dims and graph together"):
        tc.run_umap(obj, dims=range(10), graph="RNA_snn")


def test_find_clusters_does_not_fall_back_to_the_nn_graph():
    obj = _object(seed=2)
    tc.find_neighbors(obj, return_neighbor=False, compute_snn=False)
    assert "RNA_nn" in obj.graphs and "RNA_snn" not in obj.graphs
    with pytest.raises(KeyError, match="Graph 'RNA_snn' not found"):
        tc.find_clusters(obj)
    tc.find_clusters(obj, graph_name="RNA_nn")          # still there when asked for


def test_score_jackstraw_scores_5_pcs_and_none_scores_every_pc(obj):
    tc.jack_straw(obj, dims=8, num_replicate=5, seed=0)
    assert len(tc.score_jackstraw(obj)) == 5
    assert len(tc.score_jackstraw(obj, dims=None)) == 8
    with pytest.raises(ValueError, match="jack_straw computed 8 PCs"):
        tc.score_jackstraw(obj, dims=9)                 # Seurat stops; this scored 8


@pytest.mark.parametrize("plot", ["viz_dim_loadings", "dim_heatmap"])
@pytest.mark.parametrize("dims", [0, [0, 1], [21]])
def test_the_pc_plots_count_pcs_from_1(obj, plot, dims):
    import matplotlib

    matplotlib.use("Agg")
    with pytest.raises(ValueError, match="PC numbers from 1 to 20"):
        getattr(tc, plot)(obj, dims=dims)


def test_viz_dim_loadings_draws_pcs_1_to_5(obj):
    import matplotlib

    matplotlib.use("Agg")
    fig = tc.viz_dim_loadings(obj)
    assert len([ax for ax in fig.axes if ax.has_data()]) == 5


def test_the_defaults_checker_reads_rs_sequences():
    spec = importlib.util.spec_from_file_location("compare_defaults",
                                                  ROOT / "tools" / "compare_defaults.py")
    cd = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("compare_defaults", cd)
    spec.loader.exec_module(sys.modules["compare_defaults"])
    cd = sys.modules["compare_defaults"]
    assert cd.r_value("1:10") == cd.Seq(1, 10)
    assert cd.r_value("1L:5L") == cd.Seq(1, 5)
    assert cd.py_value(range(10)) == cd.Seq(1, 10)
    assert cd._same(cd.Seq(1, 30), 30.0)                 # a count: the first 30
    assert not cd._same(cd.Seq(1, 30), 20.0)
    assert not cd._same(cd.Seq(2, 30), 29.0)
    assert cd._same(cd.Seq(1, 5), (1.0, 2.0, 3.0, 4.0, 5.0))
    assert not cd._same(cd.Seq(1, 10), cd.py_value(range(20)))
