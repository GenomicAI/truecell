"""`variable_feature_plot` honours `log` and draws every gene at its own value (#211).

Seurat 6.0.1's `VariableFeaturePlot` resolves `log = NULL` to
`any(c("variance.standardized", "residual_variance") %in% colnames(hvf.info))`,
so vst and SCT statistics get `scale_x_log10()` and mvp/disp a linear axis; a
`log` the caller passes is used as given. It scales the x axis only and clips
nothing. truecell overruled `log` to a linear axis for vst and mvp, and clipped
the standardized variance at its 99.5 % quantile, which pulled the most variable
genes, the ones the plot labels, down to a common ceiling.

Checked against R on `pbmc_small`::

    o <- FindVariableFeatures(pbmc_small, selection.method = "vst")
    p <- VariableFeaturePlot(o)
    p$scales$get_scales("x")$trans$name          # "log-10"
    max(ggplot_build(p)$data[[1]]$y)              # 2.4887 = max(variance.standardized)
    o <- FindVariableFeatures(o, selection.method = "mvp")
    is.null(VariableFeaturePlot(o, selection.method = "mvp")$scales$get_scales("x"))  # TRUE
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc

pytest.importorskip("matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _toy(n_cells: int = 300, n_genes: int = 600, seed: int = 0):
    rng = np.random.default_rng(seed)
    kind = np.arange(n_cells) % 3
    mean = np.random.default_rng(1).gamma(0.6, 1.2, n_genes) + 0.05
    mean = mean[:, None] * np.where(np.arange(n_genes)[:, None] // 40 == kind, 4.0, 1.0)
    return tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(mean).astype(float)),
        feature_names=[f"g{i}" for i in range(n_genes)],
        cell_names=[f"c{i}" for i in range(n_cells)])


@pytest.fixture(scope="module")
def vst_obj():
    obj = _toy()
    tc.normalize_data(obj)
    tc.find_variable_features(obj, nfeatures=100)
    return obj


@pytest.fixture(scope="module")
def mvp_obj():
    obj = _toy()
    tc.normalize_data(obj)
    tc.find_variable_features(obj, selection_method="mvp")
    return obj


def _axes(obj, **kwargs):
    fig = tc.variable_feature_plot(obj, label=False, **kwargs)
    ax = fig.axes[0]
    out = ax.get_xscale(), ax.get_yscale(), np.vstack(
        [c.get_offsets() for c in ax.collections if len(c.get_offsets())])
    plt.close(fig)
    return out


@pytest.mark.parametrize("log, want", [(None, "log"), (True, "log"), (False, "linear")])
def test_vst_x_axis_follows_log(vst_obj, log, want):
    xscale, yscale, _ = _axes(vst_obj, log=log)
    assert xscale == want
    assert yscale == "linear"  # scale_x_log10 only


@pytest.mark.parametrize("log, want", [(None, "linear"), (True, "log"), (False, "linear")])
def test_mvp_x_axis_follows_log(mvp_obj, log, want):
    xscale, yscale, _ = _axes(mvp_obj, log=log)
    assert xscale == want
    assert yscale == "linear"


def test_the_most_variable_genes_are_drawn_at_their_own_value(vst_obj):
    md = vst_obj.get_assay().meta_data
    _, _, drawn = _axes(vst_obj)
    want = np.column_stack([md["mean"].values, md["variance.standardized"].values])
    order = np.lexsort((drawn[:, 1], drawn[:, 0]))
    want = want[np.lexsort((want[:, 1], want[:, 0]))]
    np.testing.assert_allclose(drawn[order], want, rtol=0, atol=0)
    assert drawn[:, 1].max() == md["variance.standardized"].max()


def test_sct_draws_residual_variance_on_a_log_axis():
    obj = _toy()
    tc.sctransform(obj, verbose=False)
    fig = tc.variable_feature_plot(obj, label=False)
    try:
        ax = fig.axes[0]
        assert ax.get_xscale() == "log"
        assert ax.get_xlabel() == "Geometric Mean of Expression"
        assert ax.get_ylabel() == "Residual Variance"
        md = obj.get_assay().meta_data
        drawn = np.vstack([c.get_offsets() for c in ax.collections if len(c.get_offsets())])
        assert np.isclose(drawn[:, 1].max(), md["residual_variance"].max(), rtol=0, atol=0)
    finally:
        plt.close(fig)
