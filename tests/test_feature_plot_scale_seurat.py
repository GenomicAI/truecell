"""feature_plot's colour scale has Seurat's limits (#209).

``tests/data/r_feature_plot_reference.json`` is written by
``tests/data/make_feature_plot_reference.R``: the limits of the colour scale
Seurat 6.0.1's ``FeaturePlot`` draws for a score centred on zero, a column of
1,000 to 2,500, ``nFeature_RNA`` and a gene, with and without cutoffs. The
scale started at 0 whatever the values, so every cell at or below 0 of a
module score was the same grey, and the lower part of the scale of
``nFeature_RNA`` was never used.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.dimreduc import DimReduc

REF = json.loads((Path(__file__).parent / "data" / "r_feature_plot_reference.json").read_text())


@pytest.fixture(scope="module")
def obj():
    pytest.importorskip("matplotlib")
    cells = list(REF["cells"])
    o = tc.create_truecell_object(sp.csc_matrix(np.asarray(REF["counts"], dtype=float)),
                                  feature_names=list(REF["genes"]), cell_names=cells)
    tc.normalize_data(o)
    o.reductions["emb"] = DimReduc(cell_embeddings=np.asarray(REF["emb"], dtype=float),
                                   cell_names=cells, assay_used="RNA", key="emb_")
    o.meta_data["score"] = REF["score"]
    o.meta_data["big"] = REF["big"]
    return o


def _clim(obj, case):
    plt = pytest.importorskip("matplotlib.pyplot")
    fig = tc.feature_plot(obj, case["feature"], reduction="emb",
                          min_cutoff=case["min_cutoff"], max_cutoff=case["max_cutoff"])
    try:
        return fig.axes[0].collections[1].get_clim()
    finally:
        plt.close(fig)


@pytest.mark.parametrize("case", REF["cases"],
                         ids=[f"{c['feature']}-{c['min_cutoff']}-{c['max_cutoff']}" for c in REF["cases"]])
def test_the_colour_scale_has_seurats_limits(obj, case):
    assert _clim(obj, case) == pytest.approx(tuple(case["limits"]), rel=1e-12, abs=1e-12)


def test_a_score_below_zero_is_on_the_scale_not_grey(obj):
    """The issue's case: a score's cells at or below 0 were all the same grey. Only
    the cells at the minimum are now at the bottom of the scale."""
    plt = pytest.importorskip("matplotlib.pyplot")
    score = np.asarray(REF["score"])
    fig = tc.feature_plot(obj, "score", reduction="emb")
    try:
        grey, coloured = fig.axes[0].collections[:2]
        assert len(grey.get_offsets()) == int((score == score.min()).sum())
        assert len(coloured.get_offsets()) == int((score > score.min()).sum())
    finally:
        plt.close(fig)


@pytest.mark.parametrize("column", ["score", "negative"])
def test_cutoffs_that_leave_no_range_fall_back_to_the_features_own_range(obj, column):
    """The fallback is the feature's range, not 0 to its maximum, and it applies to a
    feature whose values are all below 0 as well."""
    plt = pytest.importorskip("matplotlib.pyplot")
    obj.meta_data["negative"] = -np.abs(np.asarray(REF["score"])) - 1.0
    values = obj.meta_data[column].to_numpy()
    lo, hi = float(values.min()), float(values.max())
    mid = (lo + hi) / 2
    with pytest.warns(UserWarning, match="colour scale no range") as seen:
        fig = tc.feature_plot(obj, column, reduction="emb", min_cutoff=mid + 0.5, max_cutoff=mid - 0.5)
    try:
        assert fig.axes[0].collections[1].get_clim() == pytest.approx((lo, hi))
        assert f"{lo:.3g} to {hi:.3g}" in str(seen[0].message)
    finally:
        plt.close(fig)


def _colours(fig, ax=0):
    """The face colour of every cell drawn in a panel, by the cell's position."""
    fig.canvas.draw()                                   # colours are mapped at draw time
    out = {}
    for c in fig.axes[ax].collections:
        for xy, rgba in zip(c.get_offsets(), np.broadcast_to(c.get_facecolors(), (len(c.get_offsets()), 4))):
            out[tuple(np.round(xy, 9))] = tuple(rgba)
    return out


@pytest.mark.parametrize("bad", [np.nan, -np.inf, np.inf])
def test_a_value_that_is_not_finite_is_drawn_dark_grey_and_left_out_of_the_scale(obj, bad):
    """One NaN or infinite value blanked the panel: the scale's limits became NaN.
    ggplot leaves such values out of the scale and draws them in grey50."""
    plt = pytest.importorskip("matplotlib.pyplot")
    import matplotlib as mpl

    score = np.asarray(REF["score"], dtype=float).copy()
    score[7] = bad
    obj.meta_data["with_bad"] = score
    fig = tc.feature_plot(obj, "with_bad", reduction="emb")
    try:
        ok = np.delete(score, 7)
        assert fig.axes[0].collections[1].get_clim() == pytest.approx((ok.min(), ok.max()))
        colours = _colours(fig)
        emb = np.asarray(REF["emb"], dtype=float)
        assert len(colours) == len(score)                       # every cell drawn,
        assert sum(len(c.get_offsets()) for c in fig.axes[0].collections) == len(score)  # once
        assert colours[tuple(np.round(emb[7], 9))] == mpl.colors.to_rgba("#7F7F7F")
    finally:
        plt.close(fig)


@pytest.mark.parametrize("case", REF["constant"], ids=[f"{c['value']:g}" for c in REF["constant"]])
def test_a_feature_with_one_value_warns_and_is_drawn_where_seurat_draws_it(obj, case):
    """Seurat warns, and draws every cell in the middle of its gradient, a 0 too
    (#306): ``keep.scale = "feature"`` replaces the one-colour scale Seurat first
    gives a constant 0 with the whole gradient over limits (0, 0), and ggplot
    puts a value on a scale with no range in its middle. Every cell was grey,
    which reads as 'at the bottom of the scale', and a constant 0 still was."""
    plt = pytest.importorskip("matplotlib.pyplot")
    value = float(case["value"])
    obj.meta_data["flat"] = np.full(len(REF["cells"]), value)
    with pytest.warns(UserWarning, match=f"^All cells have the same value \\({value:g}\\) of \u201cflat\u201d$"):
        fig = tc.feature_plot(obj, "flat", reduction="emb")
    try:
        grey, coloured = fig.axes[0].collections[:2]
        assert len(grey.get_offsets()) == 0
        cmap = plt.get_cmap("YlOrRd")
        fig.canvas.draw()                                   # colours are mapped at draw time
        (position,) = case["positions"]
        np.testing.assert_allclose(coloured.get_facecolors(), [cmap(float(position))] * len(REF["cells"]))
    finally:
        plt.close(fig)


def test_a_panel_with_one_value_is_coloured_on_the_features_scale(obj):
    """With split_by, a panel whose cells share one value is not a constant
    feature: Seurat draws the panel of 0s at the bottom of the feature's scale
    (grey) and the panel of 3s at the top."""
    plt = pytest.importorskip("matplotlib.pyplot")
    import matplotlib as mpl

    n = len(REF["cells"])
    obj.meta_data["grp"] = np.tile(["a", "b"], n // 2)
    obj.meta_data["half"] = np.where(obj.meta_data["grp"] == "a", 0.0, 3.0)
    fig = tc.feature_plot(obj, "half", reduction="emb", split_by="grp")
    try:
        cmap = plt.get_cmap("YlOrRd")
        fig.canvas.draw()                                   # colours are mapped at draw time
        for ax, (position,), level in zip(fig.axes[:2], REF["split_constant"], ["a", "b"]):
            drawn = [c for c in ax.collections if len(c.get_offsets())]
            assert sum(len(c.get_offsets()) for c in drawn) == n // 2, level
            colours = {tuple(rgba) for c in drawn for rgba in c.get_facecolors()}
            expected = mpl.colors.to_rgba("#D3D3D3") if position == 0 else cmap(float(position))
            assert colours == {tuple(expected)}, level
    finally:
        plt.close(fig)


def test_a_quantile_of_a_feature_with_nothing_above_zero_clips_nothing(obj):
    """R's quantile of no values is NA, which clips nothing: no warning, and the
    scale is the feature's range. 0 stood in for it, and the cutoffs then looked
    as though they had left the scale no range."""
    plt = pytest.importorskip("matplotlib.pyplot")
    obj.meta_data["below"] = -np.abs(np.asarray(REF["score"], dtype=float)) - 1.0
    values = obj.meta_data["below"].to_numpy()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = tc.feature_plot(obj, "below", reduction="emb", min_cutoff="q05", max_cutoff="q95")
    try:
        assert fig.axes[0].collections[1].get_clim() == pytest.approx((values.min(), values.max()))
    finally:
        plt.close(fig)


def test_with_split_by_every_panel_has_the_features_whole_range(obj):
    """keep.scale = "feature": the default limits come from every cell, shared by
    the panels, not from each panel's own cells."""
    plt = pytest.importorskip("matplotlib.pyplot")
    score = np.asarray(REF["score"], dtype=float)
    half = np.where(score >= np.median(score), "high", "low")
    obj.meta_data["half"] = half
    fig = tc.feature_plot(obj, "score", reduction="emb", split_by="half")
    try:
        for ax in (0, 1):
            coloured = [c for c in fig.axes[ax].collections if c.get_array() is not None]
            assert coloured[0].get_clim() == pytest.approx((score.min(), score.max()))
        assert score[half == "high"].min() > score.min()           # a panel's own range differs
    finally:
        plt.close(fig)
