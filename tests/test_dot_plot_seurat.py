"""dot_plot draws what Seurat's DotPlot draws (#208).

``tests/data/r_dot_plot_reference.json`` is written by
``tests/data/make_dot_plot_reference.R``: Seurat 6.0.1's ``DotPlot()$data``
and the limits of ggplot's colour scale on the 13 x 90 counts matrix it
stores, called with the defaults, with ``scale = FALSE``, with clipping limits
the z-scores reach, with ``dot.min``, with a metadata column past 709 (whose
``expm1`` overflows, in R too) beside the genes, and on one group. The average was the mean of the log values, and
``scale=False`` took a second logarithm of it.
"""
import json
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.plotting import _dot_plot_data

REF = json.loads((Path(__file__).parent / "data" / "r_dot_plot_reference.json").read_text())
GENES = list(REF["genes"])
CALLS = {
    "default": {},
    "unscaled": {"scale": False},
    "clipped": {"col_min": -1.0, "col_max": 1.5},
    "dot_min": {"dot_min": 0.3},
    "with_meta": {"features": [*GENES, "big"]},
    "with_meta_unscaled": {"features": [*GENES, "big"], "scale": False},
    "one_group": {},
    "one_group_unscaled": {"scale": False},
}
NONFINITE = {"NA": np.nan, "NaN": np.nan, "Inf": np.inf, "-Inf": -np.inf}


def _num(values):
    return np.array([NONFINITE[v] if isinstance(v, str) else v for v in values], dtype=float)


def _obj(one_group=False):
    counts = np.asarray(REF["counts"], dtype=float)
    group = np.asarray(REF["group"])
    cells = list(REF["cells"])
    if one_group:
        keep = group == "f"
        counts, group, cells = counts[:, keep], group[keep], [c for c, k in zip(cells, keep) if k]
    obj = tc.create_truecell_object(sp.csc_matrix(counts), feature_names=GENES, cell_names=cells)
    tc.normalize_data(obj)
    obj.meta_data["big"] = 500.0 + 5.0 * (np.flatnonzero(np.isin(REF["cells"], cells)) + 1)
    levels = [lv for lv in REF["levels"] if lv in set(group)]
    obj.idents = pd.Categorical(group, categories=levels)
    return obj


def _call(name):
    kw = {"features": GENES, "scale": True, "col_min": -2.5, "col_max": 2.5, "dot_min": 0.0}
    kw.update(CALLS[name])
    return _obj(one_group=name.startswith("one_group")), kw


@contextmanager
def _no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        yield


def _r_table(ref, features):
    """R's long table as feature x group matrices, in the stored level order."""
    levels = [lv for lv in REF["levels"] if lv in set(ref["id"])]
    out = {k: np.full((len(features), len(levels)), np.nan) for k in ("avg_exp", "pct_exp", "avg_exp_scaled")}
    for k, mat in out.items():
        for f, g, v in zip(ref["features"], ref["id"], _num(ref[k])):
            mat[features.index(f), levels.index(g)] = v
    return levels, out


@pytest.mark.parametrize("name", list(CALLS))
def test_the_numbers_are_seurats(name):
    obj, kw = _call(name)
    levels, r = _r_table(REF[name], kw["features"])
    with pytest.warns(UserWarning) if REF[name]["warning"] else _no_warning():
        got_levels, avg, pct, color, scaled, _ = _dot_plot_data(
            obj, kw["features"], None, None, "data", kw["scale"], kw["col_min"], kw["col_max"])
    assert list(got_levels) == levels
    assert scaled is (kw["scale"] and len(levels) > 1)
    np.testing.assert_allclose(avg, r["avg_exp"], rtol=1e-12)
    shown = ~np.isnan(r["pct_exp"])                  # dot.min sets R's pct to NA
    np.testing.assert_allclose((pct * 100)[shown], r["pct_exp"][shown], rtol=1e-12)
    assert (pct[~shown] < kw["dot_min"]).all()
    np.testing.assert_allclose(color, r["avg_exp_scaled"], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", ["one_group", "one_group_unscaled"])
def test_one_group_warns_as_seurat_does_whether_or_not_it_scales(name):
    obj, _ = _call(name)
    with pytest.warns(UserWarning, match="^" + REF[name]["warning"] + "$"):
        tc.dot_plot(obj, GENES, **CALLS[name])


@pytest.mark.parametrize("name", list(CALLS))
def test_each_dot_has_the_colour_seurat_gives_it(name):
    """The colour bar spans every finite value, the hidden dots included, as
    ggplot's does; each dot's colour is its value's place on it, and a value
    that is not finite is grey50, ggplot's na.value."""
    plt = pytest.importorskip("matplotlib.pyplot")
    import matplotlib as mpl

    obj, kw = _call(name)
    levels, r = _r_table(REF[name], kw["features"])
    plot_kw = {k: v for k, v in CALLS[name].items() if k != "features"}
    with pytest.warns(UserWarning) if REF[name]["warning"] else _no_warning():
        fig = tc.dot_plot(obj, kw["features"], **plot_kw)
    try:
        vals = r["avg_exp_scaled"]
        lo, hi = REF[name]["limits"]
        cmap = mpl.colors.LinearSegmentedColormap.from_list("dotplot", ["lightgrey", "blue"])
        norm = mpl.colors.Normalize(vmin=lo, vmax=hi)
        drawn = {}
        for c in fig.axes[0].collections:
            off = c.get_offsets()
            if len(off) == 1:
                drawn[(round(float(off[0][0])), round(float(off[0][1])))] = c.get_facecolor()[0]
        pct = r["pct_exp"]
        expected = {(fi, gi) for fi in range(len(kw["features"])) for gi in range(len(levels))
                    if pct[fi, gi] > 0}                  # NA (dot.min) and 0 % are not drawn
        assert set(drawn) == expected
        for (fi, gi), rgba in drawn.items():
            want = cmap(norm(vals[fi, gi])) if np.isfinite(vals[fi, gi]) else mpl.colors.to_rgba("#7F7F7F")
            np.testing.assert_allclose(rgba, want, atol=1e-12)
        assert fig.axes[1].get_ylim() == pytest.approx((lo, hi))
    finally:
        plt.close(fig)


def test_one_value_sits_at_the_middle_of_the_ramp():
    """With no range, ggplot draws the value at the middle of the ramp; a zero
    range made matplotlib put it at the bottom, the colour of no expression."""
    plt = pytest.importorskip("matplotlib.pyplot")
    import matplotlib as mpl

    with pytest.warns(UserWarning, match="Only one identity"):
        fig = tc.dot_plot(_obj(one_group=True), ["g7"])
    try:
        cmap = mpl.colors.LinearSegmentedColormap.from_list("dotplot", ["lightgrey", "blue"])
        dot = next(c for c in fig.axes[0].collections if len(c.get_offsets()) == 1)
        np.testing.assert_allclose(dot.get_facecolor()[0], cmap(0.5), atol=1e-12)
    finally:
        plt.close(fig)


def test_another_layer_is_averaged_as_it_is():
    """Seurat's DotPlot reads only data. counts are not log-normalised, so they are
    averaged as they are: no expm1, which overflows past 709, and no log1p."""
    obj = _obj()
    counts = np.asarray(REF["counts"], dtype=float)
    group = np.asarray(REF["group"])
    levels, avg, _, color, _, _ = _dot_plot_data(obj, GENES, None, None, "counts", False, -2.5, 2.5)
    want = np.stack([counts[:, group == g].mean(axis=1) for g in levels], axis=1)
    np.testing.assert_allclose(avg, want, rtol=1e-12)
    np.testing.assert_allclose(color, want, rtol=1e-12)


def test_a_group_with_a_missing_average_leaves_the_others_scaled():
    """R's scale() leaves NA out of the mean and the SD, so Seurat's DotPlot colours
    the other groups; one NaN made every group of the feature grey here."""
    obj = _obj()
    levels = [str(g) for g in obj.idents.categories]
    first = np.asarray(obj.idents == levels[0])
    score = np.linspace(0.1, 1.0, len(first))
    obj.meta_data["score"] = np.where(first, np.nan, score)
    got_levels, avg, _, color, _, _ = _dot_plot_data(obj, ["score"], None, None, None, True, -2.5, 2.5)
    assert got_levels == levels and np.isnan([avg[0, 0], color[0, 0]]).all()
    x = np.log1p(avg[0, 1:])
    np.testing.assert_allclose(color[0, 1:], (x - x.mean()) / x.std(ddof=1), rtol=1e-12)
