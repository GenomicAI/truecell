"""dot_plot draws what Seurat's DotPlot draws (#208).

``tests/data/r_dot_plot_reference.json`` is written by
``tests/data/make_dot_plot_reference.R``: Seurat 6.0.1's ``DotPlot()$data``
on the 12 x 90 counts matrix it stores, called with the defaults, with
``scale = FALSE``, with clipping limits the z-scores reach, and on one group.
The average was the mean of the log values, and ``scale=False`` took a second
logarithm of it.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.plotting import _dot_plot_data

REF = json.loads((Path(__file__).parent / "data" / "r_dot_plot_reference.json").read_text())
CALLS = {"default": {}, "unscaled": {"scale": False}, "clipped": {"col_min": -1.0, "col_max": 1.5}}


def _obj(one_group=False):
    counts = np.asarray(REF["counts"], dtype=float)
    group = np.asarray(REF["group"])
    cells = list(REF["cells"])
    if one_group:
        keep = group == "f"
        counts, group, cells = counts[:, keep], group[keep], [c for c, k in zip(cells, keep) if k]
    obj = tc.create_truecell_object(sp.csc_matrix(counts), feature_names=list(REF["genes"]),
                                    cell_names=cells)
    tc.normalize_data(obj)
    levels = [lv for lv in REF["levels"] if lv in set(group)]
    obj.idents = pd.Categorical(group, categories=levels)
    return obj


def _r_table(ref):
    """R's long table as feature x group matrices, in the stored level order."""
    genes, levels = REF["genes"], [lv for lv in REF["levels"] if lv in set(ref["id"])]
    out = {k: np.full((len(genes), len(levels)), np.nan) for k in ("avg_exp", "pct_exp", "avg_exp_scaled")}
    for i, (f, g) in enumerate(zip(ref["features"], ref["id"])):
        for k, mat in out.items():
            mat[genes.index(f), levels.index(g)] = ref[k][i]
    return levels, out


@pytest.mark.parametrize("call", list(CALLS))
def test_the_numbers_are_seurats(call):
    levels, r = _r_table(REF[call])
    kw = {"scale": True, "col_min": -2.5, "col_max": 2.5} | CALLS[call]
    got_levels, avg, pct, color, scaled = _dot_plot_data(
        _obj(), REF["genes"], None, None, "data", kw["scale"], kw["col_min"], kw["col_max"])
    assert list(got_levels) == levels
    assert scaled is kw["scale"]
    np.testing.assert_allclose(avg, r["avg_exp"], rtol=1e-12)
    np.testing.assert_allclose(pct * 100, r["pct_exp"], rtol=1e-12)
    np.testing.assert_allclose(color, r["avg_exp_scaled"], rtol=1e-12, atol=1e-12)


def test_one_group_is_left_unscaled_with_seurats_warning():
    _, r = _r_table(REF["one_group"])
    with pytest.warns(UserWarning, match="^" + REF["one_group_warning"] + "$"):
        _, _, _, color, scaled = _dot_plot_data(_obj(one_group=True), REF["genes"], None, None,
                                                "data", True, -2.5, 2.5)
    assert scaled is False
    np.testing.assert_allclose(color, r["avg_exp_scaled"], rtol=1e-12)


@pytest.mark.parametrize("call", list(CALLS))
def test_each_dot_has_the_colour_seurat_gives_it(call):
    """The colour bar spans the values drawn, as ggplot's does; each dot's colour
    is its value's place on it."""
    plt = pytest.importorskip("matplotlib.pyplot")
    import matplotlib as mpl

    levels, r = _r_table(REF[call])
    fig = tc.dot_plot(_obj(), REF["genes"], **CALLS[call])
    try:
        vals = r["avg_exp_scaled"]
        cmap = mpl.colors.LinearSegmentedColormap.from_list("dotplot", ["lightgrey", "blue"])
        norm = mpl.colors.Normalize(vmin=np.nanmin(vals), vmax=np.nanmax(vals))
        ax = fig.axes[0]
        drawn = {}
        for c in ax.collections:
            off = c.get_offsets()
            if len(off) == 1:
                drawn[(round(float(off[0][0])), round(float(off[0][1])))] = c.get_facecolor()[0]
        expected = {(fi, gi) for fi in range(len(REF["genes"])) for gi in range(len(levels))
                    if r["pct_exp"][fi, gi] > 0}
        assert set(drawn) == expected
        for (fi, gi), rgba in drawn.items():
            np.testing.assert_allclose(rgba, cmap(norm(vals[fi, gi])), atol=1e-12)
        cbar = fig.axes[1]
        assert cbar.get_ylim() == pytest.approx((np.nanmin(vals), np.nanmax(vals)))
    finally:
        plt.close(fig)
