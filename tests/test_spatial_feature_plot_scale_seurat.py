"""image_feature_plot's and spatial_feature_plot's colour scales are Seurat's (#278).

``tests/data/r_spatial_feature_plot_reference.json`` is written by
``tests/data/make_spatial_feature_plot_reference.R``: the limits and colours
Seurat 6.0.1's ``ImageFeaturePlot`` and ``SpatialFeaturePlot`` draw on an object
with two images. Both scales started at 0 whatever the values, and neither
function took cutoffs.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.spatial.fov import create_fov

plt = pytest.importorskip("matplotlib.pyplot")

REF = json.loads(
    (Path(__file__).parent / "data" / "r_spatial_feature_plot_reference.json").read_text())
CELLS = list(REF["cells"])
N1 = REF["n_s1"]
PLOTS = {"image": tc.image_feature_plot, "spatial": tc.spatial_feature_plot}
GREY50 = (127 / 255, 127 / 255, 127 / 255, 1.0)


@pytest.fixture(params=[None, 1.0], ids=["points", "spots"])
def obj(request):
    o = tc.create_truecell_object(sp.csc_matrix(np.asarray(REF["counts"], dtype=float)),
                                  assay="Spatial", feature_names=list(REF["genes"]),
                                  cell_names=CELLS)
    tc.normalize_data(o)
    coords = pd.DataFrame({"x": REF["x"], "y": REF["y"], "cell": CELLS})
    o.images = {name: create_fov(coords.iloc[rows], radius=request.param, key=f"{name}_")
                for name, rows in (("s1", slice(0, N1)), ("s2", slice(N1, None)))}
    score = np.asarray(REF["score"], dtype=float)
    o.meta_data["score"] = score
    o.meta_data["big"] = REF["big"]
    o.meta_data["half"] = np.where(np.arange(len(CELLS)) < N1, 0.0, 3.0)
    for name, bad in (("score_nan", np.nan), ("score_inf", np.inf)):
        o.meta_data[name] = np.where(np.arange(len(CELLS)) == 7, bad, score)
    for name, value in (("flat0", 0.0), ("flat5", 5.0), ("flatneg", -2.0)):
        o.meta_data[name] = value
    yield o
    plt.close("all")


def _draw(plot, obj, feature, **kwargs):
    """The figure, its two panels' collections, and the warnings heard."""
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        fig = PLOTS[plot](obj, feature, **kwargs)
    fig.canvas.draw()                                   # colours are mapped at draw time
    return fig, [ax.collections[0] for ax in fig.axes[:2]], [str(w.message) for w in heard]


@pytest.mark.parametrize("plot", list(PLOTS))
@pytest.mark.parametrize("case", REF["cases"], ids=[
    f"{c['feature']}-{c['min_cutoff']}-{c['max_cutoff']}" for c in REF["cases"]])
def test_every_panel_has_seurats_limits(obj, plot, case):
    _, panels, _ = _draw(plot, obj, case["feature"], min_cutoff=case["min_cutoff"],
                         max_cutoff=case["max_cutoff"])
    expected = [tuple(limits) for limits in case[plot]]
    if case["feature"] == "score_nan" and plot == "spatial" and case["max_cutoff"] is None:
        # R's max() of values with a NaN is NA, so Seurat's panels lose their shared
        # maximum. truecell keeps it, taken over the other spots.
        top = max(hi for _, hi in expected)
        assert expected[0][1] < top
        expected = [(lo, top) for lo, _ in expected]
    for coll, (lo, hi) in zip(panels, expected):
        if lo < hi:                                     # else: test_one_value_... below
            assert coll.get_clim() == pytest.approx((lo, hi), rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("plot", list(PLOTS))
@pytest.mark.parametrize("case", REF["positions"], ids=[c["feature"] for c in REF["positions"]])
def test_one_value_in_a_panel_is_drawn_where_seurat_draws_it(obj, plot, case):
    """A panel with one value has no range. ImageFeaturePlot draws a 0 in the first
    colour (FeaturePlot, in the middle one) and anything else in the middle;
    SpatialFeaturePlot draws the middle colour unless the feature is higher elsewhere."""
    feature, cutoffs = case["feature"], {}
    if feature == "crossed":
        feature, cutoffs = "score", {"min_cutoff": 1, "max_cutoff": -1}
    _, panels, heard = _draw(plot, obj, feature, **cutoffs)
    cmap = plt.get_cmap("viridis")
    for coll, (position,) in zip(panels, case[plot]["positions"]):
        np.testing.assert_allclose(np.unique(coll.get_facecolors(), axis=0), [cmap(float(position))])
    if plot == "image":
        assert [m.replace("\u201c", "").replace("\u201d", "") for m in heard] == case[plot]["warnings"]
    elif cutoffs:
        # Seurat is silent; truecell says why a varying feature has one colour.
        assert len(heard) == 1 and "all spots have one colour" in heard[0]
    else:
        assert heard == []


@pytest.mark.parametrize("plot", list(PLOTS))
def test_a_nan_is_drawn_or_left_out_as_in_seurat(obj, plot):
    """ImageFeaturePlot leaves the cell out with a warning, SpatialFeaturePlot draws
    it in grey50."""
    ref = REF["nan"][plot]
    _, panels, heard = _draw(plot, obj, "score_nan")
    offsets = np.asarray(panels[0].get_offsets())
    assert len(offsets) == ref["drawn"]
    assert heard == ref["warnings"]
    at = np.isclose(offsets, [REF["x"][7], REF["y"][7]]).all(axis=1)
    if ref["colour"] is None:
        assert not at.any()
    else:
        assert ref["colour"] == "#7F7F7F"
        np.testing.assert_allclose(panels[0].get_facecolors()[at], [GREY50])


@pytest.mark.parametrize("plot", list(PLOTS))
def test_an_infinite_value_is_grey_unless_a_cutoff_clips_it(obj, plot):
    """Without a cutoff Seurat stops on one; truecell draws it as feature_plot does."""
    others = np.delete(np.asarray(REF["score"], dtype=float), 7)
    _, panels, _ = _draw(plot, obj, "score_inf")
    top = others[:N1 - 1].max() if plot == "image" else others.max()
    assert panels[0].get_clim() == pytest.approx((others[:N1 - 1].min(), top))
    np.testing.assert_allclose(panels[0].get_facecolors()[7], GREY50)
    _, panels, _ = _draw(plot, obj, "score_inf", max_cutoff=1.5)
    np.testing.assert_allclose(panels[0].get_facecolors()[7], plt.get_cmap("viridis")(1.0))


@pytest.mark.parametrize("plot", list(PLOTS))
def test_every_panel_has_its_own_colour_bar(obj, plot):
    """The panels' limits differ, so one bar for all of them would misread some."""
    fig, panels, _ = _draw(plot, obj, "score")
    assert panels[0].get_clim() != panels[1].get_clim()
    bars = [ax for ax in fig.axes[2:] if ax.get_ylabel() == "score"]
    assert [ax.get_ylim() for ax in bars] == [pytest.approx(c.get_clim()) for c in panels]


def test_the_quantile_cells_are_seurats(obj):
    """With one image drawn, ImageFeaturePlot's quantiles are still over every cell of
    the object; SpatialFeaturePlot's are over that image's spots."""
    score = np.asarray(REF["score"], dtype=float)
    for plot, cells in (("image", score), ("spatial", score[:N1])):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fig = PLOTS[plot](obj, "score", image="s1", max_cutoff="q50")
        assert fig.axes[0].collections[0].get_clim()[1] == pytest.approx(np.median(cells[cells > 0]))


def test_a_feature_missing_everywhere(obj):
    obj.meta_data["none"] = np.nan
    with pytest.raises(ValueError, match="missing in every cell"):
        tc.image_feature_plot(obj, "none")
    _, panels, _ = _draw("spatial", obj, "none")
    np.testing.assert_allclose(np.unique(panels[0].get_facecolors(), axis=0), [GREY50])


@pytest.mark.parametrize("plot", PLOTS)
def test_a_nan_cutoff_clips_nothing(plot, obj):
    """Seurat's default cutoffs are NA; passed on as NaN, they greyed every cell."""
    _, plain, _ = _draw(plot, obj, "score")
    _, with_nan, heard = _draw(plot, obj, "score", min_cutoff=np.nan, max_cutoff=np.nan)
    assert [p.get_clim() for p in with_nan] == [p.get_clim() for p in plain]
    for a, b in zip(with_nan, plain):
        np.testing.assert_array_equal(a.get_facecolors(), b.get_facecolors())
    assert heard == []


def test_an_image_of_zeros_and_a_missing_cell_is_still_constant(obj):
    """truecell's choice: Seurat's ``unique()`` counts the NA as a second value."""
    n = len(CELLS)
    obj.meta_data["zeros_nan"] = np.where(np.arange(n) == 0, np.nan, 0.0)
    _, panels, heard = _draw("image", obj, "zeros_nan")
    assert panels[0].get_clim() == (0.0, 1.0)
    assert sum("same value" in h for h in heard) == 2
