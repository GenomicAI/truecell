"""The options of ``which_cells``, ``subset``, ``crop`` and the plots, against Seurat 6.0.1.

The numbers come from tests/data/make_plot_options_r_reference.R, read out of Seurat's own
plots; pictures are not compared. The object is that of test_plots_vs_seurat.py.
"""
import json
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest

import truecell as tc
from tests.test_plots_vs_seurat import (  # noqa: F401
    CELLS, DATA, LEVELS, R as PLOTS, _close_figures, _hex, _points, obj as _obj)
from truecell._r_hclust import hclust_complete
from truecell.plotting import _GGPLOT_SIZE_TO_MPL_AREA, _MARKERS, _dot_plot_data

matplotlib.use("Agg")
from matplotlib.collections import PathCollection, PolyCollection  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.markers import MarkerStyle  # noqa: E402

R = json.loads((DATA / "plot_options_r_reference.json").read_text())
W, SOME = R["which"], R["some"]
G4 = ["g20", "g14", "g08", "g19"]
HUE = dict(zip(LEVELS, ["#f8766d", "#7cae00", "#00bfc4", "#c77cff"]))


@pytest.fixture(scope="module")
def obj(_obj):                                                     # noqa: F811
    o = _obj.subset(cells=CELLS)
    o.idents = "group"
    m = o.meta_data
    m["half"], m["third"] = R["half"], R["third"]
    m["gap"] = [None if i % 5 == 0 else s for i, s in enumerate(PLOTS["score"], 1)]
    m["flag"] = m["score"] > 0
    return o


# ---- cells ---------------------------------------------------------------------------------

@pytest.mark.parametrize("case,options", [
    ("gene", dict(expression="g20 > 2 & score < 0.5")),
    ("or", dict(expression="g01 > 0 | group == '10'")),
    ("or", dict(expression="g01 > 0 or group == 10")),              # a level by its number
    ("among", dict(expression="group in ['2', 'rare']")),
    ("negated", dict(expression="!flag & peak > 0")),
    ("gap", dict(expression="gap > 0")),
    ("gap_not", dict(expression="!(gap > 0)")),                      # missing is neither
    ("gap_or", dict(expression="gap > 0 | peak > 0")),
    ("gap_inverted", dict(expression="gap > 0", invert=True)),
    ("sum", dict(expression="g20 - 2 * g14 > -1")),
    ("pc", dict(expression="PC_1 > 0")),
    ("idents", dict(ident="10", expression="score > 0")),
    ("cells", dict(cells=SOME, expression="score > 0")),
    ("counts", dict(expression="g20 >= 9", layer="counts")),
    ("inverted", dict(cells=SOME, invert=True)),
    ("down", dict(downsample=7)),
    ("down_seed", dict(downsample=3, seed=42)),
    ("down_cells", dict(cells=SOME, downsample=2)),
    ("down_inverted", dict(ident="2", invert=True, downsample=5)),
    ("down_where", dict(expression="score > 0", downsample=4)),
    ("down_large", dict(downsample=1000)),
])
def test_which_cells(obj, case, options):
    assert obj.which_cells(**options) == W[case]


@pytest.mark.parametrize("case,options", [
    ("subset", dict(subset="nFeature_RNA > 15 & g20 > 1")),
    ("subset_down", dict(downsample=7)),
    ("subset_inverted", dict(idents="10", invert=True)),
    ("subset_both", dict(idents=["2", "10"], subset="score > 0", downsample=4)),
])
def test_subset(obj, case, options):
    assert obj.subset(**options).cell_names() == W[case]


def test_downsample_with_cells_that_have_no_identity(obj):
    """Known difference. Seurat puts an empty place into every identity for each cell without
    one, draws those too and drops them, so it returns fewer cells than there could be."""
    o = obj.subset(cells=CELLS)
    o.idents = "labelled"
    label = dict(zip(CELLS, PLOTS["labelled"]))
    def each(cells):
        return pd.Series([label[c] or "none" for c in cells]).value_counts().to_dict()
    assert each(o.which_cells(downsample=5)) == {"B cell": 5, "10": 5, "2": 5, "rare": 1, "none": 5}
    assert min(each(W["down_missing"]).values()) < 5 and len(W["down_missing"]) == 16


def test_a_condition_as_true_or_false_for_each_cell(obj):
    high = obj.meta_data["score"] > 0
    want = obj.which_cells(expression="score > 0")
    assert obj.which_cells(expression=high) == obj.which_cells(expression=list(high)) == want
    assert obj.which_cells(expression=high.sample(frac=1, random_state=1)) == want      # by name
    with pytest.raises(ValueError, match="values for"):
        obj.which_cells(expression=[True, False])
    with pytest.raises(ValueError, match="True or False"):
        obj.which_cells(expression=obj.meta_data["score"])


@pytest.mark.parametrize("condition,error,match", [
    ("nope > 1", KeyError, "nope"),
    ("HLA-A > 1", KeyError, "backticks"),
    ("group > 'a'", ValueError, "equal or not"),
    ("group + 1 > 2", ValueError, "arithmetic"),
    ("g20 = 2", ValueError, "not understood"),
    ("g20 >", ValueError, "not complete"),
    ("g20", ValueError, "true or false"),
    ("1 > 2", ValueError, "needs a metadata column"),
    ("__import__('os').system('x') > 1", ValueError, "Cannot read"),
    ("", ValueError, "not complete"),
])
def test_a_condition_that_cannot_be_read_says_why(obj, condition, error, match):
    with pytest.raises(error, match=match):
        obj.which_cells(expression=condition)


def test_options_that_make_no_sense_stop(obj):
    for size in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="downsample"):
            obj.which_cells(downsample=size)
    with pytest.raises(ValueError, match="invert needs"):
        obj.subset(invert=True)
    with pytest.raises(ValueError, match="No cells found"):
        obj.subset(subset="score > 2")


def test_identities_from_a_column_by_its_name(obj):
    o = obj.subset(cells=CELLS)
    o.idents = "third"
    assert list(o.idents) == R["third"]
    o.idents = "labelled"
    assert list(o.idents.categories) == LEVELS
    with pytest.raises(KeyError, match="not a metadata column"):
        o.idents = "thrid"


# ---- crop ------------------------------------------------------------------------------------

@pytest.mark.parametrize("case", range(4))
def test_crop_keeps_every_outline_that_meets_the_box(case):
    """Corners in the box, edges across it, and outlines all around it."""
    r = R["crop"]
    rings = pd.DataFrame({"x": r["x"], "y": r["y"], "cell": np.repeat([f"r{i:02d}" for i in range(1, 81)], 5)})
    fov = tc.create_fov(rings, type_="segmentation", assay="RNA")
    x0, x1, y0, y1 = r["boxes"][case]
    inside = rings[rings["x"].between(x0, x1) & rings["y"].between(y0, y1)]["cell"]
    assert set(inside) < set(r["kept"][case])                       # corners alone miss some
    assert sorted(fov.crop((x0, x1), (y0, y1)).cells()) == r["kept"][case]


# ---- dim_plot --------------------------------------------------------------------------------

PCA = np.array(PLOTS["pca"])


def _cells_at(places, a=0, b=1):
    at = {tuple(np.round(p, 6)): c for p, c in zip(PCA[:, [a, b]], CELLS)}
    return [at[tuple(np.round(p, 6))] for p in places]


def _sizes(ax):
    return np.concatenate([np.broadcast_to(c.get_sizes(), len(c.get_offsets())) for c in ax.collections
                           if isinstance(c, PathCollection) and len(c.get_offsets())])


@pytest.mark.parametrize("case,options", [
    ("dims", dict(dims=(3, 1))), ("some", dict(cells=SOME)),
    ("shapes", dict(shape_by="third")), ("shapes_missing", dict(shape_by="labelled")),
    ("shuffle", dict(shuffle=True)), ("shuffle_seed", dict(shuffle=True, seed=7)),
    ("order", dict(order=True)), ("order_missing", dict(group_by="labelled", order=True)),
    ("order_names", dict(order=["2", "B cell"])), ("order_one", dict(order="10")),
    ("highlight", dict(cells_highlight=SOME)), ("highlight_two", dict(cells_highlight=R["picked"])),
])
def test_dim_plot_options(obj, case, options):
    r = R["dims"][case]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ax = tc.dim_plot(obj, reduction="pca", label=False, **options).axes[0]
    places, colours = _points(ax)
    ours = _cells_at(places, *((2, 0) if case == "dims" else (0, 1)))
    theirs = [_hex(c) for c in r["colour"]]
    if case in ("dims", "some", "shapes", "shapes_missing"):        # group by group here
        shapes = r.get("shape") or [0] * len(theirs)
        assert dict(zip(ours, colours)) == {
            c: k for c, k, shape in zip(r["cells"], theirs, shapes) if shape is not None}
    else:                                                           # which cell lies on which
        assert ours == r["cells"]
        assert colours == theirs
    if case.startswith("highlight"):
        ratio = _sizes(ax)[np.isin(ours, sum(R["picked"].values(), []) if "two" in case else SOME)]
        assert set(r["size"]) == {1.0} or len(set(r["size"])) == 2
        assert ratio == pytest.approx(_GGPLOT_SIZE_TO_MPL_AREA)     # Seurat's size 1


def test_shapes_by_cell(obj):
    """ggplot's numbers for the shapes: 16 a circle, 17 a triangle, 15 a square, 3 a plus."""
    r = R["dims"]["shapes"]
    ax = tc.dim_plot(obj, reduction="pca", shape_by="third", label=False).axes[0]
    points = next(c for c in ax.collections if len(c.get_offsets()) == len(CELLS))
    outlines = [MarkerStyle(m) for m in _MARKERS]
    outlines = [m.get_path().transformed(m.get_transform()).vertices for m in outlines]
    ours = {cell: next(i for i, v in enumerate(outlines) if np.array_equal(v, p.vertices))
            for cell, p in zip(_cells_at(points.get_offsets()), points.get_paths())}
    assert ours == {cell: [16, 17, 15].index(s) for cell, s in zip(r["cells"], r["shape"])}
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend == [*LEVELS, "x", "y", "z"]
    with pytest.warns(UserWarning, match="Removing 8 cells"):
        tc.dim_plot(obj, reduction="pca", shape_by="labelled")


def test_each_highlighted_group_has_its_own_colour_and_size(obj):
    """Known difference. Seurat gives the first colour to the group last by name, and the
    first size to the first group given: here "b" is red, and as large as "a" should be."""
    ax = tc.dim_plot(obj, reduction="pca", cells_highlight=R["picked"], label=False,
                     cols_highlight=["red", "blue"], sizes_highlight=[30, 50]).axes[0]
    places, colours = _points(ax)
    ours = dict(zip(_cells_at(places), zip(colours, _sizes(ax))))
    only_b, both, only_a = ours["c01"], ours["c05"], ours["c20"]
    assert only_b == (to_hex("red"), 30) and only_a == both == (to_hex("blue"), 50)
    r = R["dims"]["highlight_sizes"]
    assert set(_cells_at(places)) == set(r["cells"])


def test_highlight_takes_a_list_of_lists_and_stops_when_no_cell_is_there(obj):
    fig = tc.dim_plot(obj, reduction="pca", cells_highlight=[SOME[:3], SOME[3:]])
    assert [t.get_text() for t in fig.axes[0].get_legend().get_texts()] == [
        "Unselected", "Group_2", "Group_1"]
    with pytest.raises(KeyError, match="highlight"):
        tc.dim_plot(obj, reduction="pca", cells_highlight=["nope"])


def test_wrong_dims_cells_and_shapes_stop(obj):
    for dims in ((0, 1), (1, 4), (1,), 1, (1, 2.5)):
        with pytest.raises(ValueError, match="dims are two"):
            tc.dim_plot(obj, reduction="pca", dims=dims)
    with pytest.raises(KeyError, match="not in the object"):
        tc.feature_plot(obj, "g20", reduction="pca", cells=["c01", "nope"])
    with pytest.raises(KeyError, match="shape_by"):
        tc.dim_plot(obj, reduction="pca", shape_by="nope")
    with pytest.raises(KeyError, match="nope"):
        tc.dim_plot(obj, reduction="pca", order="nope")


def test_the_options_work_together_and_split(obj):
    fig = tc.dim_plot(obj, reduction="pca", cells=SOME, split_by="half", shape_by="third",
                      shuffle=True, dims=(2, 3))
    half = dict(zip(CELLS, R["half"]))
    for ax, level in zip(fig.axes, ("ctrl", "treated")):
        assert sorted(_cells_at(_points(ax)[0], 1, 2)) == sorted(c for c in SOME if half[c] == level)


# ---- feature_plot and feature_scatter -----------------------------------------------------------

def _colours_of_channels(colours):
    return np.array([[int(c[k:k + 2], 16) for k in (1, 3, 5)] for c in colours])


def _key(colours):
    """Seurat's matrix as the picture: the first feature across, the second upwards."""
    return np.array(colours).reshape(10, 10, 3)


def test_blend(obj):
    r = R["features"]
    fig = tc.feature_plot(obj, ["g20", "g14"], reduction="pca", blend=True, pt_size=9)
    for ax, want, title in zip(fig.axes, r["blend"], r["blend_titles"]):
        places, colours = _points(ax)
        assert dict(zip(_cells_at(places), colours)) == dict(zip(CELLS, [c.lower() for c in want]))
        assert ax.get_title() == title
    assert fig.axes[3].get_title() == r["blend_titles"][3].replace("Color", "Colour")
    key = np.asarray(fig.axes[3].images[0].get_array())
    np.testing.assert_array_equal(np.round(key * 255), _key(r["matrix"]["half"]))


def test_the_key_to_a_blend_follows_the_colours_and_the_threshold(obj):
    fig = tc.feature_plot(obj, ["g20", "g14"], reduction="pca", blend=True, blend_threshold=0.1,
                          cols=["white", "blue", "orange"])
    np.testing.assert_array_equal(np.round(np.asarray(fig.axes[3].images[0].get_array()) * 255),
                                  _key(R["features"]["matrix"]["low"]))
    for wrong, match in ((dict(blend=True), "two features"), (dict(cols=["red", "blue", "tan"]), "colormap"),
                         (dict(keep_scale="none"), "keep_scale")):
        with pytest.raises(ValueError, match=match):
            tc.feature_plot(obj, "g20", reduction="pca", **wrong)
    with pytest.raises(ValueError, match="same value"):
        tc.feature_plot(obj, ["g01", "g20"], reduction="pca", blend=True)


@pytest.mark.parametrize("keep,case", [("all", "scale_all"), (None, "scale_own")])
def test_keep_scale(obj, keep, case):
    fig = tc.feature_plot(obj, ["g20", "g14"], reduction="pca", split_by="half", keep_scale=keep)
    ours = [next(c.norm for c in ax.collections if c.get_array() is not None) for ax in fig.axes[:4]]
    np.testing.assert_allclose(sorted([n.vmin, n.vmax] for n in ours), sorted(R["features"][case]), atol=1e-7)


def test_feature_plot_labels_the_identities(obj):
    ax = tc.feature_plot(obj, "g20", reduction="pca", label=True).axes[0]
    r = R["features"]["label"]
    ours = {t.get_text(): t.get_position() for t in ax.texts}
    assert set(ours) == set(r["label"])
    for name, x, y in zip(r["label"], r["x"], r["y"]):
        np.testing.assert_allclose(ours[name], (x, y), atol=1e-9)


@pytest.mark.parametrize("case,x,y", [("plain", "g20", "score"), ("counts", "nCount_RNA", "nFeature_RNA"),
                                      ("none", "g01", "g20"), ("gap", "gap", "g20")])
def test_the_title_of_feature_scatter_is_the_correlation(obj, case, x, y):
    assert tc.feature_scatter(obj, x, y).axes[0].get_title() == (R["cor"][case] or "NA")


def test_feature_scatter_without_the_correlation(obj):
    assert tc.feature_scatter(obj, "g20", "score", plot_cor=False).axes[0].get_title() == R["cor"]["off"]


# ---- vln_plot and ridge_plot ----------------------------------------------------------------------

def _shapes(ax, across=False, log=False):
    """``{(row, side): (values, half width over the widest, colour)}``; side 0 is a whole one."""
    out = {}
    for c in ax.collections:
        if isinstance(c, PolyCollection):
            v = c.get_paths()[0].vertices
            values, at = (v[:, 0], v[:, 1]) if across else (v[:, 1], v[:, 0])
            low, high = at.min(), at.max()
            row = round((low + high) / 2) if high - low > 0.7 else round(low if low % 1 < 0.05 else high)
            side = 0 if high - low > 0.7 else 1 if high > row + 0.1 else -1
            edges = slice(1, len(v) // 2), slice(len(v) // 2 + 1, -1)     # there and back
            keep = max(edges, key=lambda e: np.abs(at[e] - row).max())
            order = np.argsort(values[keep], kind="stable")
            width, values = np.abs(at[keep][order] - row), values[keep][order]
            out[row, side] = (np.log10(values) if log else values, width / width.max(),
                              to_hex(c.get_facecolor()[0]))
    return out


def _same_violin(ours, r, tolerance=2e-3, noise=5e-5):
    y, width, colour = ours
    assert (y.min(), y.max()) == pytest.approx((r["from"], r["to"]), abs=noise)
    at = np.linspace(r["from"], r["to"], 24)[1:-1]
    # The widest of 24 places is not the widest there is, so shapes are compared as they are.
    np.testing.assert_allclose(np.interp(at, y, width), r["width"][1:-1], atol=tolerance)
    return colour


def _drawn_names(ax, axis="x"):
    return [t.get_text() for t in (ax.get_xticklabels() if axis == "x" else ax.get_yticklabels())]


@pytest.mark.parametrize("sort,case", [(False, "plain"), (True, "yes"), ("decreasing", "yes"),
                                       ("increasing", "down")])
@pytest.mark.parametrize("value", ["g20", "peak"])
def test_sort(obj, value, sort, case):
    """The highest mean first, as Seurat's ``sort = TRUE``. Known difference: there
    ``"increasing"`` gives this order too, and ``"decreasing"`` the lowest first."""
    r = R["violins"]["sort" if value == "g20" else "sort_peak"]
    assert r["up"] == r["yes"]
    fig = tc.vln_plot(obj, value, sort=sort, pt_size=0)
    assert _drawn_names(fig.axes[0]) == r[case]
    ridge = tc.ridge_plot(obj, value, sort=sort)
    names = _drawn_names(ridge.axes[0], "y")[::-1]                  # from the top
    assert names == r[case]
    if value == "g20":
        assert names == R["ridges"]["sort"][case]
    # The colours go by the order drawn, but for a group of one cell, which has no violin.
    hue = dict(zip(r[case], HUE.values()))
    names = _drawn_names(fig.axes[0])
    for (row, _), (*_, colour) in _shapes(fig.axes[0]).items():
        assert colour == hue[names[row]]


def test_violins_of_some_identities(obj):
    ax = tc.vln_plot(obj, "g20", idents=["2", "10"], pt_size=0).axes[0]
    assert _drawn_names(ax) == ["10", "2"]
    ours = _shapes(ax)
    for r in R["violins"]["idents"].values():
        assert _same_violin(ours[r["x"] - 1, 0], r) == _hex(r["fill"])
    with pytest.raises(KeyError, match="nope"):
        tc.vln_plot(obj, "g20", idents=["nope"])


def test_violins_on_a_log_axis(obj):
    ax = tc.vln_plot(obj, "g20", log=True, pt_size=0).axes[0]
    assert ax.get_yscale() == "log"
    ours = _shapes(ax, log=True)
    names = _drawn_names(ax)
    for r in R["violins"]["log"].values():
        # Seurat's noise is larger here, 1/200, and it is in the values themselves.
        _same_violin(ours[r["x"] - 1, 0], r, 0.03, 0.002)
    assert set(ours) == {(names.index(g), 0) for g in ("B cell", "10", "2")}


def test_y_max_leaves_the_cells_above_it_out(obj):
    with pytest.warns(UserWarning, match="above y_max=6.5"):
        ax = tc.vln_plot(obj, "g20", y_max=6.5, pt_size=0).axes[0]
    ours = _shapes(ax)
    for r in R["violins"]["y_max"].values():
        _same_violin(ours[r["x"] - 1, 0], r)
    np.testing.assert_allclose(ax.get_ylim(), R["violins"]["y_max_range"], atol=1e-4)
    with pytest.raises(ValueError, match="Every cell"):
        tc.ridge_plot(obj, "g20", y_max=1)


def test_the_same_limits_in_every_panel(obj):
    violins = tc.vln_plot(obj, ["g20", "g08"], same_y_lims=True, pt_size=0).axes[:2]
    np.testing.assert_allclose([ax.get_ylim() for ax in violins], R["violins"]["same"], atol=1e-4)
    ridges = tc.ridge_plot(obj, ["g20", "g08"], same_y_lims=True).axes[:2]
    np.testing.assert_allclose([ax.get_xlim() for ax in ridges], R["ridges"]["same"], atol=1e-7)


def test_two_conditions_as_the_halves_of_a_violin(obj):
    """``x`` is a half's place in Seurat's data: the first condition of each group, then
    the second."""
    ax = tc.vln_plot(obj, "g20", split_by="half", split_plot=True, idents=["2", "10"], pt_size=0).axes[0]
    ours = _shapes(ax)
    theirs = list(R["violins"]["halves"].values())
    assert len(theirs) == len(ours) == 4
    want = {}
    for r in theirs:
        row = round(r["x"]) - 1
        want.setdefault(row, []).append(r)
    for row, (left, right) in want.items():
        for side, r in ((-1, left), (1, right)):
            _same_violin(ours[row, side], r)                        # the colours are not Seurat's
        assert ours[row, -1][2] != ours[row, 1][2]
    with pytest.raises(ValueError, match="split_by"):
        tc.vln_plot(obj, "g20", split_plot=True)
    with pytest.warns(UserWarning, match="side by side"):
        tc.vln_plot(obj, "g20", split_plot=True, split_by="third")


def test_a_condition_keeps_its_side_when_a_group_lacks_the_other(obj):
    """Known difference: in Seurat the halves after the gap change sides."""
    ax = tc.vln_plot(obj, "g20", split_by="half", split_plot=True, pt_size=0,
                     idents=["B cell", "2"], group_by="third").axes[0]
    o = obj.subset(cells=[c for c, h, g in zip(CELLS, R["half"], PLOTS["group"])
                          if g != "10" or h == "treated"])
    sides = {}
    for shapes in (_shapes(ax), _shapes(tc.vln_plot(o, "g20", split_by="half", split_plot=True,
                                                    pt_size=0).axes[0])):
        for (_, side), (*_, colour) in shapes.items():
            sides.setdefault(colour, set()).add(side)
    assert sorted(sides.values(), key=min) == [{-1}, {1}]
    row = _drawn_names(tc.vln_plot(o, "g20", pt_size=0).axes[0]).index("10")
    assert (row, 1) in shapes and (row, -1) not in shapes


def test_y_max_holds_on_a_log_axis_too(obj):
    """Known difference: Seurat does not use ``y.max`` there."""
    with pytest.warns(UserWarning, match="above y_max=8"):
        ax = tc.vln_plot(obj, "g20", log=True, y_max=8, pt_size=0).axes[0]
    assert max(y.max() for y, *_ in _shapes(ax).values()) <= 8 < ax.get_ylim()[1] < 8.2


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("fill_by", ["feature", "ident"])
def test_stacked_violins(obj, fill_by, flip):
    fig = tc.vln_plot(obj, G4, stack=True, fill_by=fill_by, flip=flip)
    colours = {"feature": {}, "ident": {}}
    for i, ax in enumerate(fig.axes[:4]):
        assert (ax.get_ylabel() if flip else ax.get_title()) == G4[i]
        ours = _shapes(ax, across=not flip)
        ticks = list(ax.get_xticks() if flip else ax.get_yticks())
        for r in (r for r in R["violins"]["stack"].values() if r["panel"] == i + 1):
            row = ticks[LEVELS.index(LEVELS[int(r["x"]) - 1])]
            colour = _same_violin(ours[row, 0], r)
            colours["feature"].setdefault(i, set()).add(colour)
            colours["ident"].setdefault(row, set()).add(colour)
    assert all(len(c) == 1 for c in colours[fill_by].values())
    assert len(set.union(*colours[fill_by].values())) == len(colours[fill_by])
    r = R["violins"]["stack" if fill_by == "feature" else "stack_ident"].values()
    if fill_by == "feature":
        assert [c for (c,) in colours["feature"].values()] == [
            _hex(next(v["fill"] for v in r if v["panel"] == i)) for i in (1, 2, 3, 4)]


@pytest.mark.parametrize("flip", [False, True])
def test_a_stack_sorted_by_similarity(obj, flip):
    r = R["violins"]["stack_sort_flip" if flip else "stack_sort"]
    fig = tc.vln_plot(obj, G4, stack=True, sort=True, flip=flip)
    assert [ax.get_ylabel() if flip else ax.get_title() for ax in fig.axes[:4]] == r["features"]
    ax = fig.axes[-1] if flip else fig.axes[0]
    ticks = sorted(zip(ax.get_xticks() if flip else ax.get_yticks(), _drawn_names(ax, "x" if flip else "y")))
    assert [name for _, name in ticks] == r["idents"]               # from the left or the bottom


def _ridge_shapes(ax):
    out = {}
    for c in ax.collections:
        if isinstance(c, PolyCollection):
            v = c.get_paths()[0].vertices
            row, half = round(v[:, 1].min()), len(v) // 2
            top = max((v[1:half], v[half + 1:-1]), key=lambda p: p[:, 1].max())
            top = top[np.argsort(top[:, 0], kind="stable")]
            out[row] = (*top.T, to_hex(c.get_facecolor()[0]))
    return out


def _same_ridges(ax, theirs, log=False):
    # Seurat's rows count from the bottom in the order of the levels; here they start at the top.
    rows = len(ax.get_yticks())
    ours = {rows - 1 - row: (x, y - row) for row, (x, y, _) in _ridge_shapes(ax).items()}
    assert set(ours) == {int(r["y"]) - 1 for r in theirs}
    tallest = max(max(r["height"]) for r in theirs)
    scale = max(y.max() for _, y in ours.values())
    for r in theirs:
        x, y = ours[int(r["y"]) - 1]
        x = np.log10(x) if log else x
        # Of 512 places Seurat's file has 32, so its highest point may not be the curve's.
        got = np.interp(r["x"], x, y)
        want = np.array(r["height"])
        np.testing.assert_allclose(got / scale, want / tallest * (got.max() / scale) / (want.max() / tallest), atol=1e-5)
        assert (x.min(), x.max()) == pytest.approx((min(r["x"]), max(r["x"])), abs=1e-7)


@pytest.mark.parametrize("case,options", [("log", dict(log=True)), ("idents", dict(idents=["2", "10"]))])
def test_ridges(obj, case, options):
    ax = tc.ridge_plot(obj, "g20", **options).axes[0]
    _same_ridges(ax, list(R["ridges"][case].values()), log=case == "log")


@pytest.mark.parametrize("case,log", [("stack", False), ("stack_log", True)])
def test_stacked_ridges(obj, case, log):
    features = G4 if case == "stack" else G4[:2]
    fig = tc.ridge_plot(obj, features, stack=True, log=log)
    for i, ax in enumerate(fig.axes, 1):
        theirs = [r for r in R["ridges"][case].values() if r["panel"] == i]
        # Seurat's rows count from the bottom in the order of the levels; here they start at the top.
        ours = {len(LEVELS) - 1 - row: v for row, v in _ridge_shapes(ax).items()}
        assert set(ours) == {int(r["y"]) - 1 for r in theirs}
        for r in theirs:
            x, y, colour = ours[int(r["y"]) - 1]
            x, height = np.log10(x) if log else x, y - np.floor(y.min() + 1e-9)
            want = np.array(r["height"])
            got = np.interp(r["x"], x, height)
            np.testing.assert_allclose(got / got.max(), want / want.max(), atol=1e-5)
            assert colour == _hex(r["fill"])


def test_what_a_stack_leaves_out_is_said(obj):
    with pytest.warns(UserWarning, match="'ncol' is ignored"):
        tc.vln_plot(obj, G4, stack=True, ncol=2)
    with pytest.warns(UserWarning, match="'y_max' is ignored"):
        tc.ridge_plot(obj, G4, stack=True, y_max=2)
    for call, match in ((dict(features="g20", stack=True), "two features"),
                        (dict(features=G4, flip=True), "stack=True"),
                        (dict(features=G4, stack=True, fill_by="group"), "fill_by")):
        with pytest.raises(ValueError, match=match):
            tc.vln_plot(obj, **call)
    with pytest.raises(ValueError, match="'increasing'"):
        tc.vln_plot(obj, "g20", sort="up")


# ---- dot_plot --------------------------------------------------------------------------------------

def _dots(ax):
    """``{(row, column): (radius, colour)}``"""
    out = {}
    for c in ax.collections:
        if isinstance(c, PathCollection):
            for (x, y), s, f in zip(c.get_offsets(), np.broadcast_to(c.get_sizes(), len(c.get_offsets())),
                                    c.get_facecolor()):
                out[round(x), round(y)] = (np.sqrt(s / np.pi), to_hex(f))
    return out


@pytest.mark.parametrize("case,options", [
    ("plain", dict(scale_min=None, scale_max=None)), ("range", dict(scale_min=20, scale_max=80)),
    ("idents", dict(scale_min=None, scale_max=None, idents=["2", "10", "B cell"])),
    ("split", dict(scale_min=None, scale_max=None, split_by="half", cols=["blue", "red"])),
])
def test_dot_plot(obj, case, options):
    """Known difference: ``cols`` go to the values of ``split_by`` in their order. In Seurat
    the first is for the first cell of the first identity, here a treated one."""
    r = R["dots"][case]
    fig = tc.dot_plot(obj, G4, dot_scale=6, **options)
    ax = fig.axes[0]
    across, up = _drawn_names(ax), _drawn_names(ax, "y")
    ours = {}
    for (x, y), dot in _dots(ax).items():
        if 0 <= x < len(across) and 0 <= y < len(up):
            ours[f"{up[y]} {across[x]}"] = dot
            ours[f"{across[x]} {up[y]}"] = dot
    assert len(r["of"]) == len(across) * len(up)
    for name, size, colour in zip(r["of"], r["size"], r["colour"]):
        assert ours[name][0] == pytest.approx(size, abs=1e-6), name
        if case != "split":
            continue
        gap = np.abs(np.subtract(*_colours_of_channels([ours[name][1], colour.lower()])))
        assert gap.max() <= 1, name
    assert len(fig.axes) == (1 if case == "split" else 2)             # no colour bar when split


def test_dot_plot_clusters_the_groups(obj):
    levels = _dot_plot_data(obj, G4, None, None, None, True, -2.5, 2.5, cluster_idents=True)[0]
    assert levels == R["dots"]["cluster"]["ids"] != LEVELS


def test_clustered_groups_of_a_column_keep_their_names(obj):
    """Known difference: Seurat puts the order found for ``group.by`` on the identities."""
    options = dict(group_by="third", assay=None, layer=None, scale=True, col_min=-2.5, col_max=2.5)
    plain, tree = (_dot_plot_data(obj, G4, cluster_idents=c, **options) for c in (False, True))
    assert sorted(tree[0]) == plain[0] == ["x", "y", "z"]
    for i, name in enumerate(tree[0]):
        np.testing.assert_allclose(tree[1][:, i], plain[1][:, plain[0].index(name)])


def test_dot_plot_colours_for_each_condition(obj):
    with pytest.raises(ValueError, match="cols needs a colour for each of the 3"):
        tc.dot_plot(obj, G4, split_by="third")
    with pytest.raises(ValueError, match="below scale_min"):
        tc.dot_plot(obj, G4, scale_min=50, scale_max=20)


def test_a_dot_s_size_means_the_same_in_every_plot(obj):
    """Known difference: Seurat's smallest and largest dot are the plot's own percentages."""
    def smallest(**options):
        return min(size for size, _ in _dots(tc.dot_plot(obj, G4[:2], **options).axes[0]).values())
    assert min(R["dots"]["plain"]["size"]) == 0
    assert smallest() > 5 and smallest(scale_min=None, scale_max=None) == 0


@pytest.mark.parametrize("n", range(3, 13))
def test_the_clustering_order_is_that_of_hclust(n):
    """On points rounded so that some distances tie."""
    merges, order = hclust_complete(np.array(R["tree"])[:n])
    assert order == R["trees"][n - 3]["order"] and len(merges) == n - 1
