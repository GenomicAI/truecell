"""Group order in the plots when some groups are numbered and others named.

Renaming some clusters and not others is ordinary: name the ones you recognise,
leave the rest as numbers. Every group-colouring plot sorted its groups with a key
that returned an ``int`` for a numbered group and a ``str`` for a named one, so a
mixed set could not be compared and all six plots raised ``TypeError``. Seurat's
``DimPlot`` and friends draw such identities without complaint.
"""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell._utils import ident_sort_key

# Twelve clusters so that string order ("10" before "2") differs from numeric order.
# Seurat's RenameIdents puts the new names first, in the order they were given (#364).
MIXED_ORDER = ["T cell", "B", "1", "2", "3", "4", "6", "7", "8", "9", "10", "11"]


@pytest.mark.parametrize("labels,expected", [
    (["10", "2", "0"], ["0", "2", "10"]),
    (["B", "2", "10", "CD4 T"], ["2", "10", "B", "CD4 T"]),
    # Noise labels from density clustering are negative numbers.
    (["3", "-1", "0"], ["-1", "0", "3"]),
    # Not numbers, although `lstrip("-").isdigit()` or `isdigit()` says they are:
    # int() raises on both.
    (["--1", "2"], ["2", "--1"]),
    (["²", "1"], ["1", "²"]),
    (["1.5", "1"], ["1", "1.5"]),
])
def test_ident_sort_key_puts_numbers_first_then_names(labels, expected):
    assert sorted(labels, key=ident_sort_key) == expected
    assert sorted(np.array(labels), key=ident_sort_key) == expected


@pytest.fixture(scope="module")
def mixed():
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(0)
    n_genes, n_cells = 20, 120
    counts = rng.poisson(2.0, size=(n_genes, n_cells)).astype(float)
    o = tc.create_truecell_object(
        counts=sp.csc_matrix(counts), feature_names=[f"G{i:02d}" for i in range(n_genes)],
        cell_names=[f"C{i:03d}" for i in range(n_cells)], project="mixed",
    )
    tc.normalize_data(o)
    tc.find_variable_features(o, nfeatures=15)
    tc.scale_data(o, features=o.assays["RNA"]._all_feature_names)
    tc.run_pca(o, n_pcs=6)
    tc.run_umap(o, dims=range(5), seed=42)
    o.meta_data["cl"] = [str(i % 12) for i in range(n_cells)]
    o.idents = o.meta_data["cl"]
    o.rename_idents({"0": "T cell", "5": "B"})
    o.meta_data["mixed_split"] = ["B" if i % 3 == 0 else str(i % 3 + 8) for i in range(n_cells)]
    assert list(o.idents.categories) == MIXED_ORDER
    return o


def _legend(ax):
    return [t.get_text() for t in ax.get_legend().get_texts()]


def _xticks(ax):
    return [t.get_text() for t in ax.get_xticklabels()]


def _yticks(ax):
    return [t.get_text() for t in ax.get_yticklabels()]


@pytest.mark.parametrize("name,call,read", [
    ("dim_plot", lambda o: tc.dim_plot(o, label=False), lambda f: _legend(f.axes[0])),
    ("vln_plot", lambda o: tc.vln_plot(o, features=["G00"]), lambda f: _xticks(f.axes[0])),
    ("feature_scatter", lambda o: tc.feature_scatter(o, "G00", "G01"),
     lambda f: _legend(f.axes[0])),
    ("do_heatmap", lambda o: tc.do_heatmap(o, features=["G00", "G01"]),
     lambda f: [t.get_text() for t in f.axes[0].texts]),
    ("ridge_plot", lambda o: tc.ridge_plot(o, features=["G00"]),
     lambda f: _yticks(f.axes[0])[::-1]),
    ("dot_plot", lambda o: tc.dot_plot(o, features=["G00", "G01"]),
     lambda f: _yticks(f.axes[0])),
])
def test_partly_renamed_identities_plot_the_new_names_first(mixed, name, call, read):
    plt = pytest.importorskip("matplotlib.pyplot")
    fig = call(mixed)
    try:
        assert read(fig) == MIXED_ORDER, name
    finally:
        plt.close(fig)


def test_split_by_a_column_of_numbers_and_names(mixed):
    plt = pytest.importorskip("matplotlib.pyplot")
    fig = tc.dim_plot(mixed, group_by="cl", split_by="mixed_split", label=False)
    try:
        titles = [a.get_title() for a in fig.axes if a.get_visible() and a.get_title()]
        assert titles == ["9", "10", "B"]
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# A categorical's own order
# ---------------------------------------------------------------------------
# R draws a factor's levels in the order they are declared, so a lineage-ordered
# DotPlot is a matter of setting the levels, and ReorderIdent changes the plots by
# changing them. dot_plot and vln_plot sorted the groups instead, whatever the
# categories said, and so did the four other plots that colour or lay out by group.

DECLARED = ["Zeta", "Mu", "Alpha"]               # deliberately not alphabetical


@pytest.fixture(scope="module")
def declared():
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(1)
    n_genes, n_cells = 20, 90
    o = tc.create_truecell_object(
        counts=sp.csc_matrix(rng.poisson(2.0, size=(n_genes, n_cells)).astype(float)),
        feature_names=[f"G{i:02d}" for i in range(n_genes)],
        cell_names=[f"C{i:03d}" for i in range(n_cells)], project="declared",
    )
    tc.normalize_data(o)
    tc.find_variable_features(o, nfeatures=15)
    tc.scale_data(o, features=o.assays["RNA"]._all_feature_names)
    tc.run_pca(o, n_pcs=6)
    tc.run_umap(o, dims=range(5), seed=42)
    labels = rng.choice(DECLARED, n_cells)
    # An unordered categorical with its categories set, which is how Scanpy users do it.
    o.meta_data["ct"] = pd.Categorical(labels, categories=DECLARED)
    o.idents = pd.Categorical(labels, categories=DECLARED)
    return o


PLOTS = [
    ("dim_plot", lambda o, g: tc.dim_plot(o, group_by=g, label=False), lambda f: _legend(f.axes[0])),
    ("vln_plot", lambda o, g: tc.vln_plot(o, features=["G00"], group_by=g), lambda f: _xticks(f.axes[0])),
    ("feature_scatter", lambda o, g: tc.feature_scatter(o, "G00", "G01", group_by=g),
     lambda f: _legend(f.axes[0])),
    ("do_heatmap", lambda o, g: tc.do_heatmap(o, features=["G00", "G01"], group_by=g),
     lambda f: [t.get_text() for t in f.axes[0].texts]),
    ("ridge_plot", lambda o, g: tc.ridge_plot(o, features=["G00"], group_by=g),
     lambda f: _yticks(f.axes[0])[::-1]),
    ("dot_plot", lambda o, g: tc.dot_plot(o, features=["G00", "G01"], group_by=g),
     lambda f: _yticks(f.axes[0])),
]


@pytest.mark.parametrize("group_by", [None, "ct"], ids=["active identity", "metadata column"])
@pytest.mark.parametrize("name,call,read", PLOTS, ids=[p[0] for p in PLOTS])
def test_groups_are_drawn_in_their_categories_order(declared, name, call, read, group_by):
    plt = pytest.importorskip("matplotlib.pyplot")
    fig = call(declared, group_by)
    try:
        assert read(fig) == DECLARED, name
    finally:
        plt.close(fig)


@pytest.mark.parametrize("name,call,read", [PLOTS[1], PLOTS[5]], ids=["vln_plot", "dot_plot"])
def test_reorder_ident_changes_the_plots(name, call, read):
    """ReorderIdent sorts the levels by a per-identity summary, so the plots move with it."""
    plt = pytest.importorskip("matplotlib.pyplot")
    rng = np.random.default_rng(2)
    o = tc.create_truecell_object(
        counts=sp.csc_matrix(rng.poisson(2.0, size=(20, 60)).astype(float)),
        feature_names=[f"G{i:02d}" for i in range(20)], cell_names=[f"C{i:03d}" for i in range(60)])
    tc.normalize_data(o)
    labels = np.array(["Alpha", "Mu", "Zeta"] * 20)
    o.idents = pd.Categorical(labels)
    o.meta_data["score"] = pd.Series(labels).map({"Zeta": 0.0, "Mu": 1.0, "Alpha": 2.0}).to_numpy() \
        + rng.normal(scale=0.1, size=60)
    fig = call(o, None)
    try:
        assert read(fig) == ["Alpha", "Mu", "Zeta"]                   # before: the sorted default
    finally:
        plt.close(fig)
    o.reorder_ident("score")
    assert list(o.idents.categories) == DECLARED
    fig = call(o, None)
    try:
        assert read(fig) == DECLARED
    finally:
        plt.close(fig)


def _levels(values, categories=None, ordered=False, column=True):
    """`_group_levels` on a one-column object, with a categorical meta_data column or idents."""
    from truecell.plotting import _group_levels

    class Obj:
        pass

    obj = Obj()
    col = pd.Categorical(values, categories=categories, ordered=ordered)
    obj.meta_data = pd.DataFrame({"g": col})
    obj.idents = col
    groups = np.array([str(v) for v in values])
    return (_group_levels(obj, "g", groups), _group_levels(obj, None, groups))


@pytest.mark.parametrize("categories,expected", [
    (["B", "A", "C"], ["B", "A", "C"]),
    # numeric-looking labels in a deliberate numeric order, as find_clusters leaves them
    (["0", "1", "2", "10", "11"], ["0", "1", "2", "10", "11"]),
    (["10", "2", "1"], ["10", "2", "1"]),                  # a deliberate reverse, not the default
])
def test_a_declared_order_is_followed(categories, expected):
    values = list(categories) * 2
    assert _levels(values, categories) == (expected, expected)


def test_the_default_sorted_categories_say_nothing_about_the_order_wanted():
    """`pd.Categorical(["10", "2", "1"])` leaves string-sorted categories:
    "1", "10", "2". Those are not an order anyone chose, so numbers sort as numbers."""
    for values in (["10", "2", "1", "B", "T cell"], ["2", "10", "1"]):
        cat = pd.Categorical(values)
        assert list(cat.categories) == sorted(cat.categories)           # the premise
        by_column, by_ident = _levels(values)
        assert by_column == by_ident == sorted(values, key=ident_sort_key)
    assert _levels(["10", "2", "1"])[0] == ["1", "2", "10"]


def test_a_category_no_cell_has_is_not_drawn():
    assert _levels(["B", "B", "A"], categories=["C", "B", "A"]) == (["B", "A"], ["B", "A"])


def test_a_missing_value_is_still_a_group_and_comes_last():
    from truecell.plotting import _group_levels

    class Obj:
        pass

    obj = Obj()
    obj.meta_data = pd.DataFrame({"g": pd.Categorical(["B", None, "A"], categories=["B", "A"])})
    groups = obj.meta_data["g"].astype(str).to_numpy()
    levels = _group_levels(obj, "g", groups)
    # `astype(str)` leaves the missing value "nan" on pandas 2 and NaN on pandas 3.
    assert levels[:2] == ["B", "A"] and len(levels) == 3 and str(levels[2]) == "nan"


def test_a_plain_column_is_still_sorted_numbers_first():
    from truecell.plotting import _group_levels

    class Obj:
        pass

    obj = Obj()
    obj.meta_data = pd.DataFrame({"g": ["10", "B", "2", "1"]})
    assert _group_levels(obj, "g", obj.meta_data["g"].to_numpy()) == ["1", "2", "10", "B"]


# ---------------------------------------------------------------------------
# Cells with no label
# ---------------------------------------------------------------------------
# On pandas 3 a missing label stays NaN as text, and NaN equals nothing, so those
# cells were not drawn at all, though the legend or the axis still had a "nan".
# Seurat's plots draw them grey50, last, and give the other groups hue_pal's colours.

GREY50 = "#7f7f7f"
PALETTE_PLOTS = {
    "dim_plot": lambda o, **kw: tc.dim_plot(o, reduction="umap", **kw),
    "vln_plot": lambda o, **kw: tc.vln_plot(o, "A", **kw),
    "ridge_plot": lambda o, **kw: tc.ridge_plot(o, "A", **kw),
    "feature_scatter": lambda o, **kw: tc.feature_scatter(o, "A", "B", **kw),
}


@pytest.fixture
def unlabelled():
    """60 cells, the first 15 with no label, then T, B and NK in turn."""
    pytest.importorskip("matplotlib")
    from truecell.spatial import create_fov

    rng = np.random.default_rng(0)
    cells = [f"c{i}" for i in range(60)]
    o = tc.create_truecell_object(sp.csc_matrix(rng.poisson(3, (4, 60)).astype(float)),
                                  feature_names=list("ABCD"), cell_names=cells)
    tc.normalize_data(o)
    tc.scale_data(o, features=list("ABCD"))
    xy = rng.normal(size=(60, 2))
    o.reductions["umap"] = tc.DimReduc(cell_embeddings=xy, cell_names=cells, key="umap_")
    o.images["fov"] = create_fov(pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "cell": cells}))
    o.meta_data["ct"] = [None] * 15 + ["T", "B", "NK"] * 15
    o.meta_data["z"] = ["a", "b", "c"] * 20
    yield o
    import matplotlib.pyplot as plt
    plt.close("all")


def _hex(colour):
    import matplotlib.colors as mc
    return mc.to_hex(colour)


def _points(ax):
    """``{colour: number of points}`` of the scatters of a panel."""
    from matplotlib.collections import PathCollection

    found: dict = {}
    for c in ax.collections:
        if isinstance(c, PathCollection) and len(c.get_offsets()):
            colour = _hex(c.get_facecolor()[0])
            found[colour] = found.get(colour, 0) + len(c.get_offsets())
    return found


def _fills(ax):
    from matplotlib.collections import PolyCollection
    return [_hex(c.get_facecolor()[0]) for c in ax.collections if isinstance(c, PolyCollection)]


@pytest.mark.parametrize("categorical", [False, True])
def test_cells_with_no_label_are_drawn_grey_and_listed_last(unlabelled, categorical):
    o = unlabelled
    order = ["B", "NK", "T"]
    if categorical:
        order = ["T", "NK", "B"]
        o.meta_data["ct"] = pd.Categorical(o.meta_data["ct"], categories=order)
    hue = [c.lower() for c in tc.hue_pal(3)]
    want = dict(zip([*hue, GREY50], [15] * 4))

    for ax in (tc.dim_plot(o, group_by="ct").axes[0], tc.feature_scatter(o, "A", "B", "ct").axes[0]):
        assert _points(ax) == want and _legend(ax) == [*order, "nan"]
    # LabelClusters names only the labelled groups.
    assert [t.get_text() for t in tc.dim_plot(o, group_by="ct").axes[0].texts] == order
    fig = tc.image_dim_plot(o, group_by="ct")
    assert _points(fig.axes[0]) == want
    assert [t.get_text() for t in fig.legends[0].get_texts()] == [*order, "nan"]
    fig = tc.spatial_dim_plot(o, group_by="ct")
    faces = [_hex(c) for c in fig.axes[0].collections[0].get_facecolor()]
    assert {c: faces.count(c) for c in set(faces)} == want
    assert [t.get_text() for t in fig.legends[0].get_texts()] == [*order, "nan"]

    ax = tc.vln_plot(o, "A", group_by="ct").axes[0]
    assert _points(ax) == want
    assert _fills(ax) == [*hue, GREY50] and _xticks(ax) == [*order, "nan"]
    ax = tc.ridge_plot(o, "A", group_by="ct").axes[0]
    assert _fills(ax)[::-1] == [*hue, GREY50] and _yticks(ax)[::-1] == [*order, "nan"]
    ax = tc.dot_plot(o, ["A", "B"], group_by="ct").axes[0]
    assert _yticks(ax) == [*order, "nan"]
    assert sum(len(c.get_offsets()) for c in ax.collections if len(c.get_offsets())) == 8
    ax = tc.do_heatmap(o, ["A", "B"], group_by="ct").axes[0]
    bar = ax.images[0]
    assert [_hex(bar.cmap(bar.norm(v))) for v in range(4)] == [*hue, GREY50]
    assert [t.get_text() for t in ax.texts] == [*order, "nan"]


def test_a_missing_label_sorts_after_every_name(unlabelled):
    """It was the group "nan" on pandas 2, and in the heatmap, among the names."""
    o = unlabelled
    o.meta_data["ct"] = [None] * 15 + ["pDC", "aDC", "T"] * 15
    assert _legend(tc.dim_plot(o, group_by="ct").axes[0]) == ["T", "aDC", "pDC", "nan"]
    texts = tc.do_heatmap(o, ["A"], group_by="ct").axes[0].texts
    assert [t.get_text() for t in texts] == ["T", "aDC", "pDC", "nan"]


def test_cells_with_no_identity_are_drawn(unlabelled):
    o = unlabelled
    o.idents = pd.Categorical(o.meta_data["ct"])
    ax = tc.dim_plot(o).axes[0]
    assert _points(ax)[GREY50] == 15 and _legend(ax)[-1] == "nan"


# ---------------------------------------------------------------------------
# A palette of another length than the groups
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("plot", list(PALETTE_PLOTS))
def test_a_palette_that_is_too_short_is_refused(unlabelled, plot):
    """Seurat stops: "Insufficient values in manual scale. 3 needed but only 2 provided."
    dim_plot raised a KeyError, and ridge_plot and feature_scatter left the last groups
    out without a word."""
    import matplotlib.pyplot as plt

    with pytest.raises(ValueError, match="palette has 2 colours and 3 are needed"):
        PALETTE_PLOTS[plot](unlabelled, group_by="z", palette=["red", "blue"])
    assert plt.get_fignums() == []


@pytest.mark.parametrize("group_by", ["z", "ct"])
@pytest.mark.parametrize("plot", list(PALETTE_PLOTS))
def test_the_first_colours_go_to_the_groups_in_order(unlabelled, plot, group_by):
    """A longer palette gave ridge_plot's groups the colours at its end."""
    import matplotlib.colors as mc

    given = ["#ff0000", "#00ff00", "#0000ff", "#ffff00", "#00ffff"]
    ax = PALETTE_PLOTS[plot](unlabelled, group_by=group_by, palette=given).axes[0]
    if plot == "vln_plot":
        got = _fills(ax)
    elif plot == "ridge_plot":
        got = _fills(ax)[::-1]
    else:
        got = [mc.to_hex(h.get_facecolor()[0]) for h in ax.get_legend().legend_handles]
    assert got == given[:3] + ([GREY50] if group_by == "ct" else [])


# ---------------------------------------------------------------------------
# Names matplotlib treats specially, and figures left open
# ---------------------------------------------------------------------------

def test_a_group_whose_name_starts_with_an_underscore_is_in_the_legend(unlabelled):
    o = unlabelled
    o.meta_data["z"] = ["_a", "b", "_"] * 20
    o.meta_data["all"] = "x"
    for fig in (tc.dim_plot(o, group_by="z"), tc.feature_scatter(o, "A", "B", group_by="z"),
                tc.dim_plot(o, group_by="z", split_by="all"),
                tc.vln_plot(o, "A", group_by="all", split_by="z")):
        legend = fig.axes[0].get_legend() or fig.legends[0]
        assert {t.get_text() for t in legend.get_texts()} == {"_a", "b", "_"}
        assert len(legend.legend_handles) == 3


@pytest.mark.parametrize("call", [
    lambda o: tc.vln_plot(o, ["A", "nope"], group_by="z"),
    lambda o: tc.ridge_plot(o, ["A", "nope"], group_by="z"),
    lambda o: tc.feature_plot(o, ["A", "nope"]),
    lambda o: tc.dim_plot(o, group_by="z", palette=["red"]),
    lambda o: tc.vln_plot(o, "none", group_by="z"),
    lambda o: tc.ridge_plot(o, "none", group_by="z"),
    lambda o: tc.vln_plot(o, "A", group_by="z", palette=["red", "blue", "no such colour"]),
    lambda o: tc.ridge_plot(o, "A", group_by="z", palette=["red", "blue", "no such colour"]),
    lambda o: tc.dim_plot(o, group_by="z", palette=["red", "blue", "no such colour"]),
    lambda o: tc.feature_plot(o, "A", min_cutoff="q5000"),
    lambda o: tc.feature_plot(o, "A", colormap="no such map"),
])
def test_a_plot_that_stops_leaves_no_figure_open(unlabelled, call):
    """The figure was made before the data and the colours were read."""
    import matplotlib.pyplot as plt

    unlabelled.meta_data["none"] = np.nan
    yours = plt.figure()
    with pytest.raises((KeyError, ValueError)):
        call(unlabelled)
    assert plt.get_fignums() == [yours.number]


def test_a_plots_warning_points_at_the_call(unlabelled):
    """It pointed at the wrapper that closes the figures."""
    unlabelled.meta_data["same"] = 1.0
    unlabelled.meta_data["one"] = "x"
    for call in (lambda: tc.feature_plot(unlabelled, "same"),
                 lambda: tc.feature_plot(unlabelled, "A", min_cutoff=50, max_cutoff=50),
                 lambda: tc.dot_plot(unlabelled, ["A"], group_by="one")):
        with pytest.warns(UserWarning) as caught:
            call()
        assert {w.filename for w in caught} == {__file__}


@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("plot", [tc.vln_plot, tc.ridge_plot])
def test_a_cell_with_no_value_is_left_out_of_a_violin(unlabelled, plot, value):
    """Such as `percent.mt` of a cell without counts. Seurat's VlnPlot and RidgePlot
    draw the others and warn that a row was removed."""
    o = unlabelled
    o.meta_data["score"] = np.arange(60.0)
    without = plot(o.subset(cells=o.cell_names()[1:]), "score", group_by="z").axes[0]
    o.meta_data.loc["c0", "score"] = value
    with pytest.warns(UserWarning, match="'score' is missing or infinite in 1 of the cells"):
        ax = plot(o, "score", group_by="z").axes[0]
    for drawn, expected in zip(ax.collections, without.collections, strict=True):
        for a, b in zip(drawn.get_paths(), expected.get_paths(), strict=True):
            # A ridge moves by the 1e-5 of Seurat's noise, drawn anew for 59 cells.
            np.testing.assert_allclose(a.vertices, b.vertices, rtol=0,
                                       atol=2e-4 if plot is tc.ridge_plot else 1e-7)


# ---------------------------------------------------------------------------
# ridge_plot: groups with one value
# ---------------------------------------------------------------------------

def test_a_group_with_one_value_is_the_tallest_ridge(unlabelled):
    """A group that does not express the gene was left blank. In Seurat 6.0.1's RidgePlot
    it is the tallest and narrowest curve; a group of one or two cells has no curve there."""
    o = unlabelled
    o.meta_data["v"] = [0.0] * 20 + list(np.linspace(0, 3, 38)) + [1.0, 2.0]
    o.meta_data["z"] = ["zero"] * 20 + ["some"] * 38 + ["two"] * 2
    from matplotlib.collections import PolyCollection

    ax = tc.ridge_plot(o, "v", group_by="z").axes[0]
    assert _yticks(ax) == ["zero", "two", "some"]
    ridges = [c.get_paths()[0].vertices for c in ax.collections if isinstance(c, PolyCollection)]
    assert len(ridges) == 2
    (x, y), (_, other) = ridges[0].T, ridges[1].T               # rows 0 and 2
    assert y.max() == pytest.approx(4 * 2)                      # 4 rows, 2 apart
    assert other.max() - 2 < y.max() / 2
    assert abs(x[y.argmax()]) < 0.02                            # the peak sits at 0
    sd = np.ptp(x[y > 4]) / 2.355                               # half its height
    assert (x.min(), x.max()) == pytest.approx((-3 * sd, 3 + 3 * sd), rel=0.02)
