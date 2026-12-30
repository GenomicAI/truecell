"""What each plot draws, against Seurat 6.0.1: places, groups, colours and values.

The numbers come from tests/data/make_plots_r_reference.R, read out of Seurat's own plots.
Pictures are not compared. The object has a group of one cell, cells without a label and a
gene without counts. ``do_heatmap`` and ``dot_plot`` have tests of their own.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.dimreduc import DimReduc

pytest.importorskip("matplotlib").use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.colors import to_hex

DATA = Path(__file__).parent / "data"
R = json.loads((DATA / "plots_r_reference.json").read_text())
N, G = len(R["group"]), len(R["counts"])
CELLS = [f"c{i:02d}" for i in range(1, N + 1)]
GENES = [f"g{i:02d}" for i in range(1, G + 1)]
LEVELS = ["B cell", "10", "rare", "2"]          # the factor's, in R and here
GROUPINGS = ["group", "labelled"]
HUES = {**dict(zip(LEVELS, ["#f8766d", "#7cae00", "#00bfc4", "#c77cff"])), "nan": "#7f7f7f"}
R_COLOURS = {"grey49": "#7d7d7d", "grey79": "#c9c9c9", "orange2": "#ee9a00"}
SHIFTED = ["#f8766d", "#00ba38", "#619cff"]      # Seurat's, of three groups


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def obj():
    o = tc.create_truecell_object(sp.csc_matrix(np.array(R["counts"], float)),
                                  feature_names=GENES, cell_names=CELLS)
    for name in GROUPINGS:
        o.meta_data[name] = pd.Categorical(R[name], categories=LEVELS)
    for name in ("score", "peak"):
        o.meta_data[name] = R[name]
    tc.normalize_data(o)
    tc.find_variable_features(o, nfeatures=8)
    tc.scale_data(o, features=GENES)
    o.reductions["pca"] = DimReduc(
        cell_embeddings=np.array(R["pca"]), feature_loadings=np.array(R["load"]),
        cell_names=CELLS, feature_names=GENES[1:], stdev=np.array([3.0, 2, 1]), key="PC_",
        assay_used="RNA")
    o.images["im"] = tc.create_fov(pd.DataFrame(R["xy"]), type_="centroids", assay="RNA")
    o.idents = o.meta_data["group"]
    return o


def _hex(colour):
    """R's "grey50" is not a name matplotlib has."""
    if colour.startswith("grey"):
        level = int(int(colour[4:]) * 2.55 + 0.5)
        return "#" + f"{level:02x}" * 3
    return to_hex(colour)


def _points(ax):
    """``(places, colours)`` of every point drawn, in drawing order."""
    places, colours = [], []
    for c in ax.collections:
        if isinstance(c, PathCollection) and len(c.get_offsets()):
            c.update_scalarmappable()
            xy, face = np.asarray(c.get_offsets()), c.get_facecolor()
            places.append(xy)
            colours += [to_hex(f) for f in np.broadcast_to(face, (len(xy), 4))]
    return np.vstack(places), colours


def _same_points(ax, r):
    """The same points in the same colours, whatever the order."""
    def rows(xy, colours):
        table = np.c_[xy, [[int(c[k:k + 2], 16) for k in (1, 3, 5)] for c in colours]]
        return table[np.lexsort(np.round(table, 6).T)]
    np.testing.assert_allclose(rows(*_points(ax)),
                               rows(np.c_[r["x"], r["y"]], [_hex(c) for c in r["colour"]]),
                               atol=1e-9)


def _same_values(ax, r):
    """The same values at the same points. The default palettes are not the same."""
    drawn = [c for c in ax.collections if isinstance(c, PathCollection) and len(c.get_offsets())]
    scale = next(c.norm for c in drawn if c.get_array() is not None)
    # The colour scale does the clipping, and feature_plot draws the cells at its lower
    # end first, in one plain colour.
    ours = np.vstack([np.c_[c.get_offsets(), np.full(len(c.get_offsets()), scale.vmin)
                            if c.get_array() is None
                            else np.clip(c.get_array(), scale.vmin, scale.vmax)] for c in drawn])
    want = np.c_[r["x"], r["y"], r["value"]]
    np.testing.assert_allclose(ours[np.lexsort(np.round(ours[:, :2], 6).T)],
                               want[np.lexsort(np.round(want[:, :2], 6).T)], atol=1e-9)


# ---- reductions --------------------------------------------------------------------------

@pytest.mark.parametrize("by", GROUPINGS)
def test_dim_plot(obj, by):
    ax = tc.dim_plot(obj, reduction="pca", group_by=by, label=True).axes[0]
    r = R["dims"][by]
    _same_points(ax, r)
    ours = {t.get_text(): t.get_position() for t in ax.texts}
    theirs = {str(k): (x, y) for k, x, y in zip(r["labels"], r["label_x"], r["label_y"])
              if k is not None}
    assert set(theirs) <= set(ours)
    for name, place in theirs.items():
        np.testing.assert_allclose(ours[name], place, atol=1e-9, err_msg=name)


@pytest.mark.parametrize("case,gene,cut", [("plain", "g20", {}), ("none", "g01", {}),
                                           ("cut", "g20", dict(min_cutoff="q10", max_cutoff="q90"))])
def test_feature_plot(obj, case, gene, cut):
    fig = tc.feature_plot(obj, gene, reduction="pca", **cut)
    _same_values(fig.axes[0], R["feature"][case])


def test_elbow_plot(obj):
    ax = tc.elbow_plot(obj, reduction="pca", ndims=3).axes[0]
    drawn = [np.asarray(line.get_xydata()) for line in ax.lines if len(line.get_xydata()) == 3]
    drawn += [np.asarray(c.get_offsets()) for c in ax.collections]
    np.testing.assert_allclose(drawn[0], np.c_[R["elbow"]["x"], R["elbow"]["y"]])


@pytest.mark.parametrize("balanced", [False, True])
def test_viz_dim_loadings(obj, balanced):
    ax = tc.viz_dim_loadings(obj, dims=[2], n_features=10, balanced=balanced).axes[0]
    r = R["loadings"]["balanced" if balanced else "plain"]
    names = {t: label.get_text() for t, label in zip(ax.get_yticks(), ax.get_yticklabels())}
    bars = [(names[round(b.get_y() + b.get_height() / 2)], b.get_x() + b.get_width() or b.get_x())
            for b in ax.patches]
    assert [g for g, _ in bars] == r["order"]               # from the bottom up
    value = {names[round(b.get_y() + b.get_height() / 2)]:
             b.get_width() if b.get_width() else 0 for b in ax.patches}
    assert value == pytest.approx(dict(zip(r["gene"], r["x"])))


@pytest.mark.parametrize("case,options", [("some", dict(dims=2, nfeatures=10, cells=20)),
                                          ("all", dict(dims=1, nfeatures=6))])
def test_dim_heatmap(obj, case, options):
    ax = tc.dim_heatmap(obj, **options).axes[0]
    r = R["heat"][case]
    drawn = np.asarray(ax.images[0].get_array())
    genes = [t.get_text() for t in ax.get_yticklabels()]
    want = np.array(r["values"], float)
    assert genes == r["genes"][::-1]                    # ggplot counts rows from the bottom
    np.testing.assert_allclose(drawn, want[::-1], atol=1e-9)


# ---- values by group ---------------------------------------------------------------------

def _violins(ax):
    """``{tick position: (y, half width / the widest half width, colour)}``"""
    out = {}
    for c in ax.collections:
        if isinstance(c, PolyCollection):
            x, y = c.get_paths()[0].vertices.T
            centre = round((x.min() + x.max()) / 2)
            right = x >= centre
            order = np.argsort(y[right], kind="stable")
            width = x[right][order] - centre
            out[centre] = (y[right][order], width / width.max(), to_hex(c.get_facecolor()[0]))
    return out


@pytest.mark.parametrize("by", GROUPINGS)
@pytest.mark.parametrize("value", ["g20", "score"])
def test_vln_plot(obj, value, by):
    ax = tc.vln_plot(obj, value, group_by=by, pt_size=0).axes[0]
    names = [t.get_text() for t in ax.get_xticklabels()]
    ours = {names[k]: v for k, v in _violins(ax).items()}
    theirs = {str(v.get("group") or "NA"): v for v in R["violins"][value][by].values()}
    assert {k if k in LEVELS else "NA" for k in ours} == set(theirs)
    for name, (y, width, colour) in ours.items():
        r = theirs[name if name in LEVELS else "NA"]
        # Seurat adds noise of 1e-5 to the values, so its ends and its shape move that much.
        assert (y.min(), y.max()) == pytest.approx((r["from"], r["to"]), abs=5e-5)
        at = np.linspace(r["from"], r["to"], 40)
        np.testing.assert_allclose(np.interp(at, y, width), r["width"], atol=2e-3)
        assert colour == HUES[name]
        with_all = {k: _hex(v["fill"]) for k, v in theirs.items() if k != "NA"}
    # Seurat spreads its colours over the groups with a violin, so one that has none (a
    # single cell) shifts the others. truecell's stay those of the other plots.
    assert list(with_all.values()) == SHIFTED


def test_vln_plot_of_a_sparse_gene_keeps_its_body(obj):
    """Known difference. In group "10" nine tenths of the cells are 0, so the quartiles
    are 0 and Seurat's smoothing width is that of its 1e-5 noise: a line. truecell takes
    R's own fallback, the standard deviation, and draws a shape."""
    ax = tc.vln_plot(obj, "peak", group_by="group", pt_size=0).axes[0]
    names = [t.get_text() for t in ax.get_xticklabels()]
    y, width, _ = {names[k]: v for k, v in _violins(ax).items()}["10"]
    r = next(v for v in R["violins"]["peak"]["group"].values() if v["group"] == "10")
    assert max(r["width"][1:4]) < 1e-6
    assert np.interp(0.05 * r["to"], y, width) > 0.5


def _ridges(ax):
    """``{row: (x, height above the row, colour)}``"""
    out = {}
    for c in ax.collections:
        if isinstance(c, PolyCollection):
            v = c.get_paths()[0].vertices
            row = round(v[:, 1].min())
            top = v[1:len(v) // 2]                      # the curve, then the base line back
            top = max((top, v[len(v) // 2 + 1:-1]), key=lambda p: p[:, 1].max())
            order = np.argsort(top[:, 0], kind="stable")
            out[row] = (top[order, 0], top[order, 1] - row, to_hex(c.get_facecolor()[0]))
    return out


@pytest.mark.parametrize("by", GROUPINGS)
@pytest.mark.parametrize("value", ["g20", "g01", "score", "peak"])
def test_ridge_plot(obj, value, by):
    ax = tc.ridge_plot(obj, value, group_by=by).axes[0]
    names = [t.get_text() for t in ax.get_yticklabels()]
    ours = {names[k]: v for k, v in _ridges(ax).items()}
    theirs = {str(v.get("group") or "NA"): v for v in R["ridges"][value][by].values()}
    assert "rare" not in ours and "rare" in names           # one cell: a row and no curve
    assert {k if k in LEVELS else "NA" for k in ours} == set(theirs)
    pick = np.round(np.linspace(1, 512, 64)).astype(int) - 1
    for name, (x, height, colour) in ours.items():
        r = theirs[name if name in LEVELS else "NA"]
        assert (x.min(), x.max()) == pytest.approx((r["from"], r["to"]), abs=1e-9)
        # Rows up at the top: the tallest group's is 4, and one scale serves all groups.
        assert height.max() == pytest.approx(r["top"], rel=1e-6)
        full = np.interp(np.linspace(r["from"], r["to"], 512), x, height)[pick]
        np.testing.assert_allclose(full / height.max(), np.array(r["density"]) / r["most"], atol=1e-6)
        assert colour == HUES[name]


# ---- genes and cells -----------------------------------------------------------------------

@pytest.mark.parametrize("case,x,y,by", [("group", "g20", "score", "group"),
                                         ("labelled", "g20", "score", "labelled"),
                                         ("none", "g01", "g20", "group")])
def test_feature_scatter(obj, case, x, y, by):
    _same_points(tc.feature_scatter(obj, x, y, group_by=by).axes[0], R["scatter"][case])


def test_variable_feature_plot(obj):
    ax = tc.variable_feature_plot(obj, label=False).axes[0]
    r = R["variable"]
    assert (ax.get_xlabel(), ax.get_ylabel()) == (r["x"], r["y"])
    order, others = [np.asarray(c.get_offsets()) for c in ax.collections], []
    red = np.array(r["variable"])
    want = np.c_[r["mean"], r["value"]]
    for drawn, own in zip(order, (~red, red)):
        others.append(len(drawn))
        np.testing.assert_allclose(np.sort(drawn, axis=0), np.sort(want[own], axis=0), rtol=1e-9)
    assert others == [G - 8, 8]


# ---- images ------------------------------------------------------------------------------

@pytest.mark.parametrize("by", GROUPINGS)
def test_image_dim_plot(obj, by):
    ax = tc.image_dim_plot(obj, group_by=by).axes[0]
    r = R["image"][by]
    _same_points(ax, {**r, "y": np.negative(r["y"])})          # Seurat draws -y upwards,
    assert ax.yaxis_inverted()                                 # truecell y downwards


def test_image_feature_plot(obj):
    value = dict(zip(R["image_feature"]["cell"], R["image_feature"]["value"]))
    xy = pd.DataFrame(R["xy"])
    _same_values(tc.image_feature_plot(obj, "g20").axes[0],
                 {"x": xy["x"], "y": xy["y"], "value": [value[c] for c in CELLS]})


@pytest.fixture(scope="module")
def slide():
    v = tc.load_visium(DATA / "visium_h5")
    r = R["spatial"]
    assert v.cell_names() == r["cells"]
    v.meta_data["kind"] = pd.Categorical(r["kind"], categories=["10", "2", "rare"][::-1])
    v.meta_data["amount"] = r["amount"]
    return v


def _spots(ax):
    """``(places, colours)`` of the spots, drawn as circles of their true size."""
    c = next(c for c in ax.collections if len(c.get_offsets()) > 1)
    c.update_scalarmappable()
    return np.asarray(c.get_offsets()), [to_hex(f) for f in c.get_facecolor()], c


def test_spatial_dim_plot(slide):
    ax = tc.spatial_dim_plot(slide, group_by="kind").axes[0]
    xy, colours, _ = _spots(ax)
    r = R["spatial"]
    np.testing.assert_allclose(xy, np.c_[r["dim"]["x"], np.negative(r["dim"]["y"])], atol=1e-9)
    assert colours == [_hex(c) for c in r["dim"]["fill"]]
    assert ax.images[0].get_array().shape == (60, 60, 3)


def test_spatial_feature_plot(slide):
    xy, _, drawn = _spots(tc.spatial_feature_plot(slide, "amount").axes[0])
    r = R["spatial"]
    np.testing.assert_allclose(xy, np.c_[r["feature"]["x"], np.negative(r["feature"]["y"])],
                               atol=1e-9)
    np.testing.assert_allclose(drawn.get_array(), r["amount"])


# ---- Mixscape ------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def screen():
    """Seurat's own Mixscape calls and scores: tests of run_mixscape are elsewhere."""
    r = R["mixscape"]
    counts = np.array(r["counts"], float)
    cells = [f"p{i:03d}" for i in range(1, counts.shape[1] + 1)]
    o = tc.create_truecell_object(sp.csc_matrix(counts), cell_names=cells,
                                  feature_names=[f"m{i:02d}" for i in range(1, len(counts) + 1)])
    for name, values in (("gene", "target"), ("half", "half"), ("mixscape_class", "class"),
                         ("mixscape_class_p_ko", "p_ko")):
        o.meta_data[name] = r[values]
    # Many are within 1e-12 of 1, and the heatmap sorts by them: written with 17 digits.
    o.meta_data["mixscape_class_p_ko"] = o.meta_data["mixscape_class_p_ko"].astype(float)
    tc.normalize_data(o)
    scores = pd.DataFrame({"pvec": r["pvec"], "gene": r["guide"]}, index=r["score_cells"])
    o.misc["mixscape"] = {"PRTB": {"genes": {"T1": {"scores": scores}}}}
    return o


@pytest.mark.parametrize("case,options,within", [
    ("after", {}, 0.05), ("before", dict(before_mixscape=True), 0.1),
    ("split", dict(split_by="half"), 0.35)])
def test_plot_perturb_score(screen, case, options, within):
    """The classes, colours, panels and range agree. The curves are smoothed by another
    rule (scipy's, not R's ``bw.nrd0``): ``within`` is the largest gap, as a share of the
    curve's height."""
    axes = tc.plot_perturb_score(screen, "T1", **options).axes
    ours = {(k + 1, to_hex(line.get_color())): line.get_xydata()
            for k, ax in enumerate(axes) for line in ax.lines if len(line.get_xydata()) > 10}
    theirs = {(c["panel"], R_COLOURS[c["colour"]]): c for c in R["mixscape"][case].values()}
    assert set(ours) == set(theirs)
    for which, curve in ours.items():
        r = theirs[which]
        x, y = np.array(r["x"]), np.array(r["y"])
        if case != "split":                         # a panel's curves end at its own cells
            np.testing.assert_allclose(curve[[0, -1], 0], x[[0, -1]], atol=1e-9)
        held = (x >= curve[0, 0]) & (x <= curve[-1, 0])
        assert np.abs(np.interp(x, *curve.T) - y)[held].max() < within * y.max()


@pytest.mark.parametrize("case,balanced", [("heatmap", True), ("up", False)])
def test_mixscape_heatmap(screen, case, balanced):
    fig = tc.mixscape_heatmap(screen, "NT", "T1 KO", max_genes=6, balanced=balanced)
    ax = max(fig.axes, key=lambda a: a.images[0].get_array().size if a.images else 0)
    r = R["mixscape"][case]
    assert [t.get_text() for t in ax.get_yticklabels()] == r["genes"]
    # Without the down-regulated genes, the others are drawn as before.
    whole = dict(zip(R["mixscape"]["heatmap"]["genes"], R["mixscape"]["heatmap"]["values"]))
    assert r["cells"] == R["mixscape"]["heatmap"]["cells"]
    np.testing.assert_allclose(np.asarray(ax.images[0].get_array()),
                               np.array([whole[gene] for gene in r["genes"]], float), atol=1e-7)
