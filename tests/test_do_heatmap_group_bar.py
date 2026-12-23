"""do_heatmap's group bar and width follow the cells drawn, as DoHeatmap's do (#293).

DoHeatmap makes ``group.use`` a factor of the drawn cells' values: a factor
column keeps all its levels, so the colours (``hue_pal()(nlevels)``) run over
every level, drawn or not; any other column becomes ``factor()`` of the values
drawn, so its colours run over those. truecell coloured every column over the
values of all the object's cells, and its default width followed the object's
cells, not the cells drawn.

The colours below are the distinct colours of DoHeatmap's group-bar raster in
Seurat 6.0.1 (the separator's "#FFFFFF" left out), on 80 cells c0 to c79 whose
``kind`` is ``rep(c("u", "v", "w"), c(20, 30, 30))``: identities
``factor(kind)``; ``kind`` a character column; and ``kind4``,
``factor(kind, levels = c("u", "v", "w", "z"))``. Seurat labels the groups drawn,
and with 400 cells or fewer not a level with none: its label's position is NaN.
"""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc

KIND = ["u"] * 20 + ["v"] * 30 + ["w"] * 30
CELLS = [f"c{i}" for i in range(80)]
VW = CELLS[20:]

R_COLOURS = {
    ("ident", "vw"): ["#00BA38", "#619CFF"],
    ("kind", "vw"): ["#F8766D", "#00BFC4"],
    ("kind", "all"): ["#F8766D", "#00BA38", "#619CFF"],
    ("kind4", "all"): ["#F8766D", "#7CAE00", "#00BFC4"],
}
R_LABELS = {
    ("ident", "vw"): ["v", "w"],
    ("kind", "vw"): ["v", "w"],
    ("kind", "all"): ["u", "v", "w"],
    ("kind4", "all"): ["u", "v", "w"],
}


def _object(n=80, kind=KIND):
    cells = [f"c{i}" for i in range(n)]
    rng = np.random.default_rng(0)
    o = tc.create_truecell_object(sp.csc_matrix(rng.poisson(2, (6, n)) + 1.0),
                                  feature_names=[f"G{i}" for i in range(6)],
                                  cell_names=cells)
    tc.normalize_data(o)
    tc.scale_data(o, features=o.assays["RNA"].features())
    o.meta_data["kind"] = list(kind)
    o.meta_data["kind4"] = pd.Categorical(kind, categories=["u", "v", "w", "z"])
    o.idents = pd.Categorical(kind)
    return o


@pytest.fixture(scope="module")
def obj():
    return _object()


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _bar_colours(fig) -> list[str]:
    bar = fig.axes[0].images[0]
    values = bar.get_array()[0].tolist()
    seen = list(dict.fromkeys(values))
    return [mc.to_hex(bar.cmap(bar.norm(v))).upper() for v in seen]


@pytest.mark.parametrize("case", list(R_COLOURS))
def test_the_group_bar_is_seurats(obj, case):
    group_by, which = case
    fig = tc.do_heatmap(obj, ["G0", "G1"], group_by=None if group_by == "ident" else group_by,
                        cells=VW if which == "vw" else None)
    assert _bar_colours(fig) == R_COLOURS[case]
    assert [t.get_text() for t in fig.axes[0].texts] == R_LABELS[case]


@pytest.mark.parametrize("draw", ["do_heatmap", "tight_bbox", "tight_layout", "margins"])
def test_the_bar_and_its_labels_stand_over_the_cells(obj, draw):
    """The colour bar's room came from the heatmap alone, so the group bar was a fifth
    wider than the cells under it, and each label was drawn half a cell to the right,
    on the lower edge of the bar."""
    fig = tc.do_heatmap(obj, ["G0", "G1"], group_by="kind")
    if draw == "tight_bbox":
        fig.savefig(io.BytesIO(), format="png", bbox_inches="tight")
    elif draw == "tight_layout":
        fig.tight_layout()
    elif draw == "margins":
        fig.subplots_adjust(right=0.95)
    bar, heat, scale = fig.axes
    assert heat.get_position().x1 < scale.get_position().x0         # it was drawn over the cells
    np.testing.assert_allclose(bar.get_position().intervalx, heat.get_position().intervalx)
    assert bar.get_xlim() == heat.get_xlim()
    middles = [np.mean([i for i, k in enumerate(KIND) if k == g]) for g in "uvw"]
    assert [t.get_position() for t in bar.texts] == [(m, 0) for m in middles]


def test_the_width_follows_the_cells_drawn():
    big = _object(3000, kind=(KIND * 38)[:3000])
    drawn = [f"c{i}" for i in range(2000, 2050)]
    assert tc.do_heatmap(big, ["G0"], cells=drawn).get_size_inches()[0] == 10
    assert tc.do_heatmap(big, ["G0"]).get_size_inches()[0] == 15      # 3,000 / 200


def test_a_categorical_with_missing_values_is_drawn(obj):
    kind = pd.Categorical([None if i % 5 == 0 else k for i, k in enumerate(KIND)],
                          categories=["u", "v", "w", "z"])
    obj.meta_data["holes"] = kind
    fig = tc.do_heatmap(obj, ["G0", "G1"], group_by="holes")
    # u, v and w keep their colours of the four levels; the missing are grey50.
    assert _bar_colours(fig) == [*R_COLOURS["kind4", "all"], "#7F7F7F"]


@pytest.mark.parametrize(("palette", "want"), [
    (["#111111", "#222222", "#333333"], ["#111111", "#222222", "#333333"]),
    (["#111111", "#222222", "#333333", "#444444", "#555555"], ["#111111", "#222222", "#333333"]),
    (["#111111"], ["#111111", "#7CAE00", "#00BFC4"]),                # filled from hue_pal()(4)
])
def test_a_palette_gives_each_group_its_own_colour(obj, palette, want):
    """``kind4`` has four levels, one of them empty; group.colors is read by level."""
    fig = tc.do_heatmap(obj, ["G0", "G1"], group_by="kind4", palette=palette)
    assert _bar_colours(fig) == want
