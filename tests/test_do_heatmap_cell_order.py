"""do_heatmap sorts the cells it is given by group, as DoHeatmap does (#292).

Seurat's DoHeatmap orders the cells by ``names(sort(group.use))``. R's sort of a
factor is stable, so each group becomes one block and within it the cells keep
the order given; the order is the same every call. truecell drew the cells in the
order given, so cells alternating between two groups drew 20 one-cell runs.

The orders below are the cell levels of ``DoHeatmap(obj, features = c("G0",
"G1"), cells = alt)`` in Seurat 6.0.1 on an object of 80 cells ``c0`` to ``c79``
whose identities are ``factor(rep(c("u", "v", "w"), c(20, 30, 30)))``, with
``alt <- as.vector(rbind(cells[21:30], cells[51:60]))`` (c20, c50, c21, c51, ...)
and with ``rev(alt)``, the placeholder cells of its group separators left out.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc

CELLS = [f"c{i}" for i in range(80)]
ALT = [c for pair in zip(CELLS[20:30], CELLS[50:60]) for c in pair]
R_ALT = [f"c{i}" for i in range(20, 30)] + [f"c{i}" for i in range(50, 60)]
R_REVERSED = [f"c{i}" for i in range(29, 19, -1)] + [f"c{i}" for i in range(59, 49, -1)]


@pytest.fixture(scope="module")
def obj():
    rng = np.random.default_rng(0)
    o = tc.create_truecell_object(sp.csc_matrix(rng.poisson(2, (30, 80)) + 1.0),
                                  feature_names=[f"G{i}" for i in range(30)],
                                  cell_names=CELLS)
    tc.normalize_data(o)
    tc.scale_data(o, features=o.assays["RNA"].features())
    o.idents = pd.Categorical(["u"] * 20 + ["v"] * 30 + ["w"] * 30)
    return o


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _drawn_cells(o, fig) -> list[str]:
    """The cells drawn, left to right, matched by their scaled values."""
    m = o.assays["RNA"].layers["scale.data"]
    m = np.asarray(m.toarray() if sp.issparse(m) else m)
    heat = np.asarray(fig.axes[1].images[0].get_array(), dtype=float)
    rows = [int(t.get_text()[1:]) for t in fig.axes[1].get_yticklabels()]
    columns = np.clip(m[rows], -2.5, 2.5).T
    out = []
    for col in heat.T:
        hits = [CELLS[j] for j in range(80) if np.allclose(columns[j], col)]
        assert len(hits) == 1
        out.append(hits[0])
    return out


@pytest.mark.parametrize(("given", "want"), [(ALT, R_ALT), (ALT[::-1], R_REVERSED)])
def test_the_given_cells_are_sorted_by_group_stably(obj, given, want):
    fig = tc.do_heatmap(obj, [f"G{i}" for i in range(8)], cells=given)
    assert _drawn_cells(obj, fig) == want
    assert [t.get_text() for t in fig.axes[0].texts] == ["v", "w"]   # one block each


def test_the_order_is_the_same_every_call(obj):
    a = tc.do_heatmap(obj, [f"G{i}" for i in range(8)], cells=ALT)
    b = tc.do_heatmap(obj, [f"G{i}" for i in range(8)], cells=ALT)
    np.testing.assert_array_equal(a.axes[1].images[0].get_array(),
                                  b.axes[1].images[0].get_array())


@pytest.mark.parametrize("categorical", [False, True])
def test_cells_with_no_group_are_one_block(obj, categorical):
    """Seurat stops on a missing group; truecell draws those cells last, together."""
    kind = [None if i % 3 == 0 else "uv"[i % 2] for i in range(80)]
    obj.meta_data["holes"] = pd.Categorical(kind) if categorical else kind
    for cells in (None, CELLS[::-1]):
        fig = tc.do_heatmap(obj, ["G0", "G1"], group_by="holes", cells=cells)
        labels = [t.get_text() for t in fig.axes[0].texts]
        assert len(labels) == 3 and set(labels) >= {"u", "v"}
