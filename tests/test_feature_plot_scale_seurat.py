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
