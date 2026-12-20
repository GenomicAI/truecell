"""do_heatmap draws what Seurat's DoHeatmap draws (#210).

``tests/data/r_do_heatmap_reference.json`` is written by
``tests/data/make_do_heatmap_reference.R``: Seurat 6.0.1's ``DoHeatmap`` on the
40 x 60 counts matrix it stores, with 10 genes scaled. A gene the layer did not
hold was drawn as a row of zeros, which reads as "not expressed", and every
layer was clipped at 2.5, so the data layer lost most of its range. Seurat
leaves such a gene out with a warning, clips at 2.5 for ``scale.data`` and at
6 for other layers, and spans its colour scale over the clipped values.
"""
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc

REF = json.loads((Path(__file__).parent / "data" / "r_do_heatmap_reference.json").read_text())
CALLS = {
    "missing": {"features": ["g01", "g20", "g03", "g30"]},
    "data_layer": {"features": ["g05", "g01", "g20"], "layer": "data"},
    "display": {"features": ["g01", "g02", "g03"], "disp_min": -1.0, "disp_max": 1.5},
    "repeated": {"features": ["g02", "g01", "g02"]},
}


@pytest.fixture(scope="module")
def obj():
    pytest.importorskip("matplotlib")
    o = tc.create_truecell_object(sp.csc_matrix(np.asarray(REF["counts"], dtype=float)),
                                  feature_names=list(REF["genes"]), cell_names=list(REF["cells"]))
    tc.normalize_data(o)
    tc.scale_data(o, features=list(REF["scaled"]))
    o.idents = pd.Categorical(REF["group"], categories=REF["levels"])
    return o


def _draw(obj, call):
    plt = pytest.importorskip("matplotlib.pyplot")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        fig = tc.do_heatmap(obj, **CALLS[call])
    try:
        heat = fig.axes[1].images[0]
        labels = [t.get_text() for t in fig.axes[1].get_yticklabels()]
        return (np.asarray(heat.get_array(), dtype=float), heat.get_clim(), labels,
                [str(w.message) for w in seen if issubclass(w.category, UserWarning)])
    finally:
        plt.close(fig)


@pytest.mark.parametrize("call", list(CALLS))
def test_the_heatmap_is_seurats(obj, call):
    ref = REF[call]
    matrix, clim, labels, warned = _draw(obj, call)
    assert labels == ref["features"]                         # top to bottom
    columns = [REF["cells"].index(c) for c in ref["cells"]]  # left to right
    order = np.argsort(pd.Categorical(REF["group"], categories=REF["levels"]).codes, kind="stable")
    assert list(order) == columns
    np.testing.assert_allclose(matrix, np.asarray(ref["values"], dtype=float), rtol=1e-6, atol=1e-6)
    assert clim == pytest.approx(tuple(ref["limits"]), rel=1e-6, abs=1e-6)
    assert warned == ([ref["warning"]] if ref["warning"] else [])


def test_a_layer_holding_none_of_the_features_is_seurats_error(obj):
    with pytest.raises(ValueError, match="^" + re.escape(REF["none"]["error"]) + "$"):
        tc.do_heatmap(obj, features=["g20", "g30"])


def test_the_data_layer_is_clipped_at_6_not_2_5(obj):
    """The issue's second case: the data layer's values above 2.5 were all one colour."""
    data = obj.get_assay().layer_data("data")
    row = np.asarray(data[REF["genes"].index("g05")].todense()).ravel()
    assert row.max() > 6
    matrix, clim, _, _ = _draw(obj, "data_layer")
    assert matrix[0].max() == 6.0 and clim[1] == 6.0
