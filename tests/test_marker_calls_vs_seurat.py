"""Every marker test on awkward input, against Seurat 6.0.1 (#497).

Two groups of 167 and 191 cells, one of which holds a cell without reads, and a group of 3
cells against the rest. The numbers are in ``tests/data/core_calls_r_reference.json``.

p-values are compared on a log scale. The difference between 1e-81 and 1e-78 is nothing, and
a comparison that takes it misses what `LR` does here.

Regenerate with:

    Rscript tests/data/make_core_calls_r_reference.R
"""
import numpy as np
import pandas as pd
import pytest
from _core_calls import R, awkward, table, without_labels

import truecell as tc

MARKERS = R["markers"]
PAIR = {"ident_1": "Mono", "ident_2": "Tc"}
RARE = {"ident_1": "rare"}
#: The largest difference between log10 p-values. MAST's fit stops a little earlier or later.
LOG10_P = {"MAST": 2e-3, "LR": 1e-4, "negbinom": 1e-6}
#: glm's linear predictor is limited to this when it computes a deviance.
R_LIMIT = 30


@pytest.fixture(scope="module")
def obj():
    return awkward()


def _log10(p):
    return np.log10(np.clip(np.asarray(p, float), 1e-308, None))


def _same(ours, stored, gap=1e-9, order=True):
    want = table(stored)
    if order:
        assert list(ours.index) == list(want.index)
    assert set(ours.index) == set(want.index) and list(ours.columns) == list(want.columns)
    ours = ours.loc[want.index]
    for column in want.columns:
        if "p_val" in column or column == "max_pval":
            np.testing.assert_allclose(_log10(ours[column]), _log10(want[column]), atol=gap, err_msg=column)
        else:
            np.testing.assert_allclose(ours[column].astype(float), want[column], rtol=1e-9, atol=1e-10,
                                       err_msg=column)


@pytest.mark.parametrize("groups,name", [(PAIR, "pair"), (RARE, "rare")])
@pytest.mark.parametrize("test", ["wilcox", "t", "bimod", "negbinom", "poisson", "MAST"])
def test_each_test_gives_seurats_table(obj, test, groups, name):
    found = tc.find_markers(obj, test_use=test.lower(), **groups)
    _same(found, MARKERS[f"{test}_{name}"], gap=LOG10_P.get(test, 1e-9))


@pytest.mark.parametrize("groups,name", [(PAIR, "pair"), (RARE, "rare")])
def test_roc_gives_the_exact_auc_that_seurat_rounds(obj, groups, name):
    """Seurat rounds the AUC to three decimals, so genes tie there that differ here."""
    found = tc.find_markers(obj, test_use="roc", **groups)
    assert (found["myAUC"] != found["myAUC"].round(3)).any()
    rounded = found.assign(myAUC=found["myAUC"].round(3))
    rounded["power"] = 2 * (rounded["myAUC"] - 0.5).abs()
    _same(rounded, MARKERS[f"roc_{name}"], order=False)


@pytest.mark.parametrize("groups,name", [(PAIR, "pair"), (RARE, "rare")])
def test_lr_gives_seurats_p_value_or_the_exact_one(obj, groups, name):
    """R's glm limits the linear predictor to 30 in size when it computes the deviance of a
    fit. A cell beyond that, here the one without reads, then counts by a wrong amount."""
    found = tc.find_markers(obj, test_use="LR", **groups)
    seurat, exact = table(MARKERS[f"LR_{name}"]), table(MARKERS[f"LR_{name}_exact"])
    assert set(found.index) == set(seurat.index)
    found = found.loc[seurat.index]
    within = (exact["furthest"] <= R_LIMIT).to_numpy()
    ours, theirs, true = (_log10(t["p_val"]) for t in (found, seurat, exact))
    np.testing.assert_allclose(ours[within], theirs[within], atol=LOG10_P["LR"])
    np.testing.assert_allclose(ours, true, atol=LOG10_P["LR"])
    wrong = np.abs(theirs - true) > 0.01
    assert not wrong[within].any() and wrong.sum() == {"pair": 8, "rare": 0}[name]
    rest = ["avg_log2FC", "pct.1", "pct.2"]
    np.testing.assert_allclose(found[rest], seurat[rest], rtol=1e-9)


@pytest.mark.parametrize("name,options", [
    ("max_cells", {**PAIR, "max_cells_per_ident": 40}),
    ("features", {"ident_1": "Mono", "features": [f"G{i:03d}" for i in range(5, 41)]}),
    ("filters", {"ident_1": "Mono", "min_pct": 0.3, "logfc_threshold": 1, "only_pos": True}),
    ("counts", {"ident_1": "Mono", "layer": "counts"}),
])
def test_options(obj, name, options):
    _same(tc.find_markers(obj, **options), MARKERS[name])


def test_cells_without_a_label_are_in_neither_group(obj):
    _same(tc.find_markers(without_labels(obj), "Mono"), MARKERS["missing_labels"])


def test_find_all_markers(obj):
    found = tc.find_all_markers(obj)
    found.index = pd.Index(found["cluster"].astype(str) + " " + found["gene"])
    want = MARKERS["all"]
    _same(found[want["columns"]], want, order=False)
    # Text identities come sorted here, and in order of first appearance in Seurat. Within a
    # cluster the genes have Seurat's order.
    assert list(pd.unique(found["cluster"].astype(str))) == ["Bc", "Mono", "Tc", "rare"]
    assert list(dict.fromkeys(row.split()[0] for row in want["rows"])) == ["Tc", "Mono", "Bc", "rare"]
    for cluster in ("Bc", "Mono", "Tc", "rare"):
        ours, theirs = ([r for r in rows if r.startswith(cluster + " ")] for rows in (found.index, want["rows"]))
        assert ours == theirs


def test_find_conserved_markers_with_metap_itself(obj):
    """Batches of 408 and 102 cells. An earlier reference stood in for metap's minimump."""
    found = tc.find_conserved_markers(obj, "Mono", "batch", "Tc")
    want = MARKERS["conserved"]
    assert set(found.columns) == set(want["columns"])
    _same(found[want["columns"]], want)
