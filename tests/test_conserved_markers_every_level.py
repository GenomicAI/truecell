"""find_conserved_markers: a marker holds in every level, combined as Seurat does (#179).

A level where no gene passed the filters was dropped, so the other level's genes
came back as conserved; and the p-values were combined with Fisher's method, where
Seurat's default is ``metap::minimump``.

The R values below come from Seurat 6.0.1 (R 4.6.1) on the same counts, written to
CSV. metap is not installed, so ``FindConservedMarkers`` was run unedited in an
environment where ``requireNamespace("metap")`` is TRUE and metap's exports are two
stand-ins: ``minimump``, ``pbeta(min(p), 1, length(p))``, and ``sumlog``,
``pchisq(-2 * sum(log(p)), 2 * length(p), lower.tail = FALSE)``. metap itself was
not run. The calls were ``FindConservedMarkers(o, ident.1 = "A", grouping.var =
"stim", min.pct = 0, logfc.threshold = 0, meta.method = minimump)`` after
``NormalizeData``, unless a test says otherwise.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from test_conserved_markers_order import _toy

import truecell as tc
import truecell.markers as markers_mod

EVERY = {"min_pct": 0.0, "logfc_threshold": 0.0}


def _genes(order: str) -> list[str]:
    return [f"g{i}" for i in order.split()]


def _issue(three: bool = False):
    """The issue's data: twenty markers strong in level x, weak in level y."""
    rng = np.random.default_rng(3)
    n, g = 400, 200
    lab = np.tile(np.repeat(["A", "B"], 100), 2)
    stim = np.repeat(["x", "y"], 200)
    mu = np.ones((g, n)) * rng.gamma(2, 1, size=(g, 1))
    mu[:20, (lab == "A") & (stim == "x")] *= 6
    mu[:20, (lab == "A") & (stim == "y")] *= 1.6
    obj = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(mu).astype(float)),
        feature_names=[f"g{i}" for i in range(g)], cell_names=[f"c{i}" for i in range(n)])
    if three:
        stim = np.where((stim == "x") & (np.arange(n) % 2 == 0), "z", stim)
    obj.meta_data["stim"] = stim
    obj.idents = list(lab)
    tc.normalize_data(obj)
    return obj


# ---------------------------------------------------------------------------
# Every level
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("three", [False, True])
@pytest.mark.parametrize("test_use", ["wilcox", "roc"])
def test_a_level_with_no_markers_leaves_nothing_conserved(test_use, three):
    """Seurat returns 0 rows here too, with two levels and with three."""
    with pytest.warns(RuntimeWarning, match=r"No genes pass the filters in stim='y'") as caught:
        res = tc.find_conserved_markers(_issue(three), "A", grouping_var="stim",
                                        logfc_threshold=1.5, test_use=test_use)
    assert len(caught) == 1
    assert len(res) == 0
    # The columns are those of a table with rows, so code that reads them still runs.
    last = ["min_power"] if test_use == "roc" else ["max_pval", "minimump_p_val"]
    assert list(res.columns)[-len(last):] == last
    assert {f"{lv}_pct.1" for lv in (["x", "y", "z"] if three else ["x", "y"])} <= set(res.columns)


def test_no_markers_in_any_level_is_an_empty_table_too():
    with pytest.warns(RuntimeWarning, match=r"in stim='x', 'y', so no marker"):
        res = tc.find_conserved_markers(_issue(), "A", grouping_var="stim", logfc_threshold=50)
    assert len(res) == 0


def test_no_level_that_can_be_tested_raises():
    obj = _issue()
    obj.idents = [f"{i} {s}" for i, s in zip(obj.idents, obj.meta_data["stim"])]
    stims = sorted(set(obj.meta_data["stim"]))
    with pytest.warns(RuntimeWarning, match="Skipping"), \
            pytest.raises(ValueError, match="No level of 'stim' could be tested"):
        tc.find_conserved_markers(obj, [f"A {s}" for s in stims], grouping_var="stim")


def test_an_ident_no_cell_has_is_named():
    with pytest.raises(ValueError, match="identities in the object: nope$"):
        tc.find_conserved_markers(_issue(), ["A", "nope"], grouping_var="stim")


# ---------------------------------------------------------------------------
# One level
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("test_use", ["wilcox", "roc"])
def test_a_single_level_warns_and_adds_no_summary(test_use):
    """Seurat: "Only a single group was tested", and FindMarkers' own columns."""
    obj = _toy((44, 30))
    obj.meta_data["one"] = "all"
    with pytest.warns(RuntimeWarning, match="Only a single level of 'one' was tested"):
        res = tc.find_conserved_markers(obj, "A", grouping_var="one", test_use=test_use, **EVERY)
    alone = tc.find_markers(obj, "A", test_use=test_use, **EVERY)
    pd.testing.assert_frame_equal(res, alone.add_prefix("all_"))


def test_a_level_without_ident_1_is_skipped_and_leaves_one():
    """Seurat: "Identity: A not present in group s2. Skipping s2", then as above."""
    obj = _toy((44, 30))
    obj.idents = ["C" if s == "s2" and i == "A" else str(i)
                  for s, i in zip(obj.meta_data["stim"], obj.idents)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = tc.find_conserved_markers(obj, "A", grouping_var="stim", **EVERY)
    said = [str(w.message) for w in caught]
    assert len(said) == 2 and "Skipping stim='s2'" in said[0] and "single level" in said[1]
    assert list(res.columns) == [f"s1_{c}" for c in
                                 ["p_val", "avg_log2FC", "pct.1", "pct.2", "p_val_adj"]]


# ---------------------------------------------------------------------------
# Combining the p-values
# ---------------------------------------------------------------------------

# Seurat 6.0.1: row names, and max_pval and the combined p-value of the first four.
R_ORDER = {
    (40, 40): _genes(
        "7 6 5 4 3 41 40 2 10 45 16 53 17 39 48 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 "
        "34 57 8 43 18 1 38 37 36 44 55 42 56 51 14 49 12 11 46 35 59 52 54 9 47 58 13 0 50 15"),
    (44, 30): _genes(
        "7 6 4 5 3 11 58 16 2 48 42 17 1 35 55 52 45 36 49 14 18 13 8 20 21 22 23 24 25 26 27 "
        "28 29 30 31 32 33 34 47 15 43 57 9 0 51 41 50 10 12 38 19 40 44 59 53 39 37 46 56 54"),
}
R_TOP = {
    ((40, 40), "minimump"): {
        "g7": (1.0916979452761599e-07, 2.1833957713718758e-07),
        "g6": (1.6259501122346965e-07, 3.2518999600980160e-07),
        "g5": (1.1856966576421539e-05, 2.3713792565186672e-05),
        "g4": (1.7487294348992805e-05, 3.4974282892521983e-05)},
    ((44, 30), "minimump"): {
        "g7": (3.2254793450268012e-06, 9.1959372704065878e-08),
        "g6": (8.5036294324508467e-05, 9.9301278557519780e-07),
        "g4": (7.2162068900905366e-04, 2.0490390401628225e-06),
        "g5": (1.1125407347633305e-05, 3.6450131145197527e-06)},
    ((40, 40), "sumlog"): {
        "g7": (1.0916979452761599e-07, 3.9401915067996335e-13),
        "g6": (1.6259501122346965e-07, 8.5296798556490850e-13),
        "g5": (1.1856966576421539e-05, 3.3298453439030728e-09),
        "g4": (1.7487294348992805e-05, 7.0054135657494494e-09)},
    ((44, 30), "sumlog"): {
        "g7": (3.2254793450268012e-06, 4.5292066082949077e-12),
        "g5": (1.1125407347633305e-05, 5.1950682349707747e-10),
        "g6": (8.5036294324508467e-05, 1.0508023864348452e-09),
        "g4": (7.2162068900905366e-04, 1.6283629548070259e-08)},
}


@pytest.mark.parametrize("sizes, method", list(R_TOP))
def test_combined_p_values_match_seurat(sizes, method):
    kwargs = {} if method == "minimump" else {"meta_method": method}     # the default
    res = tc.find_conserved_markers(_toy(sizes), "A", grouping_var="stim", **EVERY, **kwargs)
    assert list(res.columns)[-2:] == ["max_pval", f"{method}_p_val"]
    want = R_TOP[sizes, method]
    assert list(res.index[:4]) == list(want)
    np.testing.assert_allclose(
        res.loc[list(want), ["max_pval", f"{method}_p_val"]].to_numpy(),
        np.array(list(want.values())), rtol=1e-9)


@pytest.mark.parametrize("sizes", list(R_ORDER))
def test_rows_are_sorted_by_minimump_as_in_seurat(sizes):
    res = tc.find_conserved_markers(_toy(sizes), "A", grouping_var="stim", **EVERY)
    assert list(res.index) == R_ORDER[sizes]


@pytest.mark.parametrize("p, minimump, sumlog", [
    # R 4.6.1: pbeta(min(p), 1, k) and pchisq(-2 * sum(log(p)), 2 * k, lower.tail = FALSE).
    ([1e-300, 0.5], 1.9999999999999374e-300, 3.4623433753940476e-298),
    ([1e-20, 0.03, 0.4], 2.9999999999999907e-20, 1.5903776088314035e-19),
    ([0.3, 1.0], 0.51, 0.66119184124),
    ([1.0, 1.0], 1.0, 1.0),
    ([0.0, 0.5], 0.0, 0.0),
    # A NaN is left out; Seurat's cleaning, then metap's rule that it needs two.
    ([1e-20, np.nan, 0.03, 0.4], 2.9999999999999907e-20, 1.5903776088314035e-19),
    ([np.nan, 0.2], np.nan, np.nan),
    ([np.nan, np.nan], np.nan, np.nan),
])
def test_combining_edge_cases(p, minimump, sumlog):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = [markers_mod._combine_pvalues(np.array([p]), m)[0] for m in ("minimump", "sumlog")]
    np.testing.assert_allclose(got, [minimump, sumlog], rtol=1e-10)


def test_a_missing_p_value_makes_max_pval_missing_and_sorts_last(monkeypatch):
    """R's max() gives NA, and order() puts an NA last."""
    frames = {44: pd.DataFrame({"p_val": [0.01, 0.02]}, index=["a", "b"]),
              30: pd.DataFrame({"p_val": [np.nan, 0.5]}, index=["a", "b"])}
    monkeypatch.setattr(markers_mod, "find_markers",
                        lambda sub, **kw: frames[len(sub.cell_names())].copy())
    res = markers_mod.find_conserved_markers(_toy((44, 30)), "A", grouping_var="stim")
    assert list(res.index) == ["b", "a"]
    assert np.isnan(res.loc["a", "max_pval"]) and np.isnan(res.loc["a", "minimump_p_val"])


def test_an_unknown_method_raises():
    with pytest.raises(ValueError, match="Unsupported meta_method: 'fisher'.*'sumlog' .Fisher"):
        tc.find_conserved_markers(_toy((44, 30)), "A", grouping_var="stim", meta_method="fisher")


# ---------------------------------------------------------------------------
# Missing values in the grouping column
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("missing", [None, np.nan])
def test_cells_with_no_group_are_in_no_level(missing):
    """They made a level of their own, "None" or "nan".

    The R values are Seurat 6.0.1's with those cells removed first. Given the whole
    object it drops them, then pairs the values left with the wrong cells (of the 63
    cells kept, 15 land in the wrong level), so its own answer is not the target.
    """
    obj = _toy((44, 30))
    stim = np.array(obj.meta_data["stim"], dtype=object)
    stim[::7] = missing
    obj.meta_data["stim"] = stim
    with pytest.warns(RuntimeWarning, match="Leaving out 11 cells with no 'stim' value") as caught:
        res = tc.find_conserved_markers(obj, "A", grouping_var="stim", **EVERY)
    assert len(caught) == 1
    assert {c.split("_")[0] for c in res.columns} == {"s1", "s2", "max", "minimump"}
    assert list(res.index[:4]) == ["g7", "g6", "g4", "g5"]
    np.testing.assert_allclose(
        res["minimump_p_val"].iloc[:4],
        [1.4333831475587837e-06, 1.7144875641364312e-05,
         3.9463913499431519e-05, 5.2152955170132711e-05], rtol=1e-9)
