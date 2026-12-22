"""find_conserved_markers orders its rows and columns as Seurat does (#243).

The genes conserved across levels were gathered in a set, so genes with tied
p-values came back in an order that changed with Python's hash seed, and the
sort after it was not stable. Seurat 6.0.1's ``FindConservedMarkers`` tests the
levels smallest first (``names(sort(table(var)))``), keeps the first level's
marker order through ``Reduce(intersect, ...)`` and sorts with ``order()``,
which is stable. ``LogMap.__or__`` gathered its keys in a set the same way.

The R orders below come from Seurat 6.0.1 (R 4.6.1) on the same data, written
to CSV from ``_toy``. metap is not installed, so ``FindConservedMarkers`` was
run from its own source with the metap checks taken out and
``meta.method = function(p) list(p = pchisq(-2 * sum(log(p)), 2 * length(p),
lower.tail = FALSE))``, Fisher's method, which is ``meta_method="sumlog"`` here;
then ``FindConservedMarkers(o, ident.1 = "A", grouping.var = "stim",
min.pct = 0, logfc.threshold = 0)`` after ``NormalizeData`` and
``Idents(o) <- "ident"``.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
import truecell.markers as markers_mod
from truecell.logmap import LogMap

ROOT = Path(__file__).resolve().parents[1]


def _toy(sizes: tuple[int, int]):
    """Planted markers, fifteen identical genes (g20 to g34) and, for equal
    levels, g40 and g41 swapped between the levels so their Fisher p-values tie."""
    rng = np.random.default_rng(0)
    n, g = sum(sizes), 60
    stim = np.repeat(["s1", "s2"], sizes)
    ident = np.concatenate([np.where(np.arange(k) % 2 == 0, "A", "B") for k in sizes])
    m = rng.poisson(0.6, (g, n)).astype(float)
    a = ident == "A"
    for i in range(8):
        m[i, a] += rng.poisson(0.5 + 0.6 * i, a.sum())
    m[20:35] = m[20]
    if sizes[0] == sizes[1]:
        # s2's cells copy s1's with g40 and g41 swapped: g41 is the stronger
        # marker in s1, g40 in s2.
        s1, s2 = stim == "s1", stim == "s2"
        a1 = a[s1]
        m[40, s1] = rng.poisson(0.6, sizes[0]) + np.where(a1, rng.poisson(0.8, sizes[0]), 0)
        m[41, s1] = rng.poisson(0.6, sizes[0]) + np.where(a1, rng.poisson(2.0, sizes[0]), 0)
        m[:, s2] = m[:, s1][[*range(40), 41, 40, *range(42, g)]]
    obj = tc.create_truecell_object(sp.csc_matrix(m), feature_names=[f"g{i}" for i in range(g)],
                                    cell_names=[f"c{i}" for i in range(n)])
    tc.normalize_data(obj)
    obj.meta_data["stim"] = stim
    obj.idents = list(ident)
    return obj


def _genes(order: str) -> list[str]:
    return [f"g{i}" for i in order.split()]


# Seurat 6.0.1, rownames(FindConservedMarkers(...)) as described above.
R_EQUAL = _genes(
    "7 6 5 4 3 2 41 40 10 45 16 53 17 39 48 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 "
    "34 57 8 43 18 1 38 37 36 44 55 42 56 51 14 49 12 11 46 35 59 52 54 9 47 58 13 0 50 15")
R_UNEQUAL = _genes(
    "7 5 6 4 3 11 2 16 55 18 58 17 45 35 48 1 42 52 13 49 20 21 22 23 24 25 26 27 28 29 "
    "30 31 32 33 34 14 36 47 41 8 57 10 43 51 9 15 44 12 38 0 19 39 50 40 59 53 37 46 54 56")
FIELDS = ["p_val", "avg_log2FC", "pct.1", "pct.2", "p_val_adj"]


def _conserved(obj, meta_method="sumlog", **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return tc.find_conserved_markers(obj, ident_1="A", grouping_var="stim",
                                         min_pct=0.0, logfc_threshold=0.0,
                                         meta_method=meta_method, **kw)


def test_equal_levels_order_matches_seurat():
    """Tied genes keep the first level's order: g41 before g40, as in s1."""
    res = _conserved(_toy((40, 40)))
    assert list(res.index) == R_EQUAL
    assert list(res.columns) == ([f"s1_{f}" for f in FIELDS] + [f"s2_{f}" for f in FIELDS]
                                 + ["max_pval", "sumlog_p_val"])
    assert res.loc["g40", "sumlog_p_val"] == res.loc["g41", "sumlog_p_val"]


def test_the_smaller_level_comes_first_as_in_seurat():
    """s2 has 30 cells and s1 44, so Seurat tests s2 first and lists it first."""
    res = _conserved(_toy((44, 30)))
    assert list(res.index) == R_UNEQUAL
    assert list(res.columns) == ([f"s2_{f}" for f in FIELDS] + [f"s1_{f}" for f in FIELDS]
                                 + ["max_pval", "sumlog_p_val"])


def test_ties_follow_the_smallest_level(monkeypatch):
    """Two genes whose combined p-values tie exactly, ranked one way in each level:
    the result follows the smaller level, whatever the names sort to."""
    obj = _toy((44, 30))
    frames = {
        44: pd.DataFrame({"p_val": [0.01, 0.02]}, index=["x", "y"]),
        30: pd.DataFrame({"p_val": [0.01, 0.02]}, index=["y", "x"]),
    }
    monkeypatch.setattr(markers_mod, "find_markers",
                        lambda sub, **kw: frames[len(sub.cell_names())].copy())
    res = markers_mod.find_conserved_markers(obj, ident_1="A", grouping_var="stim")
    assert list(res.index) == ["y", "x"]
    assert list(res.columns[:2]) == ["s2_p_val", "s1_p_val"]


def test_categorical_levels_break_size_ties_in_category_order(monkeypatch):
    obj = _toy((40, 40))
    obj.meta_data["stim"] = pd.Categorical(obj.meta_data["stim"], categories=["s2", "s1"])
    seen: list[str] = []

    def fake(sub, **kw):
        seen.append(str(sub.meta_data["stim"].iloc[0]))
        return pd.DataFrame({"p_val": [0.5]}, index=["g0"])

    monkeypatch.setattr(markers_mod, "find_markers", fake)
    res = markers_mod.find_conserved_markers(obj, ident_1="A", grouping_var="stim")
    assert seen == ["s2", "s1"]
    assert list(res.columns[:2]) == ["s2_p_val", "s1_p_val"]


SCRIPT = textwrap.dedent('''
    import json, warnings
    import numpy as np, scipy.sparse as sp, truecell as tc
    from truecell.logmap import LogMap
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(0)
    m = rng.poisson(0.6, (80, 60)).astype(float)
    m[:10, :30] += rng.poisson(3, (10, 30))
    m[20:40] = m[20]                          # twenty identical genes: tied p-values
    obj = tc.create_truecell_object(sp.csc_matrix(m), feature_names=[f"g{i}" for i in range(80)],
                                    cell_names=[f"c{i}" for i in range(60)])
    tc.normalize_data(obj)
    obj.meta_data["stim"] = ["s1", "s2"] * 30
    obj.idents = ["A"] * 30 + ["B"] * 30
    res = tc.find_conserved_markers(obj, ident_1="A", grouping_var="stim", test_use="wilcox",
                                    min_pct=0.0, logfc_threshold=0.0)
    roc = tc.find_conserved_markers(obj, ident_1="A", grouping_var="stim", test_use="roc",
                                    min_pct=0.0, logfc_threshold=0.0)
    lm = (LogMap({"counts": [1, 0], "data": [0, 1]})
          | LogMap({"data": [1, 1], "scale.data": [0, 0], "counts": [0, 0]}))
    print(json.dumps({"wilcox": list(res.index), "roc": list(roc.index), "logmap": list(lm)}))
''')


def _run(seed: int) -> dict:
    env = {**os.environ, "PYTHONHASHSEED": str(seed), "PYTHONPATH": str(ROOT)}
    out = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True,
                         text=True, check=True, cwd=ROOT)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_the_order_is_the_same_whatever_the_hash_seed():
    runs = [_run(seed) for seed in range(6)]
    assert all(run == runs[0] for run in runs[1:])
    tied = [f"g{i}" for i in range(20, 40)]
    wilcox = runs[0]["wilcox"]
    assert [g for g in wilcox if g in tied] == tied        # the first level's order
    assert runs[0]["logmap"] == ["counts", "data"]          # scale.data: shapes differ


def test_logmap_or_keeps_first_appearance_order():
    lm = (LogMap({"b": [1, 0], "a": [0, 1], "e": []})
          | LogMap({"d": [], "c": [1, 1], "a": [1, 0], "b": [0, 0]}))
    assert list(lm) == ["b", "a", "e", "d"]       # c is dropped: its shapes differ
    np.testing.assert_array_equal(lm["a"], [True, True])


def test_a_numeric_column_breaks_size_ties_in_number_order():
    """Seurat 6.0.1 on this object: 2_* columns first, and g41 before g40.

    ``table(var)`` sorts numbers as numbers; as text, "10" comes before "2".
    """
    obj = _toy((40, 40))
    obj.meta_data["stim"] = np.repeat([2, 10], 40)
    res = _conserved(obj)
    assert list(res.columns)[0].startswith("2_")
    genes = list(res.index)
    assert genes.index("g41") < genes.index("g40")


@pytest.mark.parametrize("sizes", [(40, 40), (44, 30)])
def test_tied_genes_are_contiguous_in_feature_order(sizes):
    res = _conserved(_toy(sizes))
    tied = [f"g{i}" for i in range(20, 35)]
    pos = [list(res.index).index(g) for g in tied]
    assert pos == list(range(pos[0], pos[0] + len(tied)))
