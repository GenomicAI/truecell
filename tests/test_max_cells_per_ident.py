"""``max_cells_per_ident`` samples cells for the test and for nothing else (#177).

Seurat 6.0.1's ``FindMarkers.default`` filters on the whole groups' fold change and
percentages, then draws ``max.cells.per.ident`` cells for ``PerformDE``.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import truecell as tc
from truecell._r_random import RRandom

N = 240
COLUMNS = ["avg_log2FC", "pct.1", "pct.2"]


@pytest.fixture(scope="module")
def obj():
    rng = np.random.default_rng(0)
    kind = np.arange(N) % 3
    mean = np.random.default_rng(1).gamma(0.6, 1.2, 90)[:, None] + 0.05
    mean = mean * np.where(np.arange(90)[:, None] // 30 == kind, 4.0, 1.0)
    o = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(mean).astype(float)),
        feature_names=[f"g{i}" for i in range(90)], cell_names=[f"c{i}" for i in range(N)])
    tc.normalize_data(o)
    o.meta_data["depth"] = rng.normal(size=N)
    o.idents = pd.Categorical(np.array(["A", "B", "C"])[kind])
    return o


def _drawn(obj, ident, rng, n):
    """The cells find_markers draws from ``ident``: one draw per group, group 1 first."""
    cells = [c for c, i in zip(obj.cell_names(), obj.idents) if i == ident]
    return [cells[i] for i in rng.sample(len(cells), n)]


@pytest.mark.parametrize("test_use", ["wilcox", "t", "bimod", "LR", "negbinom", "poisson", "mast"])
def test_only_the_p_values_change(obj, test_use):
    full = tc.find_markers(obj, "A", "B", test_use=test_use)
    few = tc.find_markers(obj, "A", "B", test_use=test_use, max_cells_per_ident=25)
    assert set(few.index) == set(full.index)
    pd.testing.assert_frame_equal(few.loc[full.index, COLUMNS], full[COLUMNS])
    assert not np.allclose(few.loc[full.index, "p_val"], full["p_val"])


def test_deseq2_keeps_the_fold_change_too(obj):
    pytest.importorskip("pydeseq2")
    ask = {"test_use": "deseq2", "features": [f"g{i}" for i in range(40)]}
    full = tc.find_markers(obj, "A", "B", **ask)
    few = tc.find_markers(obj, "A", "B", max_cells_per_ident=25, **ask)
    pd.testing.assert_frame_equal(few.loc[full.index, COLUMNS], full[COLUMNS])
    assert not np.allclose(few.loc[full.index, "p_val"], full["p_val"])


def test_roc_keeps_the_fold_change_too(obj):
    full = tc.find_markers(obj, "A", "B", test_use="roc")
    few = tc.find_markers(obj, "A", "B", test_use="roc", max_cells_per_ident=25)
    pd.testing.assert_frame_equal(few.loc[full.index, COLUMNS], full[COLUMNS])
    assert not np.allclose(few.loc[full.index, "myAUC"], full["myAUC"])


@pytest.mark.parametrize("kwargs", [
    {"test_use": "wilcox"}, {"test_use": "wilcox", "layer": "counts"}, {"test_use": "negbinom"},
    {"test_use": "LR", "latent_vars": ["depth"]}])
def test_the_p_values_are_those_of_the_cells_drawn(obj, kwargs):
    """Testing the drawn cells alone, without the filters, gives the same p-values."""
    rng = RRandom(1)
    cells = _drawn(obj, "A", rng, 25) + _drawn(obj, "B", rng, 25)
    want = tc.find_markers(obj.subset(cells=cells), "A", "B",
                           min_pct=0, logfc_threshold=0, **kwargs)["p_val"]
    got = tc.find_markers(obj, "A", "B", max_cells_per_ident=25, **kwargs)["p_val"]
    np.testing.assert_allclose(got, want[got.index], rtol=1e-6)


def test_a_group_smaller_than_the_limit_is_used_whole(obj):
    full = tc.find_markers(obj, "A", "B")
    pd.testing.assert_frame_equal(tc.find_markers(obj, "A", "B", max_cells_per_ident=80), full)


def test_find_all_markers_follows(obj):
    kwargs = {"return_thresh": None}
    full = tc.find_all_markers(obj, **kwargs).set_index(["cluster", "gene"])
    few = tc.find_all_markers(obj, max_cells_per_ident=25, **kwargs).set_index(["cluster", "gene"])
    pd.testing.assert_frame_equal(few.loc[full.index, COLUMNS], full[COLUMNS])
