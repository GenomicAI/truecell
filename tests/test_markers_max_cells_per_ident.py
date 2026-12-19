"""`max_cells_per_ident` must not move `pct.1`/`pct.2`/`avg_log2FC` (#177).

Seurat's `FindMarkers` computes `FoldChange` (which produces pct.1, pct.2 and
avg_log2FC) on the full groups, before `WhichCells(..., downsample=...)` ever
subsets anything for the test. truecell subsampled first, so both values
changed with the sample size instead of staying fixed properties of the full
groups - on PBMC 3k with 50 cells per group, pct.1 moved by up to 0.21 and
avg_log2FC by more than 6.
"""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from truecell import create_truecell_object
from truecell.markers import find_markers
from truecell.preprocessing import normalize_data


@pytest.fixture
def graded_object():
    """30 genes x 400 cells (200 per group), a clear expression gradient so a
    subsample's own pct/fold-change would differ from the full group's if
    computed on the subsample.
    """
    rng = np.random.default_rng(3)
    n1 = n2 = 200
    counts = rng.poisson(2.0, size=(30, n1 + n2)).astype(float)
    counts[:10, :n1] += rng.poisson(20.0, size=(10, n1))
    obj = create_truecell_object(
        sp.csc_matrix(counts), assay="RNA",
        feature_names=[f"g{i}" for i in range(30)],
        cell_names=[f"c{i}" for i in range(n1 + n2)],
    )
    normalize_data(obj)
    obj.idents = ["A"] * n1 + ["B"] * n2
    return obj


def test_pct_and_logfc_are_unchanged_by_downsampling(graded_object):
    kw = dict(ident_1="A", ident_2="B", logfc_threshold=0, min_pct=0)
    full = find_markers(graded_object, **kw)
    sub = find_markers(graded_object, max_cells_per_ident=20, random_seed=1, **kw)
    sub = sub.reindex(full.index)

    assert np.allclose(full["pct.1"], sub["pct.1"])
    assert np.allclose(full["pct.2"], sub["pct.2"])
    assert np.allclose(full["avg_log2FC"], sub["avg_log2FC"])


def test_downsampling_still_shrinks_the_cells_the_p_value_sees(graded_object):
    # The guard above would also pass if max_cells_per_ident silently did
    # nothing at all, so pin that the test itself still runs on fewer cells:
    # a smaller sample pushes some genes' p-values up past a tight threshold
    # that the full groups clear.
    kw = dict(ident_1="A", ident_2="B", logfc_threshold=0, min_pct=0)
    full = find_markers(graded_object, **kw)
    sub = find_markers(graded_object, max_cells_per_ident=5, random_seed=1, **kw)

    n_significant_full = (full["p_val"] < 1e-6).sum()
    n_significant_sub = (sub["p_val"] < 1e-6).sum()
    assert n_significant_sub < n_significant_full
