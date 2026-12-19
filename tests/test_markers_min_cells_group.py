"""`min_cells_group` guard for `find_markers`, `find_all_markers`,
`find_conserved_markers` (#178).

Seurat's `FindMarkers` stops for a group with fewer than 3 cells rather than
run a test on it ("Cell group 1 has fewer than 3 cells"). truecell had no such
check, so a 2-cell group produced a full table of genes with implausibly small
p-values instead of being rejected.

`find_all_markers` and `find_conserved_markers` already wrap each per-cluster
/ per-level `find_markers` call in a try/except that prints or warns and
skips on any `ValueError` — so once `find_markers` raises for a too-small
group, both of them skip it for free. These tests pin that the raise and the
skip both actually happen, not just one of them.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from truecell import create_truecell_object
from truecell.markers import find_all_markers, find_conserved_markers, find_markers
from truecell.preprocessing import normalize_data


@pytest.fixture
def three_group_object():
    """30 genes x 62 cells: groups A (30 cells), B (30 cells), tiny (2 cells)."""
    rng = np.random.default_rng(7)
    n_a = n_b = 30
    n_tiny = 2
    counts = rng.poisson(2.0, size=(30, n_a + n_b + n_tiny)).astype(float)
    counts[:10, :n_a] += rng.poisson(20.0, size=(10, n_a))
    obj = create_truecell_object(
        sp.csc_matrix(counts), assay="RNA",
        feature_names=[f"g{i}" for i in range(30)],
        cell_names=[f"c{i}" for i in range(n_a + n_b + n_tiny)],
    )
    normalize_data(obj)
    obj.idents = ["A"] * n_a + ["B"] * n_b + ["tiny"] * n_tiny
    obj.meta_data["cond"] = (["x"] * (n_a // 2) + ["y"] * (n_a // 2)
                             + ["x"] * (n_b // 2) + ["y"] * (n_b // 2)
                             + ["x", "y"])
    return obj


def test_find_markers_rejects_a_two_cell_group_1(three_group_object):
    with pytest.raises(ValueError, match="group 1 has fewer than 3 cells"):
        find_markers(three_group_object, "tiny", logfc_threshold=0, min_pct=0)


def test_find_markers_rejects_a_two_cell_group_2(three_group_object):
    with pytest.raises(ValueError, match="group 2 has fewer than 3 cells"):
        find_markers(three_group_object, "A", ident_2="tiny", logfc_threshold=0, min_pct=0)


def test_find_markers_accepts_a_custom_min_cells_group(three_group_object):
    # Lowering the floor to 2 lets the same comparison through.
    df = find_markers(three_group_object, "tiny", logfc_threshold=0, min_pct=0,
                      min_cells_group=2)
    assert len(df) > 0


def test_find_all_markers_skips_the_tiny_cluster_with_a_warning(three_group_object, capsys):
    result = find_all_markers(three_group_object, logfc_threshold=0.25, min_pct=0.25)
    assert "tiny" not in set(result["cluster"].astype(str))
    assert "fewer than 3 cells" in capsys.readouterr().out


@pytest.fixture
def two_level_object():
    """30 genes. Level 'x': group 'small' has 2 cells (below the floor),
    group 'A' has 15. Level 'y': group 'small' has 5 cells, group 'A' has 15 -
    enough in both groups, so only level 'x' should be skipped.
    """
    rng = np.random.default_rng(11)
    n_a_x, n_small_x = 15, 2
    n_a_y, n_small_y = 15, 5
    total = n_a_x + n_small_x + n_a_y + n_small_y
    counts = rng.poisson(2.0, size=(30, total)).astype(float)
    counts[:10, :n_a_x] += rng.poisson(20.0, size=(10, n_a_x))
    counts[:10, n_a_x + n_small_x:n_a_x + n_small_x + n_a_y] += rng.poisson(
        20.0, size=(10, n_a_y))
    obj = create_truecell_object(
        sp.csc_matrix(counts), assay="RNA",
        feature_names=[f"g{i}" for i in range(30)],
        cell_names=[f"c{i}" for i in range(total)],
    )
    normalize_data(obj)
    obj.idents = (["A"] * n_a_x + ["small"] * n_small_x
                  + ["A"] * n_a_y + ["small"] * n_small_y)
    obj.meta_data["cond"] = (["x"] * (n_a_x + n_small_x)
                              + ["y"] * (n_a_y + n_small_y))
    return obj


def test_find_conserved_markers_skips_only_the_undersized_level(two_level_object):
    with pytest.warns(RuntimeWarning, match="fewer than 3 cells"):
        result = find_conserved_markers(
            two_level_object, ident_1="small", ident_2="A", grouping_var="cond",
            logfc_threshold=0, min_pct=0,
        )
    assert "x_p_val" not in result.columns
    assert "y_p_val" in result.columns
    assert len(result) > 0
