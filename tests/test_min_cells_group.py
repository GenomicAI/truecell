"""Groups too small to test (#178): Seurat 6.0.1's ``min.cells.group``, 3 by default."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import truecell as tc

ALL = {"min_pct": 0, "logfc_threshold": 0}


def _object(tiny=2, n=60):
    """Types "A" and "B", and the first ``tiny`` cells a third; "c1" and "c2" alternate."""
    rng = np.random.default_rng(0)
    kind = np.arange(n) % 2
    mean = np.random.default_rng(1).gamma(0.6, 1.2, 40)[:, None] + 0.05
    mean = mean * np.where(np.arange(40)[:, None] // 20 == kind, 4.0, 1.0)
    obj = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(mean).astype(float)),
        feature_names=[f"g{i}" for i in range(40)], cell_names=[f"c{i}" for i in range(n)])
    tc.normalize_data(obj)
    labels = np.array(["A", "B"])[kind].astype(object)
    labels[:tiny] = "tiny"
    obj.idents = pd.Categorical(labels)
    obj.meta_data["cond"] = np.where(np.arange(n) // 2 % 2 == 0, "c1", "c2")
    return obj


def test_find_markers_stops_for_either_group():
    obj = _object(2)
    with pytest.raises(ValueError, match=r"Cell group 1 has fewer than 3 cells \(2\)"):
        tc.find_markers(obj, "tiny")
    with pytest.raises(ValueError, match=r"Cell group 2 has fewer than 3 cells \(2\)"):
        tc.find_markers(obj, "A", "tiny")


def test_three_cells_are_enough_and_the_limit_can_be_set():
    assert len(tc.find_markers(_object(3), "tiny", **ALL)) == 40
    assert len(tc.find_markers(_object(2), "tiny", min_cells_group=2, **ALL)) == 40
    with pytest.raises(ValueError, match="fewer than 10 cells"):
        tc.find_markers(_object(5), "tiny", min_cells_group=10)


def test_the_whole_group_counts_not_the_cells_drawn():
    # FindMarkers.default checks the groups before it draws max.cells.per.ident.
    assert len(tc.find_markers(_object(), "A", "B", max_cells_per_ident=2, **ALL)) == 40


def test_the_assays_cells_count():
    """An assay that holds two cells of a group has a group of two."""
    obj = _object(10)
    whole = obj.assays["RNA"]
    obj.assays["RNA"] = whole.subset(cells=obj.cell_names()[8:])
    with pytest.raises(ValueError, match=r"Cell group 1 has fewer than 3 cells \(2\)"):
        tc.find_markers(obj, "tiny")


def test_find_all_markers_leaves_the_cluster_out_and_says_so():
    obj = _object(2)
    with pytest.warns(RuntimeWarning, match="testing tiny versus all: Cell group 1 has fewer"):
        table = tc.find_all_markers(obj, return_thresh=None, **ALL)
    assert list(dict.fromkeys(table["cluster"])) == ["A", "B"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = tc.find_all_markers(obj, return_thresh=None, min_cells_group=1, **ALL)
    assert set(table["cluster"]) == {"A", "B", "tiny"}


def test_find_conserved_markers_leaves_the_level_out_and_says_so():
    obj = _object(6)            # "tiny" is c1, c1, c2, c2, c1, c1: two cells in c2
    with pytest.warns(RuntimeWarning, match="Skipping cond='c2': Cell group 1 has fewer than 3"):
        table = tc.find_conserved_markers(obj, "tiny", "cond", **ALL)
    assert all(c.startswith("c1_") for c in table.columns)
    table = tc.find_conserved_markers(obj, "tiny", "cond", min_cells_group=2, **ALL)
    assert {"c1_p_val", "c2_p_val"} <= set(table.columns)


def test_mixscape_finds_no_genes_for_a_guide_with_two_cells():
    # TopDEGenesMixscape catches FindMarkers' error and returns no genes.
    from truecell.mixscape import _de_genes

    obj = _object(2)
    args = ("A", "RNA", "wilcox", 0.0, 0.0, 1.1)
    assert _de_genes(obj, "tiny", *args) == []
    assert len(_de_genes(obj, "B", *args)) == 40
