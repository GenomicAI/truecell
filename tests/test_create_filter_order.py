"""create_truecell_object filters cells before features, as Seurat does (#186).

Seurat's CreateSeuratObject drops cells with fewer than min.features detected
features first, then features detected in fewer than min.cells of the cells
that are left. truecell did it the other way round, which kept features seen
in fewer than min_cells of the remaining cells, some in none, and could drop
cells Seurat keeps. On PBMC 3k's filtered matrix with min_cells=3 that was 85
extra genes at min_features=500, and 2,195 extra genes and 3 fewer cells at
1,000; the tutorial's 200 was unaffected.

`tests/data/make_create_filter_reference.R` recorded the genes and cells
Seurat 6.0.1 keeps on two bundles at thresholds where the order matters, for
v5 and v3 assays.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.io import read_10x

DATA = Path(__file__).parent / "data"
R = json.loads((DATA / "create_filter_r_reference.json").read_text())


@pytest.mark.parametrize("run", R["runs"], ids=lambda r: (
    f"{r['bundle']}-{r['assay']}-cells{r['min_cells']}-features{r['min_features']}"))
def test_the_genes_and_cells_kept_are_seurats(run):
    counts, genes, cells = read_10x(DATA / run["bundle"])
    obj = tc.create_truecell_object(counts, feature_names=genes, cell_names=cells,
                                    min_cells=run["min_cells"], min_features=run["min_features"],
                                    use_v5=run["assay"] == "v5")
    assert obj.get_assay().features() == run["genes"]
    assert obj.cell_names() == run["cells"]


def test_on_disk_counts_are_filtered_in_the_same_order(tmp_path):
    run = next(r for r in R["runs"] if r["bundle"] == "object_helpers" and r["assay"] == "v5"
               and r["min_cells"] == 13)
    counts, genes, cells = read_10x(DATA / run["bundle"])
    lazy = tc.write_lazy_matrix(sp.csc_matrix(counts), tmp_path / "counts")
    obj = tc.create_truecell_object(lazy, feature_names=genes, cell_names=cells,
                                    min_cells=run["min_cells"], min_features=run["min_features"])
    assert obj.get_assay().features() == run["genes"]
    assert obj.cell_names() == run["cells"]


@pytest.mark.parametrize("use_v5", [True, False])
def test_no_kept_gene_is_unexpressed_in_the_kept_cells(use_v5):
    """The issue's case: 20 poor cells with 30 genes each, and 10 genes seen
    only in 3 of them. Filtering genes first kept those 10 genes after the poor
    cells were gone."""
    rng = np.random.default_rng(0)
    counts = rng.poisson(0.5, (200, 60)).astype(float)
    counts[:, 40:] = 0
    counts[:30, 40:] = 1
    counts[190:, :] = 0
    counts[190:, 40:43] = 1
    obj = tc.create_truecell_object(sp.csc_matrix(counts), feature_names=[f"g{i}" for i in range(200)],
                                    cell_names=[f"c{i}" for i in range(60)], min_cells=3,
                                    min_features=50, use_v5=use_v5)
    left = obj.get_assay().layer_data("counts")
    assert left.shape[1] == 40
    detected = np.asarray((left > 0).sum(axis=1)).ravel()
    assert detected.min() >= 3
    assert not any(f in obj.get_assay().features() for f in (f"g{i}" for i in range(190, 200)))
