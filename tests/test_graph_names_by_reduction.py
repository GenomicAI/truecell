"""find_neighbors names its graphs after the reduction's assay, as Seurat does (#299).

Seurat 6.0.1's ``FindNeighbors.Seurat`` with ``dims`` takes
``assay <- DefaultAssay(object[[reduction]])`` and names the graphs
``paste0(assay, "_", c("nn", "snn"))`` (``paste0(assay, ".nn")`` with
``return.neighbor``), whatever ``assay`` says. On an object with RNA active and a
protein PCA ``apca`` made from ADT (the issue's script, Seurat 6.0.1,
SeuratObject 5.4.0): ``FindNeighbors(obj, reduction = "apca", dims = 1:3)`` gives
``ADT_nn`` and ``ADT_snn``, with or without ``assay = "RNA"``; then
``FindNeighbors(reduction = "pca", dims = 1:5)`` adds ``RNA_nn`` and ``RNA_snn``
to them; and ``FindClusters()`` on the object with only the ADT graphs stops,
"Provided graph.name not present in Seurat object". truecell wrote ``RNA_nn`` and
``RNA_snn`` each time, so the RNA graphs replaced the protein ones.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import truecell as tc

PROTEINS = [f"P{i}" for i in range(1, 9)]


@pytest.fixture
def obj():
    rng = np.random.default_rng(1)
    cells = [f"c{i}" for i in range(1, 81)]
    o = tc.create_truecell_object(counts=rng.poisson(3, (60, 80)).astype(float),
                                  feature_names=[f"G{i}" for i in range(1, 61)],
                                  cell_names=cells)
    o.assays["ADT"] = tc.Assay5(layers={"counts": rng.poisson(20, (8, 80)).astype(float)},
                                feature_names=PROTEINS, cell_names=cells, key="adt_")
    tc.normalize_data(o)
    tc.find_variable_features(o, nfeatures=30)
    tc.scale_data(o)
    tc.run_pca(o, n_pcs=5)
    tc.normalize_data(o, assay="ADT", normalization_method="CLR", margin=2)
    tc.scale_data(o, assay="ADT")
    tc.run_pca(o, assay="ADT", features=PROTEINS, n_pcs=3,
               reduction_name="apca", reduction_key="apca_")
    return o


def test_the_graphs_take_the_reductions_assay(obj):
    tc.find_neighbors(obj, reduction="apca", dims=range(3))
    assert list(obj.graphs) == ["ADT_nn", "ADT_snn"]
    assert {g.assay_used for g in obj.graphs.values()} == {"ADT"}
    tc.find_neighbors(obj, reduction="pca", dims=range(5))
    assert list(obj.graphs) == ["ADT_nn", "ADT_snn", "RNA_nn", "RNA_snn"]
    assert obj.graphs["RNA_snn"].assay_used == "RNA"


def test_assay_is_not_used_and_says_so(obj):
    with pytest.warns(UserWarning, match="assay='RNA' is not used"):
        tc.find_neighbors(obj, reduction="apca", dims=range(3), assay="RNA")
    assert list(obj.graphs) == ["ADT_nn", "ADT_snn"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tc.find_neighbors(obj, reduction="apca", dims=range(3), assay="ADT")


def test_the_neighbor_takes_it_too(obj):
    tc.find_neighbors(obj, reduction="apca", dims=range(3), return_neighbor=True)
    assert list(obj.neighbors) == ["ADT.nn"]


def test_find_clusters_default_graph_is_the_active_assays(obj):
    tc.find_neighbors(obj, reduction="apca", dims=range(3))
    with pytest.raises(KeyError, match="Graph 'RNA_snn' not found"):
        tc.find_clusters(obj)                       # Seurat stops here too
    tc.find_clusters(obj, graph_name="ADT_snn")
    assert "ADT_snn_res.0.8" in obj.meta_data.columns
    tc.find_neighbors(obj, dims=range(5))
    tc.find_clusters(obj)                           # the usual RNA workflow is as it was
    assert "RNA_snn_res.0.8" in obj.meta_data.columns


def test_a_reduction_with_no_assay_falls_back(obj):
    pca = obj.reductions["pca"]
    obj.reductions["bare"] = tc.DimReduc(cell_embeddings=pca.cell_embeddings,
                                         cell_names=pca.cells(), key="bare_")
    tc.find_neighbors(obj, reduction="bare", dims=range(3), assay="ADT")
    assert list(obj.graphs) == ["ADT_nn", "ADT_snn"]
    obj.graphs.clear()
    tc.find_neighbors(obj, reduction="bare", dims=range(3))
    assert list(obj.graphs) == ["RNA_nn", "RNA_snn"]
