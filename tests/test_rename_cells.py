"""rename_cells renames every part of the object (#188).

The assay-wide cell list was renamed but not the per-layer lists, so a later
`subset` found none of the new names and returned layers with zero cells.
Images kept the old names, the SCT models' cell tables too, and the identity
levels were re-sorted. Seurat 6.0.1's RenameCells renames everywhere, keeps the
levels' order and refuses repeated names ("duplicate 'row.names' are not
allowed"), checked in R on the transfer bundle.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.spatial.centroids import Centroids
from truecell.spatial.fov import FOV


def _toy(n_cells=300, n_genes=400, seed=0):
    """Counts with three planted cell types (A, B, C), 40 marker genes each."""
    rng = np.random.default_rng(seed)
    kind = np.arange(n_cells) % 3
    mean = np.random.default_rng(1).gamma(0.6, 1.2, n_genes) + 0.05
    mean = mean[:, None] * np.where(np.arange(n_genes)[:, None] // 40 == kind, 4.0, 1.0)
    obj = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(mean).astype(float)),
        feature_names=[f"g{i}" for i in range(n_genes)],
        cell_names=[f"c{i}" for i in range(n_cells)])
    obj.meta_data["type"] = np.array(["A", "B", "C"])[kind]
    obj.idents = pd.Categorical(obj.meta_data["type"], categories=["C", "A", "B"])
    return obj


def _standard(obj):
    tc.normalize_data(obj)
    tc.find_variable_features(obj, nfeatures=200)
    tc.scale_data(obj)
    tc.run_pca(obj, n_pcs=20)
    tc.find_neighbors(obj, dims=range(10))
    return obj


def _dense(m):
    return np.asarray(m.todense() if sp.issparse(m) else m)


def _prefixed(obj, prefix="s1_"):
    return obj.rename_cells([f"{prefix}{c}" for c in obj.cell_names()])


def test_rename_then_subset_keeps_every_layer():
    """The issue's reproduction: each layer of the subset holds the 10 cells,
    with the values they had before the rename."""
    obj = _standard(_toy())
    new = _prefixed(obj)
    keep = obj.cell_names()[5:15]
    small = new.subset(cells=[f"s1_{c}" for c in keep])
    reference = obj.subset(cells=keep)
    assay, ref = small.get_assay(), reference.get_assay()
    assert set(assay.layers) == set(ref.layers)
    for layer in assay.layers:
        np.testing.assert_array_equal(_dense(assay.layer_data(layer)), _dense(ref.layer_data(layer)))
        assert assay.cells(layer) == [f"s1_{c}" for c in ref.cells(layer)]
    np.testing.assert_array_equal(small.reductions["pca"].cell_embeddings,
                                  reference.reductions["pca"].cell_embeddings)


def test_the_identity_levels_keep_their_order():
    obj = _toy()
    new = _prefixed(obj)
    assert list(new.idents.categories) == ["C", "A", "B"]
    assert list(new.idents) == list(obj.idents)


def test_graphs_neighbours_and_reductions_take_the_new_names():
    obj = _standard(_toy())
    new = _prefixed(obj)
    names = new.cell_names()
    assert all(c.startswith("s1_") for c in names)
    for g in new.graphs.values():
        assert g._cell_names == names
    for n in new.neighbors.values():
        assert n.cell_names == names
    for r in new.reductions.values():
        assert r.cells() == names


def test_repeated_names_are_refused():
    obj = _toy()
    with pytest.raises(ValueError, match="repeats 1 name"):
        obj.rename_cells(["x"] * 2 + obj.cell_names()[2:])


def test_an_image_takes_the_new_names():
    obj = _toy()
    cells = obj.cell_names()
    coords = pd.DataFrame({"x": np.arange(len(cells), dtype=float),
                           "y": np.zeros(len(cells)), "cell": cells})
    obj.images["fov"] = FOV(boundaries={"centroids": Centroids(coords)}, assay="RNA")
    new = _prefixed(obj)
    assert new.images["fov"].cells() == new.cell_names()
    assert obj.images["fov"].cells() == cells                    # the input is untouched
    small = new.subset(cells=new.cell_names()[:7])
    assert small.images["fov"].cells() == new.cell_names()[:7]


def test_an_sct_assay_renames_its_models_cell_tables():
    obj = _toy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tc.sctransform(obj, n_features=50)
    new = _prefixed(obj)
    sct = new.get_assay("SCT")
    for model in sct.misc["SCTModel.list"].values():
        assert list(model["cell_attributes"].index) == new.cell_names()
    old_models = obj.get_assay("SCT").misc["SCTModel.list"]
    assert all(list(m["cell_attributes"].index) == obj.cell_names() for m in old_models.values())
    small = new.subset(cells=new.cell_names()[:20])
    small_sct = small.get_assay("SCT")
    for layer in small_sct.layers:
        assert _dense(small_sct.layer_data(layer)).shape[1] == 20
    for model in small_sct.misc["SCTModel.list"].values():
        assert len(model["cell_attributes"]) == 20


def test_split_layers_holding_some_cells_each_are_renamed():
    """After split_layers each layer holds one batch's cells; a rename must reach
    them all, and a subset across batches must keep each part's values."""
    obj = _toy()
    tc.normalize_data(obj)
    batch = list(np.where(np.arange(len(obj.cell_names())) % 2 == 0, "b1", "b2"))
    obj.assays["RNA"] = obj.get_assay().split_layers(batch, layer="counts")
    parts = [lay for lay in obj.get_assay().layers if lay.startswith("counts.")]
    assert len(parts) == 2
    new = _prefixed(obj)
    for lay in parts:
        assert new.get_assay().cells(lay) == [f"s1_{c}" for c in obj.get_assay().cells(lay)]
    keep = obj.cell_names()[:9]
    small, reference = new.subset(cells=[f"s1_{c}" for c in keep]), obj.subset(cells=keep)
    for lay in parts:
        np.testing.assert_array_equal(_dense(small.get_assay().layer_data(lay)),
                                      _dense(reference.get_assay().layer_data(lay)))
        assert _dense(small.get_assay().layer_data(lay)).shape[1] in (4, 5)


def test_every_boundary_of_an_fov_takes_the_new_names():
    """Seurat renames Cells(fov, boundary = NA): a segmentation holding cells
    the centroids do not is renamed too, and a subset keeps them."""
    from truecell.spatial.segmentation import Segmentation

    obj = _toy(n_cells=6, n_genes=60)
    cells = obj.cell_names()
    centroids = Centroids(pd.DataFrame({"x": np.arange(4.0), "y": np.zeros(4), "cell": cells[:4]}))
    ring = pd.DataFrame({"x": np.tile([0.0, 1.0, 1.0], 6) + np.repeat(np.arange(6.0), 3),
                         "y": np.tile([0.0, 0.0, 1.0], 6), "cell": np.repeat(cells, 3)})
    obj.images["fov"] = FOV(boundaries={"centroids": centroids, "segmentation": Segmentation(ring)},
                            assay="RNA")
    new = _prefixed(obj)
    fov = new.images["fov"]
    assert fov.boundaries["segmentation"].cells() == new.cell_names()
    assert fov.boundaries["centroids"].cells() == new.cell_names()[:4]
    assert new.subset(cells=new.cell_names()).images["fov"].boundaries["segmentation"].cells() \
        == new.cell_names()


def test_each_of_several_fovs_takes_the_new_names_of_its_cells():
    """A multi-FOV Xenium or CosMx object: each FOV holds some of the cells."""
    from truecell.spatial.fov import create_fovs

    obj = _toy(n_cells=12, n_genes=60)
    cells = obj.cell_names()
    obj.images = create_fovs(pd.DataFrame({"x": np.arange(12.0), "y": np.zeros(12), "cell": cells}),
                             fov=np.where(np.arange(12) < 5, "f1", "f2"))
    new = _prefixed(obj)
    assert new.images["f1"].cells() == new.cell_names()[:5]
    assert new.images["f2"].cells() == new.cell_names()[5:]
    small = new.subset(cells=["s1_c1", "s1_c7"])
    assert small.images["f1"].cells() == ["s1_c1"] and small.images["f2"].cells() == ["s1_c7"]


def test_an_assay_over_some_cells_in_another_order_is_renamed_by_name():
    from truecell.assay5 import Assay5

    obj = _toy(n_cells=30, n_genes=60)
    some = obj.cell_names()[::3][::-1]
    values = np.arange(5 * len(some), dtype=float).reshape(5, len(some))
    obj.assays["ADT"] = Assay5(layers={"counts": sp.csc_matrix(values)},
                               feature_names=[f"p{i}" for i in range(5)], cell_names=some)
    new = _prefixed(obj)
    assert new.assays["ADT"].cells() == [f"s1_{c}" for c in some]
    np.testing.assert_array_equal(_dense(new.assays["ADT"].layer_data("counts")), values)


def test_names_that_reuse_old_ones_keep_each_cells_values():
    """Shifted names: cell i becomes old name i + 1. Main kept the shapes right
    and gave each name another cell's values."""
    obj = _toy(n_cells=30, n_genes=60)
    tc.normalize_data(obj)
    old = obj.cell_names()
    new = obj.rename_cells(old[1:] + old[:1])
    picked = new.subset(cells=[old[1], old[2]])          # the first two cells, renamed
    reference = obj.subset(cells=[old[0], old[1]])
    for layer in ("counts", "data"):
        np.testing.assert_array_equal(_dense(picked.get_assay().layer_data(layer)),
                                      _dense(reference.get_assay().layer_data(layer)))


def test_missing_names_are_refused_and_numbers_become_text():
    obj = _toy(n_cells=6, n_genes=60)
    with pytest.raises(ValueError, match="1 missing name"):
        obj.rename_cells([None, "b", "c", "d", "e", "f"])
    assert obj.rename_cells(list(range(6))).cell_names() == [str(i) for i in range(6)]


def test_a_reduction_and_a_graph_over_some_cells_are_renamed_by_name():
    """A sketch's reduction and graph hold only the sketched cells."""
    from truecell.dimreduc import DimReduc
    from truecell.graph import Graph

    obj = _toy(n_cells=30, n_genes=60)
    some = obj.cell_names()[::3][::-1]
    obj.reductions["sketch_pca"] = DimReduc(np.arange(2.0 * len(some)).reshape(len(some), 2),
                                            cell_names=some, key="SPC_")
    obj.graphs["sketch_snn"] = Graph(sp.identity(len(some), format="csc"), some)
    new = _prefixed(obj)
    assert new.reductions["sketch_pca"].cells() == [f"s1_{c}" for c in some]
    assert new.graphs["sketch_snn"]._cell_names == [f"s1_{c}" for c in some]
