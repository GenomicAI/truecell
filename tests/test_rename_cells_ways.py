"""rename_cells: Seurat's other ways to rename, the generics, and no shared data (#240).

The expected names are SeuratObject 5.4.0's on a four-cell object (c1 to c4),
with an ``FOV`` of centroids and segmentations over the same cells.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell import generics
from truecell.assay5 import create_assay5_object
from truecell.lazy import open_lazy_matrix, write_lazy_matrix
from truecell.neighbor import Neighbor
from truecell.spatial.centroids import Centroids
from truecell.spatial.fov import FOV
from truecell.spatial.molecules import Molecules
from truecell.spatial.segmentation import Segmentation
from truecell.spatial.visium import ScaleFactors, VisiumV2

CELLS = ["c1", "c2", "c3", "c4"]
COUNTS = np.array([[4, 1, 0, 7],
                   [0, 5, 3, 1],
                   [6, 2, 3, 2]], dtype=float)


def _object(use_v5=True):
    return tc.create_truecell_object(sp.csc_matrix(COUNTS), feature_names=["g1", "g2", "g3"],
                                     cell_names=CELLS, use_v5=use_v5)


def _centroids():
    return Centroids(pd.DataFrame({"x": [1.0, 2, 3, 4], "y": [1.0, 3, 2, 4], "cell": CELLS}))


def _segmentation():
    return Segmentation(pd.DataFrame({
        "x": np.tile([0.0, 1, 1, 0], 4) + np.repeat(np.arange(4.0), 4),
        "y": np.tile([0.0, 0, 1, 1], 4), "cell": np.repeat(CELLS, 4)}))


def _fov():
    molecules = Molecules(pd.DataFrame({"x": [1.0, 2], "y": [1.0, 2], "gene": ["g1", "g2"]}))
    return FOV(boundaries={"centroids": _centroids(), "segmentation": _segmentation()},
               molecules={"m": molecules}, assay="RNA", misc={"note": ["a"]})


# ---------------------------------------------------------------------------
# add.cell.id, and a named new.names
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("prefix,want", [
    ("P", ["P_c1", "P_c2", "P_c3", "P_c4"]),   # RenameCells(o, add.cell.id = "P")
    (1, ["1_c1", "1_c2", "1_c3", "1_c4"]),     # add.cell.id = 1
    ("", ["_c1", "_c2", "_c3", "_c4"]),        # add.cell.id = ""
])
def test_add_cell_id_prefixes_every_name(prefix, want):
    obj = _object()
    obj.images["im"] = _fov()
    for new in (obj.rename_cells(add_cell_id=prefix),
                generics.rename_cells(obj, add_cell_id=prefix)):
        assert new.cell_names() == want
        assert new.assays["RNA"].cells("counts") == want
        assert new.images["im"].cells() == want
        assert list(new.meta_data.index) == want


@pytest.mark.parametrize("mapping,want", [
    # RenameCells(o, new.names = c(c1 = "first", c3 = "third"))
    ({"c1": "first", "c3": "third"}, ["first", "c2", "third", "c4"]),
    # c(c4 = "d", c1 = "a", c3 = "c", c2 = "b"): by name, whatever the order
    ({"c4": "d", "c1": "a", "c3": "c", "c2": "b"}, ["a", "b", "c", "d"]),
    ({"c1": "c2", "c2": "c1"}, ["c2", "c1", "c3", "c4"]),
    ({}, CELLS),
])
def test_a_mapping_renames_only_the_cells_it_names(mapping, want):
    obj = _object()
    new = obj.rename_cells(mapping)
    assert new.cell_names() == want
    np.testing.assert_array_equal(new.assays["RNA"].layers["counts"].toarray(), COUNTS)
    assert generics.rename_cells(obj, mapping).cell_names() == want
    assert generics.rename_cells(obj.assays["RNA"], mapping).cells("counts") == want
    assert obj.cell_names() == CELLS


def test_what_seurat_refuses_is_refused():
    obj = _object()
    with pytest.raises(ValueError, match="only one of"):
        obj.rename_cells(CELLS, add_cell_id="P")
    with pytest.raises(ValueError, match="one of new_names and add_cell_id"):
        obj.rename_cells()
    # "The following cells are not present in `object`"
    with pytest.raises(ValueError, match=r"1 cell\(s\) not present \(zz\)"):
        obj.rename_cells({"c1": "first", "zz": "x"})
    # "duplicate 'row.names' are not allowed"
    with pytest.raises(ValueError, match=r"repeats 1 name\(s\) \(c2\)"):
        obj.rename_cells({"c1": "c2"})
    # "missing values in 'row.names' are not allowed"
    with pytest.raises(ValueError, match="1 missing name"):
        obj.rename_cells({"c1": None})
    with pytest.raises(ValueError, match="has 2 names"):
        obj.rename_cells(["a", "b"])
    with pytest.raises(TypeError, match="one prefix"):
        obj.rename_cells(add_cell_id=["A", "B"])


def test_names_for_the_active_assays_cells():
    # R: p[["PRT"]] holds c2 and c3 and is the default assay;
    # RenameCells(p, new.names = c("x", "y")) gives c1 x y c4.
    obj = _object()
    obj.assays["PRT"] = create_assay5_object(
        sp.csc_matrix(COUNTS[:, 1:3]), feature_names=["p1", "p2", "p3"], cell_names=["c2", "c3"])
    obj.active_assay = "PRT"
    new = obj.rename_cells(["x", "y"])
    assert new.cell_names() == ["c1", "x", "y", "c4"]
    assert new.assays["PRT"].cells() == ["x", "y"]
    assert new.assays["RNA"].cells("counts") == ["c1", "x", "y", "c4"]


# ---------------------------------------------------------------------------
# The generic
# ---------------------------------------------------------------------------

def _visium():
    return VisiumV2(boundaries={"centroids": _centroids()}, image=np.zeros((4, 4, 3)),
                    scale_factors=ScaleFactors(1.0, 1.0, 0.5, 0.25), misc={"note": ["a"]})


@pytest.mark.parametrize("make", [
    lambda: _object().assays["RNA"], lambda: _object(use_v5=False).assays["RNA"],
    _centroids, _segmentation, _fov, _visium,
], ids=["Assay5", "Assay", "Centroids", "Segmentation", "FOV", "VisiumV2"])
def test_the_generic_renames_assays_and_images(make):
    part = make()
    new = generics.rename_cells(part, ["a", "b", "c", "d"])
    assert type(new) is type(part)
    assert new.cells() == ["a", "b", "c", "d"]
    assert part.cells() == CELLS


@pytest.mark.parametrize("make", [
    lambda: _object().assays["RNA"], lambda: _object(use_v5=False).assays["RNA"],
    lambda: _full(True).reductions["pca"], _centroids, _segmentation, _fov, _visium,
], ids=["Assay5", "Assay", "DimReduc", "Centroids", "Segmentation", "FOV", "VisiumV2"])
def test_a_mapping_renames_a_part_of_an_object(make):
    """The dict's keys were taken as the new names, so a full mapping renamed nothing."""
    part = make()
    old = list(part.cells())
    every = generics.rename_cells(part, {c: f"new_{c}" for c in old})
    assert every.cells() == [f"new_{c}" for c in old]
    some = generics.rename_cells(part, {old[1]: "x"})
    assert some.cells() == [old[0], "x", *old[2:]]
    with pytest.raises(ValueError, match="not present"):
        generics.rename_cells(part, {"no_such_cell": "x"})
    with pytest.raises(ValueError, match="number of cells"):
        generics.rename_cells(part, ["x"])


@pytest.mark.parametrize("new,want", [
    (["a", "a", "b", "a"], ["a", "a.1", "b", "a.2"]),
    (["a", "a.1", "a", "b"], ["a", "a.1", "a.2", "b"]),
])
@pytest.mark.parametrize("make", [_centroids, _segmentation, _fov, _visium])
def test_an_image_makes_repeated_names_unique(make, new, want):
    # R: Cells(RenameCells(fov, new.names = c("a", "a", "b", "a")))
    renamed = generics.rename_cells(make(), new)
    assert renamed.cells() == want
    for boundary in getattr(renamed, "boundaries", {}).values():
        assert boundary.cells() == want


# ---------------------------------------------------------------------------
# Nothing shared
# ---------------------------------------------------------------------------

def _parts(x, path="", seen=None):
    """Every object under ``x`` that can be changed in place, with where it is."""
    seen = {} if seen is None else seen
    if x is None or isinstance(x, (str, bytes, int, float, bool, tuple, frozenset, type,
                                   np.generic, pd.Index, np.dtype)) or callable(x):
        if not isinstance(x, tuple):
            return seen
    elif id(x) in seen:
        return seen
    else:
        seen[id(x)] = (path, x)
    if isinstance(x, dict):
        for k, v in x.items():
            _parts(v, f"{path}[{k!r}]", seen)
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            _parts(v, f"{path}[{i}]", seen)
    elif sp.issparse(x):
        _parts(x.data, f"{path}.data", seen)
    elif not isinstance(x, (np.ndarray, pd.DataFrame, pd.Series, pd.Categorical)):
        names = list(getattr(x, "__dict__", {}))
        for cls in type(x).__mro__:
            names += [s for s in getattr(cls, "__slots__", ()) if s != "__weakref__"]
        for name in names:
            if name in vars(type(x)) and isinstance(vars(type(x))[name], property):
                continue
            _parts(getattr(x, name, None), f"{path}.{name}", seen)
    return seen


def _shared(a, b):
    """Where ``a`` and ``b`` hold the same mutable object or the same memory."""
    a, b = _parts(a), _parts(b)
    same = [a[i][0] for i in a if i in b
            and type(a[i][1]).__module__ not in ("packaging.version", "datetime")]
    arrays = [[(p, x) for p, x in part.values() if isinstance(x, np.ndarray) and x.size]
              for part in (a, b)]
    return same + [p for p, x in arrays[0] for _, y in arrays[1] if np.shares_memory(x, y)]


def _full(use_v5):
    rng = np.random.default_rng(0)
    cells = [f"c{i}" for i in range(80)]
    obj = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(3, (60, 80)).astype(float)),
        feature_names=[f"g{i}" for i in range(60)], cell_names=cells, use_v5=use_v5)
    tc.normalize_data(obj)
    tc.find_variable_features(obj, nfeatures=40)
    tc.scale_data(obj)
    tc.run_pca(obj, n_pcs=10)
    tc.jack_straw(obj, dims=2, num_replicate=2)
    tc.find_neighbors(obj, dims=range(5))
    obj.neighbors["nn"] = Neighbor(np.zeros((80, 2), int), np.zeros((80, 2)), cells,
                                   alg_info={"metric": ["euclidean"]})
    obj.images["im"] = VisiumV2(
        boundaries={"centroids": Centroids(pd.DataFrame(
            {"x": np.arange(80.0), "y": np.arange(80.0), "cell": cells}))},
        molecules={"m": Molecules(pd.DataFrame({"x": [1.0], "y": [1.0], "gene": ["g1"]}))},
        image=np.zeros((4, 4, 3)), scale_factors=ScaleFactors(1.0, 1.0, 0.5, 0.25),
        misc={"note": ["a"]})
    obj.misc["nested"] = {"cutoffs": {"h1": [1, 2]}, "table": pd.DataFrame({"a": [1]})}
    obj.tools["run"] = {"result": [np.arange(3)]}
    obj.assays["RNA"].misc["nested"] = {"x": [1]}
    obj.reductions["pca"].misc["nested"] = {"x": [1]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tc.sctransform(obj, n_features=20, verbose=False)
    return obj


@pytest.mark.parametrize("use_v5", [True, False])
def test_the_renamed_object_shares_nothing_with_its_input(use_v5):
    obj = _full(use_v5)
    new = obj.rename_cells(add_cell_id="P")
    assert _shared(obj, new) == []
    # The walk reaches the parts the issue names.
    paths = " ".join(p for p, _ in _parts(obj).values())
    for part in ("._matrix.data", "['feature_attributes']", ".jackstraw", "['cutoffs']",
                 ".tools['run']", ".image"):
        assert part in paths


def test_an_edit_of_the_copy_stays_there():
    obj = _full(True)
    new = obj.rename_cells(add_cell_id="P")
    graph = next(iter(obj.graphs))
    before = obj.graphs[graph]._matrix.toarray()
    new.graphs[graph]._matrix.data[:] = 9
    new.misc["nested"]["cutoffs"]["h1"].append(3)
    tc.score_jackstraw(new, dims=2)
    np.testing.assert_array_equal(obj.graphs[graph]._matrix.toarray(), before)
    assert obj.misc["nested"]["cutoffs"]["h1"] == [1, 2]
    assert obj.reductions["pca"].jackstraw.overall_p_values is None


def test_what_cannot_be_copied_is_shared(tmp_path):
    """A layer on disk is not read into memory, nor a search index lost."""
    obj = _object()
    write_lazy_matrix(sp.csc_matrix(COUNTS), tmp_path / "m")
    lazy = open_lazy_matrix(tmp_path / "m")
    obj.assays["RNA"].set_layer_data("counts", lazy)
    obj.neighbors["nn"] = Neighbor(np.zeros((4, 1), int), np.zeros((4, 1)), CELLS,
                                   alg_idx=(index := object()))
    with open(tmp_path / "f", "w") as handle:
        obj.misc["open"] = {"file": handle, "list": [1]}
        new = obj.rename_cells(add_cell_id="P")
        assert new.misc["open"]["file"] is handle
    assert new.misc["open"]["list"] is not obj.misc["open"]["list"]
    assert new.assays["RNA"].layers["counts"] is lazy
    assert new.neighbors["nn"].alg_idx is index


def test_a_series_renames_the_cells_it_names():
    """It was read by position, so each cell got another's name."""
    obj, names = _object(), pd.Series({"c4": "z", "c1": "w"})
    new = obj.rename_cells(names)
    assert new.cell_names() == new.get_assay().cells() == ["w", "c2", "c3", "z"]
    assert obj.get_assay().rename_cells(names).cells() == ["w", "c2", "c3", "z"]
    assert obj.rename_cells(pd.Series(list("wxyz"))).cell_names() == list("wxyz")   # without names


def test_a_neighbor_takes_a_mapping():
    """It gave the mapping's keys, the old names, in the mapping's order."""
    nn = Neighbor(np.zeros((4, 1), int), np.zeros((4, 1)), CELLS)
    assert nn.rename_cells({"c3": "x", "c1": "y"}).cells() == ["y", "c2", "x", "c4"]
    assert generics.rename_cells(nn, {"c2": "z"}).cells() == ["c1", "z", "c3", "c4"]
    with pytest.raises(ValueError, match="not present"):
        nn.rename_cells({"zz": "x"})
