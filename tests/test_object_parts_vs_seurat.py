"""The helpers that read, set or pick a part of an object, the spatial containers and Leiden,
against Seurat 6.0.1.

The numbers come from tests/data/make_object_parts_r_reference.R. The object has 90 cells,
identities named "10", "2" and "B cell", an identity of one cell and cells without a label.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell import generics
from truecell.dimreduc import DimReduc
from truecell.graph import Graph
from truecell.logmap import LogMap
from truecell.spatial.visium import ScaleFactors, read_scale_factors

DATA = Path(__file__).parent / "data"
R = json.loads((DATA / "object_parts_r_reference.json").read_text())
N, G = len(R["group"]), len(R["counts"])
CELLS = [f"c{i:02d}" for i in range(1, N + 1)]
GENES = [f"g{i:02d}" for i in range(1, G + 1)]


def _shared_genes():
    """The graph the R script gives its object: how many of ten genes two cells both have."""
    high = np.array(R["counts"])[30:40] > 8
    return sp.csc_matrix((high.T.astype(float) @ high) / 10)


@pytest.fixture
def obj():
    o = tc.create_truecell_object(sp.csc_matrix(np.array(R["counts"], float)),
                                  feature_names=GENES, cell_names=CELLS)
    for name in ("group", "labelled", "score", "sample"):
        o.meta_data[name] = R[name]
    tc.normalize_data(o)
    tc.scale_data(o, features=GENES[2:30])
    o.reductions["pca"] = DimReduc(
        cell_embeddings=np.array(R["pca"]), feature_loadings=np.array(R["load"]),
        cell_names=CELLS, feature_names=GENES[4:24], stdev=np.array([3.0, 2, 1]), key="PC_",
        assay_used="RNA")
    o.graphs["RNA_snn"] = Graph(matrix=_shared_genes(), cell_names=CELLS, assay_used="RNA")
    o.idents = o.meta_data["group"]
    return o


# ---- identities ----------------------------------------------------------------------------

def _values(o):
    return [None if pd.isna(v) else str(v) for v in o.idents]


def _levels(o):
    return [str(c) for c in pd.Series(o.idents).cat.categories]


def test_idents(obj):
    r = R["identities"]
    assert _values(obj) == r["start"]["cells"]
    assert _levels(obj) == r["start"]["levels"]
    assert obj.get_assay() is obj.assays["RNA"]
    obj.set_ident(CELLS[1:3], "new")
    assert _values(obj) == r["some"]["cells"]
    assert sorted(_levels(obj)) == sorted(r["some"]["levels"])      # Seurat puts "new" first
    obj.idents = obj.meta_data["labelled"]
    assert _values(obj) == r["missing"]["cells"]
    obj.idents = np.tile([3, 20, 1], 30)
    assert _values(obj) == r["numbers"]["cells"]
    assert _levels(obj) == ["1", "3", "20"]                         # Seurat: as they appear
    assert r["numbers"]["levels"] == ["3", "20", "1"]


def test_levels_of_idents(obj):
    r = R["identities"]
    part = obj.subset(idents=["2", "a"])
    part.idents = pd.Series(part.idents).cat.remove_unused_categories()
    assert _values(part) == r["dropped"]["cells"]
    assert _levels(part) == r["dropped"]["levels"]
    order = r["relevelled"]["levels"]
    obj.idents = pd.Series(obj.idents).cat.reorder_categories(order)
    assert (_values(obj), _levels(obj)) == (r["relevelled"]["cells"], order)


@pytest.mark.parametrize("case,var,options", [
    ("reordered", "score", {}), ("reordered_gene", "g32", {}), ("reordered_dim", "PC_1", {}),
    ("reordered_max", "score", dict(afxn=np.max))])
def test_reorder_ident(obj, case, var, options):
    out = obj.reorder_ident(var, **options)
    assert _levels(out) == R["identities"][case]["levels"]
    assert _values(out) == R["identities"][case]["cells"]


def test_which_cells(obj):
    r = R["picked"]
    assert obj.which_cells(ident=["2", "10"]) == r["two"]
    assert obj.which_cells(cells=["c09", "c03"]) == r["order"]
    assert obj.which_cells(ident="2", cells=["c09", "c02", "c06", "c03"]) == r["both"]
    assert "zz" in r["unknown"]
    with pytest.raises(KeyError, match="zz"):
        obj.which_cells(ident=["2", "zz"])


# ---- parts of an object ----------------------------------------------------------------------

def test_subset_and_getitem(obj):
    r = R["subsets"]
    assert obj.subset(cells=["c09", "c03"]).cell_names() == r["cells"]
    assert obj.subset(features=["g07", "g03"]).feature_names() == r["genes"]
    part = obj.__getitem__((["c09", "c03"], ["g07", "g03"]))           # obj[cells, features]
    assert [part.feature_names(), part.cell_names()] == r["bracket"]
    assert len(part) == 2 and len(part.get_assay().features()) == 2
    two = obj.subset(idents=["2", "10"])
    assert sorted(_levels(two)) == sorted(r["levels"])
    np.testing.assert_allclose(two.embeddings("pca")[:3], r["embeddings"]["values"])
    assert list(two.reductions["pca"].cells())[:3] == r["embeddings"]["rows"]
    genes = obj.subset(features=["g07", "g03", "g06"]).reductions["pca"]
    assert list(genes.features()) == r["loadings"]


def test_rename_cells(obj):
    r = R["renamed"]
    added = obj.rename_cells(add_cell_id="x")
    assert added.cell_names() == r["add"]
    assert list(added.reductions["pca"].cells()) == r["reduction"]
    new = obj.rename_cells([f"n{i}" for i in range(1, N + 1)])
    assert new.cell_names() == r["new"]
    assert new.graphs["RNA_snn"].cells() == r["graph"]
    assert "duplicate" in r["repeated"].lower() or "unique" in r["repeated"].lower()
    with pytest.raises(ValueError):
        obj.rename_cells(["n"] * N)


def test_names_and_keys(obj):
    """An assay and a reduction have their key from ``KeyMixin``."""
    r = R["layers"]
    assert obj.assay_names() + list(obj.graphs) + list(obj.reductions) == r["names"]
    assert [generics.key(obj.assays["RNA"]), generics.key(obj.reductions["pca"])] == r["keys"]
    assert obj.default_assay == "RNA"
    column = pd.Series(np.arange(N), index=CELLS[::-1])
    obj.add_meta_data(column, "back")
    assert obj.meta_data["back"].tolist() == list(range(N))[::-1]


def test_as_graph(obj):
    graph = tc.as_graph(_shared_genes(), cell_names=CELLS, assay_used="RNA")
    r = R["graph"]
    assert (graph.cells(), graph.default_assay()) == (r["cells"], r["assay"])
    np.testing.assert_allclose(graph.toarray()[:5, :8], r["corner"])
    assert float(graph.sum()) == pytest.approx(r["sum"])


# ---- layers ------------------------------------------------------------------------------------

def test_layers_list_and_join_layers(obj):
    r, assay = R["layers"], obj.get_assay()
    assert sorted(assay.layers_list()) == sorted(r["whole"])
    halves = assay.split_layers(obj.meta_data["sample"])
    assert sorted(halves.layers_list()) == r["halves"]
    assert sorted(halves.layers_list("counts")) == sorted(r["counts"])
    assert halves.cells("counts.s1") == r["half_cells"]
    assert generics.cells(halves) == r["all_cells"]
    joined = halves.join_layers()
    assert sorted(joined.layers_list()) == r["joined"]
    assert r["joined_same"]
    back = pd.DataFrame(joined.layer_data("counts").toarray(), joined.features(), joined.cells())
    np.testing.assert_array_equal(back.loc[GENES, CELLS], np.array(R["counts"]))


def test_layer_data(obj):
    r, assay = R["layers"], obj.get_assay()
    assert generics.features(assay) == r["all_features"]
    assert generics.features(assay, "scale.data") == r["scaled"]
    # truecell gives the names in the order asked, Seurat in the assay's.
    small = assay.layer_data("data", cells=r["small"]["cols"], features=r["small"]["rows"])
    np.testing.assert_allclose(small.toarray(), r["small"]["values"], rtol=1e-10)
    turned = assay.layer_data("data", cells=r["small"]["cols"][::-1], features=r["small"]["rows"])
    np.testing.assert_allclose(turned.toarray()[:, ::-1], r["small"]["values"], rtol=1e-10)


def test_set_layer_data(obj):
    r, assay = R["layers"], obj.get_assay()
    part = assay.layer_data("data")[4:9][:, 2:20]
    assay.set_layer_data("part", part, feature_names=GENES[4:9], cell_names=CELLS[2:20])
    assert sorted(assay.layers_list()) == sorted(r["with_part"])
    assert [assay.features("part"), assay.cells("part")] == r["part"]
    np.testing.assert_array_equal(assay.layer_data("part").toarray(), part.toarray())


def test_default_layer_and_cast_assay(obj):
    r, assay = R["layers"], obj.get_assay()
    assert assay.default_layer == r["default"]
    generics.set_default_layer(assay, "data")
    assert assay.default_layer == r["default_set"]
    dense = assay.cast_assay(to_sparse=False)
    assert r["dense"] == ["matrix", "dgCMatrix"]
    assert isinstance(dense.layer_data("counts"), np.ndarray)
    assert sp.issparse(assay.layer_data("counts"))
    np.testing.assert_array_equal(dense.layer_data("counts"), R["counts"])


@pytest.mark.parametrize("version", [tc.create_assay5_object, tc.create_assay_object])
def test_variable_features(version):
    assay = version(counts=sp.csc_matrix(np.array(R["counts"], float)), feature_names=GENES,
                    cell_names=CELLS)
    assay.variable_features = ["g09", "g02"]
    assert assay.variable_features == R["layers"]["variable"]
    # Seurat leaves an unknown name out, and stops when there is no other.
    with pytest.warns(UserWarning, match="left out: zz") as caught:
        assay.variable_features = ["g09", "zz", "g02"]
    assert assay.variable_features == R["layers"]["variable"]
    assert caught[0].filename == __file__
    with pytest.raises(ValueError, match="zz"):
        assay.variable_features = ["zz"]
    assert assay.variable_features == R["layers"]["variable"]
    assay.variable_features = []
    assert assay.variable_features == []


@pytest.mark.parametrize("case,options", [
    ("plain", {}), ("counts", dict(layers="counts")),
    ("kept", dict(dimreducs="pca", graphs="RNA_snn")), ("genes", dict(features=["g07", "g03"]))])
def test_diet_truecell(obj, case, options):
    slim, r = tc.diet_truecell(obj, **options), R["diets"][case]
    assert sorted(slim.get_assay().layers_list()) == sorted(r["layers"])
    assert list(slim.reductions) == r["reductions"]
    assert list(slim.graphs) == r["graphs"]
    assert [len(slim.feature_names()), len(slim)] == r["size"]


@pytest.mark.parametrize("kind", [np.asarray, sp.csc_matrix, sp.csr_array])
def test_is_matrix_empty(kind):
    shapes = dict(none=np.zeros((0, 0)), missing=np.array([[np.nan]]), no_columns=np.zeros((2, 0)),
                  no_rows=np.zeros((0, 2)), zeros=np.zeros((2, 2)), one=np.zeros((1, 1)))
    for name, matrix in shapes.items():
        assert generics.is_matrix_empty(kind(matrix)) is R["empty"][name], name


def test_logmap():
    names = [f"v{i}" for i in range(1, 6)]
    m = LogMap({"a": np.isin(names, ["v4", "v2"]), "b": np.isin(names, ["v1", "v2"])})
    r = R["logmap"]
    assert list(np.array(names)[m["a"]]) == r["a"]
    assert list(np.array(names)[m["b"]]) == r["b"]
    assert list(np.array(names)[m["a"] & m["b"]]) == [r["both"]]


def test_set_quantile():
    from truecell.plotting import _set_quantile

    r = R["cutoffs"]
    values = np.array(r["values"], float)
    assert _set_quantile("q10", values) == pytest.approx(r["q10"])
    assert _set_quantile("q90", values) == pytest.approx(r["q90"])
    assert _set_quantile(2.5, values) == r["number"]


# ---- spatial containers ------------------------------------------------------------------------

S = R["spatial"]
BOX = S["box"]["x"], S["box"]["y"]


def _table(records):
    return pd.DataFrame(records)


def _same_places(container, r):
    ours = container.get_tissue_coordinates()
    ours = ours.reset_index(names="cell") if "cell" not in ours else ours
    assert ours["cell"].tolist() == r["cell"]
    np.testing.assert_allclose(ours[["x", "y"]], np.c_[r["x"], r["y"]], rtol=1e-12)


def test_create_centroids():
    points = tc.create_centroids(_table(S["xy"]))
    assert (generics.radius(points), generics.theta(points) or 0) == \
        (pytest.approx(S["radius"], rel=1e-9), S["theta"])
    given = [tc.create_centroids(_table(S["xy"]), radius=2).radius(),
             tc.create_centroids(_table(S["xy"]), theta=45).theta()]
    assert given == S["given"]
    _same_places(points, S["centroid_places"])


def test_create_segmentation_and_as_centroids():
    shapes = tc.create_segmentation(_table(S["rings"]))
    # Seurat's outlines run the other way round.
    ours, r = shapes.get_tissue_coordinates(), S["outline"]
    assert ours["cell"].tolist() == r["cell"]
    theirs = pd.DataFrame({"x": r["x"], "y": r["y"], "cell": r["cell"]})
    theirs = pd.concat([own[::-1] for _, own in theirs.groupby("cell")])
    np.testing.assert_allclose(ours[["x", "y"]], theirs[["x", "y"]])
    _same_places(generics.as_centroids(shapes), S["centres"])


def _fov(records="xy", **options):
    return tc.create_fov(_table(S[records]), assay="RNA", **options)


def test_create_fov_and_its_parts():
    fov = _fov()
    fov.molecules["molecules"] = tc.create_molecules(_table(S["spots"]))
    assert list(fov.boundaries) == [S["boundaries"]]
    assert list(fov.molecules) == [S["molecules"]]
    assert fov.default_boundary() == S["default"]
    assert fov.molecules["molecules"].features() == S["feature_names"]
    assert fov.radius() is None and fov.theta() is None         # Radius(fov) is NULL: the
    assert fov["centroids"].radius() == pytest.approx(S["radius"])      # centroids have it
    fov.boundaries["segmentation"] = tc.create_segmentation(_table(S["rings"]))
    fov.set_default_boundary("segmentation")
    assert fov.default_boundary() == "segmentation"


def test_crop():
    """Seurat's ``Crop(coords = "tissue")``. Its default, ``"plot"``, takes the box with the
    axes swapped, as they are on its plots. A cell on the edge of the box is kept."""
    fov = _fov()
    fov.molecules["molecules"] = tc.create_molecules(_table(S["spots"]))
    part = fov.crop(*BOX)
    assert part.cells() == S["crop"] == ["c02", "c03", "c06", "c08"]
    assert S["crop_plot"] == fov.crop(*BOX[::-1]).cells() != S["crop"]
    kept = part.molecules["molecules"]._coords["gene"].value_counts()
    assert kept.to_dict() == dict(zip(S["crop_molecule_names"], S["crop_molecules"]))


def test_crop_of_outlines_keeps_whole_cells():
    """c03 and c05 have a corner in the box, c06 lies inside it. Known difference: c02
    crosses the box with no corner in it. Seurat keeps it, and truecell goes by corners."""
    part = _fov("rings", type_="segmentation").crop(*BOX)
    assert S["crop_outlines"] == ["c02", "c03", "c05", "c06"]
    assert part.cells() == ["c03", "c05", "c06"]
    counts = part.get_tissue_coordinates()
    cells = counts["cell"] if "cell" in counts else counts.index
    assert set(pd.Series(cells).value_counts()) == {5}      # the closed outline, not cut


def test_overlay():
    (x0, x1), (y0, y1) = BOX
    region = tc.create_segmentation(pd.DataFrame(
        {"x": [x0, x1, x1, x0], "y": [y0, y0, y1, y1], "cell": "r"}))
    assert _fov().overlay(region) == S["overlay"]
    inner = tc.create_fov(_table(S["xy"]).iloc[[1, 2, 4]], type_="centroids")
    assert _fov().overlay(inner) == S["overlay_box"]


def test_simplify():
    """As many corners as Seurat's, and none of the outline further away than ``tol``.
    Which corners is another matter: the ring is closed, and the two start apart."""
    ring = tc.create_segmentation(_table(S["round_one"]))
    ours = generics.simplify(ring, 0.1).get_tissue_coordinates()[["x", "y"]].to_numpy()
    assert len(ours) == len(S["simplified"]["x"])
    corners = {tuple(p) for p in ours.round(6)}
    assert corners <= {(p["x"], p["y"]) for p in S["round_one"]}
    for points in (ours, np.c_[S["simplified"]["x"], S["simplified"]["y"]]):
        a, b = points[:-1], points[1:]
        for p in _table(S["round_one"])[["x", "y"]].to_numpy():
            t = np.clip(((p - a) * (b - a)).sum(1) / ((b - a) ** 2).sum(1), 0, 1)
            assert np.hypot(*(a + t[:, None] * (b - a) - p).T).min() <= 0.1


def test_load_visium_image_and_scale_factors():
    """``Read10X_Image`` and ``Read10X_ScaleFactors`` on the same folder."""
    r = R["visium"]
    factors = read_scale_factors(DATA / "visium_h5" / "spatial")
    assert isinstance(factors, ScaleFactors)
    assert {k: getattr(factors, k) for k in r["factors"]} == r["factors"]
    slide = tc.load_visium(DATA / "visium_h5")
    image = slide.images[next(iter(slide.images))]
    picture = generics.get_image(image)
    assert list(picture.shape) == r["image"]
    np.testing.assert_allclose(picture[:3, :4, 0], r["corner"], atol=1e-7)
    assert float(np.sum(picture, dtype=float)) == pytest.approx(r["sum"], rel=1e-6)
    _same_places(image, r["spots"])
    assert 2 * image.radius() == r["radius"]                # Seurat has the diameter here


# ---- Leiden -------------------------------------------------------------------------------------

L = R["leiden"]


def _graph(weighted):
    n = len(L["block"])
    upper = sp.coo_matrix((L["weight"] if weighted else np.ones(len(L["weight"])),
                           (np.array(L["from"]) - 1, np.array(L["to"]) - 1)), (n, n))
    return sp.csc_matrix(upper + upper.T + sp.eye(n))


def _leiden(weighted, seed):
    n = len(L["block"])
    names = [f"l{i:03d}" for i in range(1, n + 1)]
    o = tc.create_truecell_object(sp.csc_matrix(np.ones((3, n))), cell_names=names,
                                  feature_names=["a", "b", "c"])
    o.graphs["g"] = Graph(matrix=_graph(weighted), cell_names=names, assay_used="RNA")
    tc.find_clusters(o, algorithm=4, resolution=1, graph_name="g", random_seed=seed)
    return [int(v) for v in o.meta_data["seurat_clusters"]]


def _same_groups(a, b):
    return len(set(zip(a, b))) == len(set(a)) == len(set(b))


@pytest.mark.parametrize("seed", range(1, 6))
def test_leiden(seed):
    """Seurat's default Leiden, ``leidenbase``, is not given the graph's weights, so it sees
    two halves here where the weights show four blocks. truecell uses the weights, as
    Seurat's ``leiden_method = "igraph"`` does, and as leidenbase does when given them."""
    pytest.importorskip("leidenalg")
    assert _same_groups(L["igraph"], L["block"])
    assert _same_groups(L["leidenbase_given_weights"], L["block"])
    assert L["leidenbase"] == L["leidenbase_no_weights"]
    assert len(set(L["leidenbase"])) == 2
    ours = _leiden(True, seed)
    assert _same_groups(ours, L["block"])
    assert (min(ours), min(L["leidenbase"])) == (0, 1)              # truecell counts from 0
    assert _same_groups(_leiden(False, seed), L["leidenbase"])
