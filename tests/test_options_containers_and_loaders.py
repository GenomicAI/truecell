"""Options of the containers, readers and loaders that no test used to set.

Each is set to something else than its default and checked by what it is for. An option that
is accepted and not used fails here.
"""
from __future__ import annotations

import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell import datasets
from truecell.dimreduc import DimReduc
from truecell.graph import Graph, as_graph
from truecell.io import read_10x_h5, read_mtx
from truecell.neighbor import Neighbor
from truecell.spatial.centroids import Centroids, create_centroids
from truecell.spatial.fov import FOV, create_fov
from truecell.spatial.molecules import Molecules, create_molecules
from truecell.spatial.segmentation import Segmentation, create_segmentation
from truecell.spatial.visium import ScaleFactors, VisiumV2

DATA = Path(__file__).parent / "data"
CELLS = ["a", "b", "c", "d"]
POINTS = pd.DataFrame({"x": [0.0, 3.0, 0.0, 9.0], "y": [0.0, 4.0, 1.0, 9.0], "cell": CELLS})


def _object(prefix="", assay="RNA", **kwargs):
    counts = sp.csc_matrix(np.arange(1.0, 13.0).reshape(3, 4))
    return tc.create_truecell_object(counts, feature_names=["g1", "g2", "g3"],
                                     cell_names=[prefix + c for c in CELLS], assay=assay, **kwargs)


# Graphs, neighbours, reductions ------------------------------------------------------

NEIGHBOURS = Neighbor(nn_idx=np.array([[0, 1], [1, 2], [2, 0]]),
                      nn_dist=np.array([[0.5, 2.0], [0.25, 3.0], [0.75, 4.0]]),
                      cell_names=["a", "b", "c"])
WEIGHTED = [[0.5, 2.0, 0.0], [0.0, 0.25, 3.0], [4.0, 0.0, 0.75]]


@pytest.mark.parametrize("convert", [as_graph, Neighbor.as_graph])
def test_as_graph_weighted(convert):
    np.testing.assert_array_equal(convert(NEIGHBOURS).toarray(), WEIGHTED)
    np.testing.assert_array_equal(convert(NEIGHBOURS, weighted=False).toarray(),
                                  np.array(WEIGHTED) > 0)


@pytest.mark.parametrize("source", [
    NEIGHBOURS, np.array(WEIGHTED), sp.csr_matrix(WEIGHTED),
    Graph(sp.csc_matrix(WEIGHTED), ["a", "b", "c"], assay_used="RNA")],
    ids=["neighbor", "array", "sparse", "graph"])
def test_as_graph_assay_used(source):
    """A Graph given as the source kept its own assay whatever `assay_used` said."""
    graph = as_graph(source, assay_used="ADT")
    assert graph.assay_used == "ADT"
    np.testing.assert_array_equal(graph.toarray(), WEIGHTED)
    if isinstance(source, Graph):
        assert source.assay_used == "RNA" and graph.cells() == source.cells()
        assert not np.shares_memory(graph.tocsc().data, source.tocsc().data)
        assert as_graph(source) is source


def test_as_graph_of_a_neighbor_checks_and_takes_the_assay():
    with pytest.raises(ValueError):
        as_graph(NEIGHBOURS, assay_used="")
    assert tc.generics.as_graph(NEIGHBOURS, assay_used="ADT").assay_used == "ADT"
    ones = tc.generics.as_graph(NEIGHBOURS, weighted=False).tocsc()
    assert set(ones.data) == {1.0} != set(tc.generics.as_graph(NEIGHBOURS).tocsc().data)


@pytest.mark.parametrize("source", [np.array(WEIGHTED), sp.csr_matrix(WEIGHTED)])
def test_as_graph_cell_names(source):
    assert as_graph(source, cell_names=["x", "y", "z"]).cells() == ["x", "y", "z"]


def test_a_global_reduction_survives_the_loss_of_its_assay():
    assert not DimReduc(np.zeros((4, 1)), CELLS, key="A_", assay_used="ADT").is_global()
    reduction = DimReduc(np.zeros((4, 1)), CELLS, key="B_", assay_used="ADT", global_=True)
    assert reduction.is_global()
    assert reduction.subset(["a", "b"]).is_global()


# Assays and objects ------------------------------------------------------------------

def test_v3_assay_layer_and_add_cell_ids():
    obj = _object(use_v5=False)
    tc.normalize_data(obj)
    assay = obj.get_assay()
    counts, data = assay.get_assay_data(layer="counts"), assay.get_assay_data()
    np.testing.assert_array_equal(counts.toarray(), np.arange(1.0, 13.0).reshape(3, 4))
    assert abs(counts - data).max() > 1
    merged = assay.merge(assay, add_cell_ids=["one", "two"])
    assert merged.cells() == [f"one_{c}" for c in CELLS] + [f"two_{c}" for c in CELLS]


def test_merge_project():
    parts = [_object("x"), _object("y")]
    assert parts[0].merge(parts[1], project="both").project_name == "both"
    assert parts[0].merge(parts[1]).project_name == "SeuratProject"


TABLE = pd.DataFrame({"m": [1.0, 2.0, 3.0]}, index=["g1", "g2", "g3"])
MATRIX = {"feature_names": list(TABLE.index), "cell_names": ["a", "b"]}


@pytest.mark.parametrize("make, options", [
    (FOV, {"molecules": {"m": 1}, "misc": {"a": 1}, "assay": "S", "key": "s_"}),
    (VisiumV2, {"molecules": {"m": 1}, "misc": {"a": 1}, "assay": "S", "key": "s_"}),
    (lambda **k: Neighbor(NEIGHBOURS.nn_idx, NEIGHBOURS.nn_dist, ["a", "b", "c"], **k),
     {"alg_info": {"metric": "cosine"}}),
    (lambda **k: tc.Assay5({"counts": sp.csc_matrix((3, 2))}, **MATRIX, **k),
     {"meta_data": TABLE, "misc": {"a": 1}}),
    (lambda **k: tc.Assay(counts=sp.csc_matrix((3, 2)), **MATRIX, **k),
     {"meta_features": TABLE, "misc": {"a": 1}}),
], ids=["fov", "visium", "neighbor", "assay5", "assay"])
def test_a_container_keeps_what_it_is_given(make, options):
    made = make(**options)
    for name, value in options.items():
        kept = getattr(made, name)
        assert kept.equals(value) if isinstance(value, pd.DataFrame) else kept == value


# Readers -----------------------------------------------------------------------------

@pytest.fixture()
def repeated(tmp_path):
    """A matrix whose first two genes share a name and whose barcodes all end in -1."""
    (tmp_path / "m.mtx").write_text(
        "%%MatrixMarket matrix coordinate integer general\n3 2 3\n1 1 5\n2 1 6\n3 2 7\n")
    (tmp_path / "genes.tsv").write_text("id1\tDup\nid2\tDup\nid3\tG3\n")
    (tmp_path / "cells.tsv").write_text("AAC-1\nGGT-1\n")
    return [tmp_path / name for name in ("m.mtx", "cells.tsv", "genes.tsv")]


def test_read_mtx_unique_features_and_strip_suffix(repeated):
    _, genes, cells = read_mtx(*repeated)
    assert (genes, cells) == (["Dup", "Dup.1", "G3"], ["AAC-1", "GGT-1"])
    _, genes, _ = read_mtx(*repeated, unique_features=False)
    assert genes == ["Dup", "Dup", "G3"]
    _, _, cells = read_mtx(*repeated, strip_suffix=True)
    assert cells == ["AAC", "GGT"]


def test_read_10x_h5_unique_features():
    pytest.importorskip("h5py")
    path = DATA / "readers" / "v3_gene_only.h5"
    made_unique, as_written = read_10x_h5(path)[1], read_10x_h5(path, unique_features=False)[1]
    assert len(set(as_written)) < len(as_written)
    assert len(set(made_unique)) == len(made_unique)


# Datasets ----------------------------------------------------------------------------

@pytest.fixture()
def fetched(monkeypatch):
    """The files the loaders ask for; nothing is downloaded."""
    asked = []
    monkeypatch.setattr(datasets, "_download_10x", lambda urls, base, **k: asked.append(base))
    for name in ("_download_file", "_download_and_extract"):
        monkeypatch.setattr(datasets, name, lambda url, dest, **k: asked.append(Path(dest)))
    return asked


@pytest.mark.parametrize("load, folder", [
    (datasets.pbmc3k, datasets._PBMC3K_DIR), (datasets.pbmc8k, datasets._PBMC8K_DIR)])
def test_pbmc_force_download(load, folder, tmp_path, fetched):
    shutil.copytree(DATA / "readers" / "mex_v2", tmp_path / folder)
    load(data_dir=str(tmp_path))
    assert fetched == []
    load(data_dir=str(tmp_path), force_download=True)
    assert fetched == [tmp_path]


@pytest.mark.parametrize("load, present", [
    (datasets.visium_mouse_brain, ["spatial/x", "filtered_feature_bc_matrix/x"]),
    (datasets.xenium_mouse_brain, ["cell_feature_matrix/matrix.mtx.gz", "cells.csv.gz"])])
def test_spatial_bundles_data_dir_and_force_download(load, present, tmp_path, fetched):
    for name in present:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).touch()
    assert load(data_dir=str(tmp_path)) == tmp_path
    assert fetched == []
    assert load(data_dir=str(tmp_path), force_download=True) == tmp_path
    assert len(fetched) == 2 and all(tmp_path in (p, p.parent) for p in fetched)


@pytest.mark.parametrize("load, files", [
    (datasets.cbmc_citeseq, {datasets._CBMC_RNA: ",", datasets._CBMC_ADT: ","}),
    (datasets.pbmc_hashing, {"GSM2895282_Hashtag-RNA.umi.txt.gz": "\t",
                             "GSM2895283_Hashtag-HTO-count.csv.gz": ","}),
    (datasets.thp1_eccite, {"GSM4633614_ECCITE_cDNA_counts.tsv.gz": "\t",
                            "GSM4633615_ECCITE_ADT_counts.tsv.gz": "\t",
                            "GSE153056_ECCITE_metadata.tsv.gz": "\t"})])
def test_table_datasets_data_dir_and_force_download(load, files, tmp_path, fetched):
    table = pd.DataFrame([[1, 2], [3, 4]], index=["HUMAN_A", "HUMAN_B"], columns=["c1", "c2"])
    for name, sep in files.items():
        (table.T if "metadata" in name else table).to_csv(tmp_path / name, sep=sep)
    matrix, genes = load(data_dir=str(tmp_path))[:2]
    assert fetched == []
    np.testing.assert_array_equal(matrix.toarray(), table)
    assert [g.removeprefix("HUMAN_") for g in genes] == ["A", "B"]
    load(data_dir=str(tmp_path), force_download=True)
    assert sorted(fetched) == sorted(tmp_path / name for name in files)


def test_cbmc_species_prefix(tmp_path, fetched):
    table = pd.DataFrame([[1, 2], [3, 4]], index=["HUMAN_A", "MOUSE_b"], columns=["c1", "c2"])
    for name in (datasets._CBMC_RNA, datasets._CBMC_ADT):
        table.to_csv(tmp_path / name)
    matrix, genes, *_ = datasets.cbmc_citeseq(data_dir=str(tmp_path), species_prefix="MOUSE_")
    assert genes == ["b"] and matrix.toarray().tolist() == [[3, 4]]


def test_panc8_data_dir(tmp_path):
    shutil.copytree(DATA / "readers" / "mex_v2", tmp_path, dirs_exist_ok=True)
    cells = (tmp_path / "barcodes.tsv").read_text().splitlines()
    pd.DataFrame({"tech": "celseq"}, index=cells[::-1]).to_csv(tmp_path / "metadata.csv")
    assert list(datasets.panc8(data_dir=str(tmp_path))[3].index) == cells


# Images ------------------------------------------------------------------------------

@pytest.mark.parametrize("make, table", [
    (Centroids, POINTS), (create_centroids, POINTS),
    (Segmentation, POINTS), (create_segmentation, POINTS),
    (Molecules, POINTS.assign(gene="g")), (create_molecules, POINTS.assign(gene="g"))])
def test_assay_and_key_of_a_boundary(make, table):
    image = make(table, assay="Mine", key="mine_")
    for part in (image, image.subset(["a"]), image.rename_cells([c * 2 for c in image.cells()])):
        assert (part.assay, part.key) == ("Mine", "mine_")


@pytest.mark.parametrize("make", [
    Centroids, create_centroids,
    lambda table, **options: create_fov(table, **options)["centroids"]],
    ids=["Centroids", "create_centroids", "create_fov"])
def test_centroid_shape(make):
    shape = {"nsides": 6, "radius": 2.5, "theta": 30.0}
    image = make(POINTS, **shape)
    for part in (image, image.subset(["a"]), image.rename_cells([c * 2 for c in CELLS])):
        assert {"nsides": part.nsides, "radius": part.radius(), "theta": part.theta()} == shape


@pytest.mark.parametrize("image, rows", [
    (Centroids(POINTS), ["c", "a"]),
    (FOV({"centroids": Centroids(POINTS)}), ["c", "a"]),
    (Segmentation(pd.concat([POINTS, POINTS])), ["a", "a", "c", "c"]),
    (Molecules(POINTS.assign(gene="g")), ["a", "c"])],
    ids=["centroids", "fov", "segmentation", "molecules"])
def test_get_tissue_coordinates_cells(image, rows):
    assert len(image.get_tissue_coordinates()) == (8 if len(rows) == 4 else 4)
    table = image.get_tissue_coordinates(cells=["c", "a"])
    expected = POINTS.set_index("cell").loc[rows, ["x", "y"]]
    np.testing.assert_array_equal(table[["x", "y"]].to_numpy(), expected.to_numpy())


def test_get_tissue_coordinates_boundary():
    corners = pd.concat([POINTS, POINTS.assign(x=POINTS["x"] + 1), POINTS.assign(y=0.0)])
    fov = FOV({"centroids": Centroids(POINTS), "segmentation": Segmentation(corners)})
    assert len(fov.get_tissue_coordinates()) == 4
    assert len(fov.get_tissue_coordinates(boundary="segmentation")) > 4
    # An unknown name gave an empty table, where Seurat stops.
    with pytest.raises(KeyError, match="'cells' not found.*centroids.*segmentation"):
        fov.get_tissue_coordinates(boundary="cells")
    fov.molecules["spots"] = Molecules(POINTS.assign(gene="g"))         # a name of `which` in Seurat
    spots = fov.get_tissue_coordinates(boundary="spots")
    assert list(spots) == ["x", "y", "molecule"] and list(spots["molecule"]) == ["g"] * 4


def test_get_tissue_coordinates_of_unknown_cells():
    """An empty table, or every molecule. A cell of the image may have no polygon."""
    ring = pd.concat([POINTS, POINTS])
    fov = FOV({"centroids": Centroids(POINTS), "segmentation": Segmentation(ring[ring["cell"] != "b"])})
    assert set(fov.get_tissue_coordinates(["a", "b"], boundary="segmentation")["cell"]) == {"a"}
    with pytest.raises(KeyError, match="no cell 'nope'"):
        fov.get_tissue_coordinates(["a", "nope"], boundary="segmentation")
    molecules = POINTS.assign(gene="g")
    fov.molecules["spots"] = Molecules(molecules[molecules["cell"] != "b"])
    assert fov.get_tissue_coordinates(["b"], boundary="spots").empty
    with pytest.raises(KeyError, match="no cell 'nope'"):
        fov.get_tissue_coordinates(["nope"], boundary="spots")
    assert Molecules(molecules).get_tissue_coordinates(cells=["nope"]).empty    # it may have none
    with pytest.raises(ValueError, match="no 'cell' column"):
        Molecules(molecules.drop(columns="cell")).get_tissue_coordinates(cells=["a"])


@pytest.mark.parametrize("kind", [FOV, VisiumV2])
def test_coords_x_orientation(kind):
    image = kind({"centroids": Centroids(POINTS)}, coords_x_orientation="vertical")
    for part in (image, image.subset(["a"]), image.rename_cells([c * 2 for c in CELLS])):
        assert part.coords_x_orientation == "vertical"


def test_visium_scaling_options():
    slide = VisiumV2({"centroids": Centroids(POINTS)}, scale_factors=ScaleFactors(20, 30, 0.5, 0.1))
    table = slide.scale_coordinates(cells=["b"])
    np.testing.assert_allclose(table[["x", "y"]].to_numpy(), [[0.3, 0.4]])
    assert (slide.spot_radius(), slide.spot_radius("hires")) == (1.0, 5.0)


@pytest.fixture()
def two_slides():
    """Two images of four cells each, the second with its cells ten times further apart."""
    obj = _object("p").merge(_object("q"))
    obj.meta_data["type"] = ["x", "y"] * 4
    for prefix, scale in (("p", 1), ("q", 10)):
        table = POINTS.assign(cell=prefix + POINTS["cell"], x=POINTS["x"] * scale,
                              y=POINTS["y"] * scale)
        obj.images[prefix] = create_fov(table)
    return obj


def test_spatial_functions_image(two_slides):
    near = tc.nearest_neighbor_distance(two_slides, "type", "x", "y", image="q")
    assert set(near["image"]) == {"q"} and near["distance"].max() == 50
    assert set(tc.nearest_neighbor_distance(two_slides, "type", "x", "y")["image"]) == {"p", "q"}
    around = tc.local_neighborhood(two_slides, "type", k=2, image="q")
    assert list(around["cell"]) == ["qa", "qb", "qc", "qd"]
    assert len(tc.local_neighborhood(two_slides, "type", k=2)) == 8


# Spatial loaders ---------------------------------------------------------------------

LOADERS = {"cosmx": tc.load_cosmx, "merscope": tc.load_merscope, "xenium_csv": tc.load_xenium}


@pytest.mark.parametrize("name", list(LOADERS))
def test_loader_assay_and_project(name):
    obj = LOADERS[name](DATA / "loaders" / name, assay="Mine", project="slide7")
    assert list(obj.assays) == ["Mine"] and obj.active_assay == "Mine"
    assert "nCount_Mine" in obj.meta_data
    assert obj.project_name == "slide7"
    assert all(image.assay == "Mine" for image in obj.images.values())


@pytest.mark.parametrize("name, expr, meta", [
    ("cosmx", "Run1_exprMat_file.csv", "Run1_metadata_file.csv"),
    ("merscope", "cell_by_gene.csv", "cell_metadata.csv")])
def test_loader_expr_file_and_meta_file(name, expr, meta, tmp_path):
    """Files of other names, beside decoys that hold nothing under the usual ones."""
    shutil.copy(DATA / "loaders" / name / expr, tmp_path / "mine_counts.csv")
    shutil.copy(DATA / "loaders" / name / meta, tmp_path / "mine_cells.csv")
    for usual in (expr, meta):
        (tmp_path / usual).write_text("nothing\n")
    obj = LOADERS[name](tmp_path, expr_file=tmp_path / "mine_counts.csv",
                        meta_file=str(tmp_path / "mine_cells.csv"))
    usual = LOADERS[name](DATA / "loaders" / name)
    assert obj.cell_names() == usual.cell_names()
    pd.testing.assert_frame_equal(obj.meta_data, usual.meta_data)


def test_load_visium_names():
    pytest.importorskip("h5py")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        obj = tc.load_visium(DATA / "visium_h5", assay="Mine", project="slide7", slice_name="left")
    assert (list(obj.assays), list(obj.images), obj.project_name) == (["Mine"], ["left"], "slide7")
    assert obj.images["left"].key == "left_"


# AnnData -----------------------------------------------------------------------------

def test_anndata_spatial_key(two_slides):
    pytest.importorskip("anndata")
    from truecell.compat.anndata import as_anndata, from_anndata

    adata = as_anndata(two_slides, spatial_key="places")
    assert "places" in adata.obsm and "spatial" not in adata.obsm
    back = from_anndata(adata, spatial_key="places")
    assert set(back.images) == {"p", "q"}
    pd.testing.assert_frame_equal(back.images["q"].get_tissue_coordinates(),
                                  two_slides.images["q"].get_tissue_coordinates())
    assert not from_anndata(adata).images
    with pytest.warns(UserWarning, match="no 'nope'.*places"):
        assert not from_anndata(adata, spatial_key="nope").images
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not from_anndata(adata, spatial_key=None).images
