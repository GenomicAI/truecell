"""What ``subset(features=)`` keeps of a second assay and of the reductions (#452), and
that ``subset`` and ``merge`` share nothing with the object they were given (#457).

``subset(features=)`` kept a second assay that had none of the features: no features and
every cell. A later ``merge`` filled those cells with zeros nobody had measured. Seurat
drops the assay. The answers of Seurat 6.0.1 are in
``tests/data/subset_features_r_reference.json``, from
``tests/data/make_subset_features_r_reference.R``.
"""
from __future__ import annotations

import copy
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.dimreduc import DimReduc
from truecell.graph import Graph
from truecell.neighbor import Neighbor
from truecell.spatial import VisiumV2, create_centroids, create_fov, create_molecules
from truecell.spatial.segmentation import create_segmentation
from truecell.spatial.visium import ScaleFactors

R = json.loads((Path(__file__).parent / "data" / "subset_features_r_reference.json").read_text())
GENES = [f"g{i}" for i in range(1, 9)]
PROTEINS = [f"p{i}" for i in range(1, 6)]


def _reduction(cells, key, assay, features=None, projected=None):
    def loads(names):
        return np.arange(1.0, 2 * len(names) + 1).reshape(len(names), 2, order="F")
    return DimReduc(
        cell_embeddings=np.arange(1.0, 13).reshape(6, 2, order="F"), cell_names=cells,
        feature_loadings=loads(features) if features else None, feature_names=features,
        feature_loadings_projected=loads(projected) if projected else None,
        feature_names_projected=projected, assay_used=assay, stdev=np.array([2.0, 1.0]), key=key)


def _object(tag, protein, version):
    """The object the R script makes."""
    cells = [f"{tag}{i}" for i in range(1, 7)]
    counts = (np.arange(1, 49) % 7).reshape(8, 6, order="F").astype(float)
    obj = tc.create_truecell_object(sp.csc_matrix(counts), feature_names=GENES, cell_names=cells,
                                    use_v5=version == "v5")
    create = tc.create_assay5_object if version == "v5" else tc.create_assay_object
    obj.assays["ADT"] = create(counts=sp.csc_matrix(np.full((5, 6), float(protein))),
                               feature_names=PROTEINS, cell_names=cells)
    obj.reductions["pca"] = _reduction(cells, "PC_", "RNA", ["g6", "g1", "g2", "g7"], GENES)
    obj.reductions["late"] = _reduction(cells, "LATE_", "RNA", GENES[4:])
    obj.reductions["apca"] = _reduction(cells, "APC_", "ADT", PROTEINS)
    obj.reductions["umap"] = _reduction(cells, "UMAP_", "ADT")
    obj.reductions["harmony"] = _reduction(cells, "harmony_", "RNA", projected=GENES[4:7])
    return obj


@pytest.mark.parametrize("version", ["v5", "v3"])
@pytest.mark.parametrize("request_", list(R["requests"]))
def test_what_is_kept_is_what_seurat_keeps(version, request_):
    expected, features = R[version][request_], R["requests"][request_]
    obj = _object("x", 5, version)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        part = obj.subset(features=features)
    assert {a: sorted(part.assays[a].features()) for a in part.assays} == {
        a: sorted(names) for a, names in expected["assays"].items()}
    assert {r: part.reductions[r].features(projected=False) for r in part.reductions} == (
        expected["loadings"])
    if "pca" in part.reductions:
        np.testing.assert_array_equal(part.reductions["pca"].loadings(), expected["pca"])
        assert part.reductions["pca"].features(projected=True) == expected["projected"]
    gone = {*obj.assays, *obj.reductions} - {*part.assays, *part.reductions}
    assert {str(w.message).split()[0] for w in said} == gone
    assert all(w.filename == __file__ for w in said)
    # The object the features were taken from is as it was.
    assert list(obj.assays) == ["RNA", "ADT"]
    assert obj.reductions["pca"].features(projected=False) == ["g6", "g1", "g2", "g7"]


@pytest.mark.filterwarnings("ignore:.*so it is removed")
@pytest.mark.parametrize("version", ["v5", "v3"])
@pytest.mark.parametrize("request_", list(R["requests"]))
def test_a_merge_afterwards_invents_no_counts(version, request_):
    expected = R[version][request_]
    part = _object("x", 5, version).subset(features=R["requests"][request_])
    adt = part.merge(_object("y", 7, version)).assays["ADT"]
    assert adt.cells() == expected["merged_cells"]
    values = pd.DataFrame(adt.layer_data("counts").toarray(), adt.features(), adt.cells())
    seurat = pd.DataFrame(expected["merged"], expected["merged_features"], expected["merged_cells"])
    pd.testing.assert_frame_equal(values.loc[PROTEINS], seurat.loc[PROTEINS], check_dtype=False)


@pytest.mark.filterwarnings("ignore:.* reduction has loadings for none")
def test_the_cells_metadata_keeps_the_counts_of_a_dropped_assay():
    obj = _object("x", 5, "v5")
    obj.meta_data["nCount_ADT"] = 25.0
    with pytest.warns(UserWarning, match="ADT assay has none of the features asked for"):
        part = obj.subset(features=["g1", "g2"])
    assert list(part.meta_data["nCount_ADT"]) == [25.0] * 6


def test_a_reductions_loadings_are_cut_to_features():
    pca = _object("x", 5, "v5").reductions["pca"]
    part = pca.subset(features=["g2", "g6", "nope"])
    assert part.features(projected=False) == ["g6", "g2"]          # the loadings' own order
    np.testing.assert_array_equal(part.loadings(), pca.loadings()[[0, 2]])
    np.testing.assert_array_equal(part.embeddings(), pca.embeddings())
    with pytest.raises(ValueError, match="Cannot find features provided"):
        pca.subset(features=["g8"])                # among the projected loadings only
    assert pca.subset(features="g1").features(projected=False) == ["g1"]


def test_a_reduction_goes_when_its_projected_loadings_have_none_of_the_features():
    """Even if its own loadings have one (#467). SeuratObject 5.4.0 stops at this reduction
    with "Cannot find features provided", and its ``subset(object, features = )`` drops it."""
    obj = _object("x", 5, "v5")
    obj.reductions["split"] = _reduction(obj.cell_names(), "SPLIT_", "RNA", ["g1", "g2"],
                                         ["g3", "g4"])
    with pytest.raises(ValueError, match="Cannot find features provided"):
        obj.reductions["split"].subset(features=["g1"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert "split" not in obj.subset(features=["g1"]).reductions
        part = obj.subset(features=["g1", "g4"]).reductions["split"]
    assert part.features(projected=False) == ["g1"] and part.features(projected=True) == ["g4"]


def test_a_reduction_with_only_projected_loadings_stays():
    """As in Seurat (``harmony`` above), whatever the features. Seurat empties the
    projected loadings; those for the features asked for are kept here."""
    obj = _object("x", 5, "v5")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert obj.subset(features=["g1"]).reductions["harmony"].features(projected=True) == []
        part = obj.subset(features=["g6", "g5", "g1"]).reductions["harmony"]
    assert part.features(projected=True) == ["g5", "g6"]
    np.testing.assert_array_equal(part.loadings(projected=True), [[1, 4], [2, 5]])


def test_the_reductions_truecell_makes_without_loadings_stay():
    """``run_umap`` and the others store the names of the dimensions where a PCA has those
    of its features, so having names there does not mean having loadings."""
    pytest.importorskip("umap")
    pytest.importorskip("harmonypy")
    rng = np.random.default_rng(0)
    genes = [f"g{i}" for i in range(80)]
    obj = tc.create_truecell_object(sp.csc_matrix(rng.poisson(2.0, (80, 60)).astype(float)),
                                    feature_names=genes, cell_names=[f"c{i}" for i in range(60)])
    obj.meta_data["batch"] = ["a", "b"] * 30
    tc.normalize_data(obj)
    tc.scale_data(obj, features=genes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tc.run_pca(obj, features=genes, n_pcs=5)
        tc.run_umap(obj, dims=range(5), n_neighbors=5)
        tc.run_tsne(obj, dims=range(5), perplexity=5)
        tc.run_harmony(obj, "batch")
    assert set(obj.reductions) == {"pca", "umap", "tsne", "harmony"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        part = obj.subset(features=genes[:10])
    assert set(part.reductions) == {"pca", "umap", "tsne", "harmony"}
    for name in ("umap", "tsne", "harmony"):
        np.testing.assert_array_equal(part.reductions[name].embeddings(),
                                      obj.reductions[name].embeddings())
        assert part.reductions[name].subset(features=["g1"]).loadings().size == 0
    assert part.reductions["pca"].features(projected=False) == genes[:10]


@pytest.mark.filterwarnings("ignore:.*so it is removed")
@pytest.mark.parametrize("version", ["v5", "v3"])
def test_a_feature_named_twice_is_taken_once(version):
    part = _object("x", 5, version).subset(features=["g3", "g1", "g3"])
    assert sorted(part.assays["RNA"].features()) == ["g1", "g3"]


# --- nothing is shared (#457) ---------------------------------------------------------


def _parts(value, path="obj", found=None):
    """Every mutable part of ``value``, by where it is: containers, tables and arrays."""
    found = {} if found is None else found
    if id(value) in {id(v) for v in found.values()}:
        return found
    if isinstance(value, (np.ndarray, pd.DataFrame)):
        found[path] = value
    elif sp.issparse(value):
        found[path] = value.data
    elif isinstance(value, (dict, list, tuple)):
        if not isinstance(value, tuple):
            found[path] = value
        for k, v in value.items() if isinstance(value, dict) else enumerate(value):
            _parts(v, f"{path}[{k!r}]", found)
    elif type(value).__module__.startswith("truecell"):
        found[path] = value
        names = [*getattr(value, "__dict__", {})]
        names += [s for c in type(value).__mro__ for s in getattr(c, "__slots__", ())]
        for name in dict.fromkeys(names):
            if hasattr(value, name):
                _parts(getattr(value, name), f"{path}.{name}", found)
    return found


def _shared(result, *given):
    """Parts of ``result`` through which a change would reach ``given``."""
    theirs = {k: v for i, obj in enumerate(given) for k, v in _parts(obj, f"input{i}").items()}
    return [(a, b) for a, x in _parts(result).items() for b, y in theirs.items()
            if x is y or (isinstance(x, np.ndarray) and isinstance(y, np.ndarray)
                          and x.flags.writeable and np.shares_memory(x, y))]


def _full_object(tag, version):
    """An object with something in every slot, the images among them."""
    obj = _object(tag, 5, version)
    cells = obj.cell_names()
    tc.normalize_data(obj)
    tc.scale_data(obj, features=GENES)
    obj.graphs["RNA_snn"] = Graph(matrix=sp.csc_matrix(np.ones((6, 6))), cell_names=cells,
                                  assay_used="RNA")
    obj.neighbors["RNA.nn"] = Neighbor(np.zeros((6, 2)), np.zeros((6, 2)), cells,
                                       alg_info={"metric": "euclidean"})
    where = pd.DataFrame({"x": np.arange(6.0), "y": np.arange(6.0), "cell": cells})
    corners = pd.concat([where, where.assign(x=where.x + 1), where.assign(y=where.y + 1)])
    spots = pd.DataFrame({"x": [0.5, 1.5], "y": [0.5, 1.5], "gene": ["g1", "g2"]})
    fov = create_fov(where, assay="RNA")
    fov.boundaries["segmentation"] = create_segmentation(corners)
    fov.molecules["molecules"] = create_molecules(spots)
    slide = VisiumV2(boundaries={"centroids": create_centroids(where)}, image=np.zeros((4, 4, 3)),
                     scale_factors=ScaleFactors(spot=1.0, fiducial=1.0, hires=1.0, lowres=1.0),
                     assay="RNA")
    obj.images[f"fov_{tag}"], obj.images[f"slide_{tag}"] = fov, slide
    for holder in (obj, obj.assays["RNA"], obj.assays["ADT"], obj.reductions["pca"], fov, slide,
                   fov.boundaries["centroids"], fov.boundaries["segmentation"],
                   fov.molecules["molecules"]):
        holder.misc["mine"] = {"array": np.arange(3.0), "list": [1, 2]}
    obj.tools["mine"] = {"array": np.arange(3.0)}
    return obj


@pytest.mark.filterwarnings("ignore:.*so it is removed")
@pytest.mark.parametrize("version", ["v5", "v3"])
@pytest.mark.parametrize("call", [
    pytest.param(lambda x, y: x.merge(y), id="merge"),
    pytest.param(lambda x, y: x.merge(y, add_cell_ids=["A", "B"]), id="merge with ids"),
    pytest.param(lambda x, y: x.subset(cells=x.cell_names()), id="every cell"),
    pytest.param(lambda x, y: x.subset(cells=x.cell_names()[:3]), id="some cells"),
    pytest.param(lambda x, y: x.subset(features=["g1", "g6"]), id="some features"),
    pytest.param(lambda x, y: x.subset(), id="everything"),
])
def test_the_result_shares_nothing_with_the_input(version, call):
    x, y = _full_object("x", version), _full_object("y", version)
    assert _shared(call(x, y), x, y) == []


@pytest.mark.parametrize("part", [
    pytest.param(lambda o: o.assays["RNA"].split_layers(["a", "b"] * 3), id="split_layers"),
    pytest.param(lambda o: o.assays["RNA"].merge([]), id="Assay5.merge"),
    pytest.param(lambda o: o.reductions["pca"].subset(), id="DimReduc.subset"),
    pytest.param(lambda o: o.images["fov_x"].crop((0, 9), (0, 9)), id="FOV.crop"),
])
def test_a_part_taken_from_an_object_shares_nothing_either(part):
    obj = _full_object("x", "v5")
    assert _shared(part(obj), obj) == []


def test_changing_a_merged_image_leaves_the_inputs_alone():
    x, y = _full_object("x", "v5"), _full_object("y", "v5")
    before = copy.deepcopy(x.images["fov_x"].get_tissue_coordinates())
    merged = x.merge(y)
    merged.images["fov_x"]._key = "changed_"
    merged.images["fov_x"].boundaries["centroids"]._coords["x"] += 100
    merged.images["slide_x"].image[:] = 1
    assert x.images["fov_x"]._key != "changed_"
    pd.testing.assert_frame_equal(x.images["fov_x"].get_tissue_coordinates(), before)
    assert not x.images["slide_x"].image.any()


def test_a_subset_of_a_slide_does_not_copy_its_pixels():
    """A Visium image is large, and every part of a split object has it. The part's is a
    view that cannot be written to, so that a change cannot reach the whole object's."""
    obj = _full_object("x", "v5")
    part = obj.subset(cells=obj.cell_names()[:3]).images["slide_x"]
    assert np.shares_memory(part.image, obj.images["slide_x"].image)
    with pytest.raises(ValueError, match="read-only"):
        part.image[:] = 1
    part.image = part.image.copy()
    part.image[:] = 1
    assert not obj.images["slide_x"].image.any()
    assert obj.images["slide_x"].image.flags.writeable


def test_a_fitted_umap_model_is_shared():
    """It holds the training data and is only read: each subset would copy it whole."""
    umap = pytest.importorskip("umap")
    obj = _full_object("x", "v5")
    model = umap.UMAP()
    obj.reductions["umap"].misc.update(umap_model=model, note=[1])
    part = obj.subset(cells=obj.cell_names()[:3]).reductions["umap"].misc
    assert part["umap_model"] is model and part["note"] is not obj.reductions["umap"].misc["note"]


def test_an_image_with_something_that_cannot_be_copied_is_still_copied():
    x, y = _full_object("x", "v5"), _full_object("y", "v5")
    with open(__file__) as source:
        x.images["slide_x"].misc["source"] = x.images["fov_x"].misc["source"] = source
        merged = x.merge(y)
    for name in ("slide_x", "fov_x"):
        assert merged.images[name] is not x.images[name]
    assert not np.shares_memory(merged.images["slide_x"].image, x.images["slide_x"].image)
