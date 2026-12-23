"""`fetch_data`: a v3 assay with an empty slot (#397), and names in two places."""
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.assay import Assay

GENES, CELLS = [f"g{i}" for i in range(6)], [f"c{i}" for i in range(4)]
COUNTS = np.arange(24.0).reshape(6, 4)


def _object():
    obj = tc.create_truecell_object(sp.csc_matrix(COUNTS), feature_names=GENES, cell_names=CELLS,
                                    min_cells=0, min_features=0)
    v3 = Assay(counts=sp.csc_matrix(COUNTS), feature_names=GENES, cell_names=CELLS, key="rna_")
    obj.assays["RNA"] = v3
    return obj


def test_a_gene_of_an_assay_without_the_layer_is_reported():
    """An assay made from `data` alone, as `integrate_data` makes, has no counts."""
    obj = _object()
    obj.assays["Z"] = Assay(data=sp.csc_matrix(COUNTS + 1), feature_names=[f"z{i}" for i in range(6)],
                            cell_names=CELLS, key="z_")
    with pytest.warns(UserWarning, match="were not found .*z1"):
        got = obj.fetch_data(["g5", "z1"], layer="counts")
    assert got.columns.tolist() == ["g5"]
    np.testing.assert_array_equal(got["g5"], COUNTS[5])
    with pytest.raises(KeyError, match="None of the requested variables"):
        obj.fetch_data(["z_z1"], layer="counts")


@pytest.mark.parametrize("layer", [None, "data", "counts"])
def test_counts_stand_for_an_empty_data_slot(layer):
    obj = tc.diet_truecell(_object(), layers="counts")
    assert not obj.assays["RNA"].has_layer("data")
    np.testing.assert_array_equal(obj.fetch_data(["g2"], layer=layer)["g2"], COUNTS[2])


# ---------------------------------------------------------------------------
# A metadata column named like a gene, and names with an assay's key in front
# ---------------------------------------------------------------------------

CLASH = ("found in both object meta data and the selected assay: g3\n"
         "Returning meta data; if you want the feature, please use the assay's key \\(eg. rna_g3\\)")
PLOTS = {
    "vln_plot": lambda o, f: tc.vln_plot(o, [f, "g1"]),
    "ridge_plot": lambda o, f: tc.ridge_plot(o, [f, "g1"]),
    "dot_plot": lambda o, f: tc.dot_plot(o, [f, "g1"]),
    "feature_plot": lambda o, f: tc.feature_plot(o, [f, "g1"]),
    "feature_scatter": lambda o, f: tc.feature_scatter(o, f, "g1"),
    "image_feature_plot": lambda o, f: tc.image_feature_plot(o, f),
    "spatial_feature_plot": lambda o, f: tc.spatial_feature_plot(o, f),
}


def _clashing():
    from truecell.spatial import create_fov

    rng = np.random.default_rng(0)
    cells = [f"c{i}" for i in range(12)]
    obj = tc.create_truecell_object(sp.csc_matrix(rng.poisson(4, (6, 12)) + 1.0),
                                    feature_names=GENES, cell_names=cells)
    tc.normalize_data(obj)
    obj.assays["ADT"] = tc.create_assay5_object(sp.csc_matrix(rng.poisson(9, (2, 12)) + 1.0),
                                                feature_names=["p1", "g1"], cell_names=cells)
    tc.normalize_data(obj, assay="ADT")
    xy = rng.normal(size=(12, 2))
    obj.reductions["umap"] = tc.DimReduc(cell_embeddings=xy, cell_names=cells, key="umap_")
    obj.images["fov"] = create_fov(pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "cell": cells}))
    obj.meta_data["g3"] = np.linspace(100, 200, 12)
    obj.idents = ["a", "b"] * 6
    return obj


def _heard(record, text="found in both"):
    return [str(w.message) for w in record if text in str(w.message)]


def test_a_metadata_column_that_hides_a_gene_is_said_so():
    obj = _clashing()
    with pytest.warns(UserWarning, match=CLASH) as record:
        got = obj.fetch_data(["g3", "rna_g3", "g1"])
    assert len(_heard(record)) == 1
    np.testing.assert_array_equal(got["g3"], obj.meta_data["g3"])
    np.testing.assert_array_equal(got["rna_g3"], obj.assays["RNA"].layer_data("data")[3].toarray()[0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        obj.fetch_data(["rna_g3", "g1", "nCount_RNA"])
        obj.meta_data["p1"] = 1.0                       # a gene of an assay not asked about
        obj.fetch_data(["p1"])


@pytest.mark.parametrize("name", list(PLOTS))
def test_the_plots_warn_too_and_take_the_assays_key(name):
    plt = pytest.importorskip("matplotlib.pyplot")
    obj = _clashing()
    with pytest.warns(UserWarning, match=CLASH) as record:
        PLOTS[name](obj, "g3")
    assert len(_heard(record)) == 1                     # once a call, not once a feature
    assert record[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        PLOTS[name](obj, "rna_g3")
        PLOTS[name](obj, "adt_p1")
    with pytest.raises(KeyError, match="adt_nope"):
        PLOTS[name](obj, "adt_nope")
    plt.close("all")


def test_a_key_in_front_reads_that_assay():
    from truecell.plotting import _get_expression

    obj = _clashing()
    for feature, assay, row in [("rna_g3", "RNA", 3), ("adt_p1", "ADT", 0), ("adt_g1", "ADT", 1)]:
        want = obj.assays[assay].layer_data("data")[row].toarray()[0]
        np.testing.assert_array_equal(_get_expression(obj, feature), want)
        np.testing.assert_array_equal(_get_expression(obj, feature, assay="ADT"), want)


def test_each_assay_is_read_from_its_own_layer():
    """RNA has no `data`, so its counts are drawn, with a warning; the protein's `data` is."""
    from truecell.plotting import _layers_to_draw

    obj = _clashing()
    del obj.assays["RNA"].layers["data"]
    with pytest.warns(RuntimeWarning, match="counts layer is used.*'RNA'"):
        layers = _layers_to_draw(obj, ["g1", "adt_p1", "g3"], None, None)
    assert layers == {"g1": "counts", "adt_p1": None, "g3": None}
