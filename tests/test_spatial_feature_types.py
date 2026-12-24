"""Features that are not genes: antibodies in a Visium bundle (#471).

``load_visium`` counted the antibodies of a gene and protein bundle as genes, without a
word. ``separate_assays=True`` gives each feature type an assay of its own. The default
output is unchanged, with a warning.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse as sp

import truecell as tc

SPOTS = [f"spot{i}" for i in range(30)]
RNG = np.random.default_rng(1)
RNA, PROTEIN = RNG.poisson(1, (50, 30)), RNG.poisson(200, (5, 30))
GENES, PROTEINS = [f"g{i}" for i in range(50)], [f"protein{i}" for i in range(5)]


def _visium(root, reader, counts=None, names=None, types=None, off_tissue=(), factor=None):
    """A Visium bundle with only the matrix ``reader`` reads: "h5" or "folder"."""
    counts = np.vstack([RNA, PROTEIN]) if counts is None else counts
    names = GENES + PROTEINS if names is None else names
    types = (["Gene Expression"] * 50 + ["Antibody Capture"] * 5) if types is None else types
    mat = sp.csc_matrix(counts)
    (root / "spatial").mkdir(parents=True)
    (root / "spatial" / "tissue_positions.csv").write_text(
        "barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\n"
        + "".join(f"{c},{int(c not in off_tissue)},{i},{i},{i * 10},{i * 10}\n"
                  for i, c in enumerate(SPOTS)))
    if reader == "h5":
        h5py = pytest.importorskip("h5py")
        with h5py.File(root / "filtered_feature_bc_matrix.h5", "w") as f:
            g = f.create_group("matrix")
            for key, value in (("data", mat.data), ("indices", mat.indices),
                               ("indptr", mat.indptr), ("shape", mat.shape)):
                g[key] = np.asarray(value)
            g["barcodes"] = np.array(SPOTS, "S")
            g["features/name"] = np.array(names, "S")
            if types:
                g["features/feature_type"] = np.array(types, "S")
            if factor:
                f.attrs["protein_scaling_factor"] = np.array([factor])
    else:
        folder = root / "filtered_feature_bc_matrix"
        folder.mkdir()
        scipy.io.mmwrite(folder / "matrix.mtx", mat)
        (folder / "barcodes.tsv").write_text("\n".join(SPOTS) + "\n")
        (folder / "features.tsv").write_text("".join(
            "\t".join([f"id{i}", name, *types[i:i + 1]]) + "\n" for i, name in enumerate(names)))
    return root


def _counts(obj, assay):
    return obj.assays[assay].layers["counts"].toarray()


def _same_object(a, b):
    assert list(a.assays) == list(b.assays) and a.active_assay == b.active_assay
    for name in a.assays:
        assert a.assays[name].key == b.assays[name].key
        assert a.feature_names(name) == b.feature_names(name)
        np.testing.assert_array_equal(_counts(a, name), _counts(b, name))
        assert a.assays[name].layers["counts"].dtype == b.assays[name].layers["counts"].dtype
    pd.testing.assert_frame_equal(a.meta_data, b.meta_data)
    assert list(a.images) == list(b.images)
    for name in a.images:
        pd.testing.assert_frame_equal(a.images[name].get_tissue_coordinates(),
                                      b.images[name].get_tissue_coordinates())


readers = pytest.mark.parametrize("reader", ["h5", "folder"])


@readers
def test_visium_antibodies_get_an_assay_with_totals_of_its_own(tmp_path, reader):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="This bundle holds")
        obj = tc.load_visium(_visium(tmp_path, reader), separate_assays=True)
    assert list(obj.assays) == ["Spatial", "AntibodyCapture"]
    assert obj.active_assay == "Spatial"
    assert obj.feature_names("Spatial") == GENES
    assert obj.feature_names("AntibodyCapture") == PROTEINS
    np.testing.assert_array_equal(_counts(obj, "Spatial"), RNA)
    np.testing.assert_array_equal(_counts(obj, "AntibodyCapture"), PROTEIN)
    for assay, counts in (("Spatial", RNA), ("AntibodyCapture", PROTEIN)):
        np.testing.assert_array_equal(obj.meta_data[f"nCount_{assay}"], counts.sum(axis=0))
        np.testing.assert_array_equal(obj.meta_data[f"nFeature_{assay}"], (counts > 0).sum(axis=0))
    assert obj.images["slice1"].cells() == SPOTS

    # A gene is divided by the genes' total, as NormalizeData does with the layers of
    # Load10X_Spatial. In one assay the antibodies are most of the total.
    tc.normalize_data(obj)
    np.testing.assert_allclose(obj.assays["Spatial"].layers["data"].toarray(),
                               np.log1p(RNA / RNA.sum(axis=0) * 1e4))


@readers
def test_visium_default_is_one_assay_as_before_and_says_so(tmp_path, reader):
    bundle = _visium(tmp_path, reader)
    with pytest.warns(UserWarning, match="50 Gene Expression and 5 Antibody Capture features, "
                                         "all put in the 'Spatial' assay.*separate_assays=True"):
        obj = tc.load_visium(bundle)
    assert list(obj.assays) == ["Spatial"]
    assert obj.feature_names() == GENES + PROTEINS
    counts = np.vstack([RNA, PROTEIN])
    np.testing.assert_array_equal(_counts(obj, "Spatial"), counts)
    assert list(obj.meta_data.columns) == ["orig.ident", "nCount_Spatial", "nFeature_Spatial"]
    np.testing.assert_array_equal(obj.meta_data["nCount_Spatial"], counts.sum(axis=0))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="This bundle holds")
        _same_object(tc.load_visium(bundle, separate_assays=False), obj)


@readers
@pytest.mark.parametrize("types", [["Gene Expression"] * 50, []], ids=["genes", "no types"])
def test_visium_genes_alone_load_the_same_whatever_is_asked(tmp_path, reader, types):
    bundle = _visium(tmp_path, reader, counts=RNA, names=GENES, types=types)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="This bundle holds")
        obj, one, own = (tc.load_visium(bundle, separate_assays=s) for s in (None, False, True))
    assert list(obj.assays) == ["Spatial"] and obj.feature_names() == GENES
    np.testing.assert_array_equal(_counts(obj, "Spatial"), RNA)
    _same_object(one, obj)
    _same_object(own, obj)


@readers
def test_visium_one_type_that_is_not_genes_stays_in_the_assay_asked_for(tmp_path, reader):
    bundle = _visium(tmp_path, reader, counts=PROTEIN, names=PROTEINS,
                     types=["Antibody Capture"] * 5)
    obj, own = (tc.load_visium(bundle, separate_assays=s) for s in (None, True))
    assert list(own.assays) == ["Spatial"] and own.feature_names() == PROTEINS
    _same_object(own, obj)


def test_visium_a_feature_with_no_type_is_a_gene(tmp_path):
    """A line that ends early used to leave every feature without a type."""
    bundle = _visium(tmp_path, "folder")
    table = bundle / "filtered_feature_bc_matrix" / "features.tsv"
    lines = table.read_text().splitlines()
    lines[3], lines[7] = "id3\tg3", "id7\tg7\t"
    table.write_text("\n".join(lines) + "\n")
    with pytest.warns(UserWarning, match="50 Gene Expression and 5 Antibody Capture"):
        assert tc.load_visium(bundle).feature_names() == GENES + PROTEINS
    obj = tc.load_visium(bundle, separate_assays=True)
    assert obj.feature_names("Spatial") == GENES
    assert obj.feature_names("AntibodyCapture") == PROTEINS
    # read_10x does not split such a file, as before.
    matrix, names, _ = tc.io.read_10x(bundle / "filtered_feature_bc_matrix")
    assert matrix.shape == (55, 30) and names == GENES + PROTEINS


def test_the_warnings_name_the_callers_line(tmp_path):
    bundle = _visium(tmp_path, "folder", names=["NA", *GENES[1:], *PROTEINS])
    with pytest.warns(UserWarning, match="This bundle holds") as caught:
        tc.load_visium(bundle)
    assert [w.filename for w in caught if "This bundle" in str(w.message)] == [__file__]
    with pytest.warns(UserWarning, match="Some features names are NA") as caught:
        tc.io.read_10x(bundle / "filtered_feature_bc_matrix")
    assert [w.filename for w in caught if "are NA" in str(w.message)] == [__file__]


@readers
def test_visium_types_in_any_order_with_a_name_shared_and_spots_off_the_tissue(tmp_path, reader):
    """The types are matched by row, not by position. The second CD8A keeps the name it
    has in one assay, and in Seurat. A spot off the tissue leaves every assay."""
    counts = np.arange(1, 5 * 30 + 1).reshape(5, 30)
    names = ["CD8A", "MS4A1", "CD8A", "guide1", "LYZ"]
    types = ["Antibody Capture", "Gene Expression", "Gene Expression",
             "CRISPR Guide Capture", "Gene Expression"]
    bundle = _visium(tmp_path, reader, counts, names, types, off_tissue={"spot0", "spot7"})
    obj = tc.load_visium(bundle, separate_assays=True)
    kept = [i for i in range(30) if i not in (0, 7)]
    assert obj.cell_names() == [SPOTS[i] for i in kept]
    for assay, rows, features in (("Spatial", [1, 2, 4], ["MS4A1", "CD8A.1", "LYZ"]),
                                  ("AntibodyCapture", [0], ["CD8A"]),
                                  ("CRISPRGuideCapture", [3], ["guide1"])):
        assert obj.feature_names(assay) == features
        np.testing.assert_array_equal(_counts(obj, assay), counts[np.ix_(rows, kept)])
        assert obj.assays[assay].cells() == obj.cell_names()
        np.testing.assert_array_equal(obj.meta_data[f"nCount_{assay}"],
                                      counts[np.ix_(rows, kept)].sum(axis=0))


def test_visium_protein_expression_is_scaled_in_its_own_assay(tmp_path):
    types = ["Gene Expression"] * 50 + ["Protein Expression"] * 5
    obj = tc.load_visium(_visium(tmp_path, "h5", types=types, factor=4.0), separate_assays=True)
    np.testing.assert_allclose(_counts(obj, "ProteinExpression"), PROTEIN / 4.0)
    np.testing.assert_array_equal(_counts(obj, "Spatial"), RNA)


def test_visium_stops_when_the_genes_have_no_assay_of_their_own(tmp_path):
    bundle = _visium(tmp_path / "a", "folder")
    with pytest.raises(ValueError, match="both be in 'AntibodyCapture'"):
        tc.load_visium(bundle, assay="AntibodyCapture", separate_assays=True)
    bundle = _visium(tmp_path / "b", "folder", counts=PROTEIN, names=PROTEINS,
                     types=["Antibody Capture"] * 3 + ["Custom"] * 2)
    with pytest.raises(ValueError, match="no gene to put in the 'Spatial' assay"):
        tc.load_visium(bundle, separate_assays=True)
    with pytest.warns(UserWarning, match="3 Antibody Capture and 2 Custom"):
        assert tc.load_visium(bundle).feature_names() == PROTEINS
