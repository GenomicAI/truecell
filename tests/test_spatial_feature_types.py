"""Features that are not genes: antibodies in a Visium bundle (#471), and the control
probes of a CosMx or Xenium run (#472).

``load_visium`` counted the antibodies of a gene and protein bundle as genes, without a
word. ``separate_assays=True`` gives each feature type an assay of its own. The default
output is unchanged, with a warning.

``load_cosmx`` counted the control probes as genes, with no way to leave them out.
``keep_controls=False`` does, and ``keep_controls="separate"`` gives each kind its own
assay, for ``load_xenium`` too. The defaults are unchanged. ``loader_r_reference.json``
names the assays Seurat's ``LoadXenium`` makes from the Xenium bundles.
"""
import gzip
import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse as sp

import truecell as tc

DATA = Path(__file__).resolve().parent / "data"
REFERENCE = json.loads((DATA / "loader_r_reference.json").read_text())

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


# ---------------------------------------------------------------------------
# CosMx
# ---------------------------------------------------------------------------

CELLS = 30
COSMX_GENES = pd.DataFrame(RNG.poisson(2, (CELLS, 40)), columns=[f"g{i}" for i in range(40)])
NEGATIVE = RNG.poisson(1, (CELLS, 5))
SYSTEM = RNG.poisson(1, (CELLS, 10))


def _probes(negative, system):
    return pd.concat([pd.DataFrame(NEGATIVE, columns=[f"{negative}{i}" for i in range(5)]),
                      pd.DataFrame(SYSTEM, columns=[f"{system}{i}" for i in range(10)])], axis=1)


def _cosmx(root, table):
    """A CosMx run whose expression file holds ``table``, cells 1 to n of FOV 1."""
    root.mkdir(exist_ok=True)
    key = pd.DataFrame({"fov": 1, "cell_ID": range(1, len(table) + 1)})
    pd.concat([key, table], axis=1).to_csv(root / "run_exprMat_file.csv", index=False)
    where = np.arange(len(table), dtype=float)
    key.assign(CenterX_global_px=where, CenterY_global_px=where * 2).to_csv(
        root / "run_metadata_file.csv", index=False)
    return root


def _totals(obj, assay, table):
    np.testing.assert_array_equal(_counts(obj, assay), np.asarray(table).T)
    np.testing.assert_array_equal(obj.meta_data[f"nCount_{assay}"], np.asarray(table).sum(axis=1))
    np.testing.assert_array_equal(obj.meta_data[f"nFeature_{assay}"],
                                  (np.asarray(table) > 0).sum(axis=1))


# The spellings of the older and the newer exports, and the same without regard to case.
spellings = pytest.mark.parametrize("negative, system", [
    ("NegPrb", "SystemControl"), ("Negative", "SystemControl"), ("NEGPRB", "systemcontrol")])


@spellings
def test_cosmx_can_leave_the_control_probes_out(tmp_path, negative, system):
    table = pd.concat([COSMX_GENES, _probes(negative, system)], axis=1)
    obj = tc.load_cosmx(_cosmx(tmp_path, table), keep_controls=False)
    assert list(obj.assays) == ["Nanostring"]
    assert obj.feature_names() == list(COSMX_GENES)
    _totals(obj, "Nanostring", COSMX_GENES)
    assert [c for c in obj.meta_data.columns if c.startswith("nCount")] == ["nCount_Nanostring"]


@spellings
def test_cosmx_can_give_each_kind_of_probe_its_own_assay(tmp_path, negative, system):
    probes = _probes(negative, system)
    table = pd.concat([probes.iloc[:, 7:], COSMX_GENES, probes.iloc[:, :7]], axis=1)  # any order
    obj = tc.load_cosmx(_cosmx(tmp_path, table), keep_controls="separate")
    assert list(obj.assays) == ["Nanostring", "NegativeProbe", "SystemControl"]
    assert obj.active_assay == "Nanostring"
    _totals(obj, "Nanostring", COSMX_GENES)
    assert obj.feature_names("NegativeProbe") == list(probes)[:5]
    _totals(obj, "NegativeProbe", NEGATIVE)
    assert obj.feature_names("SystemControl") == list(probes)[7:] + list(probes)[5:7]
    _totals(obj, "SystemControl", np.hstack([SYSTEM[:, 2:], SYSTEM[:, :2]]))


def test_cosmx_default_counts_the_probes_as_genes_as_before(tmp_path):
    table = pd.concat([COSMX_GENES, _probes("NegPrb", "SystemControl")], axis=1)
    bundle = _cosmx(tmp_path, table)
    obj = tc.load_cosmx(bundle)
    assert list(obj.assays) == ["Nanostring"] and obj.feature_names() == list(table)
    _totals(obj, "Nanostring", table)
    assert list(obj.meta_data.columns)[:3] == ["orig.ident", "nCount_Nanostring",
                                               "nFeature_Nanostring"]
    _same_object(tc.load_cosmx(bundle, keep_controls=True), obj)


def test_cosmx_probe_names_as_the_files_have_them(tmp_path):
    """Runs have more than a hundred system controls; pandas names a repeated column
    "NegPrb3.1"."""
    names = ["NegPrb3", "NegPrb3.1", "Negative10", "SystemControl197", "NegPrb_7", "Negative-2",
             "SystemControl.4", "Negative 5"]
    probes = pd.DataFrame(RNG.poisson(3, (CELLS, len(names))), columns=names)
    obj = tc.load_cosmx(_cosmx(tmp_path, pd.concat([COSMX_GENES, probes], axis=1)),
                        keep_controls="separate")
    assert obj.feature_names("Nanostring") == list(COSMX_GENES)
    assert obj.feature_names("NegativeProbe") == [names[i].replace("_", "-") for i in
                                                  (0, 1, 2, 4, 5, 7)]
    assert obj.feature_names("SystemControl") == [names[i] for i in (3, 6)]


@pytest.mark.parametrize("keep", [False, "separate"])
def test_cosmx_says_so_when_it_finds_no_probe(tmp_path, keep):
    table = COSMX_GENES.assign(FalseCode1=1)
    bundle = _cosmx(tmp_path, table)
    with pytest.warns(UserWarning, match="no column of run_exprMat_file.csv is named like") as said:
        obj = tc.load_cosmx(bundle, keep_controls=keep)
    assert said[0].filename == __file__
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="keep_controls")
        _same_object(tc.load_cosmx(bundle), obj)


def test_cosmx_an_assay_named_as_the_probes_is_free_when_they_are_dropped(tmp_path):
    table = pd.concat([COSMX_GENES, _probes("NegPrb", "SystemControl")], axis=1)
    bundle = _cosmx(tmp_path, table)
    obj = tc.load_cosmx(bundle, assay="NegativeProbe", keep_controls=False)
    assert obj.feature_names("NegativeProbe") == list(COSMX_GENES)
    with pytest.raises(ValueError, match="both be in 'NegativeProbe'"):
        tc.load_cosmx(bundle, assay="NegativeProbe", keep_controls="separate")


def test_cosmx_stops_when_there_is_no_gene(tmp_path):
    bundle = _cosmx(tmp_path, _probes("NegPrb", "SystemControl"))
    for keep in (False, "separate"):
        with pytest.raises(ValueError, match="no gene to put in the 'Nanostring' assay"):
            tc.load_cosmx(bundle, keep_controls=keep)


def test_cosmx_genes_named_like_a_probe_stay_genes(tmp_path):
    names = ["NEGR1", "NegPrbLike", "NegPrb", "Negative", "Negative7A", "SystemControlled2",
             "MyNegPrb1", "GeneNegative3", "SystemControl"]
    table = pd.DataFrame(RNG.poisson(3, (CELLS, len(names))) + 1, columns=names)
    probe = pd.DataFrame({"NegPrb12": np.ones(CELLS, dtype=int)})
    bundle = _cosmx(tmp_path, pd.concat([table, probe], axis=1))
    for keep in (False, "separate"):
        obj = tc.load_cosmx(bundle, keep_controls=keep)
        assert obj.feature_names("Nanostring") == names
        _totals(obj, "Nanostring", table)
    assert list(obj.assays) == ["Nanostring", "NegativeProbe"]


def test_cosmx_drops_the_cells_left_with_no_counts_of_genes(tmp_path):
    """Cell 4 has counts of probes only, and cell 9 has none at all. Cell 2 has counts of
    genes only, so it stays with zeros in the probes' assays."""
    genes, probes = COSMX_GENES.copy(), _probes("NegPrb", "SystemControl") + 1
    genes.iloc[[3, 8]] = 0
    probes.iloc[[1, 8]] = 0
    bundle = _cosmx(tmp_path, pd.concat([genes, probes], axis=1))
    every = [f"{i + 1}_1" for i in range(CELLS)]
    assert tc.load_cosmx(bundle).cell_names() == [c for c in every if c != "9_1"]
    kept = [i for i in range(CELLS) if i not in (3, 8)]
    for keep in (False, "separate"):
        obj = tc.load_cosmx(bundle, keep_controls=keep)
        assert obj.cell_names() == [every[i] for i in kept]
        _totals(obj, "Nanostring", genes.iloc[kept])
        assert obj.images["fov"].cells() == obj.cell_names()
    _totals(obj, "NegativeProbe", probes.iloc[kept, :5])
    _totals(obj, "SystemControl", probes.iloc[kept, 5:])
    assert obj.meta_data.loc["2_1", "nCount_NegativeProbe"] == 0


# ---------------------------------------------------------------------------
# Xenium
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["xenium_csv", "xenium_parquet", "xenium_parquet_binary"])
def test_xenium_controls_go_to_the_assays_seurat_gives_them(name):
    if name != "xenium_csv":
        pytest.importorskip("pyarrow")
    bundle, r = DATA / "loaders" / name, REFERENCE[name]
    obj = tc.load_xenium(bundle, keep_controls="separate")
    # LoadXenium leaves the Deprecated Codeword features of the 2.0 bundles out.
    more = [] if name == "xenium_csv" else ["DeprecatedCodeword"]
    assert [a for a in obj.assays if a not in more] == r["assays"]
    assert set(more) <= set(obj.assays)
    assert {a: obj.feature_names(a) for a in r["assays"]} == r["assay_features"]
    assert obj.active_assay == r["assay"] and obj.cell_names() == r["cells"]
    np.testing.assert_array_equal(_counts(obj, "Xenium"), np.array(r["counts"], dtype=float))
    np.testing.assert_array_equal(obj.meta_data["nCount_Xenium"], r["n_count"])
    whole = tc.load_xenium(bundle, keep_controls=True)
    row = {f: i for i, f in enumerate(whole.feature_names())}
    for assay in list(obj.assays)[1:]:
        counts = _counts(whole, "Xenium")[[row[f] for f in obj.feature_names(assay)]]
        _totals(obj, assay, counts.T)


def _xenium(root, types):
    """The csv bundle with these feature types; ``None`` ends the line before the type."""
    bundle = root / "xenium"
    shutil.copytree(DATA / "loaders" / "xenium_csv", bundle)
    folder = bundle / "cell_feature_matrix"
    table = folder / "features.tsv.gz"
    names = [line.split("\t")[1] for line in gzip.decompress(table.read_bytes()).decode().split("\n")
             if line]
    assert len(names) == len(types)
    table.write_bytes(gzip.compress("".join(
        "\t".join([f"id{i}", name, *([t] if t is not None else [])]) + "\n"
        for i, (name, t) in enumerate(zip(names, types))).encode()))
    return bundle, [name.replace("_", "-") for name in names]


def _xenium_types(new):
    """The bundle's types, renamed by ``new``."""
    text = gzip.decompress((DATA / "loaders" / "xenium_csv" / "cell_feature_matrix"
                            / "features.tsv.gz").read_bytes()).decode()
    return [new.get(line.split("\t")[2], line.split("\t")[2]) for line in text.split("\n") if line]


def test_xenium_every_known_type_has_seurats_assay(tmp_path):
    types = _xenium_types({"Negative Control Probe": "Protein Expression",
                           "Negative Control Codeword": "Genomic Control"})
    bundle, _ = _xenium(tmp_path, types)
    obj = tc.load_xenium(bundle, keep_controls="separate")
    assert set(obj.assays) == {"Xenium", "BlankCodeword", "GenomicControl", "ProteinExpression"}


@pytest.mark.parametrize("one", [None, "Negative Control Probe", "Gene Expression"])
def test_xenium_features_of_one_type_or_of_none_are_one_assay(tmp_path, one):
    """LoadXenium puts them in "Xenium" too, whatever the type is."""
    bundle, names = _xenium(tmp_path, [one] * len(_xenium_types({})))
    objs = [tc.load_xenium(bundle, keep_controls=keep) for keep in (False, True, "separate")]
    for obj in objs:
        assert list(obj.assays) == ["Xenium"] and obj.feature_names() == names
        _same_object(obj, objs[0])


def test_xenium_a_feature_with_no_type_is_a_gene(tmp_path):
    types = _xenium_types({})
    first = types.index("Gene Expression")
    genes = [i for i, t in enumerate(types) if t == "Gene Expression"]
    bundle, names = _xenium(tmp_path, types[:first] + [None] + types[first + 1:])
    for keep in (False, "separate"):
        obj = tc.load_xenium(bundle, keep_controls=keep)
        assert obj.feature_names("Xenium") == [names[i] for i in genes]


def test_xenium_types_seurat_loses_get_an_assay_too(tmp_path):
    """LoadXenium names one assay for Blank and Unassigned Codeword, so with both in a file
    the second replaces the first, and it leaves Deprecated Codeword out."""
    bundle, _ = _xenium(tmp_path, _xenium_types({
        "Negative Control Probe": "Unassigned Codeword",
        "Negative Control Codeword": "Deprecated Codeword"}))
    obj = tc.load_xenium(bundle, keep_controls="separate")
    assert {a: obj.feature_names(a) for a in list(obj.assays)[1:]} == {
        "BlankCodeword": ["NegControlProbe-00004", "BLANK-0006"],
        "DeprecatedCodeword": ["NegControlCodeword-0500"]}


@pytest.mark.parametrize("load, name", [(tc.load_cosmx, "cosmx"), (tc.load_xenium, "xenium_csv"),
                                        (tc.load_merscope, "merscope")])
def test_keep_controls_says_what_it_takes(load, name):
    with pytest.raises(ValueError, match="keep_controls.*'apart'"):
        load(DATA / "loaders" / name, keep_controls="apart")


def test_keep_controls_is_checked_when_the_file_has_no_types_too(tmp_path):
    bundle, _ = _xenium(tmp_path, [None] * len(_xenium_types({})))
    with pytest.raises(ValueError, match="keep_controls.*'apart'"):
        tc.load_xenium(bundle, keep_controls="apart")


def test_merscope_does_not_take_separate():
    with pytest.raises(ValueError, match="keep_controls=True or False"):
        tc.load_merscope(DATA / "loaders" / "merscope", keep_controls="separate")
