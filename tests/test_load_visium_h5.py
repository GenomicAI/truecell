"""load_visium reads filtered_feature_bc_matrix.h5, as Load10X_Spatial does (#215).

``tests/data/visium_h5/`` holds one matrix both as the ``.h5`` file Seurat's
``Load10X_Spatial`` reads by default and as the ``filtered_feature_bc_matrix/``
folder (``make_visium_h5_bundle.py``). ``tests/data/r_visium_h5_reference.json``
is what Seurat 6.0.1 reads from it (``make_visium_h5_reference.R``).
``load_visium`` read only the folder, and a bundle with only the ``.h5`` file,
as many public Visium downloads are, could not be loaded.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from truecell import load_visium

pytest.importorskip("h5py")
DATA = Path(__file__).parent / "data"
BUNDLE = DATA / "visium_h5"
REF = json.loads((DATA / "r_visium_h5_reference.json").read_text())


def _copy(tmp_path, drop=()):
    out = tmp_path / "bundle"
    shutil.copytree(BUNDLE, out)
    for name in drop:
        target = out / name
        shutil.rmtree(target) if target.is_dir() else target.unlink()
    return out


def _as_r(obj):
    counts = obj.assays["Spatial"].layers["counts"]
    counts = np.asarray(counts.toarray() if sp.issparse(counts) else counts)
    coords = obj.images["slice1"].get_tissue_coordinates()
    return {"features": list(obj.assays["Spatial"].features()), "cells": obj.cell_names(),
            "counts": counts, "coord_cells": list(coords.index),
            "x": coords["x"].to_numpy(), "y": coords["y"].to_numpy()}


def _same_as_r(obj, ref):
    got = _as_r(obj)
    assert got["features"] == ref["features"]                   # Gene3 twice: Gene3, Gene3.1
    assert got["cells"] == ref["cells"]
    np.testing.assert_array_equal(got["counts"], np.asarray(ref["counts"], dtype=float))
    assert got["coord_cells"] == ref["coord_cells"]
    np.testing.assert_allclose(got["x"], ref["x"])
    np.testing.assert_allclose(got["y"], ref["y"])


@pytest.mark.parametrize("drop", [(), ("filtered_feature_bc_matrix",)],
                         ids=["both", "h5-only"])
def test_the_h5_file_gives_what_load10x_spatial_gives(tmp_path, drop):
    assert REF["folder_equals_h5"]
    _same_as_r(load_visium(_copy(tmp_path, drop)), REF["default"])


def test_the_folder_alone_still_loads_the_same(tmp_path):
    _same_as_r(load_visium(_copy(tmp_path, ["filtered_feature_bc_matrix.h5"])), REF["default"])


def test_filter_by_tissue_false_as_filter_matrix_false(tmp_path):
    _same_as_r(load_visium(_copy(tmp_path), filter_by_tissue=False), REF["unfiltered"])


def test_the_raw_h5_file_keeps_the_spots_outside_the_tissue_when_asked(tmp_path):
    """raw_feature_bc_matrix.h5 has all 30 spots, 6 of them outside the tissue.
    filter_by_tissue=False keeps them all, as filter.matrix = FALSE does."""
    bundle = _copy(tmp_path)
    assert len(REF["raw_unfiltered"]["cells"]) == 30
    _same_as_r(load_visium(bundle, filename="raw_feature_bc_matrix.h5", filter_by_tissue=False),
               REF["raw_unfiltered"])


def test_the_raw_h5_file_by_default_gives_the_tissues_spots(tmp_path):
    """With filter_by_tissue (the default) truecell drops the spots outside the tissue
    from the counts too. Seurat keeps all 30 in the counts and drops them from the
    image, so truecell's spots are the ones in Seurat's image."""
    ref = REF["raw_default"]
    assert len(ref["cells"]) == 30 and len(ref["coord_cells"]) == 24
    got = _as_r(load_visium(_copy(tmp_path), filename="raw_feature_bc_matrix.h5"))
    assert got["cells"] == got["coord_cells"] == ref["coord_cells"]
    np.testing.assert_allclose(got["x"], ref["x"])
    np.testing.assert_allclose(got["y"], ref["y"])
    keep = [ref["cells"].index(c) for c in ref["coord_cells"]]
    np.testing.assert_array_equal(got["counts"], np.asarray(ref["counts"], dtype=float)[:, keep])


def test_the_h5_file_is_the_one_read_when_both_are_there(tmp_path, monkeypatch):
    from truecell.spatial import loaders

    bundle = _copy(tmp_path)
    calls = []
    real = loaders._read_10x_h5_all_features
    monkeypatch.setattr(loaders, "_read_10x_h5_all_features",
                        lambda *a, **k: calls.append(a) or real(*a, **k))
    load_visium(bundle)
    assert [Path(c[0]).name for c in calls] == ["filtered_feature_bc_matrix.h5"]


def test_without_h5py_the_folder_is_read_and_an_h5_alone_says_what_is_missing(tmp_path,
                                                                              monkeypatch):
    monkeypatch.setitem(sys.modules, "h5py", None)
    _same_as_r(load_visium(_copy(tmp_path / "a")), REF["default"])
    with pytest.raises(ImportError, match="needs h5py"):
        load_visium(_copy(tmp_path / "b", ["filtered_feature_bc_matrix"]))
    with pytest.raises(ImportError, match="raw_feature_bc_matrix.h5 needs h5py"):
        load_visium(_copy(tmp_path / "c"), filename="raw_feature_bc_matrix.h5")  # no fallback


def test_filename_names_another_h5_file(tmp_path):
    bundle = _copy(tmp_path, ["filtered_feature_bc_matrix", "raw_feature_bc_matrix.h5"])
    (bundle / "filtered_feature_bc_matrix.h5").rename(bundle / "sample_matrix.h5")
    _same_as_r(load_visium(bundle, filename="sample_matrix.h5"), REF["default"])
    with pytest.raises(FileNotFoundError, match="No missing.h5"):
        load_visium(bundle, filename="missing.h5")
    folder = _copy(tmp_path / "folder", ["filtered_feature_bc_matrix.h5", "raw_feature_bc_matrix.h5"])
    with pytest.raises(FileNotFoundError, match="No raw_feature_bc_matrix.h5"):
        load_visium(folder, filename="raw_feature_bc_matrix.h5")   # no quiet fallback
    _same_as_r(load_visium(folder, filename="filtered_feature_bc_matrix.h5"), REF["default"])


def test_no_matrix_at_all_names_every_place(tmp_path):
    bundle = _copy(tmp_path, ["filtered_feature_bc_matrix", "filtered_feature_bc_matrix.h5"])
    with pytest.raises(FileNotFoundError, match=r"No filtered_feature_bc_matrix\.h5, "
                       r"filtered_feature_bc_matrix/ or raw_feature_bc_matrix/"):
        load_visium(bundle)


def _rewrite(h5, name, values):
    import h5py

    with h5py.File(h5, "a") as f:
        del f[name]
        f[name] = values


def _types(h5):
    """The file's feature types, wide enough for "Protein Expression"."""
    import h5py

    with h5py.File(h5, "r") as f:
        return f["matrix/features/feature_type"][()].astype("S32")


def test_an_h5_with_several_feature_types_is_read_whole_in_file_order(tmp_path):
    """Every feature goes into one counts layer, in file order, whatever its type,
    as from the folder (read_10x_h5 would split them by type). Seurat keeps the same
    12 features, as one layer per type with the features grouped by type."""
    bundle = _copy(tmp_path, ["filtered_feature_bc_matrix"])
    h5 = bundle / "filtered_feature_bc_matrix.h5"
    types = _types(h5)
    types[[1, -1]] = b"Antibody Capture"                     # interleaved with genes
    _rewrite(h5, "matrix/features/feature_type", types)
    _same_as_r(load_visium(bundle), REF["default"])


def test_protein_counts_are_divided_by_the_files_scaling_factor(tmp_path):
    """As Seurat's Read10X_h5 and truecell's read_10x_h5 divide them."""
    import h5py

    bundle = _copy(tmp_path, ["filtered_feature_bc_matrix"])
    h5 = bundle / "filtered_feature_bc_matrix.h5"
    types = _types(h5)
    with h5py.File(h5, "a") as f:
        f.attrs["protein_scaling_factor"] = np.array([4.0])
    types[[1, -1]] = b"Protein Expression"
    _rewrite(h5, "matrix/features/feature_type", types)
    got = _as_r(load_visium(bundle))
    want = np.asarray(REF["default"]["counts"], dtype=float)
    want[[1, -1]] /= 4.0
    np.testing.assert_allclose(got["counts"], want)
    from truecell.io import read_10x_h5

    split = read_10x_h5(h5)
    np.testing.assert_allclose(split["Protein Expression"][0].toarray(), want[[1, -1]])


def test_a_file_of_protein_features_alone_is_not_scaled(tmp_path):
    """Read10X_h5 divides by protein_scaling_factor only inside its split by feature
    type, which it does only when the file holds more than one type (#308). Seurat
    6.0.1 reads this bundle, every feature "Protein Expression" and a factor of 2,
    with the counts unchanged (sum 500 both from Read10X_h5 and Load10X_Spatial)."""
    import h5py

    bundle = _copy(tmp_path, ["filtered_feature_bc_matrix"])
    h5 = bundle / "filtered_feature_bc_matrix.h5"
    types = _types(h5)
    types[:] = b"Protein Expression"
    with h5py.File(h5, "a") as f:
        f.attrs["protein_scaling_factor"] = np.array([2.0])
    _rewrite(h5, "matrix/features/feature_type", types)
    _same_as_r(load_visium(bundle), REF["default"])
    from truecell.io import read_10x_h5

    mat, _, _ = read_10x_h5(h5)
    np.testing.assert_array_equal(mat.toarray(), np.asarray(REF["default"]["counts"], dtype=float))


def _cell_ranger_2(h5, genomes):
    """The bundle's matrix in Cell Ranger 2's layout, one group per genome."""
    import h5py

    with h5py.File(h5, "r") as f:
        g = f["matrix"]
        parts = {k: g[k][()] for k in ("barcodes", "data", "indices", "indptr", "shape")}
        ids, names = g["features/id"][()], g["features/name"][()]
    h5.unlink()
    with h5py.File(h5, "w") as f:
        for genome in genomes:
            out = f.create_group(genome)
            for k, v in parts.items():
                out[k] = v
            out["genes"], out["gene_names"] = ids, names


def test_a_cell_ranger_2_file_with_one_genome_reads_and_two_are_an_error(tmp_path):
    bundle = _copy(tmp_path, ["filtered_feature_bc_matrix"])
    h5 = bundle / "filtered_feature_bc_matrix.h5"
    _cell_ranger_2(h5, ["mm10"])
    _same_as_r(load_visium(bundle), REF["default"])
    two = _copy(tmp_path / "two", ["filtered_feature_bc_matrix"])
    _cell_ranger_2(two / "filtered_feature_bc_matrix.h5", ["GRCh38", "mm10"])
    with pytest.raises(ValueError, match=r"several genomes \(GRCh38, mm10\)"):
        load_visium(two)


def test_the_filtered_folder_is_read_before_the_raw_one(tmp_path):
    """With no .h5 file, filtered_feature_bc_matrix/ is read, not raw_feature_bc_matrix/."""
    import gzip
    import io

    import h5py
    import scipy.io

    bundle = _copy(tmp_path, ["filtered_feature_bc_matrix.h5"])
    raw = bundle / "raw_feature_bc_matrix"
    raw.mkdir()
    with h5py.File(bundle / "raw_feature_bc_matrix.h5", "r") as f:
        g = f["matrix"]
        shape = tuple(int(x) for x in g["shape"][()])
        counts = sp.csc_matrix((g["data"][()], g["indices"][()], g["indptr"][()]), shape=shape)
        barcodes = [b.decode() for b in g["barcodes"][()]]
        ids, names = g["features/id"][()], g["features/name"][()]
    (bundle / "raw_feature_bc_matrix.h5").unlink()
    buf = io.BytesIO()
    scipy.io.mmwrite(buf, sp.coo_matrix(counts), field="integer")
    for name, text in [("matrix.mtx.gz", buf.getvalue()),
                       ("barcodes.tsv.gz", "".join(f"{b}\n" for b in barcodes).encode()),
                       ("features.tsv.gz", "".join(f"{i.decode()}\t{n.decode()}\tGene Expression\n"
                                                   for i, n in zip(ids, names)).encode())]:
        (raw / name).write_bytes(gzip.compress(text))
    _same_as_r(load_visium(bundle, filter_by_tissue=False), REF["unfiltered"])   # 24 spots
    shutil.rmtree(bundle / "filtered_feature_bc_matrix")
    _same_as_r(load_visium(bundle, filter_by_tissue=False), REF["raw_unfiltered"])  # 30
