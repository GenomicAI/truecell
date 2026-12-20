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


def test_the_h5_file_is_the_one_read_when_both_are_there(tmp_path, monkeypatch):
    from truecell import io

    bundle = _copy(tmp_path)
    calls = []
    real = io.read_10x_h5
    monkeypatch.setattr(io, "read_10x_h5", lambda *a, **k: calls.append(a) or real(*a, **k))
    load_visium(bundle)
    assert calls and Path(calls[0][0]).name == "filtered_feature_bc_matrix.h5"


def test_without_h5py_the_folder_is_read_and_an_h5_alone_says_what_is_missing(tmp_path,
                                                                              monkeypatch):
    monkeypatch.setitem(sys.modules, "h5py", None)
    _same_as_r(load_visium(_copy(tmp_path / "a")), REF["default"])
    with pytest.raises(ImportError, match="needs h5py"):
        load_visium(_copy(tmp_path / "b", ["filtered_feature_bc_matrix"]))


def test_filename_names_another_h5_file(tmp_path):
    bundle = _copy(tmp_path, ["filtered_feature_bc_matrix"])
    (bundle / "filtered_feature_bc_matrix.h5").rename(bundle / "raw_feature_bc_matrix.h5")
    _same_as_r(load_visium(bundle, filename="raw_feature_bc_matrix.h5"), REF["default"])
    with pytest.raises(FileNotFoundError, match="No missing.h5"):
        load_visium(bundle, filename="missing.h5")
    folder = _copy(tmp_path / "folder", ["filtered_feature_bc_matrix.h5"])
    with pytest.raises(FileNotFoundError, match="No raw_feature_bc_matrix.h5"):
        load_visium(folder, filename="raw_feature_bc_matrix.h5")   # no quiet fallback
    _same_as_r(load_visium(folder, filename="filtered_feature_bc_matrix.h5"), REF["default"])


def test_no_matrix_at_all_names_both_places(tmp_path):
    bundle = _copy(tmp_path, ["filtered_feature_bc_matrix", "filtered_feature_bc_matrix.h5"])
    with pytest.raises(FileNotFoundError,
                       match=r"No filtered_feature_bc_matrix\.h5 or filtered_feature_bc_matrix/"):
        load_visium(bundle)


def test_an_h5_with_two_feature_types_is_read_whole_as_the_folder_is(tmp_path):
    """Every feature is read into one counts layer, in file order, whatever its type,
    as from the folder (read_10x_h5 would split them by type). Seurat keeps the same
    12 features in its Spatial assay, as two layers, ``counts.Gene Expression`` and
    ``counts.Antibody Capture``."""
    import h5py

    bundle = _copy(tmp_path, ["filtered_feature_bc_matrix"])
    h5 = bundle / "filtered_feature_bc_matrix.h5"
    with h5py.File(h5, "a") as f:
        types = f["matrix/features/feature_type"][()]
        types[-2:] = b"Antibody Capture"
        del f["matrix/features/feature_type"]
        f["matrix/features/feature_type"] = types
    obj = load_visium(bundle)
    _same_as_r(obj, REF["default"])
