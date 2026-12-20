"""find_markers on an assay that holds only some of the object's cells (#189).

`merge` keeps an assay only one object has, over that object's cells.
find_markers took column positions from the object's cell list, so on such an
assay it compared other cells than the ones asked for, or ran off the end, and a
group with no cells in the assay could get a full table.

Checked against Seurat 6.0.1: `tests/data/make_merge_r_reference.R` merged 25
cells without a protein assay and 80 with one, in that order. The numbers for
every test are then checked to be the assay's own, whatever the merge order.

Regenerate with:

    Rscript tests/data/make_merge_r_reference.R
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.lazy import write_lazy_matrix
from truecell.markers import _TESTS

DATA = Path(__file__).parent / "data"
R = json.loads((DATA / "merge_r_reference.json").read_text())["markers"]
PROTEINS = [f"P{i}" for i in range(1, 7)]
EVERY = {"assay": "ADT", "logfc_threshold": 0, "min_pct": 0}


def _object(cells, project):
    genes = [f"g{i}" for i in range(12)]
    counts = np.random.default_rng(len(cells)).poisson(2, (12, len(cells))).astype(float)
    return tc.create_truecell_object(sp.csc_matrix(counts), feature_names=genes,
                                     cell_names=list(cells), project=project)


def _with_protein(use_v5=True):
    obj = _object(R["cells_with"], "M2")
    make = tc.create_assay5_object if use_v5 else tc.create_assay_object
    obj.assays["ADT"] = make(counts=sp.csc_matrix(np.asarray(R["counts"], dtype=float)),
                             feature_names=PROTEINS, cell_names=list(R["cells_with"]))
    tc.normalize_data(obj, assay="ADT")
    return obj


def _labelled(obj):
    ident = dict(zip(R["cells_without"] + R["cells_with"], R["idents"]))
    obj.idents = [ident[c] for c in obj.cell_names()]
    # A covariate and a replicate that follow the cell, not its position.
    number = {c: i for i, c in enumerate(R["cells_without"] + R["cells_with"])}
    obj.meta_data["depth"] = [float(number[c] * 37 % 11) for c in obj.cell_names()]
    # Not number % 3: a shift by 25 cells would only rename those donors.
    obj.meta_data["donor"] = [f"d{number[c] * 37 % 11 % 3}" for c in obj.cell_names()]
    return obj


def _merged(order, use_v5=True):
    plain, protein = _object(R["cells_without"], "M1"), _with_protein(use_v5)
    if order == "alone":
        return _labelled(protein)
    return _labelled(plain.merge(protein) if order == "second" else protein.merge(plain))


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("groups, test", [
    ("x_y", "wilcox"), ("x_y", "t"), ("x_rest", "wilcox"), ("x_rest", "t"), ("x_py", "wilcox")])
def test_the_table_is_seurats(groups, test, use_v5):
    want = pd.DataFrame(R[groups][test]).set_index("genes")
    other = {"x_y": "y", "x_rest": None, "x_py": ["p", "y"]}[groups]
    got = tc.find_markers(_merged("second", use_v5), "x", other, test_use=test, **EVERY)
    assert list(got.index) == list(want.index)
    for col in want.columns:
        np.testing.assert_allclose(got[col], want[col], rtol=1e-9, err_msg=col)


@pytest.mark.parametrize("order", ["first", "second"])
@pytest.mark.parametrize("test", _TESTS)
def test_the_merge_order_does_not_change_any_test(test, order):
    """Also the tests that read counts, a covariate or the cell's sample."""
    kwargs = dict(EVERY, test_use=test)
    if test == "deseq2":
        pytest.importorskip("pydeseq2")
        kwargs["sample_col"] = "donor"
    if test in ("LR", "negbinom", "poisson", "mast"):
        kwargs["latent_vars"] = ["depth"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = tc.find_markers(_merged("alone"), "x", "y", **kwargs)
        got = tc.find_markers(_merged(order), "x", "y", **kwargs)
    assert len(want) == len(PROTEINS)
    pd.testing.assert_frame_equal(got, want)


def test_deseq2_keeps_each_cell_in_its_group():
    """Groups of 30 and 50: with two of one size, swapping them hides."""
    pytest.importorskip("pydeseq2")
    from truecell._deseq2 import wald_pvalues

    ident = dict(zip(R["cells_without"] + R["cells_with"], R["idents"]))
    counts = pd.DataFrame(np.asarray(R["counts"], dtype=int).T, index=R["cells_with"],
                          columns=PROTEINS)
    want = wald_pvalues(counts, np.array([ident[c] == "x" for c in counts.index]))
    got = tc.find_markers(_merged("second"), "x", ["y", "z"], test_use="deseq2", **EVERY)
    # An NA p-value, a Cook's outlier, is 1 in find_markers.
    np.testing.assert_allclose(got["p_val"], want[got.index].fillna(1.0), rtol=1e-6)


@pytest.mark.parametrize("order", ["first", "second"])
def test_downsampling_takes_the_assays_cells(order):
    """20 cells of "x or p" are 20 of x: p has none to give."""
    kwargs = dict(EVERY, max_cells_per_ident=20)
    want = tc.find_markers(_merged("alone"), "x", "y", **kwargs)
    pd.testing.assert_frame_equal(
        tc.find_markers(_merged(order), ["p", "x"], "y", **kwargs), want)


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("order", ["first", "second"])
@pytest.mark.parametrize("ident_1, ident_2, named", [
    ("p", "x", "with ident p"), ("x", "p", "with ident p"), ("p", None, "with ident p"),
    (["x", "y", "z"], None, r"outside ident \['x', 'y', 'z'\]")])
def test_a_group_the_assay_has_no_cells_of_stops(ident_1, ident_2, named, order, use_v5):
    assert all("not present in the data requested" in said for said in R["stopped"].values())
    with pytest.raises(ValueError, match=rf"No cells {named} are in assay 'ADT', which holds "
                                         r"80 of the object's 105 cells"):
        tc.find_markers(_merged(order, use_v5), ident_1, ident_2, **EVERY)


@pytest.mark.parametrize("order", ["first", "second"])
def test_find_all_markers_leaves_out_the_cluster_the_assay_has_no_cells_of(order):
    kwargs = dict(EVERY, return_thresh=None)
    with pytest.warns(RuntimeWarning, match="when testing p versus all: No cells") as caught:
        got = tc.find_all_markers(_merged(order), **kwargs)
    assert len(caught) == 1
    assert list(got["cluster"].unique()) == R["all_clusters"] == ["x", "y", "z"]
    pd.testing.assert_frame_equal(got, tc.find_all_markers(_merged("alone"), **kwargs))


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("order", ["first", "second"])
def test_find_conserved_markers_uses_the_assays_cells(order, use_v5):
    want = tc.find_conserved_markers(_merged("alone"), "x", "donor", ident_2="y", **EVERY)
    got = tc.find_conserved_markers(_merged(order, use_v5), "x", "donor", ident_2="y", **EVERY)
    pd.testing.assert_frame_equal(got.loc[want.index], want)


@pytest.mark.parametrize("use_v5", [True, False])
def test_find_conserved_markers_skips_a_level_without_the_assay(use_v5):
    merged = _merged("second", use_v5)
    without = set(R["cells_without"])
    merged.meta_data["batch"] = ["M1" if c in without else f"M2{i % 2}"
                                 for i, c in enumerate(merged.cell_names())]
    merged.idents = ["xy"[i % 2] if c in without else str(merged.idents[i])
                     for i, c in enumerate(merged.cell_names())]
    with pytest.warns(RuntimeWarning, match=r"Skipping batch='M1': No cells with ident x") as got:
        table = tc.find_conserved_markers(merged, "x", "batch", ident_2="y", **EVERY)
    assert len(got) == 1
    assert {"M20_p_val", "M21_p_val"} <= set(table.columns)
    assert "M1_p_val" not in table.columns


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("order", ["first", "second"])
def test_subset_keeps_the_cells_each_assay_has(order, use_v5):
    """A v3 assay stopped at the first cell it did not have."""
    merged = _merged(order, use_v5)
    held = set(R["cells_with"])
    for cells in (merged.cell_names()[15:95], R["cells_without"][:5]):
        sub = merged.subset(cells=cells)
        assert sub.assays["RNA"].cells() == sub.cell_names() == cells
        want = [c for c in cells if c in held]
        assert sub.assays["ADT"].cells() == want
        column = {c: i for i, c in enumerate(R["cells_with"])}
        np.testing.assert_array_equal(
            np.asarray(sub.assays["ADT"].layer_data("counts").todense()),
            np.asarray(R["counts"], dtype=float)[:, [column[c] for c in want]])


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("marker_call", [
    lambda o: tc.find_markers(o, "x", "y", **EVERY),
    lambda o: tc.find_all_markers(o, **EVERY),
    lambda o: tc.find_conserved_markers(o, "x", "donor", ident_2="y", **EVERY)])
def test_an_assay_named_unlike_the_object_is_not_read_by_position(marker_call, use_v5):
    obj = _merged("alone")
    make = tc.create_assay5_object if use_v5 else tc.create_assay_object
    obj.assays["ADT"] = make(counts=obj.assays["ADT"].layer_data("counts"),
                             feature_names=PROTEINS)
    with pytest.raises(ValueError, match=rf"the assay names its cells 'cell_0', ... and the "
                                         rf"object '{R['cells_with'][0]}'"):
        marker_call(obj)


@pytest.mark.parametrize("test", ["wilcox", "negbinom"])
def test_an_on_disk_layer_is_read_by_name_too(test, tmp_path):
    merged = _merged("second")
    assay = merged.assays["ADT"]
    for layer in list(assay.layers):
        assay.layers[layer] = write_lazy_matrix(assay.layers[layer], tmp_path / layer)
    pd.testing.assert_frame_equal(
        tc.find_markers(merged, "x", "y", test_use=test, **EVERY),
        tc.find_markers(_merged("alone"), "x", "y", test_use=test, **EVERY))


def _with_layer_over(layer, keep):
    """The assay with ``layer`` over some of its cells, in another order."""
    obj = _merged("alone")
    old = obj.assays["ADT"]
    cells = {name: list(old.cells()) for name in old.layers}
    cells[layer] = [c for c in reversed(old.cells()) if c in set(keep)]
    obj.assays["ADT"] = tc.Assay5(
        layers={name: old.layer_data(name, cells=cells[name]) for name in old.layers},
        feature_names=old.features(), cell_names=old.cells(), layer_cells=cells)
    return obj


@pytest.mark.parametrize("layer, test", [
    ("data", "wilcox"), ("data", "LR"), ("counts", "negbinom"), ("counts", "deseq2")])
def test_a_layer_with_its_own_cells_is_read_by_its_own_names(layer, test):
    if test == "deseq2":
        pytest.importorskip("pydeseq2")
    ident = dict(zip(R["cells_without"] + R["cells_with"], R["idents"]))
    obj = _with_layer_over(layer, [c for c in R["cells_with"] if ident[c] != "z"])
    # The covariate goes with the cell, so the columns must keep the cells' order.
    kwargs = dict(EVERY, test_use=test)
    if test in ("LR", "negbinom"):
        kwargs["latent_vars"] = ["depth"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = tc.find_markers(_merged("alone"), "x", "y", **kwargs)
        got = tc.find_markers(obj, "x", "y", **kwargs)
    pd.testing.assert_frame_equal(got, want)
    what = "layer tested" if layer == "data" else "counts layer"
    with pytest.raises(ValueError, match=rf"20 of the 20 cells compared are not in the {what}"
                                         if test != "deseq2" else
                                         rf"20 of the 50 cells compared are not in the {what}"):
        tc.find_markers(obj, "x", "z", test_use=test, **EVERY)
