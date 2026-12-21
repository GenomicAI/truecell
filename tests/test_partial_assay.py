"""Functions on an assay that holds only some of the object's cells (#189).

`merge` keeps an assay only one object has, over that object's cells.
find_markers, do_heatmap and calc_perturb_sig took column positions from the
object's cell list, so on such an assay they read other cells than the ones
asked for, or ran off the end, and a group with no cells in the assay could get
a full table. subset, and merging again, failed on such v3 assays.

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
REFERENCE = json.loads((DATA / "merge_r_reference.json").read_text())
R, PLOTS = REFERENCE["markers"], REFERENCE["plots"]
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
def test_a_merge_split_by_object_merges_again(use_v5):
    """One part has no protein cells. For v3 that read as an assay without
    counts, and the merge stopped. Seurat keeps the protein over its 80 cells."""
    merged = _merged("second", use_v5)
    without = set(R["cells_without"])
    merged.meta_data["half"] = [f"M1{i % 2}" if c in without else "M2"
                                for i, c in enumerate(merged.cell_names())]
    parts = tc.split_object(merged, "half")
    again = parts["M10"].merge([parts["M2"], parts["M11"]])
    assert again.assays["ADT"].cells() == R["cells_with"]
    assert again.assays["ADT"].features() == PROTEINS
    for layer in ("counts", "data"):
        np.testing.assert_array_equal(
            again.assays["ADT"].layer_data(layer).toarray(),
            merged.assays["ADT"].layer_data(layer).toarray())
    both_without = parts["M10"].merge(parts["M11"])
    assert both_without.assays["ADT"].cells() == []
    assert both_without.assays["ADT"].features() == PROTEINS
    pd.testing.assert_frame_equal(
        tc.find_markers(_labelled(again), "x", "y", **EVERY),
        tc.find_markers(_merged("alone"), "x", "y", **EVERY))


@pytest.mark.parametrize("use_v5", [True, False])
def test_subset_takes_the_features_each_assay_has(use_v5):
    merged = _merged("second", use_v5)
    both = merged.subset(features=["g2", "P1"])
    assert both.assays["RNA"].features() == ["g2"]
    assert both.assays["ADT"].features() == ["P1"]
    rna = merged.subset(features=["g2", "g1"])
    assert sorted(rna.assays["RNA"].features()) == ["g1", "g2"]
    assert rna.assays["ADT"].features() == []
    assert rna.assays["ADT"].cells() == R["cells_with"]
    fewer = rna.subset(cells=merged.cell_names()[15:60])
    assert fewer.assays["ADT"].cells() == R["cells_with"][:35]
    assert fewer.assays["ADT"].layer_data("counts").shape == (0, 35)
    again = rna.merge(_with_protein(use_v5).rename_cells([f"n{i}" for i in range(80)]))
    counts = again.assays["ADT"].layer_data("counts").toarray()
    assert again.assays["ADT"].features() == PROTEINS
    np.testing.assert_array_equal(counts, np.hstack([np.zeros((6, 80)), np.asarray(R["counts"])]))


def test_a_v3_subset_still_refuses_names_nothing_has():
    merged = _merged("second", use_v5=False)
    # list.index's ValueError: "'nope' is not in list" up to Python 3.13,
    # "list.index(x): x not in list" from 3.14. Match what both say.
    with pytest.raises(ValueError, match="not in list"):
        merged.subset(features=["g2", "nope"])
    merged.meta_data.index = [f"s_{c}" for c in merged.cell_names()]
    with pytest.raises(ValueError, match="not in list"):
        merged.subset(cells=merged.cell_names()[:30])


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("marker_call", [
    lambda o: tc.find_markers(o, "x", "y", **EVERY),
    lambda o: tc.find_all_markers(o, **EVERY),
    lambda o: tc.find_conserved_markers(o, "x", "donor", ident_2="y", **EVERY)])
def test_an_assay_named_unlike_the_object_is_not_read_by_position(marker_call, use_v5):
    obj = _merged("alone")
    make = tc.create_assay5_object if use_v5 else tc.create_assay_object
    obj.assays["ADT"] = make(counts=obj.assays["ADT"].layer_data("counts"),
                             feature_names=PROTEINS,
                             cell_names=list(np.array([f"cell_{i}" for i in range(80)])))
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
    # Exactly: the same numbers in the same order. deseq2's p-values, near 1e-27,
    # move by only a few parts in a million when other cells' counts are read.
    pd.testing.assert_frame_equal(got, want, check_exact=True)
    # The count-based tests test counts (#176), so every test checks the layer it
    # tests for the groups' cells before anything is computed.
    what = "layer tested" if layer == "data" else "counts layer"
    with pytest.raises(ValueError, match=rf"20 of the 20 cells compared are not in the {what}"):
        tc.find_markers(obj, "x", "z", test_use=test, **EVERY)



def test_fc_layer_is_read_by_its_own_names_too():
    """The fold change comes from fc_layer (#176), found by name there as well."""
    ident = dict(zip(R["cells_without"] + R["cells_with"], R["idents"]))
    obj = _with_layer_over("counts", [c for c in R["cells_with"] if ident[c] != "z"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = tc.find_markers(_merged("alone"), "x", "y", fc_layer="counts", **EVERY)
        got = tc.find_markers(obj, "x", "y", fc_layer="counts", **EVERY)
    pd.testing.assert_frame_equal(got, want, check_exact=True)
    with pytest.raises(ValueError, match=r"20 of the 20 cells compared are not in the "
                                         r"'counts' layer the fold change comes from"):
        tc.find_markers(obj, "x", "z", fc_layer="counts", **EVERY)

# do_heatmap and calc_perturb_sig ------------------------------------------------


def _scaled(obj):
    tc.scale_data(obj, assay="ADT", features=PROTEINS)
    return obj


def _heatmap(obj, **kwargs):
    """The values drawn, a column per cell, and the group labels on the bar."""
    plt = pytest.importorskip("matplotlib.pyplot")
    fig = tc.do_heatmap(obj, PROTEINS, assay="ADT", **kwargs)
    try:
        return (np.asarray(fig.axes[1].images[0].get_array()),
                [text.get_text() for text in fig.axes[0].texts])
    finally:
        plt.close(fig)


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("order", ["first", "second"])
def test_do_heatmap_draws_seurats_cells_and_values(order, use_v5):
    """The 80 cells with the protein, by group, each group in the assay's order."""
    values, groups = _heatmap(_merged(order, use_v5), layer="data")
    np.testing.assert_allclose(values, np.asarray(PLOTS["heatmap_values"]), rtol=1e-10)
    # Seurat also labels "p", which has no cell here, over an empty gap.
    assert groups == ["x", "y", "z"] == PLOTS["heatmap_levels"][1:]


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("order", ["first", "second"])
def test_do_heatmap_draws_what_the_assay_alone_draws(order, use_v5):
    values, _ = _heatmap(_scaled(_merged(order, use_v5)))
    want, _ = _heatmap(_scaled(_merged("alone", use_v5)))
    assert values.shape == (len(PROTEINS), 80)
    np.testing.assert_array_equal(values, want)


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("order", ["first", "second"])
def test_do_heatmap_finds_the_cells_asked_for_by_name(order, use_v5):
    cells = R["cells_with"][::-3]
    values, _ = _heatmap(_scaled(_merged(order, use_v5)), cells=cells)
    want, _ = _heatmap(_scaled(_merged("alone", use_v5)), cells=cells)
    assert values.shape == (len(PROTEINS), len(cells))
    np.testing.assert_array_equal(values, want)


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("order", ["first", "second"])
def test_do_heatmap_stops_for_a_cell_without_the_assay(order, use_v5):
    assert "subscript out of bounds" in PLOTS["heatmap_stopped"]
    cells = [R["cells_with"][0], R["cells_without"][3], R["cells_with"][9]]
    with pytest.raises(ValueError, match=r"1 of the cells to draw are not in layer "
                                         r"'scale.data' of assay 'ADT', which holds 80 "
                                         r"of the object's 105 cells: \['R004'\]"):
        _heatmap(_scaled(_merged(order, use_v5)), cells=cells)


def test_do_heatmap_reads_a_layer_by_its_own_cell_names():
    obj = _scaled(_merged("alone"))
    want, _ = _heatmap(obj)
    old = obj.assays["ADT"]
    backwards = list(reversed(old.cells()))
    obj.assays["ADT"] = tc.Assay5(
        layers={name: old.layer_data(name, cells=backwards if name == "scale.data" else None)
                for name in old.layers},
        feature_names=old.features(), cell_names=old.cells(),
        layer_cells={name: backwards if name == "scale.data" else old.cells()
                     for name in old.layers})
    got, _ = _heatmap(obj)
    np.testing.assert_array_equal(got, want)


def test_do_heatmap_refuses_an_assay_named_unlike_the_object():
    obj = _merged("alone")
    obj.assays["ADT"] = tc.create_assay5_object(
        counts=obj.assays["ADT"].layer_data("counts"), feature_names=PROTEINS,
        cell_names=[f"cell_{i}" for i in range(80)])
    with pytest.raises(ValueError, match=r"Assay 'ADT' has cells the object does not: "
                                         r"\['cell_0'"):
        _heatmap(obj, layer="counts")


def _screen(obj):
    """Seurat's embedding and guide labels, both following the cell's number."""
    number = {c: k + 1 for k, c in enumerate(R["cells_without"] + R["cells_with"])}
    k = np.array([number[c] for c in obj.cell_names()], dtype=float)
    obj.reductions["emb"] = tc.DimReduc(
        cell_embeddings=np.c_[(k * 37) % 101 / 10, (k * k * 13) % 97 / 10 + k / 1000],
        cell_names=obj.cell_names(), key="emb_")
    obj.meta_data["guide"] = ["NT" if number[c] % 2 else "KO" for c in obj.cell_names()]
    return obj


def _signature(obj):
    tc.calc_perturb_sig(obj, assay="ADT", features=PROTEINS, labels="guide",
                        reduction="emb", ndims=2, num_neighbors=5)
    prtb = obj.assays["PRTB"]
    return prtb.cells(), np.asarray(prtb.layer_data("data").todense())


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("order", ["first", "second"])
def test_calc_perturb_sig_stops_as_seurat_does_then_runs_on_the_assays_cells(order, use_v5):
    assert "subscript out of bounds" in PLOTS["perturb_stopped"]
    merged = _screen(_merged(order, use_v5))
    with pytest.raises(ValueError, match=r"needs every cell of the object in layer 'data' of "
                                         r"assay 'ADT', as Seurat's CalcPerturbSig does\. It "
                                         r"lacks 25 of the 105: \['R001'"):
        _signature(merged)
    cells, values = _signature(merged.subset(cells=R["cells_with"]))
    assert cells == PLOTS["prtb_cells"]
    np.testing.assert_allclose(values, np.asarray(PLOTS["prtb"]), rtol=0, atol=1e-12)


@pytest.mark.parametrize("backwards", ["layer", "reduction"])
def test_calc_perturb_sig_finds_cells_by_name(backwards):
    """An assay layer or a reduction may hold the cells in its own order."""
    want = _signature(_screen(_merged("alone")))
    obj = _screen(_merged("alone"))
    if backwards == "layer":
        obj = _screen(_with_layer_over("data", R["cells_with"]))
    else:
        emb = obj.reductions["emb"]
        obj.reductions["emb"] = tc.DimReduc(cell_embeddings=emb.cell_embeddings[::-1],
                                            cell_names=emb.cells()[::-1], key="emb_")
    got = _signature(obj)
    assert got[0] == want[0]
    np.testing.assert_array_equal(got[1], want[1])


def test_calc_perturb_sig_stops_for_a_split_with_no_value():
    """As after a merge where only one object had the column. Seurat stops with
    "Cannot find the following identities in the object: NA"; the cells used to
    get a signature of 0."""
    obj = _screen(_merged("alone"))
    obj.meta_data["replicate"] = [None if i % 4 == 0 else f"r{i % 2}" for i in range(80)]
    with pytest.raises(ValueError, match=r"'replicate' has no value for 20 of the 80 cells"):
        tc.calc_perturb_sig(obj, assay="ADT", features=PROTEINS, labels="guide",
                            reduction="emb", ndims=2, num_neighbors=5, split_by="replicate")


def test_calc_perturb_sig_stops_for_a_reduction_without_every_cell():
    obj = _screen(_merged("alone"))
    emb = obj.reductions["emb"]
    obj.reductions["emb"] = tc.DimReduc(cell_embeddings=emb.cell_embeddings[:70],
                                        cell_names=emb.cells()[:70], key="emb_")
    with pytest.raises(ValueError, match=r"in reduction 'emb'.* It lacks 10 of the 80"):
        _signature(obj)
