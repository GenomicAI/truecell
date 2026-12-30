"""Functions on an assay that holds only some of the object's cells (#189).

`merge` keeps an assay only one object has, over that object's cells.
find_markers, do_heatmap and calc_perturb_sig took column positions from the
object's cell list, so on such an assay they read other cells than the ones
asked for, or ran off the end, and a group with no cells in the assay could get
a full table. subset, and merging again, failed on such v3 assays.

run_pca, run_ica, run_spca and glm_pca named the rows of a reduction on such an
assay with the object's cells, and stopped (#295). They now name them with the
layer's, as Seurat's RunPCA does; subset, fetch_data, as_anndata and dim_heatmap
find a
reduction's rows by cell name, and the functions that pair its rows with the
object's cells by position stop and say how to cut the object down to them.

aggregate_expression, average_expression, vln_plot, ridge_plot, dot_plot,
feature_plot, feature_scatter, add_module_score and fetch_data read such an
assay's columns as the object's cells, and stopped (#304). They now find the
cells by name, as Seurat does.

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
        want = [c for c in cells if c in held]
        if not want:
            with pytest.warns(UserWarning, match="ADT assay doesn't leave any cells"):
                sub = merged.subset(cells=cells)
            assert list(sub.assays) == ["RNA"]
            merged.active_assay = "ADT"
            with pytest.raises(ValueError, match="No cells left in the default assay, 'ADT'"):
                merged.subset(cells=cells)
            continue
        sub = merged.subset(cells=cells)
        assert sub.assays["RNA"].cells() == sub.cell_names() == cells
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
    with pytest.warns(UserWarning, match="ADT assay doesn't leave any cells"):
        parts = tc.split_object(merged, "half")
    again = parts["M10"].merge([parts["M2"], parts["M11"]])
    assert again.assays["ADT"].cells() == R["cells_with"]
    assert again.assays["ADT"].features() == PROTEINS
    for layer in ("counts", "data"):
        np.testing.assert_array_equal(
            again.assays["ADT"].layer_data(layer).toarray(),
            merged.assays["ADT"].layer_data(layer).toarray())
    assert list(parts["M10"].merge(parts["M11"]).assays) == ["RNA"]
    pd.testing.assert_frame_equal(
        tc.find_markers(_labelled(again), "x", "y", **EVERY),
        tc.find_markers(_merged("alone"), "x", "y", **EVERY))


@pytest.mark.parametrize("use_v5", [True, False])
def test_subset_takes_the_features_each_assay_has(use_v5):
    merged = _merged("second", use_v5)
    both = merged.subset(features=["g2", "P1"])
    assert both.assays["RNA"].features() == ["g2"]
    assert both.assays["ADT"].features() == ["P1"]
    # An assay with none of the features goes, as in Seurat. This test once wanted it kept
    # empty, and its cells at 0 for every protein after the merge below (#452).
    with pytest.warns(UserWarning, match="ADT assay has none of the features asked for"):
        rna = merged.subset(features=["g2", "g1"])
    assert sorted(rna.assays["RNA"].features()) == ["g1", "g2"]
    assert list(rna.assays) == ["RNA"]
    again = rna.merge(_with_protein(use_v5).rename_cells([f"n{i}" for i in range(80)]))
    protein = again.assays["ADT"]
    assert protein.features() == PROTEINS
    assert protein.cells() == [f"n{i}" for i in range(80)]
    np.testing.assert_array_equal(protein.layer_data("counts").toarray(), np.asarray(R["counts"]))


@pytest.mark.parametrize("use_v5", [True, False])
def test_subset_leaves_out_a_name_nothing_has_and_refuses_when_that_is_all(use_v5):
    merged = _merged("second", use_v5)
    assert merged.subset(features=["g2", "nope"]).assays["RNA"].features() == ["g2"]
    with pytest.raises(KeyError, match="None of the features provided found in this assay"):
        merged.subset(features=["nope"])
    merged.meta_data.index = [f"s_{c}" for c in merged.cell_names()]
    with pytest.raises(KeyError, match="None of the cells provided found in this assay"):
        merged.subset(cells=merged.cell_names()[:30])


def _store_unchecked(obj, assay):
    """Storing an assay of other cells raises; an object an older truecell saved may hold one."""
    with pytest.raises(ValueError, match="Cannot add new cells: assay 'ADT' has 80 cell"):
        obj.assays["ADT"] = assay
    assay.key = "adt_"
    dict.__setitem__(obj.assays, "ADT", assay)


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("marker_call", [
    lambda o: tc.find_markers(o, "x", "y", **EVERY),
    lambda o: tc.find_all_markers(o, **EVERY),
    lambda o: tc.find_conserved_markers(o, "x", "donor", ident_2="y", **EVERY)])
def test_an_assay_named_unlike_the_object_is_not_read_by_position(marker_call, use_v5):
    obj = _merged("alone")
    make = tc.create_assay5_object if use_v5 else tc.create_assay_object
    _store_unchecked(obj, make(counts=obj.assays["ADT"].layer_data("counts"),
                               feature_names=PROTEINS,
                               cell_names=list(np.array([f"cell_{i}" for i in range(80)]))))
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
    _store_unchecked(obj, tc.create_assay5_object(
        counts=obj.assays["ADT"].layer_data("counts"), feature_names=PROTEINS,
        cell_names=[f"cell_{i}" for i in range(80)]))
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


# Reductions on the assay (#295) ------------------------------------------------

REDUCTIONS = REFERENCE["reductions"]


def _signs_matched(got, want):
    """``got`` with each column's sign turned to agree with ``want``'s.

    The sign of a component is arbitrary, and the two tools pin it differently.
    """
    got = np.asarray(got, dtype=float)
    return got * np.sign((got * np.asarray(want)).sum(axis=0))


def _with_pca(order, use_v5=True):
    obj = _scaled(_merged(order, use_v5))
    tc.run_pca(obj, assay="ADT", features=PROTEINS, n_pcs=3)
    return obj


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("order", ["first", "second"])
def test_run_pca_is_seurats_over_the_assays_cells(order, use_v5):
    """RunPCA names the rows with the 80 cells that have the assay; it stopped here."""
    obj = _with_pca(order, use_v5)
    pca = obj.reductions["pca"]
    assert pca.cells() == obj.assays["ADT"].cells() == REDUCTIONS["pca_cells"]
    assert len(obj.cell_names()) == 105
    scaled = obj.assays["ADT"].layer_data("scale.data" if use_v5 else "scale_data")
    scaled = scaled.toarray() if sp.issparse(scaled) else np.asarray(scaled)
    np.testing.assert_allclose(scaled, np.asarray(REDUCTIONS["scaled"]), atol=1e-10)
    want = np.asarray(REDUCTIONS["pca_embeddings"])
    np.testing.assert_allclose(_signs_matched(pca.cell_embeddings, want), want, atol=1e-8)
    loadings = np.asarray(REDUCTIONS["pca_loadings"])
    assert pca.features() == REDUCTIONS["pca_features"]
    np.testing.assert_allclose(_signs_matched(pca.feature_loadings, loadings), loadings, atol=1e-8)
    np.testing.assert_allclose(pca.stdev, REDUCTIONS["pca_stdev"], rtol=1e-8)


@pytest.mark.parametrize("use_v5", [True, False])
def test_run_ica_and_glm_pca_name_the_assays_cells(use_v5):
    obj = _with_pca("second", use_v5)
    tc.run_ica(obj, assay="ADT", features=PROTEINS, nics=3)
    assert obj.reductions["ica"].cells() == REDUCTIONS["ica_cells"]
    # GLM-PCA is not Seurat's; it fits the same 80 cells' counts.
    tc.glm_pca(obj, assay="ADT", features=PROTEINS, n_components=2, layer="counts")
    assert obj.reductions["glmpca"].cells() == REDUCTIONS["pca_cells"]


def _graph(cells):
    """Each cell joined to the next, as a Graph over ``cells`` in that order."""
    from truecell.graph import Graph

    n = len(cells)
    ring = sp.csc_matrix((np.ones(n), (np.arange(n), (np.arange(n) + 1) % n)), shape=(n, n))
    return Graph(ring + ring.T, cell_names=list(cells), assay_used="ADT")


@pytest.mark.parametrize("use_v5", [True, False])
def test_run_spca_reads_the_graph_by_cell_name(use_v5):
    """The same graph stored with its cells in another order gives the same sPCA.

    Seurat multiplies by position, so it would pair each cell with another's edges.
    """
    from truecell.graph import Graph

    obj = _with_pca("second", use_v5)
    cells = obj.assays["ADT"].cells()
    rng = np.random.default_rng(5)
    weights = sp.random(80, 80, density=0.1, random_state=rng, format="csr")
    weights = weights + weights.T
    obj.graphs["g"] = Graph(weights, cell_names=cells, assay_used="ADT")
    tc.run_spca(obj, graph="g", assay="ADT", features=PROTEINS, npcs=3)
    in_order = obj.reductions["spca"]
    shuffle = rng.permutation(80)
    obj.graphs["g"] = Graph(weights[shuffle][:, shuffle], cell_names=[cells[i] for i in shuffle],
                            assay_used="ADT")
    assert (obj.graphs["g"].tocsr() != weights).nnz  # really stored in another order
    tc.run_spca(obj, graph="g", assay="ADT", features=PROTEINS, npcs=3)
    again = obj.reductions["spca"]
    assert again.cells() == in_order.cells() == cells
    np.testing.assert_allclose(again.cell_embeddings, in_order.cell_embeddings, atol=1e-10)


@pytest.mark.parametrize("use_v5", [True, False])
def test_run_spca_stops_for_a_graph_over_other_cells(use_v5):
    """Seurat stops too: the layer and the graph do not multiply."""
    obj = _with_pca("second", use_v5)
    obj.graphs["all"] = _graph(obj.cell_names())
    with pytest.raises(ValueError, match=r"over 105 cells, but layer 'scale.data' holds 80"):
        tc.run_spca(obj, graph="all", assay="ADT", features=PROTEINS, npcs=3)


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("order", ["first", "second"])
def test_subset_keeps_a_reduction_over_the_cells_it_has(order, use_v5):
    obj = _with_pca(order, use_v5)
    pca = obj.reductions["pca"]
    mixed = R["cells_without"][:10] + R["cells_with"][:15]
    cut = obj.subset(cells=mixed)
    assert cut.reductions["pca"].cells() == REDUCTIONS["subset_pca_cells"]
    rows = [pca.cells().index(c) for c in REDUCTIONS["subset_pca_cells"]]
    np.testing.assert_array_equal(cut.reductions["pca"].cell_embeddings,
                                  pca.cell_embeddings[rows])
    # With none of its cells left, Seurat drops the reduction.
    assert "pca" not in obj.subset(cells=R["cells_without"][:10]).reductions
    assert "pca" not in REDUCTIONS["subset_without_reductions"]


def test_subset_still_refuses_a_reduction_named_unlike_the_object():
    obj = _with_pca("second")
    pca = obj.reductions["pca"]
    obj.reductions["pca"] = tc.DimReduc(cell_embeddings=pca.cell_embeddings,
                                        cell_names=[f"other_{c}" for c in pca.cells()],
                                        key="PC_")
    with pytest.raises(ValueError, match="not in this reduction"):
        obj.subset(cells=obj.cell_names()[:30])


@pytest.mark.parametrize("order", ["first", "second"])
def test_fetch_data_reads_a_reduction_by_cell_name(order):
    obj = _with_pca(order)
    pca = obj.reductions["pca"]
    fetched = obj.fetch_data(["PC_1", "nCount_RNA"])
    assert list(fetched.index) == obj.cell_names()
    # Seurat gives NA to the 25 cells without it (and then, by default, drops
    # rows with nothing but NA, which fetch_data does not do).
    assert sorted(fetched.index[fetched["PC_1"].isna()]) == REDUCTIONS["fetched_na"]
    np.testing.assert_array_equal(fetched.loc[pca.cells(), "PC_1"], pca.cell_embeddings[:, 0])
    whole = obj.fetch_data(["pca"], cells=R["cells_with"][::-1])
    np.testing.assert_array_equal(whole.to_numpy(), pca.cell_embeddings[::-1])


_ON_ROWS = {
    "find_neighbors": lambda o: tc.find_neighbors(o, dims=range(3), k_param=10),
    "run_umap": lambda o: tc.run_umap(o, dims=range(3), n_neighbors=10, seed=1),
    "run_tsne": lambda o: tc.run_tsne(o, dims=range(3), perplexity=5),
    "run_harmony": lambda o: tc.run_harmony(o, group_by="orig.ident", dims=range(3)),
    "find_multi_modal_neighbors": lambda o: tc.find_multi_modal_neighbors(
        o, reduction_list=["pca", "pca"], dims_list=[range(3), range(2)], k_nn=10),
    "dim_plot": lambda o: tc.dim_plot(o, reduction="pca"),
    "feature_plot": lambda o: tc.feature_plot(o, ["P1"], reduction="pca", assay="ADT"),
}


#: Seurat 6.0.1 runs FindNeighbors and RunUMAP on a reduction's cells, and so
#: does Harmony's RunHarmony; RunTSNE stops ("subscript out of bounds"), and
#: FindMultiModalNeighbors and the plots need every cell (#291).
_ON_ITS_CELLS = ("find_neighbors", "run_umap", "run_harmony")


@pytest.mark.parametrize("function", list(_ON_ROWS))
def test_a_reduction_over_some_cells_runs_on_them_or_stops(function):
    """On the 80-cell PCA they run on its 80 cells, as on an object cut down to them."""
    if function == "run_harmony":
        pytest.importorskip("harmonypy")
    obj = _with_pca("second")
    obj.meta_data["orig.ident"] = ["a" if i % 2 else "b" for i in range(105)]
    cut = obj.subset(cells=obj.reductions["pca"].cells())
    if function not in _ON_ITS_CELLS:
        with pytest.raises(ValueError, match=rf"{function} needs a reduction over every "
                                             r"cell, but 'pca' holds 80 of the object's 105"):
            _ON_ROWS[function](obj)
        result = _ON_ROWS[function](cut)          # cut down to those cells, it runs
        if hasattr(result, "savefig"):
            import matplotlib.pyplot as plt
            plt.close(result)
        return
    _ON_ROWS[function](obj)
    _ON_ROWS[function](cut)
    if function == "find_neighbors":
        for name in ("ADT_nn", "ADT_snn") if "ADT_snn" in obj.graphs else ("RNA_nn", "RNA_snn"):
            assert obj.graphs[name].cells() == cut.graphs[name].cells() == cut.cell_names()
            np.testing.assert_array_equal(obj.graphs[name].toarray(), cut.graphs[name].toarray())
    elif function == "run_umap":
        # umap-learn's layout differs run to run here, so only its cells compare.
        assert obj.reductions["umap"].cells() == cut.reductions["umap"].cells()
        assert obj.reductions["umap"].cell_embeddings.shape == (80, 2)
    else:
        assert obj.reductions["harmony"].cells() == cut.reductions["harmony"].cells()
        np.testing.assert_allclose(obj.reductions["harmony"].cell_embeddings,
                                   cut.reductions["harmony"].cell_embeddings)


def test_a_reduction_in_another_order_is_read_by_cell_name():
    """The same cells reversed give each cell its own neighbours, as in Seurat (#291)."""
    obj = _with_pca("alone")
    tc.find_neighbors(obj, dims=range(3), k_param=10)
    want = {k: obj.graphs[k].toarray() for k in obj.graphs}
    pca = obj.reductions["pca"]
    obj.reductions["pca"] = tc.DimReduc(cell_embeddings=pca.cell_embeddings[::-1],
                                        cell_names=pca.cells()[::-1], key="PC_",
                                        assay_used=pca.assay_used)
    obj.graphs.clear()
    tc.find_neighbors(obj, dims=range(3), k_param=10)
    for k, matrix in want.items():
        np.testing.assert_array_equal(obj.graphs[k].toarray(), matrix)


@pytest.mark.parametrize("order", ["first", "second"])
def test_dim_heatmap_finds_the_reductions_cells_by_name(order):
    """The cells PC 1 ranks, read from the layer by name: as the assay alone draws them."""
    plt = pytest.importorskip("matplotlib.pyplot")

    def drawn(obj):
        obj.active_assay = "ADT"
        fig = tc.dim_heatmap(obj, reduction="pca", dims=[1, 2], cells=30)
        try:
            return [np.asarray(ax.images[0].get_array()) for ax in fig.axes if ax.images]
        finally:
            plt.close(fig)

    want = drawn(_with_pca("alone"))
    for got, expected in zip(drawn(_with_pca(order)), want, strict=True):
        np.testing.assert_array_equal(got, expected)
    # The same reduction with its rows stored backwards draws the same cells.
    backwards = _with_pca(order)
    pca = backwards.reductions["pca"]
    backwards.reductions["pca"] = tc.DimReduc(
        cell_embeddings=pca.cell_embeddings[::-1], feature_loadings=pca.feature_loadings,
        cell_names=pca.cells()[::-1], feature_names=pca.features(), key="PC_")
    for got, expected in zip(drawn(backwards), want, strict=True):
        np.testing.assert_array_equal(got, expected)


def test_dim_heatmap_stops_for_cells_the_layer_lacks():
    obj = _with_pca("second")
    tc.normalize_data(obj)
    tc.scale_data(obj, features=obj.assays["RNA"].features()[:5])
    tc.run_pca(obj, features=obj.assays["RNA"].features()[:5], n_pcs=2,
               reduction_name="rna_pca", reduction_key="rnaPC_")
    obj.active_assay = "ADT"
    with pytest.raises(ValueError, match=r"25 of the cells reduction 'rna_pca' ranks are not"):
        tc.dim_heatmap(obj, reduction="rna_pca", dims=1)


@pytest.mark.parametrize("order", ["first", "second"])
def test_subset_puts_a_reduction_stored_backwards_in_the_objects_order(order):
    obj = _with_pca(order)
    pca = obj.reductions["pca"]
    obj.reductions["pca"] = tc.DimReduc(cell_embeddings=pca.cell_embeddings[::-1],
                                        cell_names=pca.cells()[::-1], key="PC_")
    cut = obj.subset(cells=R["cells_without"][:10] + R["cells_with"][:15])
    assert cut.reductions["pca"].cells() == REDUCTIONS["subset_pca_cells"]
    rows = [pca.cells().index(c) for c in REDUCTIONS["subset_pca_cells"]]
    np.testing.assert_array_equal(cut.reductions["pca"].cell_embeddings,
                                  pca.cell_embeddings[rows])


def test_an_empty_subset_stops_as_seurat_does():
    # Seurat 6.0.1: subset(x, cells = character(0)) stops, "No cells found" (#261).
    obj = _with_pca("alone")
    with pytest.raises(ValueError, match="No cells found"):
        obj.subset(cells=[])


@pytest.mark.parametrize("dtype", [np.float32, np.int64, np.bool_])
@pytest.mark.parametrize("order", ["alone", "second"])
def test_fetch_data_keeps_an_embeddings_type(dtype, order):
    """As before; only a cell the reduction lacks turns it into a float, for NaN."""
    obj = _with_pca(order)
    pca = obj.reductions["pca"]
    obj.reductions["pca"] = tc.DimReduc(cell_embeddings=pca.cell_embeddings.astype(dtype),
                                        cell_names=pca.cells(), key="PC_")
    want = dtype if order == "alone" or dtype == np.float32 else np.float64
    assert obj.fetch_data(["PC_1"])["PC_1"].dtype == want
    assert obj.fetch_data(["pca"]).dtypes.eq(want).all()
    assert obj.fetch_data(["pca"], cells=pca.cells()[:5]).dtypes.eq(dtype).all()


def test_fetch_data_still_refuses_a_cell_the_object_lacks():
    obj = _with_pca("second")
    with pytest.raises(KeyError, match=r"1 cell\(s\) not in the object: \['nope'\]"):
        obj.fetch_data(["PC_1"], cells=[R["cells_with"][0], "nope"])


@pytest.mark.parametrize("order", ["second", "alone"])
@pytest.mark.parametrize("backwards", [False, True])
def test_as_anndata_gives_each_cell_its_own_row(order, backwards):
    pytest.importorskip("anndata")
    from truecell.compat.anndata import as_anndata

    obj = _with_pca(order)
    pca = obj.reductions["pca"]
    if backwards:
        obj.reductions["pca"] = tc.DimReduc(cell_embeddings=pca.cell_embeddings[::-1],
                                            cell_names=pca.cells()[::-1], key="PC_")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adata = as_anndata(obj)
    rows = pd.DataFrame(adata.obsm["X_pca"], index=adata.obs_names)
    lacking = REDUCTIONS["fetched_na"] if order == "second" else []
    assert sorted(rows.index[rows[0].isna()]) == lacking
    np.testing.assert_array_equal(rows.loc[pca.cells()].to_numpy(), pca.cell_embeddings)


def test_the_check_names_cells_the_object_does_not_have():
    obj = _with_pca("alone")
    pca = obj.reductions["pca"]
    obj.reductions["pca"] = tc.DimReduc(
        cell_embeddings=np.vstack([pca.cell_embeddings, np.zeros((5, 3))]),
        cell_names=pca.cells() + [f"extra{i}" for i in range(5)], key="PC_")
    with pytest.raises(ValueError, match=r"holds 5 cells the object does not have, "
                                         r"e.g. \['extra0', 'extra1', 'extra2'\]"):
        tc.find_neighbors(obj, dims=range(3), k_param=10)


@pytest.mark.parametrize("keep", [80, 60])
def test_run_pca_names_a_v5_layers_own_cells(keep):
    """A scale.data layer over its own cells, backwards: each row is its cell's."""
    obj = _scaled(_merged("alone"))
    old = obj.assays["ADT"]
    cells = {name: list(old.cells()) for name in old.layers}
    cells["scale.data"] = old.cells()[::-1][:keep]
    obj.assays["ADT"] = tc.Assay5(
        layers={name: old.layer_data(name, cells=cells[name]) for name in old.layers},
        feature_names=old.features(), cell_names=old.cells(), layer_cells=cells,
        layer_features={"scale.data": PROTEINS})
    tc.run_pca(obj, assay="ADT", features=PROTEINS, n_pcs=3)
    pca = obj.reductions["pca"]
    assert pca.cells() == cells["scale.data"]
    scaled = old.layer_data("scale.data")
    scaled = scaled.toarray() if sp.issparse(scaled) else np.asarray(scaled)
    column = {c: i for i, c in enumerate(old.cells())}
    by_name = scaled[:, [column[c] for c in pca.cells()]].T @ pca.feature_loadings
    np.testing.assert_allclose(pca.cell_embeddings, by_name, atol=1e-10)


# The readers of #304: aggregate_expression, average_expression, the expression
# plots, add_module_score and fetch_data ----------------------------------------
#
# Seurat 6.0.1 reads the protein assay's own cells by name in each: a group with
# none of them is left out, and a cell without the assay gets NA. truecell read
# the assay's columns as if they were the object's cells, and stopped on the
# merged object.

READERS = REFERENCE["readers"]


def _frame(values, groups):
    return pd.DataFrame(np.asarray(values, dtype=float), index=PROTEINS, columns=groups)


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("order", ["first", "second"])
def test_aggregate_expression_sums_the_assays_cells(order, use_v5):
    got = tc.aggregate_expression(_merged(order, use_v5), assays="ADT")
    pd.testing.assert_frame_equal(
        got, _frame(READERS["aggregate"], READERS["aggregate_groups"]), check_exact=True)
    pd.testing.assert_frame_equal(got, tc.aggregate_expression(_merged("alone"), assays="ADT"))


@pytest.mark.parametrize("order", ["first", "second"])
def test_aggregate_expression_gives_each_assay_its_own_groups(order):
    both = tc.aggregate_expression(_merged(order), assays=["RNA", "ADT"])
    assert list(both["RNA"].columns) == READERS["aggregate_rna_groups"] == ["p", "x", "y", "z"]
    assert list(both["ADT"].columns) == READERS["aggregate_adt_groups"] == ["x", "y", "z"]
    obj = _merged(order)
    obj.active_assay = "ADT"
    pseudo = tc.aggregate_expression(obj, assays=["RNA", "ADT"], return_object=True)
    assert pseudo.cell_names() == READERS["pseudobulk_cells"]
    assert pseudo.active_assay == "ADT"
    assert pseudo.assays["ADT"].cells() == READERS["pseudobulk_adt_cells"]
    np.testing.assert_allclose(
        np.asarray(pseudo.assays["ADT"].layer_data("data").todense()),
        np.asarray(READERS["pseudobulk_adt_data"]), rtol=1e-12)


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("order", ["first", "second"])
@pytest.mark.parametrize("layer, key", [("data", "average"), ("counts", "average_counts")])
def test_average_expression_averages_the_assays_cells(layer, key, order, use_v5):
    got = tc.average_expression(_merged(order, use_v5), assays="ADT", layer=layer)
    pd.testing.assert_frame_equal(got, _frame(READERS[key], READERS["average_groups"]),
                                  check_exact=False, rtol=1e-12, atol=0)


def test_average_expressions_object_gives_the_assay_its_own_groups():
    obj = tc.average_expression(_merged("second"), assays=["RNA", "ADT"], return_object=True)
    assert obj.cell_names() == ["p", "x", "y", "z"]
    assert obj.assays["ADT"].cells() == READERS["average_object_adt_cells"]
    np.testing.assert_allclose(np.asarray(obj.assays["ADT"].layer_data("data")),
                               np.asarray(READERS["average_object_adt_data"]), rtol=1e-12)


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("order", ["first", "second"])
def test_dot_plot_draws_seurats_numbers(order, use_v5):
    from truecell.plotting import _dot_plot_data

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        groups, avg, pct, scaled, _, _ = _dot_plot_data(
            _merged(order, use_v5), PROTEINS, None, "ADT", None, True, -2.5, 2.5)
    assert groups == ["x", "y", "z"]
    # R's rows run over the proteins within each group.
    shape = (len(groups), len(PROTEINS))
    np.testing.assert_allclose(avg, np.reshape(READERS["dot_avg"], shape).T, rtol=1e-12)
    np.testing.assert_allclose(pct * 100, np.reshape(READERS["dot_pct"], shape).T, rtol=1e-12)
    np.testing.assert_allclose(scaled, np.reshape(READERS["dot_scaled"], shape).T, rtol=1e-10)
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.close(tc.dot_plot(_merged(order, use_v5), PROTEINS, assay="ADT"))


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("order", ["first", "second"])
def test_vln_and_ridge_plot_draw_the_assays_cells(order, use_v5):
    plt = pytest.importorskip("matplotlib.pyplot")
    fig = tc.vln_plot(_merged(order, use_v5), ["P1", "P2"], assay="ADT")
    try:
        ax = fig.axes[0]
        assert [t.get_text() for t in ax.get_xticklabels()] == READERS["violin_groups"]
        from matplotlib.collections import PathCollection

        points = [c for c in ax.collections if isinstance(c, PathCollection)]
        assert sum(len(c.get_offsets()) for c in points) == len(READERS["violin_cells"]) == 80
    finally:
        plt.close(fig)
    fig = tc.ridge_plot(_merged(order, use_v5), "P1", assay="ADT")
    try:
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        assert sorted(labels) == READERS["ridge_groups"] == ["x", "y", "z"]
    finally:
        plt.close(fig)


@pytest.mark.parametrize("order", ["first", "second"])
def test_feature_plot_and_feature_scatter_read_the_assay_by_name(order):
    plt = pytest.importorskip("matplotlib.pyplot")
    obj = _merged(order)
    n = len(obj.cell_names())
    obj.reductions["emb"] = tc.DimReduc(
        cell_embeddings=np.column_stack([np.arange(n), np.arange(n) % 7]).astype(float),
        cell_names=obj.cell_names(), key="emb_")
    fig = tc.feature_plot(obj, "P1", reduction="emb", assay="ADT")
    try:
        # The cells without the assay are drawn in Seurat's NA grey, on top.
        grey = fig.axes[0].collections[-1]
        assert len(grey.get_offsets()) == len(R["cells_without"])
    finally:
        plt.close(fig)
    fig = tc.feature_scatter(obj, "P1", "P2", assay="ADT")
    try:
        drawn = sum(len(c.get_offsets()) for c in fig.axes[0].collections)
        assert drawn == len(R["cells_with"])
    finally:
        plt.close(fig)


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("order", ["first", "second"])
def test_add_module_score_scores_the_assays_cells(order, use_v5):
    kwargs = {"features": [PROTEINS[:3]], "assay": "ADT", "nbin": 3, "ctrl": 2, "name": "M"}
    got = tc.add_module_score(_merged(order, use_v5), **kwargs).meta_data["M1"]
    want = tc.add_module_score(_merged("alone", use_v5), **kwargs).meta_data["M1"]
    assert sorted(got.index[got.isna()]) == READERS["module_na"] == R["cells_without"]
    pd.testing.assert_series_equal(got.loc[want.index], want)


def test_cell_cycle_scoring_stops_on_an_assay_some_cells_lack():
    assert "missing value" in READERS["cell_cycle_stopped"]
    obj = _merged("second")
    before = obj.meta_data.copy()
    with pytest.raises(ValueError, match=r"assay 'ADT' holds 80 of the object's 105 cells"):
        tc.cell_cycle_scoring(obj, s_features=PROTEINS[:3], g2m_features=PROTEINS[3:],
                              assay="ADT", nbin=3, ctrl=2)
    pd.testing.assert_frame_equal(obj.meta_data, before)


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("order", ["first", "second"])
def test_fetch_data_reads_the_active_assay_by_name(order, use_v5):
    obj = _merged(order, use_v5)
    obj.active_assay = "ADT"
    got = obj.fetch_data(["P1", "nCount_RNA"])
    assert list(got.index) == obj.cell_names()
    assert sorted(got.index[got["P1"].isna()]) == READERS["fetched_two_na"]
    # Seurat drops the rows that are NA throughout; fetch_data keeps them.
    held = got.loc[READERS["fetched_one_cells"], "P1"]
    np.testing.assert_allclose(held, READERS["fetched_one"], rtol=1e-12)
    some = [R["cells_without"][2], R["cells_with"][5]]
    assert obj.fetch_data(["P1"], cells=some)["P1"].isna().tolist() == [True, False]


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("order", ["first", "second"])
def test_fetch_data_stops_when_no_cell_asked_for_has_the_assay(order, use_v5):
    # Seurat's FetchData stops rather than give every cell NA; metadata alone is
    # still fetched for those cells.
    stopped = READERS["fetched_none_stopped"]
    assert stopped == "None of the cells requested found in this assay"
    obj = _merged(order, use_v5)
    obj.active_assay = "ADT"
    lacking = R["cells_without"][:3]
    with pytest.raises(ValueError, match=f"^{stopped}: assay 'ADT' holds 80 of the "
                                         r"object's 105 cells, none of the 3 asked for"):
        obj.fetch_data(["P1"], cells=lacking)
    with pytest.raises(ValueError, match=stopped):
        obj.fetch_data(["nCount_RNA", "P1"], cells=lacking)
    assert list(obj.fetch_data(["nCount_RNA"], cells=lacking).index) == lacking


def _unnamed(size, use_v5):
    """The protein assay remade without ``cell_names``: its cells are ``cell_0``, ...

    ``"merged"`` keeps it over 80 of the object's 105 cells; ``"whole"`` puts it
    on an object of those 80 cells, where it was read by position before #304.
    """
    obj = _labelled(_merged("first", use_v5) if size == "merged" else _with_protein(use_v5))
    make = tc.create_assay5_object if use_v5 else tc.create_assay_object
    _store_unchecked(obj, make(counts=sp.csc_matrix(np.asarray(R["counts"], dtype=float)),
                               feature_names=PROTEINS))
    assert obj.assays["ADT"].cells()[0] == "cell_0"
    tc.normalize_data(obj, assay="ADT")
    return obj


def _feature_plot(obj):
    n = len(obj.cell_names())
    obj.reductions["emb"] = tc.DimReduc(
        cell_embeddings=np.column_stack([np.arange(n), np.arange(n) % 7]).astype(float),
        cell_names=obj.cell_names(), key="emb_")
    return tc.feature_plot(obj, "P1", reduction="emb", assay="ADT")


def _fetch(obj):
    obj.active_assay = "ADT"
    return obj.fetch_data(["P1"])


SCORE = {"assay": "ADT", "nbin": 3, "ctrl": 2}
READ_BY_NAME = {
    "aggregate_expression": lambda o: tc.aggregate_expression(o, assays="ADT"),
    "average_expression": lambda o: tc.average_expression(o, assays="ADT"),
    "dot_plot": lambda o: tc.dot_plot(o, PROTEINS, assay="ADT"),
    "vln_plot": lambda o: tc.vln_plot(o, "P1", assay="ADT"),
    "ridge_plot": lambda o: tc.ridge_plot(o, "P1", assay="ADT"),
    "feature_scatter": lambda o: tc.feature_scatter(o, "P1", "P2", assay="ADT"),
    "feature_plot": _feature_plot,
    "add_module_score": lambda o: tc.add_module_score(o, [PROTEINS[:3]], **SCORE),
    "cell_cycle_scoring": lambda o: tc.cell_cycle_scoring(
        o, s_features=PROTEINS[:3], g2m_features=PROTEINS[3:], **SCORE),
    "fetch_data": _fetch,
}


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("size", ["merged", "whole"])
@pytest.mark.parametrize("reader", sorted(READ_BY_NAME))
def test_readers_stop_on_an_assay_not_named_as_the_objects_cells(reader, size, use_v5):
    # Read by name, such an assay would give every cell NaN, or no group at all.
    pytest.importorskip("matplotlib")
    obj = _unnamed(size, use_v5)
    before = obj.meta_data.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match=r"^No cell of assay 'ADT' is in the object: "
                                             r"the assay names its cells 'cell_0'"):
            READ_BY_NAME[reader](obj)
    pd.testing.assert_frame_equal(obj.meta_data, before)


def test_dot_plot_keeps_a_metadata_nan():
    # Only a cell the assay lacks is left out (#304). An NA of the object's own,
    # here in a metadata column, is averaged: Seurat 6.0.1's DotPlot on pbmc_small
    # with five NA in group 0 also gives that group an NA average, counts the NA
    # cells as not expressing (31 of 36), and scales the other groups by themselves.
    from truecell.plotting import _dot_plot_data

    rng = np.random.default_rng(0)
    obj = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(1, (20, 30)).astype(float)),
        feature_names=[f"g{i}" for i in range(20)], cell_names=[f"c{i}" for i in range(30)])
    tc.normalize_data(obj)
    obj.meta_data["grp"] = np.repeat(["a", "b", "c"], 10)
    score = np.abs(rng.normal(size=30))
    score[:5] = np.nan
    obj.meta_data["score"] = score
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        groups, avg, pct, colour, _, _ = _dot_plot_data(
            obj, ["score", "g1"], "grp", None, None, True, -2.5, 2.5)
        _, gene_avg, gene_pct, gene_colour, _, _ = _dot_plot_data(
            obj, ["g1"], "grp", None, None, True, -2.5, 2.5)
    assert groups == ["a", "b", "c"]
    want_avg = [np.expm1(score[i:i + 10]).mean() for i in (0, 10, 20)]
    assert np.isnan(want_avg[0])
    np.testing.assert_array_equal(avg[0], want_avg)
    # The values truecell gave before #304.
    np.testing.assert_allclose(avg[0, 1:], [1.59181077, 3.25653537], rtol=1e-8)
    np.testing.assert_array_equal(pct[0], [0.5, 1.0, 1.0])
    np.testing.assert_allclose(colour[0], [np.nan, -np.sqrt(0.5), np.sqrt(0.5)])
    np.testing.assert_array_equal(avg[1], gene_avg[0])
    np.testing.assert_array_equal(pct[1], gene_pct[0])
    np.testing.assert_array_equal(colour[1], gene_colour[0])


def _with_partial_layer():
    """Ten cells, a v5 ``data`` layer over the first six of them (#304).

    The counts are Seurat 6.0.1's in the comparisons below: R put ``log1p`` of
    the first six columns in ``LayerData(o, layer = "data")`` of a ten-cell
    assay, with identities a (c1-c4), b (c5, c6) and c (c7-c10).
    """
    counts = np.array([[2, 5, 6, 1, 4, 3, 1, 2, 3, 4],
                       [2, 2, 4, 2, 2, 4, 1, 1, 1, 1],
                       [3, 5, 3, 1, 4, 8, 2, 2, 2, 2]], dtype=float)
    cells = [f"c{i}" for i in range(1, 11)]
    obj = tc.create_truecell_object(sp.csc_matrix(counts), feature_names=["P1", "P2", "P3"],
                                    cell_names=cells)
    obj.assays["RNA"].set_layer_data("data", sp.csc_matrix(np.log1p(counts[:, :6])),
                                     cell_names=cells[:6])
    obj.idents = ["a"] * 4 + ["b"] * 2 + ["c"] * 4
    obj.meta_data["grp"] = ["a"] * 4 + ["b"] * 2 + ["c"] * 4
    obj.meta_data["score"] = np.arange(1, 11) / 10
    return obj


def test_average_expression_divides_by_the_groups_cells_in_the_assay():
    # Seurat 6.0.1's AverageExpression sums the layer's cells and divides by the
    # group's cells in the assay: b has one of its five cells in the layer.
    obj = _with_partial_layer()
    obj.idents = ["a"] * 5 + ["b"] * 5
    got = tc.average_expression(obj)
    want = pd.DataFrame([[3.6, 0.6], [2.4, 0.8], [3.2, 1.6]],
                        index=["P1", "P2", "P3"], columns=["a", "b"])
    pd.testing.assert_frame_equal(got, want, check_exact=False, rtol=1e-12, atol=0)
    # A group with none of its cells in the layer averages to 0 over them.
    obj.idents = ["a"] * 6 + ["b"] * 4
    assert (tc.average_expression(obj)["b"] == 0).all()


def test_dot_plot_stops_on_cells_the_layer_lacks_as_seurat_does():
    # Seurat 6.0.1: DotPlot(o, features = c("P1", "P2")) stops with
    # "replacement has 10 rows, data has 6".
    pytest.importorskip("matplotlib")
    obj = _with_partial_layer()
    with pytest.raises(ValueError, match=r"^dot_plot: layer 'data' of assay 'RNA' holds 6 of "
                                         r"the assay's 10 cells"):
        tc.dot_plot(obj, ["P1", "P2"])
    # The subset it suggests draws.
    import matplotlib.pyplot as plt
    plt.close(tc.dot_plot(obj.subset(cells=obj.assays["RNA"].cells("data")), ["P1", "P2"]))


def test_dot_plot_with_a_metadata_column_gives_seurats_na():
    # With a metadata column among the features every cell has a value, and
    # Seurat 6.0.1's DotPlot(o, features = c("score", "P1")) draws: P1 is NA in
    # c, 0 % expressing, and every scaled P1 is NaN.
    from truecell.plotting import _dot_plot_data

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        groups, avg, pct, scaled, _, _ = _dot_plot_data(
            _with_partial_layer(), ["score", "P1"], None, None, None, True, -2.5, 2.5)
    assert groups == ["a", "b", "c"]
    np.testing.assert_allclose(avg[0], [0.2920643, 0.7354200, 1.3542946], rtol=1e-6)
    np.testing.assert_allclose(scaled[0], [-0.99440780, -0.01109213, 1.00549993], rtol=1e-6)
    np.testing.assert_allclose(avg[1, :2], [3.5, 3.5], rtol=1e-12)
    assert np.isnan(avg[1, 2])
    np.testing.assert_array_equal(pct * 100, [[100, 100, 100], [100, 100, 0]])
    assert np.isnan(scaled[1]).all()


def _legend(fig):
    ax = fig.axes[0]
    return ([t.get_text() for t in ax.get_legend().get_texts()],
            [tuple(c.get_facecolor()[0][:3]) for c in ax.collections])


@pytest.mark.parametrize("group_by, want", [(None, ["a", "b"]),
                                            ("grp", ["a", "b", "c"])])
@pytest.mark.parametrize("features", [("P1", "P2"), ("score", "P1")])
def test_feature_scatter_keeps_seurats_legend_on_a_partial_layer(features, group_by, want):
    # Seurat 6.0.1's FetchData leaves out a cell with no value of either feature
    # and keeps one with a metadata value, the colour column included: its
    # FeatureScatter legend is a, b for P1 by P2 by identity and a, b, c else.
    plt = pytest.importorskip("matplotlib.pyplot")
    if features == ("score", "P1"):
        want = ["a", "b", "c"]
    fig = tc.feature_scatter(_with_partial_layer(), *features, group_by=group_by)
    try:
        assert _legend(fig)[0] == want
    finally:
        plt.close(fig)


def test_feature_scatter_keeps_a_metadata_nan_in_the_legend_as_before():
    # Seurat 6.0.1's FeatureScatter with an NA score in every cell of group 0
    # keeps 0 in its legend, in its own colour; so did truecell before #304.
    plt = pytest.importorskip("matplotlib.pyplot")
    rng = np.random.default_rng(0)
    obj = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(3, (4, 30)).astype(float)), feature_names=list("ABCD"),
        cell_names=[f"c{i}" for i in range(30)])
    tc.normalize_data(obj)
    obj.idents = ["0"] * 10 + ["1"] * 10 + ["2"] * 10
    score = rng.random(30)
    obj.meta_data["score"] = score
    fig = tc.feature_scatter(obj, "score", "A")
    try:
        whole = _legend(fig)
    finally:
        plt.close(fig)
    score[:10] = np.nan
    obj.meta_data["score"] = score
    fig = tc.feature_scatter(obj, "score", "A")
    try:
        assert _legend(fig) == whole
        assert whole[0] == ["0", "1", "2"]
    finally:
        plt.close(fig)


@pytest.mark.parametrize("plot", ["vln_plot", "ridge_plot"])
def test_vln_and_ridge_plot_leave_out_a_metadata_nan(plot):
    # A NaN of the object's own is left out with a warning, as in Seurat 6.0.1 when the
    # first cell drawn has a value; when it has none, Seurat stops.
    pytest.importorskip("matplotlib")
    obj = _with_partial_layer()
    score = obj.meta_data["score"].to_numpy().copy()
    score[:3] = np.nan
    obj.meta_data["score"] = score
    import matplotlib.pyplot as plt
    with pytest.warns(UserWarning, match="'score' is missing or infinite in 3 of the cells"):
        plt.close(getattr(tc, plot)(obj, "score"))
    plt.close(getattr(tc, plot)(obj, "P1"))
