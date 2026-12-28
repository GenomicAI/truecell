"""One name may be given as a string wherever a list of names is taken (#453), and cells
and features may be chosen by booleans or a slice in ``obj[cells, features]`` (#454).

A string is a sequence of its letters, so ``fetch_data("g1")`` looked for ``g`` and ``1``.
Each call below is made with ``["g1"]`` and with ``"g1"``, and has to give the same result
or the same error.
"""
from __future__ import annotations

import copy
import io
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.spatial import create_fov, create_molecules
from truecell.spatial.segmentation import create_segmentation

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GENES = [f"g{i}" for i in range(60)]


def _made(tag="c", n=90, seed=0, v5=True):
    rng = np.random.default_rng(seed)
    counts = rng.poisson(1.5, (60, n)).astype(float)
    counts[:20, : n // 2] += rng.poisson(3, (20, n // 2))
    cells = [f"{tag}{i}" for i in range(n)]
    obj = tc.create_truecell_object(sp.csc_matrix(counts), feature_names=GENES, cell_names=cells,
                                    project=tag, use_v5=v5)
    obj.meta_data["group"] = np.where(np.arange(n) < n // 2, "aa", "bb")
    obj.meta_data["donor"] = np.array(["d1", "d2", "d3"])[np.arange(n) % 3]
    obj.meta_data["number"] = rng.random(n)
    obj.idents = obj.meta_data["group"]
    tc.normalize_data(obj)
    tc.find_variable_features(obj, nfeatures=40)
    tc.scale_data(obj, features=GENES)
    tc.run_pca(obj, n_pcs=5)
    tc.find_neighbors(obj, dims=range(5))
    obj.images["fov"] = create_fov(
        pd.DataFrame({"x": rng.random(n), "y": rng.random(n), "cell": cells}), assay="RNA")
    return obj


@pytest.fixture(scope="module")
def made():
    return {"v5": _made(), "v3": _made(v5=False), "query": _made("q", 80, 2)}


def _changed(obj, call):
    call(obj)
    return obj


#: name -> a call of an object and of ``one``, which is ``lambda name: [name]`` or ``str``.
CALLS = {
    "obj[cells]": lambda o, one: o[one("c1")],
    "obj[cells, features]": lambda o, one: o[one("c1"), one("g1")],
    "obj[:, features]": lambda o, one: o[:, one("g1")],
    "subset cells": lambda o, one: o.subset(cells=one("c1")),
    "subset features": lambda o, one: o.subset(features=one("g1")),
    "subset idents": lambda o, one: o.subset(idents=one("aa")),
    "which_cells": lambda o, one: o.which_cells("aa", cells=one("c1")),
    "set_ident": lambda o, one: _changed(o, lambda x: x.set_ident(one("c1"), "zz")),
    "fetch_data gene": lambda o, one: o.fetch_data(one("g1")),
    "fetch_data column": lambda o, one: o.fetch_data(one("nCount_RNA")),
    "fetch_data cells": lambda o, one: o.fetch_data(["g1"], cells=one("c1")),
    "generics.fetch_data": lambda o, one: tc.generics.fetch_data(o, one("g1")),
    "cells_by_identities": lambda o, one: tc.cells_by_identities(o, cells=one("c1")),
    "assay[...]": lambda o, one: o.get_assay()[one("g1"), one("c1")],
    "assay.subset": lambda o, one: o.get_assay().subset(cells=one("c1"), features=one("g1")),
    "assay.layer_data": lambda o, one: o.get_assay().layer_data(
        "data", cells=one("c1"), features=one("g1")),
    "reduction[...]": lambda o, one: o.reductions["pca"][one("c1")],
    "reduction.subset": lambda o, one: o.reductions["pca"].subset(cells=one("c1")),
    "graph.subset": lambda o, one: o.graphs["RNA_snn"].subset(one("c1")),
    "boundary[...]": lambda o, one: o.images["fov"]["centroids"][one("c1")],
    "image.subset": lambda o, one: o.images["fov"].subset(one("c1")),
    "image coordinates": lambda o, one: o.images["fov"].get_tissue_coordinates(cells=one("c1")),
    "diet_truecell": lambda o, one: tc.diet_truecell(o, features=one("g1")),
    "run_pca": lambda o, one: tc.run_pca(o, features=one("g1"), n_pcs=1),
    "run_pca, unknown": lambda o, one: tc.run_pca(o, features=one("nope")),
    "run_ica": lambda o, one: _changed(o, lambda x: tc.run_ica(x, features=one("g1"), nics=1)),
    "run_spca": lambda o, one: tc.run_spca(o, features=one("g1"), graph="RNA_snn"),
    "glm_pca": lambda o, one: tc.glm_pca(o, features=one("g1"), n_components=1),
    "leverage_score": lambda o, one: tc.leverage_score(o, features=one("g1")),
    "sketch_data": lambda o, one: tc.sketch_data(o, ncells=20, features=one("g1")),
    "scale_data": lambda o, one: _changed(o, lambda x: tc.scale_data(x, features=one("g1"))),
    "scale_data regress": lambda o, one: _changed(
        o, lambda x: tc.scale_data(x, vars_to_regress=one("number"))),
    "average_expression": lambda o, one: tc.average_expression(o, features=one("g1")),
    "aggregate_expression": lambda o, one: tc.aggregate_expression(o, features=one("g1")),
    "find_markers": lambda o, one: tc.find_markers(
        o, "aa", "bb", features=one("g1"), logfc_threshold=0, min_pct=0),
    "find_markers latent": lambda o, one: tc.find_markers(
        o, "aa", "bb", test_use="LR", latent_vars=one("number"), features=["g1", "g2"]),
    "find_conserved_markers": lambda o, one: tc.find_conserved_markers(
        o, "aa", "donor", features=one("g1")),
    "add_module_score": lambda o, one: tc.add_module_score(o, features={"S": one("g1")}, nbin=5),
    "add_module_score pool": lambda o, one: tc.add_module_score(
        o, features=[["g1", "g2"]], pool=one("g3"), nbin=1, ctrl=1),
    "cell_cycle_scoring": lambda o, one: tc.cell_cycle_scoring(
        o, s_features=one("g1"), g2m_features=one("g2")),
    "calc_perturb_sig": lambda o, one: tc.calc_perturb_sig(
        o, labels="group", nt_class="aa", features=one("g1"), num_neighbors=5, ndims=3),
    "find_spatially_variable_features": lambda o, one: tc.find_spatially_variable_features(
        o, features=one("g1"), layer="data"),
    "do_heatmap features": lambda o, one: tc.do_heatmap(o, features=one("g1")),
    "do_heatmap cells": lambda o, one: tc.do_heatmap(o, features=["g1", "g2"], cells=one("c1")),
    "dot_plot": lambda o, one: tc.dot_plot(o, one("g1")),
    "vln_plot": lambda o, one: tc.vln_plot(o, one("g1")),
    "ridge_plot": lambda o, one: tc.ridge_plot(o, one("g1")),
    "feature_plot": lambda o, one: tc.feature_plot(o, one("g1"), reduction="pca"),
}


def _summary(result):
    """What a result holds, comparable with ``==``."""
    if isinstance(result, pd.DataFrame):
        return result.shape, list(result.columns), result.to_numpy().tolist()
    if isinstance(result, (list, tuple, str, type(None))):
        return result if isinstance(result, (str, type(None))) else [_summary(r) for r in result]
    if isinstance(result, dict):
        return {k: _summary(v) for k, v in result.items()}
    if hasattr(result, "meta_data") and hasattr(result, "cell_names"):
        return (result.cell_names(), result.feature_names(), _summary(result.meta_data),
                list(result.idents), sorted(result.reductions),
                result.get_assay().features("scale.data" if hasattr(result.get_assay(), "layers")
                                            else "scale_data"))
    if hasattr(result, "cell_embeddings"):
        return result.cells(), result.cell_embeddings.tolist()
    if hasattr(result, "axes"):
        return [(a.get_title(), [t.get_text() for t in a.get_yticklabels()],
                 [t.get_text() for t in a.get_xticklabels()], [i.get_array().shape
                                                               for i in a.images])
                for a in result.axes]
    if hasattr(result, "features") and hasattr(result, "cells"):
        return result.features(), result.cells()
    if hasattr(result, "cells"):
        return result.cells()
    return result.toarray().tolist() if sp.issparse(result) else np.asarray(result).tolist()


def _outcome(call, obj, one):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return repr(_summary(call(copy.deepcopy(obj), one)))
        except (ValueError, KeyError) as error:
            return f"{type(error).__name__}: {error}"
        finally:
            plt.close("all")


@pytest.mark.parametrize("version", ["v5", "v3"])
@pytest.mark.parametrize("name", list(CALLS))
def test_a_string_is_one_name(made, name, version):
    listed = _outcome(CALLS[name], made[version], lambda x: [x])
    assert _outcome(CALLS[name], made[version], str) == listed
    # Too few genes for some methods, but never a missing one: "g1" is there.
    assert "not in" not in listed and "None of" not in listed or name == "run_pca, unknown"


#: The same for calls that need more than one object, or that name what they are given.
def _two(made):
    return [copy.deepcopy(made["v5"]), copy.deepcopy(made["query"])]


def _rows(n):
    return np.arange(90.0 * n).reshape(n, 90)


def _split(o):
    return o.get_assay().split_layers(o.meta_data["donor"])


def _drawn(**given):
    return tc.Graph(sp.eye(1).tocsc(), given["cells"]).cells()


def _pair():
    return tc.Neighbor(np.array([[0, 1], [1, 0]]), np.zeros((2, 2)), ["c1", "c2"])


MORE = {
    "join_layers": lambda m, one: _split(m["v5"]).join_layers(one("counts")).layers_list(),
    "generics.join_layers": lambda m, one: tc.generics.join_layers(
        _split(m["v5"]), layers=one("counts")).layers_list(),
    "variable_features": lambda m, one: [
        (setattr(a, "variable_features", one("g1")), a.variable_features)
        for a in (copy.deepcopy(m[v].get_assay()) for v in ("v5", "v3"))],
    "set_variable_features": lambda m, one: [
        (tc.generics.set_variable_features(o, one("g1")), o.get_assay().variable_features)
        for o in (copy.deepcopy(m[v]) for v in ("v5", "v3"))],
    "v3 set_assay_data": lambda m, one: (
        lambda a: (a.set_assay_data("scale.data", _rows(1), features=one("g1")),
                   a.features("scale_data")))(copy.deepcopy(m["v3"].get_assay())),
    "v5 set_layer_data": lambda m, one: (
        lambda a: (a.set_layer_data("scale.data", _rows(1), feature_names=one("g1")),
                   a.features("scale.data")))(copy.deepcopy(m["v5"].get_assay())),
    "v5 set_layer_data cells": lambda m, one: (
        lambda a: (a.set_layer_data("new", np.ones((60, 1)), cell_names=one("c1")),
                   a.cells("new")))(copy.deepcopy(m["v5"].get_assay())),
    "set_loadings": lambda m, one: (
        lambda r: (r.set_loadings(np.ones((1, 5)), feature_names=one("g1")), r.features()))(
            copy.deepcopy(m["v5"].reductions["pca"])),
    "Neighbor.rename_cells": lambda m, one: _pair().rename_cells(one("z9"), one("c1")).cells(),
    "Neighbor": lambda m, one: tc.Neighbor(np.array([[0]]), np.zeros((1, 1)), one("c1")).cells(),
    "Graph": lambda m, one: _drawn(cells=one("c1")),
    "as_graph": lambda m, one: tc.as_graph(np.eye(1), cell_names=one("c1")).cells(),
    "DimReduc": lambda m, one: tc.DimReduc(np.ones((1, 2)), one("c1"), np.ones((1, 2)),
                                           one("g1")).features(),
    "select_integration_features": lambda m, one: tc.select_integration_features(
        _two(m)[:1], assay=one("RNA"), nfeatures=5),
    "find_integration_anchors": lambda m, one: tc.find_integration_anchors(
        _two(m), anchor_features=one("nope")),
    "find_transfer_anchors": lambda m, one: tc.find_transfer_anchors(
        *_two(m), anchor_features=one("g1")),
    "Assay5": lambda m, one: tc.Assay5({"counts": sp.csc_matrix([[1.0]])}, one("g1"),
                                       one("c1")).features(),
    "Assay": lambda m, one: (lambda a: (a.features(), a.cells(), a.variable_features))(tc.Assay(
        counts=sp.csc_matrix([[1.0]]), feature_names=one("g1"), cell_names=one("c1"),
        var_features=one("g1"))),
    "projected loadings": lambda m, one: tc.DimReduc(
        np.ones((1, 2)), one("c1"), feature_loadings_projected=np.ones((1, 2)),
        feature_names_projected=one("g1")).features(projected=True),
    "regress a gene": lambda m, one: (lambda o: (
        tc.scale_data(o, features=["g1", "g3"], vars_to_regress=one("g3")),
        o.get_assay().layer_data("scale.data")))(copy.deepcopy(m["v5"])),
    "palette": lambda m, one: [
        fig.savefig(io.BytesIO()) or [c.get_facecolor().tolist() for c in fig.axes[0].collections]
        for fig in (tc.vln_plot(m["v5"].subset(idents=["aa"]), ["g1"], palette=one("teal")),)],
    "do_heatmap palette": lambda m, one: [
        fig.savefig(io.BytesIO()) or [p.get_facecolor() for p in fig.axes[0].patches]
        + [i.get_array().tolist() for a in fig.axes for i in a.images]
        for fig in (tc.do_heatmap(m["v5"], ["g1", "g2"], palette=one("teal")),)],
    "set_theme palette": lambda m, one: (
        lambda drawn: (tc.reset_theme(), drawn))((tc.set_theme(palette=one("teal")), tc.vln_plot(
            m["v5"].subset(idents=["aa"]), ["g1"]).axes[0].collections[0].get_facecolor().tolist())),
    "integrate_layers": lambda m, one: tc.integrate_layers(
        copy.deepcopy(m["v5"]), method="rpca", group_by="group", anchor_features=one("g1")),
    "find_multi_modal_neighbors": lambda m, one: tc.find_multi_modal_neighbors(
        copy.deepcopy(m["v5"]), one("pca")),
    "transfer_data": lambda m, one: tc.transfer_data(
        tc.find_transfer_anchors(m["v5"], m["query"], dims=5, k_filter=None, k_score=10),
        np.asarray(m["v5"].get_assay().layer_data("data", features="g1").todense()),
        refdata_features=one("g1"), k_weight=10),
    "molecules": lambda m, one: create_molecules(
        pd.DataFrame({"x": [1, 2], "y": [1, 2], "gene": ["a", "b"], "cell": ["c1", "c2"]}))[
            one("c1")].subset(one("c1")).get_tissue_coordinates(cells=one("c1")),
    "segmentation": lambda m, one: (lambda s: (s.subset(one("c1")).cells(), s.get_tissue_coordinates(
        cells=one("c1")).to_numpy().tolist()))(create_segmentation(
            pd.DataFrame({"x": [1, 2, 1], "y": [1, 2, 3], "cell": ["c1"] * 3}))),
    "dim_heatmap": lambda m, one: tc.dim_heatmap(m["v5"], dims=1, cells=one("c1")),
    **{f"{make.__name__} {n}": lambda m, one, make=make, n=n: [
        (o.get_assay() if hasattr(o, "get_assay") else o).features()
        + (o.cell_names() if hasattr(o, "cell_names") else o.cells())
        for o in [make(np.ones((n, n)), feature_names=one("g1"), cell_names=one("c1"))]]
       for make in (tc.create_truecell_object, tc.create_assay5_object, tc.create_assay_object)
       for n in (1, 2)},
}


@pytest.mark.parametrize("name", list(MORE))
def test_a_string_is_one_name_here_too(made, name):
    listed = _outcome(MORE[name], made, lambda x: [x])
    assert _outcome(MORE[name], made, str) == listed


def test_none_of_these_calls_is_right_only_because_both_fail(made):
    """The calls above that end in an error, which has to be about the one name given."""
    said = {}
    for calls, given in ((CALLS, made["v5"]), (MORE, made)):
        for name, call in calls.items():
            outcome = _outcome(call, given, str)
            if outcome.split(":")[0] in ("ValueError", "KeyError"):
                said[name] = outcome
    assert set(said) == {
        "run_pca, unknown", "run_pca", "run_spca", "glm_pca",
        "find_integration_anchors", "find_transfer_anchors", "integrate_layers",
        "leverage_score", "sketch_data",
        "find_multi_modal_neighbors", "create_truecell_object 2", "create_assay5_object 2",
        "create_assay_object 2"}, said


def test_the_message_names_the_feature_asked_for(made):
    for call in (tc.run_pca, tc.run_ica, tc.leverage_score):
        with pytest.raises(ValueError, match=r"None of the 1 requested features.*: nope\."):
            call(copy.deepcopy(made["v5"]), features="nope")


def test_find_markers_stops_when_it_has_none_of_the_genes(made):
    """Seurat stops ("subscript out of bounds"). An empty table read as no difference."""
    def genes(features):
        return list(tc.find_markers(made["v5"], "aa", "bb", features=features, logfc_threshold=0,
                                    min_pct=0).index)
    with pytest.raises(ValueError, match="none of the 1 features is in the data: nope"):
        genes("nope")
    assert genes(["g1", "nope"]) == ["g1"]
    assert genes([]) == []


def test_a_string_is_one_id_or_one_new_name(made):
    x, y = made["v5"], made["query"]
    # "AB" gave the first object's cells the prefix A and the second's B.
    with pytest.raises(ValueError, match="one entry per Truecell object"):
        x.merge(y, add_cell_ids="AB")
    with pytest.raises(ValueError, match="one entry per assay"):
        x.get_assay().merge(y.get_assay(), add_cell_ids="AB")
    anchors = tc.find_integration_anchors([x, y], dims=5, k_score=10, k_filter=None)
    with pytest.raises(ValueError, match="add_cell_ids has 1 entries for 2 objects"):
        tc.integrate_data(anchors, add_cell_ids="AB")
    with pytest.raises(ValueError, match="new_names has 1 names"):
        x.subset(cells=["c0", "c1", "c2"]).rename_cells("abc")
    with pytest.raises(ValueError, match="1 names for 90 cells"):
        x.get_assay().rename_cells("a" * 90)


# --- obj[...] with booleans and slices (#454) -----------------------------------------


@pytest.mark.parametrize("version", ["v5", "v3"])
def test_cells_by_boolean_and_by_slice(made, version):
    obj = made[version]
    cells = obj.cell_names()
    first = np.arange(len(cells)) < 5
    for chosen in (first, first.tolist(), pd.Series(first), pd.Series(first, index=cells),
                   pd.array(first, dtype="boolean"), slice(0, 5), slice(None, 5), slice(np.int64(5))):
        assert obj[chosen].cell_names() == cells[:5]
    assert obj[::30].cell_names() == cells[::30]
    assert obj[-3:].cell_names() == cells[-3:]
    assert obj[:].cell_names() == obj[None].cell_names() == cells
    deep = obj.meta_data["nCount_RNA"] > 130
    assert 0 < deep.sum() < len(cells)
    assert obj[deep].cell_names() == list(deep.index[deep])


def test_a_series_is_matched_by_its_index(made):
    obj = made["v5"]
    deep = (obj.meta_data["nCount_RNA"] > 130)
    assert obj[deep[::-1]].cell_names() == obj[deep].cell_names()


def test_features_by_boolean_and_by_slice(made):
    obj = made["v5"]
    part = obj[:, np.arange(60) < 3]
    assert (part.cell_names(), part.feature_names()) == (obj.cell_names(), GENES[:3])
    part = obj[0:4, 10:12]
    assert (part.cell_names(), part.feature_names()) == (obj.cell_names()[:4], GENES[10:12])
    for assay in (obj.get_assay(), made["v3"].get_assay()):
        part = assay[10:12, np.arange(90) < 4]
        assert (part.features(), part.cells()) == (GENES[10:12], obj.cell_names()[:4])
    assert obj.reductions["pca"][:4].cells() == obj.cell_names()[:4]
    assert obj.images["fov"]["centroids"][np.arange(90) < 4].cells() == obj.cell_names()[:4]


def test_a_mask_from_the_whole_object_works_on_a_part(made):
    obj = made["v5"]
    deep = obj.meta_data["nCount_RNA"] > 130
    part = obj[30:60]
    expected = [c for c in part.cell_names() if deep[c]]
    assert 0 < len(expected) < 30
    assert part[deep].cell_names() == expected
    assert part.get_assay()[:, deep].cells() == expected
    with pytest.raises(ValueError, match="70 of the 90 have none"):
        obj[deep[:20]]


def test_all_of_an_image_part_keeps_molecules_of_no_cell():
    spots = create_molecules(pd.DataFrame({"x": [1, 2], "y": [1, 2], "gene": ["a", "b"],
                                           "cell": ["c1", None]}))
    assert len(spots[:].get_tissue_coordinates()) == len(spots[None].get_tissue_coordinates()) == 2
    assert len(spots[["c1"]].get_tissue_coordinates()) == 1


@pytest.mark.parametrize("chosen, error, said", [
    (np.array([True, False]), ValueError, "2 booleans for 90 cells"),
    (pd.Series([True] * 90, index=[f"other{i}" for i in range(90)]), ValueError, "Cannot find"),
    (pd.Series([True, None] * 45, dtype="boolean"), ValueError, "missing for some cells"),
    (pd.Series([None] * 90, dtype="boolean"), ValueError, "missing for some cells"),
    (np.zeros(90, dtype=bool), ValueError, "No cells found"),
    (slice("c1", "c5"), TypeError, "by position"),
    (3, TypeError, "given by name"),
])
def test_what_cannot_be_chosen_says_why(made, chosen, error, said):
    with pytest.raises(error, match=said):
        made["v5"][chosen]
