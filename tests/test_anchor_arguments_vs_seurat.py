"""What goes into label transfer and integration, chosen, against Seurat 6.0.1 (#508, #509).

``reference`` with several datasets, ``dims`` as a list, ``assay``, ``l2_norm``, ``max_features``,
``features_to_integrate`` and ``weight_reduction`` in the integration (``FindIntegrationAnchors``,
``IntegrateData``, ``IntegrateEmbeddings``, ``IntegrateLayers``); ``project_query``, ``npcs``, the
assays, ``weight_reduction`` and ``dims``, and several sets of labels in label transfer
(``FindTransferAnchors``, ``TransferData``, ``MapQuery``). The numbers are in
``tests/data/anchor_arguments_r_reference.json``.

Regenerate with:

    Rscript tests/data/make_anchor_arguments_r_reference.R
"""
import copy
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.assay5 import create_assay5_object
from truecell.dimreduc import DimReduc
from truecell.io import read_10x

DATA = Path(__file__).parent / "data"
R = json.loads((DATA / "anchor_arguments_r_reference.json").read_text())
FEATURES = R["features"]
SKIP = [0, 1, 2, 4, 5, 6, 7, 8, 9]          # every dimension of 10 but the fourth


def _counts(folder):
    counts, genes, cells = read_10x(DATA / folder)
    meta = pd.read_csv(DATA / folder / "metadata.csv", index_col=0)
    return pd.DataFrame(np.asarray(counts.todense()), index=genes, columns=cells), meta


def _make(counts, meta=None):
    """An object with the counts, and an assay ALT with those of every third gene halved."""
    obj = tc.create_truecell_object(
        sp.csc_matrix(counts.to_numpy(float)), feature_names=list(counts.index),
        cell_names=list(counts.columns), min_cells=0, min_features=0, meta_data=meta)
    halved = counts.to_numpy(float).copy()
    halved[::3] = np.floor(halved[::3] / 2)
    obj.assays["ALT"] = create_assay5_object(
        counts=sp.csc_matrix(halved), feature_names=list(counts.index),
        cell_names=list(counts.columns))
    for assay in ("RNA", "ALT"):
        tc.normalize_data(obj, assay=assay)
    return obj


def _same_anchors(anchors, stored):
    """The same number of anchors, the same sums, and the same rows where R's were kept."""
    table = anchors.anchors
    if "dataset1" not in table:
        table = table.assign(dataset1=0, dataset2=1)
    # Seurat's file has every pair with the earlier dataset first.
    flip = table["dataset1"] > table["dataset2"]
    table = pd.DataFrame({
        "dataset1": np.where(flip, table["dataset2"], table["dataset1"]),
        "dataset2": np.where(flip, table["dataset1"], table["dataset2"]),
        "cell1": np.where(flip, table["cell2"], table["cell1"]),
        "cell2": np.where(flip, table["cell1"], table["cell2"]), "score": table["score"],
    }).sort_values(["dataset1", "dataset2", "cell1", "cell2"])
    assert len(table) == stored["n"]
    assert [table["cell1"].sum(), table["cell2"].sum()] == stored["sums"]
    np.testing.assert_allclose(table["score"].sum(), stored["score"], rtol=1e-9)
    kept = table.iloc[::10]
    for column in ("dataset1", "dataset2", "cell1", "cell2"):
        np.testing.assert_array_equal(kept[column], stored["some"][column])
    np.testing.assert_allclose(kept["score"], stored["some"]["score"], atol=1e-9)


# ---------------------------------------------------------------- integration

COUNTS, META = _counts("integration")
SOME = [META.index[i] for i in R["some"]]
PCA = DimReduc(np.array(R["pca"]).T, list(META.index), key="PC_", assay_used="RNA")


@pytest.fixture(scope="module")
def batches():
    three = [_make(COUNTS[META.index[META["batch"] == b]]) for b in "abc"]
    c = [cell for cell in three[2].cell_names() if cell not in set(R["batch_d"])]
    four = [*three[:2], _make(COUNTS[c]), _make(COUNTS[R["batch_d"]])]
    rpca = []
    for obj in three:
        obj = copy.copy(obj)
        obj.assays, obj.reductions = copy.deepcopy(obj.assays), {}
        tc.scale_data(obj, features=FEATURES)
        tc.run_pca(obj, n_pcs=10, features=FEATURES)
        rpca.append(obj)
    return {"three": three, "four": four, "rpca": rpca}


SETS = {
    "all_pairs": {},
    "one": {"reference": 0},
    "two": {"reference": [2, 0]},
    "two_of_four": {"reference": [1, 3]},
    "three_of_four": {"reference": [0, 1, 3]},
    "two_rpca": {"reference": (0, 2), "reduction": "rpca"},
    "dims": {"dims": SKIP},
    "dims_rpca": {"dims": SKIP, "reduction": "rpca"},
    "no_l2": {"l2_norm": False},
    "no_l2_rpca": {"l2_norm": False, "reduction": "rpca"},
    "max_features": {"max_features": 25, "k_filter": 100},
    "assay": {"assay": "ALT"},
}


@pytest.fixture(scope="module")
def anchors(batches):
    found = {}

    def of(name):
        if name not in found:
            options = {"dims": 10, "k_filter": None, **SETS[name]}
            objects = batches["rpca" if options.get("reduction") == "rpca" else
                              "four" if name.endswith("of_four") else "three"]
            found[name] = tc.find_integration_anchors(objects, anchor_features=FEATURES, **options)
        return found[name]

    return of


def test_the_reference_covers_the_cases():
    assert R["versions"]["Seurat"] == "6.0.1"
    assert set(R["sets"]) == set(SETS)
    plain = R["sets"]["all_pairs"]
    # Two references of three batches leave no pair out; what changes is the order they combine in.
    assert R["sets"]["two"] == plain
    for name, stored in R["sets"].items():
        assert name in ("all_pairs", "two") or stored != plain, name


@pytest.mark.parametrize("name", SETS)
def test_find_integration_anchors(anchors, name):
    _same_anchors(anchors(name), R["sets"][name])


def _values(obj, genes, cells=SOME):
    assay = obj.assays["integrated"]
    data = pd.DataFrame(np.asarray(assay.layer_data("data")), index=assay.features(),
                        columns=assay.cells())
    return data.loc[genes, cells].to_numpy()


GENES = [*FEATURES, *R["genes"][3:]]
CORRECTED = {
    "two": ("two", {}),
    "two_of_four": ("two_of_four", {}),
    "three_of_four": ("three_of_four", {}),
    "two_rpca": ("two_rpca", {}),
    "dims": ("all_pairs", {"dims": [0, 2, 3, 4, 5]}),
    "assay": ("assay", {}),
    "genes": ("all_pairs", {"features_to_integrate": GENES}),
    "genes_onto_one": ("one", {"features_to_integrate": GENES}),
    "weights": ("all_pairs", {"weight_reduction": PCA}),
    "weights_two": ("two", {"weight_reduction": PCA}),
}


@pytest.mark.parametrize("name", CORRECTED)
def test_integrate_data(anchors, name):
    assert set(R["corrected"]) == set(CORRECTED)
    stored = R["corrected"][name]
    found, options = CORRECTED[name]
    out = tc.integrate_data(anchors(found), k_weight=30, **options)
    assert len(out.assays["integrated"].features()) == stored["n_genes"]
    genes = R["genes"][:len(stored["values"])]
    np.testing.assert_allclose(_values(out, genes), stored["values"], atol=1e-8)


def test_integrate_layers_and_embeddings_with_two_references(anchors):
    moved = tc.integrate_embeddings(anchors("two"), PCA, k_weight=30)
    row = {c: i for i, c in enumerate(moved.cells())}
    assert moved.cells() == list(META.index)
    np.testing.assert_allclose(moved.cell_embeddings[[row[c] for c in SOME]].T,
                               R["embeddings"]["two"], atol=1e-8)


@pytest.mark.parametrize("weights", [False, True])
def test_integrate_embeddings_takes_a_weight_reduction_for_each(batches, weights):
    pair = tc.find_integration_anchors(batches["three"][:2], anchor_features=FEATURES, dims=10,
                                       k_filter=None)
    cells = [c for obj in pair.objects for c in obj.cell_names()]
    row = {c: i for i, c in enumerate(META.index)}
    space = DimReduc(PCA.cell_embeddings[[row[c] for c in cells]], cells, key="PC_",
                     assay_used="RNA")
    first = DimReduc(space.cell_embeddings[:, :8], cells, key="PC_", assay_used="RNA")
    moved = tc.integrate_embeddings(pair, space, k_weight=30,
                                    weight_reduction=[first, first] if weights else None)
    np.testing.assert_allclose(moved.cell_embeddings[::9].T,
                               R["embeddings"]["pair_weights" if weights else "pair"], atol=1e-8)
    assert R["embeddings"]["pair_weights"] != R["embeddings"]["pair"]


@pytest.mark.parametrize("name, method, options", [
    ("cca_two", "cca", {"dims": 10, "reference": [0, 2]}),
    ("rpca_two", "rpca", {"dims": 10, "reference": [0, 2]}),
    ("cca_dims", "cca", {"dims": SKIP}),
    ("rpca_dims", "rpca", {"dims": SKIP}),
])
def test_integrate_layers(name, method, options):
    obj = _make(COUNTS[META.index], META)
    tc.scale_data(obj, features=FEATURES)
    obj.reductions["pca"] = PCA
    tc.integrate_layers(obj, method=method, group_by="batch", new_reduction="new", k_weight=30,
                        anchor_features=FEATURES, **options)
    moved = obj.reductions["new"]
    np.testing.assert_allclose(moved.cell_embeddings[[moved.cells().index(c) for c in SOME]].T,
                               R["layers"][name], atol=1e-7)


def test_a_reference_of_every_batch_is_none(anchors, batches):
    every = tc.find_integration_anchors(batches["three"], anchor_features=FEATURES, dims=10,
                                        k_filter=None, reference=[1, 0, 2, 1])
    assert every.reference is None
    pd.testing.assert_frame_equal(every.anchors, anchors("all_pairs").anchors)
    one = tc.find_integration_anchors(batches["three"], anchor_features=FEATURES, dims=10,
                                      k_filter=None, reference=[0])
    assert one.reference == 0
    pd.testing.assert_frame_equal(one.anchors, anchors("one").anchors)


def test_the_first_dims_as_a_number_or_a_list_are_the_same(anchors, batches):
    listed = tc.find_integration_anchors(batches["three"], anchor_features=FEATURES,
                                         dims=range(10), k_filter=None)
    pd.testing.assert_frame_equal(listed.anchors, anchors("all_pairs").anchors)
    ours = [tc.integrate_data(anchors("all_pairs"), k_weight=30, **options)
            for options in ({}, {"dims": 10}, {"dims": range(10)})]
    for other in ours[1:]:
        np.testing.assert_allclose(_values(ours[0], FEATURES), _values(other, FEATURES), atol=1e-10)


def test_a_gene_does_not_depend_on_the_others_asked_for(anchors):
    """With fewer genes than anchor genes, Seurat finds the later weights on those few alone."""
    few = FEATURES[:R["few_genes"]["n"]]
    whole = tc.integrate_data(anchors("all_pairs"), k_weight=30)
    part = tc.integrate_data(anchors("all_pairs"), k_weight=30, features_to_integrate=few[::-1])
    assert part.assays["integrated"].features() == few[::-1]
    assert part.get_assay().variable_features == few
    np.testing.assert_allclose(_values(part, few), _values(whole, few), atol=1e-10)
    assert R["few_genes"]["largest_gap"] > 2


def test_the_objects_keep_their_active_assay(anchors, batches):
    assert {obj.active_assay for obj in batches["three"]} == {"RNA"}
    assert {obj.active_assay for obj in anchors("assay").objects} == {"ALT"}


def test_a_weight_reduction_by_name_is_each_objects_own(batches):
    named = tc.find_integration_anchors(batches["rpca"][:2], anchor_features=FEATURES, dims=10,
                                        k_filter=None)
    by_name = tc.integrate_data(named, k_weight=30, weight_reduction="pca")
    listed = tc.integrate_data(named, k_weight=30, weight_reduction=[
        obj.reductions["pca"] for obj in named.objects])
    cells = by_name.cell_names()
    np.testing.assert_allclose(_values(by_name, FEATURES, cells),
                               _values(listed, FEATURES, cells), atol=1e-10)


@pytest.mark.parametrize("options, error, says", [
    ({"reference": [0, 4]}, IndexError, "reference index 4 out of range"),
    ({"reference": []}, ValueError, "reference is empty"),
    ({"reference": [True, False]}, TypeError, "one index, a list of them or None"),
    ({"dims": []}, ValueError, "dims must be a positive number or 0-based dimensions"),
    ({"dims": [-1, 2]}, ValueError, "dims must be a positive number or 0-based dimensions"),
    ({"dims": [0, 70]}, ValueError, r"dims asks for dimension 70 .* has 60"),
    ({"assay": ["ALT", "RNA"]}, ValueError, "2 assays for 3 objects"),
    ({"assay": "ADT"}, KeyError, "Object 0 has no assay 'ADT'"),
])
def test_find_integration_anchors_says_what_is_wrong(batches, options, error, says):
    with pytest.raises(error, match=says):
        tc.find_integration_anchors(batches["three"], anchor_features=FEATURES, k_filter=None,
                                    **options)


def test_the_own_reductions_of_several_objects_do_not_compare(batches):
    found = tc.find_integration_anchors(batches["rpca"], anchor_features=FEATURES, dims=10,
                                        k_filter=None)
    with pytest.raises(ValueError, match=r"corrects objects \[0, 1\] together, and each has"):
        tc.integrate_data(found, k_weight=30, weight_reduction="pca",
                          sample_tree=[[-1, -2], [-3, 1]], preserve_order=True)


def test_integrate_data_says_what_is_wrong(anchors, batches):
    found = anchors("all_pairs")
    own = [DimReduc(obj.reductions["pca"].cell_embeddings, obj.cell_names(), key="PC_",
                    assay_used="RNA") for obj in batches["rpca"]]
    assert "not present in supplied DimReduc" in R["refused"]["weight_reduction_cells"]
    for options, error, says in [
            ({"weight_reduction": own[0]}, ValueError, "weight_reduction lacks .* cells of object"),
            # The last step moves batches a and b together, and each has its own PCA.
            ({"weight_reduction": own, "sample_tree": [[-1, -2], [-3, 1]],
              "preserve_order": True}, ValueError, "Pass one DimReduc with the cells of all"),
            ({"weight_reduction": own[:2]}, ValueError, "2 entries for 3 objects"),
            ({"weight_reduction": "harmony"}, KeyError, "'harmony' is not a reduction of object 0"),
            ({"weight_reduction": 3}, TypeError, "not iterable"),
            ({"weight_reduction": PCA, "dims": 5}, ValueError, "Pass one of the two"),
            ({"dims": 80}, ValueError, "dims asks for dimension 79"),
            ({"features_to_integrate": ["none"]}, ValueError, "None of the 1 features_to_integrate"),
            ({"sample_tree": [[-1, -2]]}, ValueError, "for 3 objects")]:
        with pytest.raises(error, match=says):
            tc.integrate_data(found, k_weight=30, **options)
    with pytest.warns(UserWarning, match="1 of the 3 features_to_integrate .*none"):
        out = tc.integrate_data(found, k_weight=30, features_to_integrate=["none", *FEATURES[:2]])
    assert out.assays["integrated"].features() == FEATURES[:2]
    with pytest.raises(ValueError, match=r"only \[-3, -1\] are there .* -1, -3 are the references"):
        tc.integrate_data(anchors("two"), k_weight=30, sample_tree=[[-1, -2]])


# -------------------------------------------------------------- label transfer

CELLS, INFO = _counts("transfer")
VARIABLE = (DATA / "transfer" / "variable_features.txt").read_text().split()


@pytest.fixture(scope="module")
def mapped():
    names = INFO.index[INFO["object"] == "reference"]
    reference = _make(CELLS[names], INFO.loc[names, ["type"]])
    reference.meta_data["spread"] = np.resize(["x", "y", "z"], len(names))
    reference.get_assay().variable_features = VARIABLE
    query = _make(CELLS[R["query_cells"]])
    for obj in (reference, query):
        tc.scale_data(obj, features=VARIABLE)
        tc.run_pca(obj, n_pcs=20, features=VARIABLE)
    tc.run_umap(reference, dims=range(15))
    query.get_assay().variable_features = VARIABLE[10:]
    return reference, query


FOUND = {
    "plain": {}, "npcs": {"npcs": 12},
    "project_query": {"project_query": True},
    "project_query_stored": {"project_query": True, "reference_reduction": "pca",
                             "anchor_features": VARIABLE},
    "assays": {"reference_assay": "ALT", "query_assay": "ALT", "anchor_features": VARIABLE},
    "query_assay": {"query_assay": "ALT"},
    "cca": {"reduction": "cca"},
}


def _found(mapped, name):
    return tc.find_transfer_anchors(*mapped, dims=10, **FOUND[name])


@pytest.mark.parametrize("name", FOUND)
def test_find_transfer_anchors(mapped, name):
    assert set(R["transfer"]) == set(FOUND)
    _same_anchors(_found(mapped, name), R["transfer"][name])
    assert {obj.active_assay for obj in mapped} == {"RNA"}


LABELS = {
    "project_query": ("project_query", lambda q: {}),
    "assays": ("assays", lambda q: {}),
    "dims": ("plain", lambda q: {"dims": [0, 2, 3, 4, 5]}),
    "dims_l2": ("plain", lambda q: {"dims": [0, 2, 3, 4, 5], "l2_norm": True}),
    "harmony": ("plain", lambda q: {"weight_reduction": q.reductions["pca"],
                                    "dims": [0, 1, 3, 4, 5, 6, 7, 8]}),
    "own_pca": ("plain", lambda q: {"weight_reduction": "pca", "dims": 8}),
}


@pytest.mark.parametrize("name", LABELS)
def test_transfer_data(mapped, name):
    assert set(R["labels"]) == set(LABELS)
    stored, (found, options) = R["labels"][name], LABELS[name]
    ours = tc.transfer_data(_found(mapped, found), "spread", **options(mapped[1]))
    assert list(ours["predicted.id"]) == stored["predicted"]
    for label in "xyz":
        np.testing.assert_allclose(ours[f"prediction.score.{label}"], stored[label], atol=1e-8)


def test_several_labels_give_what_one_call_each_gives(mapped):
    anchors = _found(mapped, "plain")
    matrix = pd.DataFrame(np.arange(2.0 * len(mapped[0])).reshape(2, -1))
    refdata = {"cell_type": "type", "spread": mapped[0].meta_data["spread"], "alt": "ALT",
               "matrix": matrix}
    together = tc.transfer_data(anchors, refdata, refdata_features={"matrix": ["one", "two"]})
    assert list(together) == list(refdata)
    for name, one in refdata.items():
        alone = tc.transfer_data(anchors, one,
                                 refdata_features=["one", "two"] if name == "matrix" else None)
        pd.testing.assert_frame_equal(together[name], alone)


@pytest.fixture(scope="module")
def stored(mapped):
    return tc.find_transfer_anchors(*mapped, dims=10, reference_reduction="pca")


REFDATA = {"cell_type": "type", "spread": "spread", "imputed": "ALT"}


def test_map_query_with_several_labels(mapped, stored):
    query, r = mapped[1], R["map_query"]
    before, assays = set(query.meta_data.columns), set(query.assays)
    # Twice: the second call replaces what the first one wrote.
    tc.map_query(stored, REFDATA)
    returned = tc.map_query(stored, REFDATA, reference_dims=range(6))
    assert sorted(set(query.meta_data.columns) - before) == r["columns"]
    assert set(query.assays) - assays == set(r["assays"])
    for name in ("cell_type", "spread"):
        assert list(query.meta_data[f"predicted.{name}"]) == r[name]
        np.testing.assert_allclose(query.meta_data[f"predicted.{name}.score"], r[f"{name}_score"],
                                   atol=1e-8)
        assert list(returned[name]["predicted.id"]) == r[name]
    scores = query.assays["prediction.score.spread"]
    assert scores.features() == r["score_labels"]
    np.testing.assert_allclose(np.asarray(scores.layer_data("data"))[:, R["some_cells"]],
                               r["scores"], atol=1e-8)
    imputed = query.assays["imputed"]
    rows = [imputed.features().index(g) for g in r["imputed_genes"]]
    np.testing.assert_allclose(np.asarray(imputed.layer_data("data"))[np.ix_(rows, R["some_cells"])],
                               r["imputed"], atol=1e-8)
    assert query.fetch_data(["predicted.spread", imputed.key + r["imputed_genes"][0]]).shape == (
        len(query), 2)


@pytest.mark.parametrize("name, options", [
    ("all_dims", {}), ("six_dims", {"reference_dims": range(6)}),
    ("three_to_eight", {"reference_dims": range(2, 8)}),
    ("three_to_eight", {"reference_dims": range(2, 8), "query_dims": range(2, 8)})])
def test_map_query_searches_the_dimensions_asked_for(mapped, stored, name, options):
    tc.map_query(stored, **options)
    umap = mapped[1].reductions["ref.umap"].misc
    near = np.sort(umap["neighbors"][R["some_cells"]], axis=1)
    np.testing.assert_array_equal(near, R["map_query"][name])
    assert umap["reference_dims"] == list(options.get("reference_dims", range(10)))
    assert mapped[1].reductions["ref.pca"].cell_embeddings.shape[1] == 10
    assert R["map_query"]["all_dims"] != R["map_query"]["six_dims"]


def test_map_query_reads_the_assay_of_the_anchors(mapped):
    reference, query = (copy.copy(obj) for obj in mapped)
    for obj in (reference, query):
        obj.reductions, obj.assays = dict(obj.reductions), dict(obj.assays)
    anchors = tc.find_transfer_anchors(reference, query, dims=10, query_assay="ALT")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tc.map_query(anchors, reduction_model=None)
        ours = query.reductions["ref.pca"]
        query.active_assay = "ALT"
        tc.map_query(tc.find_transfer_anchors(reference, query, dims=10), reduction_model=None)
    assert ours.assay_used == "ALT"
    np.testing.assert_allclose(ours.cell_embeddings, query.reductions["ref.pca"].cell_embeddings,
                               atol=1e-12)


def test_transfer_says_what_is_wrong(mapped, stored):
    reference, query = mapped
    plain = _found(mapped, "plain")
    refused = R["refused"]
    assert "not compatible with reduction = 'cca'" in refused["project_query_cca"]
    with pytest.raises(ValueError, match="project_query needs reduction='pcaproject'"):
        tc.find_transfer_anchors(reference, query, reduction="cca", project_query=True)
    with pytest.raises(KeyError, match="The query has no assay 'ADT'"):
        tc.find_transfer_anchors(reference, query, query_assay="ADT")
    with pytest.warns(UserWarning, match=r"npcs \(5\) is smaller than the 10"):
        few = tc.find_transfer_anchors(reference, query, dims=10, npcs=5)
    pd.testing.assert_frame_equal(few.anchors, plain.anchors)

    assert refused["weight_reduction_dims"] == "Please specify dims"
    assert "larger than the number of available dimensions" in refused["weight_dims"]
    assert "not present in the provided anchorset" in refused["weight_reduction_name"]
    for options, says in [
            ({"weight_reduction": query.reductions["pca"]}, "Say which dimensions"),
            ({"weight_reduction": query.reductions["pca"], "dims": 5, "l2_norm": True}, "l2_norm has"),
            ({"dims": 12}, "among the 10 of the weight reduction"),
            ({"dims": []}, "among the 10 of the weight reduction"),
            ({"weight_reduction": "cca"}, r"neither the space of these anchors \('pcaproject'\)"),
            ({"refdata_features": {"a": ["g"]}}, "refdata is not")]:
        with pytest.raises(ValueError, match=says):
            tc.transfer_data(plain, "spread", **options)
    for refdata, error, says in [
            ({}, ValueError, "empty dict"), ({1: "type"}, TypeError, "keys of refdata"),
            ({"a": None}, TypeError, "must be labels or a matrix"), ("no", KeyError, "neither a column")]:
        with pytest.raises(error, match=says):
            tc.transfer_data(plain, refdata)

    for options, says in [
            ({"reference_dims": range(8, 12)}, r"has \[10, 11\], which the anchors do not use"),
            ({"reference_dims": range(6), "query_dims": range(5)}, "query_dims has 5 dimensions"),
            ({"query_dims": range(12)}, "query's 'corrected projection'"),
            ({"refdata": {"RNA": "type"}}, "already has an assay 'RNA'")]:
        with pytest.raises(ValueError, match=says):
            tc.map_query(stored, **options)
    with pytest.raises(ValueError, match="needs anchors in the reference's PCA"):
        tc.map_query(_found(mapped, "project_query"), "type")
    with pytest.warns(UserWarning, match="not used with cca anchors"):
        tc.map_query(_found(mapped, "cca"), reference_dims=range(3), reduction_model=None)
