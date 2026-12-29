"""Label transfer and integration on awkward input, against Seurat 6.0.1 (#505, #506).

The other tests against Seurat use the two datasets as they are. Here a cell has no counts, a
dataset lacks genes, labels are missing or belong to 3 cells, and the batches differ much in size
or share no cell type. The numbers are in ``tests/data/awkward_anchors_r_reference.json``.

Regenerate with:

    Rscript tests/data/make_awkward_anchors_r_reference.R
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.io import read_10x

DATA = Path(__file__).parent / "data"
R = json.loads((DATA / "awkward_anchors_r_reference.json").read_text())
CHANGES = R["changes"]


def _counts(folder):
    counts, genes, cells = read_10x(DATA / folder)
    meta = pd.read_csv(DATA / folder / "metadata.csv", index_col=0)
    return pd.DataFrame(np.asarray(counts.todense()), index=genes, columns=cells), meta


def _make(counts, meta=None):
    obj = tc.create_truecell_object(
        sp.csc_matrix(counts.to_numpy(float)), feature_names=list(counts.index),
        cell_names=list(counts.columns), min_cells=0, min_features=0, meta_data=meta)
    tc.normalize_data(obj)
    return obj


def _emptied(counts, cells):
    counts = counts.copy()
    counts[cells] = 0.0
    return counts


def _silent(counts, genes):
    counts = counts.copy()
    counts.loc[genes] = 0.0
    return counts


def _same_anchors(ours, stored, columns=("cell1", "cell2")):
    """The same pairs of cells, in any order, with the same scores."""
    ours = ours.sort_values(list(columns))
    want = pd.DataFrame({c: stored[c] for c in (*columns, "score")}).sort_values(list(columns))
    for column in columns:
        np.testing.assert_array_equal(ours[column], want[column])
    np.testing.assert_allclose(ours["score"], want["score"], atol=1e-9)


# -------------------------------------------------------------- label transfer

COUNTS, META = _counts("transfer")
VARIABLE = (DATA / "transfer" / "variable_features.txt").read_text().split()
REFERENCE = COUNTS[META.index[META["object"] == "reference"]]
QUERY = COUNTS[META.index[(META["object"] == "query") & META["in_full"]]]


def _spread(labels):
    return np.resize(np.array(labels, dtype=object), REFERENCE.shape[1])


def _some_missing():
    labels = _spread(["x", "y", "z"])
    labels[::7] = None
    return labels


def _rare():
    labels = META.loc[REFERENCE.columns, "type"].to_numpy(object)
    labels[:3] = "rare"
    return labels


def _transfer(refdata=None, ref=REFERENCE, query=QUERY, **options):
    reference = _make(ref)
    reference.get_assay().variable_features = VARIABLE
    anchors = tc.find_transfer_anchors(reference, _make(query), dims=10)
    refdata = _spread(["x", "y", "z"]) if refdata is None else refdata
    return anchors.anchors, tc.transfer_data(anchors, refdata, **options)


def _log_normalized(counts):
    return np.log1p(counts / counts.sum() * 1e4)


MAPPING = {
    "labels_missing": lambda: _transfer(_some_missing()),
    "empty_cells": lambda: _transfer(ref=_emptied(REFERENCE, CHANGES["empty_cells"][:1]),
                                     query=_emptied(QUERY, CHANGES["empty_cells"][1:])),
    "genes_absent": lambda: _transfer(query=QUERY.drop(index=CHANGES["genes"])),
    "genes_silent": lambda: _transfer(query=_silent(QUERY, CHANGES["genes"])),
    "rare_label": lambda: _transfer(_rare()),
    "odd_labels": lambda: _transfer(_spread(["T cell_1", "B-cell", "CD4+ T"])),
}


def test_the_reference_covers_the_cases():
    assert set(R["mapping"]) == {*MAPPING, "matrix"}
    assert not REFERENCE.loc[CHANGES["genes"]].eq(0).all(axis=None)
    assert len({len(run["score"]) for run in R["mapping"].values()}) == 4      # the changes matter


@pytest.mark.parametrize("name", MAPPING)
def test_labels_are_transferred_as_in_seurat(name):
    run = R["mapping"][name]
    anchors, found = MAPPING[name]()
    _same_anchors(anchors, run)
    assert list(found["predicted.id"]) == run["predicted"]
    np.testing.assert_allclose(found.iloc[:, 1:-1].to_numpy(float).T, run["scores"], atol=1e-9)
    # R's data.frame() turns what is not a letter, digit, dot or underscore into a dot.
    made_valid = found.columns.str.replace(r"[^\w.]", ".", regex=True)
    assert list(made_valid) == run["columns"]
    assert (list(found.columns) == run["columns"]) == (name != "odd_labels")


def test_a_matrix_is_imputed_as_in_seurat():
    run = R["mapping"]["matrix"]
    _, found = _transfer(_log_normalized(REFERENCE).loc[run["genes"]])
    assert list(found.index) == run["genes"] and list(found.columns) == list(QUERY.columns)
    np.testing.assert_allclose(found, run["imputed"], atol=1e-8)


def test_input_that_seurat_refuses_too():
    assert "k.score to be smaller" in R["refused"]["small_query"]
    with pytest.raises(ValueError, match=r"k_score \(30\) must be smaller than .* query \(8\)"):
        _transfer(query=QUERY[CHANGES["small_query"]])
    assert "less than k.weight" in R["refused"]["k_weight"]
    with pytest.raises(ValueError, match=r"anchor cells \(200\) is less than k_weight \(400\)"):
        _transfer(k_weight=400)


def test_numbers_are_labels_here_and_refused_by_seurat():
    """Cluster numbers are numbers in pandas, and text or factors in Seurat."""
    assert "None of the provided refdata elements are valid" in R["refused"]["number_labels"]
    _, numbers = _transfer(np.resize([10, 2, 1], REFERENCE.shape[1]))
    _, text = _transfer(_spread(["10", "2", "1"]))
    assert list(numbers["predicted.id"].astype(str)) == list(text["predicted.id"])
    np.testing.assert_allclose(numbers["prediction.score.10"], text["prediction.score.10"], atol=1e-9)


def test_map_query_with_all_of_it_at_once():
    run = R["map_query"]
    empty_ref, empty_query = CHANGES["empty_cells"]
    reference = _make(_emptied(REFERENCE, [empty_ref]))
    reference.get_assay().variable_features = VARIABLE
    tc.scale_data(reference)
    tc.run_pca(reference, n_pcs=20)
    tc.run_umap(reference, dims=range(20))
    query = _make(_emptied(_silent(QUERY, CHANGES["genes"]), [empty_query]))
    labels = _rare()
    labels[5::7] = None
    anchors = tc.find_transfer_anchors(reference, query, reference_reduction="pca", dims=10)
    assert len(anchors.anchors) == run["anchors"]
    found = tc.map_query(anchors, refdata=labels)
    assert list(found["predicted.id"]) == run["predicted"]
    np.testing.assert_allclose(found["prediction.score.max"], run["score"], atol=1e-9)
    placed, want = query.reductions["ref.pca"].cell_embeddings[run["some"]], np.array(run["ref_pca"])
    np.testing.assert_allclose(placed * np.sign((placed * want).sum(axis=0)), want, atol=1e-7)
    # The reference cells the UMAP model places each query cell from.
    near = query.reductions["ref.umap"].misc["neighbors"][run["some"]]
    np.testing.assert_array_equal(np.sort(near, axis=1), run["neighbours"])
    assert np.isfinite(query.reductions["ref.umap"].cell_embeddings).all()
    alone = tc.project_umap(query, reference, query_reduction="ref.pca", reduction_name="alone")
    np.testing.assert_array_equal(np.sort(alone.misc["neighbors"][run["some"]], axis=1), run["neighbours"])


# ----------------------------------------------------------------- integration

INTEGRATION, TYPES = _counts("integration")
FEATURES = CHANGES["features"]


def _batch(name, drop=None):
    keep = TYPES["batch"] == name
    if drop is not None:
        keep &= TYPES["type"] != drop
    return INTEGRATION[TYPES.index[keep]]


A, B, C = map(_batch, "abc")
FEW = B[CHANGES["few_b"]]                       # 33 cells
NO_BC = _batch("b", drop="Bc")
ONLY_BC = A[[c for c in A if TYPES.loc[c, "type"] == "Bc"]]
BATCHES = {
    "sizes_differ": [A, FEW],
    "type_missing": [A, NO_BC],
    "nothing_shared": [ONLY_BC, NO_BC],
    "empty_cell": [A, _emptied(B, [CHANGES["empty_b"]]), C],
    "genes_silent": [A, _silent(B, CHANGES["silent_b"])],
    "genes_absent": [A, B.drop(index=CHANGES["silent_b"])],
}


def _anchors(batches, **options):
    return tc.find_integration_anchors([_make(b) for b in batches], anchor_features=FEATURES,
                                       **{"dims": 10, **options})


def _integrated(anchors):
    assay = tc.integrate_data(anchors, k_weight=30).assays["integrated"]
    return pd.DataFrame(np.asarray(assay.get_assay_data("data")), index=assay.features(), columns=assay.cells())


def _is_seurats(anchors, name):
    run = R["integration"][name]
    _same_anchors(anchors.anchors, run, ("dataset1", "dataset2", "cell1", "cell2"))
    values = _integrated(anchors)
    assert len(values) == run["n_genes"]
    cells = [c for batch in BATCHES[name] for c in batch]
    np.testing.assert_allclose(values.loc[run["genes"], cells], run["integrated"], atol=1e-7)


@pytest.mark.parametrize("name", [n for n in BATCHES if n != "genes_absent"])
def test_the_integrated_expression_is_seurats(name):
    # The filter is off for the empty cell. It is as far from one cell as from any other there,
    # so rounding decides which of its anchors stay.
    options = {"k_filter": None} if name == "empty_cell" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        anchors = _anchors(BATCHES[name], **options)
    _is_seurats(anchors, name)


def test_genes_a_batch_lacks_are_left_out_where_seurat_makes_values_up():
    """The result is Seurat's on the genes both batches have."""
    kept = R["genes_kept"]
    assert kept["n_genes"] == len(FEATURES) and kept["mean_in_b"] > 1 and kept["others_move"] > 1
    with pytest.warns(UserWarning, match="10 of the 60 anchor features") as caught:
        anchors = _anchors(BATCHES["genes_absent"])
    assert all(gene in str(caught[0].message) for gene in CHANGES["silent_b"])
    _is_seurats(anchors, "genes_absent")


@pytest.fixture(scope="module")
def layered():
    made = {}

    def make(name):
        if name not in made:
            batches = BATCHES[name]
            whole = pd.concat(batches, axis=1)
            column = np.repeat(list("abc")[:len(batches)], [b.shape[1] for b in batches])
            obj = _make(whole, pd.DataFrame({"batch": column}, index=whole.columns))
            obj.get_assay().variable_features = FEATURES
            tc.scale_data(obj)
            tc.run_pca(obj, n_pcs=10)
            made[name] = obj
        return made[name]

    return make


@pytest.mark.parametrize("method", ["cca", "rpca"])
@pytest.mark.parametrize("name", ["sizes_differ", "type_missing", "empty_cell"])
def test_integrate_layers_is_seurats(layered, method, name):
    """The corrected PCA, which is what ``integrate_embeddings`` makes of the anchors."""
    run, obj = R["layers"][method][name], layered(name)
    tc.integrate_layers(obj, method=method, group_by="batch", anchor_features=FEATURES, dims=10,
                        k_weight=30)
    before, ours = (obj.reductions[r].cell_embeddings[run["some"]] for r in ("pca", method))
    want = np.array(run["embedding"])
    ours = ours * np.sign((ours * want).sum(axis=0))
    np.testing.assert_allclose(ours, want, atol=1e-7)
    assert np.abs(np.abs(before) - np.abs(want)).max() > 1            # something was corrected


# ---------------------------------------------------------- very small batches


def test_a_batch_too_small_for_k_score_is_named_where_seurat_stops():
    assert "more nearest neighbours than there are points" in R["refused"]["batch_of_30"]
    assert R["refused"]["batch_of_31"] == "nothing"
    enough = pytest.warns(UserWarning, match=(
        r"^Too few cells for k_score=30: object 1 has 30 cells\. .* A k_score below 30 "))
    with enough as caught:
        small = _anchors([A, B.iloc[:, :30]], dims=5)
    assert [w.filename for w in caught if "Too few" in str(w.message)] == [__file__]
    assert len(small.anchors)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _anchors([A, B.iloc[:, :31]], dims=5)
        _anchors([A, B.iloc[:, :30]], dims=5, k_score=29)


def test_every_small_batch_is_named_with_the_larger_of_the_two_settings():
    with pytest.warns(UserWarning, match=r"k_anchor=12: object 0 has 12 cells, object 2 has 9 cells\. "
                                         r".* A k_anchor below 9 "):
        _anchors([B.iloc[:, :12], A, B.iloc[:, 20:29]], dims=4, k_score=10, k_anchor=12)


@pytest.mark.parametrize("method", ["cca", "rpca"])
def test_integrate_layers_names_the_batch_at_the_callers_line(method):
    whole = pd.concat([A, B.iloc[:, 70:98]], axis=1)
    obj = _make(whole, pd.DataFrame({"batch": ["big"] * A.shape[1] + ["small"] * 28}, index=whole.columns))
    obj.get_assay().variable_features = FEATURES
    tc.scale_data(obj)
    tc.run_pca(obj, n_pcs=10)
    with pytest.warns(UserWarning, match=r"k_score=30: batch 'small' has 28 cells\.") as caught:
        tc.integrate_layers(obj, method=method, group_by="batch", anchor_features=FEATURES, dims=10,
                            k_weight=10)
    assert [w.filename for w in caught if "Too few" in str(w.message)] == [__file__]
    assert not any("object 1" in str(w.message) for w in caught)
