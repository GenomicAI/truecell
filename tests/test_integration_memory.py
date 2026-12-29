"""Integration and label transfer without tables that grow with cells × cells or
anchors × cells: the same numbers as the plain formulas, and a limit on the memory.
"""
import tracemalloc

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
import truecell.anchors as anchors_module
import truecell.preprocessing as preprocessing
import truecell.transfer as transfer
from truecell._utils import row_blocks
from truecell.anchors import _anchor_weights, _cca, _l2_normalize_rows, _standardize_cols

GENES = [f"g{i}" for i in range(150)]


def _batch(n: int, name: str, shift: float, seed: int):
    """``n`` cells of four types, with a batch effect on half of the genes."""
    rng = np.random.default_rng(seed)
    types = rng.integers(0, 4, n)
    level = np.random.default_rng(0).gamma(2.0, 1.5, (len(GENES), 4))[:, types]
    level[::2] *= 1 + shift
    obj = tc.create_truecell_object(sp.csc_matrix(rng.poisson(level).astype(float)),
                                    feature_names=GENES,
                                    cell_names=[f"{name}{i}" for i in range(n)])
    obj.meta_data["type"] = [f"t{t}" for t in types]
    tc.normalize_data(obj)
    obj.get_assay().variable_features = GENES
    return obj


def _scaled(obj):
    tc.scale_data(obj, features=GENES)
    tc.run_pca(obj, n_pcs=10, features=GENES)
    return obj


@pytest.fixture(scope="module")
def small():
    return [_scaled(_batch(n, name, shift, seed)) for n, name, shift, seed in
            [(130, "a", 0.0, 1), (160, "b", 0.4, 2), (110, "c", 0.8, 3)]]


# ---------------------------------------------------------------------------
# The same numbers
# ---------------------------------------------------------------------------

def _walked(query, cells, scores, k_weight, sd_weight):
    """FindWeightsC as it is written: outwards over the anchor cells, each one's anchors in
    the order of the list, until there are ``k_weight`` of them."""
    unique = np.unique(cells)
    out = np.zeros((len(cells), len(query)))
    for c, cell in enumerate(query):
        far = np.sqrt(((query[unique] - cell) ** 2).sum(axis=1))
        near = np.argsort(far, kind="stable")[:k_weight]
        filled = 0
        for u in near:
            for a in np.flatnonzero(cells == unique[u]):
                if filled < k_weight:
                    away = 1 - far[u] / far[near[-1]]
                    out[a, c] = 1 - np.exp(-away * scores[a] / (2 / sd_weight) ** 2)
                    filled += 1
    return out / out.sum(axis=0)


@pytest.mark.parametrize("k_weight, sd_weight", [(2, 1.0), (7, 1.0), (40, 0.5), (100, 2.0)])
def test_the_weights_are_findweights_and_sparse(k_weight, sd_weight):
    rng = np.random.default_rng(k_weight)
    query, cells = rng.normal(size=(250, 6)), rng.integers(0, 250, 420)
    scores = rng.uniform(0.05, 1, 420)
    got = _anchor_weights(query, cells, scores, k_weight, sd_weight)
    assert sp.issparse(got) and got.getnnz(axis=0).max() <= k_weight
    np.testing.assert_allclose(got.toarray(), _walked(query, cells, scores, k_weight, sd_weight),
                               atol=1e-7)      # a cell's distance to itself is only near 0


def test_a_cell_whose_anchors_all_score_0_has_no_weights():
    """Not NaN: 0 divided by their sum."""
    query = np.r_[np.linspace(0, 1, 10), np.linspace(50, 51, 10)][:, None]
    scores = np.r_[np.zeros(10), np.ones(10)]
    got = _anchor_weights(query, np.arange(20), scores, 5, 1.0).toarray()
    np.testing.assert_array_equal(got[:, :10], 0)
    np.testing.assert_allclose(got[:, 10:].sum(axis=0), 1)


@pytest.mark.parametrize("n", [0, 1, 199, 200, 201, 400, 401])
def test_the_blocks_have_every_row_once(n):
    assert [i for rows in row_blocks(n) for i in range(n)[rows]] == list(range(n))
    assert all(0 < rows.stop - rows.start <= 200 for rows in row_blocks(n))


@pytest.mark.parametrize("genes, n_a, n_b", [(40, 90, 70), (90, 60, 25), (50, 30, 120)])
def test_the_canonical_vectors_are_those_of_the_cells_by_cells_table(genes, n_a, n_b):
    """More cells than genes, fewer, and one of each, with a gene that is 0 in one batch."""
    rng = np.random.default_rng(genes)
    shared = rng.normal(size=(genes, 12)) * np.linspace(4, 1, 12)
    A, B = (shared @ rng.normal(size=(12, n)) + 0.3 * rng.normal(size=(genes, n))
            for n in (n_a, n_b))
    B[3] = 0
    left, _, right = np.linalg.svd(_standardize_cols(A).T @ _standardize_cols(B),
                                   full_matrices=False)
    table = np.vstack([left[:, :10], right[:10].T])
    table *= np.sign(table[0])
    got_a, got_b, loadings = _cca(A, B, 10, l2=False)
    np.testing.assert_allclose(np.vstack([got_a, got_b]), table, atol=1e-9)
    np.testing.assert_allclose(loadings, np.hstack([A, B]) @ table, atol=1e-9)
    np.testing.assert_allclose(_cca(A, B, 10)[1], _l2_normalize_rows(table[n_a:]), atol=1e-9)


def test_one_cell_of_a_pair_moves_by_the_weighted_vectors(small):
    """The correction by hand, for one dataset onto another."""
    found = tc.find_integration_anchors(small[:2], anchor_features=GENES, dims=10, reference=1)
    out = tc.integrate_data(found, k_weight=20, weight_reduction="pca")
    onto, moved = (obj.get_assay().layer_data("data", features=GENES).toarray()
                   for obj in (small[1], small[0]))
    table = found.anchors
    weights = _anchor_weights(small[0].reductions["pca"].cell_embeddings,
                              table["cell2"].to_numpy(), table["score"].to_numpy(), 20, 1.0)
    want = moved + (onto[:, table["cell1"]] - moved[:, table["cell2"]]) @ weights.toarray()
    got = out.assays["integrated"]
    np.testing.assert_allclose(got.data[:, :160], onto, atol=0)
    np.testing.assert_allclose(got.data[:, 160:], want, atol=1e-6)
    assert out.cell_names() == small[1].cell_names() + small[0].cell_names()


@pytest.fixture
def blocks_of(monkeypatch):
    def use(size):
        for module in (anchors_module, preprocessing, transfer):
            monkeypatch.setattr(module, "row_blocks", lambda n: (
                slice(i, min(i + size, n)) for i in range(0, n, size)))
    return use


def test_the_size_of_the_blocks_changes_nothing(small, blocks_of):
    def run():
        everything = tc.find_integration_anchors(small, anchor_features=GENES, dims=10)
        two = tc.find_integration_anchors(small, anchor_features=GENES, dims=10, reference=[0, 2])
        pair = tc.find_transfer_anchors(small[1], small[0], dims=10)
        return [np.asarray(tc.integrate_data(everything, k_weight=30).assays["integrated"].data),
                np.asarray(tc.integrate_data(two, k_weight=30).assays["integrated"].data),
                tc.transfer_data(pair, "RNA", k_weight=20).to_numpy()]

    blocks_of(10_000)
    whole = run()
    for size in (1, 7, 149):
        blocks_of(size)
        for got, want in zip(run(), whole):
            np.testing.assert_allclose(got, want, atol=1e-6)


def test_the_callers_matrices_are_not_corrected(small):
    """The correction overwrites its matrix, which has to be a copy."""
    sct = [_batch(150, name, shift, seed) for name, shift, seed in [("a", 0.0, 1), ("b", 0.5, 2)]]
    for obj in sct:
        tc.sctransform(obj)
    chosen = tc.select_integration_features(sct, nfeatures=60)
    ready = tc.prep_sct_integration(sct, anchor_features=chosen)
    merged = small[0].merge(small[1:])
    merged.meta_data["batch"] = [c[0] for c in merged.cell_names()]
    tc.normalize_data(merged)
    _scaled(merged)
    held = ([(obj.get_assay(), layer) for obj in small for layer in ("data", "scale.data")]
            + [(obj.get_assay(), "scale.data") for obj in ready])

    def values():
        found = [layer.toarray() if sp.issparse(layer) else np.array(layer)
                 for layer in (assay.layer_data(name) for assay, name in held)]
        return [*found, merged.reductions["pca"].cell_embeddings.copy()]

    before = values()
    tc.integrate_data(tc.find_integration_anchors(small, anchor_features=GENES, dims=10),
                      k_weight=30)
    tc.integrate_data(tc.find_integration_anchors(ready, anchor_features=chosen, dims=10,
                                                  normalization_method="SCT"), k_weight=30)
    tc.integrate_layers(merged, method="rpca", group_by="batch", new_reduction="rpca",
                        anchor_features=GENES, dims=10, k_weight=30)
    assert not np.allclose(merged.reductions["rpca"].cell_embeddings, before[-1])
    for got, want in zip(values(), before):
        np.testing.assert_array_equal(got, want)


def test_predicted_expression_is_the_same_from_any_kind_of_matrix(small, tmp_path):
    reference, query = small[1], small[0]
    found = tc.find_transfer_anchors(reference, query, dims=10)
    values = reference.get_assay().layer_data("data", features=GENES)
    dense, table = values.toarray(), found.anchors
    weights = transfer._transfer_weights(found, 20, 1.0).toarray()
    want = dense[:, table["cell1"]] @ weights.T
    on_disk = tc.write_lazy_matrix(values, tmp_path / "data")
    for refdata in (dense, sp.csr_matrix(values), sp.coo_matrix(values), on_disk,
                    pd.DataFrame(dense, index=GENES, columns=reference.cell_names()), "RNA"):
        got = tc.transfer_data(found, refdata, k_weight=20)
        assert got.shape == (150, 130)
        np.testing.assert_allclose(got.to_numpy(), want, atol=1e-6)


def test_a_missing_value_reaches_only_the_cells_that_use_it(small):
    """Its anchors are the only ones it is multiplied with, as in Seurat's sparse product."""
    found = tc.find_transfer_anchors(small[1], small[0], dims=10)
    values = small[1].get_assay().layer_data("data", features=GENES).toarray()
    cell = found.anchors["cell1"].iloc[0]
    values[4, cell] = np.nan
    got = tc.transfer_data(found, values, k_weight=5).to_numpy()
    weights = transfer._transfer_weights(found, 5, 1.0)
    uses = weights[:, np.flatnonzero(found.anchors["cell1"] == cell)].getnnz(axis=1) > 0
    assert 0 < uses.sum() < len(uses)
    np.testing.assert_array_equal(np.isnan(got[4]), uses)
    assert np.isfinite(np.delete(got, 4, axis=0)).all()


# ---------------------------------------------------------------------------
# The memory
# ---------------------------------------------------------------------------

def _peak(call) -> tuple[float, object]:
    """The most memory ``call`` holds at once, in megabytes, and what it returns."""
    tracemalloc.start()
    try:
        out = call()
        return tracemalloc.get_traced_memory()[1] / 1e6, out
    finally:
        tracemalloc.stop()


@pytest.fixture(scope="module")
def large():
    return [_scaled(_batch(3000, name, shift, seed))
            for name, shift, seed in [("a", 0.0, 1), ("b", 0.4, 2)]]


def test_the_steps_stay_within_their_memory(large):
    """The genes × cells matrix is 7 MB. A table of cells × cells is 72 MB, and one of
    anchors × cells 160 MB or more: with them these took 240 to 550 MB. They take 18 to 48."""
    limits, took = {}, {}

    def step(name, limit, call):
        limits[name] = limit
        took[name], out = _peak(call)
        return out

    options = {"anchor_features": GENES, "dims": 10, "k_filter": None}
    found = step("CCA anchors", 65, lambda: tc.find_integration_anchors(large, **options))
    assert len(found.anchors) > 5000
    step("integrate_data", 70, lambda: tc.integrate_data(found))
    step("CCA transfer anchors", 65,
         lambda: tc.find_transfer_anchors(*large, dims=10, reduction="cca"))
    pair = tc.find_transfer_anchors(*large, dims=10)
    assert len(pair.anchors) > 5000
    step("labels", 40, lambda: tc.transfer_data(pair, "type"))
    step("expression", 40, lambda: tc.transfer_data(pair, "RNA"))
    step("map_query", 40, lambda: tc.map_query(pair, refdata="type", reduction_model=None))
    assert {name: mb for name, mb in took.items() if mb > limits[name]} == {}, limits


@pytest.mark.parametrize("held", ["sparse", "on disk"])
def test_predicted_expression_takes_little_more_than_its_result(large, tmp_path, held):
    """2,000 genes for 3,000 cells: 48 MB, which is also the size of a dense ``refdata``."""
    pair = tc.find_transfer_anchors(*large, dims=10)
    rng = np.random.default_rng(0)
    refdata = sp.csc_matrix(rng.random((2000, 3000)) * (rng.random((2000, 3000)) < 0.05))
    if held == "on disk":
        refdata = tc.write_lazy_matrix(refdata, tmp_path / "refdata")
    peak, out = _peak(lambda: tc.transfer_data(pair, refdata))
    assert out.shape == (2000, 3000)
    assert peak < 1.6 * 48
