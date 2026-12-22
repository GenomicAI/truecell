"""Integration and sketching when only some cells have the assay (#404)."""
import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc


def _rna(n, seed, prefix):
    rng = np.random.default_rng(seed)
    rate = np.where(np.arange(60)[:, None] % 3 == np.arange(n)[None, :] % 3, 9.0, 1.0)
    counts = rng.poisson(rate * rng.uniform(.7, 1.3, (60, 1)))
    return tc.create_truecell_object(
        sp.csc_matrix(counts.astype(float)), feature_names=[f"g{i}" for i in range(60)],
        cell_names=[f"{prefix}{i}" for i in range(n)], min_cells=0, min_features=0)


def _protein_only(n):
    counts = np.random.default_rng(9).poisson(5, (8, n)).astype(float)
    return tc.create_truecell_object(
        sp.csc_matrix(counts), assay="ADT", feature_names=[f"P{i}" for i in range(8)],
        cell_names=[f"p{i}" for i in range(n)], min_cells=0, min_features=0)


def _prepared(obj):
    genes = obj.assays["RNA"].features()
    tc.normalize_data(obj)
    obj.assays["RNA"].variable_features = genes
    tc.scale_data(obj, features=genes)
    tc.run_pca(obj, n_pcs=10, features=genes)
    obj.meta_data["batch"] = [c[0] for c in obj.cell_names()]
    return obj


@pytest.fixture
def whole():
    return _prepared(_rna(90, 1, "a").merge(_rna(80, 2, "b")))


@pytest.fixture
def mixed():
    obj = _rna(90, 1, "a").merge([_protein_only(30), _rna(80, 2, "b")])
    return _prepared(obj)


@pytest.mark.parametrize("method", ["cca", "rpca"])
def test_the_assays_cells_are_integrated(whole, mixed, method):
    kwargs = {"method": method, "group_by": "batch", "new_reduction": "new", "dims": 8, "k_weight": 20}
    for obj in (whole, mixed):
        tc.integrate_layers(obj, **kwargs)
    got, want = (o.reductions["new"] for o in (mixed, whole))
    assert got.cells() == want.cells() == whole.cell_names()
    np.testing.assert_allclose(got.cell_embeddings, want.cell_embeddings, atol=1e-8)


@pytest.mark.parametrize("nsketch", [5000, 100])
def test_leverage_and_sketch(whole, mixed, nsketch):
    want = tc.leverage_score(whole, nsketch=nsketch)
    got = tc.leverage_score(mixed, nsketch=nsketch)
    has = np.array([not c.startswith("p") for c in mixed.cell_names()])
    assert np.isnan(got[~has]).all()
    np.testing.assert_allclose(got[has], want, rtol=1e-9)
    for method in ("LeverageScore", "Uniform"):
        a, b = (tc.sketch_data(o, ncells=40, method=method, nsketch=nsketch) for o in (whole, mixed))
        assert a.cell_names() == b.cell_names()


def test_the_assay_named_is_the_one_sketched(whole, mixed):
    mixed.active_assay = "ADT"
    with pytest.warns(UserWarning, match="ADT assay doesn't leave any cells"):
        got = tc.sketch_data(mixed, ncells=40, assay="RNA")
    assert got.active_assay == "sketch" and list(got.assays) == ["sketch"]
    assert got.assays["sketch"].features() == whole.assays["RNA"].features()
    assert got.cell_names() == tc.sketch_data(whole, ncells=40).cell_names()
    assert got.misc["sketch"]["source_assay"] == "RNA"


@pytest.mark.parametrize("method", ["cca", "rpca", "harmony"])
def test_a_missing_batch_is_named(whole, method):
    if method == "harmony":
        pytest.importorskip("harmonypy")
    whole.meta_data.loc["a3", "batch"] = None
    with pytest.raises(ValueError, match="'batch' has no value for 1 of the 170 cells"):
        tc.integrate_layers(whole, method=method, group_by="batch")
