"""SCTransform on counts split by sample, and what is read from its models, against
Seurat 6.0.1 (#482, #483, #484, #485).

``tests/data/sct_layers_r_reference.json`` comes from ``make_sct_layers_reference.R``. Both
sides fit their own models from the counts in ``tests/data/transfer``.
"""
from __future__ import annotations

import importlib
import json
import re
import warnings
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.lazy import open_lazy_matrix, write_lazy_matrix
from tests.test_sct_merge_residuals import CELLS, COUNTS, GENES

R = json.loads((Path(__file__).parent / "data" / "sct_layers_r_reference.json").read_text())


def _object(samples, different=False, split=True):
    """The samples in one object. Its counts are split by sample, or joined."""
    parts = []
    for s in samples:
        genes = [g for g in GENES if not (different and g in R["drop"][s])]
        x = COUNTS[[GENES.index(g) for g in genes]][:, [CELLS.index(c) for c in R["cells"][s]]]
        parts.append((s, genes, x.astype(float)))
    union = list(dict.fromkeys(g for _, genes, _ in parts for g in genes))
    cells = [c for s in samples for c in R["cells"][s]]
    whole = sp.vstack([sp.hstack([x[genes.index(g)] if g in genes else sp.csr_matrix((1, x.shape[1]))
                                  for _, genes, x in parts]) for g in union], format="csc")
    o = tc.create_truecell_object(whole, feature_names=union, cell_names=cells)
    o.meta_data["sample"] = [s for s in samples for _ in R["cells"][s]]
    o.meta_data["depth"] = (np.log10(o.meta_data["nCount_RNA"].to_numpy(float))
                            + np.resize([0, 0.1, 0.3], len(cells)))
    if split:
        o.assays["RNA"] = tc.Assay5(
            layers={f"counts.{s}": sp.csc_matrix(x) for s, _, x in parts},
            feature_names=union, cell_names=cells, key="rna_",
            layer_features={f"counts.{s}": genes for s, genes, _ in parts},
            layer_cells={f"counts.{s}": R["cells"][s] for s in samples})
    return o


CASES = {
    "two": (("a", "b"), False, {}), "three": (("a", "b", "c"), False, {}),
    "genes": (("a", "b", "c"), True, {}),
    "regressed": (("a", "b"), False, {"vars_to_regress": "depth"}),
    "v1": (("a", "b"), False, {"vst_flavor": "v1"}),
}


def _fit(o, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)        # zeros filled: tested below
        return tc.sctransform(o, **{"n_features": 20, **kw})


@cache
def _fitted(case):
    samples, different, kw = CASES[case]
    return _fit(_object(samples, different), **kw)


def _fresh(case):
    import copy
    return copy.deepcopy(_fitted(case))


@cache
def _cut(case):
    if case == "cut_one":
        return _fit(_object("a", split=False), n_features=None)
    return _fit(_object("abc", different=True), n_features=None, variance_cutoff=1.1)


def _close(got, want, atol=1e-7):
    want = np.array(want["values"] if isinstance(want, dict) else want, dtype=float)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=atol, equal_nan=True)


# ---------------------------------------------------------------------------
# One model per layer (#482)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES)
def test_split_counts_give_seurats_assay(case):
    want, sct = R[case], _fitted(case).assays["SCT"]
    assert sct.features() == want["genes"]
    assert sct.cells() == want["cells"]
    assert np.array_equal(sct.layer_data("counts").toarray(), np.array(want["counts"]))
    np.testing.assert_allclose(sct.layer_data("data").toarray(), np.log1p(want["counts"]))
    assert sct.features("scale.data") == want["scale.data"]["features"]
    _close(sct.layer_data("scale.data").toarray(), want["scale.data"])
    assert sct.variable_features == want["variable"]


@pytest.mark.parametrize("case", CASES)
def test_every_layer_has_seurats_model(case):
    models = _fitted(case).assays["SCT"].misc["SCTModel.list"]
    assert list(models) == [f"model{i + 1}" for i in range(len(R[case]["models"]))]
    for got, want in zip(models.values(), R[case]["models"]):
        table = got["feature_attributes"]
        assert list(table.index) == want["genes"]
        assert list(got["cell_attributes"].index) == want["cells"]
        np.testing.assert_allclose(table["theta"], [float(t) for t in want["theta"]], rtol=1e-6)
        np.testing.assert_allclose(table["(Intercept)"], want["intercept"], rtol=1e-7)
        for column in ("residual_variance", "residual_mean"):
            np.testing.assert_allclose(table[column], want[column], atol=1e-7, rtol=1e-7)
        assert got["median_umi"] == want["median_umi"]
        np.testing.assert_allclose(got["clip_range"], want["clip"])
        floor = want["min_variance"]
        assert got["min_variance"] == (-np.inf if floor is None else pytest.approx(floor, 1e-7))


def test_the_samples_with_different_genes_cover_the_hard_cases():
    want = R["genes"]
    lists = [set(m["genes"]) for m in want["models"]]
    assert len(set(map(len, lists))) > 1
    assert set.union(*lists) == set(want["genes"]) > set.intersection(*lists)
    assert set(want["variable"]) - set(want["scale.data"]["features"])       # no residuals


@pytest.mark.parametrize("case", ["two", "genes"])
def test_prep_sct_find_markers_after_it(case):
    o = _fresh(case)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        tc.prep_sct_find_markers(o, verbose=False)
    assert np.array_equal(o.assays["SCT"].layer_data("counts").toarray(), np.array(R[case]["prep"]))


def test_cells_of_the_samples_may_alternate():
    """The layers come one after the other, the object's cells do not."""
    plain = _fitted("two").assays["SCT"]
    o = _object("ab")
    cells = o.cell_names()
    mixed = [c for pair in zip(cells[:50], cells[80:]) for c in pair] + cells[50:80]
    joined = _object("ab", split=False)
    x = joined.assays["RNA"].layer_data("counts")
    o = tc.create_truecell_object(x[:, [cells.index(c) for c in mixed]],
                                  feature_names=joined.feature_names(), cell_names=mixed)
    sample = joined.meta_data["sample"].reindex(mixed)
    o.assays["RNA"] = o.assays["RNA"].split_layers(sample.tolist())
    _fit(o)
    sct = o.assays["SCT"]
    assert sct.cells() == mixed == o.cell_names()
    at = [mixed.index(c) for c in cells]
    # The first cell is still one of "a", so the models come in the same order.
    for layer in ("counts", "data", "scale.data"):
        np.testing.assert_allclose(sct.layer_data(layer).toarray()[:, at],
                                   plain.layer_data(layer).toarray(), atol=1e-12)


def test_a_layer_on_disk(tmp_path):
    o = _object("ab")
    for name in ("counts.a", "counts.b"):
        write_lazy_matrix(o.assays["RNA"].layers[name], tmp_path / name)
        o.assays["RNA"].layers[name] = open_lazy_matrix(tmp_path / name)
    _fit(o)
    assert (o.assays["SCT"].layer_data("scale.data") != _fitted("two").assays["SCT"].layer_data(
        "scale.data")).nnz == 0


def test_an_uncentred_split_fit_keeps_each_genes_mean():
    centred = _fitted("two").assays["SCT"].layer_data("scale.data").toarray()
    raw = _fit(_object("ab"), do_center=False).assays["SCT"].layer_data("scale.data").toarray()
    for cells in (slice(0, 80), slice(80, None)):
        part = raw[:, cells]
        assert np.abs(part.mean(axis=1)).max() > 0.01
        np.testing.assert_allclose(part - part.mean(axis=1, keepdims=True), centred[:, cells],
                                   atol=1e-12)


def _shallow(split=True, seed=0):
    """Two samples, the second read ten times less deep in half its cells."""
    rng = np.random.default_rng(seed)
    mean = np.r_[np.full(20, 5.0), rng.gamma(1, 1, 180)][:, None]
    depth = np.r_[np.ones(100), np.tile([0.1, 1.5], 50)][None, :]
    x = rng.poisson(mean * depth).astype(float)
    o = tc.create_truecell_object(sp.csc_matrix(x), feature_names=[f"g{i}" for i in range(200)],
                                  cell_names=[f"c{i}" for i in range(200)])
    if split:
        o.assays["RNA"] = o.assays["RNA"].split_layers(["deep"] * 100 + ["mixed"] * 100)
    return o


def test_the_filled_zeros_are_warned_about_once_with_the_layers_name():
    with pytest.warns(UserWarning, match="no read of the gene") as caught:
        tc.sctransform(_shallow())
    filled = [str(w.message) for w in caught if "no read" in str(w.message)]
    assert len(filled) == 1
    assert "of the 100 cells of 'mixed'" in filled[0] and "'deep'" not in filled[0]


def test_the_filled_zeros_take_another_sample_column():
    o = _shallow()
    o.meta_data["donor"] = ["d1", "d2"] * 100
    with pytest.warns(UserWarning, match="of the 100 cells of 'd1'"):
        tc.sctransform(o, sample_col="donor")            # the shallow cells of both layers
    o.meta_data["donor"] = [None] * 100 + ["d1", "d2"] * 50        # no name in one layer
    with pytest.warns(UserWarning, match="of the 50 cells of 'd1'"):
        tc.sctransform(o, assay="RNA", sample_col="donor")


def test_keep_zeros_in_every_layer():
    o = _shallow()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=".*the model of another sample lacks them")
        tc.sctransform(o, keep_zeros=True)
    raw, sct = o.assays["RNA"].join_layers().layer_data("counts").toarray(), o.assays["SCT"]
    kept = [o.assays["RNA"].features().index(g) for g in sct.features()]
    assert not sct.layer_data("counts").toarray()[raw[kept] == 0].any()
    assert all(m["keep_zeros"] for m in sct.misc["SCTModel.list"].values())


def test_a_covariate_with_one_value_in_a_layer_stops_before_the_fit(monkeypatch):
    """As lm() does there. The sample itself cannot be regressed out within a sample."""
    module = importlib.import_module("truecell.sctransform")
    monkeypatch.setattr(module, "_fit_layer", lambda *a, **k: pytest.fail("fitted first"))
    with pytest.raises(ValueError, match="sample"):
        tc.sctransform(_object("ab"), vars_to_regress="sample")


def test_the_split_assay_can_be_saved_and_read(tmp_path):
    from truecell.compat.anndata import as_anndata, from_anndata
    import anndata

    o = _fresh("genes")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        as_anndata(o, assay="SCT").write_h5ad(tmp_path / "x.h5ad")
        back = from_anndata(anndata.read_h5ad(tmp_path / "x.h5ad"))
    assert (tc.select_sct_integration_features(back, 25)
            == tc.select_sct_integration_features(o, 25))


# ---------------------------------------------------------------------------
# Variable genes by a cutoff (#484)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", ["cut_one", "cut_three"])
def test_a_residual_variance_cutoff_gives_seurats_genes_in_order(case):
    sct = _cut(case).assays["SCT"]
    assert sct.variable_features == R[case]["variable"]
    assert sct.features("scale.data") == R[case]["scale.data"]["features"]
    _close(sct.layer_data("scale.data").toarray(), R[case]["scale.data"])


def test_the_cutoff_counts_a_gene_that_equals_it():
    table = _cut("cut_one").assays["SCT"].meta_data["residual_variance"]
    at = float(np.sort(table)[-5])
    assert len(_fit(_object("a", split=False), n_features=None,
                    variance_cutoff=at).assays["SCT"].variable_features) == 5


def test_a_cutoff_no_gene_reaches_stops_and_the_object_is_as_it_was():
    o = _object("a", split=False)
    with pytest.raises(ValueError, match="residual variance of 1000 or more"):
        _fit(o, n_features=None, variance_cutoff=1000)
    assert "SCT" not in o.assays


def test_the_cutoff_is_not_used_with_a_number_of_genes():
    a, b = (_fit(_object("a", split=False), variance_cutoff=v).assays["SCT"] for v in (1.3, 99))
    assert a.variable_features == b.variable_features and len(a.variable_features) == 20


# ---------------------------------------------------------------------------
# fetch_residuals and get_residual (#483)
# ---------------------------------------------------------------------------

FETCHED = {
    "one": {}, "several": {}, "several_na": {"na_rm": False}, "clip": {"clip_range": (-0.4, 0.9)},
    "replaced": {"clip_range": (-0.4, 0.9), "replace_value": True},
}


def _asked(case):
    one = case in ("one", "reference")
    return (_cut("cut_one") if one else _fresh("genes")), R["one_asked" if one else "asked"]


@pytest.mark.parametrize("raw", ["split", "joined"])
@pytest.mark.parametrize("case", FETCHED)
def test_fetch_residuals_gives_seurats(case, raw):
    o, features = _asked(case)
    if raw == "joined" and case != "one":
        o.assays["RNA"] = o.assays["RNA"].join_layers()     # Seurat stops here
    before = o.assays["SCT"].layer_data("scale.data").copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        got = tc.fetch_residuals(o, features, **FETCHED[case])
    want = R["fetch"][case]
    assert list(got.index) == want["features"]
    assert list(got.columns) == o.cell_names()
    _close(got.to_numpy(), want)
    assert (before != o.assays["SCT"].layer_data("scale.data")).nnz == 0


def test_fetch_residuals_under_a_reference_model():
    o, features = _asked("reference")
    model = _fitted("two").assays["SCT"].misc["SCTModel.list"]["model2"]
    got = tc.fetch_residuals(o, features, reference_model=model)
    assert list(got.index) == R["fetch"]["reference"]["features"]
    _close(got.to_numpy(), R["fetch"]["reference"])


@pytest.mark.parametrize("case", ["one", "several", "several_na", "replaced"])
def test_get_residual_gives_seurats_scale_data(case):
    o, features = _asked(case)
    if case == "one":
        o = _fit(_object("a", split=False), n_features=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        assert tc.get_residual(o, features, **FETCHED[case]) is o
    want, sct = R["added"][case], o.assays["SCT"]
    assert sct.features("scale.data") == want["features"] == sct._scaled_features
    _close(sct.layer_data("scale.data").toarray(), want)


def test_the_genes_that_cannot_be_given_are_named():
    o = _fresh("genes")
    some = R["asked"][-1]
    with pytest.warns(UserWarning, match=r"No model of assay 'SCT' has 1 .*: NOT_A_GENE"):
        got = tc.fetch_residuals(o, ["NOT_A_GENE", R["asked"][0]])
    assert list(got.index) == [R["asked"][0]]
    with pytest.warns(UserWarning, match=f"Left out 1 .*: {some}"):
        tc.fetch_residuals(o, [some, R["asked"][0]])
    with pytest.warns(UserWarning, match=f"Residuals not computed for 1 .*: {some}"):
        tc.get_residual(o, some)
    with pytest.raises(ValueError, match=f"in every cell: {some}"):
        tc.fetch_residuals(o, some)


def test_a_gene_with_missing_residuals_goes_when_na_rm_says_so():
    o, some = _fresh("genes"), R["asked"][-1]
    sct = o.assays["SCT"]
    first = sct.features("scale.data")
    tc.get_residual(o, some, na_rm=False)
    assert o.assays["SCT"].features("scale.data") == [g for g in sct.features() if g in {*first, some}]
    tc.get_residual(o, R["asked"][0])
    assert o.assays["SCT"].features("scale.data") == [g for g in sct.features() if g in {*first, R["asked"][0]}]


def test_stored_genes_need_no_raw_counts_and_others_say_so():
    o = _fresh("two")
    stored = o.assays["SCT"].features("scale.data")[:3]
    other = next(g for g in o.assays["SCT"].features() if g not in R["two"]["scale.data"]["features"])
    del o.assays["RNA"]
    np.testing.assert_array_equal(
        tc.fetch_residuals(o, stored).to_numpy(),
        o.assays["SCT"].layer_data("scale.data", features=stored).toarray())
    with pytest.raises(ValueError, match="raw counts"):
        tc.fetch_residuals(o, [stored[0], other])


def test_another_assay_may_hold_the_raw_counts():
    o, features = _asked("several")
    o.assays["Copy"] = o.assays.pop("RNA")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        got = tc.fetch_residuals(o, features, umi_assay="Copy")
    _close(got.to_numpy(), R["fetch"]["several"])


@pytest.mark.parametrize("call", [
    lambda o: tc.fetch_residuals(o, ["G001"], assay="RNA"),
    lambda o: tc.get_residual(o, ["G001"], assay="RNA"),
    lambda o: tc.select_sct_integration_features(o, assay="RNA"),
])
def test_an_assay_without_models_is_refused(call):
    with pytest.raises(ValueError, match=r"not made by sctransform\(\)"):
        call(_fitted("two"))


# ---------------------------------------------------------------------------
# select_sct_integration_features (#485)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key", [k for k in R["shared"] if k != "merged_12"])
def test_shared_variable_genes_are_seurats(key):
    case, n = key.rsplit("_", 1)
    assert tc.select_sct_integration_features(_fitted(case), int(n)) == R["shared"][key]


@cache
def _merged():
    parts = []
    for s in "abc":
        o = _object(s, different=True, split=False)
        parts.append(_fit(o))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return parts[0].merge(parts[1:])


def test_shared_variable_genes_after_a_merge_and_the_pca():
    merged = _merged()
    with pytest.raises(ValueError, match=re.escape("select_sct_integration_features()")):
        tc.run_pca(merged, n_pcs=5)
    genes = tc.select_sct_integration_features(merged, 12)
    assert genes == R["shared"]["merged_12"]
    merged.assays["SCT"].variable_features = genes
    tc.run_pca(merged, n_pcs=5)
    assert merged.reductions["pca"].cell_embeddings.shape == (len(merged.cell_names()), 5)


def test_a_merge_of_models_without_the_residual_variance_says_what_to_do():
    import copy
    old = copy.deepcopy(_merged())
    for model in old.assays["SCT"].misc["SCTModel.list"].values():
        model["feature_attributes"] = model["feature_attributes"].drop(columns="residual_variance")
    with pytest.raises(ValueError, match=r"Run sctransform\(\) again"):
        tc.select_sct_integration_features(old)


@pytest.mark.parametrize("n", [0, 2.5, True])
def test_the_number_of_shared_genes_is_checked(n):
    with pytest.raises(ValueError, match="nfeatures"):
        tc.select_sct_integration_features(_fitted("two"), n)


def test_the_result_is_a_table():
    assert isinstance(tc.fetch_residuals(_fitted("two"), "G001"), pd.DataFrame)
