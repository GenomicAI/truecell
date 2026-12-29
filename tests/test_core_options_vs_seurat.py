"""Options of the marker functions, ``scale_data`` and four smaller functions, against
Seurat 6.0.1 (#499, #500, #501, #502).

The object is the awkward one of ``tests/test_core_calls_vs_seurat.py``: an empty cell, a gene
no cell has, a type of 3 cells, unequal groups mixed in the cells' order. Each option is taken
at a value that changes the result, alone and together with others. The numbers are in
``tests/data/core_options_r_reference.json``.

Regenerate with:

    Rscript tests/data/make_core_options_r_reference.R
"""
import json
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from _core_calls import DATA, awkward, same_markers, table

import truecell as tc

REF = json.loads((DATA / "core_options_r_reference.json").read_text())
GENES = [f"G{i:03d}" for i in range(1, 91)]
BATCHES = {"ident_1": "b2", "ident_2": "b1", "group_by": "batch"}
PAIR = {"ident_1": "Mono", "ident_2": "Tc"}
COUNT_TESTS = ("negbinom", "poisson")
#: How far apart log10 p-values may be. With covariates glm.nb can stop a round sooner or later.
LOG10_P = {"negbinom": 1e-6, "poisson": 1e-8}


def _object():
    obj = awkward()
    n = np.arange(1, len(obj) + 1)
    meta = obj.meta_data
    meta["some"] = meta["batch"].astype(object).where(n > 20, np.nan)
    meta["third"] = n % 3
    meta["solo"] = np.where(n == 7, "one", "rest")
    meta["depth"] = np.log1p(meta["nCount_RNA"])
    return obj


@pytest.fixture(scope="module")
def obj():
    """For functions that only read it, or whose result is taken from a copy."""
    return _object()


def _copy(obj):
    return obj.subset(cells=obj.cell_names())


def _dense(x):
    return np.asarray(x.todense()) if hasattr(x, "todense") else np.asarray(x)


def test_the_reference_was_recorded_on_seurat_6_0_1():
    assert REF["versions"]["Seurat"] == "6.0.1"


# ---------------------------------------------------------------- find_markers


def _same_genes_tested(found, stored, test_use):
    """The table less the genes Seurat's count tests leave out, which truecell gives p = 1."""
    extra = found.index.difference(table(stored).index)
    if test_use in COUNT_TESTS:
        assert (found.loc[extra, "p_val"] == 1).all()
    else:
        assert not len(extra)
    return found.drop(extra)


@pytest.mark.parametrize("name,options", [
    ("group_by", BATCHES),
    ("group_by_missing", {"ident_1": "b2", "group_by": "some", "logfc_threshold": 0}),
    ("group_by_numbers", {"ident_1": 1, "group_by": "third"}),
    ("subset_ident", {**BATCHES, "subset_ident": "Mono"}),
    ("subset_two_idents", {"ident_1": "b2", "group_by": "batch", "subset_ident": ["Mono", "Tc"],
                           "test_use": "t"}),
    ("subset_latent", {**BATCHES, "subset_ident": "Tc", "test_use": "negbinom", "latent_vars": "depth"}),
    ("min_diff_pct", {**PAIR, "min_diff_pct": 0.2}),
    ("min_diff_pct_rare", {"ident_1": "rare", "min_diff_pct": 0.5, "test_use": "t"}),
    ("min_cells_feature", {**BATCHES, "subset_ident": "Mono", "test_use": "poisson",
                           "min_cells_feature": 25, "logfc_threshold": 0}),
    ("min_cells_feature_default", {"ident_1": "rare", "test_use": "negbinom", "logfc_threshold": 0}),
    ("all_together", {**BATCHES, "subset_ident": ["Mono", "Bc"], "min_diff_pct": 0.05, "test_use": "poisson",
                      "min_cells_feature": 25, "latent_vars": "depth", "logfc_threshold": 0}),
])
def test_find_markers(obj, name, options):
    before = pd.Series(obj.idents).copy()
    found = tc.find_markers(obj, **options)
    pd.testing.assert_series_equal(pd.Series(obj.idents), before)
    want = REF["markers"][name]
    same_markers(_same_genes_tested(found, want, options.get("test_use")), want,
                 gap=LOG10_P.get(options.get("test_use"), 1e-9))


def test_find_markers_min_diff_pct_with_roc(obj):
    found = tc.find_markers(obj, **PAIR, min_diff_pct=0.1, test_use="roc")
    assert set(found.index) == set(REF["markers"]["min_diff_pct_roc"]["rows"])


def test_group_by_is_the_same_as_changing_the_identities(obj):
    changed = _copy(obj)
    changed.idents = changed.meta_data["batch"]
    pd.testing.assert_frame_equal(tc.find_markers(obj, **BATCHES), tc.find_markers(changed, "b2", "b1"))
    pd.testing.assert_frame_equal(tc.find_markers(obj, "Mono", group_by="ident"), tc.find_markers(obj, "Mono"))


def test_what_is_not_in_the_object_stops_with_its_name(obj):
    with pytest.raises(KeyError, match="group_by 'stim' not found"):
        tc.find_markers(obj, "b2", group_by="stim")
    with pytest.raises(KeyError, match="group_by 'stim' not found"):
        tc.find_all_markers(obj, group_by="stim")
    with pytest.raises((KeyError, ValueError), match="NK"):
        tc.find_markers(obj, **BATCHES, subset_ident="NK")
    with pytest.raises(ValueError, match="b3"):
        tc.find_markers(obj, "b3", group_by="batch")
    # Seurat ignores subset.ident here and compares every cell.
    with pytest.raises(ValueError, match="only used together with group_by"):
        tc.find_markers(obj, **PAIR, subset_ident="Mono")


@pytest.mark.parametrize("function,options", [
    (tc.find_markers, PAIR), (tc.find_all_markers, {}),
    (tc.find_conserved_markers, {**PAIR, "grouping_var": "batch"}),
])
def test_an_option_the_test_does_not_use_is_named_once(obj, function, options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = function(obj, **options, min_cells_feature=50, latent_vars="depth")
    said = [str(w.message) for w in caught]
    assert sum("min_cells_feature is only used" in m for m in said) == 1
    assert sum("latent_vars is only used" in m for m in said) == 1
    pd.testing.assert_frame_equal(found, function(obj, **options))


# ------------------------------------------------------------ find_all_markers


@pytest.mark.parametrize("name,options", [
    ("group_by", {"group_by": "batch", "return_thresh": 0.5}),
    ("features", {"features": GENES[4:30]}),
    ("features_reversed", {"features": GENES[4:30][::-1], "test_use": "t"}),
    ("latent_vars", {"test_use": "negbinom", "latent_vars": "depth"}),
    ("latent_vars_batch", {"test_use": "poisson", "latent_vars": "batch", "group_by": "third",
                           "return_thresh": 0.5}),
    ("min_diff_pct", {"min_diff_pct": 0.3}),
    ("min_cells_feature", {"test_use": "poisson", "min_cells_feature": 60, "return_thresh": 1.1,
                           "logfc_threshold": 0}),
])
def test_find_all_markers(obj, name, options):
    before = pd.Series(obj.idents).copy()
    found = tc.find_all_markers(obj, **options)
    pd.testing.assert_series_equal(pd.Series(obj.idents), before)
    want = REF["all"][name]
    found.index = pd.Index(found["cluster"].astype(str) + " " + found["gene"])
    found = _same_genes_tested(found[want["columns"]], want, options.get("test_use"))
    # The clusters' own order differs for text identities, not the genes' within one.
    clusters = {row.split()[0] for row in want["rows"]}
    for cluster in clusters:
        ours, theirs = ([r for r in rows if r.startswith(cluster + " ")] for rows in (found.index, want["rows"]))
        assert ours == theirs
    same_markers(found, want, gap=LOG10_P.get(options.get("test_use"), 1e-9), order=False)


def test_a_cluster_the_covariate_picks_out_is_named_and_left_out(obj):
    own = _copy(obj)
    own.meta_data["lane"] = np.where(own.meta_data["type"] == "Mono", "x", "y")
    with pytest.warns(RuntimeWarning, match="not performed when testing Mono .*tells the two groups apart"):
        found = tc.find_all_markers(own, test_use="LR", latent_vars="lane")
    assert set(found["cluster"]) == {"Bc", "Tc", "rare"}


def test_features_the_object_lacks_are_left_out_and_none_at_all_is_an_empty_table(obj):
    known = tc.find_all_markers(obj, features=GENES[:5])
    pd.testing.assert_frame_equal(tc.find_all_markers(obj, features=[*GENES[:5], "not_a_gene"]), known)
    with pytest.warns(RuntimeWarning, match="No DE genes identified"):
        assert tc.find_all_markers(obj, features="not_a_gene").empty


def test_features_on_scale_data_that_holds_some_genes(obj):
    own = _copy(obj)
    tc.scale_data(own, features=GENES[:20])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = tc.find_all_markers(own, layer="scale.data", features=GENES[10:30], return_thresh=None)
    assert [str(w.message)[:56] for w in caught if "left out" in str(w.message)] == [
        "10 of the 20 features are not in the 'scale.data' layer "]
    assert set(found["gene"]) == set(GENES[10:20])


# ------------------------------------------------------ find_conserved_markers


@pytest.mark.parametrize("name,options", [
    ("latent_vars", {"test_use": "negbinom", "latent_vars": "depth"}),
    ("max_cells", {"max_cells_per_ident": 25, "random_seed": 7}),
    ("min_diff_pct", {"min_diff_pct": 0.1}),
    ("min_cells_feature", {"test_use": "poisson", "min_cells_feature": 30, "logfc_threshold": 0}),
])
def test_find_conserved_markers(obj, name, options):
    found = tc.find_conserved_markers(obj, "Mono", "batch", "Tc", **options)
    want = REF["conserved"][name]
    extra = found.index.difference(table(want).index)
    if options.get("test_use") in COUNT_TESTS:
        assert (found.loc[extra, "max_pval"] == 1).all()        # left out of one level's table there
    else:
        assert not len(extra)
    same_markers(found.drop(extra)[want["columns"]], want, gap=LOG10_P.get(options.get("test_use"), 1e-9))


# ------------------------------------------------------------------ scale_data


def _scaled(obj, **options):
    own = _copy(obj)
    tc.scale_data(own, features=GENES, **options)
    assay = own.assays["RNA"]
    return pd.DataFrame(_dense(assay.layer_data("scale.data")), index=assay.features("scale.data"),
                        columns=assay.cells())


@pytest.mark.parametrize("name,options", [
    ("split", {"split_by": "type"}),
    ("split_numbers", {"split_by": "third", "do_scale": False}),
    ("split_solo", {"split_by": "solo"}),
    ("split_solo_no_scale", {"split_by": "solo", "do_scale": False, "do_center": False}),
    ("split_no_centre", {"split_by": "batch", "do_center": False}),
    ("split_regress", {"split_by": "type", "vars_to_regress": "depth"}),
])
def test_scale_data_split_by(obj, name, options):
    want = table(REF["scale"][name])
    pd.testing.assert_frame_equal(_scaled(obj, **options).loc[want.index, want.columns], want,
                                  rtol=1e-9, atol=1e-9)


def test_scale_data_gives_zero_to_a_cell_in_no_group(obj):
    with pytest.warns(UserWarning, match="20 of the 510 cells have no 'some'"):
        ours = _scaled(obj, split_by="some")
    want = table(REF["scale"]["split_missing"])
    pd.testing.assert_frame_equal(ours.loc[want.index, want.columns], want, rtol=1e-9, atol=1e-9)
    assert (ours.iloc[:, :20] == 0).all(axis=None) and (ours.iloc[:, 20:] != 0).any(axis=None)
    # Seurat stops when it is asked to regress as well.
    with pytest.warns(UserWarning, match="20 of the 510 cells"):
        both = _scaled(obj, split_by="some", vars_to_regress="depth")
    assert (both.iloc[:, :20] == 0).all(axis=None)


@pytest.mark.parametrize("name,options", [
    ("poisson", {"model_use": "poisson", "vars_to_regress": "depth"}),
    ("negbinom", {"model_use": "negbinom", "vars_to_regress": ["depth", "batch"]}),
    ("poisson_split", {"model_use": "poisson", "vars_to_regress": "depth", "split_by": "batch"}),
])
def test_scale_data_model_use(obj, name, options):
    ours, want = _scaled(obj, **options), table(REF["scale"][name])
    # Seurat scales up the rounding errors in the fit of the gene no cell has.
    absent = ours.index[(_dense(obj.assays["RNA"].layer_data("counts")) == 0).all(axis=1)]
    assert list(absent) == ["G007"] and (ours.loc[absent] == 0).all(axis=None)
    rows = want.index.difference(absent)
    pd.testing.assert_frame_equal(ours.loc[rows, want.columns], want.loc[rows], rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("model", ["negbinom", "poisson"])
def test_scale_data_model_use_on_genes_glm_nb_cannot_fit(model):
    """R's glm.nb stops on a gene with one value and on one with a single extreme cell; Seurat
    then takes the z-scores of log(counts + 1)."""
    small = REF["scale"]["unfitted"]
    counts, want = table(small["counts"]), table(small[model])
    obj = tc.create_truecell_object(sp.csc_matrix(counts.to_numpy()), feature_names=list(counts.index),
                                    cell_names=list(counts.columns))
    obj.meta_data["depth"] = small["depth"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        tc.scale_data(obj, features=list(counts.index), vars_to_regress="depth", model_use=model)
    ours = pd.DataFrame(_dense(obj.assays["RNA"].layer_data("scale.data")), want.index, want.columns)
    assert (ours.loc["constant"] == 0).all()
    if model == "poisson":                      # its rounding errors, scaled up
        assert want.loc["constant"].abs().max() > 1
        ours, want = ours.drop("constant"), want.drop("constant")
    pd.testing.assert_frame_equal(ours, want, rtol=1e-6, atol=1e-6)


def test_scale_data_model_use_without_variables_scales_the_counts(obj):
    want = table(REF["scale"]["poisson_no_variables"])
    with pytest.warns(UserWarning, match="fits nothing, but scales the raw counts"):
        ours = _scaled(obj, model_use="poisson")
    pd.testing.assert_frame_equal(ours.loc[want.index, want.columns], want, rtol=1e-9, atol=1e-9)


def test_scale_data_says_what_it_cannot_do(obj):
    with pytest.raises(KeyError, match="split_by 'lane' not found"):
        _scaled(obj, split_by="lane")
    with pytest.raises(ValueError, match="'quasi' is not a model"):
        _scaled(obj, model_use="quasi")
    with pytest.raises(ValueError, match="batch 'b1': .*one value"):
        _scaled(obj, split_by="batch", vars_to_regress="batch")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ours = _scaled(obj, split_by="type", vars_to_regress=["depth", "not_there"])
    assert sum("not_there" in str(w.message) for w in caught) == 1
    pd.testing.assert_frame_equal(ours, _scaled(obj, split_by="type", vars_to_regress="depth"))


# ---------------------------------------------------------- the smaller options


def test_percentage_of_a_list_of_genes(obj):
    own, want = _copy(obj), table(REF["small"]["percentage"])
    with pytest.warns(UserWarning, match="1 of the 5 features .* left out: not_a_gene"):
        tc.percentage_feature_set(own, features=[*GENES[:4], "not_a_gene"])
    np.testing.assert_allclose(own.meta_data.loc[want.index, "percent_feature"], want["percent_feature"],
                               rtol=1e-12)
    assert want["percent_feature"].isna().sum() == 1            # the empty cell
    with pytest.warns(UserWarning, match="pattern is ignored"):
        tc.percentage_feature_set(own, "^MT-", features=GENES[:4], col_name="again")
    pd.testing.assert_series_equal(own.meta_data["again"], own.meta_data["percent_feature"], check_names=False)
    with pytest.raises(ValueError, match="needs a pattern or a list"):
        tc.percentage_feature_set(own)


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("name,options", [
    ("loess_span", {"loess_span": 0.6}), ("clip_max", {"clip_max": 2}),
    ("both", {"loess_span": 0.8, "clip_max": 3}),
])
def test_variable_features_of_vst(obj, name, options, dense):
    """Seurat's numbers are those of a v3 assay: on a v5 one it ignores both options."""
    own, want = _copy(obj), REF["small"][name]
    assay = own.assays["RNA"]
    if dense:
        assay.set_layer_data("counts", _dense(assay.layer_data("counts")))
    tc.find_variable_features(own, nfeatures=30, **options)
    assert list(assay.variable_features) == want["chosen"]
    stats = table(want["statistics"])
    ours = assay.meta_data.loc[stats.index, [c.removeprefix("vst.") for c in stats.columns]]
    np.testing.assert_allclose(ours, stats, rtol=1e-8)


def test_run_pca_without_the_variance_as_weight(obj):
    own, want = _copy(obj), REF["small"]["pca"]
    tc.find_variable_features(own, nfeatures=60)
    tc.scale_data(own)
    tc.run_pca(own, n_pcs=12, weight_by_var=False)
    pca, cells = own.reductions["pca"], table(want["embeddings"])
    ours = pca.cell_embeddings[pd.Index(pca.cells()).get_indexer(cells.index)]
    ours = ours * np.sign((ours * cells.to_numpy()).sum(axis=0))
    np.testing.assert_allclose(ours, cells, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose((pca.cell_embeddings ** 2).sum(axis=0), 1)
    np.testing.assert_allclose(pca.stdev, want["stdev"], rtol=1e-9)


def test_find_neighbors_on_embeddings_of_length_one(obj):
    own, want = _copy(obj), REF["small"]["l2_norm"]
    tc.find_variable_features(own, nfeatures=60)
    tc.scale_data(own)
    tc.run_pca(own, n_pcs=12)
    before = own.reductions["pca"].cell_embeddings.copy()
    tc.find_neighbors(own, dims=range(6), k_param=15, l2_norm=True)
    np.testing.assert_array_equal(own.reductions["pca"].cell_embeddings, before)
    matrix = sp.csr_matrix(_dense(own.graphs["RNA_snn"]).astype(float))
    assert matrix.nnz == want["edges"] and matrix.sum() == pytest.approx(want["sum"], rel=1e-9)
    part = table(want["part"])
    at = pd.Index(own.cell_names()).get_indexer(part.index)
    np.testing.assert_allclose(matrix[at][:, at].toarray(), part, atol=1e-12)
