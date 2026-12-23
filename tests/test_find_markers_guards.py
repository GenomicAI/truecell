"""find_markers stops where Seurat 6.0.1 does: no data layer, unprepared SCT (#181).

Checked in R 4.6.1 with Seurat 6.0.1 on synthetic counts. On a v5 assay never
normalised every test.use fails after the warning "Layer 'data' is empty", and so
does slot = "counts" unless fc.slot = "counts"; a v3 assay runs, because
CreateAssayObject copies counts to data. Split layers give "data layers are not
joined. Please run JoinLayers". A merge of two SCTransformed objects (medians 385.5
and 1542) stops with "Object contains multiple models with unequal library sizes. Run
`PrepSCTFindMarkers()` before running `FindMarkers()`." whichever slot or test is
asked, and runs after PrepSCTFindMarkers or with recorrect_umi = FALSE. A subset of the
prepared object stops again; a subset with one model, and a merge of equal depths, do
not. FindAllMarkers returns 0 rows with the reason per cluster; FindConservedMarkers
stops.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc

UNEQUAL = "Object contains multiple models with unequal library sizes. Run `prep_sct_find_markers"


def _toy(n=200, prefix="c", seed=0, depth=1):
    rng = np.random.default_rng(seed)
    kind = np.arange(n) % 3
    mean = np.random.default_rng(1).gamma(0.6, 1.2, 200) + 0.05
    mean = mean[:, None] * np.where(np.arange(200)[:, None] // 20 == kind, 4.0, 1.0)
    counts = sp.csc_matrix(rng.poisson(mean).astype(float) * depth)
    genes, cells = [f"g{i}" for i in range(200)], [f"{prefix}{i}" for i in range(n)]
    obj = tc.create_truecell_object(counts, feature_names=genes, cell_names=cells)
    obj.idents = pd.Categorical(np.array(["A", "B", "C"])[kind])
    return obj


@pytest.fixture(scope="module")
def merged():
    """Two objects SCTransformed on their own, the second four times as deep."""
    parts = [_toy(prefix="a", seed=1), _toy(prefix="b", seed=2, depth=4)]
    for part in parts:
        tc.sctransform(part)
    out = parts[0].merge(parts[1])
    out.idents = pd.Categorical([str(i) for p in parts for i in p.idents])
    out.meta_data["batch"] = [c[0] for c in out.cell_names()]
    assert out.active_assay == "SCT"
    return out


@pytest.fixture(scope="module")
def prepared(merged):
    return tc.prep_sct_find_markers(merged.subset(cells=merged.cell_names()), verbose=False)


# ---------------------------------------------------------------------------
# A missing layer
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("test_use", ["wilcox", "t", "roc", "LR", "negbinom", "deseq2"])
def test_an_object_never_normalised_stops(test_use):
    with pytest.raises(ValueError, match=r"Layer 'data' is empty in assay 'RNA'\. Run normalize"):
        tc.find_markers(_toy(), "A", "B", test_use=test_use)


def test_testing_counts_still_needs_data_for_the_fold_change():
    obj = _toy()
    with pytest.raises(ValueError, match="Layer 'data' is empty"):
        tc.find_markers(obj, "A", "B", layer="counts")
    assert len(tc.find_markers(obj, "A", "B", layer="counts", fc_layer="counts"))
    assert len(tc.find_markers(obj, "A", "B", test_use="negbinom", fc_layer="counts"))


@pytest.mark.parametrize("layer", ["scale.data", "scale_data"])
def test_a_missing_scale_data_is_not_replaced_by_data(layer):
    obj = _toy()
    tc.normalize_data(obj)
    with pytest.raises(ValueError, match=r"Layer 'scale\.data' is empty.* Run scale_data"):
        tc.find_markers(obj, "A", "B", layer=layer)
    tc.scale_data(obj)
    assert len(tc.find_markers(obj, "A", "B", layer=layer))


def test_a_name_that_is_no_layer_stops():
    obj = _toy()
    tc.normalize_data(obj)
    with pytest.raises(ValueError, match="Layer 'nope' is empty"):
        tc.find_markers(obj, "A", "B", layer="nope")


def test_split_layers_must_be_joined():
    obj = _toy()
    tc.normalize_data(obj)
    whole = tc.find_markers(obj, "A", "B")
    obj.assays["RNA"] = obj.assays["RNA"].split_layers(["x", "y"] * 100, layer="data")
    with pytest.raises(ValueError, match="data layers are not joined. Join them first"):
        tc.find_markers(obj, "A", "B")
    obj.assays["RNA"] = obj.assays["RNA"].join_layers()
    pd.testing.assert_frame_equal(tc.find_markers(obj, "A", "B"), whole)


def test_a_v3_assay_made_from_counts_runs_as_in_seurat():
    """CreateAssayObject(counts) copies counts to data, so Seurat tests them."""
    obj = _toy()
    counts = obj.assays["RNA"].layer_data("counts")
    obj.assays["RNA"] = tc.create_assay_object(
        counts, feature_names=obj.assays["RNA"].features(), cell_names=obj.cell_names())
    assert len(tc.find_markers(obj, "A", "B"))


def test_log_values_read_into_counts_run_once_stored_as_data():
    """from_anndata puts X in counts, whatever it holds; docs/interop.md's remedy."""
    anndata = pytest.importorskip("anndata")
    from truecell.compat.anndata import from_anndata

    obj = _toy()
    tc.normalize_data(obj)
    logged = obj.assays["RNA"].layer_data("data")
    adata = anndata.AnnData(X=logged.T.tocsr(), obs=pd.DataFrame(index=obj.cell_names()),
                            var=pd.DataFrame(index=obj.assays["RNA"].features()))
    read = from_anndata(adata)
    read.idents = obj.idents
    with pytest.raises(ValueError, match=r"already holds log-normalised values.*set_layer_data"):
        tc.find_markers(read, "A", "B")
    rna = read.assays["RNA"]
    rna.set_layer_data("data", rna.layers["counts"])
    pd.testing.assert_frame_equal(tc.find_markers(read, "A", "B"), tc.find_markers(obj, "A", "B"))


def test_find_all_markers_is_empty_and_says_why():
    with pytest.warns(RuntimeWarning) as caught:
        out = tc.find_all_markers(_toy())
    said = [str(w.message) for w in caught]
    assert out.empty and said[0] == "No DE genes identified"
    assert len(said) == 4 and all("Layer 'data' is empty" in s for s in said[1:])


def test_find_conserved_markers_stops_on_a_missing_layer():
    obj = _toy()
    obj.meta_data["batch"] = ["x", "y"] * 100
    with pytest.raises(ValueError, match="Layer 'data' is empty"):
        tc.find_conserved_markers(obj, "A", grouping_var="batch")


# ---------------------------------------------------------------------------
# Several SCT models
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [{}, {"test_use": "negbinom"}, {"layer": "counts"}])
def test_a_merge_not_prepared_stops(merged, kwargs):
    with pytest.raises(ValueError, match=UNEQUAL):
        tc.find_markers(merged, "A", "B", **kwargs)


def test_recorrect_umi_false_skips_the_check(merged):
    assert len(tc.find_markers(merged, "A", "B", recorrect_umi=False))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(tc.find_all_markers(merged, recorrect_umi=False))
    assert len(tc.find_conserved_markers(merged, "A", grouping_var="batch", recorrect_umi=False))


def test_find_all_markers_on_a_merge_not_prepared_is_empty_and_says_why(merged):
    with pytest.warns(RuntimeWarning) as caught:
        out = tc.find_all_markers(merged)
    assert out.empty
    assert [UNEQUAL in str(w.message) for w in caught] == [False, True, True, True]


def test_find_conserved_markers_checks_the_whole_assay(merged, prepared):
    """Each batch holds one model, so a check level by level would see nothing."""
    with pytest.raises(ValueError, match=UNEQUAL):
        tc.find_conserved_markers(merged, "A", grouping_var="batch")
    assert len(tc.find_conserved_markers(prepared, "A", grouping_var="batch"))


def test_a_prepared_merge_runs_and_levels_across_its_models_do_too(prepared):
    """A level that takes cells of both models has medians of its own; Seurat checks
    the whole assay, which is prepared, so it must not be skipped."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(tc.find_markers(prepared, "A", "B"))
        assert len(tc.find_all_markers(prepared))
        half = prepared.subset(cells=prepared.cell_names())
        half.meta_data["half"] = ["x", "y"] * 200
        out = tc.find_conserved_markers(half, "A", grouping_var="half")
    assert {"x_p_val", "y_p_val"} <= set(out.columns)


def test_a_subset_of_a_prepared_merge_stops_unless_told(prepared):
    models = prepared.assays["SCT"].misc["SCTModel.list"]
    table = next(iter(models.values()))["cell_attributes"]
    shallow = set(table["umi"].sort_values().index[:20])
    sub = prepared.subset(cells=[c for c in prepared.cell_names() if c not in shallow])
    with pytest.raises(ValueError, match=UNEQUAL):
        tc.find_markers(sub, "A", "B")
    assert len(tc.find_markers(sub, "A", "B", recorrect_umi=False))


def test_one_model_or_equal_depths_need_nothing(merged):
    alone = merged.subset(cells=[c for c in merged.cell_names() if c.startswith("a")])
    assert len(tc.find_markers(alone, "A", "B"))
    parts = [_toy(prefix="a", seed=1), _toy(prefix="d", seed=1)]
    for part in parts:
        tc.sctransform(part)
    equal = parts[0].merge(parts[1])
    equal.idents = pd.Categorical([str(i) for p in parts for i in p.idents])
    assert len(tc.find_markers(equal, "A", "B"))


def test_the_other_assays_of_a_merge_not_prepared_run(merged):
    obj = merged.subset(cells=merged.cell_names())
    tc.normalize_data(obj, assay="RNA")
    assert len(tc.find_markers(obj, "A", "B", assay="RNA"))


# ---------------------------------------------------------------------------
# The two groups, the genes and the test asked for
# ---------------------------------------------------------------------------

@pytest.fixture
def toy():
    obj = _toy()
    tc.normalize_data(obj)
    obj.meta_data["half"] = ["x", "y"] * 100
    return obj


@pytest.mark.parametrize("ident_2", ["A", ["A", "B"], ["B", "A"]])
def test_an_identity_in_both_groups_is_an_error(toy, ident_2):
    """Seurat 6.0.1 stops with "duplicate 'row.names' are not allowed". Group 1's cells were
    also in group 2 here, which weakened every p-value."""
    with pytest.raises(ValueError, match="ident_1 and ident_2 both hold 'A'"):
        tc.find_markers(toy, "A", ident_2)
    with pytest.raises(ValueError, match="ident_1 and ident_2 both hold 'A'"):
        tc.find_conserved_markers(toy, "A", "half", ident_2=ident_2)


def test_one_gene_may_be_given_as_a_string(toy):
    """It was read letter by letter: no gene is called "g", "4" or "1"."""
    for extra in ({}, {"test_use": "roc"}):
        pd.testing.assert_frame_equal(
            tc.find_markers(toy, "A", features="g41", min_pct=0, logfc_threshold=0, **extra),
            tc.find_markers(toy, "A", features=["g41"], min_pct=0, logfc_threshold=0, **extra))
    one = tc.find_conserved_markers(toy, "A", "half", features="g41", min_pct=0,
                                    logfc_threshold=0)
    assert list(one.index) == ["g41"]


def test_t_on_a_gene_with_one_value_per_group():
    """Seurat stops with "data are essentially constant". The gene got p = 1."""
    counts = np.random.default_rng(0).poisson(3.0, (4, 20)).astype(float)
    counts[0] = np.repeat([2, 1], 10)           # a value for each group
    counts[1] = 5                               # one for both
    obj = tc.create_truecell_object(sp.csc_matrix(counts), feature_names=list("abcd"),
                                    cell_names=[f"c{i}" for i in range(20)])
    obj.idents = ["A"] * 10 + ["B"] * 10
    ask = {"layer": "counts", "fc_layer": "counts", "test_use": "t", "min_pct": 0,
           "logfc_threshold": 0}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        p = tc.find_markers(obj, "A", "B", **ask)["p_val"]
        tc.find_markers(obj, "A", "B", features=["b", "c", "d"], **ask)
    assert len(caught) == 1                     # none for b, c and d, and none from scipy
    assert "gives p = 0 to 1 of the 4 genes tested (a)" in str(caught[0].message)
    assert p["a"] == 0 and p["b"] == 1 and 0 < p["c"] < 1


def test_mast_on_scaled_data_warns(toy):
    tc.scale_data(toy, features=toy.feature_names())
    with pytest.warns(UserWarning, match="'mast' models .* Use layer='data'"):
        tc.find_markers(toy, "A", "B", test_use="mast", layer="scale.data")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tc.find_markers(toy, "A", "B", test_use="mast")


def test_sums_over_a_single_precision_layer_are_in_double():
    """In float32 a gene's sum loses whole counts from 2^24 on, and with it the fold change."""
    counts = np.full((2, 60), 1_000_001.0)
    counts[1, :30] += 2
    tables = []
    for dtype in (np.float32, np.float64):
        obj = tc.create_truecell_object(sp.csc_matrix(counts.astype(dtype)),
                                        feature_names=["a", "b"],
                                        cell_names=[f"c{i}" for i in range(60)])
        obj.idents = ["A"] * 20 + ["B"] * 40
        assert obj.assays["RNA"].layer_data("counts").dtype == dtype
        tables.append(tc.find_markers(obj, "A", "B", layer="counts", fc_layer="counts",
                                      logfc_threshold=0))
    assert len(tables[0]) == 2
    pd.testing.assert_frame_equal(*tables, check_exact=True)
