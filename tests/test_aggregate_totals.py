"""``aggregate_expression(features=, return_object=True)``: whose total a sum is divided by (#473).

Seurat divides by the total of the features asked for, so a gene's value depends on the list
it is asked for in. That stays the default, with a warning. ``totals_from_all_features=True``
divides by the total of every feature.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc

GENES = [f"g{i}" for i in range(500)]


@pytest.fixture
def obj():
    """The issue's data, with a small second assay."""
    rng = np.random.default_rng(1)
    x = rng.poisson(2, (500, 60)).astype(float)
    x[0] = rng.poisson(5, 60)
    o = tc.create_truecell_object(sp.csc_matrix(x), feature_names=GENES,
                                  cell_names=[f"c{i}" for i in range(60)])
    o.assays["ADT"] = tc.create_assay5_object(sp.csc_matrix(rng.poisson(9, (4, 60)) * 1.0),
                                              feature_names=["g0", "p1", "p2", "p3"],
                                              cell_names=o.cell_names())
    o.meta_data["donor"] = ["a"] * 30 + ["b"] * 30
    return o


def _data(obj, assay="RNA", layer="data"):
    a = obj.assays[assay]
    values = sp.csc_matrix(a.layer_data(layer)).toarray()
    return pd.DataFrame(values, index=a.features(layer), columns=a.cells(layer))


def _quiet(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="The 'data' layer of")
        return tc.aggregate_expression(*args, return_object=True, **kwargs)


LISTS = pytest.mark.parametrize("features", [GENES[:50], ["g0", "g1"], ["g7", "g0"], "g0"],
                                ids=["50", "2", "another order", "one name"])


@LISTS
@pytest.mark.parametrize("method", ["LogNormalize", "RC"])
def test_with_all_totals_a_gene_has_one_value_whatever_the_list(obj, features, method):
    every = _quiet(obj, group_by="donor", assays="RNA", normalization_method=method)
    some = _quiet(obj, group_by="donor", assays="RNA", features=features,
                  normalization_method=method, totals_from_all_features=True)
    pd.testing.assert_frame_equal(_data(some), _data(every).loc[some.feature_names()],
                                  check_exact=True)
    # The sums and the object's totals are those of the features asked for, as without it.
    np.testing.assert_array_equal(_data(some, layer="counts"),
                                  _data(every, layer="counts").loc[some.feature_names()])
    np.testing.assert_array_equal(some.meta_data["nCount_RNA"],
                                  _data(some, layer="counts").sum())


@LISTS
def test_by_default_the_total_is_the_lists_as_before_with_a_warning(obj, features):
    with pytest.warns(UserWarning, match="The 'data' layer of RNA is normalized.*"
                                         f"\\({1 if features == 'g0' else len(features)} of 500\\)"
                                         ".*totals_from_all_features=True") as caught:
        some = tc.aggregate_expression(obj, group_by="donor", assays="RNA", features=features,
                                       return_object=True)
    assert [w.filename for w in caught if "layer of RNA" in str(w.message)] == [__file__]
    sums = _data(some, layer="counts")
    raw = _data(obj, layer="counts").loc[some.feature_names()]
    np.testing.assert_array_equal(sums, raw.T.groupby(obj.meta_data["donor"]).sum().T)
    np.testing.assert_allclose(_data(some), np.log1p(sums / sums.sum() * 1e4), rtol=1e-14)


def test_the_issues_numbers(obj):
    def g0(features, **options):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = tc.aggregate_expression(obj, group_by="donor", assays="RNA", features=features,
                                          return_object=True, **options)
        return round(float(_data(out).loc["g0", "a"]), 2)

    lists = (None, GENES[:50], ["g0", "g1"])
    assert [g0(features) for features in lists] == [4.04, 6.29, 8.97]
    assert [g0(features, totals_from_all_features=True) for features in lists] == [4.04] * 3


def test_each_assay_has_its_own_totals(obj):
    every = _quiet(obj, group_by="donor")
    some = _quiet(obj, group_by="donor", features=["g0"], totals_from_all_features=True)
    assert list(some.assays) == ["RNA", "ADT"]
    for assay in some.assays:
        pd.testing.assert_frame_equal(_data(some, assay), _data(every, assay).loc[["g0"]])
    with pytest.warns(UserWarning) as caught:
        tc.aggregate_expression(obj, group_by="donor", features=["g0"], return_object=True)
    said = [str(w.message) for w in caught if "layer of" in str(w.message)]
    assert ["(1 of 500)" in m for m in said] == [True, False] and "ADT" in said[1]
    assert "(1 of 4)" in said[1]


def test_split_layers_and_a_v3_assay(obj):
    want = _data(_quiet(obj, group_by="donor", assays="RNA"))
    whole = obj.assays["RNA"]
    for assay in (whole.split_layers(["x", "y"] * 30),
                  tc.create_assay_object(whole.layers["counts"], feature_names=GENES,
                                         cell_names=obj.cell_names())):
        obj.assays["RNA"] = assay
        some = _quiet(obj, group_by="donor", assays="RNA", features=["g3", "g0"],
                      totals_from_all_features=True)
        pd.testing.assert_frame_equal(_data(some), want.loc[some.feature_names()])


def test_no_warning_where_the_list_does_not_matter(obj):
    _quiet(obj, group_by="donor", assays="RNA", features=GENES)              # every gene
    _quiet(obj, group_by="donor", assays="RNA", features=["g0"], normalization_method=None)
    clr = _quiet(obj, group_by="donor", assays="RNA", features=["g0"], normalization_method="CLR")
    every = _quiet(obj, group_by="donor", assays="RNA", normalization_method="CLR")
    np.testing.assert_allclose(_data(clr), _data(every).loc[["g0"]])         # gene by gene
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="The 'data' layer of")
        table = tc.aggregate_expression(obj, group_by="donor", assays="RNA", features=["g0"])
        same = tc.aggregate_expression(obj, group_by="donor", assays="RNA", features=["g0"],
                                       totals_from_all_features=True)
    pd.testing.assert_frame_equal(same, table)


def test_a_gene_alone_shows_the_difference_between_groups(obj):
    """By default it is all of its own total, so every group has the same value."""
    counts = obj.assays["RNA"].layers["counts"].tolil()
    counts[0, :30], counts[0, 30:] = 1, 50
    obj.assays["RNA"].set_layer_data("counts", counts.tocsc())
    with pytest.warns(UserWarning, match="can hide a difference between the groups"):
        hidden = _data(tc.aggregate_expression(obj, group_by="donor", assays="RNA",
                                               features="g0", return_object=True))
    assert hidden.loc["g0", "a"] == hidden.loc["g0", "b"]
    shown = _data(_quiet(obj, group_by="donor", assays="RNA", features="g0",
                         totals_from_all_features=True))
    assert shown.loc["g0", "b"] - shown.loc["g0", "a"] > 3


@pytest.mark.parametrize("option", [False, True])
def test_a_layer_that_lacks_some_of_the_assays_features(obj, option):
    """Only the features in every layer summed count, so without ``features`` there is
    nothing to warn about, though the assay has more of them than the sums."""
    counts = obj.assays["RNA"].layers["counts"]
    obj.assays["RNA"].set_layer_data("counts", counts[:400], feature_names=GENES[:400])
    obj.assays["RNA"].set_layer_data("data", counts.copy(), feature_names=GENES)
    every = _data(_quiet(obj, group_by="donor", assays="RNA", totals_from_all_features=option))
    assert len(every) == 400
    _quiet(obj, group_by="donor", assays="RNA", features=GENES, totals_from_all_features=option)
    some = _quiet(obj, group_by="donor", assays="RNA", features=["g0", "g9"],
                  totals_from_all_features=True)
    pd.testing.assert_frame_equal(_data(some), every.loc[["g0", "g9"]])
    with pytest.warns(UserWarning, match=r"asked for \(2 of 400\)"):
        tc.aggregate_expression(obj, group_by="donor", assays="RNA", features=["g0", "g9"],
                                return_object=True)


def test_the_scale_factor_and_the_layer_reach_the_totals(obj):
    obj.assays["RNA"].set_layer_data("mine", obj.assays["RNA"].layers["counts"] * 3 + 0.0)
    obj.assays["RNA"].layers["mine"].data[:100] = 1
    options = {"group_by": "donor", "assays": "RNA", "layer": "mine", "scale_factor": 500}
    want = _data(_quiet(obj, **options)).loc[["g0", "g9"]]
    some = _data(_quiet(obj, features=["g0", "g9"], totals_from_all_features=True, **options))
    pd.testing.assert_frame_equal(some, want)
    sums = _data(_quiet(obj, **options), layer="counts")
    np.testing.assert_allclose(want, np.log1p(sums / sums.sum() * 500).loc[["g0", "g9"]])


def test_a_warning_about_the_layer_comes_once(obj):
    with pytest.warns(UserWarning) as caught:
        tc.aggregate_expression(obj, group_by="donor", assays="RNA", layer="absent",
                                features=["g0"], return_object=True,
                                totals_from_all_features=True)
    assert sum("No layers found" in str(w.message) for w in caught) == 1
